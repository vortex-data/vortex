// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <nanoarrow/nanoarrow.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <nanoarrow/nanoarrow.hpp>

typedef struct ArrowSchema FFI_ArrowSchema;
typedef struct ArrowArray FFI_ArrowArray;
typedef struct ArrowArrayStream FFI_ArrowArrayStream;
#define USE_OWN_ARROW 1

#include <algorithm>
#include <vortex/data_source.hpp>

#include "common.hpp"

using namespace vortex;
using vortex_test::sample_dtype;
using vortex_test::TempPath;
using vortex_test::write_sample;

namespace {
using enum vortex::PType;

TEST_CASE("dtype to ArrowSchema", "[arrow]") {
    Session session;
    DataType d = sample_dtype();
    ArrowSchema schema = d.to_arrow(session);

    nanoarrow::UniqueSchema unique_schema;
    ArrowSchemaMove(&schema, unique_schema.get());
    REQUIRE(std::string_view(unique_schema->format) == "+s");
    REQUIRE(unique_schema->n_children == 2);
    REQUIRE(std::string_view(unique_schema->children[0]->name) == "age");
    REQUIRE(std::string_view(unique_schema->children[0]->format) == "C");
    REQUIRE((unique_schema->children[0]->flags & ARROW_FLAG_NULLABLE) == 0);
    REQUIRE(std::string_view(unique_schema->children[1]->name) == "height");
    REQUIRE(std::string_view(unique_schema->children[1]->format) == "S");
    REQUIRE((unique_schema->children[1]->flags & ARROW_FLAG_NULLABLE) != 0);
}

TEST_CASE("dtype from ArrowSchema", "[arrow]") {
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    REQUIRE(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT64) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0], "n") == NANOARROW_OK);

    ArrowSchema raw = {};
    ArrowSchemaMove(schema.get(), &raw);
    Session session;
    DataType d = DataType::from_arrow(session, &raw);
    REQUIRE(d.variant() == DataTypeVariant::Struct);
    const std::vector<StructField> fields = d.fields();
    REQUIRE(fields.size() == 1);
    REQUIRE(fields[0].name == "n");
    REQUIRE(fields[0].dtype.primitive_type() == I64);
}

TEST_CASE("Import Arrow array as Vortex array", "[arrow]") {
    Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    REQUIRE(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_INT32) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0], "a") == NANOARROW_OK);

    nanoarrow::UniqueArray arr;
    REQUIRE(ArrowArrayInitFromSchema(arr.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(arr.get()) == NANOARROW_OK);
    for (int i : {10, 20, 30}) {
        REQUIRE(ArrowArrayAppendInt(arr->children[0], i) == NANOARROW_OK);
        REQUIRE(ArrowArrayFinishElement(arr.get()) == NANOARROW_OK);
    }
    REQUIRE(ArrowArrayFinishBuildingDefault(arr.get(), nullptr) == NANOARROW_OK);

    ArrowArray raw_arr = {};
    ArrowSchema raw_schema = {};
    ArrowArrayMove(arr.get(), &raw_arr);
    ArrowSchemaMove(schema.get(), &raw_schema);

    Array vx = Array::from_arrow(session, &raw_arr, &raw_schema, false);
    REQUIRE(vx.size() == 3);
    REQUIRE(vx.has_dtype(DataTypeVariant::Struct));

    Array a = vx.field(0);
    REQUIRE(a.is_primitive(I32));
    auto view = a.values<int32_t>(session);
    REQUIRE(view.size() == 3);
    for (size_t i = 0; i < view.size(); ++i) {
        REQUIRE(view.values()[i] == 10 * (i + 1));
    }
}

TEST_CASE("Scan partition to ArrowArrayStream", "[arrow]") {
    Session session;
    TempPath path = write_sample(session);
    DataSource ds = DataSource::open(session, {path.string()});

    Scan scan = ds.scan();
    auto partition = scan.next_partition();
    REQUIRE(partition.has_value());

    ArrowStream vx_stream = std::move(partition.value()).into_arrow_stream();
    nanoarrow::UniqueArrayStream owned;
    ArrowArrayStreamMove(vx_stream.raw(), owned.get());

    nanoarrow::UniqueSchema schema;
    ArrowError err {};
    REQUIRE(ArrowArrayStreamGetSchema(owned.get(), schema.get(), &err) == NANOARROW_OK);
    REQUIRE(schema->n_children == 2);

    size_t rows = 0;
    while (true) {
        nanoarrow::UniqueArray chunk;
        int rc = owned->get_next(owned.get(), chunk.get());
        REQUIRE(rc == NANOARROW_OK);
        if (chunk->release == nullptr) {
            break;
        }
        nanoarrow::UniqueArrayView view;
        REQUIRE(ArrowArrayViewInitFromSchema(view.get(), schema.get(), &err) == NANOARROW_OK);
        REQUIRE(ArrowArrayViewSetArray(view.get(), chunk.get(), &err) == NANOARROW_OK);
        for (int64_t row = 0; row < chunk->length; ++row) {
            REQUIRE_FALSE(ArrowArrayViewIsNull(view->children[0], row));
            REQUIRE_FALSE(ArrowArrayViewIsNull(view->children[1], row));
            REQUIRE(ArrowArrayViewGetUIntUnsafe(view->children[0], row) == rows + row);
            REQUIRE(ArrowArrayViewGetUIntUnsafe(view->children[1], row) == (rows + row + 1) % 200);
        }
        rows += chunk->length;
    }
    REQUIRE(rows == vortex_test::SAMPLE_ROWS);
}

TEST_CASE("Fixed-size binary round trips through the Arrow C Data Interface", "[arrow]") {
    const uint32_t width = GENERATE(0, 3);
    Session session;
    session.enable_edition("unstable2026.10.0");
    const std::byte packed[] = {
        std::byte {0xff},
        std::byte {0},
        std::byte {4}, // Valid row.
        std::byte {0},
        std::byte {0},
        std::byte {0}, // Null row.
    };
    const BinaryView values = BinaryView(packed).first(2 * width);
    const uint8_t validity_bits[] = {0b01};
    const Validity validity = Validity::from_array(Array::bool_array({validity_bits, 2, 0}));
    const Array column = Array::fixed_size_binary(values, width, 2, validity);
    const DataType type = dtype::struct_({{"bytes", dtype::fixed_size_binary(width, dtype::Nullable)}});
    REQUIRE_THROWS_AS(Array::fixed_size_binary(values, width + 1, 2), VortexException);

    TempPath path = TempPath::unique();
    Writer writer = Writer::open(session, path.string(), type);
    writer.push(make_struct({{"bytes", column}}));
    writer.finish();
    DataSource source = DataSource::open(session, {path.string()});
    Scan scan = source.scan();
    auto partition = scan.next_partition();
    REQUIRE(partition.has_value());
    ArrowStream stream = std::move(*partition).into_arrow_stream();

    nanoarrow::UniqueSchema schema;
    ArrowError error {};
    REQUIRE(ArrowArrayStreamGetSchema(stream.raw(), schema.get(), &error) == NANOARROW_OK);
    REQUIRE(schema->n_children == 1);
    REQUIRE(std::string_view(schema->children[0]->format) == "w:" + std::to_string(width));
    REQUIRE((schema->children[0]->flags & ARROW_FLAG_NULLABLE) != 0);

    nanoarrow::UniqueArray batch;
    REQUIRE(stream.raw()->get_next(stream.raw(), batch.get()) == NANOARROW_OK);
    REQUIRE(batch->release != nullptr);
    const Array restored = Array::from_arrow(session, batch.get(), schema.get(), false).field(0);
    REQUIRE(restored.has_dtype(DataTypeVariant::FixedSizeBinary));
    REQUIRE(restored.dtype().fixed_size_binary_width() == width);
    const BytesView bytes = restored.bytes(session);
    REQUIRE(bytes.size() == 2);
    REQUIRE_FALSE(bytes.is_null(0));
    REQUIRE(std::ranges::equal(bytes[0], values.first(width)));
    REQUIRE(bytes.is_null(1));
}
} // namespace
