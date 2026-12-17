// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <nanoarrow/nanoarrow.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <vortex/array.hpp>
#include <vortex/expression.hpp>
#include <vortex/session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <string_view>
#include <bit>
#include <utility>

#include <vortex/error.hpp>
#include <vortex/scalar.hpp>

using namespace vortex;
using namespace std::string_view_literals;

namespace {
using enum vortex::PType;
using scalar::decimal;
using scalar::of;

TEST_CASE("List rejects decimal scale mismatch", "[scalar]") {
    const std::array elements = {scalar::decimal<int32_t>(123, 5, 2)};
    REQUIRE_THROWS_AS(scalar::list(dtype::decimal(5, 1), elements), VortexException);
    REQUIRE_NOTHROW(scalar::list(dtype::decimal(5, 2), elements));
}

TEST_CASE("List rejects moved-from element dtype", "[scalar]") {
    const std::array elements = {scalar::of<int32_t>(123)};
    DataType moved_from_dtype = dtype::int32();
    const DataType element_dtype = std::move(moved_from_dtype);
    REQUIRE_THROWS_AS(scalar::list(moved_from_dtype, elements), VortexException);
    REQUIRE_NOTHROW(scalar::list(element_dtype, elements));
}

TEST_CASE("Boolean scalar", "[scalar]") {
    Scalar s = scalar::of(true);
    REQUIRE_FALSE(s.is_null());
    REQUIRE(s.dtype().variant() == DataTypeVariant::Bool);
    REQUIRE(s.get<bool>());
}

TEST_CASE("Integer scalars", "[scalar]") {
    REQUIRE(scalar::of<uint8_t>(42).get<uint8_t>() == 42);
    REQUIRE(scalar::of<uint16_t>(42).get<uint16_t>() == 42);
    REQUIRE(scalar::of<uint32_t>(42).get<uint32_t>() == 42);
    REQUIRE(scalar::of<uint64_t>(42).get<uint64_t>() == 42);
    REQUIRE(scalar::of<int8_t>(-1).get<int8_t>() == -1);
    REQUIRE(scalar::of<int16_t>(-1).get<int16_t>() == -1);
    REQUIRE(scalar::of<int32_t>(-1).get<int32_t>() == -1);
    REQUIRE(scalar::of<int64_t>(-1).get<int64_t>() == -1);
}

TEST_CASE("Float scalars", "[scalar]") {
    REQUIRE(scalar::of(1.5f).get<float>() == 1.5f);
    REQUIRE(scalar::of(1.5).get<double>() == 1.5);
    REQUIRE(float(scalar::of(std::bit_cast<float16_t>(uint16_t {0x3C00})).get<float16_t>()) == 1.0f);
}

TEST_CASE("Nullable scalars", "[scalar]") {
    Scalar s = scalar::of<int32_t>(0, true);
    REQUIRE(s.dtype().nullable());
    REQUIRE(s.get<int32_t>() == 0);
    REQUIRE_FALSE(s.is_null());
}

TEST_CASE("Null scalar", "[scalar]") {
    Scalar s = scalar::null(dtype::int32(true));
    REQUIRE(s.is_null());
    REQUIRE(s.dtype().variant() == DataTypeVariant::Primitive);
    REQUIRE_THROWS_AS(s.get<int32_t>(), VortexException);
}

TEST_CASE("UTF-8 scalar", "[scalar]") {
    Scalar s = scalar::of("hello"sv);
    REQUIRE_FALSE(s.is_null());
    REQUIRE(s.dtype().variant() == DataTypeVariant::Utf8);
    REQUIRE_THROWS_AS(s.get<float>(), VortexException);

    REQUIRE(s.get<std::string_view>() == "hello"sv);
    REQUIRE(scalar::of(""sv).get<std::string_view>().empty());
    s = scalar::of("Широкая строка"sv);
    REQUIRE(s.get<std::string_view>() == "Широкая строка"sv);
    REQUIRE_THROWS_AS(s.get<bool>(), VortexException);
    REQUIRE_THROWS_AS(s.get_decimal<int8_t>(), VortexException);
    REQUIRE(s.dtype().variant() == DataTypeVariant::Utf8);

    REQUIRE_THROWS_AS(scalar::of("\xFF\xFE"sv), VortexException);
}

TEST_CASE("Binary scalar", "[scalar]") {
    const std::byte bytes[] = {std::byte {1}, std::byte {2}, std::byte {0}, std::byte {4}};
    Scalar s = scalar::of(std::span<const std::byte> {bytes});
    REQUIRE_FALSE(s.is_null());
    REQUIRE(s.dtype().variant() == DataTypeVariant::Binary);
    REQUIRE(std::ranges::equal(s.get<BinaryView>(), bytes));
}

TEST_CASE("Decimal scalars", "[scalar]") {
    Scalar d8 = scalar::decimal<int8_t>(56, 5, 2);
    REQUIRE(d8.dtype().variant() == DataTypeVariant::Decimal);
    REQUIRE(d8.dtype().decimal_precision() == 5);
    REQUIRE(d8.dtype().decimal_scale() == 2);
    REQUIRE(d8.get_decimal<int8_t>() == 56);

    Scalar d16 = scalar::decimal(int16_t(1234), 5, 2);
    REQUIRE(d16.dtype().variant() == DataTypeVariant::Decimal);
    REQUIRE(d16.dtype().decimal_precision() == 5);
    REQUIRE(d16.dtype().decimal_scale() == 2);
    REQUIRE(d16.get_decimal<int16_t>() == 1234);

    Scalar d32 = scalar::decimal(int32_t(1234), 5, 2);
    REQUIRE(d32.dtype().variant() == DataTypeVariant::Decimal);
    REQUIRE(d32.dtype().decimal_precision() == 5);
    REQUIRE(d32.dtype().decimal_scale() == 2);
    REQUIRE(d32.get_decimal<int32_t>() == 1234);

    Scalar d64 = scalar::decimal<int64_t>(99999, 12, 3);
    REQUIRE(d64.dtype().variant() == DataTypeVariant::Decimal);
    REQUIRE(d64.dtype().decimal_precision() == 12);
    REQUIRE(d64.dtype().decimal_scale() == 3);
    REQUIRE(d64.get_decimal<int64_t>() == 99999);
}

TEST_CASE("Invalid scalar getter", "[scalar]") {
    Scalar scalar = of<int32_t>(0);
    REQUIRE_THROWS_AS(scalar.get<double>(), VortexException);
}

TEST_CASE("Fixed-size binary scalar", "[scalar]") {
    const std::byte bytes[] = {std::byte {0xff}, std::byte {0}, std::byte {4}};
    const Scalar value = scalar::fixed_size_binary(bytes, dtype::Nullable);
    const DataType type = value.dtype();
    REQUIRE(type.variant() == DataTypeVariant::FixedSizeBinary);
    REQUIRE(type.nullable());
    REQUIRE(type.fixed_size_binary_width() == 3);
    REQUIRE(std::ranges::equal(value.get<BinaryView>(), bytes));
    REQUIRE_THROWS_AS(dtype::binary().fixed_size_binary_width(), VortexException);
}

TEST_CASE("Primitive getters", "[scalar]") {
    REQUIRE(of<uint64_t>(1ULL << 40).get<uint64_t>() == (1ULL << 40));
    REQUIRE(of<int32_t>(-7).get<int32_t>() == -7);
    REQUIRE(of(2.5).get<double>() == 2.5);
    REQUIRE(of(true).get<bool>());
}

TEST_CASE("String getters", "[scalar]") {
    Scalar s = of("hello"sv);
    REQUIRE(s.get<std::string_view>() == "hello"sv);

    const std::byte bytes[] = {std::byte {1}, std::byte {2}, std::byte {0}, std::byte {4}};
    Scalar b = of(std::span<const std::byte> {bytes});
    BinaryView view = b.get<BinaryView>();
    REQUIRE(view.size() == 4);
    REQUIRE(std::ranges::equal(view, bytes));
}

TEST_CASE("Decimal getters", "[scalar]") {
    Scalar s = scalar::null(dtype::decimal(5, 2));
    REQUIRE_THROWS_AS(s.get_decimal<int8_t>(), VortexException);

    REQUIRE(decimal<int8_t>(56, 5, 2).get_decimal<int8_t>() == 56);
    REQUIRE(decimal<int16_t>(1234, 5, 2).get_decimal<int16_t>() == 1234);
    REQUIRE(decimal<int32_t>(5678, 6, 2).get_decimal<int32_t>() == 5678);
    REQUIRE(decimal<int64_t>(99999, 12, 3).get_decimal<int64_t>() == 99999);
}

TEST_CASE("Copy scalar", "[scalar]") {
    Scalar a = scalar::of<int64_t>(42);
    Scalar b = a;
    REQUIRE(a.dtype().primitive_type() == I64);
    REQUIRE(b.dtype().primitive_type() == I64);

    Scalar c = scalar::of<int32_t>(1);
    c = b;
    REQUIRE(c.dtype().primitive_type() == I64);
    a = scalar::of<int64_t>(0);
    REQUIRE(b.get<int64_t>() == 42);
    b = scalar::of<int64_t>(1);
    REQUIRE(c.get<int64_t>() == 42);
}
} // namespace

TEST_CASE("128-bit decimal scalars preserve high bits and sign", "[scalar]") {
    Session session;
    std::array<uint8_t, 16> positive {};
    positive[8] = 1; // 2^64.
    const auto wide = scalar::decimal(positive, 38, 2, true);
    CHECK(wide.dtype().decimal_precision() == 38);
    CHECK(wide.dtype().decimal_scale() == 2);
    CHECK(wide.dtype().nullable());
    const std::array<int32_t, 1> input {0};
    const auto array = Array::primitive<int32_t>(input).apply(expr::lit(wide));
    const auto max_i64 = scalar::decimal(std::numeric_limits<int64_t>::max(), 38, 2);
    CHECK(array.apply(expr::gt(expr::root(), expr::lit(max_i64))).scalar_at(session, 0).get<bool>());
    positive[8] = 2;
    const auto larger = scalar::decimal(positive, 38, 2);
    CHECK(array.apply(expr::lt(expr::root(), expr::lit(larger))).scalar_at(session, 0).get<bool>());
    CHECK(array.apply(expr::eq(expr::root(), expr::lit(wide))).scalar_at(session, 0).get<bool>());
    std::array<uint8_t, 16> negative {};
    std::fill(negative.begin() + 8, negative.end(), 0xff); // -2^64.
    const auto low = scalar::decimal(negative, 38, 2);
    CHECK(array.apply(expr::gt(expr::lit(low), expr::lit(max_i64))).scalar_at(session, 0).get<bool>() ==
          false);
    const auto min_i64 = scalar::decimal(std::numeric_limits<int64_t>::min(), 38, 2);
    CHECK(array.apply(expr::lt(expr::lit(low), expr::lit(min_i64))).scalar_at(session, 0).get<bool>());
    negative.fill(0xff);
    negative[0] = 0xfe;
    CHECK(scalar::decimal(negative, 38, 0).get_decimal<int64_t>() == -2);
    REQUIRE_THROWS_AS(scalar::decimal(positive, 0, 0), VortexException);
    REQUIRE_THROWS_AS(scalar::decimal(positive, 3, 0), VortexException);
}

TEST_CASE("Extension scalars copy date and timestamp storage", "[scalar]") {
    Session session;
    for (const auto *format : {"tdD", "tss:", "tsm:", "tsu:", "tsn:UTC"}) {
        nanoarrow::UniqueSchema schema;
        REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
        REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
        ArrowSchemaInit(schema->children[0]);
        REQUIRE(ArrowSchemaSetFormat(schema->children[0], format) == NANOARROW_OK);
        REQUIRE(ArrowSchemaSetName(schema->children[0], "value") == NANOARROW_OK);
        schema->children[0]->flags = ARROW_FLAG_NULLABLE;
        const auto dtype = DataType::from_arrow(session, schema.get()).fields().front().dtype;
        const auto value = [&] {
            const auto storage =
                std::string_view(format) == "tdD" ? scalar::of<int32_t>(-123) : scalar::of<int64_t>(-123);
            return scalar::extension(dtype, storage);
        }();
        CHECK_FALSE(value.is_null());
        auto exported = dtype::struct_({{"value", value.dtype()}}).to_arrow(session);
        CHECK(std::string_view(exported.children[0]->format) == format);
        exported.release(&exported);
        const auto before = scalar::extension(dtype,
                                              std::string_view(format) == "tdD" ? scalar::of<int32_t>(-124)
                                                                                : scalar::of<int64_t>(-124));
        const std::array<int32_t, 1> input {0};
        const auto comparison =
            Array::primitive<int32_t>(input).apply(expr::gt(expr::lit(value), expr::lit(before)));
        CHECK(comparison.scalar_at(session, 0).get<bool>());
        const auto storage_null =
            scalar::null(std::string_view(format) == "tdD" ? dtype::int32() : dtype::int64());
        CHECK(scalar::extension(dtype, storage_null).is_null());
        schema = nanoarrow::UniqueSchema();
        REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
        REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
        REQUIRE(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_DATE32) == NANOARROW_OK);
        schema->children[0]->flags = 0;
        const auto nonnullable = DataType::from_arrow(session, schema.get()).fields().front().dtype;
        REQUIRE_THROWS_AS(scalar::extension(nonnullable, scalar::null(dtype::int32())), VortexException);
        REQUIRE_THROWS_AS(scalar::extension(dtype, scalar::of(true)), VortexException);
        auto moved_storage = scalar::of<int32_t>(0);
        const auto owner = std::move(moved_storage);
        REQUIRE_THROWS_AS(scalar::extension(dtype, moved_storage), VortexException);
        auto moved_dtype = dtype;
        const auto dtype_owner = std::move(moved_dtype);
        REQUIRE_THROWS_AS(scalar::extension(moved_dtype, owner), VortexException);
    }
    REQUIRE_THROWS_AS(scalar::extension(dtype::int32(), scalar::of<int32_t>(1)), VortexException);
}
