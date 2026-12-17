// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include <nanoarrow/nanoarrow.hpp>
#include "../src/schema.hpp"

#include <vortex/cudf.hpp>
#include <vortex/error.hpp>
#include <vortex/writer.hpp>
#include <vortex_cuda.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/column/column_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/version_config.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>

#include "common.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <memory>
#include <optional>
#include <numeric>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <unistd.h>

namespace {
using vortex::cudf::Batch;
using vortex::cudf::PartitionSpec;
using vortex::cudf::scan_partition;
using vortex::cudf::SplitRows;
using vortex::cudf::StreamView;
using vortex::detail::Access;

template <typename S>
cudaStream_t stream_handle(const S &stream) {
    if constexpr (requires { stream.get(); }) {
        return stream.get();
    } else {
        return stream.value();
    }
}

template <typename S>
void synchronize_stream(const S &stream) {
    if constexpr (requires { stream.synchronize(); }) {
        stream.synchronize();
    } else {
        stream.sync();
    }
}

struct TestStream {
    rmm::cuda_stream inner {};
    StreamView view() const noexcept {
        return static_cast<StreamView>(inner);
    }
    cudaStream_t value() const {
        return inner.value();
    }
    void synchronize() const {
        inner.synchronize();
    }
    void synchronize_no_throw() const noexcept {
        inner.synchronize_no_throw();
    }
};

vortex::DataType temporal_dtype(const char *format) {
    vortex::Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    ArrowSchemaInit(schema->children[0]);
    REQUIRE(ArrowSchemaSetFormat(schema->children[0], format) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0], "value") == NANOARROW_OK);
    return vortex::DataType::from_arrow(session, schema.get()).fields().front().dtype;
}

static_assert(requires(const Batch &owner, StreamView stream) { owner.record_reader_event(stream); });

constexpr int64_t rows = 24;
constexpr int64_t block_rows = 8;

std::chrono::duration<double> test_timeout(std::chrono::seconds base) {
    // VORTEX_CUDF_TEST_TIMEOUT_SCALE is a positive multiplier for sanitizer runs (default 1).
    const auto *value = std::getenv("VORTEX_CUDF_TEST_TIMEOUT_SCALE");
    if (value == nullptr) {
        return base;
    }
    char *end = nullptr;
    const auto scale = std::strtod(value, &end);
    return base * (end != value && *end == '\0' && std::isfinite(scale) && scale > 0 ? scale : 1.0);
}

// Independent values include negative decimals, pre-epoch dates, empty strings, and UTF-8.
int64_t price(int64_t i) {
    return (i - 12) * 12345;
}
int32_t day(int64_t i) {
    return static_cast<int32_t>(i * 1000 - 10000);
}
std::string name(int64_t i) {
    return i % 3 == 0 ? "" : "café-" + std::to_string(i);
}
std::string flag(int64_t i) {
    return i % 2 == 0 ? "N" : "R";
}
bool is_null(int64_t i, bool nullable) {
    return nullable && i % 5 == 1;
}

vortex::Expression date_literal(const vortex::Session &session, int32_t value) {
    nanoarrow::UniqueSchema schema;
    // DataType::from_arrow consumes a record-batch schema, rather than a standalone field.
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    REQUIRE(ArrowSchemaInitFromType(schema->children[0], NANOARROW_TYPE_DATE32) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0], "date") == NANOARROW_OK);
    auto dtype = vortex::DataType::from_arrow(session, schema.get()).fields().front().dtype;
    vx_error *error = nullptr;
    auto scalar = Access::adopt<vortex::Scalar>(
        vx_scalar_new_extension(Access::c_ptr(dtype),
                                Access::c_ptr(vortex::scalar::of<int32_t>(value)),
                                &error));
    vortex::detail::throw_on_error(error);
    return vortex::expr::lit(scalar);
}

vortex::Array fixture_array(const vortex::Session &session, int64_t n, bool nullable) {
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    schema->flags = 0;
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 8) == NANOARROW_OK);
    const std::vector<std::string>
        names {"key32", "key64", "price", "date", "name", "flag", "value", "active"};
    const std::vector<ArrowType> types {NANOARROW_TYPE_INT32,
                                        NANOARROW_TYPE_INT64,
                                        NANOARROW_TYPE_DECIMAL64,
                                        NANOARROW_TYPE_DATE32,
                                        NANOARROW_TYPE_STRING,
                                        NANOARROW_TYPE_STRING,
                                        NANOARROW_TYPE_DOUBLE,
                                        NANOARROW_TYPE_BOOL};
    for (size_t c = 0; c < types.size(); ++c) {
        auto *child = schema->children[c];
        if (c == 2) {
            ArrowSchemaInit(child);
            REQUIRE(ArrowSchemaSetTypeDecimal(child, NANOARROW_TYPE_DECIMAL64, 15, 2) == NANOARROW_OK);
        } else {
            REQUIRE(ArrowSchemaInitFromType(child, types[c]) == NANOARROW_OK);
        }
        child->flags = nullable ? ARROW_FLAG_NULLABLE : 0;
        REQUIRE(ArrowSchemaSetName(child, names[c].c_str()) == NANOARROW_OK);
    }
    nanoarrow::UniqueArray array;
    REQUIRE(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(array.get()) == NANOARROW_OK);
    ArrowDecimal decimal {};
    ArrowDecimalInit(&decimal, 64, 15, 2);
    for (int64_t i = 0; i < n; ++i) {
        if (is_null(i, nullable)) {
            for (int c = 0; c < 8; ++c) {
                REQUIRE(ArrowArrayAppendNull(array->children[c], 1) == NANOARROW_OK);
            }
        } else {
            REQUIRE(ArrowArrayAppendInt(array->children[0], i) == NANOARROW_OK);
            REQUIRE(ArrowArrayAppendInt(array->children[1], 10000000000LL + i) == NANOARROW_OK);
            ArrowDecimalSetInt(&decimal, price(i));
            REQUIRE(ArrowArrayAppendDecimal(array->children[2], &decimal) == NANOARROW_OK);
            REQUIRE(ArrowArrayAppendInt(array->children[3], day(i)) == NANOARROW_OK);
            REQUIRE(ArrowArrayAppendString(array->children[4], ArrowCharView(name(i).c_str())) ==
                    NANOARROW_OK);
            REQUIRE(ArrowArrayAppendString(array->children[5], ArrowCharView(flag(i).c_str())) ==
                    NANOARROW_OK);
            REQUIRE(ArrowArrayAppendDouble(array->children[6], static_cast<double>(i) * 0.5) == NANOARROW_OK);
            REQUIRE(ArrowArrayAppendInt(array->children[7], i % 3 != 0) == NANOARROW_OK);
        }
        REQUIRE(ArrowArrayFinishElement(array.get()) == NANOARROW_OK);
    }
    REQUIRE(ArrowArrayFinishBuildingDefault(array.get(), nullptr) == NANOARROW_OK);
    return vortex::Array::from_arrow(session, array.get(), schema.get(), false);
}

vortex_test::TempPath
write_blocks(const vortex::Session &session, const vortex::Array &array, size_t rows_per_block = block_rows) {
    auto path = vortex_test::TempPath::unique();
    vx_error *error = nullptr;
    std::unique_ptr<vx_array_sink, decltype(&vx_array_sink_abort)> sink {
        vx_cuda_array_sink_open_file_block_rows(Access::c_ptr(session),
                                                vortex::detail::to_view(path.string()),
                                                Access::c_ptr(array.dtype()),
                                                rows_per_block,
                                                &error),
        vx_array_sink_abort};
    vortex::detail::throw_on_error(error);
    REQUIRE(sink != nullptr);
    vx_array_sink_push(sink.get(), Access::c_ptr(array), &error);
    vortex::detail::throw_on_error(error);
    vx_array_sink_close(sink.release(), &error);
    vortex::detail::throw_on_error(error);
    return path;
}

vortex_test::TempPath write_fixture(const vortex::Session &session, int64_t n = rows, bool nullable = false) {
    return write_blocks(session, fixture_array(session, n, nullable));
}

// Use the host writer for device-independent tests; it does not force tiny layout blocks.
vortex_test::TempPath write_host_fixture(const vortex::Session &session) {
    auto path = vortex_test::TempPath::unique();
    auto array = fixture_array(session, rows, false);
    auto writer = vortex::Writer::open(session, path.string(), array.dtype());
    writer.push(array);
    writer.finish();
    return path;
}

void check_invalid_argument(auto &&call, const std::string &message = "") {
    try {
        call();
        FAIL("Invalid arguments must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::InvalidArgument);
        CHECK(std::string(error.what()).find(message) != std::string::npos);
    }
}

template <typename T>
std::vector<T> download(const T *data, size_t count, vortex::cudf::StreamView stream) {
    std::vector<T> host(count);
    if (count != 0) {
        REQUIRE(cudaMemcpyAsync(host.data(),
                                data,
                                count * sizeof(T),
                                cudaMemcpyDeviceToHost,
                                stream_handle(stream)) == cudaSuccess);
        synchronize_stream(stream);
    }
    return host;
}

std::vector<std::string> strings(::cudf::column_view column, vortex::cudf::StreamView stream) {
    ::cudf::strings_column_view input(column);
    if (column.is_empty()) {
        return {};
    }
    auto offsets = download(input.offsets().data<int32_t>() + column.offset(), column.size() + 1, stream);
    const auto size = offsets.back();
    auto chars = download(input.chars_begin(stream), static_cast<size_t>(size), stream);
    std::vector<std::string> result;
    for (int32_t i = 0; i < column.size(); ++i) {
        result.emplace_back(chars.begin() + offsets[i], chars.begin() + offsets[i + 1]);
    }
    return result;
}

void check_values(::cudf::table_view table,
                  const std::vector<int64_t> &indices,
                  bool nullable,
                  vortex::cudf::StreamView stream) {
    REQUIRE(table.num_columns() == 8);
    REQUIRE(table.num_rows() == static_cast<int32_t>(indices.size()));
    const std::vector<::cudf::type_id> types {::cudf::type_id::INT32,
                                              ::cudf::type_id::INT64,
                                              ::cudf::type_id::DECIMAL64,
                                              ::cudf::type_id::TIMESTAMP_DAYS,
                                              ::cudf::type_id::STRING,
                                              ::cudf::type_id::STRING,
                                              ::cudf::type_id::FLOAT64,
                                              ::cudf::type_id::BOOL8};
    for (int c = 0; c < 8; ++c) {
        REQUIRE(table.column(c).type().id() == types[c]);
    }
    REQUIRE(static_cast<int32_t>(table.column(2).type().scale()) == -2);
    const auto keys32 = download(table.column(0).data<int32_t>(), indices.size(), stream);
    const auto keys64 = download(table.column(1).data<int64_t>(), indices.size(), stream);
    const auto prices = download(table.column(2).data<int64_t>(), indices.size(), stream);
    const auto dates = download(table.column(3).data<int32_t>(), indices.size(), stream);
    const auto values = download(table.column(6).data<double>(), indices.size(), stream);
    const auto active = download(table.column(7).data<int8_t>(), indices.size(), stream);
    const auto names = strings(table.column(4), stream);
    const auto flags = strings(table.column(5), stream);
    std::vector<std::vector<::cudf::bitmask_type>> masks;
    for (int c = 0; c < 8; ++c) {
        const auto column = table.column(c);
        masks.push_back(
            column.nullable()
                ? download(column.null_mask(), (column.offset() + column.size() + 31) / 32, stream)
                : std::vector<::cudf::bitmask_type> {});
    }
    int32_t null_count = 0;
    for (size_t row = 0; row < indices.size(); ++row) {
        const auto i = indices[row];
        const bool null = is_null(i, nullable);
        null_count += null;
        for (int c = 0; c < 8; ++c) {
            const auto column = table.column(c);
            if (column.nullable()) {
                const auto bit = row + column.offset();
                CHECK(((masks[c][bit / 32] >> (bit % 32)) & 1) == static_cast<unsigned>(!null));
            } else {
                CHECK_FALSE(null);
            }
        }
        if (!null) {
            CHECK(keys32[row] == i);
            CHECK(keys64[row] == 10000000000LL + i);
            CHECK(prices[row] == price(i));
            CHECK(dates[row] == day(i));
            CHECK(names[row] == name(i));
            CHECK(flags[row] == flag(i));
            CHECK(values[row] == static_cast<double>(i) * 0.5);
            CHECK(active[row] == static_cast<int8_t>(i % 3 != 0));
        }
    }
    for (int c = 0; c < 8; ++c) {
        CHECK(table.column(c).null_count() == null_count);
    }
}

void check_keys_and_bool(::cudf::table_view table,
                         int64_t begin,
                         bool single_column,
                         vortex::cudf::StreamView stream) {
    REQUIRE(table.num_columns() == (single_column ? 1 : 2));
    REQUIRE(table.column(0).type().id() == ::cudf::type_id::INT32);
    const auto keys = download(table.column(0).data<int32_t>(), table.num_rows(), stream);
    std::vector<int8_t> active;
    if (!single_column) {
        REQUIRE(table.column(1).type().id() == ::cudf::type_id::BOOL8);
        active = download(table.column(1).data<int8_t>(), table.num_rows(), stream);
    }
    for (int c = 0; c < table.num_columns(); ++c) {
        const auto column = table.column(c);
        const auto mask =
            column.nullable()
                ? download(column.null_mask(), (column.offset() + column.size() + 31) / 32, stream)
                : std::vector<::cudf::bitmask_type> {};
        int32_t null_count = 0;
        for (int32_t row = 0; row < table.num_rows(); ++row) {
            const int64_t i = begin + row;
            const bool null = is_null(i, true);
            null_count += null;
            if (column.nullable()) {
                const auto bit = row + column.offset();
                CHECK(((mask[bit / 32] >> (bit % 32)) & 1) == static_cast<unsigned>(!null));
            } else {
                CHECK_FALSE(null);
            }
            if (!null) {
                if (c == 0) {
                    CHECK(keys[row] == i);
                } else {
                    CHECK(active[row] == static_cast<int8_t>(i % 3 != 0));
                }
            }
        }
        CHECK(column.null_count() == null_count);
    }
}

// A bounded latch keeps stream work pending regardless of host scheduling speed.
class stream_gate {
    struct latch {
        std::atomic<bool> open {false};
        std::atomic<bool> timed_out {false};
    };
    std::shared_ptr<latch> latch_ = std::make_shared<latch>();

public:
    explicit stream_gate(vortex::cudf::StreamView stream) {
        auto argument = std::make_unique<std::shared_ptr<latch>>(latch_);
        const auto status = cudaLaunchHostFunc(
            stream_handle(stream),
            [](void *p) {
                // The callback keeps the latch alive if an assertion unwinds the test.
                const std::unique_ptr<std::shared_ptr<latch>> argument(
                    static_cast<std::shared_ptr<latch> *>(p));
                auto &gate = **argument;
                const auto deadline =
                    std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
                while (!gate.open.load()) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        gate.timed_out.store(true);
                        break;
                    }
                    std::this_thread::yield();
                }
            },
            argument.get());
        if (status == cudaSuccess) {
            argument.release();
        }
        REQUIRE(status == cudaSuccess);
    }
    ~stream_gate() {
        release();
    }
    void release() {
        latch_->open.store(true);
    }
    bool timed_out() const {
        return latch_->timed_out.load();
    }
};

class test_event {
public:
    test_event() {
        REQUIRE(cudaEventCreateWithFlags(&value_, cudaEventDisableTiming) == cudaSuccess);
    }
    test_event(const test_event &) = delete;
    ~test_event() {
        cudaEventDestroy(value_);
    }
    cudaEvent_t get() const {
        return value_;
    }

private:
    cudaEvent_t value_ = nullptr;
};

struct release_gate_on_exit {
    stream_gate &gate;
    ~release_gate_on_exit() {
        gate.release();
    }
};

template <typename Alloc, typename Dealloc>
rmm::mr::callback_memory_resource make_callback_resource(Alloc alloc, Dealloc dealloc) {
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
    return rmm::mr::callback_memory_resource {
        [alloc = std::move(alloc)](::cuda::stream_ref stream, size_t bytes, size_t, void *) {
            return alloc(bytes, stream.get());
        },
        [dealloc =
             std::move(dealloc)](::cuda::stream_ref stream, void *ptr, size_t, size_t, void *) noexcept {
            dealloc(ptr, stream.get());
        }};
#else
    return rmm::mr::callback_memory_resource {
        [alloc = std::move(alloc)](size_t bytes, vortex::cudf::StreamView stream, void *) {
            return alloc(bytes, stream.value());
        },
        [dealloc = std::move(dealloc)](void *ptr, size_t, vortex::cudf::StreamView stream, void *) noexcept {
            dealloc(ptr, stream.value());
        }};
#endif
}

struct import_allocations {
    std::atomic<size_t> allocated {0};
    std::atomic<size_t> deallocated {0};
    const std::thread::id creating_thread = std::this_thread::get_id();
    std::atomic<bool> freed_on_creating_thread {false};
    std::atomic<cudaError_t> free_status {cudaSuccess};
    cudaEvent_t reader_finished = nullptr;
    std::atomic<cudaError_t> reader_status_at_release {cudaErrorNotReady};
    rmm::mr::callback_memory_resource resource = make_callback_resource(
        [this](size_t bytes, cudaStream_t stream) {
            void *ptr = nullptr;
            const auto status = cudaMallocAsync(&ptr, bytes, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
            ++allocated;
            return ptr;
        },
        [this](void *ptr, cudaStream_t stream) noexcept {
            if (std::this_thread::get_id() == creating_thread) {
                freed_on_creating_thread.store(true);
            }
            if (reader_finished != nullptr) {
                reader_status_at_release.store(cudaEventQuery(reader_finished));
            }
            free_status.store(cudaFreeAsync(ptr, stream));
            ++deallocated;
        });
};

void mark_finished(vortex::cudf::StreamView stream, std::atomic<bool> &flag) {
    REQUIRE(cudaLaunchHostFunc(
                stream_handle(stream),
                [](void *p) { static_cast<std::atomic<bool> *>(p)->store(true); },
                &flag) == cudaSuccess);
}

std::vector<int64_t> sequence(int64_t begin, int64_t end) {
    std::vector<int64_t> indices;
    for (auto i = begin; i < end; ++i) {
        indices.push_back(i);
    }
    return indices;
}

} // namespace

TEST_CASE("cuDF API ownership and range validation", "[cudf]") {
    STATIC_REQUIRE_FALSE(std::is_constructible_v<SplitRows, decltype(vortex::AllRows)>);
    STATIC_REQUIRE_FALSE(
        std::is_assignable_v<decltype(PartitionSpec::row_range) &, decltype(vortex::AllRows)>);
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<Batch>);
    STATIC_REQUIRE(std::is_nothrow_move_constructible_v<Batch>);
    STATIC_REQUIRE(std::is_nothrow_move_assignable_v<Batch>);
    const PartitionSpec spec {.path = "unused", .row_range = {{2, 1}}};
    vortex::Session session;
    // Invalid ranges are rejected before opening a file or initializing CUDA.
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument([&] { scan_partition(session, spec, StreamView {cudaStream_t {}}, resource); });
    check_invalid_argument([] { vortex::Session::adopt(nullptr); });
}

TEST_CASE("cuDF projections reject primitive roots before CUDA", "[cudf][cpu][projection_root]") {
    const auto end = GENERATE(uint64_t {0}, uint64_t {1});
    const auto projection = GENERATE(std::vector<std::string> {}, std::vector<std::string> {"value"});
    vortex::Session session;
    const std::array<int32_t, 1> values {7};
    const auto input = vortex::Array::primitive<int32_t>(values);
    CHECK(vortex::cudf::supported(vortex::dtype::int32()));
    CHECK(vortex::cudf::supported(session, input.dtype()));
    auto path = vortex_test::TempPath::unique();
    auto writer = vortex::Writer::open(session, path.string(), input.dtype());
    writer.push(input);
    writer.finish();
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = SplitRows {0, end}, .projection = projection},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "Vortex projection requires a struct root");
}

// The UNION and VARIANT fixtures have non-struct roots. Use their exact dtypes
// as fields to exercise the same pre-scan validation without rewriting the files.
static void
check_numeric_exports_rejected(const vortex::Session &session, const vortex::DataType &dtype, uint64_t end) {
    const std::vector<vortex::StructField> fields {{"value", dtype}};
    vortex::cudf::SourcePartitionSpec spec {.row_range = SplitRows {0, end}};
    const auto validate = [&] {
        vortex::cudf::internal::validate_export_fields(session, fields, spec);
    };
    spec.decimal_export_fields = {{"value", 32}};
    check_invalid_argument(validate, "Invalid decimal export field: value");
    spec.decimal_export_fields.clear();
    spec.integer_export_fields = {{"value", 32, true}};
    check_invalid_argument(validate, "Invalid integer export field: value");
}

TEST_CASE("cuDF projections reject UNION and VARIANT roots before CUDA", "[cudf][cpu][projection_root]") {
    const auto end = GENERATE(uint64_t {0}, uint64_t {1});
    const auto projection = GENERATE(std::vector<std::string> {}, std::vector<std::string> {"number"});
    const auto fixture = GENERATE(VORTEX_CUDF_UNION_ROOT_FIXTURE, VORTEX_CUDF_VARIANT_ROOT_FIXTURE);
    vortex::Session session;
    const PartitionSpec spec {.path = fixture, .row_range = SplitRows {0, end}, .projection = projection};
    const auto source = vortex::DataSource::open(session, {spec.path});
    REQUIRE(source.row_count().value() > 0);
    CHECK_FALSE(source.dtype().struct_fields());
    check_numeric_exports_rejected(session, source.dtype(), end);
    try {
        source.dtype().fields();
        FAIL("Non-struct fields() must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::MismatchedTypes);
    }
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument([&] { scan_partition(session, spec, StreamView {cudaStream_t {}}, resource); },
                           "Vortex projection requires a struct root");
}

TEST_CASE("cuDF projections reject MAP roots before CUDA", "[cudf][cpu][projection_root]") {
    const auto end = GENERATE(uint64_t {0}, uint64_t {1});
    const auto projection = GENERATE(std::vector<std::string> {}, std::vector<std::string> {"key"});
    vortex::Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_MAP) == NANOARROW_OK);
    schema->flags = 0;
    auto *entries = schema->children[0];
    REQUIRE(ArrowSchemaSetType(entries->children[0], NANOARROW_TYPE_INT32) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetType(entries->children[1], NANOARROW_TYPE_STRING) == NANOARROW_OK);
    nanoarrow::UniqueArray array;
    REQUIRE(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(array.get()) == NANOARROW_OK);
    REQUIRE(ArrowArrayAppendInt(array->children[0]->children[0], 1) == NANOARROW_OK);
    REQUIRE(ArrowArrayAppendString(array->children[0]->children[1], ArrowCharView("one")) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishElement(array->children[0]) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishElement(array.get()) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishBuildingDefault(array.get(), nullptr) == NANOARROW_OK);
    const auto input = vortex::Array::from_arrow(session, array.get(), schema.get(), false);
    check_numeric_exports_rejected(session, input.dtype(), end);
    auto path = vortex_test::TempPath::unique();
    auto writer = vortex::Writer::open(session, path.string(), input.dtype());
    writer.push(input);
    writer.finish();
    const PartitionSpec spec {.path = path.string(),
                              .row_range = SplitRows {0, end},
                              .projection = projection};
    REQUIRE(vortex::DataSource::open(session, {spec.path}).row_count().value() == 1);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument([&] { scan_partition(session, spec, StreamView {cudaStream_t {}}, resource); },
                           "Vortex projection requires a struct root");
}

TEST_CASE("cuDF runtime fixture types survive host import and writing", "[cudf]") {
    const bool nullable = GENERATE(false, true);
    const int64_t n = GENERATE(int64_t {0}, rows);
    vortex::Session session;
    const auto array = fixture_array(session, n, nullable);
    REQUIRE(array.size() == static_cast<size_t>(n));
    CHECK(array.field("key32").dtype().primitive_type() == vortex::PType::I32);
    CHECK(array.field("key64").dtype().primitive_type() == vortex::PType::I64);
    CHECK(array.field("price").dtype().decimal_precision() == 15);
    CHECK(array.field("price").dtype().decimal_scale() == 2);
    CHECK(array.field("date").dtype().variant() == vortex::DataTypeVariant::Extension);
    CHECK(array.field("value").dtype().primitive_type() == vortex::PType::F64);
    CHECK(array.field("active").dtype().variant() == vortex::DataTypeVariant::Bool);
    auto path = vortex_test::TempPath::unique();
    auto writer = vortex::Writer::open(session, path.string(), array.dtype());
    writer.push(array);
    writer.finish();
    const auto source = vortex::DataSource::open(session, {path.string()});
    CHECK(source.row_count().value() == static_cast<uint64_t>(n));
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = {{0, 0}}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "explicit non-default");
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = {{25, 26}}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "explicit non-default");
    if (n != 0) {
        const auto keys = array.field("key32").values<int32_t>(session);
        const auto names = array.field("name").strings(session);
        for (int64_t i = 0; i < n; ++i) {
            CHECK(keys.is_null(i) == is_null(i, nullable));
            if (!is_null(i, nullable)) {
                CHECK(keys.values()[i] == i);
                CHECK(names[i] == name(i));
            }
        }
    }
}

TEST_CASE("cuDF validates filters on every split before CUDA stream validation", "[cudf]") {
    const int split = GENERATE(0, 1, 2, 3, 4);
    const int predicate = GENERATE(0, 1, 2, 3);
    vortex::Session session;
    const auto input = fixture_array(session, split == 4 ? 0 : rows, false);
    auto path = vortex_test::TempPath::unique();
    auto writer = vortex::Writer::open(session, path.string(), input.dtype());
    writer.push(input);
    writer.finish();
    rmm::mr::cuda_memory_resource resource;
    vortex::Expression filter = vortex::expr::lit<int32_t>(7);
    auto code = vortex::ErrorCode::InvalidArgument;
    std::string message = "must return Bool";
    if (predicate == 0) {
        const std::vector<vortex::Scalar> elements {vortex::scalar::of<int64_t>(12)};
        const auto list = vortex::scalar::list(vortex::dtype::int64(), elements);
        filter = vortex::expr::in_list(vortex::expr::col("key32"), vortex::expr::lit(list));
        code = vortex::ErrorCode::Compute;
        message = "does not match search value";
    } else if (predicate == 1) {
        filter = vortex::expr::is_not_null(vortex::expr::col("missing"));
        code = vortex::ErrorCode::Compute;
        message = "missing";
    } else if (predicate == 3) {
        filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(12));
        message = "explicit non-default";
    }
    PartitionSpec spec {.path = path.string(), .filter = filter};
    if (split == 1) {
        spec.row_range = SplitRows {0, 0};
    } else if (split == 2) {
        spec.row_range = SplitRows {8, 8};
    } else if (split == 3) {
        spec.row_range = SplitRows {25, 26};
    }
    try {
        scan_partition(session, spec, StreamView {cudaStream_t {}}, resource);
        FAIL("Invalid filters must throw even on empty splits");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == code);
        CHECK(std::string(error.what()).find(message) != std::string::npos);
    }
}

TEST_CASE("cuDF scans resolve absolute and relative local paths before CUDA", "[cudf]") {
    const int spelling = GENERATE(0, 1, 2, 3);
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto link = vortex_test::TempPath::unique();
    auto input = path.path();
    if (spelling == 1) {
        input = input.parent_path() / ".." / input.parent_path().filename() / input.filename();
    } else if (spelling == 2) {
        input = input.lexically_relative(std::filesystem::current_path());
    } else if (spelling == 3) {
        std::filesystem::create_symlink(input, link.path());
        input = link.path();
    }
    CAPTURE(input.string());
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = input.string(), .row_range = {{0, 0}}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "explicit non-default");
}

TEST_CASE("cuDF checked-in mixed fixture resolves before CUDA", "[cudf]") {
    vortex::Session session;
    const auto source = vortex::DataSource::open(session, {VORTEX_CUDF_MIXED_FIXTURE});
    REQUIRE(source.row_count().value() == 6);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = VORTEX_CUDF_MIXED_FIXTURE, .row_range = {{0, 0}}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "explicit non-default");
}

TEST_CASE("cuDF dtype support rejects float16 before CUDA", "[cudf][supported]") {
    const auto result = vortex::cudf::supported(vortex::dtype::float16());
    CHECK_FALSE(result);
    CHECK(result.reason.find("float16") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects binary before CUDA", "[cudf][supported]") {
    const auto result = vortex::cudf::supported(vortex::dtype::binary());
    CHECK_FALSE(result);
    CHECK(result.reason.find("binary") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects decimal256 before CUDA", "[cudf][supported]") {
    const auto precision = GENERATE(39, 76);
    const auto result = vortex::cudf::supported(vortex::dtype::decimal(precision, 2));
    CHECK_FALSE(result);
    CHECK(result.reason.find("decimal256") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects nullable struct roots before CUDA", "[cudf][supported]") {
    vortex::Session session;
    const auto nullable = vortex::dtype::struct_({{"x", vortex::dtype::int32()}}, true);
    const auto result = vortex::cudf::supported(session, nullable);
    CHECK_FALSE(result);
    CHECK(result.reason.find("root validity") != std::string::npos);
    CHECK(vortex::cudf::supported(session, vortex::dtype::struct_({{"c", nullable}})));
}

TEST_CASE("cuDF dtype support rejects date64 before CUDA", "[cudf][supported]") {
    const auto result = vortex::cudf::supported(temporal_dtype("tdm"));
    CHECK_FALSE(result);
    CHECK(result.reason.find("tdm") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects time32 and time64 before CUDA", "[cudf][supported]") {
    const auto format = GENERATE("tts", "ttm", "ttu", "ttn");
    const auto result = vortex::cudf::supported(temporal_dtype(format));
    CHECK_FALSE(result);
    CHECK(result.reason.find(format) != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects oversized fixed-size lists before CUDA", "[cudf][supported]") {
    const auto result =
        vortex::cudf::supported(vortex::dtype::fixed_size_list(vortex::dtype::int32(), uint32_t {1} << 31));
    CHECK_FALSE(result);
    CHECK_FALSE(result.reason.empty());
}

TEST_CASE("cuDF dtype support rejects maps without the FFI kind accessor", "[cudf][supported]") {
    vortex::Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    auto *map = schema->children[0];
    REQUIRE(ArrowSchemaInitFromType(map, NANOARROW_TYPE_MAP) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(map, "mapping") == NANOARROW_OK);
    auto *entries = map->children[0];
    REQUIRE(ArrowSchemaSetType(entries->children[0], NANOARROW_TYPE_INT32) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetType(entries->children[1], NANOARROW_TYPE_STRING) == NANOARROW_OK);
    const auto dtype = vortex::DataType::from_arrow(session, schema.get());
    const auto result = vortex::cudf::supported(dtype);
    CHECK_FALSE(result);
    CHECK(result.reason.find("+m") != std::string::npos);
    CHECK(result.reason.find("mapping") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects variants without the FFI kind accessor", "[cudf][supported]") {
    vortex::Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    auto *variant = schema->children[0];
    REQUIRE(ArrowSchemaInitFromType(variant, NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(variant, "variant") == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(variant, 2) == NANOARROW_OK);
    for (int i = 0; i < 2; ++i) {
        REQUIRE(ArrowSchemaInitFromType(variant->children[i], NANOARROW_TYPE_BINARY) == NANOARROW_OK);
        REQUIRE(ArrowSchemaSetName(variant->children[i], i == 0 ? "metadata" : "value") == NANOARROW_OK);
    }
    nanoarrow::UniqueBuffer metadata;
    REQUIRE(ArrowMetadataBuilderInit(metadata.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowMetadataBuilderAppend(metadata.get(),
                                       ArrowCharView("ARROW:extension:name"),
                                       ArrowCharView("arrow.parquet.variant")) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetMetadata(variant, reinterpret_cast<const char *>(metadata->data)) == NANOARROW_OK);
    const auto dtype = vortex::DataType::from_arrow(session, schema.get());
    const auto result = vortex::cudf::supported(dtype);
    CHECK_FALSE(result);
    CHECK(result.reason.find("extension") != std::string::npos);
}

TEST_CASE("Arrow unions are rejected at the C++ dtype import boundary", "[cudf][supported]") {
    vortex::Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    REQUIRE(ArrowSchemaAllocateChildren(schema.get(), 1) == NANOARROW_OK);
    auto *field = schema->children[0];
    ArrowSchemaInit(field);
    REQUIRE(ArrowSchemaSetTypeUnion(field, NANOARROW_TYPE_DENSE_UNION, 1) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetType(field->children[0], NANOARROW_TYPE_INT32) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(field, "union") == NANOARROW_OK);
    REQUIRE_THROWS_AS(vortex::DataType::from_arrow(session, schema.get()), vortex::VortexException);
}

TEST_CASE("cuDF dtype support checks nested fields and accepts exported types on CPU", "[cudf][supported]") {
    using namespace vortex;
    for (const auto &type : {dtype::null(),
                             dtype::boolean(true),
                             dtype::int8(),
                             dtype::int16(),
                             dtype::int32(),
                             dtype::int64(),
                             dtype::uint8(),
                             dtype::uint16(),
                             dtype::uint32(),
                             dtype::uint64(),
                             dtype::float32(),
                             dtype::float64(),
                             dtype::utf8(true),
                             dtype::decimal(38, 2),
                             temporal_dtype("tdD"),
                             temporal_dtype("tss:"),
                             temporal_dtype("tsm:"),
                             temporal_dtype("tsu:"),
                             temporal_dtype("tsn:UTC"),
                             dtype::list(dtype::int32(true)),
                             dtype::fixed_size_list(dtype::utf8(true), 2)}) {
        const auto result = vortex::cudf::supported(type);
        INFO(result.reason);
        REQUIRE(result);
        CHECK(result.reason.empty());
    }
    REQUIRE(
        vortex::cudf::supported(dtype::struct_({{"nested", dtype::struct_({{"x", dtype::int32()}}, true)}})));
    CHECK_FALSE(vortex::cudf::supported(dtype::list(dtype::float16())));
    CHECK_FALSE(vortex::cudf::supported(dtype::fixed_size_list(dtype::binary(), 2)));
    const auto nested =
        vortex::cudf::supported(dtype::struct_({{"outer", dtype::struct_({{"bad", dtype::binary()}})}}));
    CHECK_FALSE(nested);
    CHECK(nested.reason.find("outer") != std::string::npos);
    CHECK(nested.reason.find("bad") != std::string::npos);
}

TEST_CASE("cuDF dtype support rejects one-field structs over nullable structs on CPU", "[cudf][supported]") {
    using namespace vortex;
    const bool nullable_parent = GENERATE(false, true);
    const auto child = dtype::struct_({{"z", dtype::int32()}}, true);
    const auto parent = dtype::struct_({{"y", child}}, nullable_parent);
    for (const auto &type :
         {dtype::struct_({{"outer", parent}}),
          dtype::struct_({{"outer", dtype::struct_({{"a", parent}})}}),
          dtype::struct_({{"outer", dtype::struct_({{"a", parent}, {"w", dtype::int32()}})}})}) {
        vortex::Session session;
        const auto result = vortex::cudf::supported(session, type);
        CHECK_FALSE(result);
        CHECK(result.reason.find("one-field structs over nullable structs") != std::string::npos);
        CHECK(result.reason.find("outer") != std::string::npos);
    }
}

TEST_CASE("cuDF dtype support keeps struct validity controls on CPU", "[cudf][supported]") {
    using namespace vortex;
    const auto child = dtype::struct_({{"z", dtype::int32()}}, true);
    const auto parent = dtype::struct_({{"y", child}});
    for (const auto &type :
         {parent,
          dtype::struct_({{"outer", dtype::struct_({{"y", child}, {"w", dtype::int32()}}, true)}}),
          dtype::struct_({{"outer", dtype::struct_({{"y", dtype::struct_({{"z", dtype::int32()}})}})}}),
          dtype::struct_({{"outer", dtype::struct_({{"y", dtype::int32(true)}})}}),
          dtype::struct_({{"outer", dtype::list(parent)}}),
          dtype::struct_({{"outer", dtype::fixed_size_list(parent, 1)}}),
          dtype::struct_({{"outer", dtype::struct_({{"l", dtype::list(dtype::struct_({{"a", parent}}))}})}}),
          dtype::struct_({{"outer", dtype::fixed_size_list(dtype::struct_({{"a", parent}}), 1)}})}) {
        const auto result = vortex::cudf::supported(type);
        INFO(result.reason);
        CHECK(result);
    }
}

TEST_CASE("cuDF rejects default streams after CPU validation", "[cudf]") {
    const auto raw_stream = GENERATE(cudaStream_t {nullptr}, cudaStreamLegacy, cudaStreamPerThread);
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] { scan_partition(session, {.path = path.string()}, StreamView {raw_stream}, resource); },
        "explicit non-default");
}

TEST_CASE("cuDF validates projection even for empty splits before CUDA", "[cudf]") {
    const auto range = GENERATE(SplitRows {0, 0}, SplitRows {25, 26});
    const auto field = GENERATE(std::string {"missing"}, std::string(1, static_cast<char>(0xFF)));
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = range, .projection = {field}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        field == "missing" ? "projection field" : "invalid select names");
}

TEST_CASE("cuDF rejects duplicate projection names even for empty splits before CUDA", "[cudf]") {
    const auto range = GENERATE(SplitRows {0, 0}, SplitRows {25, 26});
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = range, .projection = {"age", "age"}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "Duplicate Vortex projection field");
}

TEST_CASE("cuDF partition paths check digits after the first hash in the filename", "[cudf]") {
    const auto filename = GENERATE(std::string {"x#2"},
                                   std::string {"x#2.vortex"},
                                   std::string {"dir#5/f.vortex"},
                                   std::string {"a#b#2"});
    vortex::Session session;
    auto original = vortex_test::write_sample(session);
    auto directory = vortex_test::TempPath::unique();
    REQUIRE(std::filesystem::create_directory(directory.path()));
    auto nested = vortex_test::TempPath {directory.path() / "dir#5"};
    REQUIRE(std::filesystem::create_directory(nested.path()));
    auto path = vortex_test::TempPath {directory.path() / filename};
    std::filesystem::rename(original.path(), path.path());
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = path.string(), .row_range = {{0, 0}}},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        filename == "x#2" ? "'#<digits>'" : "explicit non-default");
}

TEST_CASE("cuDF partition paths reject directories and unreadable files with Io before CUDA", "[cudf]") {
    const bool directory = GENERATE(false, true);
    vortex::Session session;
    auto path = directory ? vortex_test::TempPath::unique() : vortex_test::write_sample(session);
    if (directory) {
        REQUIRE(std::filesystem::create_directory(path.path()));
    } else {
        if (geteuid() == 0) {
            SKIP("root can read files regardless of mode bits");
        }
        std::filesystem::permissions(path.path(), std::filesystem::perms::none);
    }
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_partition(session,
                       {.path = path.string(), .row_range = {{0, 0}}},
                       StreamView {cudaStream_t {}},
                       resource);
        FAIL("Directories and unreadable files must throw even for an empty range");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::Io);
        CHECK(std::string(error.what()).find(path.string()) != std::string::npos);
    }
}

TEST_CASE("cuDF partition paths reject symlink targets with glob characters before CUDA", "[cudf]") {
    vortex::Session session;
    auto name = vortex_test::TempPath::unique();
    auto target = vortex_test::TempPath {name.string() + "[0]"};
    std::ofstream(target.path()) << "invalid Vortex file";
    auto link = vortex_test::TempPath::unique();
    std::filesystem::create_symlink(target.path(), link.path());
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_partition(session,
                       {.path = link.string(), .row_range = {{0, 0}}},
                       StreamView {cudaStream_t {}},
                       resource);
        FAIL("Resolved paths with glob characters must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::InvalidArgument);
        CHECK(std::string(error.what()).find(target.string()) != std::string::npos);
    }
}

TEST_CASE("cuDF rejects non-UTF-8 resolved paths including symlink targets before CUDA", "[cudf]") {
    const bool symlink = GENERATE(false, true);
    // Include malformed continuation, overlong, surrogate and out-of-range encodings too.
    const auto suffix = GENERATE(std::string {"\xff.vortex"},
                                 std::string {"\xc2.vortex"},
                                 std::string {"\xe0\x80\x80.vortex"},
                                 std::string {"\xed\xa0\x80.vortex"},
                                 std::string {"\xf4\x90\x80\x80.vortex"});
    vortex::Session session;
    auto original = vortex_test::write_sample(session);
    auto target = vortex_test::TempPath {original.string() + suffix};
    std::filesystem::rename(original.path(), target.path());
    auto link = vortex_test::TempPath::unique();
    if (symlink) {
        std::filesystem::create_symlink(target.path(), link.path());
    }
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session,
                           {.path = symlink ? link.string() : target.string()},
                           StreamView {cudaStream_t {}},
                           resource);
        },
        "must be UTF-8");
}

TEST_CASE("cuDF independent adopted sessions see rewritten file footers", "[cudf]") {
    auto path = vortex_test::TempPath::unique();
    const auto write = [&](const vortex::Session &session, int64_t count) {
        const auto array = fixture_array(session, count, false);
        auto writer = vortex::Writer::open(session, path.string(), array.dtype());
        writer.push(array);
        writer.finish();
    };
    {
        vortex::Session session;
        write(session, rows);
        const auto source = vortex::DataSource::open(session, {path.string()});
        REQUIRE(source.row_count().value() == rows);
    }
    auto independent = vortex::Session::adopt(vx_session_new());
    write(independent, block_rows);
    CHECK(vortex::DataSource::open(independent, {path.string()}).row_count().value() == block_rows);
}

TEST_CASE("cuDF missing local paths retain the IO error code before CUDA", "[cudf]") {
    vortex::Session session;
    auto path = vortex_test::TempPath::unique();
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_partition(session,
                       {.path = path.string(), .row_range = {{0, 0}}},
                       StreamView {cudaStream_t {}},
                       resource);
        FAIL("Missing files must throw, even for an empty row range");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::Io);
        CHECK(std::string(error.what()).find(path.string()) != std::string::npos);
    }
}

TEST_CASE("cuDF partition paths reject globs and invalid local inputs before CUDA", "[cudf]") {
    const auto input = GENERATE(std::string {},
                                std::string {"*.vortex"},
                                std::string {"data?.vortex"},
                                std::string {"data[0].vortex"},
                                std::string {"file:///tmp/data.vortex"},
                                std::string {"FILE:///tmp/data.vortex"},
                                std::string {"s3://b/data%2A.vortex"},
                                std::string {"s3://b/data%2a.vortex"},
                                std::string {"s3://b/data%3F.vortex"},
                                std::string {"s3://b/data%5B.vortex"},
                                std::string {"s3://b/data.vortex#2"},
                                std::string {"S3://b/dir/../data.vortex"},
                                std::string {"prefix/unsupported://data.vortex"},
                                std::string {"data\n.vortex"},
                                std::string {"data\t.vortex"},
                                std::string {"data\x7f.vortex"},
                                std::string {"data\0.vortex", 12});
    vortex::Session session;
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_partition(session,
                       {.path = input, .row_range = {{0, 0}}},
                       StreamView {cudaStream_t {}},
                       resource);
        FAIL("Invalid partition paths must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::InvalidArgument);
        CHECK(std::string(error.what()).size() > 0);
    }
}

TEST_CASE("cuDF data source failures preserve the C error category before CUDA", "[cudf]") {
    const bool remote = GENERATE(false, true);
    vortex::Session session;
    auto path = vortex_test::TempPath::unique();
    std::ofstream(path.path()) << "invalid Vortex file";
    const auto path_string = remote ? std::string {"unsupported://bucket/data.vortex"} : path.string();
    const auto view = vortex::detail::to_view(path_string);
    const vx_data_source_options options {&view, 1};
    vx_error *raw_error = nullptr;
    REQUIRE(vx_data_source_new(Access::c_ptr(session), &options, &raw_error) == nullptr);
    REQUIRE(raw_error != nullptr);
    const auto code = static_cast<vortex::ErrorCode>(vx_error_get_code(raw_error));
    const auto raw_message = vx_error_message(raw_error);
    const std::string message {raw_message.ptr, raw_message.len};
    vx_error_free(raw_error);
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_partition(session, {.path = path_string}, StreamView {cudaStream_t {}}, resource);
        FAIL("Data source failures must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == (remote ? vortex::ErrorCode::InvalidArgument : code));
        if (!remote) {
            CHECK(std::string(error.what()) == message);
        }
    }
}

TEST_CASE("cuDF date predicates construct and filter on the CPU", "[cudf]") {
    vortex::Session session;
    auto array = fixture_array(session, rows, true);
    auto path = vortex_test::TempPath::unique();
    auto writer = vortex::Writer::open(session, path.string(), array.dtype());
    writer.push(array);
    writer.finish();
    const auto filter = vortex::expr::gte(vortex::expr::col("date"), date_literal(session, day(12)));
    const auto source = vortex::DataSource::open(session, {path.string()});
    auto scan = source.scan({.filter = filter, .row_range = vortex::RowRange {4, 20}, .ordered = true});
    auto expected = sequence(12, 20);
    std::erase_if(expected, [](int64_t i) { return is_null(i, true); });
    size_t next = 0;
    while (auto partition = scan.next_partition()) {
        while (auto batch = partition->next()) {
            auto keys = batch->field("key32").values<int32_t>(session);
            for (size_t i = 0; i < keys.size(); ++i) {
                REQUIRE(next < expected.size());
                CHECK_FALSE(keys.is_null(i));
                CHECK(keys.values()[i] == expected[next++]);
            }
        }
    }
    CHECK(next == expected.size());
}

TEST_CASE("cuDF explicit-device construction rejects negative IDs on CPU", "[cudf][cpu][device]") {
    check_invalid_argument([] { vortex::cudf::make_session(-1); }, "nonnegative");
}

TEST_CASE("cuDF selected sessions validate empty scans and retained batch streams", "[cudf][gpu][device]") {
    int device_id = -1;
    REQUIRE(cudaGetDevice(&device_id) == cudaSuccess);
    auto session = vortex::cudf::make_session(device_id);
    auto path = write_fixture(session);
    TestStream stream;
    TestStream reader;
    rmm::mr::cuda_async_memory_resource resource;
    vortex::Session cpu_session;
    check_invalid_argument(
        [&] {
            scan_partition(cpu_session,
                           {.path = path.string(), .row_range = SplitRows {0, 0}},
                           stream.view(),
                           resource);
        },
        "no CUDA state");
    auto empty = scan_partition(session,
                                {.path = path.string(), .row_range = SplitRows {0, 0}},
                                stream.view(),
                                resource);
    CHECK(empty.empty());
    auto batches = scan_partition(session, {.path = path.string()}, stream.view(), resource);
    REQUIRE_FALSE(batches.empty());
    // Batch retains the selected session even when the original handle is replaced.
    session = vortex::Session {};
    for (auto const &batch : batches) {
        batch.wait_for_import(reader.view());
        auto copy = batch.to_table(reader.view(), resource);
        REQUIRE(copy->num_rows() == batch.view().num_rows());
        batch.record_reader_event(reader.view());
    }
}

TEST_CASE("cuDF scan retains all TPC-H types and nulls", "[cudf][gpu]") {
    const bool nullable = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, nullable);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches = scan_partition(session, {.path = path.string()}, stream.view(), resource);
    REQUIRE(batches.size() > 1);
    int64_t next = 0;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        check_values(table, sequence(next, next + table.num_rows()), nullable, stream.view());
        next += table.num_rows();
    }
    CHECK(next == rows);
}

TEST_CASE("cuDF validates export fields before returning empty splits", "[cudf][cpu]") {
    vortex::Session session;
    auto path = write_host_fixture(session);
    const auto source = vortex::DataSource::open(session, {path.string()});
    rmm::mr::cuda_memory_resource resource;
    vortex::cudf::SourcePartitionSpec spec {.row_range = SplitRows {0, 0}};
    const auto scan = [&] {
        vortex::cudf::scan_source_partition(source, spec, StreamView {cudaStream_t {}}, resource);
    };
    spec.decimal_export_fields = {{"name", 32}};
    check_invalid_argument(scan, "Invalid decimal export field: name");
    spec.decimal_export_fields.clear();
    spec.integer_export_fields = {{"value", 32, true}};
    check_invalid_argument(scan, "Invalid integer export field: value");
    spec.integer_export_fields.clear();
    spec.dictionary_export_fields = {"missing"};
    check_invalid_argument(scan, "Invalid dictionary export field: missing");
    spec.projection = {"key32"};
    spec.dictionary_export_fields = {"name"};
    check_invalid_argument(scan, "Invalid dictionary export field: name");
}

TEST_CASE("cuDF dictionary requests accept all or explicit projected fields", "[cudf][gpu]") {
    const bool all = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    const auto source = vortex::DataSource::open(session, {path.string()});
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    vortex::cudf::SourcePartitionSpec spec {};
    if (!all) {
        spec.projection = {"name"};
    }
    spec.dictionary_export_fields = {"name"};
    const auto batches = vortex::cudf::scan_source_partition(source, spec, stream.view(), resource);
    REQUIRE(batches.size() == 1);
    CHECK(batches.front().view().num_columns() == (all ? 8 : 1));
    CHECK(batches.front().view().num_rows() == block_rows);
    spec.row_range = SplitRows {0, 0};
    CHECK(vortex::cudf::scan_source_partition(source, spec, stream.view(), resource).empty());
}

TEST_CASE("cuDF rejects positive row counts without columns", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRUCT) == NANOARROW_OK);
    schema->flags = 0;
    nanoarrow::UniqueArray array;
    REQUIRE(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(array.get()) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishElement(array.get()) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishBuildingDefault(array.get(), nullptr) == NANOARROW_OK);
    const auto input = vortex::Array::from_arrow(session, array.get(), schema.get(), false);
    REQUIRE(input.size() == 1);
    auto path = write_blocks(session, input);
    const auto source = vortex::DataSource::open(session, {path.string()});
    REQUIRE(source.row_count().value() == 1);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    check_invalid_argument([&] { vortex::cudf::scan_source_partition(source, {}, stream.view(), resource); },
                           "row-count column");
}

TEST_CASE("cuDF scan projects columns in requested order", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"name", "key32"}},
                                  stream.view(),
                                  resource);
    int32_t next = 0;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        REQUIRE(table.num_columns() == 2);
        REQUIRE(table.column(0).type().id() == ::cudf::type_id::STRING);
        REQUIRE(table.column(1).type().id() == ::cudf::type_id::INT32);
        const auto names = strings(table.column(0), stream.view());
        const auto keys = download(table.column(1).data<int32_t>(), table.num_rows(), stream.view());
        for (int32_t i = 0; i < table.num_rows(); ++i, ++next) {
            CHECK(keys[i] == next);
            CHECK(names[i] == name(next));
        }
    }
    CHECK(next == rows);
}

TEST_CASE("cuDF defers owner destruction even after import completes", "[cudf][gpu][ownership]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    TestStream stream;
    import_allocations imports;
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"active"}},
                                  stream.view(),
                                  imports.resource);
    REQUIRE(batches.size() == 1);
    stream.synchronize();
    REQUIRE(imports.allocated.load() > imports.deallocated.load());
    imports.freed_on_creating_thread.store(false);
    batches.front().defer_release();
    batches.clear();
    Batch::drain_deferred_releases();
    CHECK(imports.deallocated.load() == imports.allocated.load());
    CHECK_FALSE(imports.freed_on_creating_thread.load());
}

TEST_CASE("cuDF zero-copy table handoff fences rebound column owners", "[cudf][gpu][ownership]") {
    const bool nullable = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, nullable);
    TestStream scan;
    TestStream first;
    TestStream second;
    import_allocations allocations;
    struct retirement_guard {
        ~retirement_guard() {
            Batch::drain_deferred_releases();
        }
    } retirement;
    auto batches = scan_partition(session, {.path = path.string()}, scan.view(), allocations.resource);
    REQUIRE_FALSE(batches.empty());
    auto batch = std::move(batches.front());
    batches.clear();
    Batch::drain_deferred_releases();
    const auto imported = batch.view();
    const bool separate_handoff = GENERATE(false, true);
    auto handoff = separate_handoff ? std::make_unique<TestStream>() : nullptr;
    const auto transfer = handoff ? handoff->view() : scan.view();
    auto table = std::move(batch).release_table(transfer);
    const auto aliases = [&](auto const &self, ::cudf::column_view a, ::cudf::column_view b) -> void {
        REQUIRE(a.type() == b.type());
        REQUIRE(a.size() == b.size());
        CHECK(a.head<uint8_t>() == b.head<uint8_t>());
        CHECK(a.null_mask() == b.null_mask());
        REQUIRE(a.num_children() == b.num_children());
        for (::cudf::size_type i = 0; i < a.num_children(); ++i) {
            self(self, a.child(i), b.child(i));
        }
    };
    for (::cudf::size_type i = 0; i < imported.num_columns(); ++i) {
        aliases(aliases, imported.column(i), table->view().column(i));
    }
    check_values(table->view(), sequence(0, table->num_rows()), nullable, transfer);
    synchronize_stream(transfer);
    auto columns = table->release();
    for (size_t i = 0; i < columns.size(); ++i) {
        columns[i] = ::cudf::rebind_stream(std::move(*columns[i]), i % 2 ? first.view() : second.view());
    }
    table = std::make_unique<::cudf::table>(std::move(columns));
    // No buffer uses the transient handoff stream after rebinding.
    handoff.reset();
    // BOOL Arrow import allocates a cuDF conversion; it belongs to the retained batch, too.
    REQUIRE(allocations.allocated.load() > allocations.deallocated.load());
    const auto before = allocations.deallocated.load();
    stream_gate first_gate(first.view());
    stream_gate second_gate(second.view());
    table.reset();
    CHECK(allocations.deallocated.load() == before);
    first_gate.release();
    first.synchronize();
    CHECK(allocations.deallocated.load() == before);
    second_gate.release();
    second.synchronize();
    Batch::drain_deferred_releases();
    CHECK(allocations.deallocated.load() == allocations.allocated.load());
    CHECK_FALSE(first_gate.timed_out());
    CHECK_FALSE(second_gate.timed_out());
}

TEST_CASE("cuDF row ranges include empty and out-of-file splits", "[cudf][gpu][output_batching]") {
    const auto policy =
        GENERATE(vortex::OutputBatchingPolicy::Default, vortex::OutputBatchingPolicy::NaturalBoundaries);
    using range_type = SplitRows;
    const auto range = GENERATE(range_type {3, 19},
                                range_type {0, 0},
                                range_type {7, 7},
                                range_type {20, 25},
                                range_type {24, 25},
                                range_type {24, 30},
                                range_type {25, 26});
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches =
        scan_partition(session,
                       {.path = path.string(), .row_range = range, .output_batching_policy = policy},
                       stream.view(),
                       resource);
    int64_t next = range.begin;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        check_values(table, sequence(next, next + table.num_rows()), false, stream.view());
        next += table.num_rows();
    }
    if (range.begin >= rows || range.begin == range.end) {
        CHECK(batches.empty());
    } else {
        CHECK(next == std::min<int64_t>(range.end, rows));
    }
}

TEST_CASE("cuDF partition specs preserve order across a requested row range", "[cudf][gpu]") {
    const bool clipped = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const SplitRows requested = clipped ? SplitRows {4, 20} : SplitRows {0, rows};
    // One C partition per file: multiple re-executable API splits use separate specs.
    const std::vector<PartitionSpec> splits {
        {.path = path.string(), .row_range = {{requested.begin, block_rows}}},
        {.path = path.string(), .row_range = {{block_rows, requested.end}}}};
    REQUIRE(splits.size() > 1);
    uint64_t next = requested.begin;
    for (const auto &spec : splits) {
        auto batches = scan_partition(session, spec, stream.view(), resource);
        REQUIRE_FALSE(batches.empty());
        for (const auto &batch : batches) {
            const auto table = batch.view();
            check_values(table, sequence(next, next + table.num_rows()), true, stream.view());
            next += table.num_rows();
        }
        CHECK(next == spec.row_range->end);
    }
    CHECK(next == requested.end);
    auto crossing =
        scan_partition(session, {.path = path.string(), .row_range = requested}, stream.view(), resource);
    REQUIRE(crossing.size() > 1);
    next = requested.begin;
    for (const auto &batch : crossing) {
        const auto table = batch.view();
        check_values(table, sequence(next, next + table.num_rows()), true, stream.view());
        next += table.num_rows();
    }
    CHECK(next == requested.end);
}

TEST_CASE("cuDF filters compare primitives and CPU fallback dates", "[cudf][gpu]") {
    const bool date_filter = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    vortex::Expression filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(12));
    if (date_filter) {
        filter = vortex::expr::gte(vortex::expr::col("date"), date_literal(session, day(12)));
    }
    auto batches = scan_partition(session,
                                  {.path = path.string(), .row_range = {{4, 20}}, .filter = filter},
                                  stream.view(),
                                  resource);
    auto expected = sequence(12, 20);
    std::erase_if(expected, [](int64_t i) { return is_null(i, true); });
    size_t next = 0;
    for (const auto &batch : batches) {
        const size_t n = batch.view().num_rows();
        REQUIRE(next + n <= expected.size());
        check_values(batch.view(),
                     {expected.begin() + next, expected.begin() + next + n},
                     true,
                     stream.view());
        next += n;
    }
    CHECK(next == expected.size());
}

TEST_CASE("cuDF decodes mixed dictionary and plain chunks", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches = scan_partition(session, {.path = VORTEX_CUDF_MIXED_FIXTURE}, stream.view(), resource);
    std::vector<int32_t> values;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        REQUIRE(table.num_columns() == 1);
        REQUIRE(table.column(0).type().id() == ::cudf::type_id::INT32);
        auto chunk = download(table.column(0).data<int32_t>(), table.num_rows(), stream.view());
        values.insert(values.end(), chunk.begin(), chunk.end());
    }
    CHECK(values == std::vector<int32_t> {20, 10, 20, 30, 10, 40});
}

TEST_CASE("cuDF filters can read columns omitted from projection", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const auto filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(12));
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"name", "price"}, .filter = filter},
                                  stream.view(),
                                  resource);
    int64_t next = 12;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        REQUIRE(table.num_columns() == 2);
        const auto names = strings(table.column(0), stream.view());
        const auto prices = download(table.column(1).data<int64_t>(), table.num_rows(), stream.view());
        for (int32_t i = 0; i < table.num_rows(); ++i, ++next) {
            CHECK(names[i] == name(next));
            CHECK(prices[i] == price(next));
        }
    }
    CHECK(next == rows);
}

TEST_CASE("cuDF filter binding errors retain the Vortex message", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const std::vector<vortex::Scalar> elements {vortex::scalar::of<int64_t>(12)};
    const auto list = vortex::scalar::list(vortex::dtype::int64(), elements);
    const auto filter = vortex::expr::in_list(vortex::expr::col("key32"), vortex::expr::lit(list));
    try {
        scan_partition(session, {.path = path.string(), .filter = filter}, stream.view(), resource);
        FAIL("Mismatched IN dtypes must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::Compute);
        CHECK(std::string(error.what()).find("does not match search value") != std::string::npos);
    }
}

TEST_CASE("cuDF empty files return no batches and errors throw", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, 0);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    CHECK(scan_partition(session, {.path = path.string()}, stream.view(), resource).empty());
    try {
        scan_partition(session, {.path = path.string() + ".missing"}, stream.view(), resource);
        FAIL("Missing files must throw");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::Io);
        CHECK(std::string(error.what()).size() > 0);
    }
    CHECK_THROWS_AS(
        scan_partition(session, {.path = path.string(), .row_range = {{2, 1}}}, stream.view(), resource),
        vortex::VortexException);
}

TEST_CASE("cuDF nullable Bool and single-column projections survive queued readers and copies",
          "[cudf][gpu]") {
    const bool move_assign = GENERATE(false, true);
    const bool single_column = GENERATE(false, true);
    auto session = vortex::cudf::make_session();
    auto input = fixture_array(session, rows, true);
    auto path = write_blocks(session, input);
    TestStream stream;
    TestStream reader_stream;
    TestStream copy_stream;
    TestStream second_copy_stream;
    rmm::mr::cuda_async_memory_resource resource;
    int32_t *raw_host = nullptr;
    REQUIRE(cudaMallocHost(reinterpret_cast<void **>(&raw_host), rows * sizeof(int32_t)) == cudaSuccess);
    const auto free_host = [](int32_t *ptr) {
        cudaFreeHost(ptr);
    };
    std::unique_ptr<int32_t, decltype(free_host)> host(raw_host, free_host);
    std::atomic<bool> finished {false};
    PartitionSpec spec {.path = path.string()};
    spec.projection =
        single_column ? std::vector<std::string> {"key32"} : std::vector<std::string> {"key32", "active"};
    auto batches = scan_partition(session, spec, stream.view(), resource);
    REQUIRE(batches.size() > 1);
    int64_t next = 0;
    for (const auto &batch : batches) {
        // The wait must precede every borrowed read on this second stream, including BOOL8 conversions.
        batch.wait_for_import(reader_stream.view());
        check_keys_and_bool(batch.view(), next, single_column, reader_stream.view());
        batch.record_reader_event(reader_stream.view());
        next += batch.view().num_rows();
    }
    CHECK(next == rows);
    auto owned = std::make_unique<Batch>(std::move(batches.front()));
    check_invalid_argument([&] { batches.front().view(); });
    const auto source = owned->view();
    const auto count = source.num_rows();
    auto copy = owned->to_table(copy_stream.view(), resource);
    cudaEvent_t raw_event = nullptr;
    REQUIRE(cudaEventCreateWithFlags(&raw_event, cudaEventDisableTiming) == cudaSuccess);
    const auto destroy_event = [](cudaEvent_t event) {
        cudaEventDestroy(event);
    };
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(destroy_event)> completion(raw_event,
                                                                                            destroy_event);
    REQUIRE(cudaEventRecord(completion.get(), copy_stream.value()) == cudaSuccess);
    // Query alone must make the first copy eligible for pruning. A test-side synchronization
    // would hide a missing synchronization in to_table from stream-ordered race tracking.
    const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
    for (;;) {
        const auto status = cudaEventQuery(completion.get());
        REQUIRE((status == cudaSuccess || status == cudaErrorNotReady));
        if (status == cudaSuccess) {
            break;
        }
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    stream_gate reader_gate(reader_stream.view());
    REQUIRE(cudaMemcpyAsync(host.get(),
                            source.column(0).data<int32_t>(),
                            count * sizeof(int32_t),
                            cudaMemcpyDeviceToHost,
                            reader_stream.value()) == cudaSuccess);
    mark_finished(reader_stream.view(), finished);
    owned->record_reader_event(reader_stream.view());
    // A different copy stream cannot synchronize the pruned copy on the first stream.
    auto second_copy = owned->to_table(second_copy_stream.view(), resource);
    REQUIRE(copy->view().column(0).data<int32_t>() != source.column(0).data<int32_t>());
    CHECK_FALSE(finished.load());
    std::jthread release_gates([&] { reader_gate.release(); });
    if (move_assign) {
        *owned = std::move(batches.back());
        check_invalid_argument([&] { batches.back().view(); });
    } else {
        owned.reset();
    }
    CHECK(finished.load());
    release_gates.join();
    CHECK_FALSE(reader_gate.timed_out());
    for (int32_t i = 0; i < count; ++i) {
        if (!is_null(i, true)) {
            CHECK(host.get()[i] == i);
        }
    }
    check_keys_and_bool(copy->view(), 0, single_column, copy_stream.view());
    check_keys_and_bool(second_copy->view(), 0, single_column, second_copy_stream.view());
}

namespace {
void check_gated_copy_lifetime(bool destroy_copy_stream) {
    INFO("destroy_copy_stream: " << destroy_copy_stream);
    std::atomic<const char *> stage {"creating the CUDA session and fixture"};
    std::jthread watchdog([&](std::stop_token stop) {
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
        while (!stop.stop_requested()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr,
                             "cuDF copy lifetime test timed out (destroy_copy_stream=%d) at stage: %s\n",
                             destroy_copy_stream,
                             stage.load());
                std::fflush(stderr);
                std::_Exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    const auto require_ready = [&](auto &&ready) {
        INFO("stage: " << stage.load());
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(10));
        while (!ready()) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    TestStream stream;
    TestStream gate_stream;
    test_event dependency;
    test_event copy_drained;
    rmm::mr::cuda_async_memory_resource resource;
    import_allocations imports;
    cudaEvent_t raw_event = nullptr;
    REQUIRE(cudaEventCreateWithFlags(&raw_event, cudaEventDisableTiming) == cudaSuccess);
    const auto destroy_event = [](cudaEvent_t event) {
        cudaEventDestroy(event);
    };
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(destroy_event)> completion(raw_event,
                                                                                            destroy_event);
    const auto event_ready = [&] {
        const auto status = cudaEventQuery(completion.get());
        REQUIRE((status == cudaSuccess || status == cudaErrorNotReady));
        return status == cudaSuccess;
    };
    std::vector<Batch> batches;
    std::unique_ptr<TestStream> copy_stream;
    std::unique_ptr<stream_gate> gate;
    std::unique_ptr<::cudf::table> copy;
    std::unique_ptr<::cudf::table> second_copy;
    std::atomic<bool> destruction_started {false};
    std::atomic<bool> destruction_finished {false};
    std::jthread destroy_batch;
    // Assertion unwinding must open the gate before joining or destroying any CUDA owner.
    // Drain after freeing the tables and import buffers so no callback or free crosses cases.
    struct cleanup {
        TestStream &stream;
        TestStream &gate_stream;
        test_event &copy_drained;
        std::unique_ptr<TestStream> &copy_stream;
        std::unique_ptr<stream_gate> &gate;
        std::unique_ptr<::cudf::table> &copy;
        std::unique_ptr<::cudf::table> &second_copy;
        std::vector<Batch> &batches;
        std::jthread &destroy_batch;
        ~cleanup() {
            if (gate) {
                gate->release();
            }
            if (destroy_batch.joinable()) {
                destroy_batch.join();
            }
            copy.reset();
            second_copy.reset();
            batches.clear();
            gate_stream.synchronize_no_throw();
            if (copy_stream) {
                copy_stream->synchronize_no_throw();
            } else {
                cudaEventSynchronize(copy_drained.get());
            }
            stream.synchronize_no_throw();
        }
    } cleanup_on_exit {stream,
                       gate_stream,
                       copy_drained,
                       copy_stream,
                       gate,
                       copy,
                       second_copy,
                       batches,
                       destroy_batch};
    stage = "scanning and importing the Bool batch";
    batches = scan_partition(session,
                             {.path = path.string(), .projection = {"active"}},
                             stream.view(),
                             imports.resource);
    REQUIRE(batches.size() == 1);
    REQUIRE(imports.allocated.load() == 1);
    // All producer/import callbacks must finish before the copy gate can occupy a callback worker.
    stage = "synchronizing import completion before gating the copy";
    stream.synchronize();
    stage = "creating the copy stream";
    copy_stream = std::make_unique<TestStream>();
    stage = "queueing the copy gate";
    // The callback stays on a test-owned live stream, even if copy_stream is destroyed.
    gate = std::make_unique<stream_gate>(gate_stream.view());
    REQUIRE(cudaEventRecord(dependency.get(), gate_stream.value()) == cudaSuccess);
    REQUIRE(cudaStreamWaitEvent(copy_stream->value(), dependency.get(), 0) == cudaSuccess);
    stage = "queueing the first gated copy";
    copy = batches.front().to_table(copy_stream->view(), resource);
    stage = "recording the first gated copy's observer event";
    REQUIRE(cudaEventRecord(completion.get(), copy_stream->value()) == cudaSuccess);
    // The second copy's fence also covers the observer event, making its release-time status definite.
    stage = "queueing the second gated copy";
    second_copy = batches.front().to_table(copy_stream->view(), resource);
    imports.reader_finished = completion.get();
    REQUIRE(cudaEventQuery(completion.get()) == cudaErrorNotReady);
    REQUIRE(imports.deallocated.load() == 0);
    if (destroy_copy_stream) {
        // Queue table frees on their live allocation stream, then destroy it with work pending.
        // The cross-stream gate has no callback on the destroyed stream.
        stage = "destroying the copy stream with its copy and frees still pending";
        copy.reset();
        second_copy.reset();
        REQUIRE(cudaEventRecord(copy_drained.get(), copy_stream->value()) == cudaSuccess);
        copy_stream.reset();
        REQUIRE(cudaEventQuery(completion.get()) == cudaErrorNotReady);
        CHECK(imports.deallocated.load() == 0);
    }
    stage = "starting batch destruction";
    destroy_batch = std::jthread([&, owned = std::move(batches)]() mutable {
        destruction_started.store(true);
        owned.clear();
        destruction_finished.store(true);
    });
    require_ready([&] { return destruction_started.load(); });
    // Removing state::~state's copy-event synchronization releases the Bool import here.
    stage = "observing retained buffers while the copy is blocked";
    std::this_thread::sleep_for(test_timeout(std::chrono::seconds(1)) / 10);
    CHECK_FALSE(destruction_finished.load());
    CHECK(imports.deallocated.load() == 0);
    CHECK(cudaEventQuery(completion.get()) == cudaErrorNotReady);

    stage = "opening the copy gate";
    gate->release();
    stage = "waiting for copy completion";
    require_ready(event_ready);
    stage = "waiting for batch destruction and buffer release";
    require_ready([&] { return destruction_finished.load(); });
    destroy_batch.join();
    CHECK_FALSE(gate->timed_out());
    CHECK(imports.deallocated.load() == 1);
    CHECK(imports.reader_status_at_release.load() == cudaSuccess);
    CHECK(imports.free_status.load() == cudaSuccess);
    REQUIRE(cudaEventRecord(completion.get(), stream.value()) == cudaSuccess);
    stage = "waiting for the asynchronous import buffer free";
    require_ready(event_ready);
    if (copy) {
        const auto values = download(copy->view().column(0).data<int8_t>(), block_rows, copy_stream->view());
        for (int64_t i = 0; i < block_rows; ++i) {
            CHECK(values[i] == static_cast<int8_t>(i % 3 != 0));
        }
    }
    stage = "freeing copied tables and draining all test streams";
    copy.reset();
    second_copy.reset();
    if (copy_stream) {
        copy_stream->synchronize();
    }
    gate_stream.synchronize();
    if (destroy_copy_stream) {
        REQUIRE(cudaEventSynchronize(copy_drained.get()) == cudaSuccess);
    }
    stream.synchronize();
    stage = "cleaning up the drained test resources";
}
} // namespace

TEST_CASE("cuDF copies retain import buffers until gated copy work completes", "[cudf][gpu]") {
    check_gated_copy_lifetime(false);
}

// Under compute-sanitizer, host callbacks are serialized; destroying a stream with pending
// work deadlocks against this test's own gate. Keep this case in the normal GPU CTest suite.
TEST_CASE("cuDF copies retain import buffers after destroying a pending copy stream",
          "[cudf][gpu][sanitizer-unsafe]") {
    check_gated_copy_lifetime(true);
}

TEST_CASE("cuDF concurrent copies record events on their calling threads", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto input = fixture_array(session, rows, true);
    auto path = write_blocks(session, input);
    TestStream stream;
    TestStream first_stream;
    TestStream second_stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches =
        scan_partition(session, {.path = path.string(), .projection = {"key32"}}, stream.view(), resource);
    const auto &batch = batches.front();
    const auto count = batch.view().num_rows();
    std::unique_ptr<::cudf::table> first;
    std::unique_ptr<::cudf::table> second;
    std::exception_ptr first_error;
    std::exception_ptr second_error;
    auto copy_on = [&](StreamView target, auto &result, auto &error) {
        try {
            if (cudaSetDevice(0) != cudaSuccess) {
                throw std::runtime_error("Cannot select CUDA device 0");
            }
            result = batch.to_table(target, resource);
        } catch (...) {
            error = std::current_exception();
        }
    };
    std::jthread first_thread([&] { copy_on(first_stream.view(), first, first_error); });
    std::jthread second_thread([&] { copy_on(second_stream.view(), second, second_error); });
    first_thread.join();
    second_thread.join();
    if (first_error) {
        std::rethrow_exception(first_error);
    }
    if (second_error) {
        std::rethrow_exception(second_error);
    }
    batches.clear();
    check_keys_and_bool(first->view(), 0, true, first_stream.view());
    check_keys_and_bool(second->view(), 0, true, second_stream.view());
    CHECK(first->num_rows() == count);
    CHECK(second->num_rows() == count);
}

TEST_CASE("cuDF copies and import waits reject default streams without retaining owners", "[cudf][gpu]") {
    const auto raw_stream = GENERATE(cudaStream_t {nullptr}, cudaStreamLegacy, cudaStreamPerThread);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    TestStream stream;
    import_allocations imports;
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"active"}},
                                  stream.view(),
                                  imports.resource);
    REQUIRE(batches.size() == 1);
    REQUIRE(imports.allocated.load() == 1);
    check_invalid_argument([&] { batches.front().to_table(StreamView {raw_stream}, imports.resource); });
    check_invalid_argument([&] { batches.front().wait_for_import(StreamView {raw_stream}); });
    CHECK(imports.deallocated.load() == 0);
    batches.clear();
    CHECK(imports.deallocated.load() == 1);
    CHECK(imports.free_status.load() == cudaSuccess);
    stream.synchronize();
    CHECK(imports.deallocated.load() == 1);
    CHECK(cudaGetLastError() == cudaSuccess);
}

TEST_CASE("cuDF local paths preserve literal percent, hash, and scheme-shaped names", "[cudf]") {
    const auto suffix = GENERATE(std::string {"%2A#literal"}, std::string {"s3:data"}, std::string {"é-€-𐐀"});
    vortex::Session session;
    auto original = vortex_test::write_sample(session);
    auto path = vortex_test::TempPath {original.string() + suffix};
    std::filesystem::rename(original.path(), path.path());
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument(
        [&] { scan_partition(session, {.path = path.string()}, StreamView {cudaStream_t {}}, resource); },
        "explicit non-default");
}

TEST_CASE("cuDF nullable-root fixture preserves root nulls and non-null child payloads", "[cudf]") {
    vortex::Session session;
    const auto source = vortex::DataSource::open(session, {VORTEX_CUDF_NULLABLE_ROOT_FIXTURE});
    REQUIRE(source.row_count().value() == 4);
    CHECK(source.dtype().nullable());
    CHECK_FALSE(source.dtype().fields().front().dtype.nullable());
    auto scan = source.scan();
    auto partition = scan.next_partition();
    REQUIRE(partition.has_value());
    auto batch = partition->next();
    REQUIRE(batch.has_value());
    CHECK(batch->null_count(session) == 1);
    CHECK(batch->field("key").null_count(session) == 0);
}

TEST_CASE("cuDF rejects struct roots with null rows before import", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    check_invalid_argument(
        [&] {
            scan_partition(session, {.path = VORTEX_CUDF_NULLABLE_ROOT_FIXTURE}, stream.view(), resource);
        },
        "struct roots with null rows");
    stream.synchronize();
}

TEST_CASE("cuDF filters are validated on empty splits", "[cudf][gpu]") {
    const int split = GENERATE(0, 1, 2, 3);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, split == 3 ? 0 : rows);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const std::vector<vortex::Scalar> elements {vortex::scalar::of<int64_t>(12)};
    const auto list = vortex::scalar::list(vortex::dtype::int64(), elements);
    PartitionSpec spec {.path = path.string(),
                        .filter = vortex::expr::in_list(vortex::expr::col("key32"), vortex::expr::lit(list))};
    if (split != 3) {
        spec.row_range = split == 0 ? SplitRows {0, 0} : (split == 1 ? SplitRows {8, 8} : SplitRows {25, 26});
    }
    try {
        scan_partition(session, spec, stream.view(), resource);
        FAIL("Mismatched IN dtypes must throw even on empty splits");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == vortex::ErrorCode::Compute);
        CHECK(std::string(error.what()).find("does not match search value") != std::string::npos);
    }
    spec.filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(12));
    CHECK(scan_partition(session, spec, stream.view(), resource).empty());
}

TEST_CASE("cuDF decimal, string, IN, and validity filters preserve expected rows", "[cudf][gpu]") {
    const int predicate = GENERATE(0, 1, 2, 3, 4);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    vortex::Expression filter = vortex::expr::is_not_null(vortex::expr::col("active"));
    auto expected = sequence(4, 20);
    std::erase_if(expected, [predicate](int64_t i) {
        if (is_null(i, true)) {
            return true;
        }
        switch (predicate) {
        case 0:
            return i < 8 || i > 17;
        case 1:
            return i != 8;
        case 2:
            return i % 3 != 0 && i != 8;
        case 3:
            return i != 4 && i != 9 && i != 19;
        default:
            return false;
        }
    });
    if (predicate == 0) {
        const std::vector<vortex::Expression> bounds {
            vortex::expr::gte(vortex::expr::col("price"),
                              vortex::expr::lit(vortex::scalar::decimal<int64_t>(price(8), 15, 2))),
            vortex::expr::lte(vortex::expr::col("price"),
                              vortex::expr::lit(vortex::scalar::decimal<int64_t>(price(17), 15, 2)))};
        filter = vortex::expr::and_all(bounds);
    } else if (predicate == 1) {
        filter = vortex::expr::eq(vortex::expr::col("name"), vortex::expr::lit<std::string_view>(name(8)));
    } else if (predicate == 2) {
        const auto dtype = vortex::dtype::utf8(vortex::dtype::Nullable);
        const std::vector<vortex::Scalar> elements {vortex::scalar::of<std::string_view>(""),
                                                    vortex::scalar::of<std::string_view>(name(8)),
                                                    vortex::scalar::null(dtype)};
        filter = vortex::expr::in_list(vortex::expr::col("name"),
                                       vortex::expr::lit(vortex::scalar::list(dtype, elements)));
    } else if (predicate == 3) {
        const auto dtype = vortex::dtype::int64(vortex::dtype::Nullable);
        const std::vector<vortex::Scalar> elements {vortex::scalar::of<int64_t>(10000000004LL),
                                                    vortex::scalar::of<int64_t>(10000000006LL),
                                                    vortex::scalar::of<int64_t>(10000000009LL),
                                                    vortex::scalar::of<int64_t>(10000000019LL),
                                                    vortex::scalar::null(dtype)};
        filter = vortex::expr::in_list(vortex::expr::col("key64"),
                                       vortex::expr::lit(vortex::scalar::list(dtype, elements)));
    }
    auto batches = scan_partition(session,
                                  {.path = path.string(), .row_range = {{4, 20}}, .filter = filter},
                                  stream.view(),
                                  resource);
    size_t next = 0;
    for (const auto &batch : batches) {
        const auto table = batch.view();
        const auto count = table.num_rows();
        REQUIRE(next + count <= expected.size());
        check_values(table, {expected.begin() + next, expected.begin() + next + count}, true, stream.view());
        next += count;
    }
    CHECK(next == expected.size());
}

TEST_CASE("cuDF second-stream reads retain buffers until gated consumer work completes", "[cudf][gpu]") {
    const vortex::cudf::TransferOptions transfer {.require_gpu_decode = true};
    const bool wait_before_read = GENERATE(false, true);
    const bool deferred = GENERATE(false, true);
    CAPTURE(deferred, wait_before_read);
    std::atomic<const char *> stage {"creating the CUDA session and fixture"};
    // Fatal assertions can enter CUDA cleanup or join the destruction thread. Bound those paths too.
    std::jthread watchdog([&](std::stop_token stop) {
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
        while (!stop.stop_requested()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr,
                             "cuDF second-stream lifetime test timed out at stage: %s\n",
                             stage.load());
                std::fflush(stderr);
                std::_Exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    const auto require_ready = [&](auto &&ready) {
        INFO("stage: " << stage.load());
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(10));
        while (!ready()) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    stage = "allocating test streams, completion event and pinned destination";
    TestStream stream;
    TestStream reader_stream;
    import_allocations imports;
    cudaEvent_t raw_event = nullptr;
    REQUIRE(cudaEventCreateWithFlags(&raw_event, cudaEventDisableTiming) == cudaSuccess);
    const auto destroy_event = [](cudaEvent_t event) {
        cudaEventDestroy(event);
    };
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(destroy_event)> completion(raw_event,
                                                                                            destroy_event);
    const auto event_ready = [&] {
        const auto status = cudaEventQuery(completion.get());
        REQUIRE((status == cudaSuccess || status == cudaErrorNotReady));
        return status == cudaSuccess;
    };
    int8_t *raw_host = nullptr;
    REQUIRE(cudaMallocHost(reinterpret_cast<void **>(&raw_host), block_rows) == cudaSuccess);
    const auto free_host = [](int8_t *ptr) {
        cudaFreeHost(ptr);
    };
    std::unique_ptr<int8_t, decltype(free_host)> host(raw_host, free_host);
    stage = "scanning and importing the Bool batch";
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"active"}},
                                  stream.view(),
                                  imports.resource,
                                  transfer);
    REQUIRE(batches.size() == 1);
    REQUIRE(imports.allocated.load() == 1);
    // Finish producer/import work before any host callback is gated; CUDA may serialize callbacks.
    REQUIRE(cudaEventRecord(completion.get(), stream.value()) == cudaSuccess);
    stage = "waiting for import completion before gating the consumer";
    require_ready(event_ready);
    stream.synchronize(); // Host ordering lets the post-read-only case safely skip wait_for_import.
    auto &batch = batches.front();
    if (deferred) {
        batch.defer_release();
    }
    stage = "waiting for import on the second stream and queueing its gated read";
    if (wait_before_read) {
        batch.wait_for_import(reader_stream.view());
    }
    stream_gate gate(reader_stream.view());
    std::atomic<bool> destruction_started {false};
    std::atomic<bool> destruction_finished {false};
    std::jthread destroy_batch;
    struct cleanup {
        stream_gate &gate;
        std::jthread &destroy_batch;
        std::vector<Batch> &batches;
        TestStream &stream;
        TestStream &reader_stream;
        ~cleanup() {
            gate.release();
            if (destroy_batch.joinable()) {
                destroy_batch.join();
            }
            batches.clear();
            reader_stream.synchronize_no_throw();
            stream.synchronize_no_throw();
            Batch::drain_deferred_releases();
        }
    } cleanup_on_exit {gate, destroy_batch, batches, stream, reader_stream};
    REQUIRE(cudaMemcpyAsync(host.get(),
                            batch.view().column(0).data<int8_t>(),
                            block_rows,
                            cudaMemcpyDeviceToHost,
                            reader_stream.value()) == cudaSuccess);
    REQUIRE(cudaEventRecord(completion.get(), reader_stream.value()) == cudaSuccess);
    // With wait_before_read=false, removing register_reader from record_reader_event
    // makes destruction release the import while this reader is still behind the gate.
    batch.record_reader_event(reader_stream.view());
    imports.reader_finished = completion.get();
    REQUIRE(cudaEventQuery(completion.get()) == cudaErrorNotReady);
    REQUIRE(imports.deallocated.load() == 0);

    stage = "starting batch destruction with the consumer gate closed";
    destroy_batch = std::jthread([&, owned = std::move(batches)]() mutable {
        destruction_started.store(true);
        owned.clear();
        destruction_finished.store(true);
    });
    // Open the latch before joining on assertion unwinding, while streams and buffers still live.
    release_gate_on_exit release_on_exit {gate};
    require_ready([&] { return destruction_started.load(); });
    stage = "observing retained buffers while the second-stream read is blocked";
    std::this_thread::sleep_for(test_timeout(std::chrono::seconds(1)) / 10);
    if (deferred) {
        require_ready([&] { return destruction_finished.load(); });
    } else {
        CHECK_FALSE(destruction_finished.load());
    }
    CHECK(imports.deallocated.load() == 0);
    CHECK(cudaEventQuery(completion.get()) == cudaErrorNotReady);

    stage = "releasing the consumer gate and waiting for the read event";
    gate.release();
    require_ready(event_ready);
    stage = "waiting for batch destruction and buffer release";
    require_ready([&] { return destruction_finished.load(); });
    destroy_batch.join();
    if (deferred) {
        Batch::drain_deferred_releases();
    }
    CHECK_FALSE(gate.timed_out());
    require_ready([&] { return imports.deallocated.load() == 1; });
    CHECK(imports.reader_status_at_release.load() == cudaSuccess);
    CHECK(imports.free_status.load() == cudaSuccess);
    // Drain the asynchronous free without an unbounded stream synchronization.
    REQUIRE(cudaEventRecord(completion.get(), stream.value()) == cudaSuccess);
    stage = "waiting for the asynchronous buffer free";
    require_ready(event_ready);
    stage = "checking the second-stream read values";
    for (int64_t i = 0; i < block_rows; ++i) {
        CHECK(host.get()[i] == static_cast<int8_t>(i % 3 != 0));
    }
    reader_stream.synchronize();
    stream.synchronize();
    stage = "cleaning up the test resources";
}

TEST_CASE("cuDF import owners release once or stay retained after ordering failures",
          "[cudf][gpu][ordering-failure]") {
    const int failure = GENERATE(0, 1, 2);
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    TestStream stream;
    TestStream reader_stream;
    import_allocations imports;
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"active"}},
                                  stream.view(),
                                  imports.resource);
    REQUIRE(batches.size() == 1);
    REQUIRE(imports.allocated.load() == 1);
    REQUIRE(imports.deallocated.load() == 0);
    batches.front().wait_for_import(reader_stream.view());
    const auto values =
        download(batches.front().view().column(0).data<int8_t>(), block_rows, reader_stream.view());
    for (int64_t i = 0; i < block_rows; ++i) {
        CHECK(values[i] == static_cast<int8_t>(i % 3 != 0));
    }
    batches.front().record_reader_event(reader_stream.view());
    if (failure == 1) {
        const auto raw_stream = GENERATE(cudaStream_t {nullptr}, cudaStreamLegacy, cudaStreamPerThread);
        // The post-read hook must retain owners even if validation rejects the supplied stream.
        check_invalid_argument([&] { batches.front().record_reader_event(StreamView {raw_stream}); });
    }
    if (failure == 2) {
        REQUIRE(cudaStreamBeginCapture(reader_stream.value(), cudaStreamCaptureModeRelaxed) == cudaSuccess);
    }
    batches.clear(); // A captured completion event cannot be synchronized; cleanup must retain buffers.
    CHECK(imports.deallocated.load() == (failure == 0 ? 1 : 0));
    CHECK(imports.free_status.load() == cudaSuccess);
    if (failure == 2) {
        cudaGraph_t graph = nullptr;
        const auto status = cudaStreamEndCapture(reader_stream.value(), &graph);
        CHECK((status == cudaSuccess || status == cudaErrorStreamCaptureInvalidated));
        if (graph != nullptr) {
            CHECK(cudaGraphDestroy(graph) == cudaSuccess);
        }
        cudaGetLastError();
    }
    // An ordering error must not poison subsequent CUDA work or terminate the process.
    void *scratch = nullptr;
    REQUIRE(cudaMallocAsync(&scratch, 32, reader_stream.value()) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(scratch, 0, 32, reader_stream.value()) == cudaSuccess);
    REQUIRE(cudaFreeAsync(scratch, reader_stream.value()) == cudaSuccess);
    reader_stream.synchronize();
    stream.synchronize();
    CHECK(imports.deallocated.load() == (failure == 0 ? 1 : 0));
}

TEST_CASE("cuDF fully filtered chunks yield no batches", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    // The first two stored blocks contribute no output, and no zero-row Batch is returned.
    const auto filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(16));
    auto batches =
        scan_partition(session, {.path = path.string(), .filter = filter}, stream.view(), resource);
    REQUIRE(batches.size() == 1);
    check_values(batches.front().view(), sequence(16, rows), false, stream.view());
    const auto exclude_all = vortex::expr::gt(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(100));
    CHECK(scan_partition(session, {.path = path.string(), .filter = exclude_all}, stream.view(), resource)
              .empty());
}

TEST_CASE("cuDF decodes mixed dictionary and plain string chunks", "[cudf][gpu]") {
    auto session = vortex::cudf::make_session();
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches =
        scan_partition(session, {.path = VORTEX_CUDF_MIXED_STRINGS_FIXTURE}, stream.view(), resource);
    REQUIRE(batches.size() == 2);
    std::vector<std::string> values;
    for (const auto &batch : batches) {
        REQUIRE(batch.view().num_columns() == 1);
        REQUIRE(batch.view().column(0).type().id() == ::cudf::type_id::STRING);
        auto chunk = strings(batch.view().column(0), stream.view());
        values.insert(values.end(), chunk.begin(), chunk.end());
    }
    CHECK(values == std::vector<std::string> {"dictionary-value-β",
                                              "dictionary-value-α",
                                              "dictionary-value-β",
                                              "plain-value-γ",
                                              "dictionary-value-α",
                                              ""});
}

TEST_CASE("cuDF concurrent scans and copies share one session", "[cudf][gpu]") {
    constexpr size_t workers = 4;
    // Bound barrier waits, CUDA synchronization, and joins on assertion/exception paths.
    std::jthread watchdog([](std::stop_token stop) {
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
        while (!stop.stop_requested()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "cuDF shared-session concurrency test timed out\n");
                std::fflush(stderr);
                std::_Exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    std::barrier start(static_cast<std::ptrdiff_t>(workers));
    std::array<std::vector<int32_t>, workers> results;
    std::array<std::exception_ptr, workers> errors;
    std::vector<std::jthread> threads;
    for (size_t worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&, worker] {
            // Reach the barrier even if thread-local CUDA setup fails.
            const auto status = cudaSetDevice(0);
            start.arrive_and_wait();
            try {
                if (status != cudaSuccess) {
                    throw std::runtime_error(cudaGetErrorString(status));
                }
                TestStream stream;
                TestStream copy_stream;
                rmm::mr::cuda_async_memory_resource resource;
                for (int repeat = 0; repeat < 3; ++repeat) {
                    const auto begin = static_cast<uint64_t>(worker * 4);
                    auto batches =
                        scan_partition(session,
                                       {.path = path.string(),
                                        .row_range = {{begin, begin + 8}},
                                        .projection = {"key32"},
                                        .filter = vortex::expr::is_not_null(vortex::expr::col("key32"))},
                                       stream.view(),
                                       resource);
                    for (const auto &batch : batches) {
                        auto copy = batch.to_table(copy_stream.view(), resource);
                        const auto column = copy->view().column(0);
                        std::vector<int32_t> host(column.size());
                        const auto status = cudaMemcpyAsync(host.data(),
                                                            column.data<int32_t>(),
                                                            host.size() * sizeof(int32_t),
                                                            cudaMemcpyDeviceToHost,
                                                            copy_stream.value());
                        if (status != cudaSuccess) {
                            throw std::runtime_error(cudaGetErrorString(status));
                        }
                        copy_stream.synchronize();
                        results[worker].insert(results[worker].end(), host.begin(), host.end());
                    }
                    batches.clear();
                    copy_stream.synchronize();
                    stream.synchronize();
                }
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    for (size_t worker = 0; worker < workers; ++worker) {
        if (errors[worker]) {
            std::rethrow_exception(errors[worker]);
        }
        std::vector<int32_t> expected;
        for (int repeat = 0; repeat < 3; ++repeat) {
            for (int64_t i = worker * 4; i < static_cast<int64_t>(worker * 4 + 8); ++i) {
                if (!is_null(i, true)) {
                    expected.push_back(static_cast<int32_t>(i));
                }
            }
        }
        CHECK(results[worker] == expected);
    }
}

TEST_CASE("cuDF partial copy failures fence reads before releasing import buffers", "[cudf][gpu]") {
    std::atomic<const char *> stage {"initializing"};
    std::jthread watchdog([&](std::stop_token stop) {
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(30));
        while (!stop.stop_requested()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "cuDF partial-copy test timed out at stage: %s\n", stage.load());
                std::fflush(stderr);
                std::_Exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    const auto require_ready = [&](auto &&ready) {
        INFO("stage: " << stage.load());
        const auto deadline = std::chrono::steady_clock::now() + test_timeout(std::chrono::seconds(10));
        while (!ready()) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, block_rows);
    TestStream stream;
    TestStream copy_stream;
    import_allocations imports;
    test_event partial_read;
    std::atomic<size_t> allocations {0};
    std::atomic<size_t> frees {0};
    std::atomic<cudaError_t> free_status {cudaSuccess};
    auto failing_resource = make_callback_resource(
        [&](size_t bytes, cudaStream_t target) -> void * {
            if (++allocations == 2) {
                // The first column has submitted its copy before the next column allocates.
                // The production catch-path fence must cover this observer event too.
                const auto status = cudaEventRecord(partial_read.get(), target);
                if (status != cudaSuccess) {
                    throw std::runtime_error(cudaGetErrorString(status));
                }
                throw std::bad_alloc();
            }
            void *ptr = nullptr;
            const auto status = cudaMallocAsync(&ptr, bytes, target);
            if (status != cudaSuccess) {
                throw std::runtime_error(cudaGetErrorString(status));
            }
            return ptr;
        },
        [&](void *ptr, cudaStream_t target) noexcept {
            ++frees;
            free_status.store(cudaFreeAsync(ptr, target));
        });
    auto batches = scan_partition(session,
                                  {.path = path.string(), .projection = {"active", "key32"}},
                                  stream.view(),
                                  imports.resource);
    REQUIRE(batches.size() == 1);
    REQUIRE(imports.allocated.load() == 1);
    stream.synchronize();
    stream_gate gate(copy_stream.view());
    std::atomic<bool> destruction_started {false};
    std::atomic<bool> destruction_finished {false};
    std::jthread destroy_batch;
    struct cleanup {
        stream_gate &gate;
        std::jthread &destroy_batch;
        std::vector<Batch> &batches;
        TestStream &stream;
        TestStream &copy_stream;
        ~cleanup() {
            gate.release();
            if (destroy_batch.joinable()) {
                destroy_batch.join();
            }
            batches.clear();
            copy_stream.synchronize_no_throw();
            stream.synchronize_no_throw();
        }
    } cleanup_on_exit {gate, destroy_batch, batches, stream, copy_stream};
    stage = "submitting the partially failing copy";
    CHECK_THROWS_AS(batches.front().to_table(copy_stream.view(), failing_resource), std::bad_alloc);
    REQUIRE(allocations.load() == 2);
    REQUIRE(frees.load() == 1);
    REQUIRE(cudaEventQuery(partial_read.get()) == cudaErrorNotReady);
    imports.reader_finished = partial_read.get();
    stage = "destroying the batch with the partial read pending";
    destroy_batch = std::jthread([&, owned = std::move(batches)]() mutable {
        destruction_started.store(true);
        owned.clear();
        destruction_finished.store(true);
    });
    require_ready([&] { return destruction_started.load(); });
    // Removing ordered(state_->finish_copy(stream)) from to_table's catch path leaves
    // an unrecorded event: destruction then frees the import before this gated read.
    std::this_thread::sleep_for(test_timeout(std::chrono::seconds(1)) / 10);
    CHECK_FALSE(destruction_finished.load());
    CHECK(imports.deallocated.load() == 0);
    CHECK(cudaEventQuery(partial_read.get()) == cudaErrorNotReady);
    stage = "draining the gate and destructor";
    gate.release();
    require_ready([&] { return destruction_finished.load(); });
    destroy_batch.join();
    CHECK_FALSE(gate.timed_out());
    CHECK(imports.deallocated.load() == 1);
    CHECK(imports.reader_status_at_release.load() == cudaSuccess);
    CHECK(imports.free_status.load() == cudaSuccess);
    CHECK(free_status.load() == cudaSuccess);
    copy_stream.synchronize();
    stream.synchronize();
}

TEST_CASE("cuDF dtype support rejects zero-width fixed-size lists before CUDA", "[cudf][supported]") {
    using namespace vortex;
    const auto zero = dtype::fixed_size_list(dtype::int32(), 0);
    for (const auto &type : {zero, dtype::struct_({{"nested", zero}}), dtype::list(zero)}) {
        const auto result = vortex::cudf::supported(type);
        CHECK_FALSE(result);
        CHECK(result.reason.find("fixed-size-list width") != std::string::npos);
    }
    CHECK(vortex::cudf::supported(dtype::fixed_size_list(dtype::int32(), 1)));
}

TEST_CASE("cuDF dtype support rejects zero-field nested structs before CUDA", "[cudf][supported]") {
    using namespace vortex;
    Session session;
    const auto empty = dtype::struct_({});
    CHECK(vortex::cudf::supported(session, empty));
    for (const auto &type :
         {dtype::struct_({{"c", empty}}), dtype::list(empty), dtype::fixed_size_list(empty, 1)}) {
        const auto result = vortex::cudf::supported(session, type);
        CHECK_FALSE(result);
        CHECK(result.reason.find("zero-field nested struct") != std::string::npos);
    }
}

TEST_CASE("cuDF dtype support rejects duplicate root names before CUDA", "[cudf][supported]") {
    using namespace vortex;
    for (const auto name : {"a", ""}) {
        const auto result =
            vortex::cudf::supported(dtype::struct_({{name, dtype::int32()}, {name, dtype::int64()}}));
        CHECK_FALSE(result);
        CHECK(result.reason.find("duplicate root field name '" + std::string(name) + "'") !=
              std::string::npos);
    }
    CHECK(vortex::cudf::supported(dtype::struct_({{"a", dtype::int32()}, {"A", dtype::int64()}})));
    const auto duplicate_nested = dtype::struct_({{"", dtype::int32()}, {"", dtype::int64()}});
    CHECK(vortex::cudf::supported(dtype::list(duplicate_nested)));
    CHECK(vortex::cudf::supported(dtype::struct_({{"child", duplicate_nested}})));
}

TEST_CASE("cuDF dtype support accepts a null Arrow child name", "[cudf][supported]") {
    ArrowSchema child {};
    child.format = "i";
    ArrowSchema *children[] {&child};
    ArrowSchema parent {};
    parent.format = "+s";
    parent.n_children = 1;
    parent.children = children;
    CHECK(vortex::cudf::internal::supported_schema(parent, true));
    child.format = "+s";
    const auto result = vortex::cudf::internal::supported_schema(parent, true);
    CHECK_FALSE(result);
    CHECK(result.reason.starts_with("field '': "));
}

TEST_CASE("cuDF decimal format parser checks errors and consumes every component", "[cudf][supported]") {
    using vortex::cudf::internal::supported_schema;
    for (const auto format : {"d:",
                              "d:x,2",
                              "d:999999999999999999999,2",
                              "d:38x,2",
                              "d:38",
                              "d:38,",
                              "d:0,0",
                              "d:38,2x",
                              "d:38,999999999999999999999",
                              "d:38,2,",
                              "d:38,2,128x",
                              "d:38,2,999999999999999999999",
                              "d:38,2,16"}) {
        INFO(format);
        ArrowSchema schema {};
        schema.format = format;
        const auto result = supported_schema(schema, true);
        CHECK_FALSE(result);
        CHECK(result.reason.find("decimal format") != std::string::npos);
    }
    for (const auto format : {"d:38,2", "d:38,-2,128", "d:18,2,64", "d:9,2,32"}) {
        ArrowSchema schema {};
        schema.format = format;
        CHECK(supported_schema(schema, true));
    }
    ArrowSchema schema {};
    schema.format = "d:38,2,256";
    const auto result = supported_schema(schema, true);
    CHECK_FALSE(result);
    CHECK(result.reason.find("decimal256") != std::string::npos);
}

TEST_CASE("cuDF narrows uncompressed decimal128 storage and matches CPU values",
          "[cudf][gpu][decimal_i128]") {
    const bool filtered = GENERATE(false, true);
    std::optional<vortex::Expression> filter;
    if (filtered) {
        const std::array predicates {
            vortex::expr::is_null(vortex::expr::col("d15")),
            vortex::expr::gte(vortex::expr::col("d15"),
                              vortex::expr::lit(vortex::scalar::decimal<int64_t>(0, 15, 2)))};
        filter = vortex::expr::or_all(predicates);
    }
    const auto row_count = filtered ? 3 : 4;
    vortex::Session cpu_session;
    auto source = vortex::DataSource::open(cpu_session, {VORTEX_CUDF_DECIMAL_I128_FIXTURE});
    auto scan = source.scan({.filter = filter});
    auto partition = scan.next_partition();
    REQUIRE(partition);
    auto cpu = partition->next();
    REQUIRE(cpu);
    REQUIRE(cpu->size() == row_count);
    CHECK_FALSE(partition->next());
    CHECK_FALSE(scan.next_partition());

    auto session = vortex::cudf::make_session();
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches = scan_partition(session,
                                  {.path = VORTEX_CUDF_DECIMAL_I128_FIXTURE, .filter = filter},
                                  stream.view(),
                                  resource);
    REQUIRE(batches.size() == 1);
    const auto table = batches.front().view();
    REQUIRE(table.num_columns() == 2);
    REQUIRE(table.num_rows() == row_count);
    for (int c = 0; c < 2; ++c) {
        const auto column = table.column(c);
        CHECK(column.type().id() == (c == 0 ? ::cudf::type_id::DECIMAL64 : ::cudf::type_id::DECIMAL32));
        CHECK(static_cast<int32_t>(column.type().scale()) == -2);
        auto values =
            c == 0 ? download(column.data<int64_t>(), row_count, stream.view()) : std::vector<int64_t> {};
        if (c == 1) {
            const auto narrow = download(column.data<int32_t>(), row_count, stream.view());
            values.assign(narrow.begin(), narrow.end());
        }
        const auto mask = download(column.null_mask(), 1, stream.view());
        const auto cpu_column = cpu->field(c);
        for (size_t row = 0; row < static_cast<size_t>(row_count); ++row) {
            const auto expected = cpu_column.scalar_at(cpu_session, row);
            const bool valid = ((mask.front() >> row) & 1) != 0;
            CHECK(valid == !expected.is_null());
            if (valid) {
                CHECK(values[row] == expected.get_decimal<int64_t>());
            }
        }
    }
}

TEST_CASE("cuDF opened-source requests validate before empty shortcuts", "[cudf][selected_source]") {
    using vortex::cudf::scan_source_partition;
    using vortex::cudf::SourcePartitionSpec;
    const int invalid = GENERATE(0, 1, 2, 3, 4, 5, 6, 7);
    const bool empty_range = GENERATE(false, true);
    vortex::Session session;
    auto path = write_host_fixture(session);
    auto source = vortex::DataSource::open(session, {path.string()});
    SourcePartitionSpec spec {.row_range = empty_range ? SplitRows {0, 0} : SplitRows {3, 19},
                              .selection = vortex::Selection {vortex::Selection::Kind::Include, {}}};
    std::string message;
    auto code = vortex::ErrorCode::InvalidArgument;
    switch (invalid) {
    case 0:
        spec.row_range = SplitRows {8, 3};
        message = "begin exceeds end";
        break;
    case 1:
        spec.projection = {"missing"};
        message = "Unknown Vortex projection";
        break;
    case 2:
        spec.projection = {"key32", "key32"};
        message = "Duplicate Vortex projection";
        break;
    case 3:
        spec.filter = vortex::expr::lit<int32_t>(1);
        message = "must return Bool";
        break;
    case 4:
        spec.filter = vortex::expr::is_not_null(vortex::expr::col("missing"));
        message = "missing";
        code = vortex::ErrorCode::Compute;
        break;
    case 5:
        spec.selection->indices = {3, 3};
        message = "strictly increasing";
        break;
    case 6:
        spec.selection->indices = {8, 3};
        message = "strictly increasing";
        break;
    case 7:
        message = "explicit non-default";
        break;
    }
    rmm::mr::cuda_memory_resource resource;
    try {
        scan_source_partition(source, spec, StreamView {cudaStream_t {}}, resource);
        FAIL("Invalid requests must throw before empty shortcuts");
    } catch (const vortex::VortexException &error) {
        CHECK(error.code() == code);
        CHECK(std::string(error.what()).find(message) != std::string::npos);
    }
    if (invalid < 5 || invalid == 7) {
        try {
            scan_partition(session,
                           {.path = path.string(),
                            .row_range = spec.row_range,
                            .projection = spec.projection,
                            .filter = spec.filter},
                           StreamView {cudaStream_t {}},
                           resource);
            FAIL("Path wrapper validation must agree");
        } catch (const vortex::VortexException &error) {
            CHECK(error.code() == code);
            CHECK(std::string(error.what()).find(message) != std::string::npos);
        }
    }
}

TEST_CASE("cuDF source selection intersects absolute ranges and filters on CPU", "[cudf][selected_source]") {
    vortex::Session session;
    auto path = write_host_fixture(session);
    const auto source = vortex::DataSource::open(session, {path.string()});
    for (auto kind : {vortex::Selection::Kind::Include, vortex::Selection::Kind::Exclude}) {
        const std::vector<uint64_t> selected {0, 3, 7, 8, 15, 16, 18, 19, 23, 30};
        auto scan = source.scan(
            {.projection = vortex::expr::root().select({"key32"}),
             .filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(8)),
             .row_range = vortex::RowRange {3, 19},
             .selection = vortex::Selection {kind, selected},
             .ordered = true});
        std::vector<int32_t> actual;
        for (auto &partition : scan.partitions()) {
            for (auto &array : partition.batches()) {
                auto values = array.field(0).values<int32_t>(session);
                actual.insert(actual.end(), values.values().begin(), values.values().end());
            }
        }
        const std::vector<int32_t> expected = kind == vortex::Selection::Kind::Include
                                                  ? std::vector<int32_t> {8, 15, 16, 18}
                                                  : std::vector<int32_t> {9, 10, 11, 12, 13, 14, 17};
        CHECK(actual == expected);
    }
}

TEST_CASE("cuDF source selections preserve nullable projected values and owners",
          "[cudf][gpu][selected_source]") {
    using vortex::cudf::scan_source_partition;
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    TestStream reader;
    rmm::mr::cuda_async_memory_resource resource;
    const std::vector<int64_t> expected {3, 6, 7, 8, 15, 16, 18};
    std::vector<Batch> batches;
    {
        auto source = vortex::DataSource::open(session, {path.string()});
        auto source_copy = source;
        auto session_copy = session;
        session = vortex::Session {};
        auto first = scan_source_partition(
            source_copy,
            {.row_range = SplitRows {3, 19},
             .projection = {"key32"},
             .selection = vortex::Selection {vortex::Selection::Kind::Include, {3, 8, 18}}},
            stream.view(),
            resource);
        size_t next = 0;
        const std::vector<int32_t> first_expected {3, 8, 18};
        for (const auto &batch : first) {
            const auto values =
                download(batch.view().column(0).data<int32_t>(), batch.view().num_rows(), stream.view());
            for (const auto value : values) {
                REQUIRE(next < first_expected.size());
                CHECK(value == first_expected[next++]);
            }
        }
        CHECK(next == first_expected.size());
        batches =
            scan_source_partition(source,
                                  {.row_range = SplitRows {3, 19},
                                   .projection = {"name", "key32"},
                                   .selection = vortex::Selection {vortex::Selection::Kind::Include,
                                                                   {0, 3, 6, 7, 8, 15, 16, 18, 19, 30}}},
                                  stream.view(),
                                  resource);
    }
    // Caller-owned source and CUDA session wrappers are gone before consuming
    // these batches.
    size_t next = 0;
    for (const auto &batch : batches) {
        batch.wait_for_import(reader.view());
        auto table = batch.to_table(reader.view(), resource);
        const auto view = table->view();
        REQUIRE(view.num_columns() == 2);
        REQUIRE(view.column(0).type().id() == ::cudf::type_id::STRING);
        REQUIRE(view.column(1).type().id() == ::cudf::type_id::INT32);
        const auto names = strings(view.column(0), reader.view());
        const auto keys = download(view.column(1).data<int32_t>(), view.num_rows(), reader.view());
        for (int c = 0; c < 2; ++c) {
            const auto col = view.column(c);
            const auto mask =
                col.nullable()
                    ? download(col.null_mask(), (col.offset() + col.size() + 31) / 32, reader.view())
                    : std::vector<::cudf::bitmask_type> {};
            for (int32_t i = 0; i < view.num_rows(); ++i) {
                REQUIRE(next + i < expected.size());
                const bool null = is_null(expected[next + i], true);
                if (col.nullable()) {
                    const auto bit = col.offset() + i;
                    CHECK(((mask[bit / 32] >> (bit % 32)) & 1) == unsigned(!null));
                } else {
                    CHECK_FALSE(null);
                }
            }
        }
        for (int32_t i = 0; i < view.num_rows(); ++i, ++next) {
            REQUIRE(next < expected.size());
            if (!is_null(expected[next], true)) {
                CHECK(keys[i] == expected[next]);
                CHECK(names[i] == name(expected[next]));
            }
        }
        batch.record_reader_event(reader.view());
    }
    CHECK(next == expected.size());
}

TEST_CASE("cuDF opened sources validate their own CUDA session and empty selections",
          "[cudf][gpu][selected_source]") {
    using vortex::cudf::scan_source_partition;
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    vortex::Session cpu_session;
    const auto cpu_source = vortex::DataSource::open(cpu_session, {path.string()});
    check_invalid_argument(
        [&] {
            scan_source_partition(cpu_source,
                                  {.selection = vortex::Selection {vortex::Selection::Kind::Include, {}}},
                                  stream.view(),
                                  resource);
        },
        "no CUDA state");
    const auto source = vortex::DataSource::open(session, {path.string()});
    for (auto kind : {vortex::Selection::Kind::Include, vortex::Selection::Kind::Exclude}) {
        auto batches =
            scan_source_partition(source,
                                  {.row_range = SplitRows {3, 19}, .selection = vortex::Selection {kind, {}}},
                                  stream.view(),
                                  resource);
        int64_t next = 3;
        for (const auto &batch : batches) {
            check_values(batch.view(), sequence(next, next + batch.view().num_rows()), false, stream.view());
            next += batch.view().num_rows();
        }
        CHECK(next == (kind == vortex::Selection::Kind::Include ? 3 : 19));
    }
}

TEST_CASE("cuDF device sources expose layout splits and scan ranges on device",
          "[cudf][gpu][device_source]") {
    using vortex::cudf::scan_source_partition;
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const auto device = vortex::cudf::open_device_source(session, path.string());
    CHECK(device.layout_splits() == std::vector<uint64_t> {0, 8, 16, 24});
    CHECK(device.row_count().value() == rows);
    CHECK(vortex::DataSource::open(session, {path.string()}).layout_splits() == device.layout_splits());
    for (auto [begin, end] : {std::pair<uint64_t, uint64_t> {0, 8}, {8, 24}, {3, 19}, {5, 5}}) {
        auto batches =
            scan_source_partition(device, {.row_range = SplitRows {begin, end}}, stream.view(), resource);
        auto next = int64_t(begin);
        for (const auto &batch : batches) {
            check_values(batch.view(), sequence(next, next + batch.view().num_rows()), false, stream.view());
            next += batch.view().num_rows();
        }
        CHECK(next == int64_t(end));
    }
    // Repeated projected requests reuse the opened source.
    for (int repeat = 0; repeat < 2; ++repeat) {
        auto batches = scan_source_partition(device,
                                             {.row_range = SplitRows {8, 16}, .projection = {"key32"}},
                                             stream.view(),
                                             resource);
        int64_t next = 8;
        for (const auto &batch : batches) {
            const auto view = batch.view();
            REQUIRE(view.num_columns() == 1);
            const auto keys = download(view.column(0).data<int32_t>(), view.num_rows(), stream.view());
            for (auto key : keys) {
                CHECK(key == next++);
            }
        }
        CHECK(next == 16);
    }
}

TEST_CASE("cuDF mmap sources retain file pages after source release", "[cudf][gpu][mmap_source]") {
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    int device = 0;
    int supported = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    REQUIRE(cudaDeviceGetAttribute(&supported, cudaDevAttrPageableMemoryAccess, device) == cudaSuccess);
    if (!supported) {
        check_invalid_argument([&] { vortex::cudf::open_mmap_source(session, path.string()); },
                               "pageable memory access");
        return;
    }
    TestStream stream;
    TestStream consumer;
    rmm::mr::cuda_async_memory_resource resource;
    auto batches = [&] {
        auto source = vortex::cudf::open_mmap_source(session, path.string());
        CHECK(source.layout_splits() == std::vector<uint64_t> {0, 8, 16, 24});
        return vortex::cudf::scan_source_partition(source,
                                                   {.row_range = SplitRows {3, 19}},
                                                   stream.view(),
                                                   resource);
    }();
    int64_t next = 3;
    for (auto &batch : batches) {
        batch.wait_for_import(consumer.view());
        check_values(batch.view(), sequence(next, next + batch.view().num_rows()), false, consumer.view());
        next += batch.view().num_rows();
        batch.record_reader_event(consumer.view());
    }
    CHECK(next == 19);
}

namespace {
// Counts callback reads so tests can prove the caller's reader supplied the bytes.
class CountingFileReader : public vortex::HostReadSource {
public:
    explicit CountingFileReader(const std::filesystem::path &path) : file_(path, std::ios::binary) {
        file_.seekg(0, std::ios::end);
        size_ = static_cast<uint64_t>(file_.tellg());
    }
    uint64_t size() const override {
        return size_;
    }
    vortex::HostReadLimits limits() const override {
        return {.max_batch_ranges = 4,
                .max_read_bytes = 4096,
                .max_concurrent_reads = 2,
                .max_inflight_bytes = 16384};
    }
    void read_ranges(std::span<vortex::HostReadRange> ranges) override {
        std::lock_guard guard(mutex_);
        for (auto &range : ranges) {
            file_.clear();
            file_.seekg(static_cast<std::streamoff>(range.offset));
            file_.read(reinterpret_cast<char *>(range.destination),
                       static_cast<std::streamsize>(range.length));
            range.bytes_read = static_cast<size_t>(file_.gcount());
            bytes += range.bytes_read;
        }
        ++calls;
    }
    std::atomic<size_t> calls {0};
    std::atomic<size_t> bytes {0};

private:
    uint64_t size_;
    std::ifstream file_;
    std::mutex mutex_;
};
} // namespace

TEST_CASE("cuDF device sources over caller reads match path device sources", "[cudf][gpu][device_source]") {
    using vortex::cudf::scan_source_partition;
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    auto reader = std::make_shared<CountingFileReader>(path.string());
    // Assembly fragments segments above the reader's 4 KiB read bound.
    const auto source = vortex::cudf::open_device_source(
        session,
        reader,
        vortex::HostReadAssemblyLimits {.max_logical_read_bytes = 1 << 20, .max_live_bytes = 4 << 20});
    CHECK(source.layout_splits() == std::vector<uint64_t> {0, 8, 16, 24});
    const auto metadata_calls = reader->calls.load();
    for (auto [begin, end] : {std::pair<uint64_t, uint64_t> {0, 24}, {3, 19}, {16, 24}}) {
        auto batches =
            scan_source_partition(source, {.row_range = SplitRows {begin, end}}, stream.view(), resource);
        auto next = int64_t(begin);
        for (const auto &batch : batches) {
            check_values(batch.view(), sequence(next, next + batch.view().num_rows()), false, stream.view());
            next += batch.view().num_rows();
        }
        CHECK(next == int64_t(end));
    }
    CHECK(reader->calls.load() > metadata_calls);
    check_invalid_argument(
        [&] { vortex::cudf::open_device_source(session, std::shared_ptr<vortex::HostReadSource> {}); });
}

namespace {
// Nullable key32 values (nullopt for nulls) across batches, in order.
std::vector<std::optional<int32_t>> nullable_keys(const std::vector<Batch> &batches,
                                                  vortex::cudf::StreamView stream) {
    std::vector<std::optional<int32_t>> out;
    for (const auto &batch : batches) {
        batch.wait_for_import(stream);
        const auto column = batch.view().column(0);
        const auto values = download(column.data<int32_t>(), column.size(), stream);
        const auto mask =
            column.nullable()
                ? download(column.null_mask(), (column.offset() + column.size() + 31) / 32, stream)
                : std::vector<::cudf::bitmask_type> {};
        for (int32_t i = 0; i < column.size(); ++i) {
            const auto bit = column.offset() + i;
            const bool valid = !column.nullable() || ((mask[bit / 32] >> (bit % 32)) & 1);
            out.push_back(valid ? std::optional<int32_t> {values[i]} : std::nullopt);
        }
        batch.record_reader_event(stream);
    }
    return out;
}
} // namespace

TEST_CASE("cuDF device sources serve nullable projections and reject filters and selections",
          "[cudf][gpu][device_source]") {
    using vortex::cudf::scan_source_partition;
    using vortex::cudf::SourcePartitionSpec;
    auto session = vortex::cudf::make_session();
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const auto host = vortex::DataSource::open(session, {path.string()});
    const std::vector<vortex::DataSource> devices {
        vortex::cudf::open_device_source(session, path.string()),
        vortex::cudf::open_device_source(
            session,
            std::make_shared<CountingFileReader>(path.string()),
            vortex::HostReadAssemblyLimits {.max_logical_read_bytes = 1 << 20, .max_live_bytes = 4 << 20})};
    // Projection and row ranges (including ranges spanning blocks) match the host source.
    const std::vector<SourcePartitionSpec> served {
        {.row_range = SplitRows {3, 19}, .projection = {"key32"}},
        {.row_range = SplitRows {0, 24}, .projection = {"key32"}},
        {.row_range = SplitRows {16, 24},
         .projection = {"key32"},
         .selection = vortex::Selection {vortex::Selection::Kind::Exclude, {}}},
    };
    for (const auto &spec : served) {
        const auto expected =
            nullable_keys(scan_source_partition(host, spec, stream.view(), resource), stream.view());
        for (const auto &device : devices) {
            CHECK(nullable_keys(scan_source_partition(device, spec, stream.view(), resource),
                                stream.view()) == expected);
        }
    }
    // CPU predicates and selections cannot read device-resident blocks: rejected before scanning.
    const auto filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(5));
    const std::vector<SourcePartitionSpec> rejected {
        {.row_range = SplitRows {3, 19}, .projection = {"key32"}, .filter = filter},
        {.row_range = SplitRows {0, 24},
         .projection = {"key32"},
         .selection = vortex::Selection {vortex::Selection::Kind::Include, {1, 2, 7, 9, 15, 22}}},
        {.row_range = SplitRows {2, 21},
         .projection = {"key32"},
         .selection = vortex::Selection {vortex::Selection::Kind::Exclude, {4, 8, 16}}},
    };
    for (const auto &spec : rejected) {
        for (const auto &device : devices) {
            check_invalid_argument([&] { scan_source_partition(device, spec, stream.view(), resource); },
                                   "device-placed sources support projection and row ranges only");
        }
    }
    // Requests selecting no rows return before scanning, so they are not checked for filters.
    const std::vector<SourcePartitionSpec> empty {
        {.row_range = SplitRows {5, 5}, .projection = {"key32"}, .filter = filter},
        {.row_range = SplitRows {24, 30}, .projection = {"key32"}, .filter = filter},
        {.row_range = SplitRows {0, 24},
         .projection = {"key32"},
         .filter = filter,
         .selection = vortex::Selection {vortex::Selection::Kind::Include, {}}},
    };
    for (const auto &spec : empty) {
        for (const auto &device : devices) {
            CHECK(scan_source_partition(device, spec, stream.view(), resource).empty());
        }
    }
    // Projection validation still applies to those requests.
    for (const auto &device : devices) {
        check_invalid_argument(
            [&] {
                scan_source_partition(device,
                                      {.row_range = SplitRows {5, 5}, .projection = {"missing"}},
                                      stream.view(),
                                      resource);
            },
            "Unknown Vortex projection field");
    }
}

TEST_CASE("cuDF resident filter permission follows the opening session",
          "[cudf][gpu][device_source][resident_filter]") {
    const auto location = GENERATE(0, 1);
    const auto retained_reader = GENERATE(false, true);
    const auto prepared = GENERATE(false, true);
    const auto encoded_filters = GENERATE(false, true);
    CAPTURE(location, retained_reader, prepared, encoded_filters);
    auto session = vortex::cudf::with_integration_options(
        vortex::cudf::make_session(),
        {.prepared_scans = prepared, .encoded_filters = encoded_filters});
    auto path = write_fixture(session, rows, true);
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    const auto size = std::filesystem::file_size(path.string());
    std::vector<char> bytes(size);
    std::ifstream file(path.string(), std::ios::binary);
    file.read(bytes.data(), static_cast<std::streamsize>(size));
    REQUIRE(file.good());
    void *storage = nullptr;
    if (location == 0) {
        REQUIRE(cudaMalloc(&storage, size) == cudaSuccess);
    } else {
        REQUIRE(cudaHostAlloc(&storage, size, cudaHostAllocDefault) == cudaSuccess);
    }
    auto owner = std::shared_ptr<void>(storage, [location](void *ptr) {
        if (location == 0) {
            cudaFree(ptr);
        } else {
            cudaFreeHost(ptr);
        }
    });
    REQUIRE(cudaMemcpyAsync(storage,
                            bytes.data(),
                            size,
                            location == 0 ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost,
                            stream.value()) == cudaSuccess);
    stream.synchronize();
    int device = 0;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess);
    const std::vector<vortex::cudf::ResidentRange> ranges {{0, size, storage, location, device}};
    struct MetadataReader : CountingFileReader {
        using CountingFileReader::CountingFileReader;
        vortex::HostReadLimits limits() const override {
            return {};
        }
    };
    auto reader = std::make_shared<MetadataReader>(path.string());
    const auto source = retained_reader
                            ? vortex::cudf::open_resident_source(session, reader, ranges, owner)
                            : vortex::cudf::open_resident_source(session, path.string(), ranges, owner);
    const auto reads_before = reader->calls.load();
    const auto filter = vortex::expr::gte(vortex::expr::col("key32"), vortex::expr::lit<int32_t>(5));
    using vortex::cudf::SourcePartitionSpec;
    const std::vector<SourcePartitionSpec> requests {
        {.row_range = SplitRows {3, 19}, .projection = {"key32"}, .filter = filter},
        {.row_range = SplitRows {0, 24},
         .projection = {"key32"},
         .selection = vortex::Selection {vortex::Selection::Kind::Include, {1, 2, 7, 9, 15, 22}}},
        {.row_range = SplitRows {2, 21},
         .projection = {"key32"},
         .selection = vortex::Selection {vortex::Selection::Kind::Exclude, {4, 8, 16}}},
    };
    for (size_t i = 0; i < requests.size(); ++i) {
        auto spec = requests[i];
        // The source must admit the scan before the integer carrier is exported.
        spec.integer_export_fields = {{"key32", 32, true}};
        spec.output_batching_policy = vortex::OutputBatchingPolicy::NaturalBoundaries;
        if (!encoded_filters) {
            check_invalid_argument(
                [&] { vortex::cudf::scan_source_partition(source, spec, stream.view(), resource); },
                "device-placed sources support projection and row ranges only");
            continue;
        }
        std::vector<std::optional<int32_t>> expected;
        for (int32_t row = spec.row_range->begin; row < static_cast<int32_t>(spec.row_range->end); ++row) {
            const bool selected = i == 0 ? row >= 5 && !is_null(row, true)
                                  : i == 1
                                      ? row == 1 || row == 2 || row == 7 || row == 9 || row == 15 || row == 22
                                      : row != 4 && row != 8 && row != 16;
            if (selected) {
                expected.push_back(is_null(row, true) ? std::nullopt : std::optional<int32_t> {row});
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            CHECK(nullable_keys(vortex::cudf::scan_source_partition(source,
                                                                    spec,
                                                                    stream.view(),
                                                                    resource,
                                                                    {.require_gpu_decode = true}),
                                stream.view()) == expected);
        }
    }
    CHECK(reader->calls.load() == reads_before);
}

TEST_CASE("cuDF CUDA-flat files read on CPU sessions after layout registration",
          "[cudf][gpu][device_source]") {
    auto writer = vortex::cudf::make_session();
    auto path = write_fixture(writer);
    vortex::Session session;
    vortex::cudf::register_cuda_layout(session);
    vortex::cudf::register_cuda_layout(session);
    const auto source = vortex::DataSource::open(session, {path.string()});
    auto scan = source.scan({.projection = vortex::expr::root().select({"key32"}), .ordered = true});
    std::vector<int32_t> actual;
    for (auto &partition : scan.partitions()) {
        for (auto &array : partition.batches()) {
            auto values = array.field(0).values<int32_t>(session);
            actual.insert(actual.end(), values.values().begin(), values.values().end());
        }
    }
    std::vector<int32_t> expected(rows);
    std::iota(expected.begin(), expected.end(), 0);
    CHECK(actual == expected);
}

TEST_CASE("cuDF GPU decode requirement defaults off", "[cudf][gpu_decode]") {
    const vortex::cudf::TransferOptions defaults;
    CHECK_FALSE(defaults.require_gpu_decode);
    const vortex::cudf::TransferOptions strict {.require_gpu_decode = true};
    CHECK(strict.require_gpu_decode);
    STATIC_REQUIRE(VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE == 256);
}

TEST_CASE("cuDF invalid output policies reject before CUDA and empty shortcuts", "[cudf][output_batching]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto source = vortex::DataSource::open(session, {path.string()});
    const auto invalid = static_cast<vortex::OutputBatchingPolicy>(2);
    rmm::mr::cuda_memory_resource resource;
    check_invalid_argument([&] {
        scan_partition(
            session,
            {.path = "must-not-open", .row_range = SplitRows {0, 0}, .output_batching_policy = invalid},
            StreamView {cudaStream_t {}},
            resource);
    });
    for (bool empty_range : {false, true}) {
        check_invalid_argument([&] {
            vortex::cudf::scan_source_partition(
                source,
                {.row_range = empty_range ? SplitRows {0, 0} : SplitRows {3, 10},
                 .selection = vortex::Selection {vortex::Selection::Kind::Include, {}},
                 .output_batching_policy = invalid},
                StreamView {cudaStream_t {}},
                resource);
        });
    }
}

TEST_CASE("cuDF path and retained requests forward output batching", "[cudf][gpu][output_batching]") {
    using vortex::OutputBatchingPolicy;
    auto session = vortex::cudf::make_session();
    auto path = vortex_test::TempPath::unique();
    std::vector<int64_t> keys(240003);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<int64_t>(i);
    }
    auto input = vortex::make_struct({{"key", vortex::Array::primitive<int64_t>(keys)}});
    auto writer = vortex::Writer::open(session, path.string(), input.dtype());
    writer.push(input);
    writer.finish();
    auto source = vortex::DataSource::open(session, {path.string()});
    TestStream stream;
    rmm::mr::cuda_async_memory_resource resource;
    for (bool retained : {false, true}) {
        std::vector<size_t> counts;
        for (auto policy : {OutputBatchingPolicy::Default, OutputBatchingPolicy::NaturalBoundaries}) {
            auto batches = retained
                               ? vortex::cudf::scan_source_partition(source,
                                                                     {.output_batching_policy = policy},
                                                                     stream.view(),
                                                                     resource)
                               : scan_partition(session,
                                                {.path = path.string(), .output_batching_policy = policy},
                                                stream.view(),
                                                resource);
            std::vector<int64_t> actual;
            for (const auto &batch : batches) {
                const auto table = batch.view();
                REQUIRE(table.num_columns() == 1);
                auto values = download(table.column(0).data<int64_t>(), table.num_rows(), stream.view());
                actual.insert(actual.end(), values.begin(), values.end());
            }
            CHECK(actual == keys);
            counts.push_back(batches.size());
        }
        REQUIRE(counts.size() == 2);
        CHECK(counts[0] > counts[1]);
    }
}
