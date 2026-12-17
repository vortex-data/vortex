// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "schema.hpp"

#include <vortex/cudf.hpp>
#include <vortex/data_source.hpp>
#include <vortex/error.hpp>
#include <vortex_cuda.h>
#include <vortex_cuda_host_read.h>

#include <variant>

#include <cudf/interop.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/version_config.hpp>
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
#include <cudf/utilities/memory_resource.hpp>
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/execution>
#else
#include <rmm/mr/callback_memory_resource.hpp>
#endif
#include <cuda_runtime_api.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iterator>
#include <thread>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_set>

namespace vortex::cudf {
namespace internal {

TypeSupport supported_schema(const ArrowSchema &schema, bool root) {
    // Match cuDF's arrow_to_cudf_type/from_arrow_device, after scan_partition's
    // Decode and VarBin export conversions. Checking Arrow avoids the FFI kind
    // accessor, which does not yet expose Map, Union, or Variant.
    const std::string_view format(schema.format);
    if (schema.metadata != nullptr) {
        return {false, "Arrow extension metadata is not supported by the CUDA exporter"};
    }
    if (format == "+s") {
        if (root && (schema.flags & ARROW_FLAG_NULLABLE) != 0) {
            return {false, "cuDF discards nullable struct root validity"};
        }
        if (!root && schema.n_children == 0) {
            return {false, "cuDF cannot import a zero-field nested struct"};
        }
        std::unordered_set<std::string_view> names;
        for (int64_t i = 0; i < schema.n_children; ++i) {
            const auto *child_name = schema.children[i]->name;
            const std::string_view name = child_name ? std::string_view(child_name) : std::string_view {};
            if (root && !names.insert(name).second) {
                return {false, "duplicate root field name '" + std::string(name) + "'"};
            }
            auto result = supported_schema(*schema.children[i], false);
            if (!result) {
                result.reason = "field '" + std::string(name) + "': " + result.reason;
                return result;
            }
        }
        return {true, {}};
    }
    if (format == "+l" || format.starts_with("+w:")) {
        // The CUDA exporter converts fixed-size lists to ordinary int32-offset lists.
        if (format.starts_with("+w:")) {
            uint32_t width = 0;
            const auto parsed = std::from_chars(format.data() + 3, format.data() + format.size(), width);
            if (parsed.ec != std::errc {} || parsed.ptr != format.data() + format.size() || width == 0) {
                return {false, "cuDF requires a positive fixed-size-list width"};
            }
        }
        return supported_schema(*schema.children[0], false);
    }
    if (format.starts_with("d:")) {
        const auto invalid = [&] {
            return TypeSupport {false, "invalid Arrow decimal format '" + std::string(format) + "'"};
        };
        const auto *end = format.data() + format.size();
        unsigned precision = 0;
        const auto parsed_precision = std::from_chars(format.data() + 2, end, precision);
        if (parsed_precision.ec != std::errc {} || parsed_precision.ptr == end ||
            *parsed_precision.ptr != ',' || precision == 0) {
            return invalid();
        }
        int scale = 0;
        const auto parsed_scale = std::from_chars(parsed_precision.ptr + 1, end, scale);
        if (parsed_scale.ec != std::errc {}) {
            return invalid();
        }
        unsigned width = 128;
        if (parsed_scale.ptr != end) {
            if (*parsed_scale.ptr != ',') {
                return invalid();
            }
            const auto parsed_width = std::from_chars(parsed_scale.ptr + 1, end, width);
            if (parsed_width.ec != std::errc {} || parsed_width.ptr != end) {
                return invalid();
            }
        }
        if (precision > 38 || width == 256) {
            return {false, "cuDF cannot import decimal256 (precision greater than 38 or 256-bit storage)"};
        }
        if (width != 32 && width != 64 && width != 128) {
            return invalid();
        }
        return {true, {}};
    }
    if (format == "n" || format == "b" || format == "c" || format == "C" || format == "s" || format == "S" ||
        format == "i" || format == "I" || format == "l" || format == "L" || format == "f" || format == "g" ||
        format == "u" || format == "U" || format == "vu" || format == "tdD" ||
        (format.size() >= 4 && format.starts_with("ts") && format[3] == ':' &&
         std::string_view("smun").find(format[2]) != std::string_view::npos)) {
        return {true, {}};
    }
    if (format == "e") {
        return {false, "cuDF cannot import float16"};
    }
    if (format == "z" || format == "Z" || format == "vz") {
        return {false, "cuDF cannot import Arrow binary"};
    }
    return {false, "cuDF cannot import Arrow format '" + std::string(format) + "'"};
}

} // namespace internal
namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("Vortex cuDF CUDA error: ") + cudaGetErrorString(status));
    }
}

bool ordered(cudaError_t status) noexcept {
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

template <typename Stream>
cudaStream_t stream_handle(Stream stream) {
    if constexpr (requires { stream.get(); }) {
        return stream.get();
    } else {
        return stream.value();
    }
}

// Copies of the resource must agree on whether the single existing extent has been claimed.
struct AdoptedExtent {
    void *pointer;
    size_t bytes;
    StreamView stream;
    std::function<void(StreamView)> release;
    std::atomic<bool> claimed {false};

    void *claim(size_t requested, size_t alignment) {
        if (requested != bytes || reinterpret_cast<uintptr_t>(pointer) % alignment != 0 ||
            claimed.exchange(true, std::memory_order_relaxed)) {
            throw VortexException("Invalid allocation request for an adopted Vortex buffer",
                                  ErrorCode::InvalidArgument);
        }
        return pointer;
    }
};

#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
struct AdoptedBufferResource {
    std::shared_ptr<AdoptedExtent> extent;

    void *allocate_sync(size_t bytes, size_t alignment) {
        return extent->claim(bytes, alignment);
    }
    void deallocate_sync(void *, size_t, size_t) noexcept {
        extent->release(extent->stream);
    }
    void *allocate(::cuda::stream_ref, size_t bytes, size_t alignment) {
        return extent->claim(bytes, alignment);
    }
    void deallocate(::cuda::stream_ref last_use, void *, size_t, size_t) noexcept {
        extent->release(StreamView {last_use.get()});
    }
    friend void get_property(AdoptedBufferResource const &, ::cuda::mr::device_accessible) noexcept {
    }
    bool operator==(AdoptedBufferResource const &other) const noexcept {
        return extent == other.extent;
    }
};
static_assert(::cuda::mr::resource_with<AdoptedBufferResource, ::cuda::mr::device_accessible>);
#endif

template <typename Buffer, typename Elem, typename Release>
Buffer adopt_buffer(const void *ptr, size_t bytes, StreamView stream, Release release) {
    if (bytes == 0) {
        if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
            return {};
        }
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
        else {
            return Buffer(stream, ::cudf::get_current_device_resource_ref(), 0, ::cuda::no_init);
        }
#endif
    }
    if (ptr == nullptr) {
        throw VortexException("Cannot adopt a null Vortex buffer", ErrorCode::InvalidArgument);
    }
    auto extent = std::make_shared<AdoptedExtent>(const_cast<void *>(ptr), bytes, stream, std::move(release));
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
    if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
        // A sliced Vortex buffer can have less alignment than the default RMM request.
        return Buffer(bytes, 1, stream, AdoptedBufferResource {std::move(extent)});
    } else {
        // CCCL counts mask words, including the padding in cuDF's allocation size.
        return Buffer(stream,
                      AdoptedBufferResource {std::move(extent)},
                      bytes / sizeof(Elem),
                      ::cuda::no_init,
                      ::cuda::std::execution::prop {::cuda::allocation_alignment, alignof(Elem)});
    }
#else
    rmm::mr::callback_memory_resource resource {
        [extent](size_t requested, StreamView, void *) { return extent->claim(requested, 1); },
        [extent](void *, size_t, StreamView last_use, void *) { extent->release(last_use); }};
    // A sliced Vortex buffer can have less alignment than the default RMM request.
    return Buffer(bytes, 1, stream, std::move(resource));
#endif
}

void check_explicit_stream(StreamView stream) {
    const auto handle = stream_handle(stream);
    if (handle == nullptr || handle == cudaStreamLegacy || handle == cudaStreamPerThread) {
        throw VortexException("Vortex cuDF requires an explicit non-default CUDA stream",
                              ErrorCode::InvalidArgument);
    }
}

int check_session_stream(const Session &session, StreamView stream) {
    check_explicit_stream(stream);
    int device_id = -1;
    check_cuda(cudaGetDevice(&device_id));
    vx_error *error = nullptr;
    const auto status = vx_cuda_session_validate_stream(detail::Access::c_ptr(session),
                                                        device_id,
                                                        stream_handle(stream),
                                                        &error);
    detail::throw_on_error(error);
    if (status != 0) {
        throw VortexException("Vortex CUDA session/stream validation failed", ErrorCode::InvalidArgument);
    }
    return device_id;
}

class event {
public:
    event() {
        check_cuda(cudaEventCreateWithFlags(&value_, cudaEventDisableTiming));
    }
    event(const event &) = delete;
    event &operator=(const event &) = delete;
    event(event &&other) noexcept : value_(std::exchange(other.value_, nullptr)) {
    }
    event &operator=(event &&other) noexcept {
        if (this != &other) {
            destroy();
            value_ = std::exchange(other.value_, nullptr);
        }
        return *this;
    }
    ~event() {
        destroy();
    }
    cudaEvent_t get() const {
        return value_;
    }

private:
    void destroy() noexcept {
        if (value_ != nullptr) {
            // Destruction cannot report errors; destroying an event does not affect buffer lifetime.
            ordered(cudaEventDestroy(value_));
        }
    }
    cudaEvent_t value_ = nullptr;
};

struct reader {
    StreamView stream;
    event finished;
};

struct schema_owner {
    ArrowSchema value {};
    ~schema_owner() {
        if (value.release != nullptr) {
            value.release(&value);
        }
    }
};

struct stream_owner {
    ArrowDeviceArrayStream value {};
    ~stream_owner() {
        if (value.release != nullptr) {
            value.release(&value);
        }
    }
};

void check_stream(int status, const std::shared_ptr<stream_owner> &owner) {
    if (status != 0) {
        auto &stream = owner->value;
        const char *message = stream.get_last_error(&stream);
        // The device stream uses EIO for producer compute/dtype failures as well as IO errors.
        throw VortexException(message != nullptr ? message : "Arrow Device stream failed",
                              ErrorCode::Compute,
                              owner);
    }
}

// Kept behind one pointer so failed CUDA ordering can leak every dependent owner without allocation.
struct import_owner {
    Session session;
    std::shared_ptr<schema_owner> schema;
    ArrowDeviceArray array {};
    ::cudf::unique_table_view_t imported {nullptr, ::cudf::custom_view_deleter<::cudf::table_view>({})};
    ::cudf::unique_column_view_t imported_column {nullptr,
                                                  ::cudf::custom_view_deleter<::cudf::column_view>({})};
    import_owner(const Session &session, std::shared_ptr<schema_owner> schema)
        : session(session), schema(std::move(schema)) {
    }
    ~import_owner() {
        imported.reset();
        imported_column.reset();
        if (array.array.release != nullptr) {
            array.array.release(&array.array);
        }
        // Release conversion allocations before Arrow's last-owner callbacks report teardown.
    }
};

// cuDF drops dictionary-key masks but passes their null counts to column_view. Keep the
// bitmaps (the BinaryView importer uses them to avoid reading null payloads), and clear
// only the counts while importing. Vortex already propagates value nulls to parent rows.
struct dictionary_key_null_counts {
    std::vector<std::pair<ArrowArray *, int64_t>> saved;

    explicit dictionary_key_null_counts(ArrowArray &array) {
        collect(array);
        // Finish all validation and allocation before changing any producer metadata.
        for (const auto &[keys, count] : saved) {
            keys->null_count = 0;
        }
    }

    ~dictionary_key_null_counts() {
        for (const auto &[keys, count] : saved) {
            keys->null_count = count;
        }
    }

    void collect(ArrowArray &array) {
        for (int64_t i = 0; i < array.n_children; ++i) {
            collect(*array.children[i]);
        }
        if (array.dictionary != nullptr) {
            auto &keys = *array.dictionary;
            if (keys.null_count > 0 &&
                (keys.n_buffers == 0 || keys.buffers == nullptr || keys.buffers[0] == nullptr)) {
                throw VortexException("Vortex dictionary keys have nulls without a validity bitmap",
                                      ErrorCode::InvalidArgument);
            }
            if (keys.null_count != 0) {
                saved.emplace_back(&keys, keys.null_count);
            }
            collect(keys);
        }
    }
};

} // namespace

struct Batch::state {
    std::unique_ptr<import_owner> owner;
    std::vector<std::string> omitted_fields;
    event import_finished;
    std::vector<reader> readers;
    std::vector<event> copies;
    std::vector<std::pair<cudaStream_t, size_t>> buffer_release_fences;
    std::mutex mutex;
    std::atomic<bool> ordering_failed {false};
    bool deferred = false;
    bool completion_confirmed = false;
    state *next = nullptr;
    CUcontext context = nullptr;
    struct retirement_queue;
    static void retire(std::unique_ptr<state> value) noexcept;
    static retirement_queue &queue();

    bool fence_readers() noexcept {
        const auto sync = owner->array.sync_event;
        if (ordering_failed.load(std::memory_order_relaxed) ||
            (sync != nullptr && !ordered(cudaStreamWaitEvent(stream_handle(readers.front().stream),
                                                             *static_cast<cudaEvent_t *>(sync),
                                                             0)))) {
            return false;
        }
        for (auto &reader : readers) {
            if (!ordered(cudaEventRecord(reader.finished.get(), stream_handle(reader.stream)))) {
                return false;
            }
        }
        return true;
    }

    cudaError_t completion() const noexcept {
        for (const auto &reader : readers) {
            const auto status = cudaEventQuery(reader.finished.get());
            if (status != cudaSuccess) {
                return status;
            }
        }
        for (const auto &copy : copies) {
            const auto status = cudaEventQuery(copy.get());
            if (status != cudaSuccess) {
                return status;
            }
        }
        return cudaSuccess;
    }

    state(std::unique_ptr<import_owner> imported, StreamView stream) : owner(std::move(imported)) {
        readers.push_back(reader {stream, event {}});
    }

    ~state() {
        if (completion_confirmed || !owner || owner->array.array.release == nullptr) {
            return;
        }
        // Also order the producer if import threw before establishing its wait.
        const auto sync = owner->array.sync_event;
        if (ordering_failed.load(std::memory_order_relaxed) ||
            (sync != nullptr && !ordered(cudaStreamWaitEvent(stream_handle(readers.front().stream),
                                                             *static_cast<cudaEvent_t *>(sync),
                                                             0)))) {
            owner.release();
            return;
        }
        // View streams stay alive until destruction; copies already have recorded events.
        for (auto &reader : readers) {
            if (!ordered(cudaEventRecord(reader.finished.get(), stream_handle(reader.stream)))) {
                owner.release();
                return;
            }
        }
        for (auto &reader : readers) {
            if (!ordered(cudaEventSynchronize(reader.finished.get()))) {
                owner.release();
                return;
            }
        }
        for (auto &copy : copies) {
            if (!ordered(cudaEventSynchronize(copy.get()))) {
                owner.release();
                return;
            }
        }
    }

    cudaError_t finish_copy(StreamView stream) noexcept {
        const auto status = cudaEventRecord(copies.back().get(), stream_handle(stream));
        if (status != cudaSuccess) {
            ordering_failed.store(true, std::memory_order_relaxed);
        }
        return status;
    }

    void register_reader(StreamView stream) {
        if (std::none_of(readers.begin(), readers.end(), [stream](const auto &reader) {
                return reader.stream == stream;
            })) {
            readers.push_back(reader {stream, event {}});
        }
    }

    void import(rmm::device_async_resource_ref mr) {
        const auto stream = readers.front().stream;
        auto &array = owner->array;
        if (array.sync_event != nullptr) {
            check_cuda(
                cudaStreamWaitEvent(stream_handle(stream), *static_cast<cudaEvent_t *>(array.sync_event), 0));
        }
        dictionary_key_null_counts key_counts(array.array);
        if (std::string_view(owner->schema->value.format) == "+s") {
            // cuDF imports children only and ignores the root struct's validity bitmap.
            if (array.array.null_count != 0) {
                throw VortexException("Vortex cuDF does not support struct roots with null rows",
                                      ErrorCode::InvalidArgument);
            }
            owner->imported = ::cudf::from_arrow_device(&owner->schema->value, &array, stream, mr);
        } else {
            owner->imported_column =
                ::cudf::from_arrow_device_column(&owner->schema->value, &array, stream, mr);
            owner->imported.reset(new ::cudf::table_view({*owner->imported_column}));
        }
        // Other copy streams must also wait for any conversions performed by cuDF.
        check_cuda(cudaEventRecord(import_finished.get(), stream_handle(stream)));
    }
};

// One worker for opt-in imports. CUDA callbacks cannot release Arrow/cuDF owners because
// their destructors call CUDA. Poll independent completion events on this ordinary host thread.
struct Batch::state::retirement_queue {
    std::mutex mutex;
    std::condition_variable wake;
    state *head = nullptr;
    bool stopping = false;
    size_t outstanding = 0;
    std::thread worker;

    retirement_queue() : worker([this] { run(); }) {
    }
    ~retirement_queue() {
        {
            const std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
    }
    void push(state *value) noexcept {
        {
            const std::lock_guard lock(mutex);
            value->next = head;
            head = value;
            ++outstanding;
        }
        wake.notify_all();
    }
    void drain() {
        std::unique_lock lock(mutex);
        wake.wait(lock, [this] { return outstanding == 0; });
    }
    void finished() noexcept {
        {
            const std::lock_guard lock(mutex);
            --outstanding;
        }
        wake.notify_all();
    }
    void run() noexcept {
        state *pending = nullptr;
        for (;;) {
            bool stop;
            {
                std::unique_lock lock(mutex);
                if (!head && !stopping) {
                    if (pending) {
                        wake.wait_for(lock, std::chrono::milliseconds(1));
                    } else {
                        wake.wait(lock, [this] { return head || stopping; });
                    }
                }
                while (head) {
                    auto *value = head;
                    head = head->next;
                    value->next = pending;
                    pending = value;
                }
                stop = stopping;
            }
            auto **link = &pending;
            while (*link) {
                auto *value = *link;
                // The import's session retains this context, including non-primary contexts.
                if (cuCtxSetCurrent(value->context) != CUDA_SUCCESS) {
                    *link = value->next; // Quarantine the entire node on failed context binding.
                    finished();
                    continue;
                }
                const auto status = value->completion();
                const bool done = status != cudaErrorNotReady;
                if (!done) {
                    link = &value->next;
                } else {
                    *link = value->next;
                    if (status == cudaSuccess) {
                        value->completion_confirmed = true;
                    } else {
                        value->owner.release(); // Completion errors never authorize a free.
                    }
                    delete value;
                }
                // This is our worker thread; clear any context bound by Rust destructors too.
                (void)cuCtxSetCurrent(nullptr);
                if (done) {
                    finished();
                }
            }
            if (stop && !pending) {
                return;
            }
        }
    }
};

Batch::state::retirement_queue &Batch::state::queue() {
    static retirement_queue value;
    return value;
}

void Batch::drain_deferred_releases() {
    state::queue().drain();
}

void Batch::state::retire(std::unique_ptr<state> value) noexcept {
    if (!value->fence_readers()) {
        value.release();
        return;
    }
    // Even completed imports can synchronize their CUDA context when owners are destroyed.
    try {
        auto &retirements = queue();
        retirements.push(value.release());
    } catch (...) {
        // Worker startup/allocation failure must not release an in-flight import.
        value.release();
    }
}

Batch::Batch(std::unique_ptr<state> owned) : state_(std::move(owned)) {
}
Batch::Batch(Batch &&) noexcept = default;
Batch &Batch::operator=(Batch &&other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
    }
    return *this;
}
Batch::~Batch() {
    reset();
}
void Batch::reset() noexcept {
    if (state_ && state_->deferred) {
        // A consumer may destroy its batch on a thread with a different CUDA context.
        if (cuStreamGetCtx(stream_handle(state_->readers.front().stream), &state_->context) != CUDA_SUCCESS ||
            cuCtxPushCurrent(state_->context) != CUDA_SUCCESS) {
            state_.release();
            return;
        }
        state::retire(std::move(state_));
        CUcontext popped = nullptr;
        (void)cuCtxPopCurrent(&popped);
    } else {
        state_.reset();
    }
}
void Batch::defer_release() {
    if (!state_) {
        throw VortexException("Cannot defer a moved-from Vortex batch", ErrorCode::InvalidArgument);
    }
    state_->deferred = true;
}

::cudf::table_view Batch::view() const {
    if (!state_) {
        throw VortexException("Cannot view a moved-from Vortex batch", ErrorCode::InvalidArgument);
    }
    return *state_->owner->imported;
}

const std::vector<std::string> &Batch::omitted_fields() const {
    if (!state_) {
        throw VortexException("Cannot inspect a moved-from Vortex batch", ErrorCode::InvalidArgument);
    }
    return state_->omitted_fields;
}

void Batch::wait_for_import(StreamView stream) const {
    if (!state_ || !state_->owner->imported) {
        throw VortexException("Cannot wait on a moved-from Vortex batch", ErrorCode::InvalidArgument);
    }
    check_session_stream(state_->owner->session, stream);
    const std::lock_guard lock(state_->mutex);
    state_->register_reader(stream);
    try {
        check_cuda(cudaStreamWaitEvent(stream_handle(stream), state_->import_finished.get(), 0));
    } catch (...) {
        state_->ordering_failed.store(true, std::memory_order_relaxed);
        throw;
    }
}

void Batch::record_reader_event(StreamView stream) const {
    if (!state_ || !state_->owner->imported) {
        throw VortexException("Cannot register a reader on a moved-from Vortex batch",
                              ErrorCode::InvalidArgument);
    }
    try {
        check_session_stream(state_->owner->session, stream);
        const std::lock_guard lock(state_->mutex);
        state_->register_reader(stream);
    } catch (...) {
        // A post-read hook can fail after the caller has already submitted borrowed accesses.
        state_->ordering_failed.store(true, std::memory_order_relaxed);
        throw;
    }
}

std::unique_ptr<::cudf::table> Batch::to_table(StreamView stream, rmm::device_async_resource_ref mr) const {
    const auto input = view();
    check_session_stream(state_->owner->session, stream);
    const std::lock_guard lock(state_->mutex);
    std::erase_if(state_->copies, [&](const auto &copy) {
        const auto status = cudaEventQuery(copy.get());
        if (status == cudaErrorNotReady) {
            return false;
        } else {
            check_cuda(status);
            // Make completion visible to stream-ordered race tracking before forgetting the fence.
            const auto sync_status = cudaEventSynchronize(copy.get());
            if (sync_status != cudaSuccess) {
                state_->ordering_failed.store(true, std::memory_order_relaxed);
            }
            check_cuda(sync_status);
            return true;
        }
    });
    // Allocate event storage before enqueueing any reads, including on the exception path.
    state_->copies.emplace_back();
    check_cuda(cudaStreamWaitEvent(stream_handle(stream), state_->import_finished.get(), 0));
    std::unique_ptr<::cudf::table> result;
    try {
        result = std::make_unique<::cudf::table>(input, stream, mr);
    } catch (...) {
        // Preserve the copy exception. finish_copy marks ordering_failed if the fence fails,
        // so destruction retains the owners; ordered clears the CUDA error without throwing.
        ordered(state_->finish_copy(stream));
        throw;
    }
    check_cuda(state_->finish_copy(stream));
    return result;
}

void Batch::record_buffer_release(StreamView stream) const noexcept {
    try {
        check_session_stream(state_->owner->session, stream);
        const std::lock_guard lock(state_->mutex);
        auto fence =
            std::find_if(state_->buffer_release_fences.begin(),
                         state_->buffer_release_fences.end(),
                         [stream](auto const &entry) { return entry.first == stream_handle(stream); });
        if (fence == state_->buffer_release_fences.end()) {
            state_->copies.emplace_back();
            state_->buffer_release_fences.emplace_back(stream_handle(stream), state_->copies.size() - 1);
            fence = std::prev(state_->buffer_release_fences.end());
        }
        auto const completed = state_->copies[fence->second].get();
        // Each consumer stream has its own fence; frees never serialize independent consumers.
        // The wait captures the previous generation even if CUDA recycled a destroyed stream's
        // handle. These streams need only live through this call, unlike registered view readers.
        if (!ordered(cudaStreamWaitEvent(stream_handle(stream), completed, 0)) ||
            !ordered(cudaEventRecord(completed, stream_handle(stream)))) {
            state_->ordering_failed.store(true, std::memory_order_relaxed);
        }
    } catch (...) {
        state_->ordering_failed.store(true, std::memory_order_relaxed);
    }
}

std::unique_ptr<::cudf::table> Batch::release_table(StreamView stream) && {
    if (!state_ || !state_->owner->imported) {
        throw VortexException("Cannot release a moved-from Vortex batch", ErrorCode::InvalidArgument);
    }
    check_session_stream(state_->owner->session, stream);
    // A handoff stream may disappear after the buffers are rebound. Its event covers
    // the import dependency without registering it as a long-lived view reader.
    check_cuda(cudaStreamWaitEvent(stream_handle(stream), state_->import_finished.get(), 0));
    // Allocate and record the first release fence before transferring any ownership.
    state_->copies.emplace_back();
    check_cuda(cudaEventRecord(state_->copies.back().get(), stream_handle(stream)));
    state_->buffer_release_fences.emplace_back(stream_handle(stream), state_->copies.size() - 1);
    defer_release();
    auto owner = std::make_shared<Batch>(std::move(*this));
    auto release = [owner](StreamView last_use) noexcept {
        owner->record_buffer_release(last_use);
    };
    const auto column = [&](auto const &self, ::cudf::column_view input) -> std::unique_ptr<::cudf::column> {
        if (input.offset() != 0) {
            throw VortexException("Cannot adopt a Vortex column with a nonzero cuDF offset",
                                  ErrorCode::InvalidArgument);
        }
        size_t bytes = 0;
        if (::cudf::is_fixed_width(input.type())) {
            bytes = size_t(input.size()) * ::cudf::size_of(input.type());
        } else if (input.type().id() == ::cudf::type_id::STRING) {
            bytes = ::cudf::strings_column_view(input).chars_size(stream);
        } else if (input.type().id() != ::cudf::type_id::LIST &&
                   input.type().id() != ::cudf::type_id::STRUCT &&
                   input.type().id() != ::cudf::type_id::DICTIONARY32 &&
                   input.type().id() != ::cudf::type_id::EMPTY) {
            throw VortexException("Cannot adopt this Vortex cuDF column type", ErrorCode::InvalidArgument);
        }
        std::vector<std::unique_ptr<::cudf::column>> children;
        for (::cudf::size_type i = 0; i < input.num_children(); ++i) {
            children.push_back(self(self, input.child(i)));
        }
        using ColumnDataBuffer = typename decltype(::cudf::column::contents::data)::element_type;
        using NullMaskBuffer = typename decltype(::cudf::column::contents::null_mask)::element_type;
        auto data = adopt_buffer<ColumnDataBuffer, std::byte>(input.head<uint8_t>(), bytes, stream, release);
        auto const mask_bytes = input.nullable() ? ::cudf::bitmask_allocation_size_bytes(input.size()) : 0;
        auto mask = adopt_buffer<NullMaskBuffer, ::cudf::bitmask_type>(input.null_mask(),
                                                                       mask_bytes,
                                                                       stream,
                                                                       release);
        return std::make_unique<::cudf::column>(input.type(),
                                                input.size(),
                                                std::move(data),
                                                std::move(mask),
                                                input.null_count(),
                                                std::move(children));
    };
    std::vector<std::unique_ptr<::cudf::column>> columns;
    for (auto input : owner->view()) {
        columns.push_back(column(column, input));
    }
    return std::make_unique<::cudf::table>(std::move(columns));
}

TypeSupport supported(const DataType &dtype) {
    return supported(Session {}, dtype);
}

TypeSupport supported(const Session &session, const DataType &dtype) {
    // Reject shapes affected by StructReader validity loss before checking cuDF support.
    if (auto result = readable(dtype); !result) {
        return result;
    }
    try {
        auto schema = ::vortex::dtype::struct_({{"value", dtype}}).to_arrow(session);
        const auto release = [](ArrowSchema *value) {
            value->release(value);
        };
        const std::unique_ptr<ArrowSchema, decltype(release)> owner(&schema, release);
        return internal::supported_schema(*schema.children[0], true);
    } catch (const VortexException &error) {
        return {false, "Cannot export Vortex dtype to Arrow for cuDF: " + std::string(error.what())};
    }
}

Session make_session() {
    return make_session(0);
}

Session make_session(int device_id) {
    vx_error *error = nullptr;
    vx_session *owned = vx_cuda_session_new_on_device(device_id, &error);
    detail::throw_on_error(error);
    return Session::adopt(owned);
}

void register_cuda_layout(const Session &session) {
    vx_error *error = nullptr;
    vx_cuda_register_layout(detail::Access::c_ptr(session), &error);
    detail::throw_on_error(error);
}

DataSource open_device_source(const Session &session, const std::string &path, bool direct_io) {
    const auto resolved = local_file_path(path);
    vx_cuda_scan_options options {};
    if (direct_io) {
        options.flags |= VX_CUDA_SCAN_FLAG_DIRECT_IO;
    }
    vx_error *error = nullptr;
    const vx_data_source *owned = vx_cuda_data_source_new_path(detail::Access::c_ptr(session),
                                                               {resolved.data(), resolved.size()},
                                                               &options,
                                                               &error);
    detail::throw_on_error(error);
    return detail::Access::adopt<DataSource>(owned, session);
}

DataSource open_mmap_source(const Session &session, const std::string &path) {
    const auto resolved = local_file_path(path);
    vx_error *error = nullptr;
    const vx_data_source *owned = vx_cuda_data_source_new_mmap_path(detail::Access::c_ptr(session),
                                                                    {resolved.data(), resolved.size()},
                                                                    &error);
    detail::throw_on_error(error);
    return detail::Access::adopt<DataSource>(owned, session);
}

Writer
open_writer(const Session &session, const std::string &path, const DataType &dtype, WriteOptions options) {
    vx_error *error = nullptr;
    auto *sink = vx_cuda_array_sink_open_file_uncompressed(detail::Access::c_ptr(session),
                                                           {path.data(), path.size()},
                                                           detail::Access::c_ptr(dtype),
                                                           options.block_rows,
                                                           options.compression == CompressionProfile::None,
                                                           &error);
    detail::throw_on_error(error);
    return Writer::adopt(sink);
}

Session with_integration_options(const Session &session, IntegrationOptions options) {
    const vx_cuda_integration_options flags {
        (options.engine_types ? 0u : VX_CUDA_INTEGRATION_DISABLE_ENGINE_TYPES) |
        (options.engine_memory ? 0u : VX_CUDA_INTEGRATION_DISABLE_ENGINE_MEMORY) |
        (options.prepared_scans ? 0u : VX_CUDA_INTEGRATION_DISABLE_PREPARED_SCANS) |
        (options.encoded_filters ? 0u : VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS) |
        (options.fused_decline_memo ? 0u : VX_CUDA_INTEGRATION_DISABLE_FUSED_DECLINE_MEMO) |
        (options.fused_membership ? 0u : VX_CUDA_INTEGRATION_DISABLE_FUSED_MEMBERSHIP) |
        (options.fused_strings ? 0u : VX_CUDA_INTEGRATION_DISABLE_FUSED_STRINGS) |
        (options.fused_filter ? VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER : 0u)};
    vx_error *error = nullptr;
    auto *configured =
        vx_cuda_session_with_integration_options(detail::Access::c_ptr(session), flags, &error);
    detail::throw_on_error(error);
    return Session::adopt(configured);
}

DataSource open_resident_source(const Session &session,
                                const std::string &path,
                                std::vector<ResidentRange> ranges,
                                std::shared_ptr<void> keepalive) {
    const auto resolved = local_file_path(path);
    std::vector<vx_cuda_resident_range> ffi_ranges;
    ffi_ranges.reserve(ranges.size());
    for (const auto &range : ranges) {
        ffi_ranges.push_back({range.offset, range.length, range.ptr, range.location, range.device_ordinal});
    }
    auto *ctx = new std::shared_ptr<void>(std::move(keepalive));
    vx_error *error = nullptr;
    const auto *owned = vx_cuda_data_source_new_resident(
        detail::Access::c_ptr(session),
        {resolved.data(), resolved.size()},
        ffi_ranges.data(),
        ffi_ranges.size(),
        ctx,
        [](void *ptr) { delete static_cast<std::shared_ptr<void> *>(ptr); },
        &error);
    detail::throw_on_error(error);
    return detail::Access::adopt<DataSource>(owned, session);
}

DataSource open_resident_source(const Session &session,
                                std::shared_ptr<HostReadSource> source,
                                std::vector<ResidentRange> ranges,
                                std::shared_ptr<void> keepalive) {
    std::vector<vx_cuda_resident_range> ffi_ranges;
    ffi_ranges.reserve(ranges.size());
    for (const auto &range : ranges) {
        ffi_ranges.push_back({range.offset, range.length, range.ptr, range.location, range.device_ordinal});
    }
    auto owner = std::make_unique<std::shared_ptr<void>>(std::move(keepalive));
    return detail::open_host_read_source(
        session,
        std::move(source),
        std::nullopt,
        [&](const vx_session *raw_session,
            const vx_host_read_source *raw_source,
            const vx_host_read_assembly_limits *limits,
            vx_error **error) {
            return vx_cuda_data_source_new_resident_read_source(
                raw_session,
                raw_source,
                limits,
                ffi_ranges.data(),
                ffi_ranges.size(),
                owner.release(),
                [](void *ptr) { delete static_cast<std::shared_ptr<void> *>(ptr); },
                error);
        });
}

DataSource open_device_source(const Session &session,
                              std::shared_ptr<HostReadSource> source,
                              std::optional<HostReadAssemblyLimits> assembly_limits) {
    return detail::open_host_read_source(session,
                                         std::move(source),
                                         assembly_limits,
                                         vx_cuda_data_source_new_read_source);
}

DataSource open_device_source(const Session &session,
                              std::shared_ptr<HostReadSource> source,
                              const FileMetadata &metadata,
                              std::optional<HostReadAssemblyLimits> assembly_limits,
                              uint32_t segment_concurrency) {
    return detail::open_host_read_source(
        session,
        std::move(source),
        assembly_limits,
        [&metadata, segment_concurrency](const vx_session *raw_session,
                                         const vx_host_read_source *raw_source,
                                         const vx_host_read_assembly_limits *limits,
                                         vx_error **error) {
            return vx_cuda_data_source_new_read_source_scheduled(raw_session,
                                                                 raw_source,
                                                                 limits,
                                                                 detail::Access::c_ptr(metadata),
                                                                 segment_concurrency,
                                                                 error);
        });
}

static int32_t invoke_direct_device_read(void *context,
                                         vx_cuda_device_read_range *ranges,
                                         size_t count,
                                         int32_t device,
                                         void *stream,
                                         void *stream_owner,
                                         void (*release_stream)(void *),
                                         char *message,
                                         size_t capacity) noexcept {
    try {
        // Adopt before validating context, including every exceptional return.
        std::shared_ptr<void> owner;
        if (release_stream) {
            owner = std::shared_ptr<void>(stream_owner, release_stream);
        }
        auto &source = *static_cast<std::shared_ptr<HostReadSource> *>(context);
        auto *reader = dynamic_cast<DeviceReadSource *>(source.get());
        if (!reader) {
            throw std::runtime_error("missing device reader");
        }
        if (release_stream) {
            reader->read_device_ranges_async({ranges, count}, device, stream, std::move(owner));
        } else {
            reader->read_device_ranges({ranges, count}, device, stream);
        }
        return 0;
    } catch (const std::exception &e) {
        if (message && capacity) {
            auto n = std::min(capacity - 1, std::strlen(e.what()));
            std::memcpy(message, e.what(), n);
            message[n] = 0;
        }
    } catch (...) {
        if (message && capacity) {
            message[0] = 0;
        }
    }
    return 1;
}

DataSource open_direct_device_source(const Session &session,
                                     std::shared_ptr<DeviceReadSource> source,
                                     const FileMetadata &metadata,
                                     HostReadAssemblyLimits assembly_limits,
                                     uint32_t segment_concurrency) {
    bool const asynchronous = source && source->asynchronous_device_reads();
    return detail::open_host_read_source(
        session,
        std::move(source),
        assembly_limits,
        [&metadata, segment_concurrency, asynchronous](const vx_session *raw_session,
                                                       const vx_host_read_source *raw_source,
                                                       const vx_host_read_assembly_limits *limits,
                                                       vx_error **error) {
            if (asynchronous) {
                return vx_cuda_data_source_new_device_read_source_async(
                    raw_session,
                    raw_source,
                    limits,
                    detail::Access::c_ptr(metadata),
                    segment_concurrency,
                    [](void *context,
                       vx_cuda_device_read_range *ranges,
                       size_t count,
                       int32_t device,
                       void *stream,
                       void *owner,
                       void (*release)(void *),
                       char *message,
                       size_t capacity) noexcept -> int32_t {
                        return invoke_direct_device_read(context,
                                                         ranges,
                                                         count,
                                                         device,
                                                         stream,
                                                         owner,
                                                         release,
                                                         message,
                                                         capacity);
                    },
                    error);
            }
            return vx_cuda_data_source_new_device_read_source(
                raw_session,
                raw_source,
                limits,
                detail::Access::c_ptr(metadata),
                segment_concurrency,
                [](void *context,
                   vx_cuda_device_read_range *ranges,
                   size_t count,
                   int32_t device,
                   void *stream,
                   char *message,
                   size_t capacity) noexcept -> int32_t {
                    return invoke_direct_device_read(context,
                                                     ranges,
                                                     count,
                                                     device,
                                                     stream,
                                                     nullptr,
                                                     nullptr,
                                                     message,
                                                     capacity);
                },
                error);
        });
}

static void validate_output_policy(OutputBatchingPolicy policy) {
    switch (policy) {
    case OutputBatchingPolicy::Default:
    case OutputBatchingPolicy::NaturalBoundaries:
        return;
    default:
        throw VortexException("Unknown output batching policy", ErrorCode::InvalidArgument);
    }
}

std::vector<Batch> scan_partition(const Session &session,
                                  const PartitionSpec &spec,
                                  StreamView stream,
                                  rmm::device_async_resource_ref mr,
                                  TransferOptions transfer) {
    validate_output_policy(spec.output_batching_policy);
    if (spec.row_range && spec.row_range->begin > spec.row_range->end) {
        throw VortexException("Vortex row range begin exceeds end", ErrorCode::InvalidArgument);
    }
    const auto source = DataSource::open(session, {local_file_path(spec.path)});
    SourcePartitionSpec source_spec {};
    source_spec.row_range = spec.row_range;
    source_spec.projection = spec.projection;
    source_spec.filter = spec.filter;
    source_spec.output_batching_policy = spec.output_batching_policy;
    return scan_source_partition(source, source_spec, stream, mr, transfer);
}

void internal::validate_export_fields(const Session &session,
                                      const std::vector<StructField> &fields,
                                      const SourcePartitionSpec &spec) {
    const auto projected_field = [&](const std::string &name) -> const DataType * {
        if (!spec.projection.empty() &&
            std::find(spec.projection.begin(), spec.projection.end(), name) == spec.projection.end()) {
            return nullptr;
        }
        const auto field =
            std::find_if(fields.begin(), fields.end(), [&](const auto &field) { return field.name == name; });
        return field == fields.end() ? nullptr : &field->dtype;
    };
    // Arrow conversion is fallible even for types omitted from the FFI variant enum.
    const auto numeric_format = [&](const std::string &name) -> std::string {
        const auto *field = projected_field(name);
        if (!field) {
            return {};
        }
        try {
            const schema_owner schema {dtype::struct_({{name, *field}}).to_arrow(session)};
            const auto &child = *schema.value.children[0];
            if (child.metadata == nullptr && child.dictionary == nullptr) {
                return child.format;
            }
        } catch (const VortexException &) {
            // Types without an Arrow representation cannot supply a numeric carrier.
        }
        return {};
    };
    std::unordered_set<std::string> numeric_fields;
    for (const auto &target : spec.decimal_export_fields) {
        const auto format = numeric_format(target.name);
        const auto comma = format.find(',');
        int scale = 0;
        if (!numeric_fields.insert(target.name).second ||
            (target.bit_width != 32 && target.bit_width != 64) || !format.starts_with("d:") ||
            comma == std::string::npos ||
            std::from_chars(format.data() + comma + 1, format.data() + format.size(), scale).ec !=
                std::errc {} ||
            scale > (target.bit_width == 32 ? 9 : 18)) {
            throw VortexException("Invalid decimal export field: " + target.name, ErrorCode::InvalidArgument);
        }
    }
    for (const auto &target : spec.integer_export_fields) {
        const auto format = numeric_format(target.name);
        const bool integer =
            format.size() == 1 && std::string_view("cCsSiIlL").find(format[0]) != std::string_view::npos;
        if (!numeric_fields.insert(target.name).second || (!integer && format != "tdD" && format != "tdm") ||
            (target.bit_width != 8 && target.bit_width != 16 && target.bit_width != 32 &&
             target.bit_width != 64)) {
            throw VortexException("Invalid integer export field: " + target.name, ErrorCode::InvalidArgument);
        }
    }
    for (const auto &name : spec.dictionary_export_fields) {
        if (!projected_field(name)) {
            throw VortexException("Invalid dictionary export field: " + name, ErrorCode::InvalidArgument);
        }
    }
}

std::vector<Batch> scan_source_partition(const DataSource &source,
                                         const SourcePartitionSpec &spec,
                                         StreamView stream,
                                         rmm::device_async_resource_ref mr,
                                         TransferOptions transfer) {
    if (spec.fused_outcome) {
        *spec.fused_outcome = {};
    }
    validate_output_policy(spec.output_batching_policy);
    const auto &session = detail::Access::session(source);
    if (spec.row_range && spec.row_range->begin > spec.row_range->end) {
        throw VortexException("Vortex row range begin exceeds end", ErrorCode::InvalidArgument);
    }
    if (spec.selection) {
        const auto &indices = spec.selection->indices;
        if (spec.selection->kind != Selection::Kind::Include &&
            spec.selection->kind != Selection::Kind::Exclude) {
            throw VortexException("Unknown Vortex selection kind", ErrorCode::InvalidArgument);
        }
        if (std::adjacent_find(indices.begin(), indices.end(), [](auto a, auto b) { return a >= b; }) !=
            indices.end()) {
            throw VortexException("Vortex selection indices must be strictly increasing and unique",
                                  ErrorCode::InvalidArgument);
        }
    }
    const auto fields = source.dtype().struct_fields();
    if (!fields) {
        throw VortexException("Vortex projection requires a struct root", ErrorCode::InvalidArgument);
    }
    ScanOptions options;
    options.ordered = true;
    options.output_batching_policy = spec.output_batching_policy;
    options.filter = spec.filter;
    if (!spec.projection.empty()) {
        auto names = spec.projection;
        std::sort(names.begin(), names.end());
        if (const auto duplicate = std::adjacent_find(names.begin(), names.end()); duplicate != names.end()) {
            throw VortexException("Duplicate Vortex projection field: " + *duplicate,
                                  ErrorCode::InvalidArgument);
        }
        options.projection = expr::root().select(spec.projection);
        for (const auto &name : spec.projection) {
            if (std::none_of(fields->begin(), fields->end(), [&name](const auto &field) {
                    return field.name == name;
                })) {
                throw VortexException("Unknown Vortex projection field: " + name, ErrorCode::InvalidArgument);
            }
        }
    }
    if (spec.filter) {
        vx_error *error = nullptr;
        const auto dtype = source.dtype();
        const int status = vx_expression_validate_filter(detail::Access::c_ptr(*spec.filter),
                                                         detail::Access::c_ptr(dtype),
                                                         &error);
        detail::throw_on_error(error);
        if (status != 0) {
            throw VortexException("Vortex filter validation failed", ErrorCode::Compute);
        }
    }
    internal::validate_export_fields(session, *fields, spec);
    std::vector<vx_view> dictionary_fields;
    for (const auto &name : spec.dictionary_export_fields) {
        dictionary_fields.push_back({name.data(), name.size()});
    }
    const auto device_id = check_session_stream(session, stream);
    if (spec.selection) {
        if (spec.selection->indices.empty()) {
            // An empty include selects no rows. An empty exclude leaves the range unchanged.
            if (spec.selection->kind == Selection::Kind::Include) {
                return {};
            }
        } else {
            options.selection = spec.selection;
        }
    }
    if (spec.row_range) {
        // The C API treats 0,0 as all rows. The optional C++ range treats it as empty.
        if (spec.row_range->begin == spec.row_range->end) {
            return {};
        }
        auto end = spec.row_range->end;
        const auto count = source.row_count();
        if (count.type() == EstimateType::Exact) {
            if (spec.row_range->begin >= count.value()) {
                return {};
            }
            end = std::min(end, count.value());
        }
        options.row_range = RowRange {spec.row_range->begin, end};
    }
    if (spec.fused_filter && (spec.filter || spec.selection)) {
        throw VortexException("Fused export requires a projection-only partition",
                              ErrorCode::InvalidArgument);
    }
    FusedFilterOutcome fused_outcome;
    bool all_row_filtered = true;
    bool all_predicates_enforced = true;
    std::vector<vx_cuda_decode_range> ranges;
    if (spec.fused_filter) {
        for (const auto &range : spec.fused_filter->ranges) {
            ranges.push_back({{range.name.data(), range.name.size()}, range.lo, range.hi});
        }
    }
    std::vector<vx_cuda_membership_source> membership;
    std::vector<vx_cuda_equality_source> equalities;
    std::vector<std::vector<vx_view>> equality_values;
    if (spec.fused_filter) {
        for (const auto &member : spec.fused_filter->membership) {
            membership.push_back(
                {{member.name.data(), member.name.size()},
                 const_cast<MembershipSource *>(&member),
                 [](void *ctx,
                    const void *keys,
                    vx_cuda_key_type type,
                    int64_t rows,
                    const uint32_t *prior,
                    void *stream,
                    uint32_t *out) -> int {
                     try {
                         const auto index = static_cast<unsigned>(type);
                         if (index >= 8) {
                             return -1;
                         }
                         return static_cast<MembershipSource *>(ctx)
                             ->probe(keys, 8u << (index % 4), index < 4, rows, prior, stream, out);
                     } catch (...) {
                         return -1;
                     }
                 },
                 member.selectivity_rank,
                 member.num_keys,
                 member.generation});
        }
        equality_values.reserve(spec.fused_filter->equalities.size());
        for (const auto &equality : spec.fused_filter->equalities) {
            auto &values = equality_values.emplace_back();
            for (const auto &value : equality.values) {
                values.push_back({value.data(), value.size()});
            }
            equalities.push_back(
                {{equality.name.data(), equality.name.size()}, values.data(), values.size()});
        }
    }
    std::vector<vx_view> filter_only_fields;
    if (spec.fused_filter) {
        for (const auto &name : spec.fused_filter->filter_only_fields) {
            filter_only_fields.push_back({name.data(), name.size()});
        }
    }
    const vx_cuda_fused_filter_options fused_options {
        ranges.data(),
        ranges.size(),
        membership.data(),
        membership.size(),
        equalities.data(),
        equalities.size(),
        spec.fused_filter && spec.fused_filter->whole_filter,
        spec.fused_filter ? spec.fused_filter->max_selectivity : 0.35,
        spec.fused_filter ? spec.fused_filter->full_route_max_selectivity : 0.10,
        filter_only_fields.data(),
        filter_only_fields.size()};
    auto scan = source.scan(options);
    std::vector<Batch> result;
    while (auto partition = scan.next_partition()) {
        const auto input = std::make_shared<stream_owner>();
        vx_error *error = nullptr;
        const vx_cuda_scan_options export_options {
            VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE | VX_CUDA_SCAN_FLAG_VARBIN |
                (transfer.require_gpu_decode ? VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE : 0u),
            0};
        std::vector<vx_cuda_decimal_export_field> decimal_fields;
        for (const auto &field : spec.decimal_export_fields) {
            decimal_fields.push_back({{field.name.data(), field.name.size()}, field.bit_width});
        }
        std::vector<vx_cuda_integer_export_field> integer_fields;
        for (const auto &field : spec.integer_export_fields) {
            integer_fields.push_back(
                {{field.name.data(), field.name.size()}, field.bit_width, field.is_signed});
        }
        const int status = vx_cuda_partition_scan_arrow_device_stream_with_fused_filter(
            detail::Access::c_ptr(session),
            std::move(*partition).release(),
            &export_options,
            decimal_fields.data(),
            decimal_fields.size(),
            dictionary_fields.data(),
            dictionary_fields.size(),
            integer_fields.data(),
            integer_fields.size(),
            spec.fused_filter ? &fused_options : nullptr,
            &input->value,
            &error);
        detail::throw_on_error(error);
        if (status != 0) {
            throw VortexException("Vortex partition export failed", ErrorCode::Compute);
        }
        auto schema = std::make_shared<schema_owner>();
        if (filter_only_fields.empty()) {
            check_stream(input->value.get_schema(&input->value, &schema->value), input);
        }
        while (true) {
            if (!filter_only_fields.empty()) {
                schema = std::make_shared<schema_owner>();
            }
            auto owner = std::make_unique<import_owner>(session, schema);
            if (filter_only_fields.empty()) {
                check_stream(input->value.get_next(&input->value, &owner->array), input);
            } else {
                const int next_status =
                    vx_cuda_stream_next_fused_batch(&input->value, &owner->array, &schema->value, &error);
                detail::throw_on_error(error);
                if (next_status != 0) {
                    throw VortexException("Fused batch export failed", ErrorCode::Compute);
                }
            }
            if (owner->array.array.release == nullptr) {
                break;
            }
            if (owner->array.device_type != ARROW_DEVICE_CUDA || owner->array.device_id != device_id) {
                throw VortexException("Arrow Device array does not match the selected CUDA device",
                                      ErrorCode::InvalidArgument);
            }
            // Check identity before creating events or waiting on producer buffers.
            check_session_stream(session, stream);
            if (schema->value.n_children == 0 && owner->array.array.length > 0) {
                throw VortexException("A nonempty cuDF batch must retain a row-count column",
                                      ErrorCode::InvalidArgument);
            }
            auto owned = std::make_unique<Batch::state>(std::move(owner), stream);
            if (!filter_only_fields.empty()) {
                for (const auto &name : spec.fused_filter->filter_only_fields) {
                    bool present = false;
                    for (int64_t i = 0; i < schema->value.n_children; ++i) {
                        const auto *field = schema->value.children[i]->name;
                        present |= field != nullptr && name == field;
                    }
                    if (!present) {
                        owned->omitted_fields.push_back(name);
                    }
                }
            }
            owned->import(mr);
            result.push_back(Batch(std::move(owned)));
        }
        if (spec.fused_filter) {
            vx_cuda_fused_filter_outcome outcome {};
            const int outcome_status = vx_cuda_stream_fused_filter_outcome(&input->value, &outcome, &error);
            detail::throw_on_error(error);
            if (outcome_status != 0) {
                throw VortexException("Fused outcome read failed", ErrorCode::Compute);
            }
            fused_outcome.input_rows += outcome.input_rows;
            fused_outcome.survivors += outcome.survivors;
            fused_outcome.batches += outcome.batches;
            fused_outcome.compacted_batches += outcome.compacted_batches;
            fused_outcome.filter_only_columns += outcome.filter_only_columns;
            fused_outcome.selection_unprofitable |= outcome.selection_unprofitable;
            all_predicates_enforced &= outcome.predicates_enforced;
            all_row_filtered &= outcome.row_filtered;
        }
    }
    fused_outcome.row_filtered = fused_outcome.batches != 0 && all_row_filtered;
    fused_outcome.predicates_enforced = fused_outcome.batches != 0 && all_predicates_enforced;
    if (spec.fused_outcome) {
        *spec.fused_outcome = fused_outcome;
    }
    return result;
}

} // namespace vortex::cudf
