// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include <vortex/data_source.hpp>
#include <vortex/dtype.hpp>
#include <vortex/expression.hpp>
#include <vortex/scan.hpp>
#include <vortex/session.hpp>
#include <vortex/writer.hpp>
#include <vortex_cuda_host_read.h>

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace vortex::cudf {

using StreamView = std::remove_cv_t<decltype(::cudf::get_default_stream())>;

using ::vortex::TypeSupport;

/**
 * Whether a dtype can be exported for cuDF's from_arrow_device.
 * STRUCT inputs are checked as a scan_partition root: non-nullable, unique top-level
 * field names, and zero fields allowed for empty results. Positive-length batches
 * require at least one column to carry the row count. Other dtypes are checked as columns.
 * Recurses through nested fields. For per-column admission, including STRUCT columns,
 * use supported(session, dtype::struct_({field})).
 * Applies readable() to reject schema shapes affected by StructReader validity loss.
 * This does not inspect encodings, row counts, or values and never initializes CUDA.
 * Fixed-size lists are exported as ordinary Arrow lists by the CUDA exporter.
 */
TypeSupport supported(const DataType &dtype);

/** Check a dtype with the same root/column rules using the caller's Arrow conversion registry. Never
 * initializes CUDA. */
TypeSupport supported(const Session &session, const DataType &dtype);

/** Sentinel-free [begin, end) range before filtering; equal endpoints select no rows. */
struct SplitRows {
    uint64_t begin;
    uint64_t end;
};

/** A re-executable split of one local file. */
struct PartitionSpec {
    // One local file with a UTF-8 resolved path. URLs, globs, and ASCII controls are rejected.
    // object_store::local::is_valid_file_path reserves filenames with only digits after the first '#'.
    std::string path;
    // nullopt scans every row; equal endpoints (including 0,0) return no batches.
    std::optional<SplitRows> row_range;
    // Empty means all columns. Otherwise the result follows this order.
    std::vector<std::string> projection;
    std::optional<Expression> filter;
    OutputBatchingPolicy output_batching_policy = OutputBatchingPolicy::Default;
};

/** Write-time fixture profile. Runtime integration settings never change encoded bytes. */
enum class CompressionProfile { Cuda, None };
struct WriteOptions {
    std::size_t block_rows = 0;
    CompressionProfile compression = CompressionProfile::Cuda;
};
/** Open a CUDA-flat writer with explicit compression. The default uses the existing writer. */
Writer open_writer(const Session &session,
                   const std::string &path,
                   const DataType &dtype,
                   WriteOptions options = {});

/** Coarse pin integration mechanisms. All enabled preserves the existing scan paths. */
struct IntegrationOptions {
    bool engine_types = true;
    bool engine_memory = true;
    bool prepared_scans = true;
    bool encoded_filters = true;
    bool fused_filter = false;
    bool fused_strings = true;
    bool fused_membership = true;
    bool fused_decline_memo = true;
};

/** Independent CUDA session. Disabling engine memory selects a private, non-trimming pool.
 * Existing sources/exports retain their session and policy. */
Session with_integration_options(const Session &session, IntegrationOptions options);

/** A checked physical decimal carrier. The scan consumer restores logical SQL metadata. */
struct DecimalExportField {
    std::string name;
    uint32_t bit_width;
};

/** A checked physical integer/DATE carrier. Consumer restores logical SQL metadata. */
struct IntegerExportField {
    std::string name;
    uint32_t bit_width;
    bool is_signed;
};

/** Inclusive bounds [lo, hi] on decoded values of the named field. */
struct DecodeRange {
    std::string name;
    int64_t lo;
    int64_t hi;
};
/** Runtime callback: keys, physical bit width/signedness, rows, prior words, stream, out words.
 * Returns 0 applied, 1 declined, negative error; never synchronizes the supplied stream. */
struct MembershipSource {
    std::string name;
    std::function<int(const void *, uint32_t, bool, int64_t, const uint32_t *, void *, uint32_t *)> probe;
    uint8_t selectivity_rank = 255;
    uint64_t num_keys = 0;
    /** Process-unique immutable filter or filter-set version, stable across range calls.
     * Zero disables predicate history. Never reuse for changed contents. */
    uint64_t generation = 0;
};
/** Match any listed UTF-8 value byte for byte. The projected string column becomes a
 * Boolean answer with the same name and nullability, even when compaction declines. */
struct EqualitySource {
    std::string name;
    std::vector<std::string> values;
};
/** Optional resident scan optimization. Sources are combined with AND. The caller
 * must still apply the residual filter unless FusedFilterOutcome::row_filtered is true.
 * Set whole_filter only if the ranges and equalities cover the complete row predicate.
 * Membership probes cannot establish whole-filter coverage. */
struct FusedFilterOptions {
    std::vector<DecodeRange> ranges;
    std::vector<MembershipSource> membership;
    std::vector<EqualitySource> equalities;
    bool whole_filter = false;
    double max_selectivity = 0.35;
    double full_route_max_selectivity = 0.10;
    // Unique projected range fields without equality answers. Only compacted whole-filter
    // batches omit them. Check Batch::omitted_fields() on each batch for its actual schema.
    // Keep at least one output column for nonempty batches.
    std::vector<std::string> filter_only_fields;
};
struct FusedFilterOutcome {
    uint64_t input_rows = 0, survivors = 0, batches = 0, compacted_batches = 0;
    uint64_t filter_only_columns = 0;
    // True only for a nonempty set of batches with whole_filter, no membership sources
    // and successful compaction of every batch in every partition. Only this result
    // permits skipping the residual. predicates_enforced alone covers only equalities.
    bool row_filtered = false, selection_unprofitable = false, predicates_enforced = false;
};

struct SourcePartitionSpec {
    // nullopt scans every row; equal endpoints (including 0,0) return no batches.
    std::optional<SplitRows> row_range;
    // Empty means all columns. Otherwise the result follows this order.
    std::vector<std::string> projection;
    std::optional<Expression> filter;
    // Strictly increasing, unique absolute file-row IDs, intersected with row_range.
    // Include-empty selects no rows; exclude-empty selects every row in the range.
    std::optional<Selection> selection;
    OutputBatchingPolicy output_batching_policy = OutputBatchingPolicy::Default;
    // Only these eligible string fields may remain dictionaries; all others decode normally.
    std::vector<std::string> dictionary_export_fields;
    // Checked physical decimal exports. Consumer restores declared SQL metadata.
    std::vector<DecimalExportField> decimal_export_fields;
    std::vector<IntegerExportField> integer_export_fields;
    std::optional<FusedFilterOptions> fused_filter;
    // Written on successful return. With no outcome or row_filtered == false, apply
    // the residual using the substituted Boolean answers. An omitted range field
    // already passed its predicate in that batch. Keep all residual inputs projected.
    FusedFilterOutcome *fused_outcome = nullptr;
};

/** CUDA execution options for one scan. */
struct TransferOptions {
    // Reject CPU decoder fallback; host predicates, metadata and canonical handling remain allowed.
    bool require_gpu_decode = false;
};

/**
 * A move-only owner for an Arrow Device array, its schema, and the cuDF import view.
 * The session's CUDA context must be current on the calling thread for every method, move, and
 * destruction. A matching device ordinal alone is insufficient.
 *
 * Queue view() reads on the scan stream, or call wait_for_import() on another
 * explicit stream before enqueueing reads. record_reader_event() is a post-read hook. These view streams and
 * import resources must outlive the batch (and retirement if defer_release is enabled). Copy streams
 * need not outlive the batch; obey the returned table's stream/resource lifetime requirements.
 * By default destruction records view completion events and synchronizes those
 * and the already-recorded copy events before releasing Arrow buffers and import allocations. It can block
 * and must not run in a CUDA host callback. Const methods may run concurrently; destruction and moves require
 * exclusive access. Callers must order submissions on each stream and use thread-safe resources. Failed CUDA
 * ordering (including runtime unloading) leaks the array and import owners rather than releasing live
 * buffers. Event-destruction errors are ignored.
 */
class Batch {
public:
    Batch(const Batch &) = delete;
    Batch &operator=(const Batch &) = delete;
    Batch(Batch &&) noexcept;
    Batch &operator=(Batch &&) noexcept;
    ~Batch();

    /** A zero-copy view valid until this batch is destroyed or assigned to. */
    ::cudf::table_view view() const;
    /** Fields absent from this batch after whole-filter compaction, in request order. */
    const std::vector<std::string> &omitted_fields() const;

    /**
     * Wait for import on an explicit stream without a host sync, and register it for reads.
     * Call before the first view() read on a stream other than the scan stream.
     * The stream must outlive the batch.
     */
    void wait_for_import(StreamView stream) const;

    /**
     * Register an explicit stream after enqueueing view() reads already ordered after import.
     * This post-read hook does not wait for import. The stream must outlive the batch;
     * destruction records its final completion event, covering all later work on the stream.
     * Any registration failure retains the owners, since reads may already be in flight.
     */
    void record_reader_event(StreamView stream) const;

    /**
     * Copy after import and record completion on the calling thread before returning.
     * Completed copy events are synchronized before pruning them on a later call.
     * Legacy and per-thread default streams throw VortexException with InvalidArgument.
     * The copy stream need not outlive this batch.
     */
    std::unique_ptr<::cudf::table> to_table(StreamView stream, rmm::device_async_resource_ref mr) const;

    /** Consume this batch into owned cuDF column wrappers without copying device buffers.
     * Each buffer retains the Arrow/import owners and fences its final deallocation stream,
     * including after cuDF rebinds or moves columns. Retirement remains asynchronous.
     * Only zero-offset imported columns are supported; a sliced view is rejected.
     * Values remain shared and must be read-only, as with view(); owning the wrappers does
     * not grant permission to mutate buffers that may alias a resident source.
     * A separate handoff stream need only live until its buffers are rebound or released,
     * unless also registered for view reads. The original scan stream and import resource
     * must outlive deferred retirement. The returned buffers cannot grow in place.
     * Operations needing new storage must use their own allocator.
     */
    std::unique_ptr<::cudf::table> release_table(StreamView stream) &&;

    /** Opt into event-polled retirement when this batch is destroyed. No host completion wait
     * runs on the destroying thread. All registered streams and import resources must remain
     * alive until retirement; a retained session keeps its CUDA context alive. Call only while
     * exclusively owning this batch. Failed ordering retains the import rather than freeing it.
     */
    void defer_release();

    /** Drain opt-in retirements before destroying their streams/resources. Stop submissions
     * first. Intended for resource teardown, never a scan's submitting path. Ordering failures
     * quarantine their imports and are not permission to release live buffers.
     */
    static void drain_deferred_releases();

private:
    struct state;
    void reset() noexcept;
    void record_buffer_release(StreamView stream) const noexcept;
    explicit Batch(std::unique_ptr<state> owned);
    std::unique_ptr<state> state_;

    friend std::vector<Batch> scan_source_partition(const DataSource &source,
                                                    const SourcePartitionSpec &spec,
                                                    StreamView stream,
                                                    rmm::device_async_resource_ref mr,
                                                    TransferOptions transfer);
};

/**
 * Create a reusable CUDA session on device 0. CUDA initialization errors throw VortexException.
 *
 * A session may cache footers by resolved path. Files scanned through a session must
 * not be modified or replaced in place while that session lives. Prefer writing a
 * different file after canonicalization. To read a rewritten file, use a session
 * from a separate make_session() or Session::adopt() of a newly created C session.
 * Session copies and sessions retained by Batch share the same cache; symlinks and
 * '..' aliases resolve to the same path.
 */
Session make_session();

/** Create an independent reusable CUDA session on device_id. Negative and unavailable IDs throw
 * VortexException. Restores the calling thread's current CUDA context on success and failure.
 * The same file immutability contract as make_session() applies. */
Session make_session(int device_id);

/** Register the CUDA-flat layout on any session, including CPU-only sessions. Never initializes
 * CUDA. Needed before a non-CUDA session can read CUDA-flat files. Idempotent. */
void register_cuda_layout(const Session &session);

/**
 * Open one local file with device-placed data reads, retained for repeated requests.
 *
 * Footer, zone-map and list-offset segments are read on the host (pruning and bounded list reads
 * inspect them on the CPU); data segments are staged through the session's pinned pool to the
 * device and are never cached on the host. Use with
 * scan_source_partition() for projection and row-range requests; filters and selections (other
 * than an empty exclude) throw InvalidArgument, since CPU predicate and selection evaluation
 * cannot read device-resident blocks. Filter on the GPU after export. Encodings and expressions
 * without a CUDA kernel (for example a dictionary of structs, or the validity merge for a nullable
 * struct nested in a nullable struct) throw at export, since device-resident blocks have no CPU
 * decode fallback. Requests that select no
 * rows (an empty row range, a range starting at or past the row count, or an empty include
 * selection) return no batches before the source is scanned, so they skip that check; projection
 * and filter-type validation still apply. layout_splits() is supported. Requires a CUDA session
 * from make_session() with its context current; sessions without CUDA state throw
 * InvalidArgument. Path rules match scan_partition().
 *
 * Device placement does not choose the output batching policy. The default policy sub-splits each
 * layout block into ~100k-row batches, repeating every column's decode/export launches per batch;
 * set SourcePartitionSpec::output_batching_policy = NaturalBoundaries for one batch per block
 * (larger batches hold more device memory at once). NaturalBoundaries breaks batches at every
 * block boundary of any projected column, so with differently chunked columns one
 * layout_splits() interval can still yield several batches. Under any policy, a batch whose
 * string/binary values exceed the Arrow i32 offset range is exported as several row slices
 * when dictionaries are decoded and no selective dictionary export is requested. A single value
 * above that range, or a projection with list columns, still throws.
 */
DataSource open_device_source(const Session &session, const std::string &path, bool direct_io = false);

/**
 * Open an immutable local file for direct GPU reads from a read-only mmap.
 * Requires Linux and CUDA pageable memory access (HMM or hardware coherence); unsupported
 * devices throw instead of falling back. Uses the OS page cache without pinned staging or
 * explicit H2D copies. Scan restrictions match open_device_source(). The file must remain
 * unchanged until the source and every derived batch are released. Batches retain the mapping;
 * final mapping release synchronizes its CUDA context before unmapping.
 */
DataSource open_mmap_source(const Session &session, const std::string &path);

/** Immutable externally owned encoded range: location 0 device, 1 pinned host. */
struct ResidentRange {
    uint64_t offset;
    uint64_t length;
    const void *ptr;
    int32_t location;
    int32_t device_ordinal;
};

/** Open a resident data plane, retaining keepalive through the last derived handle.
 * Metadata still comes from path; data misses error. Device ranges are borrowed, host ranges
 * transfer directly to the GPU. Storage must remain immutable until keepalive is released.
 * All ranges must name the session's device. Final release synchronizes its CUDA context.
 * Filters and selections are admitted when the opening session enables encoded_filters,
 * independently of prepared_scans.
 */
DataSource open_resident_source(const Session &session,
                                const std::string &path,
                                std::vector<ResidentRange> ranges,
                                std::shared_ptr<void> keepalive);

/** Open resident ranges with control-plane reads through the retained source that supplied
 * their bytes. No pathname is reopened. The source and ranges must share a file generation.
 * Storage lifetime, placement and synchronization follow the path overload.
 */
DataSource open_resident_source(const Session &session,
                                std::shared_ptr<HostReadSource> source,
                                std::vector<ResidentRange> ranges,
                                std::shared_ptr<void> keepalive);

/**
 * Open one file through caller-supplied host reads with device-placed data segments.
 *
 * The source supplies every byte, so a caller's I/O stack and cache front the reads; data segments
 * are then staged through the session's pinned pool to the device. Ownership and validation follow
 * DataSource::from_read_source(); assembly limits are required for reads above the source's
 * max_read_bytes. Request semantics match open_device_source(session, path).
 */
DataSource open_device_source(const Session &session,
                              std::shared_ptr<HostReadSource> source,
                              std::optional<HostReadAssemblyLimits> assembly_limits = std::nullopt);

/** Open without footer I/O using metadata captured from this reader's immutable generation.
 * The caller must validate that generation before opening. Data reads still use the reader.
 * segment_concurrency=0 preserves max_batch_ranges. Values 1..63 require assembly;
 * callback shape, transport permits and memory budgets are unchanged.
 */
DataSource open_device_source(const Session &session,
                              std::shared_ptr<HostReadSource> source,
                              const FileMetadata &metadata,
                              std::optional<HostReadAssemblyLimits> assembly_limits = std::nullopt,
                              uint32_t segment_concurrency = 0);

using DeviceReadRange = vx_cuda_device_read_range;

/** Host control reader with completion-before-return reads into final device destinations.
 * The provider retains generation/cache resources and drains all DMA on success and failure,
 * unless it explicitly opts into the asynchronous callback contract below.
 */
class DeviceReadSource : public HostReadSource {
public:
    virtual void read_device_ranges(std::span<DeviceReadRange> ranges, int device, void *stream) = 0;
    /** Opt into submission-only callbacks. Copies must use the supplied stream and sources
     * must remain owned through completion, on success and failure. Vortex records events,
     * tracks destination writes and retains destinations/admission until completion. */
    virtual bool asynchronous_device_reads() const noexcept {
        return false;
    }
    /** Called only for async providers. completion_owner retains the supplied stream.
     * Record source-retirement events before returning. Deferred retirement may use those
     * events or provider-owned streams; it must never access the supplied stream. */
    virtual void read_device_ranges_async(std::span<DeviceReadRange> ranges,
                                          int device,
                                          void *stream,
                                          std::shared_ptr<void>) {
        read_device_ranges(ranges, device, stream);
    }
};

/** Open using host control reads and bounded device callbacks sharing the host admission.
 * Requires assembly limits; live limits cover host and device encoded buffers together,
 * through their last clones/slices. Decoded output and allocator pool reserves are separate.
 */
DataSource open_direct_device_source(const Session &session,
                                     std::shared_ptr<DeviceReadSource> source,
                                     const FileMetadata &metadata,
                                     HostReadAssemblyLimits assembly_limits,
                                     uint32_t segment_concurrency = 0);

/**
 * Scan one file through the host-read partition path with decoded dictionaries.
 *
 * The footer-cache immutability contract is documented on make_session().
 *
 * Local paths are canonicalized against the process working directory before
 * opening the C data source; resolution failures, non-regular files, and unreadable files throw Io.
 * Any "://" (regardless of scheme/case), ASCII controls, globs, filenames with only digits after
 * the first '#', duplicate projection names, and reversed ranges throw
 * VortexException with InvalidArgument. Projection validation includes empty splits.
 * Filters are bound and optimized against the file dtype on every split, including
 * empty ranges, out-of-file ranges, and zero-row files. Binding failures throw Compute;
 * non-boolean filters throw InvalidArgument. Row-dependent errors require row evaluation.
 * Callers must decline nullable struct roots at plan time using DataSource::dtype().
 * The per-batch check also rejects struct roots with null rows with InvalidArgument.
 * The caller-stream handoff waits on producer sync_event without a host synchronization;
 * the producer may synchronize while computing validity counts.
 * mr covers cuDF import allocations. Vortex uses the session's effective memory pool.
 * Use a CUDA session from make_session() or Session::adopt(vx_cuda_session_new_on_device(...)).
 * Make the session's CUDA context current and pass an explicit stream from that context.
 * Every batch must identify that CUDA device.
 * Legacy and per-thread default streams throw InvalidArgument after CPU validation.
 * Vortex errors, including Arrow stream errors, throw VortexException.
 * Arrow stream failures report Compute; partition-export errors retain their Vortex code.
 * Fully filtered chunks yield no batch.
 *
 * Non-struct roots throw InvalidArgument for every projection, including on empty splits.
 * Positive-length batches with zero columns throw InvalidArgument because cuDF would lose the row count.
 */
std::vector<Batch> scan_partition(const Session &session,
                                  const PartitionSpec &spec,
                                  StreamView stream,
                                  rmm::device_async_resource_ref mr,
                                  TransferOptions transfer = {});

/**
 * Scan an already-open, single-file source using its retained session.
 * The caller must provide a source for exactly one immutable file; multi-file sources are unsupported.
 * The source session is the sole CUDA authority: its context must be current and stream must be explicit.
 * Validation, export, allocator, and Batch ownership contracts match scan_partition().
 * Selection uses absolute file-row IDs before filtering, without renumbering after a range or filter.
 * Unsorted or duplicate selection IDs throw InvalidArgument, including for empty ranges.
 * IDs outside the range/file do not select rows. Selection storage is copied before this call returns.
 * The source may be reused for subsequent requests and need not outlive returned batches.
 * For from_buffer sources, the borrowed file buffer must still outlive all derived batches.
 * This API does not promise that selected rows avoid decoding other rows in the same encoding block.
 */
std::vector<Batch> scan_source_partition(const DataSource &source,
                                         const SourcePartitionSpec &spec,
                                         StreamView stream,
                                         rmm::device_async_resource_ref mr,
                                         TransferOptions transfer = {});

} // namespace vortex::cudf
