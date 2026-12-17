// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// clang-format off

#pragma once

// THIS FILE IS AUTO-GENERATED, DO NOT MAKE EDITS DIRECTLY

#include <stddef.h>
#include <stdint.h>

#include "vortex.h"

/* Link against the CUDA-enabled FFI library that provides both the base Vortex FFI and these CUDA
 * entry points. Do not pass Vortex handles between independently linked Rust FFI libraries. */

#ifdef __cplusplus
extern "C" {
#endif

/* Definitions from the Arrow C Device data interface. Define USE_OWN_ARROW_DEVICE to skip them.
 * https://arrow.apache.org/docs/format/CDeviceDataInterface.html */
#if !defined(ARROW_C_DEVICE_DATA_INTERFACE) && !defined(USE_OWN_ARROW_DEVICE)
#define ARROW_C_DEVICE_DATA_INTERFACE

typedef int32_t ArrowDeviceType;
#define ARROW_DEVICE_CPU          1
#define ARROW_DEVICE_CUDA         2
#define ARROW_DEVICE_CUDA_HOST    3
#define ARROW_DEVICE_OPENCL       4
#define ARROW_DEVICE_VULKAN       7
#define ARROW_DEVICE_METAL        8
#define ARROW_DEVICE_VPI          9
#define ARROW_DEVICE_ROCM         10
#define ARROW_DEVICE_ROCM_HOST    11
#define ARROW_DEVICE_EXT_DEV      12
#define ARROW_DEVICE_CUDA_MANAGED 13
#define ARROW_DEVICE_ONEAPI       14
#define ARROW_DEVICE_WEBGPU       15
#define ARROW_DEVICE_HEXAGON      16

struct ArrowDeviceArray {
    struct ArrowArray array;
    int64_t device_id;
    ArrowDeviceType device_type;
    void *sync_event;
    int64_t reserved[3];
};
#endif

#if !defined(ARROW_C_DEVICE_STREAM_INTERFACE) && !defined(USE_OWN_ARROW_DEVICE)
#define ARROW_C_DEVICE_STREAM_INTERFACE
struct ArrowDeviceArrayStream {
    ArrowDeviceType device_type;
    int (*get_schema)(struct ArrowDeviceArrayStream *, struct ArrowSchema *out);
    int (*get_next)(struct ArrowDeviceArrayStream *, struct ArrowDeviceArray *out);
    const char *(*get_last_error)(struct ArrowDeviceArrayStream *);
    void (*release)(struct ArrowDeviceArrayStream *);
    void *private_data;
};
#endif

#ifdef __cplusplus
} // extern "C"
#endif


/**
 * Bypass the operating system page cache for pooled data-plane reads.
 * Footer, zone-map and list-offset reads remain buffered. Supported only on Linux.
 */
#define VX_CUDA_SCAN_FLAG_DIRECT_IO (1u << 0)

/**
 * Decode dictionaries into plain Arrow values. This is the default for all scan entry points
 * except `vx_cuda_partition_scan_arrow_device_stream`, which inherits the session policy.
 */
#define VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE (1u << 1)

/**
 * Preserve Arrow dictionaries. Cannot be combined with `VX_CUDA_SCAN_FLAG_DICTIONARY_DECODE`.
 * Every batch must share the first batch's dictionary shape; otherwise `get_next` fails with
 * "Arrow schema changed", including when a dictionary chunk is followed by a plain chunk.
 */
#define VX_CUDA_SCAN_FLAG_DICTIONARY_PRESERVE (1u << 2)

/**
 * Export strings and binary values with Arrow offsets and a contiguous data buffer.
 */
#define VX_CUDA_SCAN_FLAG_VARBIN (1u << 3)

/**
 * Export strings and binary values with Arrow views. Cannot be combined with
 * `VX_CUDA_SCAN_FLAG_VARBIN`.
 */
#define VX_CUDA_SCAN_FLAG_VARBIN_VIEW (1u << 4)

/**
 * Reject CPU decompression substituted for failed or unavailable GPU decoders.
 * Does not prohibit CPU predicates, canonical/empty handling, metadata or Arrow representation
 * work. Disabled by default.
 */
#define VX_CUDA_SCAN_FLAG_REQUIRE_GPU_DECODE (1u << 8)

/**
 * Disable direct engine carriers, selective dictionary preservation and small-dictionary export.
 */
#define VX_CUDA_INTEGRATION_DISABLE_ENGINE_TYPES (1u << 0)

/**
 * Use a private CUDA pool with release threshold u64::MAX instead of an engine pool.
 */
#define VX_CUDA_INTEGRATION_DISABLE_ENGINE_MEMORY (1u << 1)

/**
 * Rebuild resident trees and scan expressions rather than preparing them once.
 */
#define VX_CUDA_INTEGRATION_DISABLE_PREPARED_SCANS (1u << 2)

/**
 * Reject scan filters and selections on resident sources except selecting all rows or
 * excluding an empty index list. Projections and row ranges remain available.
 */
#define VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS (1u << 3)

/**
 * Enable the independent resident fused path (off in zero-initialized options).
 */
#define VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER (1u << 4)

/**
 * Disable fused decline memo within the opt-in fused path.
 */
#define VX_CUDA_INTEGRATION_DISABLE_FUSED_DECLINE_MEMO (1u << 5)

/**
 * Disable fused membership within the opt-in fused path.
 */
#define VX_CUDA_INTEGRATION_DISABLE_FUSED_MEMBERSHIP (1u << 6)

/**
 * Disable fused strings within the opt-in fused path.
 */
#define VX_CUDA_INTEGRATION_DISABLE_FUSED_STRINGS (1u << 7)

/**
 * Physical key type of a full-row-count carrier. SQL metadata remains with the caller.
 */
typedef enum vx_cuda_key_type {
  /**
   * i8 keys.
   */
  VX_CUDA_KEY_I8 = 0,
  /**
   * i16 keys.
   */
  VX_CUDA_KEY_I16 = 1,
  /**
   * i32 keys.
   */
  VX_CUDA_KEY_I32 = 2,
  /**
   * i64 keys.
   */
  VX_CUDA_KEY_I64 = 3,
  /**
   * u8 keys.
   */
  VX_CUDA_KEY_U8 = 4,
  /**
   * u16 keys.
   */
  VX_CUDA_KEY_U16 = 5,
  /**
   * u32 keys.
   */
  VX_CUDA_KEY_U32 = 6,
  /**
   * u64 keys.
   */
  VX_CUDA_KEY_U64 = 7,
} vx_cuda_key_type;

/**
 * Dictionary-preserving CUDA scan with an owned Arrow schema per batch.
 *
 * Logical dtype and CUDA device are fixed; physical schemas, dictionary values, and index widths
 * may vary. Uses `DictionaryExport::Preserve`; plain batches remain plain.
 * Retains runtime/session resources. Use and free only on the creating thread, without concurrent
 * or reentrant calls. Free with `vx_cuda_device_batches_free`.
 */
typedef struct vx_cuda_device_batches vx_cuda_device_batches;

/**
 * Integration mechanisms. Zero enables the default mechanisms; fused filtering is opt-in.
 */
typedef struct vx_cuda_integration_options {
  /**
   * Combination of VX_CUDA_INTEGRATION_DISABLE_* and VX_CUDA_INTEGRATION_ENABLE_FUSED_FILTER.
   */
  uint32_t disabled;
} vx_cuda_integration_options;

/**
 * Host CUDA pool and optional allocation/accounting callbacks. All callbacks must be thread-safe.
 * `allocate` returns a non-null charge token and writes the device pointer, or null on failure.
 * On failure its last output identifies this failure; zero means registration failed.
 * Nonzero failure tokens are owned by the Rust error, including through the C++ exception.
 * The allocation must come from `pool` on `stream`; Rust enqueues cuMemFreeAsync before releasing
 * its charge. `release` runs exactly once, including errors. No callback may unwind.
 */
typedef struct vx_cuda_memory_pool {
  /**
   * Borrowed cudaMemPool_t / CUmemoryPool, on the selected session's device.
   */
  void *pool;
  /**
   * Owned callback context; must keep the pool alive until release.
   */
  void *ctx;
  /**
   * Optional host allocator; paired with release_charge and release_failure.
   */
  void *(*allocate)(void*, size_t, void*, uint64_t*, uint64_t*);
  /**
   * Release a successful allocation's charge token, after its CUDA free is enqueued.
   */
  void (*release_charge)(void*);
  /**
   * Release a nonzero failure token when its last error owner is dropped. Paired with allocate.
   */
  void (*release_failure)(void*, uint64_t);
  /**
   * Release ctx after all streams, allocations and owned errors are gone. Required.
   */
  void (*release)(void*);
} vx_cuda_memory_pool;

/**
 * Options for scanning a CUDA-compatible Vortex file.
 *
 * Zero-initialize this struct to use buffered file I/O, layout-derived batch splitting,
 * decoded dictionaries, and the session's string/binary export layout (VarBin by default).
 * Conflicting export flags are rejected.
 */
typedef struct vx_cuda_scan_options {
  /**
   * A bitwise combination of `VX_CUDA_SCAN_FLAG_*` values. Unknown bits are rejected.
   */
  uint32_t flags;
  /**
   * Rows per batch, except for a possibly smaller final batch. Zero preserves layout boundaries.
   * Nonzero counts ignore layout boundaries and may require unsupported CUDA `Chunked`
   * concatenation. Either way, with dictionary decode and a projection without list, map,
   * union or variant columns, a batch whose string/binary values exceed the Arrow `i32`
   * offset range is exported as several smaller row slices; a single value above that range
   * and other projections or dictionary policies return the overflow error.
   */
  size_t batch_rows;
} vx_cuda_scan_options;

/**
 * Aggregate over the whole stream, meaningful after EOF.
 */
typedef struct vx_cuda_fused_filter_outcome {
  /**
   * Rows scanned.
   */
  uint64_t input_rows;
  /**
   * Measured mask survivors; plain structural/memo decodes report returned rows.
   */
  uint64_t survivors;
  /**
   * Batches produced.
   */
  uint64_t batches;
  /**
   * Batches returned compacted.
   */
  uint64_t compacted_batches;
  /**
   * Sum of filter-only fields omitted, counted per compacted whole-filter batch.
   */
  uint64_t filter_only_columns;
  /**
   * Every batch compacted under whole-filter coverage.
   */
  bool row_filtered;
  /**
   * Some batch declined compaction on selectivity.
   */
  bool selection_unprofitable;
  /**
   * All equality answers were ANDed into every returned compacted batch.
   */
  bool predicates_enforced;
} vx_cuda_fused_filter_outcome;

/**
 * One immutable external range of encoded file bytes.
 */
typedef struct vx_cuda_resident_range {
  /**
   * Byte offset in the file.
   */
  uint64_t offset;
  /**
   * Byte length of the range.
   */
  uint64_t length;
  /**
   * External device or pinned-host pointer.
   */
  const void *ptr;
  /**
   * 0 for device memory, 1 for pinned host memory.
   */
  int32_t location;
  /**
   * CUDA device ordinal; must match the session.
   */
  int32_t device_ordinal;
} vx_cuda_resident_range;

/**
 * Physical carrier for one top-level decimal field. Borrowed only for the export call.
 */
typedef struct vx_cuda_decimal_export_field {
  /**
   * Exact UTF-8 field name.
   */
  vx_view name;
  /**
   * Signed storage width, 32 or 64. Narrowing checks every valid value.
   */
  uint32_t bit_width;
} vx_cuda_decimal_export_field;

/**
 * Physical carrier for an integer or DATE field. Borrowed only during stream construction.
 */
typedef struct vx_cuda_integer_export_field {
  /**
   * Top-level projected field name.
   */
  vx_view name;
  /**
   * Output width: 8, 16, 32 or 64 bits.
   */
  uint32_t bit_width;
  /**
   * Whether the physical carrier is signed.
   */
  bool is_signed;
} vx_cuda_integer_export_field;

/**
 * Inclusive decoded-domain predicate (DATE = days, DECIMAL = unscaled integer).
 */
typedef struct vx_cuda_decode_range {
  /**
   * Field name of the predicate column.
   */
  vx_view name;
  /**
   * Inclusive lower bound.
   */
  int64_t lo;
  /**
   * Inclusive upper bound.
   */
  int64_t hi;
} vx_cuda_decode_range;

/**
 * Probe on the supplied stream only, without synchronization. Return 0 = applied,
 * 1 = declined (AND identity), negative = error. Words use bit row%32 of word row/32;
 * bits past rows must be zero. Callback/context must outlive the stream through EOF/release.
 */
typedef int (*vx_cuda_membership_probe)(void *ctx,
                                        const void *keys,
                                        enum vx_cuda_key_type key_type,
                                        int64_t rows,
                                        const uint32_t *prior_mask_words,
                                        void *stream,
                                        uint32_t *out_mask_words);

/**
 * One stream-local dynamic join filter. Addresses are never part of plan identity.
 */
typedef struct vx_cuda_membership_source {
  /**
   * Probed exported column.
   */
  vx_view name;
  /**
   * Caller-owned context, retained until EOF/release.
   */
  void *ctx;
  /**
   * Non-null callback.
   */
  vx_cuda_membership_probe probe;
  /**
   * Ascending expected keep-rate kind rank.
   */
  uint8_t selectivity_rank;
  /**
   * Build-side keys; zero means unknown.
   */
  uint64_t num_keys;
  /**
   * Process-unique immutable filter or filter-set version, stable across range calls.
   * Zero means unknown and disables predicate history. Never reuse for changed contents.
   */
  uint64_t generation;
} vx_cuda_membership_source;

/**
 * Byte-exact string equality source; constants and name are copied by the constructor.
 */
typedef struct vx_cuda_equality_source {
  /**
   * Dictionary string field.
   */
  vx_view name;
  /**
   * OR-set of UTF8 constants.
   */
  const vx_view *values;
  /**
   * Number of constants.
   */
  size_t value_count;
} vx_cuda_equality_source;

/**
 * The export constructor copies these bounds.
 */
typedef struct vx_cuda_fused_filter_options {
  /**
   * Range predicates, `range_count` entries.
   */
  const struct vx_cuda_decode_range *ranges;
  /**
   * Number of entries in `ranges`.
   */
  size_t range_count;
  /**
   * Membership sources, already ranked and capped by the engine.
   */
  const struct vx_cuda_membership_source *membership;
  /**
   * Number of membership sources.
   */
  size_t membership_count;
  /**
   * Dictionary string equality sources.
   */
  const struct vx_cuda_equality_source *equalities;
  /**
   * Number of equality sources.
   */
  size_t equality_count;
  /**
   * The ranges are the scan's whole row filter.
   */
  bool whole_filter;
  /**
   * Survivor fraction above which compaction is declined.
   */
  double max_selectivity;
  /**
   * The same, when any projected field needs the full-decode route.
   */
  double full_route_max_selectivity;
  /**
   * Fields needed only on batches that do not compact under whole-filter coverage.
   */
  const vx_view *filter_only_fields;
  /**
   * Number of entries in `filter_only_fields`. Nonzero requires the paired batch API.
   */
  size_t filter_only_count;
} vx_cuda_fused_filter_options;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Release Vortex's cached file mappings that no open scan uses.
 *
 * Scans keep their files mapped so later scans of the same file reuse filled page tables.
 * On Linux, both `posix_fadvise(POSIX_FADV_DONTNEED)` and `/proc/sys/vm/drop_caches`
 * skip pages mapped into a process, although memory pressure can still reclaim them.
 * Call this before using either to evict file pages, for example before a cold-cache
 * measurement. Mappings still used by open streams stay mapped until those streams
 * are released.
 */
void vx_cuda_release_file_mappings(void);

/**
 * Create a CUDA Vortex session.
 *
 * Returns an owned handle with reusable CUDA state, or null and an optional `vx_error` on failure.
 *
 * # Safety
 *
 * If `error_out` is non-null, it must be valid for writing one error pointer.
 */
vx_session *vx_cuda_session_new(vx_error **error_out);

/**
 * Create a reusable CUDA Vortex session on the selected device.
 * Negative and unavailable ordinals return null and an optional error. Restores the calling
 * thread's current CUDA context on success and failure.
 *
 * # Safety
 * If `error_out` is non-null, it must be valid for writing one error pointer.
 */
vx_session *vx_cuda_session_new_on_device(int32_t device_id, vx_error **error_out);

/**
 * Borrow the session's effective CUDA memory pool as a `CUmemoryPool` / `cudaMemPool_t`.
 *
 * A private or host-supplied pool takes precedence over the context pool. Null means
 * Vortex is using the device allocator fallback. Errors also return null and set `error_out`;
 * a successful call clears `error_out`.
 *
 * # Safety
 *
 * `session` must be a live borrowed `vortex-ffi` handle. Keep it alive until all host allocations
 * from the pool have been freed and their GPU work, including asynchronous frees, has completed.
 * The returned pool is borrowed and must not be destroyed by the caller. Non-null `error_out`
 * must be writable for one error pointer.
 */
void *vx_cuda_session_mem_pool(const vx_session *session, vx_error **error_out);

/**
 * Return an independent session with the selected integration mechanisms. The input and
 * existing scans are unchanged. No environment variables are read.
 *
 * # Safety
 * session must be live; non-null error_out must be writable.
 */
vx_session *vx_cuda_session_with_integration_options(const vx_session *session,
                                                     struct vx_cuda_integration_options options,
                                                     vx_error **error_out);

/**
 * Clone CUDA configuration into a new session using the host's memory pool. The original
 * session and existing scans are unchanged. Takes ownership of pool.ctx on success AND failure.
 *
 * # Safety
 * session/pool/error_out must be valid. Pool callbacks must meet vx_cuda_memory_pool's contract.
 * The pool must be on the session device and outlive all queued operations; Rust owns no pool handle.
 */
vx_session *vx_cuda_session_with_memory_pool(const vx_session *session,
                                             struct vx_cuda_memory_pool pool,
                                             vx_error **error_out);

/**
 * Validate an explicit borrowed stream against an existing CUDA session and current context.
 * Returns 0 on success or 1 and an optional error on mismatch. Does not initialize CUDA state,
 * bind a context, or take ownership of the stream. Null, legacy and per-thread default streams
 * are rejected. Equal device ordinals with different contexts are also rejected.
 *
 * # Safety
 * `session` must be null or a live borrowed session handle. A non-default `stream` must be a live
 * CUDA stream for this call. Non-null `error_out` must be writable for one error pointer.
 */
int vx_cuda_session_validate_stream(const vx_session *session,
                                    int32_t device_id,
                                    void *stream,
                                    vx_error **error_out);

/**
 * Open a Vortex file sink configured to produce CUDA-readable files.
 *
 * Push host arrays and close/abort with `vx_array_sink_*`. Only on-disk encodings and layouts
 * change; writing does not move arrays to the GPU.
 *
 * # Safety
 *
 * `session`, `path`, and `dtype` follow `vx_array_sink_open_file`'s requirements.
 * Non-null `error_out` must be writable for one error pointer.
 */
vx_array_sink *vx_cuda_array_sink_open_file(const vx_session *session,
                                            vx_view path,
                                            const vx_dtype *dtype,
                                            vx_error **error_out);

/**
 * Open a CUDA-readable Vortex file sink with a fixed row block size.
 *
 * Zero `block_rows` selects the GPU default of 8,388,608 rows. Blocks are not byte-size coalesced
 * and have no outer layout dictionaries, but retain per-block dictionary compression.
 * Write sizing is independent of scan `batch_rows`; see `vx_cuda_scan_options`.
 *
 * # Safety
 *
 * Same requirements as `vx_cuda_array_sink_open_file`.
 */
vx_array_sink *vx_cuda_array_sink_open_file_block_rows(const vx_session *session,
                                                       vx_view path,
                                                       const vx_dtype *dtype,
                                                       size_t block_rows,
                                                       vx_error **error_out);

/**
 * Open a CUDA-flat writer with an explicit write-time compression profile.
 * uncompressed=true selects recursively canonical leaves; false uses the existing compressor.
 * Ownership and zero block_rows semantics match vx_cuda_array_sink_open_file_block_rows.
 *
 * # Safety
 * Same live session/path/dtype/error requirements as vx_cuda_array_sink_open_file_block_rows.
 */
vx_array_sink *vx_cuda_array_sink_open_file_uncompressed(const vx_session *session,
                                                         vx_view path,
                                                         const vx_dtype *dtype,
                                                         size_t block_rows,
                                                         bool uncompressed,
                                                         vx_error **error_out);

/**
 * Scan a local CUDA-readable file with buffered I/O into an Arrow C Device stream.
 * Dictionaries export as plain values. Returns `0` on success, `1` on error.
 * Errors leave `out_stream` unchanged.
 * Release the stream and batches via Arrow callbacks; free errors with `vx_error_free`.
 *
 * # Safety
 *
 * `session` must be a live borrowed `vortex-ffi` handle; `path` must contain readable UTF-8
 * for this call. `out_stream` and non-null `error_out` must point to writable output storage.
 */
int vx_cuda_scan_path_arrow_device_stream(const vx_session *session,
                                          vx_view path,
                                          struct ArrowDeviceArrayStream *out_stream,
                                          vx_error **error_out);

/**
 * Like `vx_cuda_scan_path_arrow_device_stream`, with `batch_rows` as in `vx_cuda_scan_options`.
 *
 * # Safety
 *
 * Same requirements as `vx_cuda_scan_path_arrow_device_stream`.
 */
int vx_cuda_scan_path_arrow_device_stream_batch_rows(const vx_session *session,
                                                     vx_view path,
                                                     size_t batch_rows,
                                                     struct ArrowDeviceArrayStream *out_stream,
                                                     vx_error **error_out);

/**
 * Like `vx_cuda_scan_path_arrow_device_stream`, with explicit scan options.
 *
 * Null or zero-initialized `options` selects buffered I/O, layout-derived batch splitting,
 * decoded dictionaries, and the session's string/binary export layout.
 *
 * # Safety
 *
 * Same requirements as `vx_cuda_scan_path_arrow_device_stream`; non-null `options` must
 * point to a valid `vx_cuda_scan_options`.
 */
int vx_cuda_scan_path_arrow_device_stream_with_options(const vx_session *session,
                                                       vx_view path,
                                                       const struct vx_cuda_scan_options *options,
                                                       struct ArrowDeviceArrayStream *out_stream,
                                                       vx_error **error_out);

/**
 * Scan a local Vortex file with ordered top-level column projection.
 *
 * Otherwise follows `vx_cuda_scan_path_arrow_device_stream_with_options`.
 * Names are literal, case-sensitive, and unique; nonempty projections require a struct file.
 * Zero `ncolumns` ignores `columns` and selects all. Unknown names fail.
 * Skips unselected column I/O where the layout allows. Errors leave `out_stream` unchanged.
 *
 * # Safety
 *
 * Same requirements as `vx_cuda_scan_path_arrow_device_stream_with_options`.
 * For nonzero `ncolumns`, `columns` must reference that many valid, aligned `vx_view` values.
 * Name bytes must be readable UTF-8 for this call; null is allowed only for zero length.
 */
int vx_cuda_scan_path_arrow_device_stream_projected(const vx_session *session,
                                                    vx_view path,
                                                    const struct vx_cuda_scan_options *options,
                                                    const vx_view *columns,
                                                    size_t ncolumns,
                                                    struct ArrowDeviceArrayStream *out_stream,
                                                    vx_error **error_out);

/**
 * Register the CUDA-flat layout and its draft edition on an existing session.
 *
 * Needs no GPU and never initializes CUDA, so CPU-only sessions can read CUDA-flat files.
 * Repeated calls are no-ops. Returns 0, or 1 and an optional error for a null session.
 *
 * # Safety
 * `session` must be null or a live borrowed session handle. Non-null `error_out` must be
 * writable for one error pointer.
 */
int vx_cuda_register_layout(const vx_session *session, vx_error **error_out);

/**
 * Open one local file with device-placed data reads as a reusable single-file data source.
 *
 * Footer, zone-map and list-offset segments are read on the host (pruning and bounded list reads
 * inspect them on the CPU); all other segments are staged through the session's pinned pool to
 * the device, as for `vx_cuda_scan_path_arrow_device_stream_projected`.
 * Scans of the returned source accept projection and row-range requests; filters and
 * non-trivial selections are rejected because CPU predicate and selection evaluation cannot read
 * device-resident blocks. Encodings and expressions without a CUDA kernel (for example a
 * dictionary of structs, or the validity merge for a nullable struct nested in a nullable
 * struct) fail at export, since device-resident blocks have no CPU decode fallback. The scan
 * chooses output batching: request natural layout boundaries
 * with `vx_data_source_scan_with_output_policy` (policy 1), or the default sub-splitting with
 * `vx_data_source_scan`. Export each partition with
 * `vx_cuda_partition_scan_arrow_device_stream_with_options`, whose options set export policy
 * only. `options` here may only set `VX_CUDA_SCAN_FLAG_DIRECT_IO` (other flags and nonzero
 * `batch_rows` are rejected, since export settings belong to each partition export); null uses
 * buffered reads.
 * The source keeps device-placed segments uncached on the host, and retains the open file for
 * `vx_data_source_layout_splits`. Returns null and an optional error on failure.
 *
 * # Safety
 * `session` must be a live CUDA session handle whose context is current. `options` must be
 * null or readable for this call. Path bytes must be readable UTF-8 for this call. Non-null
 * `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_path(const vx_session *session,
                                                   vx_view path,
                                                   const struct vx_cuda_scan_options *options,
                                                   vx_error **error_out);

/**
 * Open one immutable local file for direct GPU reads from a read-only mmap.
 *
 * Requires Linux and CUDA pageable-memory access; unsupported devices return an error without
 * falling back to staged reads. Metadata routing, projection restrictions and return ownership
 * match `vx_cuda_data_source_new_path`. No direct-I/O or export options apply. Keep the file
 * unchanged until the source and all derived arrays/batches are released. Final mapping release
 * synchronizes the CUDA context. The mapping uses the OS page cache, without pinned staging or
 * explicit H2D copies for data segments.
 *
 * # Safety
 * `session` must be a live CUDA session with its context current. Path bytes must be readable
 * UTF-8 for this call. Non-null `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_mmap_path(const vx_session *session,
                                                        vx_view path,
                                                        vx_error **error_out);

/**
 * Read the outcome of a live stream produced by this library, after consuming it through EOF.
 * # Safety
 * `stream` must be null or a live Vortex stream with its original private data.
 * The caller must have exclusive access to the stream state across all copies
 * for this call. No callback, including `get_last_error`, may run concurrently.
 * Non-null outputs must be writable.
 */
int vx_cuda_stream_fused_filter_outcome(const struct ArrowDeviceArrayStream *stream,
                                        struct vx_cuda_fused_filter_outcome *out,
                                        vx_error **error_out);

/**
 * Consume a batch and its matching schema, including conditional field omission.
 * A released array marks EOF. Release each returned schema and array independently.
 * # Safety
 * The caller must exclusively own a live Vortex stream with its original private data
 * for this call. Both outputs must be writable and empty. Non-null `error_out` must be writable.
 */
int vx_cuda_stream_next_fused_batch(struct ArrowDeviceArrayStream *stream,
                                    struct ArrowDeviceArray *out_array,
                                    FFI_ArrowSchema *out_schema,
                                    vx_error **error_out);

/**
 * Open one file with an externally owned resident data plane and ordinary host metadata reads.
 *
 * Device reads borrow the ranges without copying. Pinned-host reads issue one async H2D
 * without staging. A data-plane miss fails with its file offset, never falling back to disk.
 * Scans accept projections, row ranges, filters and selections by default. With
 * `VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS`, filters are rejected and only
 * selecting all rows or excluding an empty index list is allowed.
 * Ownership of `ctx` transfers on entry, including failure; `release(ctx)` runs exactly once
 * when the source and last derived handle are dropped, after CUDA consumers finish.
 *
 * # Safety
 * `session` must be a live CUDA session with its context current. Path bytes and `n` aligned
 * range descriptors must be readable for this call (ranges may be null only when n is zero).
 * Each pointer must name immutable storage of at least length bytes on the indicated device
 * or CUDA page-locked host memory, valid until release. The callback must be thread-safe and
 * must not unwind, and must be non-null. Non-null `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_resident(const vx_session *session,
                                                       vx_view path,
                                                       const struct vx_cuda_resident_range *ranges,
                                                       size_t n,
                                                       void *ctx,
                                                       void (*release)(void*),
                                                       vx_error **error_out);

/**
 * Open resident data ranges with metadata from a retained host reader of the same generation.
 * No pathname is reopened. Ownership and limits of `source` and `assembly_limits` follow
 * `vx_cuda_data_source_new_read_source`; both source and resident ownership transfer on entry.
 *
 * Device reads borrow the ranges without copying. Pinned-host reads issue one async H2D
 * without staging. A data-plane miss fails with its file offset, never falling back to disk.
 * Scans accept projections, row ranges, filters and selections by default. With
 * `VX_CUDA_INTEGRATION_DISABLE_ENCODED_FILTERS`, filters are rejected and only
 * selecting all rows or excluding an empty index list is allowed.
 * Ownership of `ctx` transfers on entry, including failure; `release(ctx)` runs exactly once
 * when the source and last derived handle are dropped, after CUDA consumers finish.
 *
 * # Safety
 * `session` must be a live CUDA session with its context current. `source`, `assembly_limits` and `n` aligned
 * range descriptors must be readable for this call (ranges may be null only when n is zero).
 * Each pointer must name immutable storage of at least length bytes on the indicated device
 * or CUDA page-locked host memory, valid until release. The callback must be thread-safe and
 * must not unwind, and must be non-null. Non-null `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_resident_read_source(const vx_session *session,
                                                                   const vx_host_read_source *source,
                                                                   const vx_host_read_assembly_limits *assembly_limits,
                                                                   const struct vx_cuda_resident_range *ranges,
                                                                   size_t n,
                                                                   void *ctx,
                                                                   void (*release)(void*),
                                                                   vx_error **error_out);

/**
 * Open one file through caller-supplied host read callbacks with device-placed data reads.
 *
 * Footer, zone-map and list-offset segments are read through the callbacks and kept on the host;
 * all other segments are read through the same callbacks, so the caller's I/O stack and cache supply the
 * bytes, then staged through the session's pinned pool to the device. Ownership transfer and
 * validation follow `vx_data_source_new_read_source`; non-NULL `assembly_limits` selects
 * `vx_data_source_new_read_source_with_assembly` semantics for reads above `max_read_bytes`.
 * Scans of the result accept and reject the same requests as `vx_cuda_data_source_new_path`
 * (projections and row ranges; no filters or selections), and batching and export are chosen the
 * same way.
 *
 * # Safety
 * `session` must be a live CUDA session handle whose context is current. `source` and
 * `assembly_limits` must be readable or NULL; callbacks must obey the descriptor contract.
 * Non-null `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_read_source(const vx_session *session,
                                                          const vx_host_read_source *source,
                                                          const vx_host_read_assembly_limits *assembly_limits,
                                                          vx_error **error_out);

/**
 * Open a device source using detached metadata from the same immutable file generation.
 * No footer is read. Control and data segments use the supplied reader without a tail stash.
 * Ownership of `source` transfers at entry, including on metadata/session validation failure.
 * NULL assembly limits disable assembly; serialized-only metadata must first be reparsed.
 *
 * # Safety
 * `session` must be a live CUDA session with its context current. `metadata` must be live or
 * NULL; the caller must verify that it describes the reader's generation. Descriptor/limits
 * pointers must be readable or NULL and callbacks must obey the host-reader contract.
 * Non-null `error_out` must be writable for one error pointer.
 */
const vx_data_source *vx_cuda_data_source_new_read_source_with_metadata(const vx_session *session,
                                                                        const vx_host_read_source *source,
                                                                        const vx_host_read_assembly_limits *assembly_limits,
                                                                        const vx_file_metadata *metadata,
                                                                        vx_error **error_out);

/**
 * Export a borrowed Vortex array for cuDF's Arrow Device import path.
 *
 * Returns `0` with independently owned `out_schema` and `out_array`. Pass them to cuDF, then
 * release both via their Arrow callbacks after import. Returns `1` on error, writing a `vx_error`
 * if `error_out` is non-null; free it with `vx_error_free`.
 *
 * `out_array` is exported on `ARROW_DEVICE_CUDA`; struct arrays become table-shaped schemas,
 * non-struct arrays a single column field.
 *
 * Export is stream-ordered; `out_array->sync_event` is valid until `out_array` is released.
 *
 * # Safety
 *
 * `session` and `array` must be valid borrowed handles created by `vortex-ffi`. `out_schema`
 * and `out_array` must be valid writable pointers. If `error_out` is non-null, it must be valid
 * for writing one error pointer.
 */
int vx_cuda_array_export_arrow_device(const vx_session *session,
                                      const vx_array *array,
                                      FFI_ArrowSchema *out_schema,
                                      struct ArrowDeviceArray *out_array,
                                      vx_error **error_out);

/**
 * Scan a Vortex partition as an Arrow C Device stream.
 *
 * Consumes `partition`, even on error. Return codes and output ownership follow
 * `vx_cuda_scan_path_arrow_device_stream`.
 * Export policies are inherited from the session (dictionaries are preserved by default).
 * Null options in the `_with_options` entry point decode dictionaries; to retain the session's
 * default dictionary policy with options, pass `DICTIONARY_PRESERVE` explicitly.
 * Preserved dictionaries require every batch to share the first batch's dictionary shape;
 * otherwise `get_next` fails with "Arrow schema changed", including mixed dictionary/plain chunks.
 *
 * # Safety
 *
 * `session` must be null or a live borrowed handle created by `vortex-ffi`. `partition` must be null
 * or an owned partition handle created by `vortex-ffi`. `out_stream` must be null or a valid writable
 * pointer; null session/partition/output pointers return an error. If
 * `error_out` is non-null, it must be valid for writing one error pointer.
 */
int vx_cuda_partition_scan_arrow_device_stream(const vx_session *session,
                                               vx_partition *partition,
                                               struct ArrowDeviceArrayStream *out_stream,
                                               vx_error **error_out);

/**
 * Scan a Vortex partition with explicit Arrow Device export policies.
 *
 * Consumes `partition`, even on error. Null or zero-initialized `options` decodes dictionaries
 * and inherits the session's string/binary layout. `DIRECT_IO` and nonzero `batch_rows` are
 * rejected: partition I/O and splitting were configured when the partition was created.
 * With `DICTIONARY_PRESERVE`, every batch must share the first batch's dictionary shape;
 * otherwise `get_next` fails with "Arrow schema changed", including mixed dictionary/plain chunks.
 * Returns `0` on success or `1` on error; errors leave `out_stream` unchanged.
 * Release the stream and batches via Arrow callbacks and free errors with `vx_error_free`.
 *
 * # Safety
 *
 * `session` must be null or a live borrowed handle created by `vortex-ffi`. `partition` must be null
 * or an owned partition handle created by `vortex-ffi`. `out_stream` must be null or a valid
 * writable pointer; null session/partition/output pointers return an error. Non-null `options` must
 * point to an initialized, aligned `vx_cuda_scan_options` for this call. Non-null `error_out`
 * must be valid for writing one error pointer.
 */
int vx_cuda_partition_scan_arrow_device_stream_with_options(const vx_session *session,
                                                            vx_partition *partition,
                                                            const struct vx_cuda_scan_options *options,
                                                            struct ArrowDeviceArrayStream *out_stream,
                                                            vx_error **error_out);

/**
 * Like the options entry point, with named top-level checked decimal carriers.
 * The Arrow schema uses precision at most 9/18; callers restore SQL metadata.
 *
 * # Safety
 * The options entry point's pointer requirements apply. `fields` describes `count` live
 * descriptors (null only with zero count), borrowed only for this call.
 */
int vx_cuda_partition_scan_arrow_device_stream_with_decimal_fields(const vx_session *session,
                                                                   vx_partition *partition,
                                                                   const struct vx_cuda_scan_options *options,
                                                                   const struct vx_cuda_decimal_export_field *fields,
                                                                   size_t count,
                                                                   struct ArrowDeviceArrayStream *out_stream,
                                                                   vx_error **error_out);

/**
 * Export checked decimal carriers and preserve only named eligible string dictionaries.
 * The Arrow schema uses precision at most 9/18; callers restore SQL metadata.
 *
 * # Safety
 * The options entry point's pointer requirements apply. `fields` describes `count` live
 * descriptors (null only with zero count), borrowed only for this call.
 */
int vx_cuda_partition_scan_arrow_device_stream_with_fields(const vx_session *session,
                                                           vx_partition *partition,
                                                           const struct vx_cuda_scan_options *options,
                                                           const struct vx_cuda_decimal_export_field *fields,
                                                           size_t count,
                                                           const vx_view *dictionary_fields,
                                                           size_t dictionary_count,
                                                           struct ArrowDeviceArrayStream *out_stream,
                                                           vx_error **error_out);

/**
 * Export checked integer/DATE and decimal carriers, preserving named eligible string dictionaries.
 * Callers restore logical SQL metadata. Unsupported integer producers fail explicitly.
 *
 * # Safety
 * The options entry point's pointer requirements apply. All descriptor arrays are readable for
 * their counts (null only with zero count) and borrowed only during this call.
 */
int vx_cuda_partition_scan_arrow_device_stream_with_carriers(const vx_session *session,
                                                             vx_partition *partition,
                                                             const struct vx_cuda_scan_options *options,
                                                             const struct vx_cuda_decimal_export_field *fields,
                                                             size_t count,
                                                             const vx_view *dictionary_fields,
                                                             size_t dictionary_count,
                                                             const struct vx_cuda_integer_export_field *integer_fields,
                                                             size_t integer_count,
                                                             struct ArrowDeviceArrayStream *out_stream,
                                                             vx_error **error_out);

/**
 * Fused ranges and thresholds are copied before returning. The partition is consumed even on error.
 * # Safety
 * Follows the carriers entry point; non-null fused options and ranges must be readable for their counts.
 */
int vx_cuda_partition_scan_arrow_device_stream_with_fused_filter(const vx_session *session,
                                                                 vx_partition *partition,
                                                                 const struct vx_cuda_scan_options *options,
                                                                 const struct vx_cuda_decimal_export_field *fields,
                                                                 size_t count,
                                                                 const vx_view *dictionary_fields,
                                                                 size_t dictionary_count,
                                                                 const struct vx_cuda_integer_export_field *integer_fields,
                                                                 size_t integer_count,
                                                                 const struct vx_cuda_fused_filter_options *fused,
                                                                 struct ArrowDeviceArrayStream *out_stream,
                                                                 vx_error **error_out);

/**
 * Open a local CUDA scan that preserves per-batch dictionaries.
 *
 * Returns an owned handle, or null on error. Options, projection, and splitting match
 * `vx_cuda_scan_path_arrow_device_stream_projected`: null options use defaults; zero `ncolumns`
 * ignores `columns` and selects all. Names must be unique, literal, case-sensitive UTF-8;
 * unknown names fail, and nonempty projections require a struct file.
 *
 * Inputs are borrowed for this call; the handle retains runtime/session resources.
 * Non-null `error_out` is cleared on success or receives an error to free with `vx_error_free`.
 *
 * # Safety
 *
 * Borrow a live `session` and readable UTF-8 `path`. Non-null `options` must be aligned and
 * initialized. For nonzero `ncolumns`, `columns` must reference that many valid, aligned views
 * with readable name bytes (null only for zero length). Non-null `error_out` must be writable.
 */
struct vx_cuda_device_batches *vx_cuda_scan_path_device_batches(const vx_session *session,
                                                                vx_view path,
                                                                const struct vx_cuda_scan_options *options,
                                                                const vx_view *columns,
                                                                size_t ncolumns,
                                                                vx_error **error_out);

/**
 * Return the next owned Arrow schema and CUDA array (`0` on success, `1` on error).
 *
 * Use each batch's own schema. EOS (including repeated calls) sets both release callbacks to null;
 * live zero-row batches are not EOS. Errors leave outputs unchanged. Null/unaligned handle or
 * output pointers are rejected before polling; scan/export failures, dtype/device mismatches,
 * and panics make the handle terminal (later calls fail). Free it after a terminal error.
 * Non-null `error_out` is cleared on success or receives an error to free with `vx_error_free`.
 *
 * Outputs outlive the handle/session. Release each independently, exactly once, via its Arrow
 * callback. Wait on `out_array->sync_event` before consuming buffers; retain the array until GPU
 * consumers finish. The event/buffers live until array release; output storage is caller-owned.
 *
 * # Safety
 *
 * Use a live handle exclusively on its creating thread, without reentrancy. Non-null, aligned
 * output pointers must reference writable storage, disjoint from each other, the handle, and
 * `error_out`. Outputs may be uninitialized; release previous contents before overwriting them.
 * Non-null `error_out` must be writable for one error pointer.
 */
int vx_cuda_device_batches_next(struct vx_cuda_device_batches *handle,
                                FFI_ArrowSchema *out_schema,
                                struct ArrowDeviceArray *out_array,
                                vx_error **error_out);

/**
 * Free the handle; null is a no-op.
 *
 * Returned outputs remain caller-owned and must be released via their Arrow callbacks.
 *
 * # Safety
 *
 * Free a live, exclusively owned handle exactly once on its creating thread, without reentrancy.
 */
void vx_cuda_device_batches_free(struct vx_cuda_device_batches *handle);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

// clang-format on
