// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once
#include <stdint.h>
#include <string.h>

// THIS FILE IS AUTO-GENERATED, DO NOT MAKE EDITS DIRECTLY

// All operations return owned types which need to be freed by calling a
// matching _free() function. This includes all arrays, data sources, scans,
// errors, error messages, and other allocated objects.
//
// Unless stated explicitly, all function arguments are required. Passing
// NULL to a function expecting a pointer is undefined behaviour.

// https://arrow.apache.org/docs/format/CDataInterface.html#structure-definitions
// Arrow definitions that use the spec's ARROW_C_DATA_INTERFACE and
// ARROW_C_STREAM_INTERFACE guards have identical C layout. Plain definitions
// (nanoarrow, arrow/c/abi.h) can be included before or after this header.
// In any translation unit that includes DuckDB, include DuckDB's Arrow
// definitions first: they add C++ methods such as Init(). Keep those same
// definitions and include order in every translation unit of the program
// to satisfy the C++ one-definition rule (ODR). For definitions without those
// guards, define this macro and typedef your types:
//
// #include "my_arrow_definitions.h"
// #define USE_OWN_ARROW
// typedef struct ArrowSchema FFI_ArrowSchema;
// typedef struct ArrowArray FFI_ArrowArray;
// typedef struct ArrowArrayStream FFI_ArrowArrayStream;
// #include "vortex.h"
//
#ifndef USE_OWN_ARROW
#ifdef __cplusplus
extern "C" {
#endif
// Guarded like the Arrow spec's reference definitions, so this header can follow another
// Arrow C data interface definition (e.g. DuckDB's or nanoarrow's) in one translation unit.
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE           2
#define ARROW_FLAG_MAP_KEYS_SORTED    4
struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
};
struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
};
#endif
#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *out);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *out);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    void (*release)(struct ArrowArrayStream *);
    void *private_data;
};
#endif
typedef struct ArrowSchema FFI_ArrowSchema;
typedef struct ArrowArray FFI_ArrowArray;
typedef struct ArrowArrayStream FFI_ArrowArrayStream;
#ifdef __cplusplus
} // extern "C"
#endif
#endif

// Number of uint8_t words holding view's elements
#define vx_bool_view_words(X) (((X).elements + (X).bit_offset + 7) / 8)
// I'th element (bit) in view, LSB-first. Already accounts for bit_offset
#define vx_bool_view_nth(X, I)                                                                               \
    ((((X).ptr[((I) + (X).bit_offset) / 8] & (1 << (((I) + (X).bit_offset) % 8))) != 0))

// Core and preview edition names accepted by vx_session_enable_edition.
#define VX_EDITION_CORE_2025_05_0    "core2025.05.0"
#define VX_EDITION_CORE_2025_06_0    "core2025.06.0"
#define VX_EDITION_CORE_2025_10_0    "core2025.10.0"
#define VX_EDITION_CORE_2026_08_0    "core2026.08.0"
#define VX_EDITION_CORE_2026_08_1    "core2026.08.1"
#define VX_EDITION_CORE_2026_08_2    "core2026.08.2"
#define VX_EDITION_CORE_2026_08_3    "core2026.08.3"
#define VX_EDITION_DEFAULT_CORE      VX_EDITION_CORE_2026_08_3
#define VX_EDITION_PREVIEW_2026_08_0 "preview2026.08.0"
#define VX_EDITION_PREVIEW_2026_11_0 "preview2026.11.0"
#define VX_EDITION_DEFAULT_PREVIEW   VX_EDITION_PREVIEW_2026_11_0

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * The variant tag for a Vortex data type.
 */
typedef enum {
    /**
     * Null type.
     */
    DTYPE_NULL = 0,
    /**
     * Boolean type.
     */
    DTYPE_BOOL = 1,
    /**
     * Primitive types (e.g., u8, i16, f32, etc.).
     */
    DTYPE_PRIMITIVE = 2,
    /**
     * Variable-length UTF-8 string type.
     */
    DTYPE_UTF8 = 3,
    /**
     * Variable-length binary data type.
     */
    DTYPE_BINARY = 4,
    /**
     * Nested struct type.
     */
    DTYPE_STRUCT = 5,
    /**
     * Nested list type.
     */
    DTYPE_LIST = 6,
    /**
     * User-defined extension type.
     */
    DTYPE_EXTENSION = 7,
    /**
     * Decimal type with fixed precision and scale.
     */
    DTYPE_DECIMAL = 8,
    /**
     * Nested fixed-size list type.
     */
    DTYPE_FIXED_SIZE_LIST = 9,
    /**
     * Binary values with a fixed byte width.
     */
    DTYPE_FIXED_SIZE_BINARY = 10,
} vx_dtype_variant;

/**
 * Variant enum for Vortex primitive types.
 */
typedef enum {
    /**
     * Unsigned 8-bit integer
     */
    PTYPE_U8 = 0,
    /**
     * Unsigned 16-bit integer
     */
    PTYPE_U16 = 1,
    /**
     * Unsigned 32-bit integer
     */
    PTYPE_U32 = 2,
    /**
     * Unsigned 64-bit integer
     */
    PTYPE_U64 = 3,
    /**
     * Signed 8-bit integer
     */
    PTYPE_I8 = 4,
    /**
     * Signed 16-bit integer
     */
    PTYPE_I16 = 5,
    /**
     * Signed 32-bit integer
     */
    PTYPE_I32 = 6,
    /**
     * Signed 64-bit integer
     */
    PTYPE_I64 = 7,
    /**
     * 16-bit floating point number
     */
    PTYPE_F16 = 8,
    /**
     * 32-bit floating point number
     */
    PTYPE_F32 = 9,
    /**
     * 64-bit floating point number
     */
    PTYPE_F64 = 10,
} vx_ptype;

/**
 * Validity representation for arrays constructed through the C FFI.
 */
typedef enum {
    /**
     * Items can't be null
     */
    VX_VALIDITY_NON_NULLABLE = 0,
    /**
     * All items are valid
     */
    VX_VALIDITY_ALL_VALID = 1,
    /**
     * All items are invalid
     */
    VX_VALIDITY_ALL_INVALID = 2,
    /**
     * Items validity is determined by a boolean array. True values in boolean
     * array are valid, false values are invalid (null)
     */
    VX_VALIDITY_ARRAY = 3,
} vx_validity_type;

/**
 * File statistics available through the C API.
 */
typedef enum {
    /**
     * Exact minimum non-null value.
     */
    VX_FILE_STAT_MIN,
    /**
     * Exact maximum non-null value.
     */
    VX_FILE_STAT_MAX,
    /**
     * Exact number of null values.
     */
    VX_FILE_STAT_NULL_COUNT,
    /**
     * Exact number of NaN values in a floating-point column.
     */
    VX_FILE_STAT_NAN_COUNT,
    /**
     * Exact uncompressed size of the whole column (never a per-row bound).
     */
    VX_FILE_STAT_UNCOMPRESSED_SIZE,
} vx_file_stat;

typedef enum {
    /**
     * No estimate is available.
     */
    VX_ESTIMATE_UNKNOWN = 0,
    /**
     * The value in vx_estimate.estimate is exact.
     */
    VX_ESTIMATE_EXACT = 1,
    /**
     * The value in vx_estimate.estimate is an upper bound.
     */
    VX_ESTIMATE_INEXACT = 2,
} vx_estimate_type;

/**
 * Advisory planning outcome. Refusals always have no ranges.
 */
typedef enum {
    /**
     * Exact metadata ranges are available (possibly empty).
     */
    VX_SEGMENT_HINT_READY,
    /**
     * This constructor did not retain a single file.
     */
    VX_SEGMENT_HINT_UNSUPPORTED_SOURCE,
    /**
     * A requested layout does not support metadata hints.
     */
    VX_SEGMENT_HINT_UNSUPPORTED_LAYOUT,
    /**
     * A planning/input budget was exceeded.
     */
    VX_SEGMENT_HINT_BUDGET_EXCEEDED,
} vx_segment_hint_status;

/**
 * Error category for vx_error.
 */
typedef enum {
    /**
     * All other errors
     */
    VX_ERROR_CODE_OTHER = 0,
    /**
     * Index out of bounds
     */
    VX_ERROR_CODE_OUT_OF_BOUNDS = 1,
    /**
     * Compute kernel execute error
     */
    VX_ERROR_CODE_COMPUTE = 2,
    /**
     * An invalid argument was provided.
     */
    VX_ERROR_CODE_INVALID_ARGUMENT = 3,
    /**
     * Serialization/deserialization error
     */
    VX_ERROR_CODE_SERIALIZATION = 4,
    /**
     * Unimplemented function
     */
    VX_ERROR_CODE_NOT_IMPLEMENTED = 5,
    /**
     * Type mismatch
     */
    VX_ERROR_CODE_MISMATCHED_TYPES = 6,
    /**
     * Assertion failed
     */
    VX_ERROR_CODE_ASSERTION_FAILED = 7,
    /**
     * IO error
     */
    VX_ERROR_CODE_IO = 8,
    /**
     * Panic inside FFI
     */
    VX_ERROR_CODE_PANIC = 9,
} vx_error_code;

/**
 * Equalities, inequalities, and boolean operations over possibly null values.
 * For most operations, if either side is null, the result is null.
 * VX_OPERATOR_KLEENE_AND, VX_OPERATOR_KLEENE_OR obey Kleene (three-valued)
 * logic
 */
typedef enum {
    /**
     * Expressions are equal.
     */
    VX_OPERATOR_EQ = 0,
    /**
     * Expressions are not equal.
     */
    VX_OPERATOR_NOT_EQ = 1,
    /**
     * Expression is greater than another
     */
    VX_OPERATOR_GT = 2,
    /**
     * Expression is greater or equal to another
     */
    VX_OPERATOR_GTE = 3,
    /**
     * Expression is less than another
     */
    VX_OPERATOR_LT = 4,
    /**
     * Expression is less or equal to another
     */
    VX_OPERATOR_LTE = 5,
    /**
     * Boolean AND /\.
     */
    VX_OPERATOR_KLEENE_AND = 6,
    /**
     * Boolean OR \/.
     */
    VX_OPERATOR_KLEENE_OR = 7,
    /**
     * The sum of the arguments.
     * Errors at runtime if the sum would overflow or underflow.
     */
    VX_OPERATOR_ADD = 8,
    /**
     * The difference between the arguments.
     * Errors at runtime if the sum would overflow or underflow.
     * The result is null at any index where either input is null.
     */
    VX_OPERATOR_SUB = 9,
    /**
     * Multiply two numbers
     */
    VX_OPERATOR_MUL = 10,
    /**
     * Divide the left side by the right side
     */
    VX_OPERATOR_DIV = 11,
} vx_binary_operator;

/**
 * Log levels for the Vortex library.
 */
typedef enum {
    /**
     * No logging will be performed.
     */
    LOG_LEVEL_OFF = 0,
    /**
     * Only error messages will be logged.
     */
    LOG_LEVEL_ERROR = 1,
    /**
     * Warnings and error messages will be logged.
     */
    LOG_LEVEL_WARN = 2,
    /**
     * Informational messages, warnings, and error messages will be logged.
     */
    LOG_LEVEL_INFO = 3,
    /**
     * Debug messages, informational messages, warnings, and error messages will be logged.
     */
    LOG_LEVEL_DEBUG = 4,
    /**
     * All messages, including trace messages, will be logged.
     */
    LOG_LEVEL_TRACE = 5,
} vx_log_level;

typedef enum {
    VX_SELECTION_INCLUDE_ALL = 0,
    /**
     * Include rows at the indices in vx_scan_selection.idx.
     */
    VX_SELECTION_INCLUDE_RANGE = 1,
    /**
     * Exclude rows at the indices in vx_scan_selection.idx.
     */
    VX_SELECTION_EXCLUDE_RANGE = 2,
} vx_scan_selection_include;

/**
 * Arrays are reference-counted handles to owned memory buffers that hold
 * scalars. These buffers can be held in a number of physical encodings to
 * perform lightweight compression that exploits the particular data
 * distribution of the array's values.
 *
 * Every data type recognized by Vortex also has a canonical physical
 * encoding format, which arrays can be canonicalized into for ease of
 * access in compute functions.
 *
 * Cloning an array is a cheap operation.
 *
 * Unless stated explicitly, all operations with vx_array don't take
 * ownership of it, and thus the array must be freed by the caller.
 */
typedef struct vx_array vx_array;

/**
 * The `sink` interface is used to collect array chunks and place them into a resource
 * (e.g. an array stream or file (`vx_array_sink_open_file`)).
 *
 * ## Thread Safety
 *
 * This struct is **not** thread-safe for concurrent operations. While the underlying
 * `Sender` is thread-safe, the FFI wrapper should only be accessed from a single thread
 * to avoid race conditions between `push` and `close` operations. The `close` operation
 * consumes the sink, making any subsequent operations undefined behavior.
 *
 * Multiple threads may safely hold pointers to the same sink, but only one thread should
 * perform operations on it at a time, and coordination is required to ensure `close` is
 * called exactly once after all `push` operations are complete.
 */
typedef struct vx_array_sink vx_array_sink;

/**
 * A reference to one or more possibly remote paths.
 *
 * Creating vx_data_source opens the first matched path to read the schema.
 * All other I/O is deferred until a scan is requested. Multiple vx_scan's
 * may be requested from a single vx_data_source.
 *
 * Copying a vx_data_source via vx_data_source_clone is a cheap operation.
 */
typedef struct vx_data_source vx_data_source;

/**
 * A reference-counted Vortex data type.
 *
 * Dtypes in Vortex are purely logical meaning they tell you what the data
 * is but but not the encoding in which it's stored physically.
 *
 * Copying a dtype with vx_dtype_clone is a cheap operation.
 */
typedef struct vx_dtype vx_dtype;

/**
 * The error structure populated by fallible Vortex C functions.
 */
typedef struct vx_error vx_error;

/**
 * A node in a Vortex expression tree.
 *
 * Expressions represent scalar computations that can be performed on
 * data. Each expression consists of an encoding (vtable), heap-allocated
 * metadata, and child expressions.
 *
 * Operations on expressions don't take ownership of input values, and so
 * input values must be freed by the caller.
 */
typedef struct vx_expression vx_expression;

/**
 * Detached parsed and serialized footer; no reader or decoded arrays.
 */
typedef struct vx_file_metadata vx_file_metadata;

/**
 * Owned file-footer statistics. No data pages are read.
 */
typedef struct vx_file_statistics vx_file_statistics;

/**
 * A vx_partition is an independent unit of work. Call vx_partition_next
 * repeatedly to retrieve arrays, then free the partition with
 * vx_partition_free.
 */
typedef struct vx_partition vx_partition;

/**
 * A vx_scalar is a single value with an associated vx_dtype.
 *
 * Scalar value may be Null is vx_dtype is nullable.
 * One example where you can get a Null scalar is vx_array_get_scalar
 * where the element at some index is invalid/null.
 */
typedef struct vx_scalar vx_scalar;

/**
 * A vx_scan is a single traversal of a vx_data_source with projections and
 * filters. A vx_scan can be consumed only once.
 */
typedef struct vx_scan vx_scan;

/**
 * Owned metadata plan. Ranges remain valid until this result is freed, independently of source.
 */
typedef struct vx_segment_hint_plan vx_segment_hint_plan;

/**
 * A handle to a Vortex session.
 */
typedef struct vx_session vx_session;

typedef struct vx_struct_column_builder vx_struct_column_builder;

/**
 * Represents a Vortex struct data type, without top-level nullability.
 */
typedef struct vx_struct_fields vx_struct_fields;

/**
 * Builder for creating a [`vx_struct_fields`].
 */
typedef struct vx_struct_fields_builder vx_struct_fields_builder;

/**
 * Array validity descriptor used by C FFI constructors.
 */
typedef struct {
    /**
     * The kind of validity represented by this descriptor.
     */
    vx_validity_type type;
    /**
     * If type is not VX_VALIDITY_ARRAY, this is NULL.
     * If type is VX_VALIDITY_ARRAY, this is set to an owned boolean validity
     * array which must be freed by the caller.
     */
    const vx_array *array;
} vx_validity;

/**
 * Readonly view over bitpacked booleans.
 *
 * "elements" is the number of bits/elements. Use vx_bool_view_words(view) to
 * get the number of uint8_t words.
 * Bits are laid out LSB-first.
 *
 * "bit_offset" is in [0; 8) and lets a view start at a non-byte-aligned bit.
 * Use vx_bool_view_nth(view, index) macro to read a single element.
 *
 * Example:
 * "view" holds 6 boolean elements, bit_offset=2, first 5 elements are "true",
 * last is "false".
 *
 * uint8_t word = 0b01111100;
 * vx_bool_view view = {&word, 6, 2};
 */
typedef struct {
    /**
     * Element 0 is bit "bit_offset" of "ptr".
     */
    const uint8_t *ptr;
    /**
     * Number of elements represented by "ptr".
     */
    size_t elements;
    /**
     * Bit offset of element 0 within the first byte of "ptr".
     */
    size_t bit_offset;
} vx_bool_view;

/**
 * A non owning view over a byte range.
 */
typedef struct {
    /**
     * NULL "ptr" requires len == 0
     */
    const char *ptr;
    /**
     * Length in bytes.
     */
    size_t len;
} vx_view;

/**
 * Pin-time bounds for one encoded column block. Counts include unreferenced dictionary keys.
 */
typedef struct {
    /**
     * Maximum valid string length; zero for non-string fields.
     */
    uint64_t string_max_length;
    /**
     * Bound on physical chars capacity, including retained FSST bytes outside visible rows.
     */
    uint64_t string_bytes;
    /**
     * Number of dictionary keys, including keys not referenced by visible rows.
     */
    uint64_t dictionary_value_count;
    /**
     * Decoded dictionary key export bytes, including offsets and validity.
     */
    uint64_t dictionary_value_bytes;
    /**
     * Decode allocations other than the final Arrow output. Encoding children are recursive.
     */
    uint64_t scratch_bytes;
    /**
     * Codes, key export and predicate evaluation, excluding the final BOOL8 output.
     */
    uint64_t predicate_scratch_bytes;
    /**
     * Bound on canonical Arrow/cuDF output before a requested carrier override.
     */
    uint64_t decoded_bytes;
    /**
     * Width before decimal export, including i128 storage behind a dictionary.
     */
    uint32_t decimal_storage_width;
    /**
     * Signed Arrow index width; changes between blocks require decoded stream export.
     */
    uint32_t dictionary_code_width;
    /**
     * Whether stored length metadata or canonical/key inspection supplied a string bound.
     */
    bool string_bound;
    /**
     * Whether this single-level string dictionary can safely answer a BOOL8 predicate.
     */
    bool preserve_dictionary;
    /**
     * A string encoding anywhere in this block's decode tree required capacity fallback.
     */
    bool used_string_fallback;
    /**
     * The outer producer can write a checked integer/DATE carrier directly.
     */
    bool integer_decode_supported;
    /**
     * Scratch for that producer, including native-width recursive children and overflow flag.
     */
    uint64_t narrow_scratch_bytes;
    /**
     * Observed outer integer producers: bitpacked=1, FoR=2, RunEnd=4, Delta=8.
     */
    uint32_t integer_decode_kind;
} vx_array_decode_bounds;

/**
 * Options for creating a data source.
 */
typedef struct {
    /**
     * Required: paths to files, tables, or layout trees. Each entry may be a
     * glob pattern like "*.vortex". Must point to an array of size
     * "paths_len". "paths" bytes are copied.
     */
    const vx_view *paths;
    /**
     * Number of entries in "paths".
     */
    size_t paths_len;
} vx_data_source_options;

/**
 * Used for estimating number of partitions in a data source or number of rows
 * in a partition.
 */
typedef struct {
    vx_estimate_type type;
    /**
     * Set only when "type" is not VX_ESTIMATE_UNKNOWN.
     */
    uint64_t estimate;
} vx_estimate;

/**
 * One exact positional read. Only `bytes_read` and the destination bytes may be modified.
 * The destination is valid only until the synchronous callback returns.
 */
typedef struct {
    /**
     * Source byte offset.
     */
    uint64_t offset;
    /**
     * Writable destination with `length` bytes and the requested alignment.
     */
    uint8_t *destination;
    /**
     * Exact requested length.
     */
    size_t length;
    /**
     * Callback must set this to the number of initialized bytes (initially zero).
     */
    size_t bytes_read;
} vx_host_read_range;

/**
 * Owned, immutable-size, thread-safe host reader descriptor.
 *
 * All reads must observe the same byte generation for the lifetime of dependent
 * sources, scans and arrays, including reads after the original source is dropped.
 * A provider unable to preserve that generation must fail the read when it changes;
 * immutable size alone is insufficient because retained footer metadata describes bytes.
 *
 * Callbacks must not unwind and may run concurrently on blocking I/O workers.
 * `read_ranges` returns zero on success; nonzero fails the entire batch. It may
 * write a NUL-terminated diagnostic into `error` (at most `error_capacity` bytes).
 * Every range must report exactly `length` initialized bytes on success.
 * The callback must drain all writes before returning, including on failure.
 */
typedef struct {
    /**
     * Owned callback context. NULL is allowed for stateless callbacks.
     */
    void *context;
    /**
     * Required release function, called exactly once after ownership transfer.
     */
    void (*release)(void *);
    /**
     * Required synchronous exact-read callback.
     */
    int32_t (*read_ranges)(void *, vx_host_read_range *, size_t, char *, size_t);
    /**
     * Immutable source size in bytes.
     */
    uint64_t size;
    /**
     * Maximum ranges in one callback; also limits native read concurrency.
     */
    uint32_t max_batch_ranges;
    /**
     * Maximum bytes in one range.
     */
    uint32_t max_read_bytes;
    /**
     * Maximum active callbacks for this source.
     */
    uint32_t max_concurrent_reads;
    /**
     * Maximum total destination bytes in admitted callbacks, not retained results.
     */
    uint32_t max_inflight_bytes;
} vx_host_read_source;

/**
 * Optional limits for assembling logical reads from bounded callback fragments.
 *
 * The live bound covers serialized allocation storage, including alignment padding,
 * until the last buffer, clone or slice is released. It does not cover decoded arrays,
 * allocator bookkeeping, GPU allocations or scratch space. Budget pressure fails
 * promptly rather than waiting for buffers retained by the same scan.
 */
typedef struct {
    /**
     * Maximum requested bytes in one logical read, before alignment padding.
     */
    uint64_t max_logical_read_bytes;
    /**
     * Maximum live serialized allocation bytes shared by this source and its scans.
     */
    uint64_t max_live_bytes;
} vx_host_read_assembly_limits;

/**
 * Literal top-level UTF-8 field name. Dots/asterisks have no special meaning.
 */
typedef struct {
    /**
     * Borrowed UTF-8 bytes; NULL requires zero length.
     */
    const char *ptr;
    /**
     * Length in bytes, not NUL-terminated.
     */
    uint64_t len;
} vx_segment_hint_field;

/**
 * Explicit logical planning bounds. No predicate evaluation or zone-map pruning occurs.
 */
typedef struct {
    /**
     * Maximum input fields, including duplicates.
     */
    uint64_t max_fields;
    /**
     * Maximum native field path components.
     */
    uint64_t max_field_depth;
    /**
     * Maximum reader visits.
     */
    uint64_t max_visits;
    /**
     * Maximum total considered child slots (including name lookups).
     */
    uint64_t max_child_slots;
    /**
     * Maximum simultaneous reader depth.
     */
    uint64_t max_depth;
    /**
     * Maximum unique encoded segments.
     */
    uint64_t max_segments;
    /**
     * Maximum total encoded segment bytes.
     */
    uint64_t max_bytes;
    /**
     * Maximum total input UTF-8 bytes, separate from encoded bytes.
     */
    uint64_t max_field_name_bytes;
} vx_segment_hint_limits;

/**
 * Exact encoded segment. Segment granularity may include unselected rows.
 */
typedef struct {
    /**
     * Encoded byte offset.
     */
    uint64_t offset;
    /**
     * Encoded byte length; no gap widening.
     */
    uint64_t length;
    /**
     * Required alignment in bytes.
     */
    uint64_t alignment_bytes;
} vx_segment_hint_range;

/**
 * Scan row selection.
 * "idx" is copied while calling vx_data_source_scan and can be freed after.
 */
typedef struct {
    /**
     * Used only when "include" is not VX_SELECTION_INCLUDE_ALL.
     * If set, must point to an array of len "idx_len" row_indices.
     * May be NULL when idx_len is 0.
     */
    const uint64_t *idx;
    /**
     * Used only when "include" is not VX_SELECTION_INCLUDE_ALL
     */
    size_t idx_len;
    vx_scan_selection_include include;
} vx_scan_selection;

/**
 * Scan options. All fields are optional. To return everything,
 * zero-initialize this struct.
 */
typedef struct {
    /**
     * What columns to return. NULL means all columns.
     */
    const vx_expression *projection;
    /**
     * Predicate expression. NULL means no filter.
     */
    const vx_expression *filter;
    /**
     * Row range [begin, end). Setting row_range_begin and row_range_end to 0
     * means no limit.
     */
    uint64_t row_range_begin;
    uint64_t row_range_end;
    /**
     * Row-index filter applied after row_range.
     */
    vx_scan_selection selection;
    /**
     * Maximum number of rows to return. 0 means no limit.
     */
    uint64_t limit;
    /**
     * If true, return in storage order.
     */
    bool ordered;
} vx_scan_options;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Set the number of background worker threads driving the shared FFI runtime.
 *
 * Calling this with a non-zero count opts the process into a Vortex-owned thread pool. These
 * background threads drive the same executor as host threads currently inside FFI calls. If this
 * function is never called, Vortex creates no runtime worker threads and execution remains
 * entirely host-thread-driven.
 *
 * This setting is process-global and affects all FFI sessions. Passing zero restores the
 * host-thread-only configuration by signalling all background workers to stop. Increasing the
 * count starts workers immediately; decreasing it signals excess workers to stop.
 */
void vx_runtime_set_worker_threads(size_t worker_threads);

/**
 * Return the configured number of Vortex-owned background worker threads.
 *
 * Zero means the runtime is entirely driven by host threads entering FFI calls.
 */
size_t vx_runtime_worker_count(void);

/**
 * Free a vx_array
 */
void vx_array_free(const vx_array *ptr);

/**
 * Check if array's dtype is nullable.
 * As a particular example, a Null array is nullable.
 */
bool vx_array_is_nullable(const vx_array *array);

/**
 * Check array's dtype against a variant.
 * Equivalent to vx_get_dtype_variant(vx_array_dtype(array)).
 *
 * Example:
 *
 * const vx_array* array = vx_array_new_null(1);
 * assert(vx_array_has_dtype(array, DTYPE_NULL));
 * vx_array_free(array);
 */
bool vx_array_has_dtype(const vx_array *array, vx_dtype_variant variant);

/**
 * Check whether array has a Primitive dtype with a specific ptype.
 *
 * const vx_array* array = vx_array_new_null(1);
 * assert(!vx_array_is_primitive(array, PTYPE_U32));
 * vx_array_free(array);
 */
bool vx_array_is_primitive(const vx_array *array, vx_ptype ptype);

/**
 * Return array's validity as a type and a boolean array.
 */
void vx_array_get_validity(const vx_array *array, vx_validity *validity, vx_error **error);

/**
 * Get the length of the array.
 */
size_t vx_array_len(const vx_array *array);

/**
 * Get array's dtype
 */
const vx_dtype *vx_array_dtype(const vx_array *array);

const vx_array *vx_array_get_field(const vx_array *array, size_t index, vx_error **error_out);

const vx_array *vx_array_slice(const vx_array *array, size_t start, size_t stop, vx_error **error_out);

/**
 * Check whether array's element at index is invalid (null) according to the
 * validity array. Sets error if index is out of bounds or underlying validity
 * array is corrupted.
 */
bool vx_array_element_is_invalid(const vx_session *session,
                                 const vx_array *array,
                                 size_t index,
                                 vx_error **error);

/**
 * Check how many items in the array are invalid (null).
 */
size_t vx_array_invalid_count(const vx_session *session, const vx_array *array, vx_error **error_out);

/**
 * Increase reference count on vx_array
 */
const vx_array *vx_array_clone(const vx_array *ptr);

/**
 * Create a new array with DTYPE_NULL dtype.
 */
const vx_array *vx_array_new_null(size_t len);

/**
 * Create a new primitive array from an existing buffer.
 * It is caller's responsibility to ensure ptr points to a buffer of correct
 * type. ptr buffer contents are copied.
 * validity can't be NULL.
 *
 * Example:
 *
 * const vx_error* error = NULL;
 * vx_validity validity = {};
 * validity.type = VX_VALIDITY_NON_NULLABLE;
 * uint32_t buffer[] = {1, 2, 3};
 * const vx_array* array = vx_array_new_primitive(PTYPE_U32, buffer, 3,
 *     &validity, &error);
 * vx_array_free(array);
 */
const vx_array *vx_array_new_primitive(vx_ptype ptype,
                                       const void *ptr,
                                       size_t len,
                                       const vx_validity *validity,
                                       vx_error **error);

/**
 * Create a new Bool array from vx_bool_view.
 *
 * Example:
 *
 * a Bool array with 9 elements, first 8 are "true", last is "false".
 *
 * const vx_error* error = NULL;
 * vx_validity validity = {};
 * validity.type = VX_VALIDITY_NON_NULLABLE;
 *
 * uint8_t words\[2\] = {0xff, 0}; // 11111111 00000000
 * vx_bool_view view = {words, 9, 0};
 *
 * const vx_array* array = vx_array_new_bool(&view, &validity, &error);
 * vx_array_free(array);
 */
const vx_array *vx_array_new_bool(const vx_bool_view *view, const vx_validity *validity, vx_error **error);

/**
 * Copy packed bytes into a fixed-size binary array.
 *
 * Supply exactly `len * byte_width` bytes, including bytes for null rows. A zero-width array has
 * `len` rows even though its byte buffer is empty.
 *
 * Returns NULL on error and writes the error to `error_out` if it is not NULL.
 *
 * # Safety
 *
 * A non-NULL `values.ptr` must point to `values.len` readable bytes. A non-NULL `validity`
 * must point to a live validity descriptor, including its array handle if present. A non-NULL
 * `error_out` must point to a writable error slot.
 */
const vx_array *vx_array_new_fixed_size_binary(vx_view values,
                                               uint32_t byte_width,
                                               size_t len,
                                               const vx_validity *validity,
                                               vx_error **error_out);

/**
 * Create a Vortex array by importing an Arrow array via the Arrow C Data Interface.
 *
 * `array` and `schema` together describe a single Arrow array (the standard Arrow C Data
 * Interface pair, e.g. as produced by exporting a record batch). Both are *consumed*: their
 * `release` callbacks are invoked by this function and the caller must not use or release them
 * afterwards.
 *
 * `nullable` controls the top-level nullability of the resulting array's dtype. For an Arrow
 * record batch (which has no top-level validity) pass `false`.
 *
 * On error, returns NULL and sets `error_out`.
 *
 * Example:
 *
 * // export an Arrow record batch into (array, schema), then:
 * vx_error* error = NULL;
 * const vx_array* vx = vx_array_from_arrow(session, &array, &schema, false, &error);
 * // ... push it to a sink or write it ...
 * vx_array_free(vx);
 */
const vx_array *vx_array_from_arrow(const vx_session *session,
                                    FFI_ArrowArray *array,
                                    FFI_ArrowSchema *schema,
                                    bool nullable,
                                    vx_error **error_out);

/**
 * Return the UTF-8 string at `index` in a canonical Utf8 array.
 *
 * Check validity with `vx_array_get_validity`; the bytes of null rows are unspecified.
 * Errors if the index is out of bounds or the array is not a canonical Utf8 array.
 *
 * # Safety
 *
 * The pointer and view lifetime requirements are the same as for `vx_array_binary_at`.
 */
vx_view vx_array_utf8_at(const vx_array *array, size_t index, vx_error **error_out);

/**
 * Return the bytes at `index` in a canonical Binary or FixedSizeBinary array.
 *
 * Check validity with `vx_array_get_validity`; the bytes of null rows are unspecified.
 * The returned view borrows `array`.
 *
 * Errors if the index is out of bounds, the array is not canonical, the type does not match,
 * or the fixed-size binary values are not on the host.
 *
 * # Safety
 *
 * A non-NULL `array` must be a live array handle. A non-NULL `error_out` must point to a
 * writable error slot. Do not read from the returned view after freeing the array.
 */
vx_view vx_array_binary_at(const vx_array *array, size_t index, vx_error **error_out);

/**
 * For a canonical Bool array, return bool at "index".
 * For invalid elements returned value is unspecified, check validity via
 * vx_array_get_validity.
 *
 * Panics if "array" is not canonical - call vx_array_canonicalize first.
 * Panics if "array" is not a Bool array.
 * Panics if "index" is out of bounds.
 */
bool vx_array_get_bool(const vx_array *array, size_t index);

/**
 * Get array's element at position "index".
 *
 * If element at index is invalid, returns a Null vx_scalar.
 *
 * This operation executes the array to extract a scalar and thus is
 * expensive. If you need bulk access, use
 * vx_array_data_ptr_primitive or vx_data_ptr_bool.
 *
 * Errors if "index" is out of bounds.
 */
const vx_scalar *
vx_array_get_scalar(const vx_session *session, const vx_array *array, size_t index, vx_error **error_out);

/**
 * Decode array into its canonical form.
 *
 * On error returns NULL and "sets error_out".
 */
const vx_array *vx_array_canonicalize(const vx_session *session, const vx_array *array, vx_error **error_out);

/**
 * Return a pointer to the values buffer of a canonical Primitive array.
 * Pointer is valid as long as "array" is valid.
 *
 * Errors if array is not a canonical Primitive.
 */
const void *vx_array_data_ptr_primitive(const vx_array *array, vx_error **error_out);

/**
 * Return vx_bool_view for a canonical Bool array.
 * View is valid as long as "array" is valid.
 *
 * Errors if array is not a canonical Bool.
 *
 * Example:
 *
 * vx_validity validity = {};
 * validity.type = VX_VALIDITY_NON_NULLABLE;
 *
 * uint8_t words\[2\] = {0xff, 0}; // 11111111 00000000
 * vx_bool_view view = {words, 9, 0};
 *
 * const vx_array* array = vx_array_new_bool(&view, &validity, &error);
 * vx_bool_view other = vx_array_data_ptr_bool(array, &error);
 *
 * vx_array_free(array);
 */
vx_bool_view vx_array_data_ptr_bool(const vx_array *array, vx_error **error_out);

/**
 * Apply the expression to the array, wrapping it with a ScalarFnArray.
 * This operation takes constant time as it doesn't execute the underlying
 * array. Executing the underlying array still takes O(n) time.
 */
const vx_array *vx_array_apply(const vx_array *array, const vx_expression *expression, vx_error **error);

/**
 * Inspect string lengths without expanding dictionary codes. Returns 1 for a bound,
 * 0 for an unsupported encoding, or -1 on error.
 *
 * # Safety
 * All handles must be live, `out` writable, and `error_out` writable or null.
 */
int32_t vx_array_string_max_length(const vx_session *session,
                                   const vx_array *array,
                                   uint64_t *out,
                                   vx_error **error_out);

/**
 * Inspect decode storage and length metadata without decoding row-length string/decimal data.
 * Unrecognized string encodings have string_bound=false and a conservative capacity fallback.
 *
 * # Safety
 * Handles must be live; out must be writable; error_out must be writable or null.
 */
int32_t vx_array_inspect_decode_bounds(const vx_session *session,
                                       const vx_array *array,
                                       vx_array_decode_bounds *out,
                                       vx_error **error_out);

/**
 * Free a vx_data_source
 */
void vx_data_source_free(const vx_data_source *ptr);

/**
 * Free a vx_file_statistics
 */
void vx_file_statistics_free(const vx_file_statistics *ptr);

/**
 * Clone an owned statistics handle.
 *
 * # Safety
 * `stats` must be a live, non-NULL statistics handle.
 */
const vx_file_statistics *vx_file_statistics_clone(const vx_file_statistics *stats);

/**
 * Return an owned scalar for an exact statistic, or NULL if unavailable.
 * Field indices refer to top-level fields (index zero for a non-struct file).
 * Extension bounds use the storage dtype.
 *
 * # Safety
 * `stats` must be live and `err`, if non-NULL, must be writable.
 */
const vx_scalar *
vx_file_statistics_get(const vx_file_statistics *stats, size_t field, vx_file_stat stat, vx_error **err);

/**
 * Return an inclusive lower (MIN) or upper (MAX) bound, or NULL if unavailable.
 * The bound may be inexact. Other statistics return an invalid argument error.
 *
 * # Safety
 * `stats` must be live and `err`, if non-NULL, must be writable.
 */
const vx_scalar *vx_file_statistics_get_bound(const vx_file_statistics *stats,
                                              size_t field,
                                              vx_file_stat stat,
                                              vx_error **err);

/**
 * Return owned footer statistics from the data source's already-open file.
 * Returns NULL without an error if absent or if the source matches multiple files.
 * Does not perform I/O.
 *
 * # Safety
 * `ds` must be a live handle or NULL; `err`, if non-NULL, must be writable.
 */
const vx_file_statistics *vx_data_source_file_statistics(const vx_data_source *ds, vx_error **err);

/**
 * Create a data source.
 * The first matched file is opened eagerly. to read the schema. All other I/O
 * is deferred until a scan is requested.
 *
 * On error, returns NULL and sets "err".
 */
const vx_data_source *
vx_data_source_new(const vx_session *session, const vx_data_source_options *options, vx_error **err);

/**
 * Create a data source from a single in-memory Vortex file.
 *
 * "buffer_len" is the length of "buffer" in bytes.
 * The bytes are borrowed, not copied: the caller must keep "buffer" alive and
 * unmodified until the data source is freed.
 *
 * On error, returns NULL and sets "err".
 */
const vx_data_source *
vx_data_source_new_buffer(const vx_session *session, const void *buffer, size_t buffer_len, vx_error **err);

/**
 * Write a single-file source's natural layout split boundaries for a projection.
 *
 * `fields` names the projected top-level fields (literal UTF-8 names; no dot or wildcard
 * parsing); `nfields == 0` selects every field, or the whole root when it is not a struct. The
 * result holds only boundaries that cut no block a scan of the selected fields reads: every
 * nested child and every struct validity child counts, while unselected columns are ignored.
 * Zone maps, dictionary values and list elements/offsets are not row-aligned, so each list
 * block counts as one block. Differently chunked blocks can share few boundaries (at worst
 * only the endpoints). Boundaries are sorted, unique root row offsets starting at 0 and ending
 * at the row count; adjacent pairs form the splits, and a zero-row source returns `[0]`. Writes at most
 * `capacity` values to `out` and always sets `*len` to the total, so a short buffer can be retried. `out` may
 * be NULL when `capacity` is 0. Metadata only; no data I/O. Sources matching more than one file, unknown
 * field names and non-struct roots with a nonempty field list return an error.
 *
 * # Safety
 * `ds` must be live; `fields` must reference `nfields` readable views (NULL allowed when
 * `nfields` is 0); `out` must be writable for `capacity` values; `len` must be writable;
 * `err`, if non-NULL, must be writable.
 */
int32_t vx_data_source_layout_splits(const vx_data_source *ds,
                                     const vx_view *fields,
                                     size_t nfields,
                                     uint64_t *out,
                                     size_t capacity,
                                     size_t *len,
                                     vx_error **err);

/**
 * Increase reference count on vx_data_source
 */
const vx_data_source *vx_data_source_clone(const vx_data_source *ptr);

/**
 * Return data source's dtype
 */
const vx_dtype *vx_data_source_dtype(const vx_data_source *ds);

/**
 * Write data source's row count estimate into "row_count".
 */
void vx_data_source_get_row_count(const vx_data_source *ds, vx_estimate *row_count);

/**
 * Free a vx_file_metadata
 */
void vx_file_metadata_free(const vx_file_metadata *ptr);

/**
 * Copy a retained single-file source's footer into independent metadata storage.
 * Serializing and reparsing is deliberate: slicing/cloning its layout's backing buffer
 * can retain data segments covered by the original tail read.
 *
 * # Safety
 * `session` and `source` must be live or NULL; `err`, if non-NULL, must be writable.
 */
const vx_file_metadata *
vx_data_source_file_metadata(const vx_session *session, const vx_data_source *source, vx_error **err);

/**
 * Retain serialized metadata only, dropping the prepared footer in the returned handle.
 *
 * # Safety
 * metadata must be live or NULL; non-null err must be writable.
 */
const vx_file_metadata *vx_file_metadata_serialized_only(const vx_file_metadata *metadata, vx_error **err);

/**
 * Parse a fresh footer from detached immutable bytes, without file I/O or serialization.
 *
 * # Safety
 * session and metadata must be live or NULL; non-null err must be writable.
 */
const vx_file_metadata *
vx_file_metadata_reparse(const vx_session *session, const vx_file_metadata *metadata, vx_error **err);

/**
 * Reopen an owned reader with a known footer and the descriptor's file size, without I/O.
 * The caller must validate that metadata describes this reader's immutable byte generation.
 * Ownership transfer follows `vx_data_source_new_read_source`, also on errors.
 * NULL assembly limits disable assembly. No initial-read segments are retained.
 *
 * # Safety
 * Handles/descriptors must be live/readable or NULL; callbacks obey the host-reader contract.
 * `err`, if non-NULL, must be writable.
 */
const vx_data_source *
vx_data_source_new_read_source_with_metadata(const vx_session *session,
                                             const vx_host_read_source *source,
                                             const vx_host_read_assembly_limits *assembly_limits,
                                             const vx_file_metadata *metadata,
                                             vx_error **err);

/**
 * Open one Vortex file over an owned positional reader, bypassing path-keyed footer caches.
 *
 * If `source` and its `release` callback are non-NULL, ownership of its context
 * transfers at entry, including on validation/open failure; do not reuse the
 * descriptor. A missing descriptor or release callback is rejected without
 * taking ownership. The descriptor itself is copied. NULL context is allowed.
 * The owner survives dependent scans and active callbacks. Dropping a waiting
 * scan cannot cancel an already-started callback or release its destinations.
 *
 * # Safety
 * `source` must be readable for the call; its callbacks must obey the descriptor
 * contract. `session` must be live or NULL; `err`, if non-NULL, must be writable.
 */
const vx_data_source *
vx_data_source_new_read_source(const vx_session *session, const vx_host_read_source *source, vx_error **err);

/**
 * Open a Vortex file using bounded callback fragments and lifetime-accounted assembly.
 *
 * Ownership transfer follows [`vx_data_source_new_read_source`], including invalid
 * session or assembly limits. Both assembly limits must be nonzero and fit the
 * platform's allocation capacity; the logical bound must not exceed the live bound.
 * Every read, including metadata, uses the same live budget. A fragmented request
 * whose alignment exceeds `source.max_read_bytes` is explicitly rejected.
 *
 * # Safety
 * `source` and `assembly_limits` must be readable or NULL; callbacks must obey the
 * descriptor contract. `session` must be live or NULL; `err`, if non-NULL, writable.
 */
const vx_data_source *
vx_data_source_new_read_source_with_assembly(const vx_session *session,
                                             const vx_host_read_source *source,
                                             const vx_host_read_assembly_limits *assembly_limits,
                                             vx_error **err);

/**
 * Free a vx_segment_hint_plan
 */
void vx_segment_hint_plan_free(const vx_segment_hint_plan *ptr);

/**
 * Plan metadata-only encoded ranges for literal top-level fields and half-open rows.
 * Empty fields select no fields, except required nullable struct validity. A successful
 * result owns its ranges; no read, path open, predicate evaluation or zone-map pruning occurs.
 * Invalid input/metadata is an error, distinct from an advisory refusal.
 *
 * # Safety
 * Handles/options must be live or NULL. `fields` must describe `field_count` readable entries,
 * each non-NULL field pointer must describe its declared readable bytes. NULL requires zero
 * count/length. `err`, if non-NULL, must be writable. All input borrows last only for this call.
 */
const vx_segment_hint_plan *vx_data_source_segment_hints(const vx_data_source *ds,
                                                         const vx_segment_hint_field *fields,
                                                         uint64_t field_count,
                                                         uint64_t row_begin,
                                                         uint64_t row_end,
                                                         const vx_segment_hint_limits *limits,
                                                         vx_error **err);

/**
 * Read the outcome of a live, non-NULL plan.
 * # Safety
 * `plan` must be a live plan.
 */
vx_segment_hint_status vx_segment_hint_plan_status(const vx_segment_hint_plan *plan);

/**
 * Borrow immutable ranges until plan free. Empty results have length zero.
 * # Safety
 * `plan` must be a live plan.
 */
const vx_segment_hint_range *vx_segment_hint_plan_ranges(const vx_segment_hint_plan *plan);

/**
 * Read range count of a live plan.
 * # Safety
 * `plan` must be a live plan.
 */
uint64_t vx_segment_hint_plan_len(const vx_segment_hint_plan *plan);

/**
 * Free a vx_dtype
 */
void vx_dtype_free(const vx_dtype *ptr);

/**
 * Increase reference count on vx_dtype
 */
const vx_dtype *vx_dtype_clone(const vx_dtype *ptr);

/**
 * Create a new null data type.
 */
const vx_dtype *vx_dtype_new_null(void);

/**
 * Create a new boolean data type.
 */
const vx_dtype *vx_dtype_new_bool(bool is_nullable);

/**
 * Create a new primitive data type.
 */
const vx_dtype *vx_dtype_new_primitive(vx_ptype ptype, bool is_nullable);

/**
 * Create a new variable length UTF-8 data type.
 */
const vx_dtype *vx_dtype_new_utf8(bool is_nullable);

/**
 * Create a new variable length binary data type.
 */
const vx_dtype *vx_dtype_new_binary(bool is_nullable);

/**
 * Create a fixed-size binary data type. The byte width may be zero.
 */
const vx_dtype *vx_dtype_new_fixed_size_binary(uint32_t byte_width, bool is_nullable);

/**
 * Create a new list data type.
 *
 * Takes ownership of "element".
 */
const vx_dtype *vx_dtype_new_list(const vx_dtype *element, bool is_nullable);

/**
 * Create a new fixed-size list data type.
 *
 * Takes ownership of the `element` pointer.
 */
const vx_dtype *vx_dtype_new_fixed_size_list(const vx_dtype *element, uint32_t size, bool is_nullable);

/**
 * Create a new struct data type.
 *
 * Takes ownership of the `struct_dtype` pointer.
 */
const vx_dtype *vx_dtype_new_struct(vx_struct_fields *struct_dtype, bool is_nullable);

/**
 * Create a new decimal data type.
 *
 * Returns NULL if `precision` or `scale` is invalid.
 */
const vx_dtype *vx_dtype_new_decimal(uint8_t precision, int8_t scale, bool is_nullable);

/**
 * Get the variant of a [`vx_dtype`].
 */
vx_dtype_variant vx_dtype_get_variant(const vx_dtype *dtype);

/**
 * Return whether the given [`vx_dtype`] is nullable.
 */
bool vx_dtype_is_nullable(const vx_dtype *dtype);

/**
 * Returns the [`vx_ptype`] of a primitive.
 */
vx_ptype vx_dtype_primitive_ptype(const vx_dtype *dtype);

/**
 * Returns the precision of a decimal.
 */
uint8_t vx_dtype_decimal_precision(const vx_dtype *dtype);

/**
 * Returns the scale of a decimal.
 */
int8_t vx_dtype_decimal_scale(const vx_dtype *dtype);

/**
 * If "dtype" is DTYPE_STRUCT, return owned vx_struct_fields for this struct,
 * return NULL otherwise. Returned vx_struct_fields must be released with
 * vx_struct_fields_free.
 */
const vx_struct_fields *vx_dtype_struct_dtype(const vx_dtype *dtype);

/**
 * If "dtype" is DTYPE_LIST, return its element dtype, return NULL otherwise.
 */
const vx_dtype *vx_dtype_list_element(const vx_dtype *dtype);

/**
 * If "dtype" is DTYPE_FIXED_SIZE_LIST, return its element dtype, return NULL
 * otherwise.
 */
const vx_dtype *vx_dtype_fixed_size_list_element(const vx_dtype *dtype);

/**
 * Returns the size of a fixed-size list.
 */
uint32_t vx_dtype_fixed_size_list_size(const vx_dtype *dtype);

/**
 * Return the byte width of a fixed-size binary data type.
 *
 * Panics if `dtype` is not a fixed-size binary data type.
 *
 * # Safety
 *
 * `dtype` must be a live data type handle.
 */
uint32_t vx_dtype_fixed_size_binary_width(const vx_dtype *dtype);

/**
 * Convert a dtype to ArrowSchema, resolving extension types through `session`'s Arrow
 * conversion registry.
 * You can use the dtype after conversion
 * On success, returns 0. On error, sets err and returns 1.
 */
int vx_dtype_to_arrow_schema(const vx_session *session,
                             const vx_dtype *dtype,
                             FFI_ArrowSchema *schema,
                             vx_error **err);

/**
 * Create a Vortex dtype from an Arrow C Data Interface schema, resolving extension types
 * through `session`'s Arrow conversion registry.
 *
 * `schema` must point to a valid `ArrowSchema` describing a struct (record-batch) schema. It is
 * *consumed*: its `release` callback is invoked by this function and the caller must not use or
 * release it afterwards. The returned dtype is a non-nullable struct, mirroring how Arrow record
 * batches map to Vortex arrays.
 *
 * On error, returns NULL and sets `err`.
 */
const vx_dtype *
vx_dtype_from_arrow_schema(const vx_session *session, FFI_ArrowSchema *schema, vx_error **err);

/**
 * Free a vx_error
 */
void vx_error_free(const vx_error *ptr);

/**
 * Return a message view borrowed from `error`.
 *
 * # Safety
 *
 * `error` must be a non-null, live `vx_error` handle and remain live while the view is used.
 */
vx_view vx_error_message(const vx_error *error);

/**
 * Return the error category, or VX_ERROR_CODE_OTHER for a NULL handle.
 *
 * # Safety
 *
 * A non-NULL `error` must be a live `vx_error` handle.
 */
vx_error_code vx_error_get_code(const vx_error *error);

/**
 * Free a vx_expression
 */
void vx_expression_free(const vx_expression *ptr);

/**
 * Create a root expression. A root expression, applied to an array in
 * vx_array_apply, takes the array itself as opposed to functions like
 * vx_expression_column or vx_expression_select which take the array's parts.
 *
 * Example:
 *
 * const vx_array* array = ...;
 * vx_expression* root = vx_expression_root();
 * const vx_error* error = NULL;
 * vx_array* applied_array = vx_array_apply(array, root, &error);
 * // array and applied_array are identical
 * vx_array_free(applied_array);
 * vx_expression_free(root);
 * vx_array_free(array);
 */
vx_expression *vx_expression_root(void);

/**
 * Increase reference count on vx_expression
 */
vx_expression *vx_expression_clone(const vx_expression *ptr);

/**
 * Bind and optimize a filter against an input dtype without reading any rows.
 *
 * Returns 0 on success, or 1 and writes `err` on failure. Binding and optimization
 * failures have the Compute category; a non-boolean result is InvalidArgument.
 * The expression and dtype remain borrowed. This validates the filter even for empty scans;
 * failures that depend on row values can still occur during execution.
 *
 * # Safety
 *
 * `expression` and `dtype` must be null or live borrowed handles. `err` must be null
 * or writable for one error pointer. Null input handles return InvalidArgument.
 */
int32_t vx_expression_validate_filter(const vx_expression *expression, const vx_dtype *dtype, vx_error **err);

/**
 * Create a literal expression from a scalar.
 *
 * Literal expressions are useful for constants in expression trees, especially scan
 * predicates. For example, a caller can compare a column expression to a scalar
 * threshold and pass the resulting predicate to `vx_data_source_scan`.
 *
 * Example:
 *
 * vx_error* error = NULL;
 * const vx_data_source* data_source = ...;
 *
 * vx_expression* root = vx_expression_root();
 * vx_expression* age = vx_expression_get_item("age", root);
 *
 * vx_scalar* threshold_scalar = vx_scalar_new_u8(50, false);
 * vx_expression* threshold = vx_expression_literal(threshold_scalar, &error);
 * vx_scalar_free(threshold_scalar);
 *
 * vx_expression* predicate = vx_expression_binary(VX_OPERATOR_GTE, age, threshold);
 * vx_scan_options options = {};
 * options.filter = predicate;
 *
 * vx_scan* scan = vx_data_source_scan(data_source, &options, NULL, &error);
 *
 * vx_scan_free(scan);
 * vx_expression_free(predicate);
 * vx_expression_free(threshold);
 * vx_expression_free(age);
 * vx_expression_free(root);
 */
vx_expression *vx_expression_literal(const vx_scalar *scalar, vx_error **err);

/**
 * Create an expression that selects (includes) specific fields from a child
 * expression. Child expression must have a DTYPE_STRUCT dtype. Errors in
 * vx_array_apply if the child expression doesn't have a specified field.
 *
 * Returns a DTYPE_STRUCT array with selected fields.
 * Returns NULL if `child` is NULL, `names` is NULL with `len > 0`, or any field name is not
 * valid UTF-8. Use `vx_expression_select_checked` to receive an error.
 *
 * Example:
 *
 * vx_expression* root = vx_expression_root();
 * vx_view names[] = {{"name", 4}, {"age", 3}};
 * vx_expression* select = vx_expression_select(names, 2, root);
 * vx_expression_free(select);
 * vx_expression_free(root);
 *
 * # Safety
 *
 * `names` must be valid for `len` views (or NULL when `len == 0`), with each view
 * valid for its byte length. `child` must be NULL or a live expression.
 */
vx_expression *vx_expression_select(const vx_view *names, size_t len, const vx_expression *child);

/**
 * Create a field-selection expression, reporting invalid names or a NULL child
 * as InvalidArgument through `err` and returning NULL. Missing fields are
 * reported when binding or applying the expression.
 *
 * # Safety
 *
 * `names` must be valid for `len` views (or NULL when `len == 0`), with each view
 * valid for its byte length. `child` must be NULL or a live expression. `err` must
 * be NULL or point to writable storage for one error pointer.
 */
vx_expression *
vx_expression_select_checked(const vx_view *names, size_t len, const vx_expression *child, vx_error **err);

/**
 * Create an AND expression for multiple child expressions.
 * Returns NULL if `len == 0` or `expressions` is NULL.
 */
vx_expression *vx_expression_and(const vx_expression *const *expressions, size_t len);

/**
 * Create an OR disjunction expression for multiple child expressions.
 * Returns NULL if `len == 0` or `expressions` is NULL.
 */
vx_expression *vx_expression_or(const vx_expression *const *expressions, size_t len);

/**
 * Create a binary expression for two expressions of form lhs OP rhs.
 *
 * Example for a binary sum:
 *
 * vx_expression* age = vx_expression_column("age");
 * vx_expression* height = vx_expression_column("height");
 * vx_expression* sum = vx_expression_binary(VX_OPERATOR_ADD, age, height);
 * vx_expression_free(sum);
 * vx_expression_free(height);
 * vx_expression_free(age);
 *
 * Example for a binary equality function:
 *
 * vx_expression* vx_expression_eq(
 *     const vx_expression* lhs,
 *     const vx_expression* rhs
 * ) {
 *     return vx_expression_binary(VX_OPERATOR_EQ, lhs, rhs);
 * }
 */
vx_expression *
vx_expression_binary(vx_binary_operator operator_, const vx_expression *lhs, const vx_expression *rhs);

/**
 * Create a logical NOT of the child expression.
 *
 * Returns the logical negation of the input boolean expression.
 */
vx_expression *vx_expression_not(const vx_expression *child);

/**
 * Create an expression that checks for null values.
 *
 * Returns a boolean array indicating which positions contain null values.
 */
vx_expression *vx_expression_is_null(const vx_expression *child);

/**
 * Create a non-nullable boolean expression that is true where the child is not null.
 * Borrows `child`; returns an owned expression or null with an optional error.
 *
 * # Safety
 *
 * `child` must be null or a live borrowed expression. Non-null `err` must be writable for one
 * error pointer. Free returned expressions with `vx_expression_free` and errors with
 * `vx_error_free`.
 */
vx_expression *vx_expression_is_not_null(const vx_expression *child, vx_error **err);

/**
 * Create `needle IN (list)` with the following null semantics:
 * - A null needle or null list yields null, including a null needle with an empty list.
 * - Otherwise, a matching value yields true, even if the list also contains null.
 * - A non-match yields null if the list contains a null element, otherwise false.
 *
 * Vortex defines an empty list as false for a non-null needle and null for a null needle.
 * Negation preserves that null. SQL consumers must fold empty IN/NOT IN before pushdown
 * when their empty-list semantics differ.
 * Floats match by bit pattern: -0.0 differs from +0.0, and NaN matches only the same payload.
 * Callers must decline float IN/NOT IN pushdown unless every list element is non-zero and non-NaN.
 * The list must be a literal with a List dtype; other expressions return an error at construction.
 * Callers must match its element dtype to the needle's dtype, ignoring nullability, before pushdown.
 * Mismatches surface in `vx_array_apply`, or at partition execution for scan filters (for example,
 * in a partition-scan entry point or `vx_partition_next`).
 * Borrows both inputs; returns an owned expression or null with an optional error.
 *
 * # Safety
 *
 * `needle` and `list` must be null or live borrowed expressions. Non-null `err` must be writable
 * for one error pointer. Free returned expressions with `vx_expression_free` and errors with
 * `vx_error_free`.
 */
vx_expression *vx_expression_in_list(const vx_expression *needle, const vx_expression *list, vx_error **err);

/**
 * Create a checked SQL IN expression. See `vx_expression_in_list` for
 * literal-list requirements and null and floating-point comparison semantics.
 *
 * # Safety
 *
 * Non-NULL inputs must be live expression handles. A non-NULL `err` must
 * point to writable storage for one error pointer.
 */
vx_expression *vx_expression_in(const vx_expression *needle, const vx_expression *list, vx_error **err);

/**
 * Create a case-sensitive, non-negated LIKE expression.
 *
 * `%` matches any sequence and `_` matches one character. Backslash escapes the next
 * pattern character. A null input or pattern yields null. Input and pattern must have
 * Utf8 dtypes; incompatible types fail filter validation or application.
 * Borrows and clones both inputs; they may be freed after this call. Returns an owned
 * expression, or null with an optional error.
 *
 * # Safety
 *
 * `child` and `pattern` must be null or live borrowed expressions. Non-null `err` must
 * be writable for one error pointer. Free returned expressions with `vx_expression_free`
 * and errors with `vx_error_free`.
 */
vx_expression *vx_expression_like(const vx_expression *child, const vx_expression *pattern, vx_error **err);

/**
 * Create an expression that extracts a named field from a struct expression.
 * Child expression must have a DTYPE_STRUCT dtype.
 * Errors in vx_array_apply if the root array doesn't have a specified field.
 *
 * Accesses the specified field from the result of the child expression.
 *
 * Example: if child is Struct { name=u8, age=u16 } and we do
 * vx_expression_get_item("name", child), output type will be DTYPE_U8
 *
 * "item" is copied. Returns NULL if "item" is not valid UTF-8.
 */
vx_expression *vx_expression_get_item(vx_view item, const vx_expression *child);

/**
 * Create an expression that checks if a value is contained in a list.
 *
 * Returns a boolean array indicating whether the value appears in each list.
 */
vx_expression *vx_expression_list_contains(const vx_expression *list, const vx_expression *value);

/**
 * Set the stderr logger to output at the specified level.
 *
 * The logger will only be installed on the first call.
 */
void vx_set_log_level(vx_log_level level);

/**
 * Free a vx_scalar
 */
void vx_scalar_free(const vx_scalar *ptr);

/**
 * Clone a vx_scalar
 */
vx_scalar *vx_scalar_clone(const vx_scalar *scalar);

/**
 * Return scalar's dtype.
 */
const vx_dtype *vx_scalar_dtype(const vx_scalar *scalar);

/**
 * Return whether scalar is a typed Null value.
 */
bool vx_scalar_is_null(const vx_scalar *scalar);

/**
 * Create a boolean scalar.
 */
vx_scalar *vx_scalar_new_bool(bool value, bool is_nullable);

/**
 * Return the boolean value stored in the scalar.
 *
 * Panics if the scalar is not a Bool scalar, or is null.
 */
bool vx_scalar_get_bool(const vx_scalar *scalar);

/**
 * Create a u8 scalar.
 */
vx_scalar *vx_scalar_new_u8(uint8_t value, bool is_nullable);

/**
 * Return u8 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
uint8_t vx_scalar_get_u8(const vx_scalar *scalar);

/**
 * Create a u16 scalar.
 */
vx_scalar *vx_scalar_new_u16(uint16_t value, bool is_nullable);

/**
 * Return u16 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
uint16_t vx_scalar_get_u16(const vx_scalar *scalar);

/**
 * Create a u32 scalar.
 */
vx_scalar *vx_scalar_new_u32(uint32_t value, bool is_nullable);

/**
 * Return u32 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
uint32_t vx_scalar_get_u32(const vx_scalar *scalar);

/**
 * Create a u64 scalar.
 */
vx_scalar *vx_scalar_new_u64(uint64_t value, bool is_nullable);

/**
 * Return u64 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
uint64_t vx_scalar_get_u64(const vx_scalar *scalar);

/**
 * Create a i8 scalar.
 */
vx_scalar *vx_scalar_new_i8(int8_t value, bool is_nullable);

/**
 * Return i8 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
int8_t vx_scalar_get_i8(const vx_scalar *scalar);

/**
 * Create a i16 scalar.
 */
vx_scalar *vx_scalar_new_i16(int16_t value, bool is_nullable);

/**
 * Return i16 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
int16_t vx_scalar_get_i16(const vx_scalar *scalar);

/**
 * Create a i32 scalar.
 */
vx_scalar *vx_scalar_new_i32(int32_t value, bool is_nullable);

/**
 * Return i32 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
int32_t vx_scalar_get_i32(const vx_scalar *scalar);

/**
 * Create a i64 scalar.
 */
vx_scalar *vx_scalar_new_i64(int64_t value, bool is_nullable);

/**
 * Return i64 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
int64_t vx_scalar_get_i64(const vx_scalar *scalar);

/**
 * Create a f32 scalar.
 */
vx_scalar *vx_scalar_new_f32(float value, bool is_nullable);

/**
 * Return f32 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
float vx_scalar_get_f32(const vx_scalar *scalar);

/**
 * Create a f64 scalar.
 */
vx_scalar *vx_scalar_new_f64(double value, bool is_nullable);

/**
 * Return f64 value stored in scalar.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
double vx_scalar_get_f64(const vx_scalar *scalar);

/**
 * Create a 16-bit floating point scalar.
 * The value is read from raw uint16_t.
 */
vx_scalar *vx_scalar_new_f16_bits(uint16_t bits, bool is_nullable);

/**
 * Return 16-bit floating point value stored in scalar.
 * The value is read into raw uint16_t.
 *
 * Panics if scalar is not a primitive scalar of this type or is null.
 */
uint16_t vx_scalar_get_f16_bits(const vx_scalar *scalar);

/**
 * Create a UTF-8 scalar.
 *
 * "value" bytes are copied into scalar.
 * Errors on invalid UTF-8.
 */
vx_scalar *vx_scalar_new_utf8(vx_view value, bool is_nullable, vx_error **err);

/**
 * Copy `len` bytes into a variable-length binary scalar.
 *
 * Returns NULL on error and writes the error to `err` if it is not NULL.
 *
 * # Safety
 *
 * A non-NULL `ptr` must point to `len` readable bytes in a single allocation, and `len` must
 * fit in `isize`. A non-NULL `err` must point to a writable error slot.
 */
vx_scalar *vx_scalar_new_binary(const uint8_t *ptr, size_t len, bool is_nullable, vx_error **err);

/**
 * Copy `len` bytes into a fixed-size binary scalar whose byte width is `len`.
 *
 * Returns NULL if `ptr` is NULL with nonzero length or `len` is too large for either `u32` or
 * `isize`.
 * On error, writes the error to `err` if it is not NULL.
 *
 * # Safety
 *
 * A non-NULL `ptr` must point to `len` readable bytes in a single allocation. A non-NULL
 * `err` must point to a writable error slot.
 */
vx_scalar *vx_scalar_new_fixed_size_binary(const uint8_t *ptr, size_t len, bool is_nullable, vx_error **err);

/**
 * Return UTF-8 string stored in scalar.
 *
 * Returned view borrows the scalar and is valid as long as "scalar" is valid.
 *
 * Panics if scalar is not a Utf8 scalar, or is null.
 */
vx_view vx_scalar_get_utf8(const vx_scalar *scalar);

/**
 * Return the bytes of a Binary or FixedSizeBinary scalar.
 *
 * Panics if the scalar value is null or its type is neither Binary nor FixedSizeBinary.
 *
 * # Safety
 *
 * `scalar` must be a live scalar handle. Do not read from the returned view after freeing the scalar.
 */
vx_view vx_scalar_get_binary(const vx_scalar *scalar);

/**
 * Create a typed null scalar.
 *
 * Returned scalar uses a nullable copy of that logical type, regardless of
 * the input type's top-level nullability.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *vx_scalar_new_null(const vx_dtype *dtype, vx_error **err);

/**
 * Create an extension-typed scalar from its storage scalar.
 *
 * "dtype" must be an extension dtype (for example a date or timestamp dtype
 * taken from a data source's schema, or built via vx_dtype_from_arrow_schema)
 * and "storage" a scalar of that extension type's storage dtype, compared
 * ignoring nullability. The storage value is copied.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *vx_scalar_new_extension(const vx_dtype *dtype, const vx_scalar *storage, vx_error **err);

/**
 * Create a decimal scalar from a signed i8 unscaled value.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *
vx_scalar_new_decimal_i8(int8_t value, uint8_t precision, int8_t scale, bool is_nullable, vx_error **err);

/**
 * Return the unscaled i8 value of a decimal scalar.
 *
 * Panics if the scalar is not a decimal scalar, is null, or the
 * unscaled value does not fit in i8.
 */
int8_t vx_scalar_get_decimal_i8(const vx_scalar *scalar);

/**
 * Create a decimal scalar from a signed i16 unscaled value.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *
vx_scalar_new_decimal_i16(int16_t value, uint8_t precision, int8_t scale, bool is_nullable, vx_error **err);

/**
 * Return the unscaled i16 value of a decimal scalar.
 *
 * Panics if the scalar is not a decimal scalar, is null, or the
 * unscaled value does not fit in i16.
 */
int16_t vx_scalar_get_decimal_i16(const vx_scalar *scalar);

/**
 * Create a decimal scalar from a signed i32 unscaled value.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *
vx_scalar_new_decimal_i32(int32_t value, uint8_t precision, int8_t scale, bool is_nullable, vx_error **err);

/**
 * Return the unscaled i32 value of a decimal scalar.
 *
 * Panics if the scalar is not a decimal scalar, is null, or the
 * unscaled value does not fit in i32.
 */
int32_t vx_scalar_get_decimal_i32(const vx_scalar *scalar);

/**
 * Create a decimal scalar from a signed i64 unscaled value.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *
vx_scalar_new_decimal_i64(int64_t value, uint8_t precision, int8_t scale, bool is_nullable, vx_error **err);

/**
 * Return the unscaled i64 value of a decimal scalar.
 *
 * Panics if the scalar is not a decimal scalar, is null, or the
 * unscaled value does not fit in i64.
 */
int64_t vx_scalar_get_decimal_i64(const vx_scalar *scalar);

/**
 * Copy a decimal's signed 128-bit unscaled value as 16 little-endian bytes.
 * Returns 0 on success, or 1 and sets `err` if the scalar is null, not decimal, or out of range.
 *
 * # Safety
 * `scalar` must be live or NULL; `bytes16`, if non-NULL, must be writable for 16 bytes;
 * `err`, if non-NULL, must be writable.
 */
int vx_scalar_get_decimal_i128_le(const vx_scalar *scalar, uint8_t *bytes16, vx_error **err);

/**
 * Create a decimal scalar.
 *
 * The unscaled value is read from a 16-byte little-endian signed integer
 * buffer.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *vx_scalar_new_decimal_i128_le(const uint8_t *bytes16,
                                         uint8_t precision,
                                         int8_t scale,
                                         bool is_nullable,
                                         vx_error **err);

/**
 * Create a decimal scalar.
 *
 * The unscaled value is read from a 32-byte little-endian signed integer
 * buffer.
 *
 * Returns NULL and sets "err" on error.
 */
vx_scalar *vx_scalar_new_decimal_i256_le(const uint8_t *bytes32,
                                         uint8_t precision,
                                         int8_t scale,
                                         bool is_nullable,
                                         vx_error **err);

/**
 * Create a list scalar.
 *
 * NULL "elements" are allowed only if len == 0.
 * Element dtypes must match "element_dtype", ignoring nullability.
 *
 * # Safety
 *
 * Non-null "element_dtype" and element handles must be live borrowed handles. Non-null
 * "elements" must point to "len" initialized scalar pointers. Non-null "err" must be writable
 * for one error pointer. Inputs are borrowed; free returned scalars and errors with their FFI
 * free functions.
 */
vx_scalar *vx_scalar_new_list(const vx_dtype *element_dtype,
                              const vx_scalar *const *elements,
                              size_t len,
                              bool is_nullable,
                              vx_error **err);

/**
 * Create a fixed-size list scalar.
 *
 * NULL "elements" are allowed only if len == 0.
 * Element dtypes must match "element_dtype", ignoring nullability.
 *
 * # Safety
 *
 * Non-null "element_dtype" and element handles must be live borrowed handles. Non-null
 * "elements" must point to "len" initialized scalar pointers. Non-null "err" must be writable
 * for one error pointer. Inputs are borrowed; free returned scalars and errors with their FFI
 * free functions.
 */
vx_scalar *vx_scalar_new_fixed_size_list(const vx_dtype *element_dtype,
                                         const vx_scalar *const *elements,
                                         uint32_t len,
                                         bool is_nullable,
                                         vx_error **err);

/**
 * Create a struct scalar.
 *
 * NULL "fields" are allowed only if len == 0.
 * Field dtypes must match "struct_dtype" in order, ignoring nullability.
 *
 * # Safety
 *
 * Non-null "struct_dtype" and field handles must be live borrowed handles. Non-null
 * "fields" must point to "len" initialized scalar pointers. Non-null "err" must be writable
 * for one error pointer. Inputs are borrowed; free returned scalars and errors with their FFI
 * free functions.
 */
vx_scalar *vx_scalar_new_struct(const vx_dtype *struct_dtype,
                                const vx_scalar *const *fields,
                                size_t len,
                                vx_error **err);

/**
 * Free a vx_scan
 */
void vx_scan_free(const vx_scan *ptr);

/**
 * Free a vx_partition
 */
void vx_partition_free(const vx_partition *ptr);

/**
 * Scan a data source.
 *
 * A scan may be consumed only once.
 * "options" and "estimate" may be NULL.
 *
 * If "options" is NULL, all rows and columns are returned.
 * If "estimate" is not NULL, the estimated partition count is written to
 * *estimate before returning.
 *
 * Returns NULL and writes an error to "*err" on failure.
 */
vx_scan *vx_data_source_scan(const vx_data_source *data_source,
                             const vx_scan_options *options,
                             vx_estimate *estimate,
                             vx_error **err);

/**
 * Scan a data source with a request-scoped output batching policy.
 *
 * `output_policy` is 0 for the existing default, or 1 for natural boundaries.
 * Natural boundaries are supported by layout-backed sources and do not disable sparse
 * selection optimizations. Unknown policy values return an error before scanning.
 * Options, ownership and error handling are identical to `vx_data_source_scan`.
 */
vx_scan *vx_data_source_scan_with_output_policy(const vx_data_source *data_source,
                                                const vx_scan_options *options,
                                                uint32_t output_policy,
                                                vx_estimate *estimate,
                                                vx_error **err);

/**
 * Return scan's dtype.
 * This function will fail if called after vx_scan_next_partition.
 * On error returns NULL and sets "err".
 */
const vx_dtype *vx_scan_dtype(const vx_scan *scan, vx_error **err);

/**
 * Return an partition from a scan.
 *
 * On success returns a partition.
 * On exhaustion (no more partitions in scan) returns NULL but doesn't set
 * "err".
 * On error returns NULL and sets "err".
 *
 * This function is thread-unsafe. Callers running a multi-threaded pipeline
 * should synchronise on calls to this function and dispatch each produced
 * partition to a dedicated worker thread.
 */
vx_partition *vx_scan_next_partition(vx_scan *scan, vx_error **err);

/**
 * Get partition's estimated row count.
 * Must be called before the first call to vx_partition_next.
 *
 * On success, returns 0.
 * On error, return 1 and sets "error".
 */
int vx_partition_row_count(const vx_partition *partition, vx_estimate *count, vx_error **err);

/**
 * Export a partition as an Arrow C Data Interface `ArrowArrayStream`.
 *
 * Consumes `partition` unconditionally: subsequent calls to `vx_partition_scan_arrow` or
 * `vx_partition_next` are undefined behaviour, and the caller must not free `partition` after
 * calling this function.
 *
 * The returned stream iterates lazily and retains its own handle to `session`, so the caller may
 * free `session` after this function returns.
 *
 * On success, writes `stream` and returns 0.
 * On error, sets `err` and returns 1, freeing `partition`.
 */
int vx_partition_scan_arrow(const vx_session *session,
                            vx_partition *partition,
                            FFI_ArrowArrayStream *stream,
                            vx_error **err);

/**
 * Return an array from a partition.
 *
 * On success returns an array.
 * On exhaustion (no more arrays in partition) returns NULL but doesn't set
 * "err".
 * On error return NULL and sets "err".
 *
 * This function is not thread-safe: call from one thread per partition.
 */
const vx_array *vx_partition_next(vx_partition *partition, vx_error **err);

/**
 * Free a vx_session
 */
void vx_session_free(const vx_session *ptr);

/**
 * Create a new Vortex session.
 *
 * The caller is responsible for freeing the session with [`vx_session_free`].
 */
vx_session *vx_session_new(void);

/**
 * Clone a vx_session
 */
vx_session *vx_session_clone(const vx_session *session);

/**
 * Enable a registered edition by its UTF-8 name. Pass an edition macro with `vx_view_from_cstr`,
 * for example `VX_EDITION_DEFAULT_PREVIEW` to opt in to this header's preview edition.
 *
 * This replaces the enabled edition of the same family on the shared session. Call this
 * before opening a file sink. Use separate sessions for overlapping writes with different editions.
 *
 * Returns 0 on success and 1 on failure. If `error_out` is non-NULL, `*error_out` is cleared on
 * success and set to an error on failure. Free that error with `vx_error_free`.
 *
 * # Safety
 *
 * `session` must be NULL or a live session handle created by this library. `name.ptr` must be
 * readable for `name.len` bytes, or NULL when `name.len` is zero. If non-NULL, `error_out` must be
 * writable.
 */
int vx_session_enable_edition(const vx_session *session, vx_view name, vx_error **error_out);

/**
 * Opens a writable array stream, where sink is used to push values into the stream.
 * To close the stream close the sink with `vx_array_sink_close`.
 * "path" is copied.
 */
vx_array_sink *
vx_array_sink_open_file(const vx_session *session, vx_view path, const vx_dtype *dtype, vx_error **error_out);

/**
 * Push an array into a file sink.
 * Does not take ownership of array.
 *
 * Errors if array's DType doesn't match sink's DType.
 */
void vx_array_sink_push(vx_array_sink *sink, const vx_array *array, vx_error **error_out);

/**
 * Closes an array sink, must be called to ensure all the values pushed to the sink are written
 * to the external resource.
 */
void vx_array_sink_close(vx_array_sink *sink, vx_error **error_out);

/**
 * Abort an array sink. File footer is not written, and file is left invalid.
 * Don't use sink after this call.
 */
void vx_array_sink_abort(vx_array_sink *sink);

/**
 * Free a vx_struct_column_builder
 */
void vx_struct_column_builder_free(const vx_struct_column_builder *ptr);

/**
 * Create a new column-wise struct array builder with given validity and a
 * capacity hint. validity can't be NULL.
 * Capacity hint is for the number of columns.
 * If you don't know capacity, pass 0.
 * if validity is NULL, returns NULL.
 */
vx_struct_column_builder *vx_struct_column_builder_new(const vx_validity *validity, size_t capacity);

/**
 * Add a named field to a struct array builder.
 * All arguments must be non-NULL.
 * If field's length doesn't match lengths of previous fields, sets error.
 * If an error is returned, the builder is still valid, and caller must
 * deallocate it using vx_struct_column_builder_free.
 */
void vx_struct_column_builder_add_field(vx_struct_column_builder *builder,
                                        vx_view name,
                                        const vx_array *field,
                                        vx_error **error);

/**
 * Finalize a struct array builder, returning a struct array.
 * Consumes the builder. Caller doesn't need to free the builder after calling
 * this function.
 *
 * Example:
 *
 * vx_error* error = NULL;
 *
 * vx_validity validity = {};
 * validity.type = VX_VALIDITY_NON_NULLABLE;
 *
 * const vx_array* field_array = vx_array_new_null(5);
 * const vx_struct_column_builder* builder =
 *     vx_struct_column_builder_new(&validity, 1);
 *
 * vx_struct_column_builder_add_field(builder, "age", field_array, &error);
 *
 * vx_array* struct_array = vx_struct_column_builder_finalize(builder, &error);
 *
 * vx_array_free(struct_array);
 * vx_array_free(field_array);
 */
const vx_array *vx_struct_column_builder_finalize(vx_struct_column_builder *builder, vx_error **error);

/**
 * Free a vx_struct_fields
 */
void vx_struct_fields_free(const vx_struct_fields *ptr);

/**
 * Return the number of fields in the struct dtype.
 */
uint64_t vx_struct_fields_nfields(const vx_struct_fields *fields);

/**
 * Return field name at a given index.
 * If index is out of bounds, returns {NULL, 0}.
 *
 * Returned view is valid as long as "dtype" is valid.
 */
vx_view vx_struct_fields_field_name(const vx_struct_fields *fields, size_t idx);

/**
 * Return an owned dtype of the field at a given index.
 * Returns NULL if index is out of bounds or if dtype cannot be parsed.
 */
const vx_dtype *vx_struct_fields_field_dtype(const vx_struct_fields *fields, size_t idx);

/**
 * Free a vx_struct_fields_builder
 */
void vx_struct_fields_builder_free(const vx_struct_fields_builder *ptr);

/**
 * Create a new struct dtype builder.
 */
vx_struct_fields_builder *vx_struct_fields_builder_new(void);

/**
 * Add a field to the struct dtype builder.
 *
 * "name" is copied. Takes ownership of "dtype".
 * Caller must free or finalize the builder.
 */
void vx_struct_fields_builder_add_field(vx_struct_fields_builder *builder,
                                        vx_view name,
                                        const vx_dtype *dtype,
                                        vx_error **error_out);

/**
 * Finalize the struct dtype builder, returning vx_struct_fields.
 *
 * Takes ownership of "builder".
 */
vx_struct_fields *vx_struct_fields_builder_finalize(vx_struct_fields_builder *builder);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

/**
 * Create a view over a null-terminated C string.
 * View is valid as long as "str" is valid
 */
static inline vx_view vx_view_from_cstr(const char *str) {
    vx_view s;
    s.ptr = str;
    s.len = strlen(str);
    return s;
}
