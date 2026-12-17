// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include "vortex/common.hpp"
#include "vortex/estimate.hpp"
#include "vortex/scan.hpp"
#include "vortex/session.hpp"
#include "vortex/scalar.hpp"

#include <vortex.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

/**
 * Resolve one readable regular local file to an absolute canonical UTF-8 path.
 * Resolves relative paths, symlinks, and '..' before opening a Vortex data source.
 * Empty paths, URLs (any '://'), globs, ASCII controls, and invalid UTF-8 throw
 * VortexException with InvalidArgument, including in symlink targets.
 * Filenames with only digits after the first '#' are reserved by object_store
 * and throw InvalidArgument; '%' and other '#' characters stay literal.
 * Resolution failures, non-regular files, and unreadable files throw Io.
 */
std::string local_file_path(std::string_view path);

/** Per-column statistics from a local file's footer. */
class FileStatistics {
public:
    FileStatistics(const FileStatistics &other);
    FileStatistics(FileStatistics &&) noexcept = default;
    FileStatistics &operator=(const FileStatistics &other);
    FileStatistics &operator=(FileStatistics &&) noexcept = default;
    std::optional<Scalar> get(std::size_t field, vx_file_stat stat) const;
    /** Returns an inclusive bound for VX_FILE_STAT_MIN or VX_FILE_STAT_MAX. */
    std::optional<Scalar> get_bound(std::size_t field, vx_file_stat stat) const;

private:
    friend struct detail::Access;
    explicit FileStatistics(const vx_file_statistics *owned) : handle_(owned) {
    }
    struct Deleter {
        void operator()(const vx_file_statistics *ptr) const noexcept;
    };
    std::unique_ptr<const vx_file_statistics, Deleter> handle_;
};

/** Detached parsed footer, dtype, layout and statistics; owns no segment bytes or reader. */
class FileMetadata {
public:
    FileMetadata(FileMetadata &&) noexcept = default;
    FileMetadata &operator=(FileMetadata &&) noexcept = default;
    /** Parse a fresh footer from retained serialized metadata, without file I/O. */
    FileMetadata reparse(const Session &session) const;
    /** Retain only serialized bytes. Call reparse before opening a source with this metadata. */
    FileMetadata serialized_only() const;

private:
    friend struct detail::Access;
    explicit FileMetadata(const vx_file_metadata *owned) : handle_(owned) {
    }
    struct Deleter {
        void operator()(const vx_file_metadata *ptr) const noexcept;
    };
    std::unique_ptr<const vx_file_metadata, Deleter> handle_;
};

/** One exact read; set bytes_read to the initialized destination byte count. */
using HostReadRange = vx_host_read_range;

/** Hard per-source bounds, enforced before allocating read destinations. */
struct HostReadLimits {
    uint32_t max_batch_ranges = 64;
    uint32_t max_read_bytes = 16 * 1024 * 1024;
    uint32_t max_concurrent_reads = 4;
    uint32_t max_inflight_bytes = 64 * 1024 * 1024;
};

/** Explicit opt-in limits for contiguous serialized-read assembly.
 * Live bytes include alignment padding through the last buffer owner; decoded arrays,
 * GPU memory and allocator bookkeeping are excluded. Budget exhaustion fails promptly.
 */
struct HostReadAssemblyLimits {
    uint64_t max_logical_read_bytes;
    uint64_t max_live_bytes;
};

/** Immutable borrowed bytes with a thread-safe, non-throwing last-owner release.
 * Owner deleters must handle failures internally: shared_ptr destruction is noexcept.
 */
struct HostBorrowedRange {
    const uint8_t *data;
    std::shared_ptr<void> owner;
};

/**
 * Thread-safe encoded-byte reader. Its size and byte generation must remain stable
 * through all dependent source, scan and array reads, including after the original
 * DataSource is dropped. If the provider cannot preserve that generation, it must
 * fail a read when content changes: retained footer metadata describes those bytes.
 * Callbacks run on blocking I/O workers and must drain all writes before returning
 * or throwing.
 * Only bytes_read and destination contents may change. Bounds apply to active
 * callback destinations, not to completed buffers retained by a scan.
 * Source destruction must not throw; C release callbacks have no error return.
 */
class HostReadSource {
public:
    virtual ~HostReadSource() = default;
    virtual uint64_t size() const = 0;
    virtual HostReadLimits limits() const {
        return {};
    }
    virtual void read_ranges(std::span<HostReadRange> ranges) = 0;
    /** Optional per-driver logical queue snapshot; must not block or throw. */
    virtual void observe_read_state(size_t, size_t) noexcept {
    }

    /** Optional immutable borrow; decline when storage or alignment cannot be guaranteed.
     * The owner must retain storage and its accounting until the last buffer/slice drops.
     * This callback shares read concurrency and generation rules; release can use any thread.
     */
    virtual std::optional<HostBorrowedRange> try_borrow(uint64_t, size_t, size_t) {
        return std::nullopt;
    }
};

/** Advisory outcome; every refusal has an empty range vector. */
enum class SegmentHintStatus { Ready, UnsupportedSource, UnsupportedLayout, BudgetExceeded };

/** Exact encoded segment; may contain rows outside the requested range. */
struct SegmentHintRange {
    uint64_t offset;
    uint64_t length;
    uint64_t alignment_bytes;
    bool operator==(const SegmentHintRange &) const = default;
};

/** Logical planning bounds, independent of transport admission limits. */
struct SegmentHintLimits {
    uint64_t max_fields = 128;
    uint64_t max_field_depth = 1;
    uint64_t max_visits = 4096;
    uint64_t max_child_slots = 65536;
    uint64_t max_depth = 64;
    uint64_t max_segments = 4096;
    uint64_t max_bytes = 64 * 1024 * 1024;
    uint64_t max_field_name_bytes = 64 * 1024;
};

/** Owning metadata result, independent of source lifetime. */
struct SegmentHintPlan {
    SegmentHintStatus status;
    std::vector<SegmentHintRange> ranges;
};

/**
 * A reference to one or more (possibly remote, possibly glob) paths.
 *
 * Creating a DataSource opens the first matched path to read the schema. All
 * other IO is deferred until a scan is requested. Multiple scans may be
 * requested from one data source.
 */
class DataSource;

namespace detail {
/** Opens a data source from a C host read descriptor. NULL assembly limits disable logical-read
 * assembly; the descriptor's max_read_bytes, batch, concurrency and in-flight bounds still apply. */
using HostReadSourceOpener = std::function<const vx_data_source *(const vx_session *,
                                                                  const vx_host_read_source *,
                                                                  const vx_host_read_assembly_limits *,
                                                                  vx_error **)>;
/** Validate, wrap callbacks and transfer ownership as DataSource::from_read_source does, opening
 * through `open` (for layered openers such as device-placed CUDA reads). */
DataSource open_host_read_source(const Session &session,
                                 std::shared_ptr<HostReadSource> source,
                                 std::optional<HostReadAssemblyLimits> assembly_limits,
                                 const HostReadSourceOpener &open);
} // namespace detail

class DataSource {
public:
    /** Files must remain immutable while the session may retain their path-keyed footers. */
    static DataSource open(const Session &session, std::initializer_list<std::string_view> paths);
    static DataSource open(const Session &session, std::span<const std::string> paths);
    static DataSource open(const Session &session, std::span<std::string_view> paths);

    /**
     * Create a DataSource from an in-memory Vortex file. Borrows the buffer:
     * caller must keep it alive and unmodified while DataSource, Scans,
     * Partitions, and Arrays obtained from this buffer are alive.
     */
    static DataSource from_buffer(const Session &session, std::span<const std::byte> data);

    /** Owns the reader through dependent scans and active reads, including cancellation.
     * C++ exceptions become scan/open errors. No path-keyed footer cache is used.
     */
    static DataSource from_read_source(const Session &session, std::shared_ptr<HostReadSource> source);
    /** Opt-in borrowed reads, with copy fallback and no segment cache. */
    static DataSource
    from_borrowing_read_source(const Session &session,
                               std::shared_ptr<HostReadSource> source,
                               const FileMetadata &metadata,
                               std::optional<HostReadAssemblyLimits> assembly_limits = std::nullopt);
    /** Assemble logical reads from bounded callbacks; shares a live byte budget across scans.
     * Both limits must be positive, fit allocation capacity, and logical must not exceed live.
     */
    static DataSource from_read_source(const Session &session,
                                       std::shared_ptr<HostReadSource> source,
                                       HostReadAssemblyLimits assembly_limits);

    /** No footer I/O or initial-read segment cache. Caller must validate file identity against
     * metadata before opening. NULL assembly limits disable assembly. */
    static DataSource from_read_source(const Session &session,
                                       std::shared_ptr<HostReadSource> source,
                                       const FileMetadata &metadata,
                                       std::optional<HostReadAssemblyLimits> assembly_limits = std::nullopt);
    /** Copies a retained single-file footer into independent metadata-only storage. */
    FileMetadata file_metadata() const;

    DataSource(const DataSource &other);
    DataSource(DataSource &&) noexcept = default;
    DataSource &operator=(const DataSource &other);
    DataSource &operator=(DataSource &&) noexcept = default;

    Estimate row_count() const;
    /** Footer statistics of the already-open file; absent for multi-file sources. No I/O. */
    std::optional<FileStatistics> file_statistics() const;
    /** Metadata-only exact ranges from the retained owned-reader file; no I/O.
     * Fields are literal top-level names (no dot/wildcard parsing), selecting subtrees.
     * Empty fields may still require struct validity. Rows are half-open. No predicate
     * evaluation or zone-map pruning. Path and buffer constructors return UnsupportedSource.
     * Invalid arguments/metadata throw; refusals can fall back to ordinary demand reads.
     */
    SegmentHintPlan segment_hints(std::span<const std::string_view> fields,
                                  uint64_t row_begin,
                                  uint64_t row_end,
                                  const SegmentHintLimits &limits) const;
    /** Natural layout split boundaries of a single-file source for the named top-level fields
     * (literal names; empty selects all fields): sorted, unique, starting at 0 and ending at the
     * row count ({0} for zero rows). Only boundaries that cut no block a scan of the named
     * fields reads are returned: nested children and struct validity count, unnamed columns do
     * not. Zone maps, dictionary values and list elements/offsets are not row-aligned, so each
     * list block counts as one block. Differently chunked blocks may share only the endpoints.
     * Metadata only. Throws InvalidArgument for sources matching more than one file, unknown
     * field names, and names on a non-struct root.
     */
    std::vector<uint64_t> layout_splits(std::span<const std::string> fields = {}) const;
    DataType dtype() const;
    Scan scan(const ScanOptions &options = {}) const;

private:
    friend struct detail::Access;
    DataSource(const vx_data_source *owned, Session session) : handle_(owned), session_(std::move(session)) {
    }

    struct Deleter {
        void operator()(const vx_data_source *ptr) const noexcept;
    };
    std::unique_ptr<const vx_data_source, Deleter> handle_;
    Session session_;
};
} // namespace vortex
