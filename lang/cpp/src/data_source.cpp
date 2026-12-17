// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "vortex/common.hpp"
#include "vortex/data_source.hpp"
#include "vortex/dtype.hpp"
#include "vortex/error.hpp"

#include <vortex.h>
#include <vortex_host_read_borrow.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vortex {

using detail::Access;
using detail::throw_on_error;
using detail::to_view;

namespace {
void host_callback_error(char *error, size_t capacity, const char *message) noexcept {
    if (error && capacity) {
        const auto length = std::min(std::strlen(message), capacity - 1);
        std::memcpy(error, message, length);
        error[length] = '\0';
    }
}

// Release callbacks have no status/error output in the C ABI.
void host_release_error(const char *message) noexcept {
    std::fputs("Vortex host release callback failed: ", stderr);
    std::fputs(message, stderr);
    std::fputc('\n', stderr);
}

bool is_utf8(std::string_view value) {
    for (size_t i = 0; i < value.size();) {
        const auto first = static_cast<unsigned char>(value[i++]);
        if (first < 0x80) {
            continue;
        }
        const size_t trailing = first >= 0xc2 && first <= 0xdf   ? 1
                                : first >= 0xe0 && first <= 0xef ? 2
                                : first >= 0xf0 && first <= 0xf4 ? 3
                                                                 : 0;
        if (trailing == 0 || trailing > value.size() - i) {
            return false;
        }
        const auto second = static_cast<unsigned char>(value[i]);
        // Exclude overlong encodings, surrogates, and code points above U+10FFFF.
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90)) {
            return false;
        }
        for (size_t n = 0; n < trailing; ++n) {
            if ((static_cast<unsigned char>(value[i++]) & 0xc0) != 0x80) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

std::string local_file_path(std::string_view input) {
    const std::string path(input);
    const auto has_control = [](std::string_view value) {
        return std::any_of(value.begin(), value.end(), [](unsigned char c) { return c < 0x20 || c == 0x7f; });
    };
    if (!is_utf8(path)) {
        throw VortexException("Vortex local file path must be UTF-8", ErrorCode::InvalidArgument);
    }
    if (path.empty() || has_control(path)) {
        throw VortexException("Vortex local file path must be non-empty and contain no ASCII controls",
                              ErrorCode::InvalidArgument);
    }
    if (path.find("://") != std::string::npos) {
        throw VortexException("Vortex accepts local paths only; URLs are not supported",
                              ErrorCode::InvalidArgument);
    }
    if (path.find_first_of("*?[") != std::string::npos) {
        throw VortexException("Vortex local file path must name one file; glob patterns are not supported",
                              ErrorCode::InvalidArgument);
    }

    // The C data source treats paths as object-store globs, where '..' is a literal key component.
    // Canonicalization also resolves relative paths and symlinks with native filesystem semantics.
    std::error_code error;
    auto resolved = std::filesystem::canonical(path, error);
    if (error) {
        throw VortexException("Cannot resolve Vortex local file path '" + path + "': " + error.message(),
                              ErrorCode::Io);
    }
    auto resolved_path = resolved.string();
    if (!is_utf8(resolved_path)) {
        throw VortexException("Resolved Vortex local file path must be UTF-8", ErrorCode::InvalidArgument);
    }
    const auto status = std::filesystem::status(resolved, error);
    if (error || !std::filesystem::is_regular_file(status)) {
        throw VortexException("Vortex local file path is not a regular file: " + path, ErrorCode::Io);
    }
    if (!std::ifstream(resolved, std::ios::binary)) {
        throw VortexException("Cannot read Vortex local file: " + path, ErrorCode::Io);
    }
    const auto filename = resolved.filename().string();
    const auto hash = filename.find('#');
    // object_store::local::is_valid_file_path reserves this suffix for multipart uploads.
    if (hash != std::string::npos && hash + 1 < filename.size() &&
        std::all_of(filename.begin() + hash + 1, filename.end(), [](unsigned char c) {
            return c >= '0' && c <= '9';
        })) {
        throw VortexException("Vortex local filename cannot end in '#<digits>': " + filename,
                              ErrorCode::InvalidArgument);
    }
    // A symlink can hide glob characters in the target's name.
    if (resolved_path.find_first_of("*?[") != std::string::npos ||
        resolved_path.find("://") != std::string::npos || has_control(resolved_path)) {
        throw VortexException("Resolved Vortex local file path contains unsupported characters: " +
                                  resolved_path,
                              ErrorCode::InvalidArgument);
    }
    return resolved_path;
}

FileStatistics::FileStatistics(const FileStatistics &other) {
    // A moved-from wrapper holds no handle; the clone export requires a live one.
    if (other.handle_) {
        handle_.reset(vx_file_statistics_clone(other.handle_.get()));
    }
}

FileStatistics &FileStatistics::operator=(const FileStatistics &other) {
    if (this != &other) {
        handle_.reset(other.handle_ ? vx_file_statistics_clone(other.handle_.get()) : nullptr);
    }
    return *this;
}

void FileStatistics::Deleter::operator()(const vx_file_statistics *ptr) const noexcept {
    vx_file_statistics_free(ptr);
}

static std::optional<Scalar> read_file_statistic(const vx_file_statistics *stats,
                                                 std::size_t field,
                                                 vx_file_stat stat,
                                                 decltype(&vx_file_statistics_get) get) {
    vx_error *error = nullptr;
    auto *value = get(stats, field, stat, &error);
    throw_on_error(error);
    if (!value) {
        return std::nullopt;
    }
    return Access::adopt<Scalar>(value);
}

std::optional<Scalar> FileStatistics::get(std::size_t field, vx_file_stat stat) const {
    return read_file_statistic(handle_.get(), field, stat, vx_file_statistics_get);
}

std::optional<Scalar> FileStatistics::get_bound(std::size_t field, vx_file_stat stat) const {
    return read_file_statistic(handle_.get(), field, stat, vx_file_statistics_get_bound);
}

void DataSource::Deleter::operator()(const vx_data_source *ptr) const noexcept {
    vx_data_source_free(ptr);
}

DataSource::DataSource(const DataSource &other)
    : handle_(vx_data_source_clone(other.handle_.get())), session_(other.session_) {
}

DataSource &DataSource::operator=(const DataSource &other) {
    if (this != &other) {
        handle_.reset(vx_data_source_clone(other.handle_.get()));
        session_ = other.session_;
    }
    return *this;
}

template <class T>
static DataSource open_paths(const Session &session, std::span<T> paths) {
    std::vector<vx_view> raw;
    raw.reserve(paths.size());
    for (const auto &path : paths) {
        raw.push_back(to_view(path));
    }

    vx_data_source_options options {};
    options.paths = raw.data();
    options.paths_len = raw.size();

    vx_error *error = nullptr;
    const vx_data_source *ds = vx_data_source_new(Access::c_ptr(session), &options, &error);
    throw_on_error(error);
    return Access::adopt<DataSource>(ds, session);
}

DataSource DataSource::open(const Session &session, std::initializer_list<std::string_view> paths) {
    std::span span {paths.begin(), paths.end()};
    return open_paths(session, span);
}

DataSource DataSource::open(const Session &session, std::span<const std::string> paths) {
    return open_paths(session, paths);
}

DataSource DataSource::open(const Session &session, std::span<std::string_view> paths) {
    return open_paths(session, paths);
}

DataSource DataSource::from_buffer(const Session &session, std::span<const std::byte> data) {
    vx_error *error = nullptr;
    const vx_data_source *ds =
        vx_data_source_new_buffer(Access::c_ptr(session), data.data(), data.size(), &error);
    throw_on_error(error);
    return Access::adopt<DataSource>(ds, session);
}

DataSource detail::open_host_read_source(const Session &session,
                                         std::shared_ptr<HostReadSource> source,
                                         std::optional<HostReadAssemblyLimits> assembly_limits,
                                         const HostReadSourceOpener &open) {
    if (assembly_limits &&
        (assembly_limits->max_logical_read_bytes == 0 || assembly_limits->max_live_bytes == 0 ||
         assembly_limits->max_logical_read_bytes > assembly_limits->max_live_bytes ||
         assembly_limits->max_live_bytes >
             static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))) {
        throw VortexException("Invalid host read assembly limits", ErrorCode::InvalidArgument);
    }
    if (!source) {
        throw VortexException("Host read source must be non-null", ErrorCode::InvalidArgument);
    }
    const auto size = source->size();
    const auto limits = source->limits();
    auto owner = std::make_unique<std::shared_ptr<HostReadSource>>(std::move(source));
    vx_host_read_source raw {};
    raw.context = owner.get();
    raw.release = [](void *context) noexcept {
        try {
            delete static_cast<std::shared_ptr<HostReadSource> *>(context);
        } catch (const std::exception &exception) {
            host_release_error(exception.what());
        } catch (...) {
            host_release_error("Unknown host source release exception");
        }
    };
    raw.read_ranges = [](void *context,
                         vx_host_read_range *ranges,
                         size_t count,
                         char *error,
                         size_t capacity) noexcept -> int32_t {
        const auto fail = [error, capacity](const char *message) noexcept {
            host_callback_error(error, capacity, message);
            return int32_t {1};
        };
        try {
            (*static_cast<std::shared_ptr<HostReadSource> *>(context))->read_ranges({ranges, count});
            return 0;
        } catch (const std::exception &exception) {
            return fail(exception.what());
        } catch (...) {
            return fail("Unknown host read callback exception");
        }
    };
    raw.size = size;
    raw.max_batch_ranges = limits.max_batch_ranges;
    raw.max_read_bytes = limits.max_read_bytes;
    raw.max_concurrent_reads = limits.max_concurrent_reads;
    raw.max_inflight_bytes = limits.max_inflight_bytes;
    // A non-null release callback transfers ownership even when opening fails.
    owner.release();
    vx_error *error = nullptr;
    const vx_host_read_assembly_limits raw_assembly {assembly_limits ? assembly_limits->max_logical_read_bytes
                                                                     : 0,
                                                     assembly_limits ? assembly_limits->max_live_bytes : 0};
    const auto *ds = open(Access::c_ptr(session), &raw, assembly_limits ? &raw_assembly : nullptr, &error);
    throw_on_error(error);
    return Access::adopt<DataSource>(ds, session);
}

static const vx_data_source *open_host_data_source(const vx_session *session,
                                                   const vx_host_read_source *source,
                                                   const vx_host_read_assembly_limits *assembly_limits,
                                                   vx_error **error) {
    return assembly_limits
               ? vx_data_source_new_read_source_with_assembly(session, source, assembly_limits, error)
               : vx_data_source_new_read_source(session, source, error);
}

DataSource DataSource::from_read_source(const Session &session, std::shared_ptr<HostReadSource> source) {
    return detail::open_host_read_source(session, std::move(source), std::nullopt, open_host_data_source);
}

DataSource DataSource::from_read_source(const Session &session,
                                        std::shared_ptr<HostReadSource> source,
                                        HostReadAssemblyLimits assembly_limits) {
    return detail::open_host_read_source(session, std::move(source), assembly_limits, open_host_data_source);
}

Estimate DataSource::row_count() const {
    vx_estimate raw {};
    vx_data_source_get_row_count(handle_.get(), &raw);
    return Estimate(raw);
}

void FileMetadata::Deleter::operator()(const vx_file_metadata *ptr) const noexcept {
    vx_file_metadata_free(ptr);
}

FileMetadata FileMetadata::serialized_only() const {
    vx_error *error = nullptr;
    auto *metadata = vx_file_metadata_serialized_only(handle_.get(), &error);
    detail::throw_on_error(error);
    return FileMetadata(metadata);
}

FileMetadata FileMetadata::reparse(const Session &session) const {
    vx_error *error = nullptr;
    auto *metadata = vx_file_metadata_reparse(detail::Access::c_ptr(session), handle_.get(), &error);
    detail::throw_on_error(error);
    return FileMetadata(metadata);
}

FileMetadata DataSource::file_metadata() const {
    vx_error *error = nullptr;
    auto *metadata = vx_data_source_file_metadata(Access::c_ptr(session_), handle_.get(), &error);
    throw_on_error(error);
    return Access::adopt<FileMetadata>(metadata);
}

DataSource DataSource::from_read_source(const Session &session,
                                        std::shared_ptr<HostReadSource> source,
                                        const FileMetadata &metadata,
                                        std::optional<HostReadAssemblyLimits> assembly_limits) {
    return detail::open_host_read_source(session,
                                         std::move(source),
                                         assembly_limits,
                                         [&metadata](const vx_session *raw_session,
                                                     const vx_host_read_source *raw_source,
                                                     const vx_host_read_assembly_limits *limits,
                                                     vx_error **error) {
                                             return vx_data_source_new_read_source_with_metadata(
                                                 raw_session,
                                                 raw_source,
                                                 limits,
                                                 Access::c_ptr(metadata),
                                                 error);
                                         });
}

DataSource DataSource::from_borrowing_read_source(const Session &session,
                                                  std::shared_ptr<HostReadSource> source,
                                                  const FileMetadata &metadata,
                                                  std::optional<HostReadAssemblyLimits> assembly_limits) {
    return detail::open_host_read_source(
        session,
        std::move(source),
        assembly_limits,
        [&metadata](const vx_session *raw_session,
                    const vx_host_read_source *raw_source,
                    const vx_host_read_assembly_limits *limits,
                    vx_error **error) {
            const vx_host_read_borrowing borrowing {
                [](void *context,
                   uint64_t offset,
                   size_t length,
                   size_t alignment,
                   vx_host_borrowed_range *out,
                   char *message,
                   size_t capacity) noexcept -> int32_t {
                    try {
                        auto result = (*static_cast<std::shared_ptr<HostReadSource> *>(context))
                                          ->try_borrow(offset, length, alignment);
                        if (!result) {
                            return 0;
                        }
                        auto token = std::make_unique<std::shared_ptr<void>>(std::move(result->owner));
                        out->data = result->data;
                        out->token = token.release();
                        return 1;
                    } catch (const std::exception &exception) {
                        host_callback_error(message, capacity, exception.what());
                        return -1;
                    } catch (...) {
                        host_callback_error(message, capacity, "Unknown host borrow callback exception");
                        return -1;
                    }
                },
                [](void *, void *token) noexcept {
                    try {
                        delete static_cast<std::shared_ptr<void> *>(token);
                    } catch (const std::exception &exception) {
                        host_release_error(exception.what());
                    } catch (...) {
                        host_release_error("Unknown host borrow release exception");
                    }
                }};
            return vx_data_source_new_read_source_borrowed(raw_session,
                                                           raw_source,
                                                           limits,
                                                           &borrowing,
                                                           Access::c_ptr(metadata),
                                                           error);
        });
}

std::optional<FileStatistics> DataSource::file_statistics() const {
    vx_error *error = nullptr;
    auto *stats = vx_data_source_file_statistics(handle_.get(), &error);
    throw_on_error(error);
    if (!stats) {
        return std::nullopt;
    }
    return Access::adopt<FileStatistics>(stats);
}

std::vector<uint64_t> DataSource::layout_splits(std::span<const std::string> fields) const {
    std::vector<vx_view> views;
    views.reserve(fields.size());
    for (const auto &field : fields) {
        views.push_back(detail::to_view(field));
    }
    vx_error *error = nullptr;
    size_t len = 0;
    vx_data_source_layout_splits(handle_.get(), views.data(), views.size(), nullptr, 0, &len, &error);
    throw_on_error(error);
    std::vector<uint64_t> splits(len);
    size_t written = 0;
    vx_data_source_layout_splits(handle_.get(),
                                 views.data(),
                                 views.size(),
                                 splits.data(),
                                 splits.size(),
                                 &written,
                                 &error);
    throw_on_error(error);
    if (written != len) {
        throw VortexException("Vortex layout splits changed between calls", ErrorCode::Compute);
    }
    return splits;
}

SegmentHintPlan DataSource::segment_hints(std::span<const std::string_view> fields,
                                          uint64_t row_begin,
                                          uint64_t row_end,
                                          const SegmentHintLimits &limits) const {
    // Enforce the input budget before allocating even the borrowed descriptor vector.
    if (row_begin > row_end) {
        throw VortexException("Reversed hint row range", ErrorCode::InvalidArgument);
    }
    if (fields.size() > limits.max_fields) {
        return {SegmentHintStatus::BudgetExceeded, {}};
    }
    uint64_t name_bytes = 0;
    for (const auto field : fields) {
        if (field.size() > UINT64_MAX - name_bytes) {
            throw VortexException("Hint name byte overflow", ErrorCode::InvalidArgument);
        }
        name_bytes += field.size();
    }
    if (name_bytes > limits.max_field_name_bytes) {
        return {SegmentHintStatus::BudgetExceeded, {}};
    }
    std::vector<vx_segment_hint_field> raw_fields;
    raw_fields.reserve(fields.size());
    for (const auto field : fields) {
        raw_fields.push_back({field.data(), field.size()});
    }
    const vx_segment_hint_limits raw_limits {limits.max_fields,
                                             limits.max_field_depth,
                                             limits.max_visits,
                                             limits.max_child_slots,
                                             limits.max_depth,
                                             limits.max_segments,
                                             limits.max_bytes,
                                             limits.max_field_name_bytes};
    vx_error *error = nullptr;
    const auto *raw = vx_data_source_segment_hints(handle_.get(),
                                                   raw_fields.data(),
                                                   raw_fields.size(),
                                                   row_begin,
                                                   row_end,
                                                   &raw_limits,
                                                   &error);
    const std::unique_ptr<const vx_segment_hint_plan, decltype(&vx_segment_hint_plan_free)> plan(
        raw,
        vx_segment_hint_plan_free);
    throw_on_error(error);
    SegmentHintStatus status;
    switch (vx_segment_hint_plan_status(plan.get())) {
    case VX_SEGMENT_HINT_READY:
        status = SegmentHintStatus::Ready;
        break;
    case VX_SEGMENT_HINT_UNSUPPORTED_SOURCE:
        status = SegmentHintStatus::UnsupportedSource;
        break;
    case VX_SEGMENT_HINT_UNSUPPORTED_LAYOUT:
        status = SegmentHintStatus::UnsupportedLayout;
        break;
    case VX_SEGMENT_HINT_BUDGET_EXCEEDED:
        status = SegmentHintStatus::BudgetExceeded;
        break;
    default:
        throw VortexException("Unknown hint status", ErrorCode::InvalidArgument);
    }
    SegmentHintPlan result {status, {}};
    const auto count = vx_segment_hint_plan_len(plan.get());
    const auto *ranges = vx_segment_hint_plan_ranges(plan.get());
    if (count > result.ranges.max_size() || count > limits.max_segments) {
        throw VortexException("Hint result size overflow", ErrorCode::InvalidArgument);
    }
    result.ranges.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        result.ranges.push_back({ranges[i].offset, ranges[i].length, ranges[i].alignment_bytes});
    }
    return result;
}

DataType DataSource::dtype() const {
    return Access::adopt<DataType>(vx_data_source_dtype(handle_.get()));
}

Scan DataSource::scan(const ScanOptions &options) const {
    switch (options.output_batching_policy) {
    case OutputBatchingPolicy::Default:
    case OutputBatchingPolicy::NaturalBoundaries:
        break;
    default:
        throw VortexException("Unknown output batching policy", ErrorCode::InvalidArgument);
    }
    vx_scan_options raw {};
    raw.projection = options.projection.has_value() ? Access::c_ptr(*options.projection) : nullptr;
    raw.filter = options.filter.has_value() ? Access::c_ptr(*options.filter) : nullptr;
    if (options.row_range.has_value()) {
        raw.row_range_begin = options.row_range->begin;
        raw.row_range_end = options.row_range->end;
    }
    if (options.selection.has_value()) {
        raw.selection.idx = options.selection->indices.data();
        raw.selection.idx_len = options.selection->indices.size();
        raw.selection.include = static_cast<vx_scan_selection_include>(options.selection->kind);
    } else {
        raw.selection.include = VX_SELECTION_INCLUDE_ALL;
    }
    raw.limit = options.limit;
    raw.ordered = options.ordered;

    vx_estimate estimate {};
    vx_error *error = nullptr;
    vx_scan *scan =
        options.output_batching_policy == OutputBatchingPolicy::Default
            ? vx_data_source_scan(handle_.get(), &raw, &estimate, &error)
            : vx_data_source_scan_with_output_policy(handle_.get(),
                                                     &raw,
                                                     static_cast<uint32_t>(options.output_batching_policy),
                                                     &estimate,
                                                     &error);
    throw_on_error(error);
    return Access::adopt<Scan>(scan, Estimate(estimate), session_);
}

} // namespace vortex
