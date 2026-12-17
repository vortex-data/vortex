// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Converts binary views into a contiguous Arrow values buffer on the GPU.
//
// The kernels validate view references and emit row lengths for the scan, then gather the
// payload bytes using the resulting offsets.

#include "config.cuh"

#include <limits.h>
#include <stdint.h>

namespace {

constexpr uint32_t MAX_INLINED_SIZE = 12;

struct BinaryView {
    uint32_t size;
    uint8_t inline_data[MAX_INLINED_SIZE];
};

struct BinaryViewRef {
    uint32_t size;
    uint8_t prefix[4];
    uint32_t buffer_index;
    uint32_t offset;
};

// Return whether a row is valid in a little-endian Arrow/Vortex bitmap, treating a missing (null)
// validity bitmap as all-valid.
__device__ bool is_valid(const uint8_t *const validity, uint64_t idx) {
    return validity == nullptr || ((validity[idx / 8] >> (idx % 8)) & 1);
}

// Initialize scan input from BinaryView sizes. Null rows contribute zero bytes so the gather kernel
// never needs to read their view payload.
//
// Threads stride by blockDim within the block's element range so warp accesses to views and scan
// stay coalesced.
__device__ void init_scan_device(const BinaryView *const __restrict views,
                                 const uint8_t *const __restrict validity,
                                 const uint64_t *const __restrict data_buffer_lens,
                                 int32_t *const __restrict scan,
                                 uint32_t *const status,
                                 uint64_t data_buffer_count,
                                 uint64_t len) {
    const uint64_t scan_len = len + 1;
    const uint64_t elements_per_block = blockDim.x * ELEMENTS_PER_THREAD;
    const uint64_t block_start = blockIdx.x * elements_per_block;
    const uint64_t block_stop = min(block_start + elements_per_block, scan_len);

    for (uint64_t idx = block_start + threadIdx.x; idx < block_stop; idx += blockDim.x) {
        if (idx >= len || !is_valid(validity, idx)) {
            scan[idx] = 0;
            continue;
        }

        const BinaryView view = views[idx];
        const uint32_t size = view.size;
        if (size > static_cast<uint32_t>(INT32_MAX)) {
            scan[idx] = 0;
            atomicMax(status, 2u);
            continue;
        }

        if (size > MAX_INLINED_SIZE) {
            const BinaryViewRef *const view_ref = reinterpret_cast<const BinaryViewRef *>(&view);
            const uint64_t buffer_index = static_cast<uint64_t>(view_ref->buffer_index);
            const uint64_t offset = static_cast<uint64_t>(view_ref->offset);
            // Both addends are u32 widened to u64, so the end position cannot wrap.
            const uint64_t end = offset + static_cast<uint64_t>(size);
            if (buffer_index >= data_buffer_count || end > data_buffer_lens[buffer_index]) {
                scan[idx] = 0;
                atomicMax(status, 1u);
                continue;
            }
        }

        scan[idx] = static_cast<int32_t>(size);
    }
}

__device__ uint64_t upper_bound_offsets(const int32_t *const offsets, uint64_t len, uint64_t value) {
    uint64_t first = 0;
    while (len > 0) {
        const uint64_t half = len / 2;
        const uint64_t mid = first + half;
        if (static_cast<uint64_t>(offsets[mid]) <= value) {
            first = mid + 1;
            len -= half + 1;
        } else {
            len = half;
        }
    }
    return first;
}

// Resolve the payload pointer for one view, pointing inline views at their global view bytes.
__device__ const uint8_t *
input_ptr(const BinaryView *const views, uint64_t row, const uint64_t *const data_buffer_ptrs) {
    const BinaryView *const view = views + row;
    if (view->size <= MAX_INLINED_SIZE) {
        return view->inline_data;
    }

    const BinaryViewRef *const view_ref = reinterpret_cast<const BinaryViewRef *>(view);
    return reinterpret_cast<const uint8_t *>(data_buffer_ptrs[view_ref->buffer_index]) + view_ref->offset;
}

// Copy BinaryView payload bytes into one contiguous Arrow Binary values buffer.
//
// Each thread owns a contiguous ELEMENTS_PER_THREAD output byte range, so the row lookup runs once
// per range and then advances sequentially. Byte stores from such strided ranges waste almost the
// whole memory transaction, so threads stage 16 output bytes in registers and write them with one
// vector store. Full chunks start at a multiple of ELEMENTS_PER_THREAD, keeping the stores aligned.
__device__ void gather_device(const BinaryView *const __restrict views,
                              const uint64_t *const __restrict data_buffer_ptrs,
                              const int32_t *const __restrict offsets,
                              uint8_t *const __restrict output,
                              uint64_t len,
                              uint64_t total_bytes) {
    const uint64_t worker = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t start = start_elem(worker, total_bytes);
    const uint64_t stop = stop_elem(worker, total_bytes);
    if (start == stop) {
        return;
    }

    uint64_t row = upper_bound_offsets(offsets, len + 1, start) - 1;
    uint64_t row_start = static_cast<uint64_t>(offsets[row]);
    uint64_t row_end = static_cast<uint64_t>(offsets[row + 1]);
    const uint8_t *input = input_ptr(views, row, data_buffer_ptrs);

    const auto next_byte = [&](uint64_t byte_idx) -> uint8_t {
        while (byte_idx >= row_end) {
            row++;
            row_start = static_cast<uint64_t>(offsets[row]);
            row_end = static_cast<uint64_t>(offsets[row + 1]);
            input = input_ptr(views, row, data_buffer_ptrs);
        }
        return input[byte_idx - row_start];
    };

    uint64_t byte_idx = start;
    for (; byte_idx + 16 <= stop; byte_idx += 16) {
        while (byte_idx >= row_end) {
            row++;
            row_start = static_cast<uint64_t>(offsets[row]);
            row_end = static_cast<uint64_t>(offsets[row + 1]);
            input = input_ptr(views, row, data_buffer_ptrs);
        }

        // Fast path: the group sits inside one row and the source allows word loads.
        const uint8_t *const src = input + (byte_idx - row_start);
        if (byte_idx + 16 <= row_end && (reinterpret_cast<uintptr_t>(src) & 3) == 0) {
            const uint32_t *const src_words = reinterpret_cast<const uint32_t *>(src);
            *reinterpret_cast<uint4 *>(output + byte_idx) =
                make_uint4(src_words[0], src_words[1], src_words[2], src_words[3]);
            continue;
        }

        uint32_t words[4];
#pragma unroll
        for (uint32_t word = 0; word < 4; word++) {
            uint32_t value = 0;
#pragma unroll
            for (uint32_t byte = 0; byte < 4; byte++) {
                const uint64_t lane = byte_idx + word * 4 + byte;
                value |= static_cast<uint32_t>(next_byte(lane)) << (byte * 8);
            }
            words[word] = value;
        }
        *reinterpret_cast<uint4 *>(output + byte_idx) = make_uint4(words[0], words[1], words[2], words[3]);
    }

    for (; byte_idx < stop; byte_idx++) {
        output[byte_idx] = next_byte(byte_idx);
    }
}

} // namespace

// Fill the scan input with per-row binary lengths plus a final zero sentinel. A null validity
// pointer marks an all-valid array.
extern "C" __global__ void arrow_binary_init_scan(const BinaryView *const views,
                                                  const uint8_t *const validity,
                                                  const uint64_t *const data_buffer_lens,
                                                  int32_t *const scan,
                                                  uint32_t *const status,
                                                  uint64_t data_buffer_count,
                                                  uint64_t len) {
    init_scan_device(views, validity, data_buffer_lens, scan, status, data_buffer_count, len);
}

// Gather inline and referenced BinaryView payloads into Arrow Binary's contiguous values buffer.
extern "C" __global__ void arrow_binary_gather(const BinaryView *const views,
                                               const uint64_t *const data_buffer_ptrs,
                                               const int32_t *const offsets,
                                               uint8_t *const output,
                                               uint64_t len,
                                               uint64_t total_bytes) {
    gather_device(views, data_buffer_ptrs, offsets, output, len, total_bytes);
}

// Dictionary export keeps the codes indirection in both stages, avoiding an expanded view array.
template <typename Code>
__device__ void dict_binary_init(const Code *codes,
                                 const BinaryView *views,
                                 const uint8_t *codes_validity,
                                 const uint8_t *values_validity,
                                 uint32_t *validity,
                                 const uint64_t *lens,
                                 int32_t *scan,
                                 uint32_t *status,
                                 uint64_t buffer_count,
                                 uint64_t values_len,
                                 uint64_t len) {
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * blockDim.x * ELEMENTS_PER_THREAD;
    const uint64_t stop = min(begin + blockDim.x * ELEMENTS_PER_THREAD, len + 1);
    for (uint64_t row = begin + threadIdx.x; row < stop; row += blockDim.x) {
        scan[row] = 0;
        if (row == len || !is_valid(codes_validity, row)) {
            continue;
        }
        const uint64_t code = static_cast<uint64_t>(codes[row]);
        if (code >= values_len) {
            atomicMax(status, 1u);
            continue;
        }
        if (!is_valid(values_validity, code)) {
            continue;
        }
        const BinaryView view = views[code];
        if (view.size > static_cast<uint32_t>(INT32_MAX)) {
            atomicMax(status, 2u);
            continue;
        }
        if (view.size > MAX_INLINED_SIZE) {
            const auto *ref = reinterpret_cast<const BinaryViewRef *>(&view);
            if (ref->buffer_index >= buffer_count ||
                static_cast<uint64_t>(ref->offset) + view.size > lens[ref->buffer_index]) {
                atomicMax(status, 1u);
                continue;
            }
        }
        scan[row] = static_cast<int32_t>(view.size);
        if (validity != nullptr) {
            // The output bitmap is zeroed and padded to whole words. Empty strings remain valid.
            atomicOr(validity + row / 32, 1u << (row % 32));
        }
    }
}

template <typename Code>
__device__ void dict_binary_fixed(const Code *codes,
                                  const uint8_t *entries,
                                  const uint8_t *codes_validity,
                                  uint32_t *validity,
                                  int32_t *offsets,
                                  uint8_t *output,
                                  uint32_t *status,
                                  uint64_t values_len,
                                  uint64_t width,
                                  uint64_t len,
                                  uint32_t rows_per_thread) {
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * blockDim.x * rows_per_thread;
    const uint64_t stop = min(begin + blockDim.x * rows_per_thread, len + 1);
    for (uint64_t row = begin + threadIdx.x; row < stop; row += blockDim.x) {
        // Host sizing proves every product fits i32, including the final sentinel.
        const uint64_t start = row * width;
        offsets[row] = static_cast<int32_t>(start);
        if (row == len) {
            continue;
        }
        bool valid = is_valid(codes_validity, row);
        uint64_t code = 0;
        if (valid) {
            code = static_cast<uint64_t>(codes[row]);
            if (code >= values_len) {
                atomicOr(status, 1u);
                valid = false;
            } else {
                valid = entries[code * (width + 1)] != 0;
            }
        }
        if (valid && validity != nullptr) {
            atomicOr(validity + row / 32, 1u << (row % 32));
        }
        // Null rows may own bytes in Arrow. Initialize them without reading their arbitrary
        // code, and never dereference an invalid dictionary index, even before validation.
        for (uint64_t byte = 0; byte < width; ++byte) {
            output[start + byte] = valid ? entries[code * (width + 1) + 1 + byte] : 0;
        }
    }
}

template <typename Code>
__device__ void dict_binary_small_init(const Code *codes,
                                       const uint8_t *entries,
                                       const uint8_t *codes_validity,
                                       uint32_t *validity,
                                       int32_t *lengths,
                                       uint8_t *,
                                       uint32_t *status,
                                       uint64_t values_len,
                                       uint64_t,
                                       uint64_t len,
                                       uint32_t rows_per_thread) {
    const auto *dict_offsets = reinterpret_cast<const int32_t *>(entries);
    const uint8_t *dict_validity = entries + (values_len + 1) * sizeof(int32_t);
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * blockDim.x * rows_per_thread;
    const uint64_t stop = min(begin + blockDim.x * rows_per_thread, len + 1);
    for (uint64_t row = begin + threadIdx.x; row < stop; row += blockDim.x) {
        lengths[row] = 0;
        if (row == len || !is_valid(codes_validity, row)) {
            continue;
        }
        const uint64_t code = static_cast<uint64_t>(codes[row]);
        if (code >= values_len) {
            atomicOr(status, 1u);
            continue;
        }
        if (dict_validity[code] == 0) {
            continue;
        }
        lengths[row] = dict_offsets[code + 1] - dict_offsets[code];
        if (validity != nullptr) {
            atomicOr(validity + row / 32, 1u << (row % 32));
        }
    }
}

template <typename Code>
__device__ void dict_binary_small_gather(const Code *codes,
                                         const uint8_t *entries,
                                         const int32_t *offsets,
                                         uint8_t *output,
                                         uint64_t values_len,
                                         uint64_t len,
                                         uint32_t rows_per_thread) {
    const auto *dict_offsets = reinterpret_cast<const int32_t *>(entries);
    const uint8_t *chars = entries + (values_len + 1) * sizeof(int32_t) + values_len;
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * blockDim.x * rows_per_thread;
    const uint64_t stop = min(begin + blockDim.x * rows_per_thread, len);
    for (uint64_t row = begin + threadIdx.x; row < stop; row += blockDim.x) {
        const int32_t start = offsets[row], end = offsets[row + 1];
        if (start == end) {
            continue;
        }
        // A nonzero validated dictionary length proves this code is valid. The host bounded
        // the dictionary offsets and the entire output capacity before submitting the scan.
        const uint64_t code = static_cast<uint64_t>(codes[row]);
        for (int32_t byte = 0; byte < end - start; ++byte) {
            output[start + byte] = chars[dict_offsets[code] + byte];
        }
    }
}

template <typename Code>
__device__ void dict_binary_gather(const Code *codes,
                                   const BinaryView *views,
                                   const uint64_t *ptrs,
                                   const int32_t *offsets,
                                   uint8_t *output,
                                   uint64_t len,
                                   uint32_t rows_per_thread) {
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * blockDim.x * rows_per_thread;
    const uint64_t stop = min(begin + blockDim.x * rows_per_thread, len);
    for (uint64_t row = begin + threadIdx.x; row < stop; row += blockDim.x) {
        const int32_t start = offsets[row], end = offsets[row + 1];
        if (start == end) {
            continue; // Null/empty rows never dereference codes or values.
        }
        const uint8_t *input = input_ptr(views, static_cast<uint64_t>(codes[row]), ptrs);
        for (int32_t byte = 0; byte < end - start; ++byte) {
            output[start + byte] = input[byte];
        }
    }
}

#define DICT_BINARY_KERNELS(suffix, Code)                                                                    \
    extern "C" __global__ void arrow_binary_dict_small_init_##suffix(const Code *codes,                      \
                                                                     const uint8_t *entries,                 \
                                                                     const uint8_t *codes_validity,          \
                                                                     uint32_t *validity,                     \
                                                                     int32_t *lengths,                       \
                                                                     uint8_t *output,                        \
                                                                     uint32_t *status,                       \
                                                                     uint64_t values_len,                    \
                                                                     uint64_t width,                         \
                                                                     uint64_t len,                           \
                                                                     uint32_t rows_per_thread) {             \
        dict_binary_small_init(codes,                                                                        \
                               entries,                                                                      \
                               codes_validity,                                                               \
                               validity,                                                                     \
                               lengths,                                                                      \
                               output,                                                                       \
                               status,                                                                       \
                               values_len,                                                                   \
                               width,                                                                        \
                               len,                                                                          \
                               rows_per_thread);                                                             \
    }                                                                                                        \
    extern "C" __global__ void arrow_binary_dict_small_gather_##suffix(const Code *codes,                    \
                                                                       const uint8_t *entries,               \
                                                                       const int32_t *offsets,               \
                                                                       uint8_t *output,                      \
                                                                       uint64_t values_len,                  \
                                                                       uint64_t len,                         \
                                                                       uint32_t rows_per_thread) {           \
        dict_binary_small_gather(codes, entries, offsets, output, values_len, len, rows_per_thread);         \
    }                                                                                                        \
    extern "C" __global__ void arrow_binary_dict_fixed_##suffix(const Code *codes,                           \
                                                                const uint8_t *entries,                      \
                                                                const uint8_t *codes_validity,               \
                                                                uint32_t *validity,                          \
                                                                int32_t *offsets,                            \
                                                                uint8_t *output,                             \
                                                                uint32_t *status,                            \
                                                                uint64_t values_len,                         \
                                                                uint64_t width,                              \
                                                                uint64_t len,                                \
                                                                uint32_t rows_per_thread) {                  \
        dict_binary_fixed(codes,                                                                             \
                          entries,                                                                           \
                          codes_validity,                                                                    \
                          validity,                                                                          \
                          offsets,                                                                           \
                          output,                                                                            \
                          status,                                                                            \
                          values_len,                                                                        \
                          width,                                                                             \
                          len,                                                                               \
                          rows_per_thread);                                                                  \
    }                                                                                                        \
    extern "C" __global__ void arrow_binary_dict_init_##suffix(const Code *codes,                            \
                                                               const BinaryView *views,                      \
                                                               const uint8_t *codes_validity,                \
                                                               const uint8_t *values_validity,               \
                                                               uint32_t *validity,                           \
                                                               const uint64_t *lens,                         \
                                                               int32_t *scan,                                \
                                                               uint32_t *status,                             \
                                                               uint64_t buffer_count,                        \
                                                               uint64_t values_len,                          \
                                                               uint64_t len) {                               \
        dict_binary_init(codes,                                                                              \
                         views,                                                                              \
                         codes_validity,                                                                     \
                         values_validity,                                                                    \
                         validity,                                                                           \
                         lens,                                                                               \
                         scan,                                                                               \
                         status,                                                                             \
                         buffer_count,                                                                       \
                         values_len,                                                                         \
                         len);                                                                               \
    }                                                                                                        \
    extern "C" __global__ void arrow_binary_dict_gather_##suffix(const Code *codes,                          \
                                                                 const BinaryView *views,                    \
                                                                 const uint64_t *ptrs,                       \
                                                                 const int32_t *offsets,                     \
                                                                 uint8_t *output,                            \
                                                                 uint64_t len,                               \
                                                                 uint32_t rows_per_thread) {                 \
        dict_binary_gather(codes, views, ptrs, offsets, output, len, rows_per_thread);                       \
    }

DICT_BINARY_KERNELS(u8, uint8_t)
DICT_BINARY_KERNELS(u16, uint16_t)
DICT_BINARY_KERNELS(u32, uint32_t)
DICT_BINARY_KERNELS(u64, uint64_t)
DICT_BINARY_KERNELS(i8, int8_t)
DICT_BINARY_KERNELS(i16, int16_t)
DICT_BINARY_KERNELS(i32, int32_t)
DICT_BINARY_KERNELS(i64, int64_t)
