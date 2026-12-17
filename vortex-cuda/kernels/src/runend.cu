// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Expand run-end encoded values and validity bits into a contiguous output slice.
// The slice offset maps output rows back to positions in the original run sequence.

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "config.cuh"
#include "narrow.cuh"
#include "types.cuh"
#include "upper_bound.cuh"

constexpr uint32_t MAX_CACHED_RUNS = 512;

/// Writes the decoded value for each row in the output slice.
///
/// Each block finds the runs covering its first and last rows. If there are fewer than
/// `MAX_CACHED_RUNS`, it caches their ends and values in shared memory. Each thread visits rows
/// in increasing order, so its cursor only moves forward through the cached runs. For larger
/// run ranges, threads use binary search in global memory instead.
template <typename V>
struct RunEndStore {
    V *output;
    __device__ void operator()(uint64_t row, V value) const {
        output[row] = value;
    }
    __device__ void invalid() const {
    }
};

template <typename V>
struct RunEndCarrierStore {
    uint8_t *output;
    uint32_t width;
    bool source_signed;
    bool target_signed;
    const uint8_t *validity;
    uint64_t bit_offset;
    bool all_invalid;
    uint32_t *error;

    __device__ void operator()(uint64_t row, V value) const {
        store_carrier(value,
                      output,
                      row,
                      width,
                      source_signed,
                      target_signed,
                      validity,
                      bit_offset,
                      all_invalid,
                      error);
    }
    __device__ void invalid() const {
        atomicOr(error, 1u);
    }
};

template <typename ValueT, typename EndsT, typename Store>
__device__ void runend_decode_kernel(const EndsT *const __restrict ends,
                                     uint64_t num_runs,
                                     const ValueT *const __restrict values,
                                     uint64_t offset,
                                     uint64_t output_len,
                                     Store store) {
    __shared__ EndsT shared_ends[MAX_CACHED_RUNS];
    __shared__ ValueT shared_values[MAX_CACHED_RUNS];
    __shared__ uint64_t block_first_run;
    __shared__ uint32_t block_num_runs;

    const uint32_t elements_per_block = blockDim.x * ELEMENTS_PER_THREAD;
    const uint64_t block_start = static_cast<uint64_t>(blockIdx.x) * elements_per_block;
    const uint64_t block_end = min(block_start + elements_per_block, output_len);

    if (block_start >= output_len) {
        return;
    }

    // Thread 0 finds the run range for this block.
    if (threadIdx.x == 0) {
        uint64_t first_pos = block_start + offset;
        uint64_t last_pos = (block_end - 1) + offset;

        uint64_t first_run = upper_bound(ends, num_runs, first_pos);
        uint64_t last_run = upper_bound(ends, num_runs, last_pos);

        if (last_run >= num_runs) {
            store.invalid();
            last_run = num_runs == 0 ? 0 : num_runs - 1;
        }
        block_first_run = first_run;
        block_num_runs = first_run >= num_runs
                             ? 0
                             : static_cast<uint32_t>(
                                   min(last_run - first_run + 1, static_cast<uint64_t>(MAX_CACHED_RUNS)));
    }
    __syncthreads();

    // Cooperatively load ends and values into shared memory.
    if (block_num_runs < MAX_CACHED_RUNS) {
        for (uint32_t i = threadIdx.x; i < block_num_runs; i += blockDim.x) {
            shared_ends[i] = ends[block_first_run + i];
            shared_values[i] = values[block_first_run + i];
        }
    }
    __syncthreads();

    if (block_num_runs < MAX_CACHED_RUNS) {
        uint32_t current_run = 0;
        for (uint64_t idx = block_start + threadIdx.x; idx < block_end; idx += blockDim.x) {
            uint64_t pos = idx + offset;

            // Scan forward to find the run containing this position
            while (current_run < block_num_runs && static_cast<uint64_t>(shared_ends[current_run]) <= pos) {
                current_run++;
            }

            store(idx,
                  block_num_runs == 0
                      ? ValueT {}
                      : shared_values[current_run < block_num_runs ? current_run : block_num_runs - 1]);
        }
    } else {
        // Fallback for blocks with very short runs. Search the full `num_runs`
        // array. `block_num_runs` is clamped to `MAX_CACHED_RUNS`.
        for (uint64_t idx = block_start + threadIdx.x; idx < block_end; idx += blockDim.x) {
            uint64_t pos = idx + offset;
            uint64_t run_idx = upper_bound(ends, num_runs, pos);
            if (run_idx >= num_runs) {
                run_idx = num_runs - 1;
            }
            store(idx, values[run_idx]);
        }
    }
}

// Expands run-end encoded validity bits into a packed output bitmap.
//
// Mirrors `runend_decode_kernel`, but each thread owns one complete output byte so that
// threads never race on bits within the same byte. Runs are located with a global binary
// search per element rather than the shared-memory cache: validity expansion runs once per
// array and is not the decode hot path.
template <typename EndsT>
__device__ void runend_bool_kernel(const EndsT *const __restrict ends,
                                   uint64_t num_runs,
                                   const uint8_t *const __restrict values,
                                   uint64_t values_bit_offset,
                                   uint64_t offset,
                                   uint64_t output_len,
                                   uint8_t *const __restrict output) {
    const uint64_t output_bytes = (output_len + 7) / 8;
    const uint32_t elements_per_block = blockDim.x * ELEMENTS_PER_THREAD;
    const uint64_t block_start = static_cast<uint64_t>(blockIdx.x) * elements_per_block;
    const uint64_t block_end = min(block_start + elements_per_block, output_bytes);

    for (uint64_t byte_idx = block_start + threadIdx.x; byte_idx < block_end; byte_idx += blockDim.x) {
        const uint64_t row_start = byte_idx * 8;
        uint8_t packed = 0;
#pragma unroll
        for (uint32_t bit = 0; bit < 8; ++bit) {
            const uint64_t row = row_start + bit;
            if (row < output_len) {
                uint64_t run_idx = upper_bound(ends, num_runs, row + offset);
                if (run_idx >= num_runs) {
                    run_idx = num_runs - 1;
                }
                const uint64_t value_idx = values_bit_offset + run_idx;
                const uint8_t value = (values[value_idx / 8] >> (value_idx % 8)) & 1;
                packed |= static_cast<uint8_t>(value << bit);
            }
        }
        output[byte_idx] = packed;
    }
}

#define GENERATE_RUNEND_KERNEL(value_suffix, ValueType, ends_suffix, EndsType)                               \
    extern "C" __global__ void runend_##value_suffix##_##ends_suffix(                                        \
        const EndsType *const __restrict ends,                                                               \
        uint64_t num_runs,                                                                                   \
        const ValueType *const __restrict values,                                                            \
        uint64_t offset,                                                                                     \
        uint64_t output_len,                                                                                 \
        ValueType *const __restrict output) {                                                                \
        runend_decode_kernel<ValueType, EndsType>(ends,                                                      \
                                                  num_runs,                                                  \
                                                  values,                                                    \
                                                  offset,                                                    \
                                                  output_len,                                                \
                                                  RunEndStore<ValueType> {output});                          \
    }

#define GENERATE_RUNEND_KERNELS_FOR_VALUE(value_suffix, ValueType)                                           \
    GENERATE_RUNEND_KERNEL(value_suffix, ValueType, u8, uint8_t)                                             \
    GENERATE_RUNEND_KERNEL(value_suffix, ValueType, u16, uint16_t)                                           \
    GENERATE_RUNEND_KERNEL(value_suffix, ValueType, u32, uint32_t)                                           \
    GENERATE_RUNEND_KERNEL(value_suffix, ValueType, u64, uint64_t)

GENERATE_RUNEND_KERNELS_FOR_VALUE(u8, uint8_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(i8, int8_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(u16, uint16_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(i16, int16_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(u32, uint32_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(i32, int32_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(u64, uint64_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(i64, int64_t)
GENERATE_RUNEND_KERNELS_FOR_VALUE(f16, __half)
GENERATE_RUNEND_KERNELS_FOR_VALUE(f32, float)
GENERATE_RUNEND_KERNELS_FOR_VALUE(f64, double)

#define GENERATE_RUNEND_BOOL_KERNEL(ends_suffix, EndsType)                                                   \
    extern "C" __global__ void runend_bool_##ends_suffix(const EndsType *const __restrict ends,              \
                                                         uint64_t num_runs,                                  \
                                                         const uint8_t *const __restrict values,             \
                                                         uint64_t values_bit_offset,                         \
                                                         uint64_t offset,                                    \
                                                         uint64_t output_len,                                \
                                                         uint8_t *const __restrict output) {                 \
        runend_bool_kernel<EndsType>(ends, num_runs, values, values_bit_offset, offset, output_len, output); \
    }

// Validity bitmaps use a different physical layout and launch unit, but dispatch over the
// same run-end index types.
GENERATE_RUNEND_BOOL_KERNEL(u8, uint8_t)
GENERATE_RUNEND_BOOL_KERNEL(u16, uint16_t)
GENERATE_RUNEND_BOOL_KERNEL(u32, uint32_t)
GENERATE_RUNEND_BOOL_KERNEL(u64, uint64_t)

#define GENERATE_RUNEND_CARRIER(value_suffix, ValueType, ends_suffix, EndsType)                              \
    extern "C" __global__ void runend_carrier_##value_suffix##_##ends_suffix(const EndsType *ends,           \
                                                                             uint64_t num_runs,              \
                                                                             const ValueType *values,        \
                                                                             uint64_t offset,                \
                                                                             uint64_t output_len,            \
                                                                             uint8_t *output,                \
                                                                             uint32_t width,                 \
                                                                             bool source_signed,             \
                                                                             bool target_signed,             \
                                                                             const uint8_t *validity,        \
                                                                             uint64_t bit_offset,            \
                                                                             bool all_invalid,               \
                                                                             uint32_t *error) {              \
        runend_decode_kernel<ValueType, EndsType>(ends,                                                      \
                                                  num_runs,                                                  \
                                                  values,                                                    \
                                                  offset,                                                    \
                                                  output_len,                                                \
                                                  RunEndCarrierStore<ValueType> {output,                     \
                                                                                 width,                      \
                                                                                 source_signed,              \
                                                                                 target_signed,              \
                                                                                 validity,                   \
                                                                                 bit_offset,                 \
                                                                                 all_invalid,                \
                                                                                 error});                    \
    }

#define GENERATE_RUNEND_CARRIER_ENDS(suffix, ValueType)                                                      \
    GENERATE_RUNEND_CARRIER(suffix, ValueType, u8, uint8_t)                                                  \
    GENERATE_RUNEND_CARRIER(suffix, ValueType, u16, uint16_t)                                                \
    GENERATE_RUNEND_CARRIER(suffix, ValueType, u32, uint32_t)                                                \
    GENERATE_RUNEND_CARRIER(suffix, ValueType, u64, uint64_t)

GENERATE_RUNEND_CARRIER_ENDS(u8, uint8_t)
GENERATE_RUNEND_CARRIER_ENDS(u16, uint16_t)
GENERATE_RUNEND_CARRIER_ENDS(u32, uint32_t)
GENERATE_RUNEND_CARRIER_ENDS(u64, uint64_t)
