// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "config.cuh"

/// Neighbouring threads write neighbouring rows, so the stores coalesce.
template <typename ValueT>
__device__ void sparse_fill(ValueT *const output, ValueT fill, uint64_t len) {
    const uint64_t block_start = static_cast<uint64_t>(blockIdx.x) * blockDim.x * ELEMENTS_PER_THREAD;
    const uint64_t block_stop =
        ::min(block_start + static_cast<uint64_t>(blockDim.x) * ELEMENTS_PER_THREAD, len);
    for (uint64_t row = block_start + threadIdx.x; row < block_stop; row += blockDim.x) {
        output[row] = fill;
    }
}

/// Writes each patch value to its row, skipping patches outside `[offset, offset + len)`. With a
/// `validity` bitmap, a patch whose validity differs from the fill's flips its row's bit; patches
/// can share a word, so the flip is atomic. Without `values_validity`, all patches share one
/// validity, which differs from the fill's whenever a bitmap is written.
template <typename ValueT, typename IndexT>
__device__ void sparse_scatter(ValueT *const output,
                               const ValueT *const values,
                               const IndexT *const indices,
                               uint64_t num_patches,
                               uint64_t offset,
                               uint64_t len,
                               uint32_t *const validity,
                               const uint8_t *const values_validity,
                               uint64_t values_validity_offset,
                               uint8_t fill_valid) {
    const uint64_t worker = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stop = stop_elem(worker, num_patches);
    for (uint64_t patch = start_elem(worker, num_patches); patch < stop; patch++) {
        const uint64_t index = static_cast<uint64_t>(indices[patch]);
        if (index < offset || index - offset >= len) {
            continue;
        }
        const uint64_t row = index - offset;
        output[row] = values[patch];
        if (validity == nullptr) {
            continue;
        }
        const uint64_t validity_bit = values_validity_offset + patch;
        const bool valid = values_validity == nullptr
                               ? !fill_valid
                               : ((values_validity[validity_bit / 8] >> (validity_bit % 8)) & 1);
        if (valid && !fill_valid) {
            atomicOr(&validity[row / 32], 1u << (row % 32));
        } else if (!valid && fill_valid) {
            atomicAnd(&validity[row / 32], ~(1u << (row % 32)));
        }
    }
}

#define GENERATE_FILL_KERNEL(ValueT, suffix)                                                                 \
    extern "C" __global__ void sparse_fill_##suffix(ValueT *const output, ValueT fill, uint64_t len) {       \
        sparse_fill(output, fill, len);                                                                      \
    }

#define GENERATE_SCATTER_KERNEL(ValueT, value_suffix, IndexT, index_suffix)                                  \
    extern "C" __global__ void sparse_scatter_##value_suffix##_##index_suffix(                               \
        ValueT *const output,                                                                                \
        const ValueT *const values,                                                                          \
        const IndexT *const indices,                                                                         \
        uint64_t num_patches,                                                                                \
        uint64_t offset,                                                                                     \
        uint64_t len,                                                                                        \
        uint32_t *const validity,                                                                            \
        const uint8_t *const values_validity,                                                                \
        uint64_t values_validity_offset,                                                                     \
        uint8_t fill_valid) {                                                                                \
        sparse_scatter(output,                                                                               \
                       values,                                                                               \
                       indices,                                                                              \
                       num_patches,                                                                          \
                       offset,                                                                               \
                       len,                                                                                  \
                       validity,                                                                             \
                       values_validity,                                                                      \
                       values_validity_offset,                                                               \
                       fill_valid);                                                                          \
    }

#define GENERATE_SCATTER_KERNELS(ValueT, value_suffix)                                                       \
    GENERATE_SCATTER_KERNEL(ValueT, value_suffix, uint8_t, u8)                                               \
    GENERATE_SCATTER_KERNEL(ValueT, value_suffix, uint16_t, u16)                                             \
    GENERATE_SCATTER_KERNEL(ValueT, value_suffix, uint32_t, u32)                                             \
    GENERATE_SCATTER_KERNEL(ValueT, value_suffix, uint64_t, u64)

GENERATE_FILL_KERNEL(uint8_t, u8)
GENERATE_FILL_KERNEL(uint16_t, u16)
GENERATE_FILL_KERNEL(uint32_t, u32)
GENERATE_FILL_KERNEL(uint64_t, u64)

GENERATE_SCATTER_KERNELS(uint8_t, u8)
GENERATE_SCATTER_KERNELS(uint16_t, u16)
GENERATE_SCATTER_KERNELS(uint32_t, u32)
GENERATE_SCATTER_KERNELS(uint64_t, u64)
