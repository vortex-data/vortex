// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "patches.cuh"

// Scatter the replacement values of a `Patched` array over its decoded base, in place.
//
// Each block handles one 1024-row patch chunk of the unsliced array. The patches of chunk `c` are
// `[chunk_offsets[c], chunk_offsets[c + 1])`, the last chunk ending at `num_patches`, and each
// holds a position local to its chunk. `out` starts at the array's slice offset, so the row of a
// patch is `c * 1024 + index - chunk_shift`, where `chunk_shift` is the slice offset modulo 1024.
//
// Patch positions are validated lazily on the CPU, so the kernel drops any patch that would land
// outside `out` instead of trusting them.
template <typename T>
__device__ void patched_scatter(T *__restrict out,
                                const uint16_t *__restrict indices,
                                const T *__restrict values,
                                const void *__restrict chunk_offsets,
                                ChunkOffsetType chunk_offset_type,
                                uint32_t n_chunks,
                                uint32_t num_patches,
                                uint32_t chunk_shift,
                                uint64_t array_len) {
    const uint32_t chunk = blockIdx.x;
    if (chunk >= n_chunks) {
        return;
    }

    const uint32_t start = min(load_chunk_offset(chunk_offsets, chunk_offset_type, chunk), num_patches);
    const uint32_t end =
        chunk + 1 < n_chunks
            ? min(load_chunk_offset(chunk_offsets, chunk_offset_type, chunk + 1), num_patches)
            : num_patches;
    const uint64_t chunk_base = static_cast<uint64_t>(chunk) * FL_CHUNK;

    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const uint64_t aligned_row = chunk_base + indices[i];
        if (aligned_row >= chunk_shift && aligned_row - chunk_shift < array_len) {
            out[aligned_row - chunk_shift] = values[i];
        }
    }
}

// Replacement copies values bit for bit, so one kernel per byte width covers every native type.
#define GENERATE_PATCHED_KERNEL(suffix, T)                                                                   \
    extern "C" __global__ void patched_##suffix(T *__restrict out,                                           \
                                                const uint16_t *__restrict indices,                          \
                                                const T *__restrict values,                                  \
                                                const void *__restrict chunk_offsets,                        \
                                                ChunkOffsetType chunk_offset_type,                           \
                                                uint32_t n_chunks,                                           \
                                                uint32_t num_patches,                                        \
                                                uint32_t chunk_shift,                                        \
                                                uint64_t array_len) {                                        \
        patched_scatter<T>(out,                                                                              \
                           indices,                                                                          \
                           values,                                                                           \
                           chunk_offsets,                                                                    \
                           chunk_offset_type,                                                                \
                           n_chunks,                                                                         \
                           num_patches,                                                                      \
                           chunk_shift,                                                                      \
                           array_len);                                                                       \
    }

GENERATE_PATCHED_KERNEL(u8, uint8_t)
GENERATE_PATCHED_KERNEL(u16, uint16_t)
GENERATE_PATCHED_KERNEL(u32, uint32_t)
GENERATE_PATCHED_KERNEL(u64, uint64_t)
