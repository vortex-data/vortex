// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bit_unpack.cuh"
#include "patches.cuh"
#include "encoded_numeric.cuh"
#include <type_traits>

// Decode into block-local shared memory only. Patches replace encoded-domain values
// before FoR reconstruction, exactly as in the ordinary bit-unpack producer.
template <typename T, typename U>
__device__ void unpack(const U *input, U *values, uint32_t width, U reference, GPUPatches patches) {
    const uint32_t threads = blockDim.x;
    const U *chunk = input + uint64_t(blockIdx.x) * FL_LANES<U> * width;
    bit_unpack_block(chunk, values, reference, width);
    __syncthreads();
    PatchesCursor<U> cursor(patches, blockIdx.x, threadIdx.x, threads);
    auto patch = cursor.next();
    while (patch.index != FL_CHUNK) {
        values[patch.index] = patch.value + reference;
        patch = cursor.next();
    }
    __syncthreads();
}
#define BP(T, U, name)                                                                                       \
    extern "C" __global__ void encoded_bp_compare_##name(const U *input,                                     \
                                                         uint8_t *out,                                       \
                                                         uint64_t len,                                       \
                                                         uint64_t offset,                                    \
                                                         uint32_t width,                                     \
                                                         U reference,                                        \
                                                         GPUPatches patches,                                 \
                                                         uint64_t threshold,                                 \
                                                         uint32_t fold,                                      \
                                                         uint32_t op) {                                      \
        __shared__ U values[FL_CHUNK];                                                                       \
        unpack<T>(input, values, width, U(0), patches);                                                      \
        const U minimum = std::is_signed<T>::value ? U(U(1) << (sizeof(U) * 8 - 1)) : U(0);                  \
        const U origin = U(minimum - reference);                                                             \
        for (uint32_t j = threadIdx.x; j < FL_CHUNK; j += blockDim.x) {                                      \
            uint64_t i = uint64_t(blockIdx.x) * FL_CHUNK + j;                                                \
            if (i >= offset && i - offset < len)                                                             \
                out[i - offset] = fold ? uint8_t(fold == 2)                                                  \
                                       : compare_number(uint64_t(U(values[j] - origin)), threshold, 0, op);  \
        }                                                                                                    \
    }                                                                                                        \
    extern "C" __global__ void encoded_bp_select_##name(const U *input,                                      \
                                                        T *out,                                              \
                                                        const int64_t *rank,                                 \
                                                        uint64_t len,                                        \
                                                        uint64_t offset,                                     \
                                                        uint32_t width,                                      \
                                                        U reference,                                         \
                                                        GPUPatches patches) {                                \
        __shared__ U values[FL_CHUNK];                                                                       \
        bool live = false;                                                                                   \
        for (uint32_t j = threadIdx.x; j < FL_CHUNK; j += blockDim.x) {                                      \
            uint64_t i = uint64_t(blockIdx.x) * FL_CHUNK + j;                                                \
            live |= i >= offset && i - offset < len && rank[i - offset] >= 0;                                \
        }                                                                                                    \
        if (!__syncthreads_or(live))                                                                         \
            return;                                                                                          \
        unpack<T>(input, values, width, reference, patches);                                                 \
        for (uint32_t j = threadIdx.x; j < FL_CHUNK; j += blockDim.x) {                                      \
            uint64_t i = uint64_t(blockIdx.x) * FL_CHUNK + j;                                                \
            if (i >= offset && i - offset < len && rank[i - offset] >= 0)                                    \
                out[rank[i - offset]] = static_cast<T>(values[j]);                                           \
        }                                                                                                    \
    }
BP(int8_t, uint8_t, i8)
BP(int16_t, uint16_t, i16)
BP(int32_t, uint32_t, i32)
BP(int64_t, uint64_t, i64)
BP(uint8_t, uint8_t, u8)
BP(uint16_t, uint16_t, u16)
BP(uint32_t, uint32_t, u32)
BP(uint64_t, uint64_t, u64)
