// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t WARP = 32;
constexpr uint32_t FULL_MASK = 0xffffffffu;
constexpr uint32_t TOKENS_PER_BATCH = 128;
constexpr uint32_t BATCHES_PER_TILE = 16;
constexpr uint32_t TILE_THREADS = BATCHES_PER_TILE * WARP;
constexpr uint32_t SCAN_THREADS = 256;
constexpr uint32_t SCAN_WARPS = SCAN_THREADS / WARP;

template <uint32_t Width, typename T>
__device__ inline T warp_inclusive(T value) {
    const uint32_t lane = threadIdx.x % Width;
#pragma unroll
    for (uint32_t step = 1; step < Width; step *= 2) {
        const T prior = __shfl_up_sync(FULL_MASK, value, step, Width);
        if (lane >= step) {
            value += prior;
        }
    }
    return value;
}

__device__ inline uint32_t batch_sum(uint32_t value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(FULL_MASK, value);
#else
#pragma unroll
    for (uint32_t step = WARP / 2; step > 0; step /= 2) {
        value += __shfl_down_sync(FULL_MASK, value, step);
    }
    return value; // Only lane zero consumes the result.
#endif
}

template <typename CodeT>
__device__ inline void tile_offsets(const CodeT *__restrict codes,
                                    const uint8_t *__restrict lens,
                                    uint32_t dict_size,
                                    uint64_t num_tokens,
                                    uint64_t *__restrict offsets,
                                    uint32_t *__restrict status,
                                    uint64_t *__restrict tile_totals) {
    const uint32_t warp = threadIdx.x / WARP;
    const uint32_t lane = threadIdx.x % WARP;
    const uint64_t first_batch = uint64_t {blockIdx.x} * BATCHES_PER_TILE;
    const uint64_t start = (first_batch + warp) * TOKENS_PER_BATCH;

    // Even an entire tile of maximum u8 lengths fits in u32.
    uint32_t bytes = 0;
#pragma unroll
    for (uint32_t stripe = 0; stripe < TOKENS_PER_BATCH; stripe += WARP) {
        const uint64_t i = start + stripe + lane;
        if (i < num_tokens) {
            const uint32_t code = codes[i];
            if (code < dict_size) {
                bytes += lens[code];
            } else {
                atomicMax(status, 1u);
            }
        }
    }
    const uint32_t sum = batch_sum(bytes);
    __shared__ uint32_t batch_bytes[BATCHES_PER_TILE];
    if (lane == 0) {
        batch_bytes[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t size = lane < BATCHES_PER_TILE ? batch_bytes[lane] : 0;
        const uint32_t inclusive = warp_inclusive<BATCHES_PER_TILE>(size);
        const uint64_t num_batches = num_tokens / TOKENS_PER_BATCH + (num_tokens % TOKENS_PER_BATCH != 0);
        const uint64_t batch = first_batch + lane;
        if (lane < BATCHES_PER_TILE && batch < num_batches) {
            offsets[batch] = inclusive - size;
        }
        // Missing batches contributed zero, so the last tile lane always has the local total.
        if (lane == BATCHES_PER_TILE - 1) {
            if (gridDim.x > 1) {
                tile_totals[blockIdx.x] = inclusive;
            }
            if (blockIdx.x == gridDim.x - 1) {
                offsets[num_batches] = inclusive;
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(TILE_THREADS) void onpair_offsets_u8(const uint8_t *codes,
                                                                             const uint8_t *lens,
                                                                             uint32_t dict_size,
                                                                             uint64_t num_tokens,
                                                                             uint64_t *offsets,
                                                                             uint32_t *status,
                                                                             uint64_t *tile_totals) {
    tile_offsets(codes, lens, dict_size, num_tokens, offsets, status, tile_totals);
}

extern "C" __global__ __launch_bounds__(TILE_THREADS) void onpair_offsets_u16(const uint16_t *codes,
                                                                              const uint8_t *lens,
                                                                              uint32_t dict_size,
                                                                              uint64_t num_tokens,
                                                                              uint64_t *offsets,
                                                                              uint32_t *status,
                                                                              uint64_t *tile_totals) {
    tile_offsets(codes, lens, dict_size, num_tokens, offsets, status, tile_totals);
}

// Scan each group in place. At non-root levels its sum seeds the next (disjoint) level.
extern "C" __global__
__launch_bounds__(SCAN_THREADS) void onpair_offsets_scan(uint64_t *values, uint64_t *parent, uint32_t len) {
    const uint64_t elem = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    const uint32_t warp = threadIdx.x / WARP;
    const uint32_t lane = threadIdx.x % WARP;
    const uint64_t value = elem < len ? values[elem] : 0;
    const uint64_t inclusive = warp_inclusive<WARP>(value);

    __shared__ uint64_t warp_sums[SCAN_WARPS];
    if (lane == WARP - 1) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        const uint64_t sum = lane < SCAN_WARPS ? warp_sums[lane] : 0;
        const uint64_t prefix = warp_inclusive<SCAN_WARPS>(sum);
        if (lane < SCAN_WARPS) {
            warp_sums[lane] = prefix - sum;
        }
        if (lane == SCAN_WARPS - 1 && gridDim.x > 1) {
            parent[blockIdx.x] = prefix;
        }
    }
    __syncthreads();
    if (elem < len) {
        values[elem] = warp_sums[warp] + (inclusive - value);
    }
}

extern "C" __global__ __launch_bounds__(SCAN_THREADS) void onpair_offsets_add(uint64_t *values,
                                                                              const uint64_t *parents,
                                                                              uint32_t len) {
    const uint64_t elem = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    if (elem < len) {
        values[elem] += parents[elem / SCAN_THREADS];
    }
}

extern "C" __global__ __launch_bounds__(SCAN_THREADS) void onpair_offsets_fixup(uint64_t *offsets,
                                                                                const uint64_t *tile_prefix,
                                                                                uint64_t num_batches) {
    const uint64_t batch = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    if (batch < num_batches) {
        const uint64_t prefix = tile_prefix[batch / BATCHES_PER_TILE];
        offsets[batch] += prefix;
        if (batch + 1 == num_batches) {
            offsets[num_batches] += prefix;
        }
    }
}
