// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include <cuda_runtime.h>
#include <stdint.h>

namespace packed_select {

constexpr unsigned kWarp = 32;
constexpr unsigned kThreads = 256;
constexpr unsigned kWarps = kThreads / kWarp;
constexpr unsigned kTile = kThreads * 32;     // One packed word per thread.
constexpr unsigned kBoundedTile = kWarp * 32; // One packed word per lane of the counting warp.
constexpr unsigned kFull = 0xffffffffu;

// By-value kernel argument; matches PackedMask in select/native.rs.
struct Mask {
    const uint8_t *data; // Whole groups of 32 leading bits already skipped.
    uint64_t bytes;
    unsigned shift;
    unsigned padding;

    __device__ uint32_t load(uint64_t i) const {
        if (i >= bytes) {
            return 0;
        }
        const uint8_t *p = data + i;
        const uint64_t avail = bytes - i;
        if (avail >= 4 && (reinterpret_cast<uintptr_t>(p) & 3) == 0) {
            return *reinterpret_cast<const uint32_t *>(p);
        }
        uint32_t v = p[0];
        if (avail >= 2) {
            v |= uint32_t {p[1]} << 8;
        }
        if (avail >= 3) {
            v |= uint32_t {p[2]} << 16;
        }
        if (avail >= 4) {
            v |= uint32_t {p[3]} << 24;
        }
        return v;
    }

    __device__ uint32_t word(uint64_t row, uint64_t n) const {
        if (row >= n) {
            return 0;
        }
        const uint64_t i = row / 8;
        uint32_t v = load(i);
        if (shift != 0) {
            v = (v >> shift) | (load(i + 4) << (32 - shift));
        }
        const uint64_t left = n - row;
        return left >= 32 ? v : v & ((1u << left) - 1);
    }
};
static_assert(sizeof(Mask) == 24);

template <unsigned Lanes, typename T>
__device__ T warp_scan(T v) {
    const unsigned lane = threadIdx.x % kWarp;
#pragma unroll
    for (unsigned d = 1; d < Lanes; d *= 2) {
        const T prev = __shfl_up_sync(kFull, v, d);
        if (lane >= d) {
            v += prev;
        }
    }
    return v;
}

// Inclusive block scan. All warps scan the same eight subtotals, so there is only one
// CTA barrier and the final carry stays in a register.
template <typename T>
__device__ T block_scan(T v, T *warp_totals) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned warp = threadIdx.x / kWarp;
    const T local = warp_scan<kWarp>(v);
    if (lane == kWarp - 1) {
        warp_totals[warp] = local;
    }
    __syncthreads();
    const T totals = warp_scan<kWarps>(lane < kWarps ? warp_totals[lane] : T {0});
    const T carry = __shfl_sync(kFull, totals, (warp + kWarp - 1) % kWarp);
    return warp == 0 ? local : carry + local;
}

__device__ unsigned warp_sum(unsigned v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(kFull, v);
#else
    return __shfl_sync(kFull, warp_scan<kWarp>(v), kWarp - 1);
#endif
}

__device__ uint64_t tile_base(const uint64_t *level) {
    uint64_t base = 0;
    unsigned i = blockIdx.x;
    for (unsigned len = gridDim.x; len > 1; len = (len + kThreads - 1) / kThreads) {
        base += level[i];
        level += len;
        i /= kThreads;
    }
    return base;
}

struct alignas(16) Pair128 {
    uint4 lo, hi;
};
static_assert(sizeof(Pair128) == 32);

template <typename Record>
__device__ void scatter(Mask mask,
                        uint64_t n,
                        const Record *__restrict__ input,
                        Record *__restrict__ output,
                        const uint64_t *levels) {
    __shared__ unsigned totals[kWarps];
    __shared__ uint64_t base;
    const unsigned t = threadIdx.x;
    const unsigned lane = t % kWarp;
    const uint64_t first = uint64_t {blockIdx.x} * kTile;
    if (t == 0) {
        base = tile_base(levels); // Published by the barrier in block_scan; zero for a single tile.
    }
    const uint32_t bits = mask.word(first + t * 32, n);
    const unsigned count = __popc(bits);
    const unsigned end = block_scan(count, totals);
    const unsigned before = end - count;
    const uint64_t warp_row = first + (t - lane) * 32;
    if (__all_sync(kFull, bits == kFull)) {
        const uint64_t dst = base + __shfl_sync(kFull, before, 0);
        for (unsigned j = lane; j < kWarp * 32; j += kWarp) {
            output[dst + j] = input[warp_row + j];
        }
        return;
    }

    // Broadcast each nonempty word to a warp: lanes read adjacent source records and the set
    // lanes write a contiguous interval in source order.
    unsigned words = __ballot_sync(kFull, bits != 0);
    const uint32_t bit = 1u << lane;
    while (words != 0) {
        const unsigned w = __ffs(words) - 1;
        const uint32_t keep = __shfl_sync(kFull, bits, w);
        const unsigned word_base = __shfl_sync(kFull, before, w);
        if (keep & bit) {
            const unsigned rank = __popc(keep & (bit - 1));
            output[base + word_base + rank] = input[warp_row + w * 32 + lane];
        }
        words &= words - 1;
    }
}

extern "C" __global__ void packed_select_count(Mask mask, uint64_t n, uint64_t *counts) {
    __shared__ unsigned totals[kWarps];
    const unsigned t = threadIdx.x;
    const uint64_t row = uint64_t {blockIdx.x} * kTile + t * 32;
    const unsigned sum = warp_sum(__popc(mask.word(row, n)));
    if (t % kWarp == 0) {
        totals[t / kWarp] = sum;
    }
    __syncthreads();
    if (t < kWarp) {
        const unsigned total = warp_sum(t < kWarps ? totals[t] : 0u);
        if (t == 0) {
            counts[blockIdx.x] = total;
        }
    }
}

extern "C" __global__ void packed_select_bounded_count(Mask mask, uint64_t n, uint64_t *counts) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned tile = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const uint64_t first = uint64_t {tile} * kBoundedTile;
    if (first < n) {
        const unsigned total = warp_sum(__popc(mask.word(first + lane * 32, n)));
        if (lane == 0) {
            counts[tile] = total;
        }
    }
}

extern "C" __global__ void packed_select_bounded_scatter_4(Mask mask,
                                                           uint64_t n,
                                                           const uint32_t *__restrict__ input,
                                                           uint32_t *__restrict__ output,
                                                           const uint64_t *__restrict__ counts) {
    __shared__ uint64_t warp_sums[kWarps], base;
    __shared__ uint32_t bits[kWarp], prefix[kWarp];
    const unsigned t = threadIdx.x;
    const unsigned lane = t % kWarp;
    const unsigned warp = t / kWarp;
    const uint64_t first = uint64_t {blockIdx.x} * kBoundedTile;

    // Counts are immutable, so no scatter block has to wait on another block's progress.
    uint64_t sum = 0;
    for (unsigned i = t; i < blockIdx.x; i += kThreads) {
        sum += counts[i];
    }
#pragma unroll
    for (unsigned d = kWarp / 2; d != 0; d /= 2) {
        sum += __shfl_down_sync(kFull, sum, d);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const uint64_t total = warp_scan<kWarps>(lane < kWarps ? warp_sums[lane] : uint64_t {0});
        if (lane == kWarps - 1) {
            base = total;
        }
        const uint32_t word = mask.word(first + lane * 32, n);
        const unsigned count = __popc(word);
        bits[lane] = word;
        prefix[lane] = warp_scan<kWarp>(count) - count;
    }
    __syncthreads();
    constexpr unsigned words_per_warp = kWarp / kWarps;
    const uint32_t bit = 1u << lane;
#pragma unroll
    for (unsigned j = 0; j < words_per_warp; ++j) {
        const unsigned w = warp * words_per_warp + j;
        const uint32_t word = bits[w];
        if (word & bit) {
            output[base + prefix[w] + __popc(word & (bit - 1))] = input[first + w * 32 + lane];
        }
    }
}

// Replace counts by exclusive prefixes within each group. Each non-root group contributes
// a count to the next level, stored immediately after this one.
extern "C" __global__ void packed_select_scan(uint64_t *levels, uint64_t start, unsigned len) {
    __shared__ uint64_t totals[kWarps];
    uint64_t *level = levels + start;
    const unsigned i = blockIdx.x * kThreads + threadIdx.x;
    const uint64_t count = i < len ? level[i] : 0;
    const uint64_t end = block_scan(count, totals);
    if (i < len) {
        level[i] = end - count;
    }
    if (gridDim.x > 1 && threadIdx.x == kThreads - 1) {
        level[len + blockIdx.x] = end;
    }
}

#define PACKED_SELECT_SCATTER(WIDTH, RECORD)                                                                 \
    extern "C" __global__ void packed_select_scatter_##WIDTH(Mask mask,                                      \
                                                             uint64_t n,                                     \
                                                             const RECORD *input,                            \
                                                             RECORD *output,                                 \
                                                             const uint64_t *levels) {                       \
        scatter(mask, n, input, output, levels);                                                             \
    }

PACKED_SELECT_SCATTER(1, uint8_t)
PACKED_SELECT_SCATTER(2, uint16_t)
PACKED_SELECT_SCATTER(4, uint32_t)
PACKED_SELECT_SCATTER(8, uint64_t)
PACKED_SELECT_SCATTER(16, uint4)
PACKED_SELECT_SCATTER(32, Pair128)
#undef PACKED_SELECT_SCATTER

} // namespace packed_select
