// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// The hierarchy uses eight warps, or one warp for a small single tile.
constexpr uint32_t WARP = 32;
constexpr uint32_t WARPS = 8;
constexpr uint32_t FULL_MASK = 0xffffffffu;

__device__ bool vector_tile(const uint32_t *tile, uint64_t remaining, uint32_t words) {
    return remaining >= words && reinterpret_cast<uintptr_t>(tile) % alignof(uint4) == 0;
}

__device__ uint4 load_four(const uint32_t *tile, uint64_t remaining, uint32_t vec, bool vectorized) {
    if (vectorized) {
        return reinterpret_cast<const uint4 *>(tile)[vec];
    }
    const uint32_t i = 4 * vec;
    return make_uint4(i < remaining ? tile[i] : 0,
                      i + 1 < remaining ? tile[i + 1] : 0,
                      i + 2 < remaining ? tile[i + 2] : 0,
                      i + 3 < remaining ? tile[i + 3] : 0);
}

__device__ void store_four(uint32_t *tile, uint64_t remaining, uint32_t vec, bool vectorized, uint4 values) {
    if (vectorized) {
        reinterpret_cast<uint4 *>(tile)[vec] = values;
        return;
    }
    const uint32_t i = 4 * vec;
    if (i < remaining) {
        tile[i] = values.x;
    }
    if (i + 1 < remaining) {
        tile[i + 1] = values.y;
    }
    if (i + 2 < remaining) {
        tile[i + 2] = values.z;
    }
    if (i + 3 < remaining) {
        tile[i + 3] = values.w;
    }
}

template <uint32_t Width>
__device__ uint32_t warp_inclusive(uint32_t value) {
    const uint32_t lane = threadIdx.x % Width;
#pragma unroll
    for (uint32_t step = 1; step < Width; step *= 2) {
        const uint32_t earlier = __shfl_up_sync(FULL_MASK, value, step, Width);
        if (lane >= step) {
            value += earlier;
        }
    }
    return value;
}

__device__ uint32_t warp_sum(uint32_t value) {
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

template <uint32_t Warps = WARPS, bool ReducePrior = false>
__device__ void scan_tile(const uint32_t *input, uint32_t *output, uint64_t remaining, uint32_t carry) {
    static_assert(!ReducePrior || Warps == WARP, "one prior per lane of warp zero");
    __shared__ uint32_t warp_totals[Warps];
    __shared__ uint32_t warp_bases[Warps];
    __shared__ uint32_t warp_priors[Warps];
    const uint4 v = load_four(input, remaining, threadIdx.x, vector_tile(input, remaining, 4 * blockDim.x));
    const uint32_t xy = v.x + v.y;
    const uint32_t xyz = xy + v.z;
    const uint32_t sum = xyz + v.w;
    const uint32_t inclusive = warp_inclusive<WARP>(sum);

    if (blockDim.x > WARP) {
        const uint32_t warp = threadIdx.x / WARP;
        const uint32_t lane = threadIdx.x % WARP;
        if constexpr (ReducePrior) {
            const uint32_t prior = warp_sum(carry);
            if (lane == 0) {
                warp_priors[warp] = prior;
            }
            carry = 0;
        }
        if (lane == WARP - 1) {
            warp_totals[warp] = inclusive;
        }
        __syncthreads();
        if (warp == 0) {
            const uint32_t total = lane < Warps ? warp_totals[lane] : 0;
            uint32_t prefix = warp_inclusive<Warps>(total) - total;
            if constexpr (ReducePrior) {
                const uint32_t prior = warp_sum(warp_priors[lane]);
                prefix += __shfl_sync(FULL_MASK, prior, 0);
            }
            if (lane < Warps) {
                warp_bases[lane] = prefix;
            }
        }
        __syncthreads();
        carry += warp_bases[warp];
    }

    const uint32_t base = carry + inclusive - sum;
    store_four(output,
               remaining,
               threadIdx.x,
               vector_tile(output, remaining, 4 * blockDim.x),
               make_uint4(base, base + v.x, base + xy, base + xyz));
}

// Each of the two sweep warps owns 24 consecutive stripes of 32 uint4s.
constexpr uint32_t SWEEP_THREADS = 2 * WARP;
constexpr uint32_t STRIPES = 24;
constexpr uint32_t SWEEP_WORDS = SWEEP_THREADS * STRIPES * 4;
constexpr uint32_t EMPTY = 0, AGGREGATE = 1, INCLUSIVE = 2;
using Descriptor = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
static_assert(alignof(uint64_t) >= Descriptor::required_alignment);

__device__ void publish(uint64_t *slot, uint32_t tag, uint32_t payload) {
    Descriptor(*slot).store((uint64_t {tag} << 32) | payload, cuda::memory_order_release);
}

// A predecessor is necessarily a full tile. Fold the lanes' partials into the final look-back
// warp reduction rather than reducing and broadcasting every helped aggregate separately.
__device__ uint32_t help_partial(const uint32_t *tile, uint32_t lane) {
    uint32_t sum = 0;
    if (reinterpret_cast<uintptr_t>(tile) % alignof(uint4) == 0) {
        for (uint32_t i = lane; i < SWEEP_WORDS / 4; i += WARP) {
            const uint4 v = reinterpret_cast<const uint4 *>(tile)[i];
            sum += v.x + v.y + v.z + v.w;
        }
    } else {
        for (uint32_t i = lane; i < SWEEP_WORDS; i += WARP) {
            sum += tile[i];
        }
    }
    return sum;
}

// Lane 0 looks at the immediate predecessor, lane 1 at the one before it, etc. Consume
// AGGREGATEs up to the nearest INCLUSIVE anchor or EMPTY hole. If a hole stays EMPTY, sum
// its immutable input and move on; static tile assignment needs no block scheduling guarantee.
__device__ uint32_t look_back(const uint32_t *input, uint64_t *slots, uint32_t end, uint32_t lane) {
    uint32_t partial = 0;
    while (end != 0) {
        const uint32_t count = min(end, WARP);
        uint64_t word = 0;
        if (lane < count) {
            word = Descriptor(slots[end - 1 - lane]).load(cuda::memory_order_acquire);
        }
        const uint32_t stops = __ballot_sync(FULL_MASK, lane < count && (word >> 32) != AGGREGATE);
        if (stops == 0) {
            partial += static_cast<uint32_t>(word);
            end -= count;
            continue;
        }

        const uint32_t stop = __ffs(stops) - 1;
        if (lane == stop) {
            // Fixed probe budget, including when a predecessor has not started yet.
#pragma unroll
            for (int retry = 0; retry < 2 && word == 0; ++retry) {
                word = Descriptor(slots[end - 1 - lane]).load(cuda::memory_order_acquire);
            }
        }
        if (lane <= stop) {
            partial += static_cast<uint32_t>(word);
        }
        const uint32_t tag = __shfl_sync(FULL_MASK, static_cast<uint32_t>(word >> 32), stop);
        if (tag == INCLUSIVE) {
            break;
        }
        end -= stop + 1;
        if (tag == EMPTY) {
            partial += help_partial(input + uint64_t {end} * SWEEP_WORDS, lane);
        }
    }
    return __shfl_sync(FULL_MASK, warp_sum(partial), 0);
}

template <bool ForceHelp>
__device__ void sweep_tiles(const uint32_t *input, uint32_t *output, uint64_t len, uint64_t *slots) {
    __shared__ uint32_t second_warp_total;
    __shared__ uint32_t warp_bases[2];
    const uint32_t tile = blockIdx.x;
    const uint64_t start = uint64_t {tile} * SWEEP_WORDS;
    const uint64_t remaining = len - start;
    const uint32_t lane = threadIdx.x % WARP;
    const uint32_t warp = threadIdx.x / WARP;
    const bool vector_in = vector_tile(input + start, remaining, SWEEP_WORDS);
    uint4 local[STRIPES];
    uint32_t lane_total = 0;
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint32_t vec = (warp * STRIPES + stripe) * WARP + lane;
        const uint4 v = load_four(input + start, remaining, vec, vector_in);
        const uint32_t xy = v.x + v.y;
        const uint32_t xyz = xy + v.z;
        const uint32_t sum = xyz + v.w;
        local[stripe] = make_uint4(v.x, xy, xyz, sum);
        lane_total += sum;
    }
    const uint32_t warp_total = warp_sum(lane_total);
    if (threadIdx.x == WARP) {
        second_warp_total = warp_total;
    }
    __syncthreads();
    uint32_t aggregate = 0;
    if (threadIdx.x == 0) {
        aggregate = warp_total + second_warp_total;
        // Publish before the stripe scans so successors can use the aggregate during that work.
        // Forced help leaves the first tile of each group EMPTY and only the last INCLUSIVE.
        if (tile != 0 && (!ForceHelp || tile % 64 != 0)) {
            publish(slots + tile, AGGREGATE, aggregate);
        }
    }

    uint32_t stripe_base = 0;
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint4 prefixes = local[stripe];
        const uint32_t inclusive = warp_inclusive<WARP>(prefixes.w);
        const uint32_t base = stripe_base + inclusive - prefixes.w;
        local[stripe] = make_uint4(base, base + prefixes.x, base + prefixes.y, base + prefixes.z);
        stripe_base += __shfl_sync(FULL_MASK, inclusive, WARP - 1);
    }
    if (warp == 0) {
        const uint32_t carry = look_back(input, slots, tile, lane);
        if (lane == 0) {
            if (!ForceHelp || tile % 64 == 63) {
                publish(slots + tile, INCLUSIVE, carry + aggregate);
            }
            warp_bases[0] = carry;
            warp_bases[1] = carry + warp_total;
        }
    }
    __syncthreads();
    const uint32_t base = warp_bases[warp];
    const bool vector_out = vector_tile(output + start, remaining, SWEEP_WORDS);
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint32_t vec = (warp * STRIPES + stripe) * WARP + lane;
        const uint4 v = local[stripe];
        store_four(output + start,
                   remaining,
                   vec,
                   vector_out,
                   make_uint4(base + v.x, base + v.y, base + v.z, base + v.w));
    }
}

} // namespace

// Input, intermediate totals and output carry i32 bit patterns. All sums wrap modulo 2^32.
extern "C" __global__ void scan_single(const uint32_t *input, uint32_t *output, uint64_t len) {
    scan_tile(input, output, len, 0);
}

// Each CTA owns 4,096 outputs. For a bounded input, rereading earlier tiles from cache
// costs less than initializing and communicating tile descriptors in a second launch.
extern "C" __global__ __launch_bounds__(WARP * WARP) void
scan_medium(const uint32_t *input, uint32_t *output, uint64_t len) {
    constexpr uint32_t threads = WARP * WARP;
    const uint32_t start = blockIdx.x * (threads * 4);
    uint32_t prior = 0;
    if (reinterpret_cast<uintptr_t>(input) % alignof(uint4) == 0) {
#pragma unroll 8
        for (uint32_t i = threadIdx.x; i < start / 4; i += threads) {
            const uint4 v = reinterpret_cast<const uint4 *>(input)[i];
            prior += v.x + v.y + v.z + v.w;
        }
    } else {
#pragma unroll 8
        for (uint32_t i = threadIdx.x; i < start; i += threads) {
            prior += input[i];
        }
    }
    scan_tile<WARP, true>(input + start, output + start, len - start, prior);
}

extern "C" __global__ void scan_reduce(const uint32_t *input, uint32_t *totals, uint64_t len) {
    __shared__ uint32_t warp_totals[WARPS];
    const uint64_t start = uint64_t {blockIdx.x} * (WARPS * WARP * 4);
    const uint4 v = load_four(input + start,
                              len - start,
                              threadIdx.x,
                              vector_tile(input + start, len - start, 4 * blockDim.x));
    const uint32_t sum = warp_sum(v.x + v.y + v.z + v.w);
    const uint32_t lane = threadIdx.x % WARP;
    const uint32_t warp = threadIdx.x / WARP;
    if (lane == 0) {
        warp_totals[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t total = warp_sum(lane < WARPS ? warp_totals[lane] : 0);
        if (lane == 0) {
            totals[blockIdx.x] = total;
        }
    }
}

extern "C" __global__ void
scan_seeded(const uint32_t *input, uint32_t *output, uint64_t len, const uint32_t *prefixes) {
    const uint64_t start = uint64_t {blockIdx.x} * (WARPS * WARP * 4);
    scan_tile(input + start, output + start, len - start, prefixes[blockIdx.x]);
}

extern "C" __global__ void scan_init(uint64_t *slots, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        slots[i] = 0;
    }
}

extern "C" __global__ __launch_bounds__(SWEEP_THREADS) void scan_sweep(const uint32_t *input,
                                                                       uint32_t *output,
                                                                       uint64_t len,
                                                                       uint64_t *slots) {
    sweep_tiles<false>(input, output, len, slots);
}

extern "C" __global__ __launch_bounds__(SWEEP_THREADS) void scan_sweep_help(const uint32_t *input,
                                                                            uint32_t *output,
                                                                            uint64_t len,
                                                                            uint64_t *slots) {
    sweep_tiles<true>(input, output, len, slots);
}
