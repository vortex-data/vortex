// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// CUDA kernels for computing exclusive prefix sums of 32-bit words.
//
// The Rust launcher selects by input length: one block for a small scan, independent blocks
// that reread a bounded prefix for medium inputs, and descriptor lookback for larger inputs.
// The tile-totals and seeded kernels also support a recursive scan of multi-tile inputs.

#include "uint4_tile.cuh"

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// The hierarchy uses eight warps, or one warp for a small single tile.
constexpr uint32_t WARP = 32;
constexpr uint32_t WARPS = 8;
constexpr uint32_t FULL_MASK = 0xffffffffu;

/// Returns each lane's inclusive sum within its group of `Width` consecutive lanes.
///
/// The whole warp must participate. `Width` must be a power of two no larger than `WARP`.
template <uint32_t Width>
__device__ uint32_t inclusive_scan_warp(uint32_t value) {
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

/// Sums one value per lane of a full warp.
///
/// Only lane zero is guaranteed to receive the warp total.
__device__ uint32_t sum_warp_lanes(uint32_t value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(FULL_MASK, value);
#else
#pragma unroll
    for (uint32_t step = WARP / 2; step > 0; step /= 2) {
        value += __shfl_down_sync(FULL_MASK, value, step);
    }
    return value;
#endif
}

/// Writes a seeded exclusive scan of one tile, with up to four words per thread.
///
/// A single full warp scans the thread sums with shuffles alone. In a block of `Warps` full warps,
/// warp zero scans the shared warp totals to give each warp the sum of the words before it.
///
/// Normally every thread supplies the same `carry`. The multi-warp reread kernel uses `ReducePrior`
/// to sum the threads' partial carries into one seed. Only the first `min(remaining, 4 * blockDim.x)`
/// words are written.
template <uint32_t Warps = WARPS, bool ReducePrior = false>
__device__ void scan_tile(const uint32_t *input, uint32_t *output, uint64_t remaining, uint32_t carry) {
    static_assert(!ReducePrior || Warps == WARP, "one prior per lane of warp zero");
    __shared__ uint32_t warp_totals[Warps];
    __shared__ uint32_t warp_bases[Warps];
    __shared__ uint32_t warp_priors[Warps];
    const uint4 v = uint4_tile::load_vector(input,
                                            remaining,
                                            threadIdx.x,
                                            uint4_tile::is_vectorizable(input, remaining, 4 * blockDim.x));
    const uint32_t xy = v.x + v.y;
    const uint32_t xyz = xy + v.z;
    const uint32_t sum = xyz + v.w;
    const uint32_t inclusive = inclusive_scan_warp<WARP>(sum);

    if (blockDim.x > WARP) {
        const uint32_t warp = threadIdx.x / WARP;
        const uint32_t lane = threadIdx.x % WARP;
        if constexpr (ReducePrior) {
            const uint32_t prior = sum_warp_lanes(carry);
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
            uint32_t prefix = inclusive_scan_warp<Warps>(total) - total;
            if constexpr (ReducePrior) {
                const uint32_t prior = sum_warp_lanes(warp_priors[lane]);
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
    uint4_tile::store_vector(output,
                             remaining,
                             threadIdx.x,
                             uint4_tile::is_vectorizable(output, remaining, 4 * blockDim.x),
                             make_uint4(base, base + v.x, base + xy, base + xyz));
}

// Each of the two lookback warps owns 24 consecutive stripes of 32 uint4s.
constexpr uint32_t LOOKBACK_THREADS = 2 * WARP;
constexpr uint32_t STRIPES = 24;
constexpr uint32_t LOOKBACK_TILE_WORDS = LOOKBACK_THREADS * STRIPES * 4;
constexpr uint32_t EMPTY = 0, AGGREGATE = 1, INCLUSIVE = 2;
using Descriptor = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
static_assert(alignof(uint64_t) >= Descriptor::required_alignment);

/// Publishes a tile descriptor's tag and payload together with device-scope release ordering.
///
/// An `AGGREGATE` payload sums just this tile; an `INCLUSIVE` payload sums through this tile.
__device__ void publish_descriptor(uint64_t *slot, uint32_t tag, uint32_t payload) {
    Descriptor(*slot).store((uint64_t {tag} << 32) | payload, cuda::memory_order_release);
}

/// Sums one lane's share of a full predecessor tile.
///
/// The tile must contain `LOOKBACK_TILE_WORDS` immutable words. The caller combines all lanes' partials
/// in the final look-back reduction rather than reducing each missing aggregate separately.
__device__ uint32_t sum_predecessor_lane_words(const uint32_t *tile, uint32_t lane) {
    uint32_t sum = 0;
    if (reinterpret_cast<uintptr_t>(tile) % alignof(uint4) == 0) {
        for (uint32_t i = lane; i < LOOKBACK_TILE_WORDS / 4; i += WARP) {
            const uint4 v = reinterpret_cast<const uint4 *>(tile)[i];
            sum += v.x + v.y + v.z + v.w;
        }
    } else {
        for (uint32_t i = lane; i < LOOKBACK_TILE_WORDS; i += WARP) {
            sum += tile[i];
        }
    }
    return sum;
}

/// Returns the sum of all tiles before `end` to every lane in the warp.
///
/// A full warp walks backward, with lane zero reading the nearest predecessor. An `INCLUSIVE`
/// descriptor supplies the remaining prefix. If a slot stays `EMPTY` after bounded retries,
/// the warp sums that tile's immutable input instead of waiting for its block to run.
__device__ uint32_t sum_preceding_tiles(const uint32_t *input, uint64_t *slots, uint32_t end, uint32_t lane) {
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
            partial += sum_predecessor_lane_words(input + uint64_t {end} * LOOKBACK_TILE_WORDS, lane);
        }
    }
    return __shfl_sync(FULL_MASK, sum_warp_lanes(partial), 0);
}

/// Writes one tile's exclusive scan using a carry from predecessor descriptors or input.
///
/// Launch one `LOOKBACK_THREADS` block per `LOOKBACK_TILE_WORDS` tile with an initially empty slot per tile.
/// Input must remain unchanged because successors may reread it. `ForceFallback` leaves the first
/// slot of each 64-tile group empty and publishes an inclusive prefix only for the 64th tile.
template <bool ForceFallback>
__device__ void
scan_tile_with_lookback(const uint32_t *input, uint32_t *output, uint64_t len, uint64_t *slots) {
    __shared__ uint32_t second_warp_total;
    __shared__ uint32_t warp_bases[2];
    const uint32_t tile = blockIdx.x;
    const uint64_t start = uint64_t {tile} * LOOKBACK_TILE_WORDS;
    const uint64_t remaining = len - start;
    const uint32_t lane = threadIdx.x % WARP;
    const uint32_t warp = threadIdx.x / WARP;
    const bool use_uint4_loads = uint4_tile::is_vectorizable(input + start, remaining, LOOKBACK_TILE_WORDS);
    uint4 local[STRIPES];
    uint32_t lane_total = 0;
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint32_t vector_index = (warp * STRIPES + stripe) * WARP + lane;
        const uint4 v = uint4_tile::load_vector(input + start, remaining, vector_index, use_uint4_loads);
        const uint32_t xy = v.x + v.y;
        const uint32_t xyz = xy + v.z;
        const uint32_t sum = xyz + v.w;
        local[stripe] = make_uint4(v.x, xy, xyz, sum);
        lane_total += sum;
    }
    const uint32_t warp_total = sum_warp_lanes(lane_total);
    if (threadIdx.x == WARP) {
        second_warp_total = warp_total;
    }
    __syncthreads();
    uint32_t aggregate = 0;
    if (threadIdx.x == 0) {
        aggregate = warp_total + second_warp_total;
        // Publish before the stripe scans so successors can use the aggregate during that work.
        if (tile != 0 && (!ForceFallback || tile % 64 != 0)) {
            publish_descriptor(slots + tile, AGGREGATE, aggregate);
        }
    }

    uint32_t stripe_base = 0;
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint4 prefixes = local[stripe];
        const uint32_t inclusive = inclusive_scan_warp<WARP>(prefixes.w);
        const uint32_t base = stripe_base + inclusive - prefixes.w;
        local[stripe] = make_uint4(base, base + prefixes.x, base + prefixes.y, base + prefixes.z);
        stripe_base += __shfl_sync(FULL_MASK, inclusive, WARP - 1);
    }
    if (warp == 0) {
        const uint32_t carry = sum_preceding_tiles(input, slots, tile, lane);
        if (lane == 0) {
            if (!ForceFallback || tile % 64 == 63) {
                publish_descriptor(slots + tile, INCLUSIVE, carry + aggregate);
            }
            warp_bases[0] = carry;
            warp_bases[1] = carry + warp_total;
        }
    }
    __syncthreads();
    const uint32_t base = warp_bases[warp];
    const bool use_uint4_stores = uint4_tile::is_vectorizable(output + start, remaining, LOOKBACK_TILE_WORDS);
#pragma unroll
    for (uint32_t stripe = 0; stripe < STRIPES; ++stripe) {
        const uint32_t vector_index = (warp * STRIPES + stripe) * WARP + lane;
        const uint4 v = local[stripe];
        uint4_tile::store_vector(output + start,
                                 remaining,
                                 vector_index,
                                 use_uint4_stores,
                                 make_uint4(base + v.x, base + v.y, base + v.z, base + v.w));
    }
}

} // namespace

/// Writes the exclusive prefix sums of a single tile.
///
/// The launcher uses one warp for 1 to 128 words and eight warps for 129 to 1,024 words.
/// As in the multi-tile scans, words represent i32 bit patterns and addition wraps modulo 2^32.
extern "C" __global__ void prefix_scan_single_tile(const uint32_t *input, uint32_t *output, uint64_t len) {
    scan_tile(input, output, len, 0);
}

/// Scans each tile independently by summing earlier input lengths to find its starting offset.
///
/// Launch one 1,024-thread block per 4,096 words, rounding up. Rereading avoids sharing prefixes
/// between blocks; the launcher caps this path at 32 tiles to bound the repeated work. Input and
/// output must not overlap because other blocks may still need to read earlier tiles.
extern "C" __global__ __launch_bounds__(WARP *WARP) void prefix_scan_reread_prefix(const uint32_t *input,
                                                                                   uint32_t *output,
                                                                                   uint64_t len) {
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

/// Writes one sum per input tile for the next level of the scan hierarchy.
///
/// Launch one `WARPS * WARP`-thread block per tile of `4 * WARPS * WARP` words, rounding up.
extern "C" __global__ void prefix_scan_tile_totals(const uint32_t *input, uint32_t *totals, uint64_t len) {
    __shared__ uint32_t warp_totals[WARPS];
    const uint64_t start = uint64_t {blockIdx.x} * (WARPS * WARP * 4);
    const uint4 v =
        uint4_tile::load_vector(input + start,
                                len - start,
                                threadIdx.x,
                                uint4_tile::is_vectorizable(input + start, len - start, 4 * blockDim.x));
    const uint32_t sum = sum_warp_lanes(v.x + v.y + v.z + v.w);
    const uint32_t lane = threadIdx.x % WARP;
    const uint32_t warp = threadIdx.x / WARP;
    if (lane == 0) {
        warp_totals[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t total = sum_warp_lanes(lane < WARPS ? warp_totals[lane] : 0);
        if (lane == 0) {
            totals[blockIdx.x] = total;
        }
    }
}

/// Writes each tile's exclusive scan starting from its prefix.
///
/// Use the same grid and block size as `prefix_scan_tile_totals`. `prefixes[b]` must sum the totals of
/// tiles before block `b`, excluding its own total.
extern "C" __global__ void
prefix_scan_seeded_tiles(const uint32_t *input, uint32_t *output, uint64_t len, const uint32_t *prefixes) {
    const uint64_t start = uint64_t {blockIdx.x} * (WARPS * WARP * 4);
    scan_tile(input + start, output + start, len - start, prefixes[blockIdx.x]);
}

/// Initializes the lookback descriptors to `EMPTY`.
///
/// Launch with one thread per slot, rounding up, on the same stream before the scan. Until a tile
/// publishes a descriptor, its successors must see an empty slot rather than a stale prefix.
extern "C" __global__ void prefix_scan_clear_descriptors(uint64_t *slots, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        slots[i] = 0;
    }
}

/// Writes exclusive prefix sums in one sweep over the tiles.
///
/// Launch one `LOOKBACK_THREADS` block per `LOOKBACK_TILE_WORDS` words, rounding up, after
/// `prefix_scan_clear_descriptors` clears one slot per block. Input and output must not overlap.
extern "C" __global__ __launch_bounds__(LOOKBACK_THREADS) void prefix_scan_lookback(const uint32_t *input,
                                                                                    uint32_t *output,
                                                                                    uint64_t len,
                                                                                    uint64_t *slots) {
    scan_tile_with_lookback<false>(input, output, len, slots);
}

/// Exercises the sweep's fallback by deliberately leaving predecessor slots empty.
///
/// The launch, buffer requirements, and output are the same as for `prefix_scan_lookback`.
extern "C" __global__
__launch_bounds__(LOOKBACK_THREADS) void prefix_scan_lookback_force_fallback(const uint32_t *input,
                                                                             uint32_t *output,
                                                                             uint64_t len,
                                                                             uint64_t *slots) {
    scan_tile_with_lookback<true>(input, output, len, slots);
}
