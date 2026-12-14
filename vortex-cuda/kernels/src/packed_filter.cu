// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Compact fixed-width records in input order using a packed, least-significant-bit-first mask.
//
// Each thread counts one mask word. A single tile scatters directly; for multiple tiles,
// scatter finds its output start from a hierarchy of exclusive prefixes. The bounded path
// for four-byte records instead sums earlier tile counts, avoiding a separate scan.

#include "warp_scan.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

namespace packed_filter {

using warp_scan::FULL_MASK;
using warp_scan::inclusive_scan_warp;
using warp_scan::sum_warp_lanes;
using warp_scan::WARP;

constexpr unsigned THREADS = 256;
constexpr unsigned WARPS = THREADS / WARP;
constexpr unsigned TILE_ROWS = THREADS * 32;      // One packed word per thread.
constexpr unsigned BOUNDED_TILE_ROWS = WARP * 32; // One packed word per lane of the counting warp.

// Passed by value; the field layout must match `PackedMask` in `src/filter/mod.rs`.
struct Mask {
    const uint8_t *data; // Whole groups of 32 leading bits already skipped.
    uint64_t bytes;
    unsigned shift;
    unsigned padding;

    /// Loads a little-endian word at byte offset `i`, filling missing high bytes with zeros.
    ///
    /// The mask window need not be aligned or padded. Only a complete, aligned word can
    /// use a single 32-bit load; the byte path stays within the window.
    __device__ uint32_t load_word(uint64_t i) const {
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

    /// Returns the selection bits for 32 logical rows starting at `row`.
    ///
    /// `row` is a multiple of 32 and `shift` is the slice's bit offset modulo 32.
    /// Clear bits beyond `n` so neither counting nor scatter treats tail padding as rows.
    __device__ uint32_t selection_word(uint64_t row, uint64_t n) const {
        if (row >= n) {
            return 0;
        }
        const uint64_t i = row / 8;
        uint32_t v = load_word(i);
        if (shift != 0) {
            v = (v >> shift) | (load_word(i + 4) << (32 - shift));
        }
        const uint64_t left = n - row;
        return left >= 32 ? v : v & ((1u << left) - 1);
    }
};
static_assert(sizeof(Mask) == 24);

/// Returns the inclusive sum through this thread in a 256-thread block.
///
/// All threads participate and `warp_totals` has one shared slot per warp. Each warp scans
/// the same eight subtotals in its first eight lanes, so one block barrier suffices.
template <typename T>
__device__ T inclusive_scan_block(T v, T *warp_totals) {
    const unsigned lane = threadIdx.x % WARP;
    const unsigned warp = threadIdx.x / WARP;
    const T local = inclusive_scan_warp<WARP>(v);
    if (lane == WARP - 1) {
        warp_totals[warp] = local;
    }
    __syncthreads();
    const T totals = inclusive_scan_warp<WARPS>(lane < WARPS ? warp_totals[lane] : T {0});
    const T carry = __shfl_sync(FULL_MASK, totals, (warp + WARP - 1) % WARP);
    return warp == 0 ? local : carry + local;
}

/// Returns the number of selected records in tiles before this block.
///
/// The buffer starts with tile prefixes, followed by each successive level of group prefixes.
/// Adding the prefix at each level accounts for all earlier tiles. A single tile needs no buffer.
__device__ uint64_t tile_output_start(const uint64_t *level) {
    uint64_t base = 0;
    unsigned i = blockIdx.x;
    for (unsigned len = gridDim.x; len > 1; len = (len + THREADS - 1) / THREADS) {
        base += level[i];
        level += len;
        i /= THREADS;
    }
    return base;
}

struct alignas(16) Pair128 {
    uint4 lo, hi;
};
static_assert(sizeof(Pair128) == 32);

/// Compacts four mask words at a time for a full warp of four-byte records.
///
/// `before` and `end` are each lane's exclusive and inclusive counts within the tile;
/// `base` is the tile's output start. Partial batches stage only selected records so the
/// warp can write a contiguous interval without reading masked-off payloads.
__device__ void scatter_batches(const uint32_t *input,
                                uint32_t *output,
                                uint64_t warp_row,
                                uint64_t base,
                                uint32_t bits,
                                unsigned before,
                                unsigned end) {
    constexpr unsigned batch = 4 * WARP;
    __shared__ uint32_t staging[WARPS][batch];
    uint32_t *packed = staging[threadIdx.x / WARP];
    const unsigned lane = threadIdx.x % WARP;
    if (!__any_sync(FULL_MASK, bits != 0)) {
        return;
    }
    for (unsigned w = 0; w < WARP; w += 4) {
        const unsigned start = __shfl_sync(FULL_MASK, before, w);
        const unsigned size = __shfl_sync(FULL_MASK, end, w + 3) - start;
        if (size == 0) {
            continue;
        }
        const uint64_t first = warp_row + w * 32;
        const uint64_t dst = base + start;
        if (size == batch) {
#pragma unroll
            for (unsigned j = lane; j < batch; j += WARP) {
                output[dst + j] = input[first + j];
            }
            continue;
        }

        // Eight adjacent lanes partition one mask word; word prefixes already include
        // all preceding words in this batch. Subtract start to rank into warp-local storage.
        const unsigned word_lane = w + lane / 8;
        const uint32_t word = __shfl_sync(FULL_MASK, bits, word_lane);
        const unsigned shift = 4 * (lane % 8);
        const unsigned keep = (word >> shift) & 15;
        unsigned slot =
            __shfl_sync(FULL_MASK, before, word_lane) - start + __popc(word & ((1u << shift) - 1));
        const uint64_t row = first + 4 * lane;
        uint4 v;
        // Masked-off payloads may be uninitialized. A full nibble also proves all four
        // rows exist (selection_word clears tail bits), and row is a multiple of four.
        if (keep == 15 && (reinterpret_cast<uintptr_t>(input) & 15) == 0) {
            v = *reinterpret_cast<const uint4 *>(input + row);
        } else {
            v.x = keep & 1 ? input[row] : 0;
            v.y = keep & 2 ? input[row + 1] : 0;
            v.z = keep & 4 ? input[row + 2] : 0;
            v.w = keep & 8 ? input[row + 3] : 0;
        }
        if (keep & 1) {
            packed[slot++] = v.x;
        }
        if (keep & 2) {
            packed[slot++] = v.y;
        }
        if (keep & 4) {
            packed[slot++] = v.z;
        }
        if (keep & 8) {
            packed[slot] = v.w;
        }
        __syncwarp();
        for (unsigned j = lane; j < size; j += WARP) {
            output[dst + j] = packed[j];
        }
        __syncwarp(); // All readers must finish before the next batch reuses packed.
    }
}

/// Writes one tile's selected records in input order.
///
/// Launch one 256-thread block per tile. The output must be disjoint from the input and
/// hold all selected records. `Batched32` stages partial warps of four-byte records;
/// the generic path scatters one nonempty mask word at a time.
template <bool Batched32 = false, typename Record>
__device__ void scatter(Mask mask,
                        uint64_t n,
                        const Record *__restrict__ input,
                        Record *__restrict__ output,
                        const uint64_t *levels) {
    __shared__ unsigned totals[WARPS];
    __shared__ uint64_t base;
    const unsigned t = threadIdx.x;
    const unsigned lane = t % WARP;
    const uint64_t first = uint64_t {blockIdx.x} * TILE_ROWS;
    if (t == 0) {
        base = tile_output_start(levels); // The block scan's barrier also publishes the tile base.
    }
    const uint32_t bits = mask.selection_word(first + t * 32, n);
    const unsigned count = __popc(bits);
    const unsigned end = inclusive_scan_block(count, totals);
    const unsigned before = end - count;
    const uint64_t warp_row = first + (t - lane) * 32;
    if (__all_sync(FULL_MASK, bits == FULL_MASK)) {
        const uint64_t dst = base + __shfl_sync(FULL_MASK, before, 0);
        if constexpr (Batched32) {
            // A full vote covers all 1024 rows, but compaction need not preserve vector alignment.
            const auto *src = input + warp_row;
            auto *out = output + dst;
            const uintptr_t addresses = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(out);
            if ((addresses & (alignof(uint4) - 1)) == 0) {
                const auto *src4 = reinterpret_cast<const uint4 *>(src);
                auto *out4 = reinterpret_cast<uint4 *>(out);
#pragma unroll
                for (unsigned i = 0; i < 32 / 4; ++i) {
                    const unsigned j = i * WARP + lane;
                    out4[j] = src4[j];
                }
                return;
            }
        }
        for (unsigned j = lane; j < WARP * 32; j += WARP) {
            output[dst + j] = input[warp_row + j];
        }
        return;
    }

    if constexpr (Batched32) {
        scatter_batches(input, output, warp_row, base, bits, before, end);
        return;
    }

    // Broadcast each nonempty word to a warp: lanes read adjacent source records and the set
    // lanes write a contiguous interval in source order.
    unsigned words = __ballot_sync(FULL_MASK, bits != 0);
    const uint32_t bit = 1u << lane;
    while (words != 0) {
        const unsigned w = __ffs(words) - 1;
        const uint32_t keep = __shfl_sync(FULL_MASK, bits, w);
        const unsigned word_base = __shfl_sync(FULL_MASK, before, w);
        if (keep & bit) {
            const unsigned rank = __popc(keep & (bit - 1));
            output[base + word_base + rank] = input[warp_row + w * 32 + lane];
        }
        words &= words - 1;
    }
}

/// Scatters four-byte records using the scanned tile hierarchy.
///
/// Use the same grid as `packed_filter_count` after scanning every level. The tile prefix
/// fixes the output start but does not guarantee alignment for vector stores.
extern "C" __global__ void packed_filter_hierarchical_scatter_4(Mask mask,
                                                                uint64_t n,
                                                                const uint32_t *input,
                                                                uint32_t *output,
                                                                const uint64_t *levels) {
    scatter<true>(mask, n, input, output, levels);
}

/// Writes the selected row count for each tile at the first level of the hierarchy.
///
/// Launch one 256-thread block per 8,192 rows, rounding up. Only lane zero of each warp
/// contributes its reduction to the block total.
extern "C" __global__ void packed_filter_count(Mask mask, uint64_t n, uint64_t *counts) {
    __shared__ unsigned totals[WARPS];
    const unsigned t = threadIdx.x;
    const uint64_t row = uint64_t {blockIdx.x} * TILE_ROWS + t * 32;
    const unsigned sum = sum_warp_lanes(__popc(mask.selection_word(row, n)));
    if (t % WARP == 0) {
        totals[t / WARP] = sum;
    }
    __syncthreads();
    if (t < WARP) {
        const unsigned total = sum_warp_lanes(t < WARPS ? totals[t] : 0u);
        if (t == 0) {
            counts[blockIdx.x] = total;
        }
    }
}

/// Writes one count per 1,024-row tile for bounded scatter.
///
/// Each warp counts a tile, so one 256-thread block covers up to eight tiles. Extra warps
/// in the final block write nothing; `counts` only needs an entry for each actual tile.
extern "C" __global__ void packed_filter_bounded_count(Mask mask, uint64_t n, uint64_t *counts) {
    const unsigned lane = threadIdx.x % WARP;
    const unsigned tile = blockIdx.x * WARPS + threadIdx.x / WARP;
    const uint64_t first = uint64_t {tile} * BOUNDED_TILE_ROWS;
    if (first < n) {
        const unsigned total = sum_warp_lanes(__popc(mask.selection_word(first + lane * 32, n)));
        if (lane == 0) {
            counts[tile] = total;
        }
    }
}

/// Scatters one bounded tile of four-byte records in input order.
///
/// Launch one 256-thread block per tile after `packed_filter_bounded_count`. Each block
/// sums the immutable counts of earlier tiles; the launcher caps the tile count to bound
/// that reread work without making blocks wait for their predecessors.
extern "C" __global__ void packed_filter_bounded_scatter_4(Mask mask,
                                                           uint64_t n,
                                                           const uint32_t *__restrict__ input,
                                                           uint32_t *__restrict__ output,
                                                           const uint64_t *__restrict__ counts) {
    __shared__ uint64_t warp_sums[WARPS], base;
    __shared__ uint32_t bits[WARP], prefix[WARP];
    const unsigned t = threadIdx.x;
    const unsigned lane = t % WARP;
    const unsigned warp = t / WARP;
    const uint64_t first = uint64_t {blockIdx.x} * BOUNDED_TILE_ROWS;

    uint64_t sum = 0;
    for (unsigned i = t; i < blockIdx.x; i += THREADS) {
        sum += counts[i];
    }
#pragma unroll
    for (unsigned d = WARP / 2; d != 0; d /= 2) {
        sum += __shfl_down_sync(FULL_MASK, sum, d);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const uint64_t total = inclusive_scan_warp<WARPS>(lane < WARPS ? warp_sums[lane] : uint64_t {0});
        if (lane == WARPS - 1) {
            base = total;
        }
        const uint32_t word = mask.selection_word(first + lane * 32, n);
        const unsigned count = __popc(word);
        bits[lane] = word;
        prefix[lane] = inclusive_scan_warp<WARP>(count) - count;
    }
    __syncthreads();
    constexpr unsigned words_per_warp = WARP / WARPS;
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

/// Replaces each count with its exclusive prefix within a group of 256 entries.
///
/// `start` and `len` are in entries, not bytes. Launch one block per group, rounding up.
/// When there are multiple groups, each block writes its total to the next level at
/// `start + len + blockIdx.x`; the final single group needs no parent storage.
extern "C" __global__ void packed_filter_scan(uint64_t *levels, uint64_t start, unsigned len) {
    __shared__ uint64_t totals[WARPS];
    uint64_t *level = levels + start;
    const unsigned i = blockIdx.x * THREADS + threadIdx.x;
    const uint64_t count = i < len ? level[i] : 0;
    const uint64_t end = inclusive_scan_block(count, totals);
    if (i < len) {
        level[i] = end - count;
    }
    if (gridDim.x > 1 && threadIdx.x == THREADS - 1) {
        level[len + blockIdx.x] = end;
    }
}

/// Exports stable scatter for a fixed `WIDTH` in bytes using `RECORD`-aligned payloads.
///
/// Launch one 256-thread block per 8,192 rows with space for all selected records in a
/// separate output. For a single tile `levels` may be null; otherwise it must contain the
/// scanned hierarchy for this mask. All widths use the generic word-at-a-time partial warp path.
#define PACKED_FILTER_SCATTER(WIDTH, RECORD)                                                                 \
    extern "C" __global__ void packed_filter_scatter_##WIDTH(Mask mask,                                      \
                                                             uint64_t n,                                     \
                                                             const RECORD *input,                            \
                                                             RECORD *output,                                 \
                                                             const uint64_t *levels) {                       \
        scatter(mask, n, input, output, levels);                                                             \
    }

PACKED_FILTER_SCATTER(1, uint8_t)
PACKED_FILTER_SCATTER(2, uint16_t)
PACKED_FILTER_SCATTER(4, uint32_t)
PACKED_FILTER_SCATTER(8, uint64_t)
PACKED_FILTER_SCATTER(16, uint4)
PACKED_FILTER_SCATTER(32, Pair128)
#undef PACKED_FILTER_SCATTER

} // namespace packed_filter
