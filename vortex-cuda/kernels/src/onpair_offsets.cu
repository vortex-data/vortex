// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Compute the starting byte offset of each OnPair batch from dictionary lengths.
//
// One warp counts bytes for up to 128 codes. A block combines 16 warps' counts to find the
// batch starts within its tile. A single tile needs no further work. For longer streams,
// the Rust onpair_offsets module scans the tile totals and adds each tile's starting offset.

#include "warp_scan.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using warp_scan::WARP;
constexpr uint32_t TOKENS_PER_BATCH = 128;
constexpr uint32_t BATCHES_PER_TILE = 16;

constexpr uint32_t SCAN_THREADS = 256;
constexpr uint32_t SCAN_WARPS = SCAN_THREADS / WARP;

/// Writes tile-relative batch starts and the final tile's byte count in the trailing offset.
///
/// Launch one block of `BATCHES_PER_TILE` full warps per tile, even for a short final tile.
/// Missing tokens and out-of-range codes contribute zero bytes; only invalid codes raise
/// `status` to at least one.
template <typename CodeT>
__device__ inline void write_tile_offsets(const CodeT *__restrict codes,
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
    const uint32_t sum = warp_scan::sum_warp_lanes(bytes);
    __shared__ uint32_t batch_bytes[BATCHES_PER_TILE];
    if (lane == 0) {
        batch_bytes[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t size = lane < BATCHES_PER_TILE ? batch_bytes[lane] : 0;
        const uint32_t inclusive = warp_scan::inclusive_scan_warp<BATCHES_PER_TILE>(size);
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

/// Computes tile-relative batch offsets from 8-bit codes.
///
/// For a single tile, `tile_totals` may be null: the batch starts and trailing total are
/// already final. Otherwise provide one `uint64_t` per tile for the next scan.
extern "C" __global__ void onpair_offsets_u8(const uint8_t *codes,
                                             const uint8_t *lens,
                                             uint32_t dict_size,
                                             uint64_t num_tokens,
                                             uint64_t *offsets,
                                             uint32_t *status,
                                             uint64_t *tile_totals) {
    write_tile_offsets(codes, lens, dict_size, num_tokens, offsets, status, tile_totals);
}

/// Computes tile-relative batch offsets from 16-bit codes.
///
/// Uses the same launch and output layout as `onpair_offsets_u8`. Only the code is wider:
/// it still selects a one-byte dictionary length, so even a full tile's byte count fits in u32.
extern "C" __global__ void onpair_offsets_u16(const uint16_t *codes,
                                              const uint8_t *lens,
                                              uint32_t dict_size,
                                              uint64_t num_tokens,
                                              uint64_t *offsets,
                                              uint32_t *status,
                                              uint64_t *tile_totals) {
    write_tile_offsets(codes, lens, dict_size, num_tokens, offsets, status, tile_totals);
}

/// Replaces each total with its exclusive prefix within the group.
///
/// Launch one `SCAN_THREADS` block per group, rounding up. Lanes beyond `len` contribute
/// zero. With multiple groups, each block writes its total to a separate `parent` buffer;
/// for a single group, `parent` may be null.
extern "C" __global__ void onpair_offsets_scan_tile_totals(uint64_t *values, uint64_t *parent, uint32_t len) {
    const uint64_t elem = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    const uint32_t warp = threadIdx.x / WARP;
    const uint32_t lane = threadIdx.x % WARP;
    const uint64_t value = elem < len ? values[elem] : 0;
    const uint64_t inclusive = warp_scan::inclusive_scan_warp<WARP>(value);

    __shared__ uint64_t warp_sums[SCAN_WARPS];
    if (lane == WARP - 1) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        const uint64_t sum = lane < SCAN_WARPS ? warp_sums[lane] : 0;
        const uint64_t prefix = warp_scan::inclusive_scan_warp<SCAN_WARPS>(sum);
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

/// Adds each group's starting offset to its group-relative prefixes in place.
///
/// Use the same grid and block size as `onpair_offsets_scan_tile_totals`. The parent scan
/// must finish first: `parents[g]` counts bytes in groups before `g`, not in `g` itself.
extern "C" __global__ void
onpair_offsets_add_group_prefixes(uint64_t *values, const uint64_t *parents, uint32_t len) {
    const uint64_t elem = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    if (elem < len) {
        values[elem] += parents[elem / SCAN_THREADS];
    }
}

/// Adds each tile's starting byte offset to its batch offsets.
///
/// Launch one thread per batch in blocks of `SCAN_THREADS`, rounding up. The last batch
/// also adds its tile's starting offset to the trailing entry, yielding the total byte count.
extern "C" __global__ void
onpair_offsets_add_tile_prefixes(uint64_t *offsets, const uint64_t *tile_prefix, uint64_t num_batches) {
    const uint64_t batch = uint64_t {blockIdx.x} * SCAN_THREADS + threadIdx.x;
    if (batch < num_batches) {
        const uint64_t prefix = tile_prefix[batch / BATCHES_PER_TILE];
        offsets[batch] += prefix;
        if (batch + 1 == num_batches) {
            offsets[num_batches] += prefix;
        }
    }
}
