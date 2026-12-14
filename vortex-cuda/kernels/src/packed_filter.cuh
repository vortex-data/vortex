// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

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

/// Returns the number of selected records in tiles before logical tile i.
///
/// The buffer starts with tile prefixes, followed by each successive level of group prefixes.
/// Adding the prefix at each level accounts for all earlier tiles. A single tile needs no buffer.
__device__ inline uint64_t tile_output_start(const uint64_t *level, unsigned i, unsigned num_tiles) {
    uint64_t base = 0;
    for (unsigned len = num_tiles; len > 1; len = (len + THREADS - 1) / THREADS) {
        base += level[i];
        level += len;
        i /= THREADS;
    }
    return base;
}

} // namespace packed_filter
