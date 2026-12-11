// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Load and store four 32-bit words at a time, including on misaligned or partial tiles.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace uint4_tile {

/// Returns whether the whole tile can use `uint4` loads or stores without bounds checks.
///
/// `remaining` counts 32-bit words from `tile` to the end of the buffer. The caller supplies
/// a tile size (`tile_words`) in multiples of four words. A full tile must also start on a
/// 16-byte boundary. A partial tile returns false even if its first four words are aligned
/// and in bounds, so callers can choose one access path for the entire tile.
__device__ inline bool is_vectorizable(const uint32_t *tile, uint64_t remaining, uint32_t tile_words) {
    return remaining >= tile_words && reinterpret_cast<uintptr_t>(tile) % alignof(uint4) == 0;
}

/// Loads four consecutive words starting at word `4 * vector_index`.
///
/// Use `is_vectorizable` on the input tile to select an unchecked `uint4` load. Otherwise load
/// individual words, substituting zero past `remaining` so missing words do not affect a sum.
__device__ inline uint4
load_vector(const uint32_t *tile, uint64_t remaining, uint32_t vector_index, bool use_uint4) {
    if (use_uint4) {
        return reinterpret_cast<const uint4 *>(tile)[vector_index];
    }
    const uint32_t word_index = 4 * vector_index;
    return make_uint4(word_index < remaining ? tile[word_index] : 0,
                      word_index + 1 < remaining ? tile[word_index + 1] : 0,
                      word_index + 2 < remaining ? tile[word_index + 2] : 0,
                      word_index + 3 < remaining ? tile[word_index + 3] : 0);
}

/// Stores four consecutive words starting at word `4 * vector_index`.
///
/// Use `is_vectorizable` on the output tile: its alignment may differ from the input's.
/// The scalar path writes only the words within `remaining`, so a partial tile needs no padding.
__device__ inline void
store_vector(uint32_t *tile, uint64_t remaining, uint32_t vector_index, bool use_uint4, uint4 values) {
    if (use_uint4) {
        reinterpret_cast<uint4 *>(tile)[vector_index] = values;
        return;
    }
    const uint32_t word_index = 4 * vector_index;
    if (word_index < remaining) {
        tile[word_index] = values.x;
    }
    if (word_index + 1 < remaining) {
        tile[word_index + 1] = values.y;
    }
    if (word_index + 2 < remaining) {
        tile[word_index + 2] = values.z;
    }
    if (word_index + 3 < remaining) {
        tile[word_index + 3] = values.w;
    }
}

} // namespace uint4_tile
