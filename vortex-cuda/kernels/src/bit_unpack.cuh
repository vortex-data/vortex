// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "bit_unpack_8_lanes.cuh"
#include "bit_unpack_16_lanes.cuh"
#include "bit_unpack_32_lanes.cuh"
#include "bit_unpack_64_lanes.cuh"
#include "patches.h"

/// Read the u16 at `pos` from FastLanes bit-packed data.
__device__ inline uint32_t unpack_u16(const uint16_t *__restrict packed, uint64_t pos, uint32_t bit_width) {
    if (bit_width == 0) {
        return 0;
    }
    constexpr uint32_t LANES = FL_LANES<uint16_t>;
    const uint32_t index = pos % FL_CHUNK;
    const uint32_t lane = index % LANES;
    // Inverts INDEX(row, lane) for 16-bit lanes, where FL_ORDER[row / 8] is 0 or 4.
    const uint32_t row = ((index / LANES) % 2) * 8 + index / 128;
    const uint32_t bit = row * bit_width;
    const uint16_t *lane_words = packed + (pos / FL_CHUNK) * LANES * bit_width + lane;
    uint32_t value = lane_words[(bit / 16) * LANES] >> (bit % 16);
    if (bit % 16 + bit_width > 16) {
        value |= static_cast<uint32_t>(lane_words[(bit / 16 + 1) * LANES]) << (16 - bit % 16);
    }
    return value & ((1u << bit_width) - 1);
}

/// Number of 16-row slices each FastLanes lane is split into.
///
/// A 1024-element chunk has 1024 / bits lanes of `bits` rows each. 8- and
/// 16-bit chunks have 128 and 64 lanes, enough to keep a 64-thread block
/// busy, so their lanes stay whole. 32- and 64-bit chunks have only 32 and 16
/// lanes, so their lanes are split into 2 and 4 slices that separate threads
/// decode.
template <typename T>
constexpr uint32_t LANE_SLICES = sizeof(T) >= 4 ? sizeof(T) * 8 / 16 : 1;

/// Decodes rows `[slice * 16, (slice + 1) * 16)` of one lane of a FastLanes
/// chunk into `output_buffer`, or the whole lane when `LANE_SLICES<T> == 1`.
///
/// # Parameters
///
/// * `packed_chunk` - Pointer to the start of the packed data chunk
/// * `output_buffer` - Pointer to the output buffer to which the unpacked data is written
/// * `lane` - Lane index within the chunk (used to determine which packed words to process)
/// * `bit_width` - Number of bits with which each value is encoded
/// * `reference` - Frame-of-reference offset added to unpacked values
/// * `slice` - Slice of the lane to decode, less than `LANE_SLICES<T>`
template <typename T>
__device__ inline void bit_unpack_lane_slice(const T *__restrict packed_chunk,
                                             T *__restrict output_buffer,
                                             unsigned int lane,
                                             uint32_t bit_width,
                                             uint32_t slice,
                                             T reference = 0) {
    if constexpr (sizeof(T) == 1) {
        bit_unpack_8_lane(packed_chunk, output_buffer, reference, lane, bit_width);
    } else if constexpr (sizeof(T) == 2) {
        bit_unpack_16_lane(packed_chunk, output_buffer, reference, lane, bit_width);
    } else if constexpr (sizeof(T) == 4) {
        bit_unpack_32_lane_slice(packed_chunk, output_buffer, reference, lane, bit_width, slice);
    } else {
        static_assert(sizeof(T) == 8);
        bit_unpack_64_lane_slice(packed_chunk, output_buffer, reference, lane, bit_width, slice);
    }
}

template <typename T>
__device__ inline void
bit_unpack_block(const T *__restrict input, T *__restrict output, T reference, uint32_t bit_width) {
    for (uint32_t work = threadIdx.x; work < FL_LANES<T> * LANE_SLICES<T>; work += blockDim.x) {
        bit_unpack_lane_slice(input, output, work % FL_LANES<T>, bit_width, work / FL_LANES<T>, reference);
    }
}
