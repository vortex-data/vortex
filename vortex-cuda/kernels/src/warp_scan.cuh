// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Warp-local prefix sums and reductions shared by the prefix scan and OnPair offset kernels.
//
// These helpers communicate only within a full warp. Callers that need a block-wide result
// combine the warp results separately.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace warp_scan {

constexpr uint32_t WARP = 32;
constexpr uint32_t FULL_MASK = 0xffffffffu;

/// Returns each lane's inclusive sum within its group of `Width` consecutive lanes.
///
/// `Width` must be a power of two from 1 to 32. All 32 lanes participate, but each group
/// starts a new sum at its first lane. The sum uses the input type, preserving 64-bit totals.
template <uint32_t Width, typename T>
__device__ inline T inclusive_scan_warp(T value) {
    static_assert(Width > 0 && Width <= WARP && (Width & (Width - 1)) == 0);
    const uint32_t lane = threadIdx.x % Width;
#pragma unroll
    for (uint32_t step = 1; step < Width; step *= 2) {
        const T earlier = __shfl_up_sync(FULL_MASK, value, step, Width);
        if (lane >= step) {
            value += earlier;
        }
    }
    return value;
}

/// Sums one 32-bit value per lane of a full warp.
///
/// All 32 lanes must participate. Only lane zero is guaranteed to receive the total;
/// broadcast its result if other lanes need it too.
__device__ inline uint32_t sum_warp_lanes(uint32_t value) {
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

} // namespace warp_scan
