// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// Single-thread binary search shared by the standalone and fused RunEnd decoders.
//
// Example: with exclusive ends [3, 5], rows 0, 1, and 2 belong to the first run.
// Row 3 is already in the second run.
#pragma once

#include <stdint.h>

/// Returns the index of the first element strictly greater than `value`.
///
/// `data` contains `len` sorted elements. Returns `len` if the range is empty or no element
/// is greater; callers must not use that sentinel as an index.
template <typename T>
__device__ inline uint64_t upper_bound(const T *data, uint64_t len, uint64_t value) {
    uint64_t first = 0;
    while (len != 0) {
        const uint64_t half = len / 2;
        const uint64_t mid = first + half;
        if (value < data[mid]) {
            len = half;
        } else {
            first = mid + 1;
            len -= half + 1;
        }
    }
    return first;
}
