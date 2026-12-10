// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include <stdint.h>

/// Return the index of the first element in the sorted range greater than value, or len if none is greater.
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
