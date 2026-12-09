// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include <stdint.h>

/// Index of the first exclusive run end greater than row, or num_runs if none is greater.
template <typename EndsT>
__device__ inline uint64_t runend_upper_bound(const EndsT *ends, uint64_t num_runs, uint64_t row) {
    uint64_t first = 0;
    while (num_runs != 0) {
        const uint64_t half = num_runs / 2;
        const uint64_t mid = first + half;
        if (row < ends[mid]) {
            num_runs = half;
        } else {
            first = mid + 1;
            num_runs -= half + 1;
        }
    }
    return first;
}
