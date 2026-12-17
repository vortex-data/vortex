// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "varbinview.cuh"
#include <stdint.h>

// Offsets have been checked for monotonicity, heap bounds and signed i32 view limits.
extern "C" __global__ void
encoded_varbin(const uint64_t *offsets, const uint8_t *bytes, BinaryView *views, uint64_t rows) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    uint64_t start = offsets[row];
    int32_t size = int32_t(offsets[row + 1] - start);
    BinaryView view = {};
    view.inlined.size = size;
    if (size <= MAX_INLINED_SIZE) {
        for (int32_t i = 0; i < size; ++i) {
            view.inlined.data[i] = bytes[start + i];
        }
    } else {
        for (int32_t i = 0; i < 4; ++i) {
            view.ref.prefix[i] = bytes[start + i];
        }
        view.ref.index = 0;
        view.ref.offset = int32_t(start);
    }
    views[row] = view;
}
