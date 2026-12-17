// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>
extern "C" __global__ void encoded_bytes(const uint8_t *input,
                                         uint8_t *output,
                                         const uint64_t *starts,
                                         const uint64_t *offsets,
                                         uint64_t rows) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    for (uint64_t i = threadIdx.x; i < offsets[row + 1] - offsets[row]; i += blockDim.x) {
        output[offsets[row] + i] = input[starts[row] + i];
    }
}
