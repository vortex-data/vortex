// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "varbinview.cuh"
#include <stdint.h>

// One payload buffer per launch avoids an uploaded table of device pointers. Inline values
// are handled in launch zero. Null rows do not inspect their unspecified value slots.
extern "C" __global__ void encoded_string(const BinaryView *views,
                                          const uint8_t *payload,
                                          uint64_t payload_size,
                                          uint32_t buffer_index,
                                          uint32_t buffers,
                                          const uint8_t *valid,
                                          const uint8_t *needle,
                                          uint64_t needle_len,
                                          uint8_t *out,
                                          uint32_t *status,
                                          uint64_t rows,
                                          uint32_t op) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    if (!valid[row]) {
        if (buffer_index == 0) {
            out[row] = 0;
        }
        return;
    }
    BinaryView view = views[row];
    if (view.inlined.size < 0) {
        atomicOr(status, 1u);
        out[row] = 0;
        return;
    }
    uint64_t len = uint32_t(view.inlined.size);
    const uint8_t *value;
    if (len <= MAX_INLINED_SIZE) {
        if (buffer_index != 0) {
            return;
        }
        value = view.inlined.data;
    } else {
        if (view.ref.index < 0 || uint32_t(view.ref.index) >= buffers || view.ref.offset < 0) {
            atomicOr(status, 1u);
            out[row] = 0;
            return;
        }
        if (uint32_t(view.ref.index) != buffer_index) {
            return;
        }
        uint64_t offset = uint32_t(view.ref.offset);
        if (offset > payload_size || len > payload_size - offset) {
            atomicOr(status, 1u);
            out[row] = 0;
            return;
        }
        value = payload + offset;
    }
    int order = 0;
    uint64_t common = len < needle_len ? len : needle_len;
    for (uint64_t i = 0; i < common; ++i) {
        if (value[i] != needle[i]) {
            order = value[i] < needle[i] ? -1 : 1;
            break;
        }
    }
    if (op == 6) {
        out[row] = common == needle_len && order == 0;
        return;
    }
    if (op == 7) {
        bool found = needle_len == 0;
        for (uint64_t start = 0; !found && needle_len <= len && start <= len - needle_len; ++start) {
            uint64_t i = 0;
            while (i < needle_len && value[start + i] == needle[i]) {
                ++i;
            }
            found = i == needle_len;
        }
        out[row] = found;
        return;
    }
    if (order == 0) {
        order = len == needle_len ? 0 : len < needle_len ? -1 : 1;
    }
    switch (op) {
    case 0:
        out[row] = order == 0;
        break;
    case 1:
        out[row] = order != 0;
        break;
    case 2:
        out[row] = order < 0;
        break;
    case 3:
        out[row] = order <= 0;
        break;
    case 4:
        out[row] = order > 0;
        break;
    default:
        out[row] = order >= 0;
    }
}
