// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "varbinview.cuh"
#include <stdint.h>
#include <type_traits>
template <typename O>
__device__ void selected_varbin(const O *offsets,
                                const uint8_t *bytes,
                                BinaryView *views,
                                uint32_t *status,
                                uint64_t rows,
                                uint64_t extent) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row > rows) {
        return;
    }
    const uint64_t start = uint64_t(offsets[row]);
    if ((std::is_signed<O>::value && offsets[row] < 0) || start > extent) {
        atomicOr(status, 1u);
    }
    if (row == rows) {
        return;
    }
    const uint64_t end = uint64_t(offsets[row + 1]);
    BinaryView view = {};
    if (start > end || end > extent) {
        atomicOr(status, 1u);
        views[row] = view;
        return;
    }
    const int32_t size = int32_t(end - start);
    view.inlined.size = size;
    if (size <= MAX_INLINED_SIZE) {
        for (int32_t j = 0; j < size; ++j) {
            view.inlined.data[j] = bytes[start + j];
        }
    } else {
        for (int32_t j = 0; j < 4; ++j) {
            view.ref.prefix[j] = bytes[start + j];
        }
        view.ref.index = 0;
        view.ref.offset = int32_t(start);
    }
    views[row] = view;
}
#define SELECT_VARBIN(O, name)                                                                               \
    extern "C" __global__ void selection_varbin_##name(const O *offsets,                                     \
                                                       const uint8_t *bytes,                                 \
                                                       BinaryView *views,                                    \
                                                       uint32_t *status,                                     \
                                                       uint64_t rows,                                        \
                                                       uint64_t extent) {                                    \
        selected_varbin(offsets, bytes, views, status, rows, extent);                                        \
    }
SELECT_VARBIN(uint8_t, u8)
SELECT_VARBIN(uint16_t, u16)
SELECT_VARBIN(uint32_t, u32)
SELECT_VARBIN(uint64_t, u64)
SELECT_VARBIN(int8_t, i8)
SELECT_VARBIN(int16_t, i16)
SELECT_VARBIN(int32_t, i32)
SELECT_VARBIN(int64_t, i64)
