// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>
#include <type_traits>
template <typename O>
__device__ void selected_fsst(const O *offsets,
                              const uint64_t *indices,
                              uint64_t *starts,
                              int64_t *sizes,
                              uint32_t *status,
                              uint64_t rows,
                              uint64_t selected,
                              int64_t bytes) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row <= rows &&
        ((std::is_signed<O>::value && offsets[row] < 0) || uint64_t(offsets[row]) > uint64_t(bytes) ||
         (row && offsets[row - 1] > offsets[row]))) {
        atomicOr(status, 1u);
    }
    if (row == selected) {
        sizes[row] = 0;
    }
    if (row >= selected) {
        return;
    }
    const uint64_t i = indices[row];
    const uint64_t begin = uint64_t(offsets[i]), end = uint64_t(offsets[i + 1]);
    const bool valid = begin <= end && end <= uint64_t(bytes);
    starts[row] = valid ? begin : 0;
    sizes[row] = valid ? int64_t(end - begin) : 0;
}
#define SELECT_FSST(O, name)                                                                                 \
    extern "C" __global__ void selection_fsst_##name(const O *offsets,                                       \
                                                     const uint64_t *indices,                                \
                                                     uint64_t *starts,                                       \
                                                     int64_t *sizes,                                         \
                                                     uint32_t *status,                                       \
                                                     uint64_t rows,                                          \
                                                     uint64_t selected,                                      \
                                                     int64_t bytes) {                                        \
        selected_fsst(offsets, indices, starts, sizes, status, rows, selected, bytes);                       \
    }
SELECT_FSST(uint8_t, u8)
SELECT_FSST(uint16_t, u16)
SELECT_FSST(uint32_t, u32)
SELECT_FSST(uint64_t, u64)
SELECT_FSST(int8_t, i8)
SELECT_FSST(int16_t, i16)
SELECT_FSST(int32_t, i32)
SELECT_FSST(int64_t, i64)
