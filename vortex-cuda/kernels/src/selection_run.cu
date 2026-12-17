// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>
#include <type_traits>
template <typename I>
__device__ void selected_run(const I *ends,
                             const uint64_t *indices,
                             uint64_t *codes,
                             uint32_t *status,
                             uint64_t rows,
                             uint64_t runs,
                             uint64_t offset) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < runs && ((std::is_signed<I>::value && ends[row] < 0) || ends[row] == 0 ||
                       (row && ends[row - 1] >= ends[row]))) {
        atomicOr(status, 1u);
    }
    if (row >= rows) {
        return;
    }
    const uint64_t position = indices[row] + offset;
    if (position < offset) {
        atomicOr(status, 1u);
        codes[row] = 0;
        return;
    }
    uint64_t lo = 0, hi = runs;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (uint64_t(ends[mid]) <= position) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo >= runs) {
        atomicOr(status, 1u);
        codes[row] = 0;
        return;
    }
    codes[row] = lo;
}
#define SELECT_RUN(I, name)                                                                                  \
    extern "C" __global__ void selection_run_##name(const I *ends,                                           \
                                                    const uint64_t *indices,                                 \
                                                    uint64_t *codes,                                         \
                                                    uint32_t *status,                                        \
                                                    uint64_t rows,                                           \
                                                    uint64_t runs,                                           \
                                                    uint64_t offset) {                                       \
        selected_run(ends, indices, codes, status, rows, runs, offset);                                      \
    }
SELECT_RUN(uint8_t, u8)
SELECT_RUN(uint16_t, u16)
SELECT_RUN(uint32_t, u32)
SELECT_RUN(uint64_t, u64)
SELECT_RUN(int8_t, i8)
SELECT_RUN(int16_t, i16)
SELECT_RUN(int32_t, i32)
SELECT_RUN(int64_t, i64)
