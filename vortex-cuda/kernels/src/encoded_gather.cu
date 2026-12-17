// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>
#include <type_traits>

template <typename I, bool RUN>
__device__ void gather(const I *indices,
                       uint64_t input_len,
                       const uint8_t *values,
                       uint64_t values_len,
                       uint8_t *out,
                       const uint8_t *valid,
                       uint32_t *status,
                       uint64_t rows,
                       uint64_t offset) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    if (RUN) {
        for (uint64_t j = row; j < input_len; j += rows) {
            if ((std::is_signed<I>::value && indices[j] < 0) || indices[j] == 0 ||
                (j > 0 && indices[j - 1] >= indices[j])) {
                atomicOr(status, 1u);
            }
        }
    }
    if (!valid[row]) {
        out[row] = 2;
        return;
    }
    uint64_t code;
    if (RUN) {
        if (offset + row < offset) {
            atomicOr(status, 1u);
            out[row] = 2;
            return;
        }
        const uint64_t position = offset + row;
        uint64_t lo = 0, hi = input_len;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (uint64_t(indices[mid]) <= position) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        code = lo;
    } else {
        if (row >= input_len || (std::is_signed<I>::value && indices[row] < 0)) {
            atomicOr(status, 1u);
            out[row] = 2;
            return;
        }
        code = uint64_t(indices[row]);
    }
    if (code >= values_len) {
        atomicOr(status, 1u);
        out[row] = 2;
        return;
    }
    out[row] = values[code];
}
#define GATHER(I, name, mode, RUN)                                                                           \
    extern "C" __global__ void encoded_gather_##mode##_##name(const I *indices,                              \
                                                              uint64_t input_len,                            \
                                                              const uint8_t *values,                         \
                                                              uint64_t values_len,                           \
                                                              uint8_t *out,                                  \
                                                              const uint8_t *valid,                          \
                                                              uint32_t *status,                              \
                                                              uint64_t rows,                                 \
                                                              uint64_t offset) {                             \
        gather<I, RUN>(indices, input_len, values, values_len, out, valid, status, rows, offset);            \
    }
#define BOTH(I, name) GATHER(I, name, dict, false) GATHER(I, name, run, true)
BOTH(uint8_t, u8)
BOTH(uint16_t, u16)
BOTH(uint32_t, u32)
BOTH(uint64_t, u64)
BOTH(int8_t, i8)
BOTH(int16_t, i16)
BOTH(int32_t, i32)
BOTH(int64_t, i64)
