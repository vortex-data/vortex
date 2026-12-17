// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>
#include <type_traits>

#include "encoded_numeric.cuh"
#define COMPARE(T, name)                                                                                     \
    extern "C" __global__ void encoded_compare_##name(const T *input,                                        \
                                                      uint8_t *out,                                          \
                                                      uint64_t len,                                          \
                                                      uint64_t threshold,                                    \
                                                      uint32_t fold,                                         \
                                                      uint32_t op,                                           \
                                                      T reference) {                                         \
        uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;                                        \
        using U = typename std::make_unsigned<T>::type;                                                      \
        const U minimum = std::is_signed<T>::value ? U(U(1) << (sizeof(U) * 8 - 1)) : U(0);                  \
        const U origin = U(minimum - U(reference));                                                          \
        if (i < len)                                                                                         \
            out[i] = fold ? uint8_t(fold == 2)                                                               \
                          : compare_number(uint64_t(U(U(input[i]) - origin)), threshold, 0, op);             \
    }
COMPARE(int8_t, i8)
COMPARE(int16_t, i16)
COMPARE(int32_t, i32)
COMPARE(int64_t, i64)
COMPARE(uint8_t, u8)
COMPARE(uint16_t, u16)
COMPARE(uint32_t, u32)
COMPARE(uint64_t, u64)
