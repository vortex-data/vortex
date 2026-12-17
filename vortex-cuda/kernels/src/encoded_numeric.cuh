// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once
#include <stdint.h>
#include <type_traits>
template <typename T>
__device__ uint8_t compare_number(T value, uint64_t magnitude, uint32_t negative, uint32_t op) {
    const bool neg = std::is_signed<T>::value && value < 0;
    const uint64_t bits = static_cast<uint64_t>(value);
    const uint64_t mag = neg ? uint64_t(0) - bits : bits;
    const int order = neg != bool(negative) ? (neg ? -1 : 1)
                      : mag == magnitude    ? 0
                                            : (mag < magnitude ? -1 : 1) * (neg ? -1 : 1);
    switch (op) {
    case 0:
        return order == 0;
    case 1:
        return order != 0;
    case 2:
        return order < 0;
    case 3:
        return order <= 0;
    case 4:
        return order > 0;
    default:
        return order >= 0;
    }
}
