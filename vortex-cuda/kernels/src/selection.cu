// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <stdint.h>

__device__ bool selection_bit(const uint8_t *bits, uint64_t row) {
    return (bits[row / 8] >> (row % 8)) & 1;
}
extern "C" __global__ void
selection_flags(const uint8_t *bits, int64_t *flags, uint64_t rows, uint64_t offset) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row <= rows) {
        flags[row] = row < rows && selection_bit(bits, offset + row);
    }
}
extern "C" __global__ void selection_indices(const uint8_t *bits,
                                             int64_t *ranks,
                                             uint64_t *indices,
                                             uint32_t *status,
                                             uint64_t rows,
                                             uint64_t offset,
                                             uint64_t count) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    if (selection_bit(bits, offset + row)) {
        const int64_t rank = ranks[row];
        if (rank < 0 || uint64_t(rank) >= count) {
            atomicOr(status, 1u);
            return;
        }
        indices[rank] = row;
    } else {
        ranks[row] = -1;
    }
}
extern "C" __global__ void selection_gather(const uint8_t *input,
                                            const uint64_t *indices,
                                            uint8_t *output,
                                            uint64_t rows,
                                            uint64_t width) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    for (uint64_t j = 0; j < width; ++j) {
        output[row * width + j] = input[indices[row] * width + j];
    }
}
// One thread owns each byte; no bit-level write races or uninitialized tail bits.
extern "C" __global__ void
selection_pack(const uint8_t *input, const uint8_t *valid, uint8_t *bits, uint8_t *known, uint64_t rows) {
    const uint64_t byte = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (byte >= (rows + 7) / 8) {
        return;
    }
    uint8_t b = 0, k = 0;
    for (unsigned j = 0; j < 8 && byte * 8 + j < rows; ++j) {
        const uint64_t row = byte * 8 + j;
        if (valid[row] && input[row] != 2) {
            k |= uint8_t(1u << j);
            if (input[row]) {
                b |= uint8_t(1u << j);
            }
        }
    }
    bits[byte] = b;
    known[byte] = k;
}
extern "C" __global__ void selection_unpack(const uint8_t *bits,
                                            const uint8_t *known,
                                            uint8_t *output,
                                            uint64_t rows,
                                            uint64_t bit_offset,
                                            uint64_t known_offset,
                                            uint32_t mode) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    bool valid = mode == 0 || (mode == 2 && selection_bit(known, row + known_offset));
    output[row] = valid ? uint8_t(selection_bit(bits, row + bit_offset)) : 2;
}
extern "C" __global__ void
selection_logic(const uint8_t *left, const uint8_t *right, uint8_t *output, uint64_t rows, uint32_t op) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const uint8_t a = left[row], b = right[row];
    output[row] = op == 2   ? (a == 2 ? 2 : !a)
                  : op == 0 ? (a == 0 || b == 0   ? 0
                               : a == 2 || b == 2 ? 2
                                                  : 1)
                            : (a == 1 || b == 1   ? 1
                               : a == 2 || b == 2 ? 2
                                                  : 0);
}
extern "C" __global__ void
selection_valid(const uint8_t *bits, uint8_t *output, uint64_t rows, uint64_t offset, uint32_t mode) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) {
        output[row] = mode == 0 || (mode == 2 && selection_bit(bits, row + offset));
    }
}

extern "C" __global__ void selection_constant(uint8_t *output, uint64_t rows, uint8_t value) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) {
        output[row] = value;
    }
}
extern "C" __global__ void
selection_null_test(const uint8_t *input, uint8_t *output, uint64_t rows, uint32_t is_null) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) {
        output[row] = input[row] == 2 ? uint8_t(is_null) : input[row];
    }
}

extern "C" __global__ void selection_bits(const uint8_t *input,
                                          const uint64_t *indices,
                                          uint8_t *output,
                                          uint64_t rows,
                                          uint64_t offset) {
    const uint64_t byte = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (byte >= (rows + 7) / 8) {
        return;
    }
    uint8_t bits = 0;
    for (unsigned j = 0; j < 8 && byte * 8 + j < rows; ++j) {
        if (selection_bit(input, indices[byte * 8 + j] + offset)) {
            bits |= uint8_t(1u << j);
        }
    }
    output[byte] = bits;
}
