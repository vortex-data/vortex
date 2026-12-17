// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include "fastlanes_common.cuh"
#include <stdint.h>
#include <type_traits>

enum class CarrierStrategy { Lean, Full, Positional };

// Runtime sink shared by the carrier producers. Bounds never enter a plan key.
// Modes: 1 computes a range mask, 2 writes survivors, and 3 writes every row.
struct FusedCarrierSink {
    uint8_t *output;
    uint32_t *mask;
    const uint32_t *offsets; // Mode 2 survivor offsets.
    int64_t lo;              // Mode 1: lower bound; mode 2: survivor-index pointer bits.
    int64_t hi;              // Mode 1: upper bound; mode 2: capacity-capped device-count pointer, or zero.
    uint32_t mode;
};
static_assert(sizeof(FusedCarrierSink) == 6 * sizeof(uint64_t));

__device__ inline uint32_t fused_compact_count(const FusedCarrierSink *sink) {
    // Older standalone callers provide only mask/offsets. Their stores remain
    // bounded by that mask; fused batches additionally pass the final count.
    return sink->hi ? *reinterpret_cast<const uint32_t *>(sink->hi) : ~uint32_t(0);
}

// Visit a logical interval's selected rows. Offsets supply compact ranks; the
// bitmap fallback supports standalone callers without a survivor-index vector.
template <typename Visit>
__device__ bool narrow_positions(uint8_t *out, uint32_t width, uint64_t begin, uint64_t end, Visit visit) {
    if (!(width & 256)) {
        return false;
    }
    auto *sink = reinterpret_cast<FusedCarrierSink *>(out);
    if (sink->mode != 2) {
        return false; // Device-side decline has resolved to full output.
    }
    if (sink->lo) {
        const auto *indices = reinterpret_cast<const int32_t *>(sink->lo);
        const uint64_t stop = min(sink->offsets[(end + FL_CHUNK - 1) / FL_CHUNK], fused_compact_count(sink));
        for (uint64_t rank = uint64_t(sink->offsets[begin / FL_CHUNK]) + threadIdx.x; rank < stop;
             rank += blockDim.x) {
            const uint64_t row = indices[rank];
            if (row >= begin && row < end) {
                visit(row, uint32_t(rank));
            }
        }
        return true;
    }
    for (uint64_t word = begin / 32 + threadIdx.x; word < (end + 31) / 32; word += blockDim.x) {
        uint32_t bits = sink->mask[word];
        uint32_t rank = sink->offsets[word / 32];
        for (uint64_t w = word / 32 * 32; w < word; ++w) {
            rank += __popc(sink->mask[w]);
        }
        while (bits) {
            const uint64_t row = word * 32 + __ffs(bits) - 1;
            if (row >= begin && row < end && rank < fused_compact_count(sink)) {
                visit(row, rank);
            }
            ++rank;
            bits &= bits - 1;
        }
    }
    return true;
}

// All arithmetic remains at the file's width. Only final, valid logical rows are checked/stored.
template <typename U, typename O>
__device__ void narrow_store(U bits, bool source_signed, O *out, uint64_t row, uint32_t *error) {
    constexpr uint64_t full_max = ~uint64_t {0} >> (64 - sizeof(O) * 8);
    constexpr uint64_t maximum = std::is_signed_v<O> ? full_max >> 1 : full_max;
    bool fits;
    if (source_signed) {
        int64_t value = static_cast<typename std::make_signed<U>::type>(bits);
        if constexpr (std::is_signed_v<O>) {
            constexpr int64_t minimum = -int64_t(maximum) - 1;
            fits = value >= minimum && value <= int64_t(maximum);
        } else {
            fits = value >= 0 && uint64_t(value) <= maximum;
        }
    } else {
        fits = uint64_t(bits) <= maximum;
    }
    if (!fits) {
        atomicExch(error, 1u);
    }
    out[row] = source_signed ? static_cast<O>(static_cast<typename std::make_signed<U>::type>(bits))
                             : static_cast<O>(bits);
}

template <typename U>
__device__ void store_carrier(U value,
                              uint8_t *out,
                              uint64_t row,
                              uint32_t width,
                              bool source_signed,
                              bool target_signed,
                              const uint8_t *validity,
                              uint64_t bit_offset,
                              bool all_invalid,
                              uint32_t *error) {
    bool valid =
        !all_invalid && (!validity || ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1));
    if (width & 256) {
        auto *sink = reinterpret_cast<FusedCarrierSink *>(out);
        width &= 255;
        if (sink->mode == 1) {
            bool keep = valid && sink->lo <= sink->hi;
            if (source_signed) {
                int64_t decoded = static_cast<typename std::make_signed<U>::type>(value);
                keep = keep && decoded >= sink->lo && decoded <= sink->hi;
            } else {
                keep = keep && sink->hi >= 0 && uint64_t(value) <= uint64_t(sink->hi) &&
                       (sink->lo <= 0 || uint64_t(value) >= uint64_t(sink->lo));
            }
            const unsigned active = __activemask();
            const unsigned votes = __ballot_sync(active, keep);
            const unsigned lane = threadIdx.x & 31;
            const unsigned leader = __ffs(active) - 1;
            const uint64_t first = __shfl_sync(active, row, leader);
            const bool aligned = __all_sync(active, row / 32 == first / 32 && (row % 32) == lane);
            if (aligned) {
                if (lane == leader && votes) {
                    atomicOr(sink->mask + row / 32, votes);
                }
            } else if (keep) {
                atomicOr(sink->mask + row / 32, 1u << (row % 32));
            }
            if (!sink->output) {
                return;
            }
        } else if (sink->mode == 2) {
            const uint32_t word = sink->mask[row / 32];
            if (!(word & (1u << (row % 32)))) {
                return;
            }
            uint32_t rank = sink->offsets[row / 1024];
            for (uint32_t w = 0; w < (row % 1024) / 32; ++w) {
                rank += __popc(sink->mask[(row / 1024) * 32 + w]);
            }
            rank += __popc(word & ((1u << (row % 32)) - 1));
            if (rank >= fused_compact_count(sink)) {
                return;
            }
            row = rank;
        }
        if (!sink->output) {
            return;
        }
        out = sink->output;
    }
    if (!valid) {
        value = 0;
    }
    if (width == sizeof(U) && source_signed == target_signed) {
        reinterpret_cast<U *>(out)[row] = value;
        return;
    }
#define STORE(W, T)                                                                                          \
    case W:                                                                                                  \
        narrow_store(value, source_signed, reinterpret_cast<T *>(out), row, error);                          \
        break
    if (target_signed) {
        switch (width) {
            STORE(1, int8_t);
            STORE(2, int16_t);
            STORE(4, int32_t);
            STORE(8, int64_t);
        }
    } else {
        switch (width) {
            STORE(1, uint8_t);
            STORE(2, uint16_t);
            STORE(4, uint32_t);
            STORE(8, uint64_t);
        }
    }
#undef STORE
}

// Full decoders keep their chunk decode, but amortize compact ranks over mask
// words. Each strip uses one warp scan and coalesced row ownership, including
// clipped slice edges. Call collectively after resolving device-side decline.
template <typename U, CarrierStrategy Strategy, typename Decode>
__device__ bool narrow_full_compact(uint8_t *out,
                                    uint32_t width,
                                    uint64_t begin,
                                    uint64_t end,
                                    bool source_signed,
                                    bool target_signed,
                                    const uint8_t *validity,
                                    uint64_t bit_offset,
                                    bool all_invalid,
                                    uint32_t *error,
                                    Decode decode) {
    if constexpr (Strategy != CarrierStrategy::Full) {
        return false;
    } else {
        if (!(width & 256)) {
            return false;
        }
        const auto *sink = reinterpret_cast<const FusedCarrierSink *>(out);
        if (sink->mode != 2) {
            return false;
        }
        const uint32_t count = fused_compact_count(sink);
        uint8_t *destination = sink->output;
        if (begin >= end || !count || !destination) {
            return true;
        }
        __shared__ uint32_t words[32];
        __shared__ uint32_t ranks[32];
        for (uint64_t strip = begin / FL_CHUNK; strip * FL_CHUNK < end; ++strip) {
            const uint64_t start = strip * FL_CHUNK;
            const uint64_t first = max(begin, start), last = min(end, start + FL_CHUNK);
            if (threadIdx.x < 32) {
                const uint64_t word = strip * 32 + threadIdx.x;
                const uint32_t bits = word * 32 < last ? sink->mask[word] : 0;
                words[threadIdx.x] = bits;
                const uint32_t own = __popc(bits);
                uint32_t prefix = own;
                for (uint32_t step = 1; step < 32; step *= 2) {
                    const uint32_t previous = __shfl_up_sync(0xffffffffu, prefix, step);
                    if (threadIdx.x >= step) {
                        prefix += previous;
                    }
                }
                ranks[threadIdx.x] = sink->offsets[strip] + prefix - own;
            }
            __syncthreads();
            for (uint64_t row = first + threadIdx.x; row < last; row += blockDim.x) {
                const uint32_t word = words[(row % FL_CHUNK) / 32];
                if (!(word & (1u << (row % 32)))) {
                    continue;
                }
                const uint32_t rank = ranks[(row % FL_CHUNK) / 32] + __popc(word & ((1u << (row % 32)) - 1));
                if (rank >= count) {
                    continue;
                }
                const bool valid =
                    !all_invalid &&
                    (!validity || ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1));
                const U value = valid ? decode(row) : U(0);
                store_carrier(value,
                              destination,
                              rank,
                              width & 255,
                              source_signed,
                              target_signed,
                              nullptr,
                              0,
                              false,
                              error);
            }
            // A following strip or decoder tile reuses this shared rank storage.
            __syncthreads();
        }
        return true;
    }
}
