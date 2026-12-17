// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include "narrow.cuh"
#include "patches.cuh"

struct PackedPredicateScratch {
    uint32_t patched[32];
    uint32_t keep[32];
};

// Bias signed values into unsigned order and clip the i64 bounds once per block.
// The row loop then needs only an xor, subtraction, and unsigned comparison.
template <typename T>
struct PackedPredicateRange {
    T bias, lower, span;
    bool empty;

    __device__ PackedPredicateRange(const FusedCarrierSink *sink, bool is_signed, bool all_invalid) {
        constexpr T maximum = T(~T(0));
        bias = is_signed ? T(T(1) << (sizeof(T) * 8 - 1)) : T(0);
        const int64_t type_max =
            is_signed ? int64_t(maximum >> 1) : (sizeof(T) == 8 ? INT64_MAX : int64_t(maximum));
        const int64_t type_min = is_signed ? -type_max - 1 : 0;
        const int64_t lo = max(sink->lo, type_min), hi = min(sink->hi, type_max);
        empty = all_invalid || lo > hi;
        lower = T(lo) ^ bias;
        span = T((T(hi) ^ bias) - lower);
    }

    __device__ bool keep(T value) const {
        return T((value ^ bias) - lower) <= span;
    }
};

__device__ inline uint32_t predicate_low_bits(uint32_t count) {
    return count == 32 ? ~uint32_t(0) : (uint32_t(1) << count) - 1;
}

__device__ inline void
packed_predicate_store_word(FusedCarrierSink *sink, uint64_t word, uint32_t bits, bool exclusive) {
    if (exclusive) {
        sink->mask[word] = bits;
    } else if (bits) {
        atomicOr(sink->mask + word, bits);
    }
}

// A lane-zero call publishes one encoded word. Slice shifts can split it across
// two logical words shared with another warp/block; only those use global atomics.
template <bool Nullable>
__device__ inline void packed_predicate_emit(FusedCarrierSink *sink,
                                             uint64_t pos,
                                             uint32_t bits,
                                             uint64_t offset,
                                             uint64_t begin,
                                             uint64_t end,
                                             const uint8_t *validity,
                                             uint64_t bit_offset) {
    const uint64_t first = max(pos, offset + begin), last = min(pos + 32, offset + end);
    if (first >= last) {
        return;
    }
    const uint64_t row = first - offset;
    const uint32_t count = uint32_t(last - first);
    bits = (bits >> (first - pos)) & predicate_low_bits(count);
    if constexpr (Nullable) {
        const uint64_t bit = row + bit_offset;
        uint64_t valid = 0;
        // Byte loads also cover an unaligned validity slice without reading past
        // the last byte. Null checks happen once per word, not in the unpack loop.
        for (uint32_t b = 0; b < ((bit % 8) + count + 7) / 8; ++b) {
            valid |= uint64_t(validity[bit / 8 + b]) << (b * 8);
        }
        bits &= uint32_t(valid >> (bit % 8));
    }
    const uint32_t shift = row % 32;
    const bool exclusive = (offset % 32 == 0) && (begin % 32 == 0);
    packed_predicate_store_word(sink, row / 32, bits << shift, exclusive);
    if (shift && count + shift > 32) {
        packed_predicate_store_word(sink, row / 32 + 1, bits >> (32 - shift), false);
    }
}

template <bool SameWidth, bool Nullable, typename T>
__device__ inline void packed_predicate_store_value(T value,
                                                    uint8_t *output,
                                                    uint64_t row,
                                                    uint32_t width,
                                                    bool ss,
                                                    bool ts,
                                                    const uint8_t *validity,
                                                    uint64_t bit_offset,
                                                    bool all_invalid,
                                                    uint32_t *error) {
    if constexpr (SameWidth) {
        bool valid = !all_invalid;
        if constexpr (Nullable) {
            valid = valid && ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1);
        }
        reinterpret_cast<T *>(output)[row] = valid ? value : T(0);
    } else {
        store_carrier(value, output, row, width & 255, ss, ts, validity, bit_offset, all_invalid, error);
    }
}

template <typename U, typename T, bool Output, bool SameWidth, bool Nullable, typename Decode>
__device__ void packed_predicate_chunk(const U *input,
                                       uint32_t bw,
                                       const GPUPatches &patches,
                                       uint64_t chunk,
                                       uint64_t offset,
                                       uint64_t begin,
                                       uint64_t end,
                                       FusedCarrierSink *sink,
                                       uint32_t width,
                                       bool ss,
                                       bool ts,
                                       const uint8_t *validity,
                                       uint64_t bit_offset,
                                       bool all_invalid,
                                       uint32_t *error,
                                       PackedPredicateScratch &scratch,
                                       Decode decode) {
    constexpr uint32_t BITS = sizeof(U) * 8, LANES = FL_LANES<U>;
    const PackedPredicateRange<T> range(sink, ss, all_invalid);
    const bool patched = patches.chunk_offsets != nullptr;
    // Only exception bits cross shared memory. No decoded-value array is needed.
    auto *patch_bits = scratch.patched;
    auto *patch_keep = scratch.keep;
    if (patched) {
        if (threadIdx.x < 32) {
            patch_bits[threadIdx.x] = 0;
            patch_keep[threadIdx.x] = 0;
        }
        __syncthreads();
        PatchesCursor<U> cursor(patches, uint32_t(chunk), threadIdx.x, blockDim.x);
        for (auto patch = cursor.next(); patch.index != FL_CHUNK; patch = cursor.next()) {
            const uint64_t pos = chunk * FL_CHUNK + patch.index;
            if (pos < offset + begin || pos >= offset + end) {
                continue;
            }
            const uint64_t row = pos - offset;
            const T value = all_invalid || (!Output && range.empty) ? T(0) : decode(patch.value);
            atomicOr(patch_bits + patch.index / 32, 1u << (patch.index % 32));
            if (!range.empty && range.keep(value)) {
                atomicOr(patch_keep + patch.index / 32, 1u << (patch.index % 32));
            }
            if constexpr (Output) {
                packed_predicate_store_value<SameWidth, Nullable>(value,
                                                                  sink->output,
                                                                  row,
                                                                  width,
                                                                  ss,
                                                                  ts,
                                                                  validity,
                                                                  bit_offset,
                                                                  all_invalid,
                                                                  error);
            }
        }
        __syncthreads();
    }

    // u8/u16/u32: INDEX(step, lane) makes each warp step one aligned row word.
    // u64 has 16 FastLanes lanes: pair steps s and s+32 in a warp. FL_ORDER[g+4]
    // == FL_ORDER[g]+1 puts its two half-warps in adjacent halves of the same word.
    constexpr uint32_t THREADS = LANES < 32 ? 32 : LANES;
    constexpr uint32_t STEPS = BITS == 64 ? 32 : BITS;
    // A group owns complete FastLanes lanes and disjoint steps. Small blocks
    // retain the lane-striding loop (u8 on the interpreter's 64-thread blocks).
    const uint32_t groups = max(1u, blockDim.x / THREADS);
    const uint32_t group = threadIdx.x / THREADS;
    const uint64_t chunk_start = chunk * FL_CHUNK;
    const uint32_t first = uint32_t(min(uint64_t(FL_CHUNK), max(chunk_start, offset + begin) - chunk_start));
    const uint32_t last = uint32_t(min(uint64_t(FL_CHUNK), max(chunk_start, offset + end) - chunk_start));
    for (uint32_t t = threadIdx.x % THREADS; t < THREADS; t += blockDim.x) {
        const uint32_t lane = t % LANES;
        const uint32_t first_step = BITS == 64 ? (t / 16) * 32 : 0;
        const U *packed = input + chunk * LANES * bw;
        const U mask = bw ? U(U(~U(0)) >> (BITS - bw)) : U(0);
        for (uint32_t s = group; s < STEPS; s += groups) {
            const uint32_t step = first_step + s;
            const uint32_t index = INDEX(step, lane);
            U value = 0;
            if (bw && !all_invalid && (Output || !range.empty)) {
                const uint32_t bit = step * bw, word = bit / BITS, shift = bit % BITS;
                value = U(packed[word * LANES + lane] >> shift);
                if (shift && shift + bw > BITS) {
                    value = U(value | U(packed[(word + 1) * LANES + lane] << (BITS - shift)));
                }
                value &= mask;
            }
            // Decode only visible, unpatched rows: interpreter scalar ops (DICT) index
            // shared memory, and a sliced-away or patched placeholder need not be a valid code.
            const uint64_t pos = chunk_start + index;
            const uint32_t patched_word = patched ? patch_bits[index / 32] : 0;
            const bool visible = index >= first && index < last && !(patched_word & (1u << (index % 32)));
            const T decoded = !visible || all_invalid || (!Output && range.empty) ? T(0) : decode(value);
            uint32_t votes = __ballot_sync(0xffffffffu, visible && !range.empty && range.keep(decoded));
            if constexpr (Output) {
                if (visible) {
                    packed_predicate_store_value<SameWidth, Nullable>(decoded,
                                                                      sink->output,
                                                                      pos - offset,
                                                                      width,
                                                                      ss,
                                                                      ts,
                                                                      validity,
                                                                      bit_offset,
                                                                      all_invalid,
                                                                      error);
                }
            }
            if ((t % 32) == 0) {
                // Patched placeholders did not vote or reach decode above.
                if (patched) {
                    votes |= patch_keep[index / 32];
                }
                packed_predicate_emit<Nullable>(sink, pos, votes, offset, begin, end, validity, bit_offset);
            }
        }
    }
    // Interpreter blocks reuse the exception words for the next encoded chunk.
    if (patched) {
        __syncthreads();
    }
}

template <typename U, typename T, typename Decode>
__device__ void packed_predicate(const U *input,
                                 uint32_t bw,
                                 const GPUPatches &patches,
                                 uint64_t chunk,
                                 uint64_t offset,
                                 uint64_t begin,
                                 uint64_t end,
                                 FusedCarrierSink *sink,
                                 uint32_t width,
                                 bool ss,
                                 bool ts,
                                 const uint8_t *validity,
                                 uint64_t bit_offset,
                                 bool all_invalid,
                                 uint32_t *error,
                                 PackedPredicateScratch &scratch,
                                 Decode decode) {
    // Resolve the common same-width projection once, including patch stores.
    // Other casts keep the existing checked store and overflow reporting.
#define PREDICATE(O, S, N)                                                                                   \
    packed_predicate_chunk<U, T, O, S, N>(input,                                                             \
                                          bw,                                                                \
                                          patches,                                                           \
                                          chunk,                                                             \
                                          offset,                                                            \
                                          begin,                                                             \
                                          end,                                                               \
                                          sink,                                                              \
                                          width,                                                             \
                                          ss,                                                                \
                                          ts,                                                                \
                                          validity,                                                          \
                                          bit_offset,                                                        \
                                          all_invalid,                                                       \
                                          error,                                                             \
                                          scratch,                                                           \
                                          decode)
#define PREDICATE_VALIDITY(O, S)                                                                             \
    if (validity) {                                                                                          \
        PREDICATE(O, S, true);                                                                               \
    } else {                                                                                                 \
        PREDICATE(O, S, false);                                                                              \
    }
    if (!sink->output) {
        PREDICATE_VALIDITY(false, false);
    } else if ((width & 255) == sizeof(T) && ss == ts) {
        PREDICATE_VALIDITY(true, true);
    } else {
        PREDICATE_VALIDITY(true, false);
    }
#undef PREDICATE_VALIDITY
#undef PREDICATE
}
