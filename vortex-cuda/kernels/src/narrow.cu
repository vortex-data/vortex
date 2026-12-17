// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "bit_unpack.cuh"
#include "patches.cuh"
#include "types.cuh"
#include <type_traits>

#include "narrow.cuh"
#include "packed_predicate.cuh"

template <typename U>
__device__ U dictionary_value(const U *input, uint64_t pos, uint32_t bw);

template <typename U>
__device__ inline U
fused_packed_patched(const void *input, uint64_t pos, uint32_t bw, const GPUPatches *patches) {
    U value = dictionary_value(reinterpret_cast<const U *>(input), pos, bw);
    if (patches && patches->chunk_offsets) {
        PatchesCursor<U> cursor(*patches, uint32_t(pos / FL_CHUNK), 0, 1);
        auto patch = cursor.next();
        while (patch.index < pos % FL_CHUNK) {
            patch = cursor.next();
        }
        if (patch.index == pos % FL_CHUNK) {
            value = patch.value;
        }
    }
    return value;
}
__device__ inline uint64_t
fused_packed_width(const void *input, uint32_t width, uint64_t pos, uint32_t bw, const GPUPatches *patches) {
    switch (width) {
    case 1:
        return fused_packed_patched<uint8_t>(input, pos, bw, patches);
    case 2:
        return fused_packed_patched<uint16_t>(input, pos, bw, patches);
    case 4:
        return fused_packed_patched<uint32_t>(input, pos, bw, patches);
    default:
        return fused_packed_patched<uint64_t>(input, pos, bw, patches);
    }
}

__device__ uint64_t narrow_index(const uint8_t *p, uint64_t row, uint32_t width) {
    switch (width) {
    case 1:
        return reinterpret_cast<const uint8_t *>(p)[row];
    case 2:
        return reinterpret_cast<const uint16_t *>(p)[row];
    case 4:
        return reinterpret_cast<const uint32_t *>(p)[row];
    default:
        return reinterpret_cast<const uint64_t *>(p)[row];
    }
}

template <typename U>
__device__ void store_selected_value(U value,
                                     bool valid,
                                     FusedCarrierSink *sink,
                                     uint64_t rank,
                                     uint32_t width,
                                     bool ss,
                                     bool ts,
                                     uint32_t *error) {
    if (rank < fused_compact_count(sink)) {
        store_carrier(valid ? value : U(0),
                      sink->output,
                      rank,
                      width & 255,
                      ss,
                      ts,
                      nullptr,
                      0,
                      false,
                      error);
    }
}

template <typename U, CarrierStrategy Strategy>
__device__ void narrow_values(const U *input,
                              const uint8_t *indices,
                              uint32_t index_width,
                              uint64_t count,
                              uint64_t offset,
                              uint64_t len,
                              U base,
                              U multiplier,
                              uint32_t mode,
                              uint8_t *out,
                              uint32_t width,
                              bool source_signed,
                              bool target_signed,
                              const uint8_t *validity,
                              uint64_t bit_offset,
                              bool all_invalid,
                              uint32_t *error) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        const uint64_t per_block = ((len + gridDim.x - 1) / gridDim.x + 31) / 32 * 32;
        const uint64_t begin = min(len, uint64_t(blockIdx.x) * per_block);
        if (narrow_positions(
                out,
                width,
                begin,
                min(len, begin + per_block),
                [&](uint64_t row, uint32_t rank) {
                    auto *sink = reinterpret_cast<FusedCarrierSink *>(out);
                    const bool valid =
                        !all_invalid &&
                        (!validity || ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1));
                    U value = 0;
                    if (valid) {
                        if (mode == 1) {
                            value = U(uint64_t(base) + uint64_t(multiplier) * uint64_t(U(row + offset)));
                        } else if (mode == 3) {
                            const uint64_t code = narrow_index(indices, row, index_width);
                            if (code >= count) {
                                atomicExch(error, 1u);
                            } else {
                                value = input[code];
                            }
                        } else {
                            value = U(input[row + offset] + base);
                        }
                    }
                    store_selected_value(value,
                                         valid,
                                         sink,
                                         rank,
                                         width,
                                         source_signed,
                                         target_signed,
                                         error);
                })) {
            return;
        }
    }
    if constexpr (Strategy == CarrierStrategy::Full) {
        const uint64_t per_block = ((len + gridDim.x - 1) / gridDim.x + 31) / 32 * 32;
        const uint64_t begin = min(len, uint64_t(blockIdx.x) * per_block);
        if (narrow_full_compact<U, Strategy>(
                out,
                width,
                begin,
                min(len, begin + per_block),
                source_signed,
                target_signed,
                validity,
                bit_offset,
                all_invalid,
                error,
                [&](uint64_t row) {
                    if (mode == 1) {
                        return U(uint64_t(base) + uint64_t(multiplier) * uint64_t(U(row + offset)));
                    }
                    if (mode == 3) {
                        const uint64_t code = narrow_index(indices, row, index_width);
                        if (code >= count) {
                            atomicExch(error, 1u);
                            return U(0);
                        }
                        return input[code];
                    }
                    return U(input[row + offset] + base);
                })) {
            return;
        }
    }
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < len;
         row += uint64_t(blockDim.x) * gridDim.x) {
        U value = 0;
        bool valid = !all_invalid &&
                     (!validity || ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1));
        if (valid) {
            if (mode == 1) {
                value = U(uint64_t(base) + uint64_t(multiplier) * uint64_t(U(row + offset)));
            } else if (mode == 3) {
                uint64_t index = narrow_index(indices, row, index_width);
                if (index >= count) {
                    atomicExch(error, 1u);
                } else {
                    value = input[index];
                }
            } else {
                value = U(input[row + offset] + base);
            }
        }
        store_carrier(value,
                      out,
                      row,
                      width,
                      source_signed,
                      target_signed,
                      validity,
                      bit_offset,
                      all_invalid,
                      error);
    }
}
// All Delta producers use 128 threads: 8/4/2/1 adjacent threads per u64/u32/u16/u8
// lane. Each thread owns eight rows; a segmented warp scan supplies its group carry.
// The prefix needs no shared sums; one shared chunk coalesces the final stores.
template <typename U, CarrierStrategy Strategy>
__device__ void delta_prefix_store(U (&local)[8],
                                   const U *bases,
                                   uint32_t bases_bw,
                                   uint64_t bases_offset,
                                   U bases_reference,
                                   uint8_t *out,
                                   uint64_t offset,
                                   uint64_t values_len,
                                   uint32_t width,
                                   bool source_signed,
                                   bool target_signed,
                                   const uint8_t *validity,
                                   uint64_t bit_offset,
                                   bool all_invalid,
                                   uint32_t *error,
                                   const uint8_t *ends,
                                   uint32_t ends_width,
                                   uint64_t run_offset,
                                   uint64_t output_len) {
    constexpr uint32_t LANES = FL_LANES<U>;
    constexpr uint32_t GROUPS = 128 / LANES;
    const uint32_t lane = threadIdx.x / GROUPS;
    const uint32_t group = threadIdx.x % GROUPS;
    U sum = 0;
#pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        sum = U(sum + local[row]);
        local[row] = sum;
    }
    U prefix = sum;
#pragma unroll
    for (uint32_t step = 1; step < GROUPS; step *= 2) {
        U previous;
        if constexpr (sizeof(U) <= 4) {
            previous = U(__shfl_up_sync(0xffffffffu, uint32_t(prefix), step, GROUPS));
        } else {
            previous = U(__shfl_up_sync(0xffffffffu, static_cast<unsigned long long>(prefix), step, GROUPS));
        }
        if (group >= step) {
            prefix = U(prefix + previous);
        }
    }
    const uint64_t base_index = uint64_t(blockIdx.x) * LANES + lane;
    const U base = bases_bw == ~uint32_t(0) ? bases[base_index]
                                            : dictionary_value(bases, base_index + bases_offset, bases_bw);
    U carry = U(base + bases_reference + U(prefix - sum));
    // Prefix lanes have a transposed scatter pattern. Stage one chunk, then let
    // adjacent threads write adjacent output rows (including expanded RunEnd rows).
    __shared__ U decoded[FL_CHUNK];
#pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        const uint32_t i = INDEX(group * 8 + row, lane);
        const uint32_t natural = (i % 16) * 64 + FL_ORDER[(i / 16) % 8] * 8 + i / 128;
        decoded[natural] = U(carry + local[row]);
    }
    __syncthreads();
    const uint64_t chunk_start = uint64_t(blockIdx.x) * FL_CHUNK;
    const uint64_t first = max(chunk_start, offset);
    const uint64_t last = min(chunk_start + FL_CHUNK, offset + values_len);
    if (first >= last) {
        return;
    }
    if (!ends) {
        if (narrow_full_compact<U, Strategy>(
                out,
                width,
                first - offset,
                last - offset,
                source_signed,
                target_signed,
                validity,
                bit_offset,
                all_invalid,
                error,
                [&](uint64_t row) { return decoded[row + offset - chunk_start]; })) {
            return;
        }
        for (uint64_t pos = first + threadIdx.x; pos < last; pos += blockDim.x) {
            store_carrier(decoded[pos - chunk_start],
                          out,
                          pos - offset,
                          width,
                          source_signed,
                          target_signed,
                          validity,
                          bit_offset,
                          all_invalid,
                          error);
        }
        return;
    }
    const uint64_t first_run = first - offset;
    const uint64_t last_run = last - offset;
    for (uint64_t run = first_run + threadIdx.x; run < last_run; run += blockDim.x) {
        const uint64_t begin = run ? narrow_index(ends, run - 1, ends_width) : 0;
        if (narrow_index(ends, run, ends_width) < begin) {
            atomicExch(error, 1u);
        }
    }
    uint64_t begin = first_run ? narrow_index(ends, first_run - 1, ends_width) : 0;
    uint64_t end = narrow_index(ends, last_run - 1, ends_width);
    begin = begin < run_offset ? 0 : min(begin - run_offset, output_len);
    end = end < run_offset ? 0 : min(end - run_offset, output_len);
    if (narrow_full_compact<U, Strategy>(out,
                                         width,
                                         begin,
                                         end,
                                         source_signed,
                                         target_signed,
                                         validity,
                                         bit_offset,
                                         all_invalid,
                                         error,
                                         [&](uint64_t row) {
                                             uint64_t lo = first_run, hi = last_run;
                                             while (lo < hi) {
                                                 const uint64_t mid = lo + (hi - lo) / 2;
                                                 if (narrow_index(ends, mid, ends_width) <=
                                                     row + run_offset) {
                                                     lo = mid + 1;
                                                 } else {
                                                     hi = mid;
                                                 }
                                             }
                                             if (lo == last_run) {
                                                 atomicExch(error, 1u);
                                                 return U(0);
                                             }
                                             return decoded[lo + offset - chunk_start];
                                         })) {
        return;
    }
    // Short runs would make every cursor traverse most endpoints in this chunk.
    // Assign those runs to threads instead; reserve coalesced output for long runs.
    if ((end - begin) / (last_run - first_run) < blockDim.x) {
        for (uint64_t run = first_run + threadIdx.x; run < last_run; run += blockDim.x) {
            uint64_t run_begin = run ? narrow_index(ends, run - 1, ends_width) : 0;
            uint64_t run_end = narrow_index(ends, run, ends_width);
            if (run_end < run_begin) {
                atomicExch(error, 1u);
                continue;
            }
            run_begin = run_begin < run_offset ? 0 : min(run_begin - run_offset, output_len);
            run_end = run_end < run_offset ? 0 : min(run_end - run_offset, output_len);
            for (uint64_t row = run_begin; row < run_end; ++row) {
                store_carrier(decoded[run + offset - chunk_start],
                              out,
                              row,
                              width,
                              source_signed,
                              target_signed,
                              validity,
                              bit_offset,
                              all_invalid,
                              error);
            }
        }
        return;
    }
    // Each thread's output positions increase monotonically. One binary search
    // seeds its run cursor, followed by forward-only comparisons on later rows.
    uint64_t lo = first_run, hi = last_run;
    const uint64_t seed = begin + threadIdx.x + run_offset;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (narrow_index(ends, mid, ends_width) <= seed) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    uint64_t run = lo;
    for (uint64_t row = begin + threadIdx.x; row < end; row += blockDim.x) {
        while (run < last_run && narrow_index(ends, run, ends_width) <= row + run_offset) {
            ++run;
        }
        if (run == last_run) {
            atomicExch(error, 1u);
            continue;
        }
        store_carrier(decoded[run + offset - chunk_start],
                      out,
                      row,
                      width,
                      source_signed,
                      target_signed,
                      validity,
                      bit_offset,
                      all_invalid,
                      error);
    }
}

// Reconstruct only a selected value's lane prefix. Dependency deltas still
// contribute even when their own rows fail the predicate or their codes are null.
template <typename U, typename Fetch>
__device__ bool delta_positional(const U *bases,
                                 uint32_t bases_bw,
                                 uint64_t bases_offset,
                                 U bases_reference,
                                 uint8_t *out,
                                 uint64_t offset,
                                 uint64_t len,
                                 uint32_t width,
                                 bool ss,
                                 bool ts,
                                 const uint8_t *validity,
                                 uint64_t bo,
                                 bool ai,
                                 uint32_t *error,
                                 const uint8_t *ends,
                                 uint32_t ends_width,
                                 uint64_t run_offset,
                                 uint64_t output_len,
                                 Fetch fetch) {
    // Delta launch geometry counts encoded chunks, including slices and RunEnd values.
    // Partition the logical output among those same blocks without classifying it.
    const uint64_t rows = ends ? output_len : len;
    const uint64_t per_block = ((rows + gridDim.x - 1) / gridDim.x + 31) / 32 * 32;
    const uint64_t begin = min(rows, uint64_t(blockIdx.x) * per_block);
    const uint64_t end = min(rows, begin + per_block);
    return narrow_positions(out, width, begin, end, [&](uint64_t row, uint32_t rank) {
        const bool valid = !ai && (!validity || ((validity[(row + bo) / 8] >> ((row + bo) % 8)) & 1));
        U value = 0;
        if (valid) {
            uint64_t logical = row;
            if (ends) {
                uint64_t lo = 0, hi = len;
                while (lo < hi) {
                    const uint64_t mid = lo + (hi - lo) / 2;
                    if (narrow_index(ends, mid, ends_width) <= row + run_offset) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if (lo == len) {
                    atomicExch(error, 1u);
                    return;
                }
                logical = lo;
            }
            const uint64_t pos = logical + offset;
            const uint32_t natural = pos % FL_CHUNK;
            const uint32_t transposed =
                natural / 64 + 16 * FL_ORDER[(natural % 64) / 8] + 128 * (natural % 8);
            constexpr uint32_t LANES = FL_LANES<U>;
            const uint32_t lane = transposed % LANES;
            const uint32_t last =
                transposed / 128 + 8 * FL_ORDER[(transposed % 128) / 16 & ~(LANES / 16 - 1)];
            const uint64_t base_index = pos / FL_CHUNK * LANES + lane;
            value =
                U((bases_bw == ~uint32_t(0) ? bases[base_index]
                                            : dictionary_value(bases, base_index + bases_offset, bases_bw)) +
                  bases_reference);
            for (uint32_t prefix = 0; prefix <= last; ++prefix) {
                value = U(value + fetch(pos / FL_CHUNK * FL_CHUNK + INDEX(prefix, lane)));
            }
        }
        store_selected_value(value,
                             valid,
                             reinterpret_cast<FusedCarrierSink *>(out),
                             rank,
                             width,
                             ss,
                             ts,
                             error);
    });
}

template <typename U, CarrierStrategy Strategy>
__device__ void narrow_delta(const U *deltas,
                             const U *bases,
                             uint32_t bases_bw,
                             uint64_t bases_offset,
                             U bases_reference,
                             uint8_t *out,
                             uint64_t offset,
                             uint64_t len,
                             uint32_t width,
                             bool ss,
                             bool ts,
                             const uint8_t *validity,
                             uint64_t bo,
                             bool ai,
                             uint32_t *error,
                             const uint8_t *ends,
                             uint32_t ends_width,
                             uint64_t run_offset,
                             uint64_t output_len) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        if (delta_positional(bases,
                             bases_bw,
                             bases_offset,
                             bases_reference,
                             out,
                             offset,
                             len,
                             width,
                             ss,
                             ts,
                             validity,
                             bo,
                             ai,
                             error,
                             ends,
                             ends_width,
                             run_offset,
                             output_len,
                             [&](uint64_t pos) { return deltas[pos]; })) {
            return;
        }
    }
    constexpr uint32_t GROUPS = 128 / FL_LANES<U>;
    const uint32_t lane = threadIdx.x / GROUPS;
    const uint32_t group = threadIdx.x % GROUPS;
    U local[8];
#pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        local[row] = deltas[uint64_t(blockIdx.x) * FL_CHUNK + INDEX(group * 8 + row, lane)];
    }
    delta_prefix_store<U, Strategy>(local,
                                    bases,
                                    bases_bw,
                                    bases_offset,
                                    bases_reference,
                                    out,
                                    offset,
                                    len,
                                    width,
                                    ss,
                                    ts,
                                    validity,
                                    bo,
                                    ai,
                                    error,
                                    ends,
                                    ends_width,
                                    run_offset,
                                    output_len);
}

// Cooperatively unpack only the code window consumed by this Delta block. The
// second chunk is needed only for an unaligned packed slice. Patches are applied
// before any gather, so even null code payloads retain the ordinary decoder's bits.
template <typename C>
__device__ void delta_dictionary_codes(const uint8_t *input,
                                       uint8_t *scratch,
                                       uint32_t bw,
                                       uint32_t offset,
                                       GPUPatches patches,
                                       uint32_t visible = FL_CHUNK) {
    C *out = reinterpret_cast<C *>(scratch);
    for (uint32_t part = 0; part < (offset + visible + FL_CHUNK - 1) / FL_CHUNK; ++part) {
        const uint32_t chunk = blockIdx.x + part;
        bit_unpack_block(reinterpret_cast<const C *>(input) + uint64_t(chunk) * FL_LANES<C> * bw,
                         out + part * FL_CHUNK,
                         C(0),
                         bw);
    }
    __syncthreads();
    for (uint32_t part = 0; part < (offset + visible + FL_CHUNK - 1) / FL_CHUNK; ++part) {
        PatchesCursor<C> cursor(patches, blockIdx.x + part, threadIdx.x, blockDim.x);
        auto patch = cursor.next();
        while (patch.index != FL_CHUNK) {
            if (patch.index < FL_CHUNK) {
                out[part * FL_CHUNK + patch.index] = patch.value;
            }
            patch = cursor.next();
        }
    }
    __syncthreads();
}

// Parallel unpack of the same FastLanes word/lane layout as the generated unpacker.
// Unlike lane-wise unpacking, all 128 threads participate in each packed chunk.
template <typename U>
__device__ U delta_unpack(const U *input, uint32_t lane, uint32_t row, uint32_t bw) {
    constexpr uint32_t BITS = sizeof(U) * 8;
    if (bw == 0) {
        return U(0);
    }
    uint32_t bit = row * bw;
    uint32_t word = bit / BITS;
    uint32_t shift = bit % BITS;
    U value = U(input[word * FL_LANES<U> + lane] >> shift);
    if (shift + bw > BITS) {
        value = U(value | U(input[(word + 1) * FL_LANES<U> + lane] << (BITS - shift)));
    }
    return U(value & U(U(~U(0)) >> (BITS - bw)));
}

// Random-access FastLanes lookup for a large dictionary which cannot fit in
// the dynamic interpreter's shared-memory table. The dictionary stays packed.
template <typename U>
__device__ U dictionary_value(const U *input, uint64_t pos, uint32_t bw) {
    constexpr uint32_t LANES = FL_LANES<U>;
    const uint32_t i = pos % FL_CHUNK;
    const uint32_t lane = i % LANES;
    const uint32_t row = i / 128 + 8 * FL_ORDER[(i % 128) / 16 & ~(LANES / 16 - 1)];
    return delta_unpack(input + (pos / FL_CHUNK) * LANES * bw, lane, row, bw);
}

__device__ uint64_t
lookup_index(const uint8_t *input, uint64_t pos, uint32_t width, uint32_t bw, uint64_t offset) {
    if (bw == ~uint32_t(0)) {
        return narrow_index(input, pos + offset, width);
    }
    switch (width) {
    case 1:
        return dictionary_value(reinterpret_cast<const uint8_t *>(input), pos + offset, bw);
    case 2:
        return dictionary_value(reinterpret_cast<const uint16_t *>(input), pos + offset, bw);
    case 4:
        return dictionary_value(reinterpret_cast<const uint32_t *>(input), pos + offset, bw);
    default:
        return dictionary_value(reinterpret_cast<const uint64_t *>(input), pos + offset, bw);
    }
}

// The dictionary children are already device-readable. Gather each delta straight into
// registers, then run the same lane prefix; there is no wide child or prefix output buffer.
template <typename U, CarrierStrategy Strategy>
__device__ void narrow_delta_dict(const U *values,
                                  const U *bases,
                                  uint32_t bases_bw,
                                  uint64_t bases_offset,
                                  U bases_reference,
                                  const uint8_t *codes,
                                  uint32_t code_width,
                                  uint64_t count,
                                  uint32_t codes_bw,
                                  uint32_t codes_offset,
                                  GPUPatches codes_patches,
                                  const uint8_t *code_ends,
                                  uint32_t ends_bw,
                                  uint32_t code_ends_width,
                                  uint64_t code_ends_offset,
                                  uint64_t num_code_runs,
                                  uint64_t code_run_offset,
                                  const uint8_t *codes_validity,
                                  uint64_t codes_bit_offset,
                                  bool codes_all_invalid,
                                  uint8_t *out,
                                  uint64_t offset,
                                  uint64_t len,
                                  uint32_t width,
                                  bool ss,
                                  bool ts,
                                  const uint8_t *validity,
                                  uint64_t bo,
                                  bool ai,
                                  uint32_t *error,
                                  const uint8_t *ends,
                                  uint32_t ends_width,
                                  uint64_t run_offset,
                                  uint64_t output_len) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        if (delta_positional(
                bases,
                bases_bw,
                bases_offset,
                bases_reference,
                out,
                offset,
                len,
                width,
                ss,
                ts,
                validity,
                bo,
                ai,
                error,
                ends,
                ends_width,
                run_offset,
                output_len,
                [&](uint64_t pos) {
                    const uint64_t bit = pos + codes_bit_offset;
                    const bool valid = !codes_all_invalid &&
                                       (!codes_validity || ((codes_validity[bit / 8] >> (bit % 8)) & 1));
                    uint64_t code_pos = pos;
                    if (num_code_runs) {
                        uint64_t lo = 0, hi = num_code_runs;
                        while (lo < hi) {
                            const uint64_t mid = lo + (hi - lo) / 2;
                            if (lookup_index(code_ends, mid, code_ends_width, ends_bw, code_ends_offset) <=
                                pos + code_run_offset) {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        if (lo == num_code_runs) {
                            atomicExch(error, 1u);
                            return U(0);
                        }
                        code_pos = lo;
                    }
                    if (!valid && count == 0) {
                        return U(0);
                    }
                    const uint64_t code = !valid ? 0
                                          : codes_bw == ~uint32_t(0)
                                              ? narrow_index(codes, code_pos + codes_offset, code_width)
                                              : fused_packed_width(codes,
                                                                   code_width,
                                                                   code_pos + codes_offset,
                                                                   codes_bw,
                                                                   &codes_patches);
                    if (code >= count) {
                        atomicExch(error, 1u);
                        return U(0);
                    }
                    return values[code];
                })) {
            return;
        }
    }
    __shared__ uint32_t packed_codes[FL_CHUNK * 2];
    const uint8_t *code_input = codes;
    if (codes_bw != ~uint32_t(0) && num_code_runs == 0) {
        auto *scratch = reinterpret_cast<uint8_t *>(packed_codes);
        switch (code_width) {
        case 1:
            delta_dictionary_codes<uint8_t>(codes, scratch, codes_bw, codes_offset, codes_patches);
            break;
        case 2:
            delta_dictionary_codes<uint16_t>(codes, scratch, codes_bw, codes_offset, codes_patches);
            break;
        case 4:
            delta_dictionary_codes<uint32_t>(codes, scratch, codes_bw, codes_offset, codes_patches);
            break;
        }
        code_input = scratch;
    }
    constexpr uint32_t GROUPS = 128 / FL_LANES<U>;
    const uint32_t lane = threadIdx.x / GROUPS;
    const uint32_t group = threadIdx.x % GROUPS;
    U local[8];
    uint64_t code_run = 0;
    // Use bounded searches for short runs, including sliced endpoint tables whose
    // absolute endpoint origin says nothing about their average run length.
    const bool long_code_runs =
        num_code_runs == 1 ||
        (num_code_runs > 1 &&
         (lookup_index(code_ends, num_code_runs - 1, code_ends_width, ends_bw, code_ends_offset) -
          lookup_index(code_ends, 0, code_ends_width, ends_bw, code_ends_offset)) /
                 (num_code_runs - 1) >=
             blockDim.x);
    if (num_code_runs && long_code_runs) {
        const uint64_t first = uint64_t(blockIdx.x) * FL_CHUNK + INDEX(group * 8, lane) + code_run_offset;
        uint64_t lo = 0, hi = num_code_runs;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (lookup_index(code_ends, mid, code_ends_width, ends_bw, code_ends_offset) <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        code_run = lo;
    }
#pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        const uint64_t pos = uint64_t(blockIdx.x) * FL_CHUNK + INDEX(group * 8 + row, lane);
        const uint64_t bit = pos + codes_bit_offset;
        const bool valid =
            !codes_all_invalid && (!codes_validity || ((codes_validity[bit / 8] >> (bit % 8)) & 1));
        // CPU Dictionary take replaces null codes with zero before gathering. Entry zero
        // still contributes to the prefix, even though this delta's output is null.
        const uint64_t code_pos = codes_bw == ~uint32_t(0) ? pos : pos % FL_CHUNK + codes_offset;
        uint64_t index = 0;
        if (num_code_runs) {
            // A table-wide average can hide a dense singleton region. Bound each
            // cursor walk even when the heuristic selected long runs.
            uint32_t advances = 0;
            while (long_code_runs && code_run < num_code_runs && advances < 8 &&
                   lookup_index(code_ends, code_run, code_ends_width, ends_bw, code_ends_offset) <=
                       pos + code_run_offset) {
                ++code_run;
                ++advances;
            }
            if (!long_code_runs ||
                (code_run < num_code_runs &&
                 lookup_index(code_ends, code_run, code_ends_width, ends_bw, code_ends_offset) <=
                     pos + code_run_offset)) {
                uint64_t lo = long_code_runs ? code_run + 1 : 0, hi = num_code_runs;
                while (lo < hi) {
                    const uint64_t mid = lo + (hi - lo) / 2;
                    if (lookup_index(code_ends, mid, code_ends_width, ends_bw, code_ends_offset) <=
                        pos + code_run_offset) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                code_run = lo;
            }
            if (code_run == num_code_runs) {
                atomicExch(error, 1u);
            } else if (valid) {
                index = lookup_index(codes, code_run, code_width, codes_bw, codes_offset);
            }
        } else if (valid) {
            index = narrow_index(code_input, code_pos, code_width);
        }
        local[row] = 0;
        // An empty dictionary is legal when every code is null. There is no entry
        // zero to gather; keep the null payload zero without reporting an index error.
        if (!valid && count == 0) {
            continue;
        }
        if (index >= count) {
            atomicExch(error, 1u);
        } else {
            local[row] = values[index];
        }
    }
    delta_prefix_store<U, Strategy>(local,
                                    bases,
                                    bases_bw,
                                    bases_offset,
                                    bases_reference,
                                    out,
                                    offset,
                                    len,
                                    width,
                                    ss,
                                    ts,
                                    validity,
                                    bo,
                                    ai,
                                    error,
                                    ends,
                                    ends_width,
                                    run_offset,
                                    output_len);
}

template <typename U, CarrierStrategy Strategy>
__device__ void narrow_dict(const U *values,
                            uint32_t values_bw,
                            uint64_t values_offset,
                            uint64_t count,
                            const uint8_t *codes,
                            uint32_t code_width,
                            uint32_t codes_bw,
                            uint32_t codes_offset,
                            GPUPatches codes_patches,
                            uint8_t *out,
                            uint64_t len,
                            uint32_t width,
                            bool ss,
                            bool ts,
                            const uint8_t *validity,
                            uint64_t bo,
                            bool ai,
                            uint32_t *error) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        if (narrow_positions(
                out,
                width,
                uint64_t(blockIdx.x) * FL_CHUNK,
                min(len, (uint64_t(blockIdx.x) + 1) * FL_CHUNK),
                [&](uint64_t row, uint32_t rank) {
                    const bool valid =
                        !ai && (!validity || ((validity[(row + bo) / 8] >> ((row + bo) % 8)) & 1));
                    U value = 0;
                    if (valid) {
                        const uint64_t code = codes_bw == ~uint32_t(0)
                                                  ? narrow_index(codes, row + codes_offset, code_width)
                                                  : fused_packed_width(codes,
                                                                       code_width,
                                                                       row + codes_offset,
                                                                       codes_bw,
                                                                       &codes_patches);
                        if (code >= count) {
                            atomicExch(error, 1u);
                        } else {
                            value = values_bw == ~uint32_t(0)
                                        ? values[code]
                                        : dictionary_value(values, code + values_offset, values_bw);
                        }
                    }
                    store_selected_value(value,
                                         valid,
                                         reinterpret_cast<FusedCarrierSink *>(out),
                                         rank,
                                         width,
                                         ss,
                                         ts,
                                         error);
                })) {
            return;
        }
    }
    if ((width & 256) && code_width == 8) {
        const uint64_t first = uint64_t(blockIdx.x) * FL_CHUNK;
        if (narrow_full_compact<U, Strategy>(
                out,
                width,
                first,
                min(len, first + FL_CHUNK),
                ss,
                ts,
                validity,
                bo,
                ai,
                error,
                [&](uint64_t row) {
                    const uint64_t code = codes_bw == ~uint32_t(0)
                                              ? narrow_index(codes, row + codes_offset, code_width)
                                              : fused_packed_width(codes,
                                                                   code_width,
                                                                   row + codes_offset,
                                                                   codes_bw,
                                                                   &codes_patches);
                    if (code >= count) {
                        atomicExch(error, 1u);
                        return U(0);
                    }
                    return values_bw == ~uint32_t(0)
                               ? values[code]
                               : dictionary_value(values, code + values_offset, values_bw);
                })) {
            return;
        }
        for (uint32_t i = threadIdx.x; i < FL_CHUNK; i += blockDim.x) {
            const uint64_t row = uint64_t(blockIdx.x) * FL_CHUNK + i;
            if (row >= len) {
                continue;
            }
            const bool valid = !ai && (!validity || ((validity[(row + bo) / 8] >> ((row + bo) % 8)) & 1));
            U value = 0;
            if (valid) {
                const uint64_t code =
                    codes_bw == ~uint32_t(0)
                        ? narrow_index(codes, row + codes_offset, code_width)
                        : fused_packed_width(codes, code_width, row + codes_offset, codes_bw, &codes_patches);
                if (code >= count) {
                    atomicExch(error, 1u);
                } else {
                    value = values_bw == ~uint32_t(0)
                                ? values[code]
                                : dictionary_value(values, code + values_offset, values_bw);
                }
            }
            store_carrier(value, out, row, width, ss, ts, validity, bo, ai, error);
        }
        return;
    }
    __shared__ uint32_t unpacked[FL_CHUNK * 2];
    auto *scratch = reinterpret_cast<uint8_t *>(unpacked);
    const uint32_t visible = uint32_t(min(uint64_t(FL_CHUNK), len - uint64_t(blockIdx.x) * FL_CHUNK));
    switch (code_width) {
    case 1:
        delta_dictionary_codes<uint8_t>(codes, scratch, codes_bw, codes_offset, codes_patches, visible);
        break;
    case 2:
        delta_dictionary_codes<uint16_t>(codes, scratch, codes_bw, codes_offset, codes_patches, visible);
        break;
    case 4:
        delta_dictionary_codes<uint32_t>(codes, scratch, codes_bw, codes_offset, codes_patches, visible);
        break;
    }
    const uint64_t first = uint64_t(blockIdx.x) * FL_CHUNK;
    if (narrow_full_compact<U, Strategy>(
            out,
            width,
            first,
            min(len, first + FL_CHUNK),
            ss,
            ts,
            validity,
            bo,
            ai,
            error,
            [&](uint64_t row) {
                const uint64_t code = narrow_index(scratch, row - first + codes_offset, code_width);
                if (code >= count) {
                    atomicExch(error, 1u);
                    return U(0);
                }
                return values_bw == ~uint32_t(0) ? values[code]
                                                 : dictionary_value(values, code + values_offset, values_bw);
            })) {
        return;
    }
    for (uint32_t i = threadIdx.x; i < FL_CHUNK; i += blockDim.x) {
        const uint64_t row = uint64_t(blockIdx.x) * FL_CHUNK + i;
        if (row >= len) {
            break;
        }
        const bool valid = !ai && (!validity || ((validity[(row + bo) / 8] >> ((row + bo) % 8)) & 1));
        U value = 0;
        if (valid) {
            const uint64_t index = narrow_index(scratch, i + codes_offset, code_width);
            if (index >= count) {
                atomicExch(error, 1u);
            } else {
                value = values_bw == ~uint32_t(0)
                            ? values[index]
                            : dictionary_value(values, index + values_offset, values_bw);
            }
        }
        store_carrier(value, out, row, width, ss, ts, validity, bo, ai, error);
    }
}

#define GENERATE_DICT(suffix, U, Strategy)                                                                   \
    extern "C" __global__ void narrow_dict_##suffix(const U *values,                                         \
                                                    uint32_t vbw,                                            \
                                                    uint64_t voff,                                           \
                                                    uint64_t count,                                          \
                                                    const uint8_t *codes,                                    \
                                                    uint32_t cw,                                             \
                                                    uint32_t cbw,                                            \
                                                    uint32_t coff,                                           \
                                                    GPUPatches patches,                                      \
                                                    uint8_t *out,                                            \
                                                    uint64_t len,                                            \
                                                    uint32_t width,                                          \
                                                    bool ss,                                                 \
                                                    bool ts,                                                 \
                                                    const uint8_t *validity,                                 \
                                                    uint64_t bo,                                             \
                                                    bool ai,                                                 \
                                                    uint32_t *error) {                                       \
        narrow_dict<U, Strategy>(values,                                                                     \
                                 vbw,                                                                        \
                                 voff,                                                                       \
                                 count,                                                                      \
                                 codes,                                                                      \
                                 cw,                                                                         \
                                 cbw,                                                                        \
                                 coff,                                                                       \
                                 patches,                                                                    \
                                 out,                                                                        \
                                 len,                                                                        \
                                 width,                                                                      \
                                 ss,                                                                         \
                                 ts,                                                                         \
                                 validity,                                                                   \
                                 bo,                                                                         \
                                 ai,                                                                         \
                                 error);                                                                     \
    }
#define GENERATE_DICT_VARIANTS(suffix, U)                                                                    \
    GENERATE_DICT(suffix, U, CarrierStrategy::Lean)                                                          \
    GENERATE_DICT(suffix##_full, U, CarrierStrategy::Full)                                                   \
    GENERATE_DICT(suffix##_positional, U, CarrierStrategy::Positional)
FOR_EACH_UNSIGNED_INT(GENERATE_DICT_VARIANTS)
#undef GENERATE_DICT_VARIANTS
#undef GENERATE_DICT
template <typename U, bool Shifted, CarrierStrategy Strategy>
__device__ void narrow_delta_bitpacked(const U *input,
                                       const U *bases,
                                       uint32_t bases_bw,
                                       uint64_t bases_offset,
                                       U bases_reference,
                                       GPUPatches patches,
                                       uint32_t bw,
                                       uint32_t packed_offset,
                                       uint8_t *out,
                                       uint64_t offset,
                                       uint64_t len,
                                       uint32_t width,
                                       bool ss,
                                       bool ts,
                                       const uint8_t *validity,
                                       uint64_t bo,
                                       bool ai,
                                       uint32_t *error,
                                       const uint8_t *ends,
                                       uint32_t ends_width,
                                       uint64_t run_offset,
                                       uint64_t output_len) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        if (delta_positional(
                bases,
                bases_bw,
                bases_offset,
                bases_reference,
                out,
                offset,
                len,
                width,
                ss,
                ts,
                validity,
                bo,
                ai,
                error,
                ends,
                ends_width,
                run_offset,
                output_len,
                [&](uint64_t pos) {
                    return fused_packed_patched<U>(input, pos + (Shifted ? packed_offset : 0), bw, &patches);
                })) {
            return;
        }
    }
    constexpr uint32_t LANES = FL_LANES<U>;
    constexpr uint32_t GROUPS = 128 / LANES;
    __shared__ U values[FL_CHUNK * (Shifted ? 2 : 1)];
    const uint32_t chunk = blockIdx.x;
    const uint32_t lane = threadIdx.x / GROUPS;
    const uint32_t group = threadIdx.x % GROUPS;
    for (uint32_t part = 0; part < (Shifted ? 2 : 1); ++part) {
#pragma unroll
        for (uint32_t row = 0; row < 8; ++row) {
            uint32_t prefix_row = group * 8 + row;
            values[part * FL_CHUNK + INDEX(prefix_row, lane)] =
                delta_unpack(input + uint64_t(chunk + part) * LANES * bw, lane, prefix_row, bw);
        }
    }
    __syncthreads();
    for (uint32_t part = 0; part < (Shifted ? 2 : 1); ++part) {
        PatchesCursor<U> cursor(patches, chunk + part, threadIdx.x, blockDim.x);
        auto patch = cursor.next();
        while (patch.index != FL_CHUNK) {
            if (patch.index < FL_CHUNK) {
                values[part * FL_CHUNK + patch.index] = patch.value;
            }
            patch = cursor.next();
        }
    }
    __syncthreads();
    U local[8];
#pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        local[row] = values[(Shifted ? packed_offset : 0) + INDEX(group * 8 + row, lane)];
    }
    delta_prefix_store<U, Strategy>(local,
                                    bases,
                                    bases_bw,
                                    bases_offset,
                                    bases_reference,
                                    out,
                                    offset,
                                    len,
                                    width,
                                    ss,
                                    ts,
                                    validity,
                                    bo,
                                    ai,
                                    error,
                                    ends,
                                    ends_width,
                                    run_offset,
                                    output_len);
}

// Fixed target types keep width, sign and validity dispatch outside the row loop.
template <typename U, typename O>
__device__ void
narrow_bitpacked_fixed_store(const U *values, uint8_t *out, uint64_t offset, uint64_t len, uint32_t *error) {
    for (uint32_t i = threadIdx.x; i < FL_CHUNK; i += blockDim.x) {
        const uint64_t pos = uint64_t(blockIdx.x) * FL_CHUNK + i;
        if (pos >= offset && pos - offset < len) {
            if constexpr (sizeof(U) == sizeof(O)) {
                reinterpret_cast<U *>(out)[pos - offset] = values[i];
            } else {
                narrow_store(values[i], std::is_signed_v<O>, reinterpret_cast<O *>(out), pos - offset, error);
            }
        }
    }
}

template <typename U, CarrierStrategy Strategy>
__device__ void narrow_bitpacked_fast(const U *input,
                                      uint8_t *out,
                                      U reference,
                                      GPUPatches patches,
                                      uint32_t bw,
                                      uint64_t offset,
                                      uint64_t len,
                                      uint32_t width,
                                      bool ss,
                                      bool ts,
                                      const uint8_t *validity,
                                      uint64_t bo,
                                      bool ai,
                                      uint32_t *error) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        const uint64_t begin = max(uint64_t(blockIdx.x) * FL_CHUNK, offset) - offset;
        const uint64_t end = max(offset, min((uint64_t(blockIdx.x) + 1) * FL_CHUNK, offset + len)) - offset;
        if (narrow_positions(out, width, begin, end, [&](uint64_t row, uint32_t rank) {
                const bool valid = !ai && (!validity || ((validity[(row + bo) / 8] >> ((row + bo) % 8)) & 1));
                const U value =
                    valid ? U(fused_packed_patched<U>(input, row + offset, bw, &patches) + reference) : U(0);
                store_selected_value(value,
                                     valid,
                                     reinterpret_cast<FusedCarrierSink *>(out),
                                     rank,
                                     width,
                                     ss,
                                     ts,
                                     error);
            })) {
            return;
        }
    }
    __shared__ union {
        U values[FL_CHUNK];
        PackedPredicateScratch predicate;
    } scratch;
    if constexpr (Strategy == CarrierStrategy::Lean) {
        if (width & 256) {
            auto *sink = reinterpret_cast<FusedCarrierSink *>(out);
            if (sink->mode == 1) {
                packed_predicate<U, U>(input,
                                       bw,
                                       patches,
                                       blockIdx.x,
                                       offset,
                                       0,
                                       len,
                                       sink,
                                       width,
                                       ss,
                                       ts,
                                       validity,
                                       bo,
                                       ai,
                                       error,
                                       scratch.predicate,
                                       [=](U value) { return U(value + reference); });
                return;
            }
        }
    }
    U *values = scratch.values;
    for (uint32_t i = threadIdx.x; i < FL_CHUNK; i += blockDim.x) {
        values[i] = U(dictionary_value(input, uint64_t(blockIdx.x) * FL_CHUNK + i, bw) + reference);
    }
    __syncthreads();
    PatchesCursor<U> cursor(patches, blockIdx.x, threadIdx.x, blockDim.x);
    auto patch = cursor.next();
    while (patch.index != FL_CHUNK) {
        values[patch.index] = U(patch.value + reference);
        patch = cursor.next();
    }
    __syncthreads();
    const uint64_t start = uint64_t(blockIdx.x) * FL_CHUNK;
    const uint64_t first = max(start, offset) - offset;
    const uint64_t last = max(offset, min(start + FL_CHUNK, offset + len)) - offset;
    if (narrow_full_compact<U, Strategy>(out,
                                         width,
                                         first,
                                         last,
                                         ss,
                                         ts,
                                         validity,
                                         bo,
                                         ai,
                                         error,
                                         [&](uint64_t row) { return values[row + offset - start]; })) {
        return;
    }
    // Plain and full-sink stores share the typed, branch-free common path.
    uint8_t *destination = out;
    if (width & 256) {
        auto *sink = reinterpret_cast<FusedCarrierSink *>(out);
        destination = sink->mode == 3 ? sink->output : nullptr;
    }
    if (destination && ss == ts && !validity && !ai) {
#define FIXED_STORE(W, T)                                                                                    \
    case W:                                                                                                  \
        narrow_bitpacked_fixed_store<U, T>(values, destination, offset, len, error);                         \
        return
        if (ts) {
            switch (width & 255) {
                FIXED_STORE(1, int8_t);
                FIXED_STORE(2, int16_t);
                FIXED_STORE(4, int32_t);
                FIXED_STORE(8, int64_t);
            }
        } else {
            switch (width & 255) {
                FIXED_STORE(1, uint8_t);
                FIXED_STORE(2, uint16_t);
                FIXED_STORE(4, uint32_t);
                FIXED_STORE(8, uint64_t);
            }
        }
#undef FIXED_STORE
    }
    for (uint32_t i = threadIdx.x; i < FL_CHUNK; i += blockDim.x) {
        const uint64_t pos = uint64_t(blockIdx.x) * FL_CHUNK + i;
        if (pos >= offset && pos - offset < len) {
            store_carrier(values[i], out, pos - offset, width, ss, ts, validity, bo, ai, error);
        }
    }
}
#define BASE_ARGS(U) uint32_t bases_bw, uint64_t bases_offset, U bases_reference
#define BASE_PASS    bases_bw, bases_offset, bases_reference
#define DELTA_STORE_ARGS                                                                                     \
    uint8_t *out, uint64_t offset, uint64_t len, uint32_t width, bool ss, bool ts, const uint8_t *validity,  \
        uint64_t bo, bool ai, uint32_t *error, const uint8_t *ends, uint32_t ends_width,                     \
        uint64_t run_offset, uint64_t output_len
#define DELTA_STORE_PASS                                                                                     \
    out, offset, len, width, ss, ts, validity, bo, ai, error, ends, ends_width, run_offset, output_len
#define GENERATE_DELTA_CARRIERS(suffix, U, Strategy)                                                         \
    extern "C" __global__ void narrow_delta_##suffix(const U *input,                                         \
                                                     const U *bases,                                         \
                                                     BASE_ARGS(U),                                           \
                                                     DELTA_STORE_ARGS) {                                     \
        narrow_delta<U, Strategy>(input, bases, BASE_PASS, DELTA_STORE_PASS);                                \
    }                                                                                                        \
    extern "C" __global__ void narrow_delta_dict_##suffix(const U *input,                                    \
                                                          const U *bases,                                    \
                                                          BASE_ARGS(U),                                      \
                                                          const uint8_t *codes,                              \
                                                          uint32_t code_width,                               \
                                                          uint64_t count,                                    \
                                                          uint32_t codes_bw,                                 \
                                                          uint32_t codes_offset,                             \
                                                          GPUPatches codes_patches,                          \
                                                          const uint8_t *code_ends,                          \
                                                          uint32_t ends_bw,                                  \
                                                          uint32_t code_ends_width,                          \
                                                          uint64_t code_ends_offset,                         \
                                                          uint64_t num_code_runs,                            \
                                                          uint64_t code_run_offset,                          \
                                                          const uint8_t *codes_validity,                     \
                                                          uint64_t codes_bit_offset,                         \
                                                          bool codes_all_invalid,                            \
                                                          DELTA_STORE_ARGS) {                                \
        narrow_delta_dict<U, Strategy>(input,                                                                \
                                       bases,                                                                \
                                       BASE_PASS,                                                            \
                                       codes,                                                                \
                                       code_width,                                                           \
                                       count,                                                                \
                                       codes_bw,                                                             \
                                       codes_offset,                                                         \
                                       codes_patches,                                                        \
                                       code_ends,                                                            \
                                       ends_bw,                                                              \
                                       code_ends_width,                                                      \
                                       code_ends_offset,                                                     \
                                       num_code_runs,                                                        \
                                       code_run_offset,                                                      \
                                       codes_validity,                                                       \
                                       codes_bit_offset,                                                     \
                                       codes_all_invalid,                                                    \
                                       DELTA_STORE_PASS);                                                    \
    }                                                                                                        \
    extern "C" __global__ void narrow_delta_bitpacked_##suffix(const U *input,                               \
                                                               const U *bases,                               \
                                                               BASE_ARGS(U),                                 \
                                                               GPUPatches patches,                           \
                                                               uint32_t bw,                                  \
                                                               uint32_t packed_offset,                       \
                                                               DELTA_STORE_ARGS) {                           \
        narrow_delta_bitpacked<U, false, Strategy>(input,                                                    \
                                                   bases,                                                    \
                                                   BASE_PASS,                                                \
                                                   patches,                                                  \
                                                   bw,                                                       \
                                                   packed_offset,                                            \
                                                   DELTA_STORE_PASS);                                        \
    }                                                                                                        \
    extern "C" __global__ void narrow_delta_bitpacked_shifted_##suffix(const U *input,                       \
                                                                       const U *bases,                       \
                                                                       BASE_ARGS(U),                         \
                                                                       GPUPatches patches,                   \
                                                                       uint32_t bw,                          \
                                                                       uint32_t packed_offset,               \
                                                                       DELTA_STORE_ARGS) {                   \
        narrow_delta_bitpacked<U, true, Strategy>(input,                                                     \
                                                  bases,                                                     \
                                                  BASE_PASS,                                                 \
                                                  patches,                                                   \
                                                  bw,                                                        \
                                                  packed_offset,                                             \
                                                  DELTA_STORE_PASS);                                         \
    }
#define GENERATE_DELTA_CARRIERS_VARIANTS(suffix, U)                                                          \
    GENERATE_DELTA_CARRIERS(suffix, U, CarrierStrategy::Lean)                                                \
    GENERATE_DELTA_CARRIERS(suffix##_full, U, CarrierStrategy::Full)                                         \
    GENERATE_DELTA_CARRIERS(suffix##_positional, U, CarrierStrategy::Positional)
FOR_EACH_UNSIGNED_INT(GENERATE_DELTA_CARRIERS_VARIANTS)
#undef GENERATE_DELTA_CARRIERS_VARIANTS
#undef GENERATE_DELTA_CARRIERS
#undef BASE_ARGS
#undef BASE_PASS
#undef DELTA_STORE_ARGS
#undef DELTA_STORE_PASS

#define GENERATE_NARROW(suffix, U, Strategy)                                                                 \
    extern "C" __global__ void narrow_values_##suffix(const U *in,                                           \
                                                      const uint8_t *indices,                                \
                                                      uint32_t iw,                                           \
                                                      uint64_t count,                                        \
                                                      uint64_t offset,                                       \
                                                      uint64_t len,                                          \
                                                      U base,                                                \
                                                      U multiplier,                                          \
                                                      uint32_t mode,                                         \
                                                      uint8_t *out,                                          \
                                                      uint32_t width,                                        \
                                                      bool ss,                                               \
                                                      bool ts,                                               \
                                                      const uint8_t *validity,                               \
                                                      uint64_t bo,                                           \
                                                      bool ai,                                               \
                                                      uint32_t *error) {                                     \
        narrow_values<U, Strategy>(in,                                                                       \
                                   indices,                                                                  \
                                   iw,                                                                       \
                                   count,                                                                    \
                                   offset,                                                                   \
                                   len,                                                                      \
                                   base,                                                                     \
                                   multiplier,                                                               \
                                   mode,                                                                     \
                                   out,                                                                      \
                                   width,                                                                    \
                                   ss,                                                                       \
                                   ts,                                                                       \
                                   validity,                                                                 \
                                   bo,                                                                       \
                                   ai,                                                                       \
                                   error);                                                                   \
    }
#define GENERATE_NARROW_VARIANTS(suffix, U)                                                                  \
    GENERATE_NARROW(suffix, U, CarrierStrategy::Lean)                                                        \
    GENERATE_NARROW(suffix##_full, U, CarrierStrategy::Full)                                                 \
    GENERATE_NARROW(suffix##_positional, U, CarrierStrategy::Positional)
FOR_EACH_UNSIGNED_INT(GENERATE_NARROW_VARIANTS)
#undef GENERATE_NARROW_VARIANTS

#define GENERATE_NARROW_FAST(suffix, U, Strategy)                                                            \
    extern "C" __global__ void narrow_bitpacked_fast_##suffix(const U *in,                                   \
                                                              uint8_t *out,                                  \
                                                              U reference,                                   \
                                                              GPUPatches patches,                            \
                                                              uint32_t bw,                                   \
                                                              uint64_t offset,                               \
                                                              uint64_t len,                                  \
                                                              uint32_t width,                                \
                                                              bool ss,                                       \
                                                              bool ts,                                       \
                                                              const uint8_t *validity,                       \
                                                              uint64_t bo,                                   \
                                                              bool ai,                                       \
                                                              uint32_t *error) {                             \
        narrow_bitpacked_fast<U, Strategy>(in,                                                               \
                                           out,                                                              \
                                           reference,                                                        \
                                           patches,                                                          \
                                           bw,                                                               \
                                           offset,                                                           \
                                           len,                                                              \
                                           width,                                                            \
                                           ss,                                                               \
                                           ts,                                                               \
                                           validity,                                                         \
                                           bo,                                                               \
                                           ai,                                                               \
                                           error);                                                           \
    }
#define GENERATE_NARROW_FAST_VARIANTS(suffix, U)                                                             \
    GENERATE_NARROW_FAST(suffix, U, CarrierStrategy::Lean)                                                   \
    GENERATE_NARROW_FAST(suffix##_full, U, CarrierStrategy::Full)                                            \
    GENERATE_NARROW_FAST(suffix##_positional, U, CarrierStrategy::Positional)
FOR_EACH_UNSIGNED_INT(GENERATE_NARROW_FAST_VARIANTS)
#undef GENERATE_NARROW_FAST_VARIANTS
#undef GENERATE_NARROW_FAST

// Selection strips match FastLanes chunks: 32 words for every 1024 rows, including tails.
extern "C" __global__ void narrow_fused_and(uint32_t *dst, const uint32_t *src, uint64_t quads) {
    auto *d = reinterpret_cast<uint4 *>(dst);
    auto *s = reinterpret_cast<const uint4 *>(src);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads;
         i += uint64_t(blockDim.x) * gridDim.x) {
        uint4 a = d[i], b = s[i];
        d[i] = make_uint4(a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w);
    }
}

// Passed by value so combining masks needs no pointer-table upload.
struct FusedMasks {
    const uint32_t *extra[7];
};

extern "C" __global__ void
narrow_fused_and_many(uint32_t *mask, FusedMasks sources, uint32_t extra, uint64_t words) {
    for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < words;
         w += uint64_t(blockDim.x) * gridDim.x) {
        uint32_t bits = mask[w];
        for (uint32_t s = 0; s < extra; ++s) {
            bits &= sources.extra[s][w];
        }
        mask[w] = bits;
    }
}

// Each CTA claims a tile only after it is resident. A look-back can therefore only
// depend on a CTA that has already started, even when the grid exceeds residency.
// Atomic words contain both the value and its tag: 0 = empty, 1 = aggregate,
// 2 = inclusive prefix. No separately published payload needs a memory fence.
extern "C" __global__ void narrow_fused_select(uint32_t *mask,
                                               FusedMasks sources,
                                               uint32_t extra,
                                               uint64_t rows,
                                               uint32_t capacity,
                                               uint32_t *offsets,
                                               int32_t *indices,
                                               unsigned long long *state,
                                               uint32_t *status) {
    __shared__ uint32_t tile, warp_sums[8], tile_prefix;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint32_t tiles = uint32_t((rows + 8191) / 8192);
    // state[tiles] is the work ticket, reset with the prefix states before launch.
    for (;;) {
        if (!threadIdx.x) {
            tile = uint32_t(atomicAdd(state + tiles, 1ull));
        }
        __syncthreads();
        if (tile >= tiles) {
            return;
        }
        const uint64_t word = uint64_t(tile) * 256 + threadIdx.x;
        const uint64_t row = word * 32;
        uint32_t bits = 0;
        if (row < rows) {
            bits = mask[word];
            for (uint32_t s = 0; s < extra; ++s) {
                bits &= sources.extra[s][word];
            }
            if (rows - row < 32) {
                bits &= (1u << uint32_t(rows - row)) - 1;
            }
        }
        const uint32_t count = __popc(bits);
        uint32_t prefix = count;
        for (uint32_t d = 1; d < 32; d *= 2) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, prefix, d);
            if (lane >= d) {
                prefix += v;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = prefix;
        }
        __syncthreads();
        if (!warp) {
            uint32_t sum = lane < 8 ? warp_sums[lane] : 0;
            for (uint32_t d = 1; d < 8; d *= 2) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, sum, d);
                if (lane >= d) {
                    sum += v;
                }
            }
            if (lane < 8) {
                warp_sums[lane] = sum;
            }
        }
        __syncthreads();
        if (!warp) {
            const uint32_t aggregate = warp_sums[7];
            if (!lane) {
                atomicExch(state + tile, (uint64_t(aggregate) << 2) | 1ull);
            }
            __syncwarp();
            uint32_t before = 0;
            for (uint32_t prior = tile; prior;) {
                // Inspect 32 predecessors together. Only entries through the nearest
                // inclusive prefix matter; an earlier unpublished tile need not stall us.
                const auto value = lane < prior ? atomicAdd(state + prior - 1 - lane, 0ull) : 0ull;
                const uint32_t ready = __ballot_sync(0xffffffffu, value != 0);
                const uint32_t prefixes = __ballot_sync(0xffffffffu, (value & 3) == 2);
                const uint32_t last = prefixes ? uint32_t(__ffs(prefixes) - 1) : min(prior, 32u) - 1;
                const uint32_t needed = 0xffffffffu >> (31 - last);
                if ((ready & needed) != needed) {
                    continue;
                }
                uint32_t sum = lane <= last ? uint32_t(value >> 2) : 0;
                for (uint32_t d = 16; d; d >>= 1) {
                    sum += __shfl_down_sync(0xffffffffu, sum, d);
                }
                before += __shfl_sync(0xffffffffu, sum, 0);
                if (prefixes) {
                    break;
                }
                prior -= min(prior, 32u);
            }
            if (!lane) {
                tile_prefix = before;
                const uint32_t total = before + aggregate;
                atomicExch(state + tile, (uint64_t(total) << 2) | 2ull);
                if (tile + 1 == tiles) {
                    status[1] = total;
                    if (uint64_t(total) > rows || total > 0x7fffffffu) {
                        atomicExch(status, 1u);
                    }
                    offsets[(rows + 1023) / 1024] = min(total, capacity);
                }
            }
        }
        __syncthreads();
        uint32_t rank = tile_prefix + (warp ? warp_sums[warp - 1] : 0) + prefix - count;
        if (!lane && row < rows) {
            offsets[word / 32] = min(rank, capacity);
        }
        // Keep the first capacity survivors. All compact decoders can use the existing
        // mask/offset ABI without writing past their speculative allocation. The exact
        // total above still determines whether the host publishes or discards it.
        uint32_t kept = 0;
        while (bits && rank < capacity) {
            const uint32_t bit = __ffs(bits) - 1;
            bits &= bits - 1;
            kept |= 1u << bit;
            indices[rank++] = int32_t(row + bit);
        }
        if (word < ((rows + 1023) / 1024) * 32) {
            mask[word] = kept;
        }
        __syncthreads();
    }
}

extern "C" __global__ void narrow_fused_count(const uint32_t *mask, uint32_t *counts, uint64_t chunks) {
    const uint32_t lane = threadIdx.x & 31;
    for (uint64_t c = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32; c < chunks;
         c += uint64_t(blockDim.x) * gridDim.x / 32) {
        uint32_t n = __popc(mask[c * 32 + lane]);
        for (int d = 16; d; d >>= 1) {
            n += __shfl_down_sync(0xffffffffu, n, d);
        }
        if (!lane) {
            counts[c] = n;
        }
    }
}
extern "C" __global__ void
narrow_fused_tail(const uint32_t *counts, uint32_t *offsets, uint64_t chunks, const uint32_t *status) {
    if (threadIdx.x || blockIdx.x) {
        return;
    }
    offsets[chunks] = *status ? 0xffffffffu : offsets[chunks - 1] + counts[chunks - 1];
}
extern "C" __global__ void narrow_fused_gather(const uint8_t *in,
                                               const int32_t *indices,
                                               uint8_t *out,
                                               uint64_t capacity,
                                               const uint32_t *count,
                                               uint32_t width) {
    const uint64_t rows = min(capacity, uint64_t(*count));
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(blockDim.x) * gridDim.x) {
        for (uint32_t b = 0; b < width; ++b) {
            out[r * width + b] = in[uint64_t(indices[r]) * width + b];
        }
    }
}
extern "C" __global__ void narrow_fused_validity(const uint8_t *in,
                                                 uint64_t bit_offset,
                                                 const int32_t *indices,
                                                 uint32_t *out,
                                                 uint64_t capacity,
                                                 const uint32_t *count) {
    const uint64_t rows = min(capacity, uint64_t(*count));
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < ((rows + 31) / 32) * 32;
         r += uint64_t(blockDim.x) * gridDim.x) {
        bool valid = false;
        if (r < rows) {
            uint64_t bit = uint64_t(indices[r]) + bit_offset;
            valid = (in[bit / 8] >> (bit % 8)) & 1;
        }
        uint32_t word = __ballot_sync(0xffffffffu, valid);
        if (!(threadIdx.x & 31)) {
            out[r / 32] = word;
        }
    }
}
extern "C" __global__ void narrow_fused_string_max(const uint4 *views,
                                                   uint64_t rows,
                                                   uint32_t *maximum,
                                                   const uint8_t *validity,
                                                   uint64_t bit_offset,
                                                   bool all_invalid) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t bit = r + bit_offset;
        if (!all_invalid && (!validity || ((validity[bit / 8] >> (bit % 8)) & 1))) {
            atomicMax(maximum, views[r].x);
        }
    }
}
// Survivor-sized fixed-stride heap: the maximum string length is measured once while
// preparing the immutable full decoder. Arrow's exporter later removes the padding.
extern "C" __global__ void narrow_fused_strings(const uint4 *views,
                                                const uint8_t *heap,
                                                uint64_t heap_bytes,
                                                uint32_t heap_index,
                                                uint32_t heap_count,
                                                const int32_t *indices,
                                                uint4 *out,
                                                uint8_t *chars,
                                                uint64_t capacity,
                                                const uint32_t *count,
                                                uint32_t stride,
                                                uint32_t *status,
                                                const uint8_t *validity,
                                                uint64_t bit_offset,
                                                bool all_invalid) {
    const uint64_t rows = min(capacity, uint64_t(*count));
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t bit = r + bit_offset;
        if (all_invalid || (validity && !((validity[bit / 8] >> (bit % 8)) & 1))) {
            if (!heap_index) {
                out[r] = make_uint4(0, 0, 0, 0);
            }
            continue;
        }
        uint4 v = views[indices ? indices[r] : r];
        if (v.x <= 12) {
            if (!heap_index) {
                out[r] = v;
            }
            continue;
        }
        if (v.x > stride || v.z >= heap_count) {
            atomicExch(status, 1u);
            if (!heap_index) {
                out[r] = make_uint4(0, 0, 0, 0);
            }
            continue;
        }
        if (v.z != heap_index) {
            continue;
        }
        if (uint64_t(v.w) + v.x > heap_bytes) {
            atomicExch(status, 1u);
            out[r] = make_uint4(0, 0, 0, 0);
            continue;
        }
        for (uint32_t b = 0; b < v.x; ++b) {
            chars[r * stride + b] = heap[uint64_t(v.w) + b];
        }
        v.z = 0;
        v.w = uint32_t(r * stride);
        out[r] = v;
    }
}
extern "C" __global__ void narrow_fused_compare(const uint8_t *values,
                                                uint32_t width,
                                                bool is_signed,
                                                uint64_t rows,
                                                int64_t lo,
                                                int64_t hi,
                                                uint32_t *mask) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < ((rows + 1023) / 1024) * 1024;
         row += uint64_t(blockDim.x) * gridDim.x) {
        bool keep = false;
        if (row < rows && lo <= hi) {
            uint64_t bits = narrow_index(values, row, width);
            int64_t value = int64_t(bits);
            if (is_signed && width < 8) {
                value = int64_t(bits << (64 - width * 8)) >> (64 - width * 8);
            }
            keep = is_signed ? value >= lo && value <= hi
                             : hi >= 0 && bits <= uint64_t(hi) && (lo <= 0 || bits >= uint64_t(lo));
        }
        uint32_t word = __ballot_sync(0xffffffffu, keep);
        if (!(threadIdx.x & 31)) {
            mask[row / 32] = word;
        }
    }
}
extern "C" __global__ void narrow_fused_validate_views(const uint4 *views,
                                                       uint64_t rows,
                                                       uint32_t heap_index,
                                                       uint64_t heap_bytes,
                                                       uint32_t heap_count,
                                                       uint32_t *status,
                                                       const uint8_t *validity,
                                                       uint64_t bit_offset,
                                                       bool all_invalid) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t bit = r + bit_offset;
        if (all_invalid || (validity && !((validity[bit / 8] >> (bit % 8)) & 1))) {
            continue;
        }
        const uint4 v = views[r];
        if (v.x > 12 && (v.z >= heap_count || (v.z == heap_index && uint64_t(v.w) + v.x > heap_bytes))) {
            atomicExch(status, 1u);
        }
    }
}

// Normalize foreign BOOL8 probe masks to 1024-row strips and the carrier validity.
extern "C" __global__ void narrow_fused_member_clean(uint32_t *mask,
                                                     uint64_t rows,
                                                     uint64_t words,
                                                     bool applied,
                                                     const uint8_t *validity,
                                                     uint64_t bit_offset,
                                                     bool all_invalid) {
    for (uint64_t w = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < words;
         w += uint64_t(blockDim.x) * gridDim.x) {
        uint32_t bits = applied && w * 32 < rows ? mask[w] : ~uint32_t(0);
        uint32_t valid = 0;
        for (uint32_t b = 0; b < 32 && w * 32 + b < rows; ++b) {
            uint64_t bit = w * 32 + b + bit_offset;
            if (!applied || (!all_invalid && (!validity || ((validity[bit / 8] >> (bit % 8)) & 1)))) {
                valid |= 1u << b;
            }
        }
        mask[w] = bits & valid;
    }
}

extern "C" __global__ void narrow_fused_dict_equals(const uint4 *views,
                                                    const uint8_t *heap,
                                                    uint64_t heap_bytes,
                                                    uint32_t heap_index,
                                                    uint64_t values,
                                                    const uint8_t *constants,
                                                    const uint64_t *offsets,
                                                    uint64_t constant_count,
                                                    uint8_t *keep,
                                                    uint32_t *status,
                                                    const uint8_t *validity,
                                                    uint64_t bit_offset,
                                                    bool all_invalid) {
    for (uint64_t c = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; c < values;
         c += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t bit = c + bit_offset;
        if (all_invalid || (validity && !((validity[bit / 8] >> (bit % 8)) & 1))) {
            continue;
        }
        uint4 view = views[c];
        if ((view.x <= 12 && heap_index != 0) || (view.x > 12 && view.z != heap_index)) {
            continue;
        }
        if (view.x > 12 && uint64_t(view.w) + view.x > heap_bytes) {
            atomicExch(status, 1u);
            continue;
        }
        const uint8_t *text = view.x <= 12 ? reinterpret_cast<const uint8_t *>(&view) + 4 : heap + view.w;
        bool found = false;
        for (uint64_t k = 0; k < constant_count && !found; ++k) {
            if (offsets[k + 1] - offsets[k] != view.x) {
                continue;
            }
            found = true;
            for (uint32_t b = 0; b < view.x; ++b) {
                if (text[b] != constants[offsets[k] + b]) {
                    found = false;
                    break;
                }
            }
        }
        keep[c] = found;
    }
}
extern "C" __global__ void narrow_fused_dict_mask(const uint8_t *codes,
                                                  uint32_t code_width,
                                                  const uint8_t *keep,
                                                  uint64_t values,
                                                  uint64_t rows,
                                                  uint32_t *mask,
                                                  uint32_t *status,
                                                  const uint8_t *validity,
                                                  uint64_t bit_offset,
                                                  bool all_invalid) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < ((rows + 31) / 32) * 32;
         row += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t bit = row + bit_offset;
        bool valid = row < rows && !all_invalid && (!validity || ((validity[bit / 8] >> (bit % 8)) & 1));
        uint64_t code = valid ? narrow_index(codes, row, code_width) : 0;
        if (valid && code >= values) {
            atomicExch(status, 1u);
        }
        bool selected = valid && code < values && keep[code];
        uint32_t word = __ballot_sync(0xffffffff, selected);
        if ((threadIdx.x & 31) == 0) {
            mask[row / 32] = word;
        }
    }
}

// Search the chunk endpoints once, then merge each word's ascending survivors
// through its local runs. No value lookup is performed for rejected rows.
template <CarrierStrategy Strategy>
__device__ void narrow_fused_runend_impl(const uint8_t *ends,
                                         uint32_t ends_width,
                                         uint64_t runs,
                                         const uint8_t *values,
                                         uint32_t values_width,
                                         uint64_t offset,
                                         uint64_t rows,
                                         uint8_t *out,
                                         uint32_t width,
                                         bool source_signed,
                                         bool target_signed,
                                         const uint8_t *validity,
                                         uint64_t bit_offset,
                                         bool all_invalid,
                                         uint32_t *status) {
    if constexpr (Strategy == CarrierStrategy::Positional) {
        if (narrow_positions(out,
                             width,
                             uint64_t(blockIdx.x) * FL_CHUNK,
                             min(rows, (uint64_t(blockIdx.x) + 1) * FL_CHUNK),
                             [&](uint64_t row, uint32_t rank) {
                                 uint64_t lo = 0, hi = runs;
                                 while (lo < hi) {
                                     const uint64_t mid = lo + (hi - lo) / 2;
                                     if (narrow_index(ends, mid, ends_width) <= row + offset) {
                                         lo = mid + 1;
                                     } else {
                                         hi = mid;
                                     }
                                 }
                                 if (lo == runs) {
                                     atomicExch(status, 1u);
                                     return;
                                 }
                                 const bool valid =
                                     !all_invalid &&
                                     (!validity ||
                                      ((validity[(row + bit_offset) / 8] >> ((row + bit_offset) % 8)) & 1));
                                 uint64_t value = valid ? narrow_index(values, lo, values_width) : 0;
                                 if (source_signed && values_width < 8) {
                                     const unsigned shift = 64 - values_width * 8;
                                     value = uint64_t(int64_t(value << shift) >> shift);
                                 }
                                 store_selected_value(value,
                                                      valid,
                                                      reinterpret_cast<FusedCarrierSink *>(out),
                                                      rank,
                                                      width,
                                                      source_signed,
                                                      target_signed,
                                                      status);
                             })) {
            return;
        }
    }
    uint64_t first = uint64_t(blockIdx.x) * 1024;
    if (first >= rows) {
        return;
    }
    uint64_t lo = 0, hi = runs;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (narrow_index(ends, mid, ends_width) <= first + offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    uint64_t run = lo;
    if (narrow_full_compact<uint64_t, Strategy>(
            out,
            width,
            first,
            min(rows, first + FL_CHUNK),
            source_signed,
            target_signed,
            validity,
            bit_offset,
            all_invalid,
            status,
            [&](uint64_t row) {
                while (run < runs && narrow_index(ends, run, ends_width) <= row + offset) {
                    ++run;
                }
                if (run == runs) {
                    atomicExch(status, 1u);
                    return uint64_t(0);
                }
                uint64_t value = narrow_index(values, run, values_width);
                if (source_signed && values_width < 8) {
                    const unsigned shift = 64 - values_width * 8;
                    value = uint64_t(int64_t(value << shift) >> shift);
                }
                return value;
            })) {
        return;
    }
    for (uint64_t row = first + threadIdx.x; row < min(rows, first + 1024); row += blockDim.x) {
        while (run < runs && narrow_index(ends, run, ends_width) <= row + offset) {
            ++run;
        }
        if (run == runs) {
            atomicExch(status, 1u);
            continue;
        }
        uint64_t bits = narrow_index(values, run, values_width);
        if (source_signed && values_width < 8) {
            unsigned shift = 64 - values_width * 8;
            bits = uint64_t(int64_t(bits << shift) >> shift);
        }
        store_carrier(bits,
                      out,
                      row,
                      width,
                      source_signed,
                      target_signed,
                      validity,
                      bit_offset,
                      all_invalid,
                      status);
    }
}
#define NARROW_FUSED_RUNEND_KERNEL(name, Strategy)                                                           \
    extern "C" __global__ void name(const uint8_t *ends,                                                     \
                                    uint32_t ends_width,                                                     \
                                    uint64_t runs,                                                           \
                                    const uint8_t *values,                                                   \
                                    uint32_t values_width,                                                   \
                                    uint64_t offset,                                                         \
                                    uint64_t rows,                                                           \
                                    uint8_t *out,                                                            \
                                    uint32_t width,                                                          \
                                    bool source_signed,                                                      \
                                    bool target_signed,                                                      \
                                    const uint8_t *validity,                                                 \
                                    uint64_t bit_offset,                                                     \
                                    bool all_invalid,                                                        \
                                    uint32_t *status) {                                                      \
        narrow_fused_runend_impl<Strategy>(ends,                                                             \
                                           ends_width,                                                       \
                                           runs,                                                             \
                                           values,                                                           \
                                           values_width,                                                     \
                                           offset,                                                           \
                                           rows,                                                             \
                                           out,                                                              \
                                           width,                                                            \
                                           source_signed,                                                    \
                                           target_signed,                                                    \
                                           validity,                                                         \
                                           bit_offset,                                                       \
                                           all_invalid,                                                      \
                                           status);                                                          \
    }
NARROW_FUSED_RUNEND_KERNEL(narrow_fused_runend, CarrierStrategy::Lean)
NARROW_FUSED_RUNEND_KERNEL(narrow_fused_runend_full, CarrierStrategy::Full)
NARROW_FUSED_RUNEND_KERNEL(narrow_fused_runend_positional, CarrierStrategy::Positional)
#undef NARROW_FUSED_RUNEND_KERNEL

extern "C" __global__ void narrow_fused_test_member(const uint8_t *keys,
                                                    uint32_t width,
                                                    bool is_signed,
                                                    uint64_t rows,
                                                    const int64_t *set,
                                                    uint64_t count,
                                                    const uint32_t *prior,
                                                    uint32_t *mask) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < ((rows + 31) / 32) * 32;
         row += uint64_t(blockDim.x) * gridDim.x) {
        bool keep = false;
        if (row < rows && (!prior || (prior[row / 32] & (1u << (row % 32))))) {
            uint64_t bits = narrow_index(keys, row, width);
            if (is_signed && width < 8) {
                unsigned shift = 64 - width * 8;
                bits = uint64_t(int64_t(bits << shift) >> shift);
            }
            for (uint64_t k = 0; k < count; ++k) {
                keep |= bits == uint64_t(set[k]);
            }
        }
        uint32_t word = __ballot_sync(0xffffffff, keep);
        if ((threadIdx.x & 31) == 0) {
            mask[row / 32] = word;
        }
    }
}

extern "C" __global__ void narrow_fused_dict_validity(const uint8_t *codes,
                                                      uint32_t width,
                                                      uint64_t values,
                                                      uint64_t rows,
                                                      const uint8_t *code_bits,
                                                      uint64_t code_offset,
                                                      bool code_invalid,
                                                      const uint8_t *value_bits,
                                                      uint64_t value_offset,
                                                      bool value_invalid,
                                                      uint32_t *mask,
                                                      uint32_t *status) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < ((rows + 31) / 32) * 32;
         row += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t bit = row + code_offset;
        bool valid = row < rows && !code_invalid && (!code_bits || ((code_bits[bit / 8] >> (bit % 8)) & 1));
        uint64_t code = valid ? narrow_index(codes, row, width) : 0;
        if (valid && code >= values) {
            atomicExch(status, 1u);
        }
        bit = code + value_offset;
        valid = valid && code < values && !value_invalid &&
                (!value_bits || ((value_bits[bit / 8] >> (bit % 8)) & 1));
        uint32_t word = __ballot_sync(0xffffffff, valid);
        if ((threadIdx.x & 31) == 0) {
            mask[row / 32] = word;
        }
    }
}
