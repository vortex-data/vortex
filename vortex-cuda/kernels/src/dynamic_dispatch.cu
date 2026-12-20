// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// ═══════════════════════════════════════════════════════════════════════════
// Dynamic dispatch kernel
// ═══════════════════════════════════════════════════════════════════════════
//
// Vortex arrays are stored as nested encodings — e.g. ALP(FoR(BitPacked))
// or Dict(codes=BitPacked, values=FoR(BitPacked)). This kernel walks
// such a tree in a single launch by decomposing it into a linear sequence
// of stages described by a packed plan passed as a kernel parameter.
//
// Each block decodes up to ELEMENTS_PER_BLOCK rows per range. Input stages
// are fully decoded per block (every block independently decodes the
// complete dict values, run-end endpoints, etc. into its own shared
// memory).
//
// ## Pipeline
//
// Input stages run first: each decodes a dependency (dict values, run-end
// endpoints) into shared memory that the output stage later references via
// byte offsets for DICT gathers and RUNEND binary searches.
//
// The output stage then processes the full block through:
//
//   source_op → scalar_op (FoR/ZigZag/ALP/DICT) → optional filter → streaming store
//
// in register batches of VALUES_PER_TILE per thread.
//
// ## Source ops
//
// BITUNPACK  Cooperative FastLanes unpack into smem scratch, sync,
//            then batch-read from smem. Tiles at 1024 elements.
// LOAD       Read from global memory, widening to T if narrower.
// SEQUENCE   Compute base + i * multiplier in registers.
// RUNEND     Forward-scan through ends/values arrays that input stages
//            decoded into shared memory. Per-thread cursor in
//            runend_cursors[] avoids re-searching across tile iterations.
//
// ## Mixed-width support
//
// Dict codes, RunEnd ends, and other child arrays may have a narrower
// element type than the output T. Two mechanisms handle this:
//
// LOAD       load_element() dispatches on the per-stage PTypeTag to
//            read at the source's native width and static_cast to T.
// BITUNPACK  bitunpack_typed() unpacks at the source's native width,
//            then widens to T in-place via a backward scan
//            (widen_inplace). The smem region is pre-allocated at
//            max(source_width, T) bytes per element by the Rust plan
//            builder, so the widen never overflows.

#include <assert.h>
#include <cuda.h>
#include <cuda/std/optional>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "bit_unpack.cuh"
#include "dynamic_dispatch.h"
#include "packed_filter.cuh"
#include "patches.cuh"
#include "types.cuh"
#include "upper_bound.cuh"

// ═══════════════════════════════════════════════════════════════════════════
// Primitives
// ═══════════════════════════════════════════════════════════════════════════

/// Read one element from global memory at `ptype` width, widen to T.
/// Signed types are sign-extended; unsigned types are zero-extended.
template <typename T>
__device__ inline T load_element(const void *__restrict ptr, PTypeTag ptype, uint64_t idx) {
    switch (ptype) {
    case PTYPE_U8:
        return static_cast<T>(static_cast<const uint8_t *>(ptr)[idx]);
    case PTYPE_I8:
        return static_cast<T>(static_cast<const int8_t *>(ptr)[idx]);
    case PTYPE_U16:
        return static_cast<T>(static_cast<const uint16_t *>(ptr)[idx]);
    case PTYPE_I16:
        return static_cast<T>(static_cast<const int16_t *>(ptr)[idx]);
    case PTYPE_U32:
    case PTYPE_F32:
        return static_cast<T>(static_cast<const uint32_t *>(ptr)[idx]);
    case PTYPE_I32:
        return static_cast<T>(static_cast<const int32_t *>(ptr)[idx]);
    case PTYPE_U64:
    case PTYPE_F64:
        return static_cast<T>(static_cast<const uint64_t *>(ptr)[idx]);
    case PTYPE_I64:
        return static_cast<T>(static_cast<const int64_t *>(ptr)[idx]);
    default:
        __builtin_unreachable();
    }
}

/// Per-thread run cursor for RUNEND forward-scan, one entry per thread.
///
/// Stored in shared memory so the cursor persists across successive
/// source_op calls in the tile loop. Each thread's positions are
/// monotonically increasing across tiles, so the cursor only advances
/// forward — the next tile picks up exactly where the previous one
/// stopped, avoiding a binary search per tile. The only binary search
/// is the initial upper_bound seed before the tile loop begins.
__shared__ uint64_t runend_cursors[BLOCK_SIZE];

// ═══════════════════════════════════════════════════════════════════════════
// Scalar ops
// ═══════════════════════════════════════════════════════════════════════════

__device__ inline uint64_t wrap_to_ptype(uint64_t value, enum PTypeTag ptype) {
    switch (ptype) {
    case PTYPE_I8:
    case PTYPE_U8:
        value &= 0xff;
        if (ptype == PTYPE_I8 && (value & 0x80)) {
            value |= ~0xffULL;
        }
        return value;
    case PTYPE_I16:
    case PTYPE_U16:
        value &= 0xffff;
        if (ptype == PTYPE_I16 && (value & 0x8000)) {
            value |= ~0xffffULL;
        }
        return value;
    case PTYPE_I32:
    case PTYPE_U32:
        value &= 0xffffffffULL;
        if (ptype == PTYPE_I32 && (value & 0x80000000ULL)) {
            value |= ~0xffffffffULL;
        }
        return value;
    default:
        return value;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Stage output
// ═══════════════════════════════════════════════════════════════════════════

/// The mask and tile counts or prefixes follow PlanHeader only in filtered plans.
struct FilterOffsets {
    packed_filter::Mask mask;
    const uint64_t *levels;

    /// Returns the tile's first output index. All lanes in the warp must request the same tile.
    /// The planner limits filtered inputs to UINT32_MAX rows, so the index fits in 32 bits.
    __device__ uint32_t tile_start(unsigned tile, unsigned num_tiles) const {
        if (num_tiles == 1 || tile >= num_tiles) {
            // Single tiles need no scratch; the last block may have an inactive second warp.
            return 0;
        }
        if (num_tiles > FILTER_MAX_BOUNDED_TILES) {
            return static_cast<uint32_t>(packed_filter::tile_output_start(levels, tile, num_tiles));
        }

        // For short inputs summing earlier counts avoids a separate scan launch.
        unsigned sum = 0;
        for (unsigned i = threadIdx.x % warp_scan::WARP; i < tile; i += warp_scan::WARP) {
            sum += static_cast<uint32_t>(levels[i]);
        }
        return __shfl_sync(warp_scan::FULL_MASK, warp_scan::sum_warp_lanes(sum), 0);
    }
};
static_assert(sizeof(FilterOffsets) == 32);

/// Each warp ranks one 1,024-row tile. Store absolute word offsets so any thread can
/// look up a row, including patches and batches straddling a sliced chunk boundary.
struct FilterWord {
    uint32_t bits;
    uint32_t before;
};
static_assert(BLOCK_SIZE * sizeof(FilterWord) == FILTER_SHARED_BYTES);
static_assert(BLOCK_SIZE * 32 == ELEMENTS_PER_BLOCK);

/// Publishes mask words and output offsets for the block's input range in shared memory.
/// All threads must participate and receive the same result: true if any row is selected.
__device__ inline bool
prepare_filter(const FilterOffsets &filter, FilterWord *words, uint64_t start, uint64_t len) {
    constexpr unsigned tile_rows = packed_filter::WARP_TILE_ROWS;
    const uint64_t row = start + threadIdx.x * 32;
    const unsigned tile = row / tile_rows;
    const unsigned num_tiles = (len + tile_rows - 1) / tile_rows;
    const uint32_t base = filter.tile_start(tile, num_tiles);
    const uint32_t bits = filter.mask.selection_word(row, len);
    const unsigned count = __popc(bits);
    const unsigned before = warp_scan::inclusive_scan_warp<warp_scan::WARP>(count) - count;
    words[threadIdx.x] = {bits, base + before};
    return __syncthreads_or(bits != 0);
}

enum class StoreMode { Shared, Streaming, Filtered };

/// Decode and apply scalar ops in logical input coordinates. Only final stores and
/// exception writes map to compacted positions; dependency stages remain unfiltered.
template <typename T, StoreMode MODE>
struct StageOutput {
    T *data;
    const FilterWord *words = nullptr;

    /// Returns false for a masked-out row. Otherwise replaces `row` with its destination index.
    /// Unfiltered stages keep the original index.
    __device__ bool map_row(uint64_t &row) const {
        if constexpr (MODE == StoreMode::Filtered) {
            const auto word = words[(row % ELEMENTS_PER_BLOCK) / 32];
            const uint32_t bit = 1u << (row % 32);
            if (!(word.bits & bit)) {
                return false;
            }
            row = word.before + __popc(word.bits & (bit - 1));
        }
        return true;
    }

    /// Writes every dependency row to shared memory but only selected output rows to global memory.
    __device__ void store(uint64_t row, T value) const {
        if constexpr (MODE == StoreMode::Shared) {
            data[row] = value;
        } else if (map_row(row)) {
            // Evict streaming output before the packed inputs needed by later tiles.
            __stcs(&data[row], value);
        }
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// Patches
// ═══════════════════════════════════════════════════════════════════════════

/// Scatter patches for a single chunk into `out` using PatchesCursor.
/// All threads in the block cooperate. Caller must issue __syncthreads()
/// afterward if other threads read from `out`.
template <typename T>
__device__ __forceinline__ void
scatter_patches_chunk(const GPUPatches &patches, T *__restrict out, uint32_t chunk) {
    PatchesCursor<T> cursor(patches, chunk, threadIdx.x, blockDim.x);
    auto patch = cursor.next();
    while (patch.index != FL_CHUNK) {
        out[patch.index] = patch.value;
        patch = cursor.next();
    }
}

/// Scatter patches overlapping a logical output range.
///
/// `logical_start` and `range_len` are relative to the sliced array represented by
/// `patches`. Patch indices are stored in the coordinate space of the original array,
/// so add `patches.offset` while locating chunks and subtract it when addressing `out`.
/// Every thread cooperates on each overlapping FastLanes chunk.
/// `apply_patch(T &row, V payload)` updates the decoded row in place using the patch payload.
/// The patch metadata never aliases the output. Keep this explicit so NVCC can hoist
/// `patches.offset` out of the scatter loop even when the destination is wrapped.
template <typename T, typename V, StoreMode MODE, typename F>
__device__ inline void scatter_patches_range(const GPUPatches &__restrict patches,
                                             StageOutput<T, MODE> out,
                                             uint64_t logical_start,
                                             uint32_t range_len,
                                             F apply_patch) {
    if (range_len == 0) {
        return;
    }

    const uint64_t original_start = logical_start + patches.offset;
    const uint64_t original_end = original_start + range_len;
    const uint32_t patch_chunk_start = patches.offset / FL_CHUNK;
    const uint32_t first_chunk = static_cast<uint32_t>(original_start / FL_CHUNK);
    const uint32_t last_chunk = static_cast<uint32_t>((original_end - 1) / FL_CHUNK);

    for (uint32_t original_chunk = first_chunk; original_chunk <= last_chunk; ++original_chunk) {
        const uint32_t chunk = original_chunk - patch_chunk_start;
        PatchesCursor<V> cursor(patches, chunk, threadIdx.x, blockDim.x);
        auto patch = cursor.next();
        while (patch.index != FL_CHUNK) {
            const uint64_t original_pos = static_cast<uint64_t>(original_chunk) * FL_CHUNK + patch.index;
            if (original_pos >= original_start && original_pos < original_end) {
                uint64_t row = original_pos - patches.offset;
                if (out.map_row(row)) {
                    apply_patch(out.data[row], patch.value);
                }
            }
            patch = cursor.next();
        }
    }
}

/// Apply patch payloads attached to scalar operations after their stage has decoded.
template <typename T, StoreMode MODE>
__device__ inline void scatter_scalar_patches(const Stage &stage,
                                              StageOutput<T, MODE> out,
                                              uint64_t logical_start,
                                              uint32_t range_len) {
    for (uint8_t op_idx = 0; op_idx < stage.num_scalar_ops; ++op_idx) {
        const auto &op = stage.scalar_ops[op_idx];
        if (op.op_code == ScalarOp::ALP && op.params.alp.patches_ptr != 0) {
            const auto &patches = *reinterpret_cast<const GPUPatches *>(op.params.alp.patches_ptr);
            // All ordinary writes must complete before exception values overwrite them.
            __syncthreads();
            scatter_patches_range<T, T>(patches, out, logical_start, range_len, [](T &row, T value) {
                row = value;
            });
            // A later stage may consume this patched shared-memory output.
            __syncthreads();
        } else if (sizeof(T) >= 4 && op.op_code == ScalarOp::ALPRD && op.params.alprd.patches_ptr != 0) {
            const auto &patches = *reinterpret_cast<const GPUPatches *>(op.params.alprd.patches_ptr);
            const uint32_t right_bit_width = op.params.alprd.right_bit_width;
            const T right_mask = (T {1} << right_bit_width) - 1;
            const auto replace_left = [right_bit_width, right_mask](T &row, uint16_t left) {
                row = (static_cast<T>(left) << right_bit_width) | (row & right_mask);
            };
            __syncthreads();
            scatter_patches_range<T, uint16_t>(patches, out, logical_start, range_len, replace_left);
            __syncthreads();
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Source ops
// ═══════════════════════════════════════════════════════════════════════════

/// Widen SOURCE-sized elements in shared memory to DESTINATION-sized in-place.
///
/// A single warp performs the backward scan so that lockstep execution
/// guarantees every load at index i retires before the store at i, and
/// higher indices are already consumed. Using multiple warps would introduce
/// a cross-warp race: a fast warp writing dst[low] can clobber source
/// bytes that a slow warp has not yet read.
template <typename DESTINATION, typename SOURCE>
__device__ inline void widen_inplace(DESTINATION *dst, uint32_t len) {
    if constexpr (sizeof(DESTINATION) <= sizeof(SOURCE)) {
        return;
    }
    const SOURCE *src = reinterpret_cast<const SOURCE *>(dst);
    if (threadIdx.x < warpSize) {
        for (int32_t i = static_cast<int32_t>(len) - 1 - static_cast<int32_t>(threadIdx.x); i >= 0;
             i -= warpSize) {
            dst[i] = static_cast<DESTINATION>(src[i]);
        }
    }
    __syncthreads();
}

// Splitting 32- and 64-bit lanes gives every thread of a block one slice of a chunk.
static_assert(FL_LANES<uint32_t> * LANE_SLICES<uint32_t> == BLOCK_SIZE);
static_assert(FL_LANES<uint64_t> * LANE_SLICES<uint64_t> == BLOCK_SIZE);

/// FastLanes cooperative unpack — all threads in the block scatter-write
/// decoded elements into `dst`. Work is distributed over (chunk, slice, lane)
/// so that every thread decodes even when a chunk has fewer lanes than the
/// block has threads. Caller must issue __syncthreads() before any thread
/// reads from `dst`.
template <typename T>
__device__ inline void bitunpack(const T *__restrict packed,
                                 T *__restrict dst,
                                 uint64_t chunk_start,
                                 uint32_t chunk_len,
                                 const struct SourceOp &src) {
    const uint32_t bw = src.params.bitunpack.bit_width;
    const uint32_t words_per_block = FL_LANES<T> * bw;
    const uint32_t elem_off = src.params.bitunpack.element_offset;
    const uint32_t dst_off = (chunk_start + elem_off) % FL_CHUNK;
    const uint64_t first_block = (chunk_start + elem_off) / FL_CHUNK;

    static_assert((ELEMENTS_PER_BLOCK % FL_CHUNK) == 0);
    const uint32_t n_chunks = (chunk_len + dst_off + FL_CHUNK - 1) / FL_CHUNK;

    constexpr uint32_t work_per_chunk = FL_LANES<T> * LANE_SLICES<T>;
    for (uint32_t work = threadIdx.x; work < n_chunks * work_per_chunk; work += blockDim.x) {
        const uint32_t c = work / work_per_chunk;
        const uint32_t lane = work % FL_LANES<T>;
        const uint32_t slice = (work % work_per_chunk) / FL_LANES<T>;
        bit_unpack_lane_slice<T>(packed + (first_block + c) * words_per_block,
                                 dst + c * FL_CHUNK,
                                 lane,
                                 bw,
                                 slice);
    }

    // Apply BitPacked patches once every chunk has decoded, matching the standalone kernel pattern.
    if (src.params.bitunpack.patches_ptr != 0) {
        __syncthreads();
        const auto &patches = *reinterpret_cast<const GPUPatches *>(src.params.bitunpack.patches_ptr);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            scatter_patches_chunk<T>(patches, dst + c * FL_CHUNK, first_block + c);
        }
    }
}

/// Dispatch bitunpack at the source's native element width, then widen
/// to T in-place so all downstream scalar ops and smem consumers see
/// T-sized elements. Falls back to the direct `bitunpack<T>` path when
/// the source ptype already matches T. Issues __syncthreads() before
/// returning on all paths.
///
/// Accepts explicit chunk_start / chunk_len so it works for both input
/// stages (full decode with chunk_start=0, chunk_len=stage.len) and
/// the output stage (tiled with varying chunk_start / chunk_len).
template <typename T>
__device__ inline void bitunpack_typed(T *__restrict dst,
                                       const void *__restrict packed,
                                       uint64_t chunk_start,
                                       uint32_t chunk_len,
                                       const struct SourceOp &src,
                                       PTypeTag source_ptype) {
    // Fast path: source width matches T — no widening needed.
    if (ptype_byte_width(source_ptype) == sizeof(T)) {
        bitunpack<T>(reinterpret_cast<const T *>(packed), dst, chunk_start, chunk_len, src);
        __syncthreads();
        return;
    }

    // Compute total elements written by bitunpack (including alignment
    // padding) so widen_inplace covers the full scratch region.
    const uint32_t elem_off = src.params.bitunpack.element_offset;
    const uint32_t dst_off = (chunk_start + elem_off) % FL_CHUNK;
    const uint32_t n_chunks = (chunk_len + dst_off + FL_CHUNK - 1) / FL_CHUNK;
    const uint32_t total_elems = n_chunks * FL_CHUNK;

    // Narrow source: unpack at native width, then widen to T.
    switch (source_ptype) {
    case PTYPE_U8:
    case PTYPE_I8: {
        auto *narrow = reinterpret_cast<uint8_t *>(dst);
        bitunpack<uint8_t>(reinterpret_cast<const uint8_t *>(packed), narrow, chunk_start, chunk_len, src);
        __syncthreads();
        widen_inplace<T, uint8_t>(dst, total_elems);
        break;
    }
    case PTYPE_U16:
    case PTYPE_I16: {
        auto *narrow = reinterpret_cast<uint16_t *>(dst);
        bitunpack<uint16_t>(reinterpret_cast<const uint16_t *>(packed), narrow, chunk_start, chunk_len, src);
        __syncthreads();
        widen_inplace<T, uint16_t>(dst, total_elems);
        break;
    }
    case PTYPE_U32:
    case PTYPE_I32:
    case PTYPE_F32: {
        auto *narrow = reinterpret_cast<uint32_t *>(dst);
        bitunpack<uint32_t>(reinterpret_cast<const uint32_t *>(packed), narrow, chunk_start, chunk_len, src);
        __syncthreads();
        widen_inplace<T, uint32_t>(dst, total_elems);
        break;
    }
    default:
        __builtin_unreachable();
    }
}

/// Returns this thread's row for value `i`; `base` is an exact row for N == 1 and a tile start otherwise.
template <uint32_t N, typename Index>
__device__ inline Index thread_pos(Index base, uint32_t i) {
    if constexpr (N == 1) {
        return base;
    }
    return base + i * blockDim.x + threadIdx.x;
}

/// Read N values from a source op into `out`.
///
/// Dispatches on `src.op_code` to handle each encoding:
///   BITUNPACK — read from `smem_src` at `smem_base` offset.
///   LOAD      — read from `raw_input` via load_element (type-widening).
///   SEQUENCE  — compute base + pos × multiplier in registers.
///   RUNEND    — forward-scan ends/values in smem using runend_cursors.
///
/// Position calculation:
///   N > 1 (batched): pos = base + j·blockDim.x + threadIdx.x.
///                    Caller passes the tile base WITHOUT threadIdx.x.
///   N = 1 (single):  base is the exact position. No stride added.
template <typename T, uint32_t N>
__device__ inline void source_op(T *out,
                                 const struct SourceOp &src,
                                 const void *raw_input,
                                 PTypeTag ptype,
                                 const T *smem_src,
                                 uint32_t smem_base,
                                 uint64_t global_base,
                                 char *__restrict smem) {

    switch (src.op_code) {
    case SourceOp::BITUNPACK: {
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            out[j] = smem_src[thread_pos<N>(smem_base, j)];
        }
        return;
    }
    case SourceOp::LOAD: {
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            out[j] = load_element<T>(raw_input, ptype, thread_pos<N>(global_base, j));
        }
        return;
    }
    case SourceOp::SEQUENCE: {
        const T base = static_cast<T>(src.params.sequence.base);
        const T mul = static_cast<T>(src.params.sequence.multiplier);
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            out[j] = base + static_cast<T>(thread_pos<N>(global_base, j)) * mul;
        }
        return;
    }
    case SourceOp::RUNEND: {
        const T *ends = reinterpret_cast<const T *>(smem + src.params.runend.ends_smem_byte_offset);
        const T *values = reinterpret_cast<const T *>(smem + src.params.runend.values_smem_byte_offset);
        const uint64_t num_runs = src.params.runend.num_runs;
        const uint64_t offset = src.params.runend.offset;
        uint64_t &run = runend_cursors[threadIdx.x];
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            const uint64_t pos = thread_pos<N>(global_base, j) + offset;
            while (run < num_runs && static_cast<uint64_t>(ends[run]) <= pos) {
                run++;
            }
            out[j] = values[min(run, num_runs - 1)];
        }
        return;
    }
    default:
        __builtin_unreachable();
    }
}

/// Apply `num_ops` scalar ops in plan order to a batch of `N` values.
template <typename T, uint32_t N>
__device__ inline void apply_scalar_ops(T *values,
                                        const struct ScalarOp *ops,
                                        uint8_t num_ops,
                                        uint64_t global_base,
                                        char *__restrict smem) {
    for (uint8_t idx = 0; idx < num_ops; ++idx) {
        const auto &op = ops[idx];
        switch (op.op_code) {
        case ScalarOp::FOR: {
            // Fused lanes may be wider than this FoR type; wrap before a downstream Dict gather.
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                const uint64_t decoded = static_cast<uint64_t>(values[i]) + op.params.frame_of_ref.reference;
                values[i] = static_cast<T>(wrap_to_ptype(decoded, op.output_ptype));
            }
            break;
        }
        case ScalarOp::ZIGZAG: {
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                values[i] = (values[i] >> 1) ^ static_cast<T>(-(values[i] & 1));
            }
            break;
        }
        case ScalarOp::ALP: {
            if constexpr (sizeof(T) == 4) {
                // The plan builder stores f32 F10/IF10 table entries as f64
                // in AlpParams. The round-trip f32→f64→f32 is exact per the
                // C++ standard: [conv.fpprom] guarantees the widening is
                // value-preserving, and [conv.double] guarantees the narrowing
                // recovers the original value when it is exactly representable
                // in the destination type (which it is, having originated as f32).
                const float f = static_cast<float>(op.params.alp.f);
                const float e = static_cast<float>(op.params.alp.e);
#pragma unroll
                for (uint32_t i = 0; i < N; ++i) {
                    float r = static_cast<float>(static_cast<int32_t>(values[i])) * f * e;
                    values[i] = static_cast<T>(__float_as_uint(r));
                }
            } else if constexpr (sizeof(T) == 8) {
                const double f = op.params.alp.f, e = op.params.alp.e;
#pragma unroll
                for (uint32_t i = 0; i < N; ++i) {
                    double r = static_cast<double>(static_cast<int64_t>(values[i])) * f * e;
                    // __double_as_longlong reinterprets f64 bits as int64, and
                    // static_cast to T (uint64_t) preserves the bit pattern
                    // under C++20's two's complement guarantee.
                    values[i] = static_cast<T>(__double_as_longlong(r));
                }
            }
            // ALP patches are scattered cooperatively after the stage has decoded.
            // Looking up patches here would restart a chunk cursor for every value,
            // turning sparse exception handling into O(values * patches).
            break;
        }
        case ScalarOp::DICT_BOUNDED: {
            // The planner proved that the dictionary covers the entire unpatched code range.
            const T *dict = reinterpret_cast<const T *>(smem + op.params.dict.values_smem_byte_offset);
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                values[i] = dict[static_cast<uint32_t>(values[i])];
            }
            break;
        }
        case ScalarOp::DICT: {
            const T *dict = reinterpret_cast<const T *>(smem + op.params.dict.values_smem_byte_offset);
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                // Match the standalone gather for out-of-range codes, including corrupt input.
                const uint64_t code = static_cast<uint64_t>(values[i]);
                values[i] = code < op.params.dict.values_len ? dict[code] : T {};
            }
            break;
        }
        case ScalarOp::CAST:
            // Values are casted as part of LOAD as defined by the dispatch plan.
            break;
        case ScalarOp::ALPRD: {
            if constexpr (sizeof(T) >= 4) {
                const auto &params = op.params.alprd;
                const auto *codes = reinterpret_cast<const uint16_t *>(params.codes_ptr);
                const auto *dictionary = reinterpret_cast<const uint16_t *>(
                    reinterpret_cast<const uint8_t *>(&op) + params.dictionary_byte_offset);
#pragma unroll
                for (uint32_t i = 0; i < N; ++i) {
                    const uint64_t pos = thread_pos<N>(global_base, i) + params.codes_offset;
                    const uint32_t code = unpack_u16(codes, pos, params.code_bit_width);
                    const T left = dictionary[code % ALPRD_DICTIONARY_CAPACITY];
                    values[i] |= left << params.right_bit_width;
                }
            } else {
                __builtin_unreachable();
            }
            break;
        }
        case ScalarOp::EXTEND: {
            using Signed = std::make_signed_t<T>;
            const PTypeTag source = op.params.extend.source_ptype;
            const uint32_t shift = (sizeof(T) - ptype_byte_width(source)) * 8;
            if (source == ptype_to_unsigned(source)) {
                const T mask = static_cast<T>(~T {0}) >> shift;
#pragma unroll
                for (uint32_t i = 0; i < N; ++i) {
                    values[i] &= mask;
                }
            } else {
#pragma unroll
                for (uint32_t i = 0; i < N; ++i) {
                    values[i] =
                        static_cast<T>(static_cast<Signed>(static_cast<T>(values[i] << shift)) >> shift);
                }
            }
            break;
        }
        default:
            __builtin_unreachable();
        }
    }
}

/// Decode a batch at `global_base`, applying its stage's scalar ops in plan order.
template <typename T, uint32_t N>
__device__ inline void decode_batch(T *values,
                                    const Stage &stage,
                                    const T *smem_src,
                                    uint32_t smem_base,
                                    uint64_t global_base,
                                    char *__restrict smem) {
    source_op<T, N>(values,
                    stage.source,
                    reinterpret_cast<const void *>(stage.input_ptr),
                    stage.source_ptype,
                    smem_src,
                    smem_base,
                    global_base,
                    smem);
    apply_scalar_ops<T, N>(values, stage.scalar_ops, stage.num_scalar_ops, global_base, smem);
}

// ═══════════════════════════════════════════════════════════════════════════
// Shared stage helpers — smem decode & FastLanes delta execution
// ═══════════════════════════════════════════════════════════════════════════

/// Whether any stage in the plan may execute a `ScalarOp::DELTA` chunk scan in shared memory.
enum class DeltaMode {
    /// Standard path with no delta support compiled in.
    Disabled,
    /// Delta-capable path supporting `ScalarOp::DELTA` in both input and output stages.
    Enabled,
};

/// Maps an output index `output_idx` in `[0, FL_CHUNK)` to its index in the FastLanes transposed
/// layout. `FL_ORDER` is its own inverse, so iterating in output order keeps global stores
/// coalesced.
__device__ inline uint32_t fl_untranspose_index(uint32_t output_idx) {
    return (output_idx % 8) * 128 + FL_ORDER[(output_idx / 8) % 8] * 16 + output_idx / 64;
}

/// Undo FastLanes delta in place for one 1024-element chunk staged in shared memory.
///
/// `tile` holds the chunk's deltas in the transposed layout and `base` holds its `FL_LANES<T>`
/// lane bases. When `BLOCK_SIZE > FL_LANES<T>` (`u32`, `u64`), adjacent threads in the same warp
/// split each lane and combine slice totals via `__shfl_up_sync`, needing no extra smem.
/// Leaves the undeltaed chunk in `tile` in transposed order.
template <typename T>
__device__ __noinline__ void undelta_chunk_inplace(T *__restrict tile, const T *__restrict base) {
    static_assert(SMEM_TILE_SIZE == FL_CHUNK);
    constexpr uint32_t LANES = FL_LANES<T>;
    constexpr uint32_t ROWS = FL_CHUNK / LANES;
    constexpr uint32_t SLICES = BLOCK_SIZE > LANES ? BLOCK_SIZE / LANES : 1;
    constexpr uint32_t SLICE_ROWS = ROWS / SLICES;
    static_assert(ROWS % SLICES == 0);
    static_assert(SLICES <= 32 && (SLICES & (SLICES - 1)) == 0);

    if constexpr (SLICES == 1) {
        for (uint32_t lane = threadIdx.x; lane < LANES; lane += blockDim.x) {
            T running = base[lane];
            for (uint32_t row = 0; row < ROWS; ++row) {
                const uint32_t idx = INDEX(row, lane);
                running = static_cast<T>(running + tile[idx]);
                tile[idx] = running;
            }
        }
    } else {
        static_assert(LANES * SLICES == BLOCK_SIZE);
        const uint32_t lane = threadIdx.x / SLICES;
        const uint32_t slice = threadIdx.x % SLICES;
        const uint32_t first_row = slice * SLICE_ROWS;

        T sum = 0;
        if (slice + 1 < SLICES) {
            for (uint32_t row = first_row; row < first_row + SLICE_ROWS; ++row) {
                sum = static_cast<T>(sum + tile[INDEX(row, lane)]);
            }
        }

        T prefix = sum;
#pragma unroll
        for (uint32_t step = 1; step < SLICES; step <<= 1) {
            const T other = __shfl_up_sync(0xffffffff, prefix, step, SLICES);
            if (slice >= step) {
                prefix = static_cast<T>(prefix + other);
            }
        }

        T running = static_cast<T>(base[lane] + static_cast<T>(prefix - sum));
        for (uint32_t row = first_row; row < first_row + SLICE_ROWS; ++row) {
            const uint32_t idx = INDEX(row, lane);
            running = static_cast<T>(running + tile[idx]);
            tile[idx] = running;
        }
    }
    __syncthreads();
}

/// Decode `len` elements starting at `start` of `stage` into `smem_out`, applying
/// `stage.scalar_ops` in place. Returns the shifted pointer past any leading `BITUNPACK`
/// sub-chunk prefix.
template <typename T>
__device__ inline T *decode_stage_to_smem(const Stage &stage,
                                          T *__restrict smem_out,
                                          uint64_t start,
                                          uint32_t len,
                                          char *__restrict smem) {
    const auto &src = stage.source;

    if (src.op_code == SourceOp::BITUNPACK) {
        bitunpack_typed<T>(smem_out,
                           reinterpret_cast<const void *>(stage.input_ptr),
                           start,
                           len,
                           src,
                           stage.source_ptype);
        smem_out += (start + src.params.bitunpack.element_offset) % SMEM_TILE_SIZE;

        if (stage.num_scalar_ops > 0) {
            for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
                T val;
                decode_batch<T, 1>(&val, stage, smem_out, i, start + i, smem);
                smem_out[i] = val;
            }
            // Write barrier: scalar ops applied in-place, smem region is
            // now fully populated for subsequent stages to read.
            __syncthreads();
        }
    } else {
        if (src.op_code == SourceOp::RUNEND) {
            // Seed each thread's cursor with the run containing its first
            // strided position so RUNEND's forward-scan avoids a binary search
            // per element.
            const T *ends = reinterpret_cast<const T *>(smem + src.params.runend.ends_smem_byte_offset);
            runend_cursors[threadIdx.x] =
                upper_bound(ends, src.params.runend.num_runs, start + threadIdx.x + src.params.runend.offset);
        }
        for (uint32_t i = threadIdx.x; i < len; i += blockDim.x) {
            T val;
            decode_batch<T, 1>(&val, stage, nullptr, 0, start + i, smem);
            smem_out[i] = val;
        }
        // Write barrier: smem region is fully populated for subsequent
        // stages to read.
        __syncthreads();
    }

    return smem_out;
}

/// Returns the index of `ScalarOp::DELTA` in `stage.scalar_ops`, or `nullopt` if absent.
__device__ inline cuda::std::optional<uint8_t> find_delta_op(const Stage &stage) {
    for (uint8_t i = 0; i < stage.num_scalar_ops; ++i) {
        if (stage.scalar_ops[i].op_code == ScalarOp::DELTA) {
            return i;
        }
    }
    return cuda::std::nullopt;
}

/// Execute a stage containing `ScalarOp::DELTA` at `delta_idx`: decodes each 1024-element chunk
/// of pre-delta values into `scratch`, undoes the FastLanes delta in place, then untransposes,
/// applies post-delta scalar ops, and writes to `dst`.
template <typename T, StoreMode STORE_MODE>
__device__ void execute_delta_stage(StageOutput<T, STORE_MODE> dst,
                                    const Stage &stage,
                                    uint8_t delta_idx,
                                    T *__restrict scratch,
                                    char *__restrict smem,
                                    uint64_t range_start,
                                    uint32_t range_len) {
    const auto &delta = stage.scalar_ops[delta_idx].params.delta;
    const T *bases = reinterpret_cast<const T *>(delta.bases_ptr);
    const ScalarOp *post_ops = stage.scalar_ops + delta_idx + 1;
    const uint8_t num_post_ops = stage.num_scalar_ops - delta_idx - 1;
    Stage pre_stage = stage;
    pre_stage.num_scalar_ops = delta_idx;

    for (uint32_t elem_idx = 0; elem_idx < range_len;) {
        const uint64_t physical_pos = range_start + elem_idx + delta.offset;
        const uint32_t smem_align = static_cast<uint32_t>(physical_pos % FL_CHUNK);
        const uint32_t chunk_len = min(FL_CHUNK - smem_align, range_len - elem_idx);
        const uint64_t chunk = physical_pos / FL_CHUNK;

        decode_stage_to_smem<T>(pre_stage, scratch, chunk * FL_CHUNK, FL_CHUNK, smem);
        undelta_chunk_inplace<T>(scratch, bases + chunk * FL_LANES<T>);

        for (uint32_t i = threadIdx.x; i < chunk_len; i += blockDim.x) {
            const uint64_t gpos = range_start + elem_idx + i;
            T val = scratch[fl_untranspose_index(smem_align + i)];
            apply_scalar_ops<T, 1>(&val, post_ops, num_post_ops, gpos, smem);
            dst.store(gpos, val);
        }
        __syncthreads();
        elem_idx += chunk_len;
    }

    scatter_scalar_patches<T>(stage, dst, range_start, range_len);
}

// ═══════════════════════════════════════════════════════════════════════════
// Output stage — batch decode → streaming store
// ═══════════════════════════════════════════════════════════════════════════
//
// BITUNPACK tiles at SMEM_TILE_SIZE: cooperative unpack → smem → sync →
// batched read.  LOAD, SEQUENCE, and RUNEND need no smem scratch and
// process the full block in a single outer iteration, tiled by tile_idx.

/// How many elements to process in this BITUNPACK tile iteration.
/// The first tile may be shorter due to `element_offset` alignment;
/// the last tile may be shorter because we've reached `block_len`.
__device__ inline uint32_t bitunpack_tile_len(const Stage &stage, uint32_t block_len, uint32_t tile_off) {
    const uint32_t off = (tile_off == 0) ? stage.source.params.bitunpack.element_offset : 0;
    return min(SMEM_TILE_SIZE - off, block_len - tile_off);
}

/// Process the final / output stage: decode source → apply scalar ops →
/// streaming-store to global memory. Handles the full block, tiling through
/// smem scratch for BITUNPACK.
template <typename T, DeltaMode DELTA_MODE, StoreMode MODE>
__device__ void execute_output_stage(StageOutput<T, MODE> output,
                                     const Stage &stage,
                                     char *__restrict smem,
                                     uint64_t block_start,
                                     uint32_t block_len) {
    if constexpr (DELTA_MODE == DeltaMode::Enabled) {
        if (const auto delta_idx = find_delta_op(stage)) {
            execute_delta_stage(output,
                                stage,
                                *delta_idx,
                                reinterpret_cast<T *>(smem + stage.smem_byte_offset),
                                smem,
                                block_start,
                                block_len);
            return;
        }
    }

    // Cap at 4 values per thread per tile to minimise register pressure.
    constexpr uint32_t VALUES_PER_TILE = (32 / sizeof(T)) < 4 ? (32 / sizeof(T)) : 4;
    const uint32_t tile_size = blockDim.x * VALUES_PER_TILE;

    const auto &src = stage.source;

    if (src.op_code == SourceOp::RUNEND) {
        const T *ends = reinterpret_cast<const T *>(smem + src.params.runend.ends_smem_byte_offset);
        runend_cursors[threadIdx.x] = upper_bound(ends,
                                                  src.params.runend.num_runs,
                                                  block_start + threadIdx.x + src.params.runend.offset);
    }

    for (uint32_t elem_idx = 0; elem_idx < block_len;) {
        uint32_t chunk_len;
        const T *smem_src = nullptr;

        if (src.op_code == SourceOp::BITUNPACK) {
            chunk_len = bitunpack_tile_len(stage, block_len, elem_idx);
            T *scratch = reinterpret_cast<T *>(smem + stage.smem_byte_offset);
            bitunpack_typed<T>(scratch,
                               reinterpret_cast<const void *>(stage.input_ptr),
                               block_start + elem_idx,
                               chunk_len,
                               src,
                               stage.source_ptype);
            const uint32_t align = (block_start + elem_idx + src.params.bitunpack.element_offset) % FL_CHUNK;
            smem_src = scratch + align;
        } else {
            chunk_len = block_len;
        }

        const uint32_t tile_count = chunk_len / tile_size;
        for (uint32_t tile_idx = 0; tile_idx < tile_count; ++tile_idx) {
            const uint64_t tile_start = block_start + elem_idx + static_cast<uint64_t>(tile_idx) * tile_size;
            T values[VALUES_PER_TILE];

            decode_batch<T, VALUES_PER_TILE>(values, stage, smem_src, tile_idx * tile_size, tile_start, smem);

#pragma unroll
            for (uint32_t j = 0; j < VALUES_PER_TILE; ++j) {
                output.store(thread_pos<VALUES_PER_TILE>(tile_start, j), values[j]);
            }
        }

        const uint32_t rem = tile_count * tile_size;
        for (uint32_t i = rem + threadIdx.x; i < chunk_len; i += blockDim.x) {
            const uint64_t gpos = block_start + elem_idx + i;
            T val;
            decode_batch<T, 1>(&val, stage, smem_src, i, gpos, smem);
            output.store(gpos, val);
        }

        if (src.op_code == SourceOp::BITUNPACK) {
            // Read barrier: all threads finished reading scratch, safe to
            // overwrite it with the next chunk's bitunpack.
            __syncthreads();
        }
        elem_idx += chunk_len;
    }

    scatter_scalar_patches<T>(stage, output, block_start, block_len);
}

// ═══════════════════════════════════════════════════════════════════════════
// Input stages — decode dependencies into shared memory for the output stage
// ═══════════════════════════════════════════════════════════════════════════

/// Decode one input stage (dict values, run-end endpoints, etc.) into its
/// shared memory region so the output stage can reference it later.
/// Applies any scalar ops in-place before returning.
///
/// Unlike execute_output_stage, this does not tile — the entire stage is
/// decoded in one pass. The output stage needs random access into these
/// smem regions (e.g. DICT gathers by arbitrary code value), so the data
/// must be fully resident. The smem limit check in the Rust plan builder
/// ensures the stage fits; if it doesn't, the plan falls back to Unfused.
template <typename T, DeltaMode DELTA_MODE>
__device__ void execute_input_stage(const Stage &stage,
                                    char *__restrict smem,
                                    [[maybe_unused]] uint32_t scratch_byte_offset) {
    T *smem_out = reinterpret_cast<T *>(smem + stage.smem_byte_offset);
    if constexpr (DELTA_MODE == DeltaMode::Enabled) {
        if (const auto delta_idx = find_delta_op(stage)) {
            execute_delta_stage<T, StoreMode::Shared>({smem_out},
                                                      stage,
                                                      *delta_idx,
                                                      reinterpret_cast<T *>(smem + scratch_byte_offset),
                                                      smem,
                                                      0,
                                                      stage.len);
            return;
        }
    }
    smem_out = decode_stage_to_smem<T>(stage, smem_out, 0, stage.len, smem);
    scatter_scalar_patches<T, StoreMode::Shared>(stage, {smem_out}, 0, stage.len);
}

// ═══════════════════════════════════════════════════════════════════════════
// Kernel entry
// ═══════════════════════════════════════════════════════════════════════════

/// How each thread block traverses ranges of `ELEMENTS_PER_BLOCK` input rows.
enum class LoopMode {
    /// Each block processes one range (`blockIdx.x * ELEMENTS_PER_BLOCK`).
    SingleRange,
    /// Each block grid-stride loops across ranges, amortizing input-stage decodes into smem.
    LoopRanges,
    /// Grid-stride over input ranges, skipping empty ones and compacting selected rows.
    Filtered,
};

/// Kernel entry point. Parses the packed plan, runs all input stages to
/// populate shared memory, then runs the output stage to produce results.
///
/// `LOOP_MODE` and `DELTA_MODE` are separate kernel instantiations because
/// their extra control flow increases register spills on plans that don't
/// need them.
template <typename T, LoopMode LOOP_MODE, DeltaMode DELTA_MODE>
__device__ void
dynamic_dispatch(T *__restrict output, uint64_t array_len, const uint8_t *__restrict packed_plan) {
    extern __shared__ char smem[];

    constexpr bool filtered = LOOP_MODE == LoopMode::Filtered;
    const auto *hdr = reinterpret_cast<const struct PlanHeader *>(packed_plan);
    const uint8_t *params = packed_plan + sizeof(struct PlanHeader);
    const uint8_t *cursor = params + (filtered ? sizeof(FilterOffsets) : 0);
    const uint8_t last = hdr->num_stages - 1;

    // Input stages with `ScalarOp::DELTA` borrow the output stage's scratch tile, which is free
    // until all input stages finish.
    uint32_t scratch_byte_offset = 0;
    if constexpr (DELTA_MODE == DeltaMode::Enabled) {
        const uint8_t *scan = cursor;
        for (uint8_t i = 0; i < last; ++i) {
            parse_stage(scan);
        }
        scratch_byte_offset = parse_stage(scan).smem_byte_offset;
    }

    for (uint8_t i = 0; i < last; ++i) {
        execute_input_stage<T, DELTA_MODE>(parse_stage(cursor), smem, scratch_byte_offset);
    }

    const Stage output_stage = parse_stage(cursor);
    // Filtered launches pass the compacted length, but ranges span the input.
    const uint64_t input_len = filtered ? output_stage.len : array_len;
    auto run_range = [&](uint64_t block_start, auto dst) {
        const uint64_t block_end = min(block_start + ELEMENTS_PER_BLOCK, input_len);
        const uint32_t block_len = static_cast<uint32_t>(block_end - block_start);
        execute_output_stage<T, DELTA_MODE>(dst, output_stage, smem, block_start, block_len);
    };

    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * ELEMENTS_PER_BLOCK;
    const StageOutput<T, StoreMode::Streaming> streaming {output};
    if constexpr (LOOP_MODE == LoopMode::SingleRange) {
        run_range(first, streaming);
        return;
    }

    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * ELEMENTS_PER_BLOCK;
    for (uint64_t start = first; start < input_len; start += grid_stride) {
        if constexpr (filtered) {
            const auto *filter = reinterpret_cast<const FilterOffsets *>(params);
            __shared__ FilterWord words[BLOCK_SIZE];
            if (!prepare_filter(*filter, words, start, input_len)) {
                continue;
            }
            run_range(start, StageOutput<T, StoreMode::Filtered> {output, words});
            __syncthreads(); // Finish all stores and patches before reusing words.
        } else {
            run_range(start, streaming);
        }
    }
}

// Kernels are instantiated only for unsigned integer types. Signed and
// floating-point arrays reuse the unsigned kernel of the same width —
// the data is bit-identical under reinterpretation, and all arithmetic
// in the pipeline (FoR add, ZigZag decode, ALP decode, DICT gather) is
// correct on the unsigned representation. The one place where signedness
// matters is load_element(), which dispatches on the per-op PTypeTag to
// sign-extend or zero-extend when widening a narrow source to T.

/// Generates the decode entry points for one output width. Both `_filter` and `_filter_delta`
/// take the selected row count and read the input length from the output stage. `_filter_delta`
/// also supports delta decoding in dependency stages and the output stage.
#define GENERATE_KERNEL(suffix, Type)                                                                        \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, 32)                                             \
        dynamic_dispatch_##suffix(Type *__restrict output,                                                   \
                                  uint64_t array_len,                                                        \
                                  const __grid_constant__ struct DispatchPlanParam plan) {                   \
        dynamic_dispatch<Type, LoopMode::SingleRange, DeltaMode::Disabled>(output, array_len, plan.bytes);   \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, 32)                                             \
        dynamic_dispatch_##suffix##_loop_ranges(Type *__restrict output,                                     \
                                                uint64_t array_len,                                          \
                                                const __grid_constant__ struct DispatchPlanParam plan) {     \
        dynamic_dispatch<Type, LoopMode::LoopRanges, DeltaMode::Disabled>(output, array_len, plan.bytes);    \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, 16)                                             \
        dynamic_dispatch_##suffix##_delta(Type *__restrict output,                                           \
                                          uint64_t array_len,                                                \
                                          const __grid_constant__ struct DispatchPlanParam plan) {           \
        dynamic_dispatch<Type, LoopMode::LoopRanges, DeltaMode::Enabled>(output, array_len, plan.bytes);     \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, 16)                                             \
        dynamic_dispatch_##suffix##_filter(Type *__restrict output,                                          \
                                           uint64_t array_len,                                               \
                                           const __grid_constant__ struct DispatchPlanParam plan) {          \
        dynamic_dispatch<Type, LoopMode::Filtered, DeltaMode::Disabled>(output, array_len, plan.bytes);      \
    }                                                                                                        \
    extern "C" __global__ void __launch_bounds__(BLOCK_SIZE, 16)                                             \
        dynamic_dispatch_##suffix##_filter_delta(Type *__restrict output,                                    \
                                                 uint64_t array_len,                                         \
                                                 const __grid_constant__ struct DispatchPlanParam plan) {    \
        dynamic_dispatch<Type, LoopMode::Filtered, DeltaMode::Enabled>(output, array_len, plan.bytes);       \
    }

FOR_EACH_UNSIGNED_INT(GENERATE_KERNEL)
