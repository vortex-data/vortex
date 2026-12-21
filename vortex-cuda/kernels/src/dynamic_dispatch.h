// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

/// Dynamic dispatch plan shared between the host plan builder and the GPU kernel.
///
/// The plan builder walks an encoding tree and emits a linear sequence of
/// stages. The kernel executes stages in order within a single launch.
///
/// ## Stage plan
///
/// The plan is packed as a variable-length byte buffer, passed to the kernel
/// by value in a `DispatchPlanParam` kernel parameter.
///
/// Layout (contiguous bytes):
///   [PlanHeader]
///   [FilterOffsets, filtered kernels only]
///   [PackedStage 0][ScalarOp × N0]
///   [PackedStage 1][ScalarOp × N1]
///   ...
///   [ALP-RD dictionaries, if any]
///
/// ## Per-op type tracking
///
/// Each source op and scalar op may produce a different PType than its input.
/// For example, DICT transforms codes (e.g. u8) into values (e.g. f32), and
/// ALP transforms encoded integers into floats (e.g. i32 → f32, i64 → f64).
///
/// `PTypeTag` is a compact enum that identifies the primitive type at each
/// point in the pipeline. The kernel uses it to dispatch typed memory
/// operations (LOAD, BITUNPACK) and cross-stage references (DICT gather,
/// RUNEND lookup) at the correct element width and signedness.

#pragma once

#include <stdint.h>

#include "alp_rd.h"

/// Compact tag identifying a Vortex PType for GPU dispatch.
///
/// NOTE: These values intentionally skip F16 (which Rust PType includes),
/// so numeric values do NOT match Rust PType directly. The Rust
/// `ptype_to_tag()` function handles the mapping at plan-build time.
///
/// The kernel uses this to:
/// - Select the correct element width for LOAD / BITUNPACK source ops.
/// - Index shared memory at the correct stride for DICT / RUNEND cross-stage
///   references.
/// - Distinguish int vs float for ALP decode.
enum PTypeTag : uint8_t {
    PTYPE_U8 = 0,
    PTYPE_U16 = 1,
    PTYPE_U32 = 2,
    PTYPE_U64 = 3,
    PTYPE_I8 = 4,
    PTYPE_I16 = 5,
    PTYPE_I32 = 6,
    PTYPE_I64 = 7,
    PTYPE_F32 = 8,
    PTYPE_F64 = 9,
};

/// Return the unsigned equivalent of a PTypeTag (same width).
#ifdef __cplusplus
#ifdef __CUDACC__
#define PTYPE_HOST_DEVICE __host__ __device__
#else
#define PTYPE_HOST_DEVICE
#endif
PTYPE_HOST_DEVICE constexpr PTypeTag ptype_to_unsigned(PTypeTag tag) {
    switch (tag) {
    case PTYPE_I8:
        return PTYPE_U8;
    case PTYPE_I16:
        return PTYPE_U16;
    case PTYPE_I32:
    case PTYPE_F32:
        return PTYPE_U32;
    case PTYPE_I64:
    case PTYPE_F64:
        return PTYPE_U64;
    default:
        return tag;
    }
}

PTYPE_HOST_DEVICE constexpr uint8_t ptype_byte_width(PTypeTag tag) {
    switch (tag) {
    case PTYPE_U8:
    case PTYPE_I8:
        return 1;
    case PTYPE_U16:
    case PTYPE_I16:
        return 2;
    case PTYPE_U32:
    case PTYPE_I32:
    case PTYPE_F32:
        return 4;
    case PTYPE_U64:
    case PTYPE_I64:
    case PTYPE_F64:
        return 8;
    default:
        return 0;
    }
}
#endif

/// Number of threads per CUDA block.
#define BLOCK_SIZE 64

/// Elements processed per CUDA block.
#define ELEMENTS_PER_BLOCK 2048

/// Each tile is flushed to global before the next is decoded.
#define SMEM_TILE_SIZE 1024

/// Fixed shared memory declared in the kernel (bytes), excluded from
/// the dynamic shared memory budget. Accounts for
/// `runend_cursors[BLOCK_SIZE]` — one uint64_t cursor per thread.
///
/// Uses a literal (64 * 8 = 512) instead of `BLOCK_SIZE * sizeof(uint64_t)`
/// so that bindgen can export it as a Rust constant (bindgen cannot evaluate
/// expressions involving other macros or sizeof).
#define KERNEL_FIXED_SHARED_BYTES 512

/// Filtered kernels also cache a 32-bit mask word and its output offset per thread.
#define FILTER_SHARED_BYTES 512

/// Up to this many 1,024-row tiles, sum counts directly instead of scanning them.
#define FILTER_MAX_BOUNDED_TILES 1025

#ifdef __cplusplus
extern "C" {
#endif

/// Parameters for source ops, which decode data into a stage's shared memory region.
///
/// patches_ptr lives on the union variant that owns it (BitunpackParams,
/// AlpParams) — not per-stage — so the pointer is tied to its op.
/// Growing a union grows every ScalarOp/SourceOp read in the tile loop.
/// Both parameter unions fit in 24 bytes.
union SourceParams {
    /// Unpack FastLanes bit-packed data.
    struct BitunpackParams {
        uint8_t bit_width;
        uint32_t element_offset; // Sub-byte offset
        uint64_t patches_ptr;    // device pointer to GPUPatches struct (0 = none)
    } bitunpack;

    /// Copy from global to shared memory.
    struct LoadParams {
        uint8_t _placeholder;
    } load;

    /// Decode run-end encoding using ends and values already in shared memory.
    ///
    /// The smem offsets are byte offsets so that ends and values can have
    /// different element widths.
    struct RunEndParams {
        uint32_t ends_smem_byte_offset;   // byte offset to decoded ends in smem
        uint32_t values_smem_byte_offset; // byte offset to decoded values in smem
        uint64_t num_runs;
        uint64_t offset; // slice offset into the run-end encoded array
    } runend;

    /// Generate a linear sequence: `value[i] = base + i * multiplier`.
    struct SequenceParams {
        int64_t base;
        int64_t multiplier;
    } sequence;
};

struct SourceOp {
    enum SourceOpCode { BITUNPACK, LOAD, RUNEND, SEQUENCE } op_code;
    union SourceParams params;
};

/// Scalar ops: element-wise transforms in registers.
///
/// Each scalar op declares its `output_ptype` — the PType of the values it
/// produces. Most ops preserve the input type (FOR, ZIGZAG), but some
/// change it:
///   - ALP: encoded int → float (e.g. i32 → f32, i64 → f64)
///   - DICT, DICT_BOUNDED: codes type → values type (e.g. u8 → u32)
///   - CAST: current type → requested output type
///   - EXTEND: narrow integer → wider integer of the same signedness
///   - ALPRD: right bits → float bits of the same width
///
/// The plan builder uses `output_ptype` to determine the element width
/// for shared memory allocation and to propagate type information
/// through the pipeline.
union ScalarParams {
    struct FoRParams {
        uint64_t reference;
    } frame_of_ref;

    struct AlpParams {
        double f;
        double e;
        uint64_t patches_ptr; // device pointer to GPUPatches struct (0 = none)
    } alp;

    /// Dictionary gather: use current value as index into decoded values in smem.
    ///
    /// `values_smem_byte_offset` is a byte offset so that values can have
    /// a different element width than the codes. The plan builder uses
    /// `output_ptype` (on the enclosing ScalarOp) to determine the values'
    /// element type.
    struct DictParams {
        uint32_t values_smem_byte_offset; // byte offset to decoded dict values in smem
        uint32_t values_len;
    } dict;

    /// ALP-RD decode: OR in the left bits from the dictionary entry of each row's code.
    struct AlpRdParams {
        uint64_t codes_ptr;
        uint64_t patches_ptr;            // device pointer to GPUPatches of u16 left parts (0 = none)
        uint32_t dictionary_byte_offset; // from this ScalarOp to its u16 dictionary in the packed plan
        uint16_t codes_offset;           // position of row 0 within the first codes chunk
        uint8_t code_bit_width;
        uint8_t right_bit_width;
    } alprd;

    /// Extend a narrower integer to the output type (sign-extend signed,
    /// zero-extend unsigned). Must be the last scalar op: LOAD/BITUNPACK
    /// zero-extends to the output width, so prior ops produce correct low
    /// bits, and EXTEND fixes the high bits.
    struct ExtendParams {
        enum PTypeTag source_ptype; // narrower integer type being extended
    } extend;

    /// FastLanes delta decode: undo per-chunk delta encoding in smem scratch.
    struct DeltaParams {
        uint64_t bases_ptr; // device pointer to chunk bases (FL_LANES<T> per chunk)
        uint16_t offset;    // logical slice offset within the first chunk (0..1023)
    } delta;
};

struct ScalarOp {
    enum ScalarOpCode { FOR, ZIGZAG, ALP, DICT_BOUNDED, DICT, CAST, EXTEND, ALPRD, DELTA } op_code;
    /// The PType this op produces. For type-preserving ops (FOR, ZIGZAG) this
    /// equals the input PType. For type-changing ops (ALP, DICT, CAST, EXTEND) this is
    /// the new output PType.
    enum PTypeTag output_ptype;
    union ScalarParams params;
};

/// Packed stage header, followed by `num_scalar_ops` inline ScalarOps.
///
/// `source_ptype` identifies the PType that the source op (BITUNPACK, LOAD,
/// etc.) produces. This may differ from the output PType when scalar ops
/// change the type (e.g. DICT transforms u8 codes into u32 values).
///
/// `smem_byte_offset` is a byte offset into the dynamic shared memory
/// pool so that stages with different element widths can coexist.
struct PackedStage {
    uint64_t input_ptr;        // global memory pointer to this stage's encoded input
    uint32_t smem_byte_offset; // byte offset within dynamic shared memory for output
    uint32_t len;              // number of elements this stage produces

    struct SourceOp source;

    uint8_t num_scalar_ops;
    enum PTypeTag source_ptype; // PType produced by the source op
};

/// Header for the packed plan byte buffer.
struct __attribute__((aligned(8))) PlanHeader {
    uint8_t num_stages;
    enum PTypeTag output_ptype; // PType of the final output array
    uint16_t plan_size_bytes;   // total size of the packed plan including this header
};

/// Capacity of `DispatchPlanParam` in bytes. Plans larger than this are not
/// fused. Typical plans take 100-200 bytes, and kernel parameters are limited
/// to 4 KB in total.
#define MAX_PLAN_BYTES 1024

/// The packed plan, passed to the kernel by value as a `__grid_constant__`
/// parameter. Passing the plan by value avoids allocating and copying a
/// device buffer for every launch, and threads read it through the constant
/// cache. Bytes past `PlanHeader::plan_size_bytes` are unused.
struct __attribute__((aligned(8))) DispatchPlanParam {
    uint8_t bytes[MAX_PLAN_BYTES];
};

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus

static_assert(sizeof(ScalarOp) == 32, "packed scalar ops must occupy 32 bytes");

/// Stage parsed from the packed plan byte buffer.
///
/// Input stages decode data (e.g. dict values, run-end endpoints) into a
/// shared memory region for the output stage to reference. The output stage
/// decodes the root encoding and writes to global memory.
///
/// `source_ptype` is the PType produced by the source op. Scalar ops may
/// change the type; the final output PType is given by the last scalar op's
/// `output_ptype` (or `source_ptype` if there are no scalar ops).
struct Stage {
    uint64_t input_ptr;         // encoded input in global memory
    uint32_t smem_byte_offset;  // byte offset within dynamic shared memory
    uint32_t len;               // elements produced
    enum PTypeTag source_ptype; // PType produced by the source op
    struct SourceOp source;     // source decode op

    uint8_t num_scalar_ops;            // number of scalar ops
    const struct ScalarOp *scalar_ops; // scalar decode ops
};

/// Parse a single stage from the packed plan byte buffer and advance the cursor.
///
/// @param cursor  Pointer into the packed plan buffer, pointing at a PackedStage.
///                On return, advanced past this stage's ScalarOps.
/// @return        A Stage referencing data within the packed plan buffer.
__device__ inline Stage parse_stage(const uint8_t *&cursor) {
    const auto *packed_stage = reinterpret_cast<const struct PackedStage *>(cursor);
    cursor += sizeof(struct PackedStage);

    const auto *ops = reinterpret_cast<const struct ScalarOp *>(cursor);
    cursor += packed_stage->num_scalar_ops * sizeof(struct ScalarOp);

    return Stage {
        .input_ptr = packed_stage->input_ptr,
        .smem_byte_offset = packed_stage->smem_byte_offset,
        .len = packed_stage->len,
        .source_ptype = packed_stage->source_ptype,
        .source = packed_stage->source,

        .num_scalar_ops = packed_stage->num_scalar_ops,
        .scalar_ops = ops,
    };
}

#endif
