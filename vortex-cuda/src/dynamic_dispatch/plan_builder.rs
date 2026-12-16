// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Walks an encoding tree and produces a [`DispatchPlan`] for a single GPU
//! decode kernel. The tree is inspected in a single pass, identifying unfusable
//! subtrees and computing shared memory requirements upfront — before any
//! device allocation or kernel work.

use std::ops::Range;
use std::sync::LazyLock;

use itertools::zip_eq;
use tracing::trace;
use vortex::array::ArrayRef;
use vortex::array::ArrayVTable;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Filter;
use vortex::array::arrays::Primitive;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::Slice;
use vortex::array::arrays::Widen;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::widen::WidenArraySlotsExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::array::patches::Patches;
use vortex::array::validity::Validity;
use vortex::dtype::PType;
use vortex::encodings::alp::ALP;
use vortex::encodings::alp::ALPArrayExt;
use vortex::encodings::alp::ALPArraySlotsExt;
use vortex::encodings::alp::ALPFloat;
use vortex::encodings::alp::ALPRD;
use vortex::encodings::alp::ALPRDArrayExt;
use vortex::encodings::alp::ALPRDArraySlotsExt;
use vortex::encodings::alp::Exponents;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::BitPackedArrayExt;
use vortex::encodings::fastlanes::BitWidthsView;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArrayExt;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::FoRArrayExt;
use vortex::encodings::fastlanes::FoRArraySlotsExt;
use vortex::encodings::fastlanes::FoRReferences;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::runend::RunEndArrayExt;
use vortex::encodings::runend::RunEndArraySlotsExt;
use vortex::encodings::sequence::Sequence;
use vortex::encodings::sparse::Sparse;
use vortex::encodings::zigzag::ZigZag;
use vortex::encodings::zigzag::ZigZagArraySlotsExt;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex::mask::Mask;
use vortex::mask::MaskValuesRef;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::session::VortexSession;

use super::AlpRdDictionary;
use super::CudaDispatchPlan;
use super::DispatchKernel;
use super::MAX_PLAN_BYTES;
use super::PTypeTag;
use super::PTypeTag_PTYPE_F32;
use super::PTypeTag_PTYPE_F64;
use super::PackedStage;
use super::PlanPacker;
use super::SMEM_TILE_SIZE;
use super::ScalarOp;
use super::ScalarOp_ScalarOpCode_ALPRD;
use super::ScalarOp_ScalarOpCode_DICT_BOUNDED;
use super::ScalarParams;
use super::ScalarParams_AlpRdParams;
use super::SourceOp;
use super::SourceOp_SourceOpCode_BITUNPACK;
use super::pack_alprd_dictionary;
use super::ptype_to_tag;
use super::tag_to_ptype;
use crate::CudaBufferExt;
use crate::CudaExecutionCtx;
use crate::executor::CudaDispatchMode;
use crate::filter::FilterOffsets;
use crate::kernel::bitpacked_codes_fit_dictionary;
use crate::kernel::bitpacked_slice_view;
use crate::kernel::load_patches_to_gpu;

/// A plan whose source buffers have been copied to the device, ready for kernel launch.
pub struct MaterializedPlan {
    /// Packed plan byte buffer, to upload to the device.
    pub dispatch_plan: CudaDispatchPlan,
    /// Device buffer handles that must be kept alive while the plan is in use.
    pub device_buffers: Vec<BufferHandle>,
    /// Dynamic shared memory bytes needed to launch this plan.
    pub shared_mem_bytes: u32,
    /// Validity of the root array, propagated to the output.
    pub validity: Validity,
}

/// Checks whether the encoding of an array can be fused into a dynamic-dispatch plan.
fn is_dyn_dispatch_compatible(array: &ArrayRef) -> bool {
    // F16 has no reinterpret path in the kernel.
    if matches!(PType::try_from(array.dtype()), Ok(PType::F16)) {
        return false;
    }

    let id = array.encoding_id();
    if id == Cast.id() {
        return is_dyn_dispatch_cast_compatible(array);
    }
    if id == ALP.id() {
        let arr = array.as_::<ALP>();
        return matches!(arr.dtype().as_ptype(), PType::F32 | PType::F64);
    }
    if id == ALPRD.id() {
        return is_alprd_compatible(array);
    }
    if id == BitPacked.id() {
        return is_bitpacked_with_global_bit_width(array);
    }
    if id == Dict.id() {
        let arr = array.as_::<Dict>();
        // Even a provably in-bounds index can be null. Leave possible nulls to the
        // standalone decoder, which combines code and value validity via `Validity::take`.
        // Sparse patch codes can retain a nullable dtype even when all codes are valid.
        let codes = arr.codes();
        if !known_non_null(codes) {
            return false;
        }
        // Dict codes and values may have different byte widths.
        // The kernel handles mixed widths via widening input stages,
        // but only when codes are no wider than values (the output type).
        // Wider codes would be truncated by load_element<T>().
        let values_ptype = PType::try_from(arr.values().dtype());
        let codes_ptype = PType::try_from(codes.dtype());
        return match (values_ptype, codes_ptype) {
            (Ok(vp), Ok(cp)) => cp.byte_width() <= vp.byte_width(),
            _ => false,
        };
    }
    if id == RunEnd.id() {
        let arr = array.as_::<RunEnd>();
        // Nullable ends could hold garbage values at null positions, causing
        // unpredictable binary search / forward-scan behavior in the RUNEND
        // source op.
        if arr.ends().dtype().is_nullable() {
            return false;
        }
        // RunEnd ends and values may have different byte widths.
        // The kernel handles mixed widths via widening input stages,
        // but only when ends are no wider than values (the output type).
        // Wider ends would be truncated by load_element<T>().
        let ends_ptype = PType::try_from(arr.ends().dtype());
        let values_ptype = PType::try_from(arr.values().dtype());
        return match (ends_ptype, values_ptype) {
            (Ok(ep), Ok(vp)) => ep.byte_width() <= vp.byte_width(),
            _ => false,
        };
    }
    if id == Widen.id() {
        return is_dyn_dispatch_widen_compatible(array);
    }
    if id == Slice.id() {
        let slice = array.as_::<Slice>();
        let child = slice.child();
        // Deferring an incompatible slice in walk_slice would make a root slice
        // its own pending subtree.
        if child.is::<ALPRD>() {
            return is_alprd_compatible(child);
        }
        // Let the sparse executor materialize just this range, even when a fused
        // parent (such as ALP) pushes a slice down to its encoded child.
        return !child.is::<Sparse>();
    }
    (id == FoR.id() && array.as_::<FoR>().references().is_global())
        || id == Delta.id()
        || id == ZigZag.id()
        || id == Primitive.id()
        || id == Sequence.id()
}

/// The `ALPRD` op unpacks the codes itself, so they must be bit-packed.
fn is_alprd_compatible(array: &ArrayRef) -> bool {
    let alprd = array.as_::<ALPRD>();
    matches!(alprd.dtype().as_ptype(), PType::F32 | PType::F64)
        && alprd_codes_view(alprd.left_parts(), None).is_ok()
        && alprd
            .left_parts_patches()
            .is_none_or(|patches| patches.chunk_offsets().is_some())
}

/// Returns the packed codes, their bit width, and the first requested row's offset within a chunk.
fn alprd_codes_view(
    codes: &ArrayRef,
    range: Option<&Range<usize>>,
) -> VortexResult<(BufferHandle, u8, u16)> {
    let (bitpacked, base_offset) = match codes.as_opt::<Slice>() {
        Some(slice) => (slice.child().clone(), slice.data().slice_range().start),
        None => (codes.clone(), 0),
    };
    let (offset, len) = match range {
        Some(range) => (base_offset + range.start, range.len()),
        None => (base_offset, codes.len()),
    };
    let Some(bp) = bitpacked.as_opt::<BitPacked>() else {
        vortex_bail!(
            "ALP-RD codes must be bit-packed, got {}",
            bitpacked.encoding_id()
        );
    };
    if PType::try_from(bp.dtype())? != PType::U16 || bp.patches().is_some() {
        vortex_bail!("ALP-RD codes must be u16 without patches");
    }
    let (packed, bit_width, codes_offset, _) = bitpacked_slice_view(bp, offset, len)?;
    Ok((packed, bit_width, codes_offset))
}

/// Integer widening fuses as an `EXTEND` op after the child's ops.
fn is_dyn_dispatch_widen_compatible(array: &ArrayRef) -> bool {
    let widen = array.as_::<Widen>();
    match (
        PType::try_from(array.dtype()),
        PType::try_from(widen.values().dtype()),
    ) {
        (Ok(output), Ok(source)) => output.is_int() && source.is_int(),
        _ => false,
    }
}

/// Returns whether the dtype or validity proves there are no nulls without executing the array.
fn known_non_null(array: &ArrayRef) -> bool {
    !array.dtype().is_nullable() || array.validity().is_ok_and(|v| v.definitely_no_nulls())
}

fn is_dyn_dispatch_cast_compatible(array: &ArrayRef) -> bool {
    let cast = array.as_::<ScalarFn>();

    let Ok(source_ptype) = PType::try_from(cast.child_at(0).dtype()) else {
        return false;
    };
    let Ok(target_ptype) = PType::try_from(cast.scalar_fn().as_::<Cast>()) else {
        return false;
    };

    // Implemented as unsigned dictionary-code casts to cuDF's signed index types.
    // LOAD/BITUNPACK materialize directly into the target-width output type.
    matches!(
        (source_ptype, target_ptype),
        (PType::U8, PType::I16) | (PType::U16, PType::I32) | (PType::U32, PType::I64)
    )
}

/// Returns `true` if a registered standalone kernel can decode the entire
/// `array` tree in a single launch without recursing into `execute_cuda`
/// for child encodings.
///
/// `FoR` requires a constant reference, and `BitPacked` requires a constant bit
/// width.
pub fn has_standalone_kernel(array: &ArrayRef) -> bool {
    let id = array.encoding_id();

    if id == BitPacked.id() {
        return is_bitpacked_with_global_bit_width(array);
    }
    if id == Sequence.id() {
        return true;
    }

    // FoR fuses with BitPacked (FFOR) and Slice(BitPacked) in one launch.
    if id == FoR.id() {
        let for_arr = array.as_::<FoR>();
        if !for_arr.references().is_global() {
            return false;
        }
        let child = for_arr.encoded();
        if child.encoding_id() == BitPacked.id() {
            return is_bitpacked_with_global_bit_width(child);
        }
        if let Some(slice) = child.as_opt::<Slice>() {
            return is_bitpacked_with_global_bit_width(slice.child());
        }
        return false;
    }

    false
}

fn is_bitpacked_with_global_bit_width(array: &ArrayRef) -> bool {
    array
        .as_opt::<BitPacked>()
        .is_some_and(|array| array.bit_widths().is_global())
}

/// Patch payload attached to the op that consumes it.
///
/// `range` is the logical output range to apply when materializing the patch descriptor on the GPU.
/// This lets the planner avoid calling `Patches::slice` when patch metadata may already be
/// device-resident.
struct PlanPatches {
    patches: Patches,
    range: Option<Range<usize>>,
}

impl PlanPatches {
    /// Rejects patches without the chunk offsets CUDA needs to avoid searching the indices.
    fn try_new(
        patches: Option<Patches>,
        range: Option<Range<usize>>,
    ) -> VortexResult<Option<Self>> {
        let Some(patches) = patches else {
            return Ok(None);
        };
        vortex_ensure!(
            patches.chunk_offsets().is_some(),
            "CUDA patches require chunk offsets"
        );
        Ok(Some(Self { patches, range }))
    }

    /// Returns the device pointer to the patch descriptor.
    ///
    /// `device_buffers` keeps the descriptor and its backing buffers alive for the kernel.
    async fn upload(
        self,
        device_buffers: &mut Vec<BufferHandle>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<u64> {
        let (ptr, buffers) = load_patches_to_gpu(&self.patches, self.range, ctx).await?;
        device_buffers.extend(buffers);
        Ok(ptr)
    }
}

/// A scalar operation in a stage's execution order.
///
/// [`Self::Ready`] holds a complete [`ScalarOp`]: for example, a frame-of-reference op's
/// reference and output type are both known during planning. Materialization writes that
/// record unchanged. ALP and ALP-RD instead keep their decode parameters here so that
/// materialization can fill in device pointers for any patches. ALP-RD also needs the device
/// pointer to its codes and the offset from its record to the dictionary in the packed plan.
enum StageOp {
    Ready(ScalarOp),
    Alp {
        f: f64,
        e: f64,
        output_ptype: PTypeTag,
        patches: Option<PlanPatches>,
    },
    AlpRd {
        codes_buffer_index: usize,
        codes_offset: u16,
        code_bit_width: u8,
        right_bit_width: u8,
        output_ptype: PTypeTag,
        dictionary: AlpRdDictionary,
        patches: Option<PlanPatches>,
    },
    Delta {
        bases_buffer_index: usize,
        offset: u16,
        output_ptype: PTypeTag,
    },
}

impl From<ScalarOp> for StageOp {
    /// A complete CUDA record can be written unchanged when the stage is materialized.
    fn from(op: ScalarOp) -> Self {
        Self::Ready(op)
    }
}

impl StageOp {
    /// Bytes written by this op, including any dictionary in the plan tail.
    fn packed_bytes(&self) -> usize {
        size_of::<ScalarOp>()
            + match self {
                Self::AlpRd { .. } => size_of::<AlpRdDictionary>(),
                Self::Ready(_) | Self::Alp { .. } | Self::Delta { .. } => 0,
            }
    }

    /// Type used to size the stage's shared-memory output before materialization.
    fn output_ptype(&self) -> PTypeTag {
        match self {
            Self::Ready(op) => op.output_ptype,
            Self::Alp { output_ptype, .. }
            | Self::AlpRd { output_ptype, .. }
            | Self::Delta { output_ptype, .. } => *output_ptype,
        }
    }

    /// Writes the CUDA record and any dictionary bytes it references in the plan tail.
    async fn write(
        self,
        packer: &mut PlanPacker,
        source_ptrs: &[u64],
        device_buffers: &mut Vec<BufferHandle>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<()> {
        let op = match self {
            Self::Ready(op) => op,
            Self::Alp {
                f,
                e,
                output_ptype,
                patches,
            } => {
                let mut op = ScalarOp::alp(f, e, output_ptype);
                if let Some(patches) = patches {
                    op.params.alp.patches_ptr = patches.upload(device_buffers, ctx).await?;
                }
                op
            }
            Self::AlpRd {
                codes_buffer_index,
                codes_offset,
                code_bit_width,
                right_bit_width,
                output_ptype,
                dictionary,
                patches,
            } => {
                let patches_ptr = match patches {
                    Some(patches) => patches.upload(device_buffers, ctx).await?,
                    None => 0,
                };
                ScalarOp {
                    op_code: ScalarOp_ScalarOpCode_ALPRD,
                    output_ptype,
                    params: ScalarParams {
                        alprd: ScalarParams_AlpRdParams {
                            codes_ptr: source_ptrs[codes_buffer_index],
                            patches_ptr,
                            dictionary_byte_offset: packer
                                .push_payload(dictionary.map(u16::to_le_bytes).as_flattened()),
                            codes_offset,
                            code_bit_width,
                            right_bit_width,
                        },
                    },
                }
            }
            Self::Delta {
                bases_buffer_index,
                offset,
                output_ptype,
            } => ScalarOp::delta(source_ptrs[bases_buffer_index], offset, output_ptype),
        };
        packer.push(&op);
        Ok(())
    }
}

/// A source and its ordered scalar ops, before materialization resolves their device pointers.
struct Stage {
    source: SourceOp,
    /// Patches from the source op (e.g. BitPacked overflow exceptions).
    source_patches: Option<PlanPatches>,
    scalar_ops: Vec<StageOp>,
    /// Index into `FusedPlan::source_buffers`, or `None`
    /// for sources that don't read from a device buffer.
    source_buffer_index: Option<usize>,
    /// PType tag for the source op's output type.
    source_ptype: PTypeTag,
}

impl Stage {
    /// Starts a stage with no input buffer, patches, or scalar ops.
    fn new(source: SourceOp, source_ptype: PTypeTag) -> Self {
        Self {
            source,
            source_ptype,
            source_buffer_index: None,
            source_patches: None,
            scalar_ops: Vec::new(),
        }
    }

    /// Loads primitive values from the given source-buffer slot.
    fn load(buffer_index: usize, source_ptype: PTypeTag) -> Self {
        Self {
            source_buffer_index: Some(buffer_index),
            ..Self::new(SourceOp::load(), source_ptype)
        }
    }

    /// Unpacks the indexed buffer starting at `element_offset`, then applies any source patches.
    fn bitunpack(
        buffer_index: usize,
        source_ptype: PTypeTag,
        bit_width: u8,
        element_offset: u16,
        patches: Option<PlanPatches>,
    ) -> Self {
        Self {
            source_buffer_index: Some(buffer_index),
            source_patches: patches,
            ..Self::new(SourceOp::bitunpack(bit_width, element_offset), source_ptype)
        }
    }

    /// Appends the next scalar op in execution order without materializing it.
    fn then(mut self, op: impl Into<StageOp>) -> Self {
        self.scalar_ops.push(op.into());
        self
    }

    /// Bytes this stage contributes to the packed plan, not its shared-memory footprint.
    fn packed_bytes(&self) -> usize {
        size_of::<PackedStage>()
            + self
                .scalar_ops
                .iter()
                .map(StageOp::packed_bytes)
                .sum::<usize>()
    }

    /// Sub-chunk element offset for `BITUNPACK` sources, or `None` for other source ops.
    fn bitunpack_element_offset(&self) -> Option<u32> {
        match self.source.op_code {
            SourceOp_SourceOpCode_BITUNPACK => {
                // SAFETY: `op_code == BITUNPACK` guarantees the `bitunpack` union variant is active.
                Some(unsafe { self.source.params.bitunpack.element_offset % SMEM_TILE_SIZE })
            }
            _ => None,
        }
    }
}

/// Byte offset from the start of a CUDA block's dynamic shared memory.
type SmemByteOffset = u32;

/// Number of elements a stage produces, regardless of their byte width.
type OutputLen = u32;

/// A dispatch plan before device materialization.
///
/// Constructed by [`DispatchPlan::new`], which inspects the encoding tree
/// and determines whether it can be fully fused, partially fused, or not fused at all.
pub enum DispatchPlan {
    /// Use the root's registered kernel, either by request or because it covers the entire tree.
    Standalone,
    /// Entire encoding tree is fusable into a single decode kernel. A filter may
    /// first need mask-only count and scan passes.
    Fused(FusedPlan),
    /// Some subtrees need separate execution before the fused plan can run.
    PartiallyFused {
        /// The fused plan (with placeholder buffer slots for pending subtrees).
        plan: FusedPlan,
        /// Unfusable subtree roots that must be executed separately.
        pending_subtrees: Vec<ArrayRef>,
    },
    /// Tree cannot be fused (incompatible root, non-primitive subtree dtypes,
    /// or shared memory limit exceeded).
    Unfused,
}
/// A session holding the parent-reduce rules of the encodings the plan builder walks.
///
/// Plans are built without a session, so slices are resolved with the rules these encodings
/// register by default.
static PLAN_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex::encodings::alp::initialize(&session);
    vortex::encodings::fastlanes::initialize(&session);
    vortex::encodings::sequence::initialize(&session);
    vortex::encodings::zigzag::initialize(&session);
    session
});

/// A fused plan: stages, source buffers and shared-memory.
///
/// Stages are stored in kernel execution order. There are two phases:
///
/// 1. All stages except the last decode into shared memory (dict values,
///    run-end endpoints). The kernel writes `T`-wide elements even when
///    a stage's source ptype is narrower, widening in-place as needed.
///
/// 2. The last stage (the output stage) tiles at `SMEM_TILE_SIZE` (1024)
///    elements, decoding each tile into a scratch region, applying scalar
///    ops (which may reference earlier stages), and streaming to global
///    memory.
///
/// # Shared memory allocation
///
/// Total = `smem_byte_cursor` + `SMEM_TILE_SIZE × output_elem_bytes`.
///
/// Each non-`BITUNPACK` input stage occupies `len × max(final_width, output_elem_bytes)`
/// bytes, where `final_width` is the byte width of the last scalar op's
/// `output_ptype` (or `source_ptype` if none). The `max` is necessary
/// because `execute_input_stage<T>` writes `T`-wide elements even when
/// the stage's logical type is narrower.
///
/// `BITUNPACK` input stages unpack full FastLanes blocks (`SMEM_TILE_SIZE` = 1024
/// elements) starting at `smem_byte_offset` and then skip
/// `element_offset % SMEM_TILE_SIZE` elements, so they reserve
/// `((element_offset % SMEM_TILE_SIZE) + len) × max(final_width, output_elem_bytes)`
/// bytes, and downstream stages read starting at
/// `smem_byte_offset + (element_offset % SMEM_TILE_SIZE) × output_elem_bytes`.
/// Any trailing partial-chunk overflow (< `SMEM_TILE_SIZE` elements) is absorbed
/// by subsequent stages and the scratch region (`SMEM_TILE_SIZE` ≥ `FL_CHUNK_SIZE`).
pub struct FusedPlan {
    /// Stages in kernel execution order; all but the last decode into
    /// shared memory, the last decodes into global memory.
    stages: Vec<(Stage, SmemByteOffset, OutputLen)>,
    /// Shared memory reserved by the non-output stages, in bytes.
    smem_byte_cursor: SmemByteOffset,
    /// Source buffers. `None` entries are placeholder slots for pending subtrees,
    /// filled by [`Self::materialize_with_subtrees`] before device copy.
    source_buffers: Vec<Option<BufferHandle>>,
    /// Bytes per element of the root (output) array.
    output_elem_bytes: u32,
    /// PType of the root (output) array, as a C ABI tag.
    output_ptype: PTypeTag,
    /// Only a nontrivial root mask compacts the output. All stages decode in input coordinates.
    filter: Option<MaskValuesRef>,
    /// Validity of the root array, propagated to the output.
    validity: Validity,
}

impl DispatchPlan {
    /// Construct a plan by inspecting the encoding tree in a single pass.
    ///
    /// # Limitations
    ///
    /// - **F16 primitives** are not supported (no reinterpret path in the kernel).
    /// - **ALP** is supported for f32 and f64 only (including patches).
    /// - **BitPacked** with patches is supported.
    /// - **Dict** requires known-valid codes no wider than the values (load would
    ///   truncate wider code indices).
    /// - **RunEnd** with nullable ends is rejected (garbage values break the
    ///   binary search). RunEnd with ends wider than values is also rejected.
    /// - Validity is propagated from the root array to the output.
    /// - Plans that exceed the shared memory limit or `MAX_PLAN_BYTES` fall back to `Unfused`.
    /// - Unrecognized encodings fall back to `Unfused`.
    pub fn new(array: &ArrayRef, mode: CudaDispatchMode) -> VortexResult<Self> {
        if mode == CudaDispatchMode::StandaloneOnly
            || (mode == CudaDispatchMode::Auto && has_standalone_kernel(array))
        {
            return Ok(Self::Standalone);
        }

        // Only the root can filter without changing the coordinates of a later stage.
        let (input, mask) = if let Some(filter) = array.as_opt::<Filter>() {
            let child = filter.child();
            let mask = filter.data().filter_mask();
            vortex_ensure_eq!(child.len(), mask.len());

            // The kernel stores output ranks in u32.
            if u32::try_from(child.len()).is_err() {
                return Ok(Self::Unfused);
            }

            let values = match mask {
                Mask::Values(values) => Some(values),
                Mask::AllTrue(_) | Mask::AllFalse(_) => None,
            };
            // In Auto, fuse only when there is both decoding and compaction to do.
            if mode == CudaDispatchMode::Auto && (child.is::<Primitive>() || values.is_none()) {
                return Ok(Self::Unfused);
            }
            (child, values.cloned())
        } else {
            (array, None)
        };
        if !is_dyn_dispatch_compatible(input) {
            return Ok(Self::Unfused);
        }

        let (plan, pending_subtrees) = match FusedPlan::build(array, input, mask) {
            Ok(result) => result,
            Err(_) => return Ok(Self::Unfused),
        };

        if plan.exceeds_shared_mem_limit() || plan.exceeds_plan_size_limit() {
            return Ok(Self::Unfused);
        }

        if pending_subtrees.is_empty() {
            Ok(Self::Fused(plan))
        } else {
            Ok(Self::PartiallyFused {
                plan,
                pending_subtrees,
            })
        }
    }

    /// Keep the optimized plan unless the original root filter allows full fusion.
    ///
    /// The optimizer can rewrite `Filter(FoR(BitPacked))` as `FoR(Filter(BitPacked))`.
    /// The latter materializes the filtered values before applying FoR. With the filter
    /// at the root, the decoder writes only the selected rows directly to the output.
    pub(crate) fn prefer_fused_filter(
        self,
        original: &ArrayRef,
        mode: CudaDispatchMode,
    ) -> VortexResult<Self> {
        if self.has_pending_filter()
            && original.is::<Filter>()
            && let fused @ Self::Fused(_) = Self::new(original, mode)?
        {
            return Ok(fused);
        }
        Ok(self)
    }

    /// A child must filter separately and the output stage has no filter of its own.
    fn has_pending_filter(&self) -> bool {
        matches!(
            self,
            Self::PartiallyFused { plan, pending_subtrees }
                if plan.filter.is_none() && pending_subtrees.iter().any(|child| child.is::<Filter>())
        )
    }
}

impl FusedPlan {
    /// Maximum shared memory per block in bytes (48 KB, static + dynamic).
    ///
    /// 48 KB is the default per-block shared memory limit across all CUDA
    /// architectures. Higher limits (up to 227 KB on Hopper) require an
    /// explicit opt-in via `cuFuncSetAttribute`.
    const MAX_SHARED_MEM_BYTES: u32 = 48 * 1024;

    /// Fixed shared memory used by the kernel (bytes).
    /// Sourced from the C header via bindgen.
    const FIXED_SHARED_MEM_BYTES: u32 = super::KERNEL_FIXED_SHARED_BYTES;

    /// Input stages smaller than this are cheap to decode in every block, and
    /// looping only slows them down.
    const LOOP_RANGES_MIN_INPUT_LEN: u64 = 64;

    /// Decode in input coordinates, but use the root's dtype and already-filtered validity.
    fn build(
        root: &ArrayRef,
        input: &ArrayRef,
        filter: Option<MaskValuesRef>,
    ) -> VortexResult<(Self, Vec<ArrayRef>)> {
        let output_ptype_rust = PType::try_from(root.dtype())?;
        let output_elem_bytes = output_ptype_rust.byte_width() as u32;
        let output_ptype = ptype_to_tag(output_ptype_rust);
        let validity = root.validity()?;

        let mut pending_subtrees: Vec<ArrayRef> = Vec::new();
        let mut plan = Self {
            stages: Vec::new(),
            smem_byte_cursor: 0u32,
            source_buffers: Vec::new(),
            output_elem_bytes,
            output_ptype,
            filter,
            validity,
        };
        let len = input.len() as u32;
        let output = plan.walk(input.clone(), &mut pending_subtrees)?;
        plan.stages.push((output, plan.smem_byte_cursor, len));

        Ok((plan, pending_subtrees))
    }

    /// Dynamic shared memory bytes passed to the CUDA launch config.
    fn dynamic_shared_mem_bytes(&self) -> u32 {
        self.smem_byte_cursor
            .saturating_add(SMEM_TILE_SIZE * self.output_elem_bytes)
    }

    /// Total shared memory (fixed + dynamic) for limit checking.
    fn total_shared_mem_bytes(&self) -> u32 {
        let mut fixed = Self::FIXED_SHARED_MEM_BYTES;
        if self.filter.is_some() {
            fixed += super::FILTER_SHARED_BYTES;
        }
        fixed.saturating_add(self.dynamic_shared_mem_bytes())
    }

    /// Returns `true` if this plan's shared memory requirement exceeds
    /// the per-block limit, logging a trace message when it does.
    fn exceeds_shared_mem_limit(&self) -> bool {
        let required = self.total_shared_mem_bytes();
        if required > Self::MAX_SHARED_MEM_BYTES {
            trace!(
                required,
                limit = Self::MAX_SHARED_MEM_BYTES,
                "shared memory limit exceeded, falling back to unfused dispatch"
            );
            return true;
        }
        false
    }

    /// Yields the packed bytes of each stage in execution order, output stage last.
    ///
    /// Counts the stage header, scalar ops, and any ALP-RD dictionary bytes in the plan tail.
    /// It excludes the plan header and optional filter offsets. The planner and packer use
    /// the same byte counts to check the plan limit and reserve space.
    fn stage_bytes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.stages.iter().map(|(stage, ..)| stage.packed_bytes())
    }

    /// Selects the kernel entry point, which also determines the grid size.
    fn kernel(&self) -> DispatchKernel {
        let mut scalar_ops = self.stages.iter().flat_map(|(stage, ..)| &stage.scalar_ops);
        let delta = scalar_ops.any(|op| matches!(op, StageOp::Delta { .. }));
        if let Some(mask) = &self.filter {
            return DispatchKernel::Filter {
                input_len: mask.len(),
                output_len: mask.true_count(),
                delta,
            };
        }
        if delta {
            return DispatchKernel::Delta;
        }
        // Each block preloads every stage but the last (output) stage.
        let input_stages = &self.stages[..self.stages.len() - 1];
        let input_stage_len: u64 = input_stages.iter().map(|(.., len)| u64::from(*len)).sum();
        if input_stage_len >= Self::LOOP_RANGES_MIN_INPUT_LEN {
            DispatchKernel::LoopRanges
        } else {
            DispatchKernel::SingleRange
        }
    }

    /// Returns `true` if the packed plan does not fit the `DispatchPlanParam` kernel parameter,
    /// logging a trace message when it does not.
    fn exceeds_plan_size_limit(&self) -> bool {
        let required =
            PlanPacker::header_bytes(self.filter.is_some()) + self.stage_bytes().sum::<usize>();
        if required > MAX_PLAN_BYTES as usize {
            trace!(
                required,
                limit = MAX_PLAN_BYTES,
                "plan size limit exceeded, falling back to unfused dispatch"
            );
            return true;
        }
        false
    }

    /// Copy source buffers to the device, producing a [`MaterializedPlan`].
    pub async fn materialize(self, ctx: &mut CudaExecutionCtx) -> VortexResult<MaterializedPlan> {
        let shared_mem_bytes = self.dynamic_shared_mem_bytes();
        let mut packer = PlanPacker::new(self.output_ptype, self.kernel(), self.stage_bytes());

        let filter_buffers = if self.filter.is_some() { 2 } else { 0 };
        let mut device_buffers = Vec::with_capacity(self.source_buffers.len() + filter_buffers);
        let mut source_ptrs = Vec::with_capacity(self.source_buffers.len());
        if let Some(mask) = self.filter {
            packer.push(&FilterOffsets::upload(
                mask.bit_buffer(),
                &mut device_buffers,
                ctx,
            )?);
        }

        // Copy each source buffer to the device and record its address.
        // Reads of every buffer in `device_buffers` are ordered and tracked around kernel launch
        // in `MaterializedPlan::execute`.
        for source_buf in self.source_buffers {
            let source_buf = source_buf.ok_or_else(|| {
                vortex_err!("all source buffer slots must be filled before materialize")
            })?;
            let device_buf = ctx.ensure_on_device(source_buf)?;
            source_ptrs.push(device_buf.cuda_device_address()?);
            device_buffers.push(device_buf);
        }

        for (stage, smem_byte_offset, len) in self.stages {
            let mut source = stage.source;
            if let Some(patches) = stage.source_patches {
                source.params.bitunpack.patches_ptr =
                    patches.upload(&mut device_buffers, ctx).await?;
            }
            packer.push(&PackedStage {
                input_ptr: stage.source_buffer_index.map_or(0, |idx| source_ptrs[idx]),
                smem_byte_offset,
                len,
                source_ptype: stage.source_ptype,
                source,
                num_scalar_ops: stage.scalar_ops.len() as u8,
            });
            for op in stage.scalar_ops {
                op.write(&mut packer, &source_ptrs, &mut device_buffers, ctx)
                    .await?;
            }
        }

        Ok(MaterializedPlan {
            dispatch_plan: packer.finish(),
            device_buffers,
            shared_mem_bytes,
            validity: self.validity,
        })
    }

    /// Inject pre-executed subtree buffers into the placeholder (`None`) slots,
    /// then materialize.
    ///
    /// `subtree_buffers` must correspond 1:1 (in DFS order) to the
    /// `pending_subtrees` returned by `build`.
    pub async fn materialize_with_subtrees(
        mut self,
        subtree_buffers: Vec<BufferHandle>,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<MaterializedPlan> {
        for (slot, buf) in zip_eq(
            self.source_buffers.iter_mut().filter(|s| s.is_none()),
            subtree_buffers,
        ) {
            *slot = Some(buf);
        }
        self.materialize(ctx).await
    }

    /// Walk the encoding tree, producing a [`Stage`] for the root.
    fn walk(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        if !is_dyn_dispatch_compatible(&array) {
            return self.push_subtree(array, pending_subtrees);
        }

        let id = array.encoding_id();

        if id == BitPacked.id() {
            self.walk_bitpacked(array)
        } else if id == Delta.id() {
            self.walk_delta(array, pending_subtrees)
        } else if id == FoR.id() {
            self.walk_for(array, pending_subtrees)
        } else if id == ZigZag.id() {
            self.walk_zigzag(array, pending_subtrees)
        } else if id == ALP.id() {
            self.walk_alp(array, pending_subtrees)
        } else if id == ALPRD.id() {
            self.walk_alprd(array, None, pending_subtrees)
        } else if id == Dict.id() {
            self.walk_dict(array, pending_subtrees)
        } else if id == RunEnd.id() {
            self.walk_runend(array, pending_subtrees)
        } else if id == Primitive.id() {
            self.walk_primitive(array)
        } else if id == Slice.id() {
            self.walk_slice(array, pending_subtrees)
        } else if id == Sequence.id() {
            self.walk_sequence(array)
        } else if id == Cast.id() {
            self.walk_cast(array, pending_subtrees)
        } else if id == Widen.id() {
            self.walk_widen(array, pending_subtrees)
        } else {
            vortex_bail!(
                "Encoding {:?} not supported by dynamic dispatch plan builder",
                id
            )
        }
    }

    /// SliceArray → resolve the slice via reduce/execute rules.
    ///
    /// When the plan builder encounters a `SliceArray`, it first asks the child to reduce the
    /// slice. If reduction fails, the planner falls back to encoding-specific handling.
    fn walk_slice(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let slice_arr = array.as_::<Slice>();
        let child = slice_arr.child().clone();

        if let Some(reduced) = PLAN_SESSION.kernels().reduce_parent(&child, &array, 0)? {
            return self.walk(reduced, pending_subtrees);
        }

        // BitPacked with patches does not reduce through Slice. Slice the
        // packed buffer here, and defer patch slicing to CUDA materialization.
        if child.encoding_id() == BitPacked.id() {
            let bp = child.as_::<BitPacked>();
            let offset = slice_arr.data().slice_range().start;
            let len = array.len();
            let (packed, bit_width, bitpacked_offset, patch_range) =
                bitpacked_slice_view(bp, offset, len)?;

            let source_ptype = ptype_to_tag(PType::try_from(bp.dtype()).map_err(|_| {
                vortex_err!("BitPacked must have primitive dtype, got {:?}", bp.dtype())
            })?);
            return Ok(Stage::bitunpack(
                self.push_source_buffer(packed),
                source_ptype,
                bit_width,
                bitpacked_offset,
                PlanPatches::try_new(bp.patches(), Some(patch_range))?,
            ));
        }

        // ALP doesn't implement reduce_parent. Slice the encoded child here,
        // and defer patch slicing to CUDA materialization so device-resident
        // patch buffers stay on device.
        if child.encoding_id() == ALP.id() {
            let alp = child.as_::<ALP>();
            let offset = slice_arr.data().slice_range().start;
            let len = array.len();
            let sliced_encoded = alp.encoded().clone().slice(offset..offset + len)?;
            return self.walk_alp_inner(
                sliced_encoded,
                PlanPatches::try_new(alp.patches(), Some(offset..offset + len))?,
                alp.exponents(),
                pending_subtrees,
            );
        }

        // ALP-RD only has a slice kernel, which would slice the patches on the host.
        if child.encoding_id() == ALPRD.id() {
            let range = slice_arr.data().slice_range().clone();
            return self.walk_alprd(child, Some(range), pending_subtrees);
        }

        vortex_bail!(
            "Cannot resolve SliceArray wrapping {:?} in dynamic dispatch plan builder",
            child.encoding_id()
        )
    }

    fn walk_primitive(&mut self, array: ArrayRef) -> VortexResult<Stage> {
        let prim = array.as_::<Primitive>();
        Ok(Stage::load(
            self.push_source_buffer(prim.buffer_handle().clone()),
            ptype_to_tag(prim.ptype()),
        ))
    }

    /// Plans FastLanes delta decoding as a `StageOp::Delta` appended to its deltas pipeline.
    fn walk_delta(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let delta = array.as_::<Delta>();
        let delta_ptype = PType::try_from(delta.dtype())?;
        if delta_ptype.byte_width() as u32 != self.output_elem_bytes {
            vortex_bail!(
                "Delta {delta_ptype} cannot be fused into a plan with a different output width"
            );
        }

        let mut bases = delta.bases().clone();
        if let Some(slice) = bases.as_opt::<Slice>()
            && let Some(reduced) = PLAN_SESSION
                .kernels()
                .reduce_parent(slice.child(), &bases, 0)?
        {
            bases = reduced;
        }
        let bases_buffer_index = match bases.as_opt::<Primitive>() {
            Some(prim) => self.push_source_buffer(prim.buffer_handle().clone()),
            None => {
                let idx = self.source_buffers.len();
                self.source_buffers.push(None);
                pending_subtrees.push(bases);
                idx
            }
        };

        let pipeline = self.walk_child(delta.deltas().clone(), pending_subtrees)?;
        let has_nested_delta = pipeline
            .scalar_ops
            .iter()
            .any(|op| matches!(op, StageOp::Delta { .. }));
        if has_nested_delta || pipeline.bitunpack_element_offset().unwrap_or(0) != 0 {
            vortex_bail!(
                "Delta deltas cannot be nested Delta or have a sub-chunk BITUNPACK offset"
            );
        }

        Ok(pipeline.then(StageOp::Delta {
            bases_buffer_index,
            offset: u16::try_from(delta.offset())?,
            output_ptype: ptype_to_tag(delta_ptype),
        }))
    }

    fn walk_bitpacked(&mut self, array: ArrayRef) -> VortexResult<Stage> {
        let bp = array.as_::<BitPacked>();

        let source_ptype = ptype_to_tag(PType::try_from(bp.dtype()).map_err(|_| {
            vortex_err!("BitPacked must have primitive dtype, got {:?}", bp.dtype())
        })?);
        let BitWidthsView::Global(bit_width) = bp.bit_widths() else {
            vortex_bail!("CUDA does not support BitPacked arrays with per-block bit widths");
        };
        Ok(Stage::bitunpack(
            self.push_source_buffer(bp.packed().clone()),
            source_ptype,
            bit_width,
            bp.offset(),
            PlanPatches::try_new(bp.patches(), None)?,
        ))
    }

    fn walk_for(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let for_arr = array.as_::<FoR>();
        let FoRReferences::Global(reference) = for_arr.references() else {
            vortex_bail!("FoR references must be global")
        };
        let ref_pvalue = reference
            .as_primitive()
            .pvalue()
            .ok_or_else(|| vortex_err!("FoR reference scalar is null"))?;
        let encoded = for_arr.encoded().clone();
        let output_ptype =
            ptype_to_tag(PType::try_from(array.dtype()).map_err(|_| {
                vortex_err!("FoR must have primitive dtype, got {:?}", array.dtype())
            })?);

        let pipeline = self.walk(encoded, pending_subtrees)?;
        let ref_u64 = ref_pvalue
            .reinterpret_cast(ref_pvalue.ptype().to_unsigned())
            .cast::<u64>()?;
        Ok(pipeline.then(ScalarOp::frame_of_ref(ref_u64, output_ptype)))
    }

    fn walk_zigzag(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let zz = array.as_::<ZigZag>();
        let encoded = zz.encoded().clone();
        let output_ptype = ptype_to_tag(PType::try_from(array.dtype()).map_err(|_| {
            vortex_err!("ZigZag must have primitive dtype, got {:?}", array.dtype())
        })?);

        let pipeline = self.walk(encoded, pending_subtrees)?;
        Ok(pipeline.then(ScalarOp::zigzag(output_ptype)))
    }

    fn walk_alp(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let alp = array.as_::<ALP>();
        self.walk_alp_inner(
            alp.encoded().clone(),
            PlanPatches::try_new(alp.patches(), None)?,
            alp.exponents(),
            pending_subtrees,
        )
    }

    /// Shared ALP logic for both `walk_alp` and `walk_slice` (Slice(ALP)).
    fn walk_alp_inner(
        &mut self,
        encoded: ArrayRef,
        patches: Option<PlanPatches>,
        exponents: Exponents,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let encoded_ptype = PType::try_from(encoded.dtype()).map_err(|_| {
            vortex_err!(
                "ALP encoded child must have primitive dtype, got {:?}",
                encoded.dtype()
            )
        })?;
        // ALP encodes f32 as i32 and f64 as i64. Select the correct
        // exponent tables and output PType based on the encoded integer width.
        let (alp_f, alp_e, output_ptype) = match encoded_ptype {
            PType::I32 => (
                <f32 as ALPFloat>::F10[exponents.f as usize] as f64,
                <f32 as ALPFloat>::IF10[exponents.e as usize] as f64,
                PTypeTag_PTYPE_F32,
            ),
            PType::I64 => (
                <f64 as ALPFloat>::F10[exponents.f as usize],
                <f64 as ALPFloat>::IF10[exponents.e as usize],
                PTypeTag_PTYPE_F64,
            ),
            other => vortex_bail!(
                "ALP encoded ptype must be I32 (f32) or I64 (f64), got {:?}",
                other
            ),
        };

        let pipeline = self.walk(encoded, pending_subtrees)?;
        Ok(pipeline.then(StageOp::Alp {
            f: alp_f,
            e: alp_e,
            output_ptype,
            patches,
        }))
    }

    /// Plans ALP-RD decoding with right parts as the stage input and left-part codes as a side input.
    fn walk_alprd(
        &mut self,
        array: ArrayRef,
        range: Option<Range<usize>>,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let alprd = array.as_::<ALPRD>();
        let float_ptype = alprd.dtype().as_ptype();
        if float_ptype.byte_width() as u32 != self.output_elem_bytes {
            vortex_bail!(
                "ALP-RD {float_ptype} cannot be fused into a plan with a different output width"
            );
        }

        let right_parts = match &range {
            Some(range) => alprd.right_parts().slice(range.clone())?,
            None => alprd.right_parts().clone(),
        };
        let (codes, code_bit_width, codes_offset) =
            alprd_codes_view(alprd.left_parts(), range.as_ref())?;

        let dictionary = pack_alprd_dictionary(alprd.left_parts_dictionary().as_slice())?;

        let patches = PlanPatches::try_new(alprd.left_parts_patches(), range)?;

        let pipeline = self.walk_child(right_parts, pending_subtrees)?;
        Ok(pipeline.then(StageOp::AlpRd {
            codes_buffer_index: self.push_source_buffer(codes),
            codes_offset,
            code_bit_width,
            right_bit_width: alprd.right_bit_width(),
            output_ptype: ptype_to_tag(float_ptype),
            dictionary,
            patches,
        }))
    }

    /// Walk a child that may have a different element width than the output.
    ///
    /// Primitives are always handled directly (`load_element<T>()` widens
    /// in-kernel). Non-primitive children are recursively walked; the kernel's
    /// `bitunpack_typed` decodes at the source's native width and widens to
    /// `T` in shared memory, and `push_smem_stage` allocates accordingly.
    fn walk_child(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        if array.encoding_id() == Primitive.id() {
            return self.walk_primitive(array);
        }
        self.walk(array, pending_subtrees)
    }

    /// Registers a source buffer and returns the index used to resolve its device pointer.
    fn push_source_buffer(&mut self, buffer: BufferHandle) -> usize {
        let index = self.source_buffers.len();
        self.source_buffers.push(Some(buffer));
        index
    }

    /// Reserve a placeholder buffer slot and record the array as a pending subtree.
    ///
    /// Called from [`Self::walk`] when [`is_dyn_dispatch_compatible`] rejects a child.
    /// Cases that require a separate kernel dispatch:
    ///
    /// - **F16 primitives** — no reinterpret path in the kernel.
    /// - **Dict with potentially null codes** — only known-valid codes are fused.
    /// - **Dict with codes wider than values** — `load_element<T>()` would
    ///   truncate the code indices.
    /// - **RunEnd with nullable ends** — garbage values break the binary
    ///   search / forward-scan.
    /// - **RunEnd with ends wider than values** — same truncation issue.
    /// - **Unrecognized encoding** — anything outside the kernel's allow-list
    ///   (e.g. FSST, Pco, Zstd).
    fn push_subtree(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let ptype = PType::try_from(array.dtype()).map_err(|_| {
            vortex_err!(
                "unfusable subtree has non-primitive dtype {:?}, cannot partially fuse",
                array.dtype()
            )
        })?;
        let buf_idx = self.source_buffers.len();
        self.source_buffers.push(None);
        pending_subtrees.push(array);
        Ok(Stage::load(buf_idx, ptype_to_tag(ptype)))
    }

    fn walk_dict(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let dict = array.as_::<Dict>();
        let values = dict.values().clone();
        let codes = dict.codes().clone();

        let output_ptype = ptype_to_tag(PType::try_from(values.dtype())?);
        let values_len = u32::try_from(values.len())?;
        let values_spec = self.walk_child(values, pending_subtrees)?;
        let values_smem_byte_offset = self.push_smem_stage(values_spec, values_len);

        let mut gather = ScalarOp::dict(values_smem_byte_offset, values_len, output_ptype);
        // Check the codes themselves, not a BitPacked child beneath a transform like FoR.
        if bitpacked_codes_fit_dictionary(&codes, values_len) {
            gather.op_code = ScalarOp_ScalarOpCode_DICT_BOUNDED;
        }
        Ok(self.walk_child(codes, pending_subtrees)?.then(gather))
    }

    fn walk_sequence(&mut self, array: ArrayRef) -> VortexResult<Stage> {
        let seq = array.as_::<Sequence>();

        Ok(Stage::new(
            SourceOp::sequence(seq.base().cast()?, seq.multiplier().cast()?),
            self.output_ptype,
        ))
    }

    fn walk_cast(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let cast = array.as_::<ScalarFn>();
        let input = cast.child_at(0);
        // Selection must precede any cast that could fail on a null row.
        if self.filter.is_some() && !array.dtype().is_nullable() && !known_non_null(input) {
            vortex_bail!("Cannot fuse a filter across a cast that requires null validation");
        }
        let target_ptype = ptype_to_tag(cast.scalar_fn().as_::<Cast>().as_ptype());
        let pipeline = self.walk(input.clone(), pending_subtrees)?;
        // LOAD/BITUNPACK directly widen into the output type without an additional cast op.
        Ok(pipeline.then(ScalarOp::cast(target_ptype)))
    }

    /// Widen → decode the narrower child at the output width, then fix the high bits.
    ///
    /// LOAD/BITUNPACK zero-extends to the output width, so prior ops (FOR, ZIGZAG) produce
    /// correct low bits. `EXTEND` sign-extends or zero-extends the high bits at the end.
    fn walk_widen(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let output_ptype = ptype_to_tag(PType::try_from(array.dtype())?);
        let values = array.as_::<Widen>().values().clone();
        let source_ptype = ptype_to_tag(PType::try_from(values.dtype())?);
        let pipeline = self.walk(values, pending_subtrees)?;
        Ok(pipeline.then(ScalarOp::extend(source_ptype, output_ptype)))
    }

    fn walk_runend(
        &mut self,
        array: ArrayRef,
        pending_subtrees: &mut Vec<ArrayRef>,
    ) -> VortexResult<Stage> {
        let re = array.as_::<RunEnd>();
        let offset = re.offset() as u64;
        let ends = re.ends().clone();
        let values = re.values().clone();
        let num_runs = ends.len() as u32;
        let num_values = values.len() as u32;

        let ends_spec = self.walk_child(ends, pending_subtrees)?;
        let ends_smem_byte_offset = self.push_smem_stage(ends_spec, num_runs);

        let values_spec = self.walk_child(values, pending_subtrees)?;
        let values_smem_byte_offset = self.push_smem_stage(values_spec, num_values);

        // Pass byte offsets and PTypeTags directly — the C ABI now uses
        // byte offsets and per-field ptype tags for cross-stage references.
        Ok(Stage::new(
            SourceOp::runend(
                ends_smem_byte_offset,
                values_smem_byte_offset,
                num_runs as u64,
                offset,
            ),
            self.output_ptype,
        ))
    }

    /// Add a stage that decodes fully into shared memory before the output
    /// stage runs, returning the byte offset where its decoded elements start.
    ///
    /// `BITUNPACK` stages unpack starting at `smem_byte_offset` and shift
    /// `smem_out` past `element_offset % SMEM_TILE_SIZE`, so this reserves the
    /// leading sub-chunk prefix plus `len` and returns the shifted read offset.
    /// Trailing partial-chunk overflow (< `SMEM_TILE_SIZE` elements) is absorbed
    /// by subsequent stages and the output scratch tile.
    fn push_smem_stage(&mut self, spec: Stage, len: u32) -> u32 {
        let smem_byte_offset = self.smem_byte_cursor;
        // The kernel's execute_input_stage<T> always writes T-wide elements
        // into smem (reinterpret_cast<T*>), so we must allocate at least
        // output_elem_bytes per element — even if the stage's final ptype
        // is narrower. Otherwise the writes overflow into the next region.
        let stage_bytes = Self::smem_stage_bytes(&spec, len, self.output_elem_bytes);
        let read_byte_offset =
            spec.bitunpack_element_offset()
                .map_or(smem_byte_offset, |element_offset| {
                    smem_byte_offset
                        .saturating_add(element_offset.saturating_mul(self.output_elem_bytes))
                });
        self.stages.push((spec, smem_byte_offset, len));
        self.smem_byte_cursor = self.smem_byte_cursor.saturating_add(stage_bytes);
        read_byte_offset
    }

    fn smem_stage_bytes(spec: &Stage, len: u32, output_elem_bytes: u32) -> u32 {
        let final_ptype = spec
            .scalar_ops
            .last()
            .map(StageOp::output_ptype)
            .unwrap_or(spec.source_ptype);
        let final_elem_bytes = tag_to_ptype(final_ptype).byte_width() as u32;
        let elem_bytes = final_elem_bytes.max(output_elem_bytes);
        let elem_count = match spec.bitunpack_element_offset() {
            // `execute_input_stage` advances `smem_out` past `element_offset % SMEM_TILE_SIZE`
            // after unpacking, so reserve the leading prefix plus `len`. Any trailing
            // partial-chunk overflow (< `SMEM_TILE_SIZE` elements) is absorbed by subsequent
            // stages and the output scratch tile.
            Some(element_offset) => u64::from(len).saturating_add(u64::from(element_offset)),
            None => u64::from(len),
        };
        let bytes = elem_count.saturating_mul(u64::from(elem_bytes));
        u32::try_from(bytes).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::SliceArray;
    use vortex::array::arrays::WidenArray;
    use vortex::array::builtins::ArrayBuiltins;
    use vortex::buffer::Buffer;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;

    use super::*;
    use crate::dynamic_dispatch::ScalarOp_ScalarOpCode_DICT;
    use crate::dynamic_dispatch::SourceOp_SourceOpCode_RUNEND;

    #[rstest]
    #[case::equal_steps(buffer![0u64, 512, 1024])]
    #[case::different_widths(buffer![0u64, 384, 1024])]
    fn materialized_bitpacked_offsets_have_no_standalone_kernel(
        #[case] offsets: Buffer<u64>,
    ) -> VortexResult<()> {
        let bitpacked = BitPacked::try_new_with_block_offsets(
            BufferHandle::new_host(ByteBuffer::zeroed(1024)),
            PType::U32,
            Validity::NonNullable,
            None,
            offsets.into_array(),
            2048,
            0,
        )?
        .into_array();
        assert!(!has_standalone_kernel(&bitpacked));
        assert!(matches!(
            DispatchPlan::new(&bitpacked, CudaDispatchMode::Auto)?,
            DispatchPlan::Unfused
        ));

        let for_bitpacked = FoR::try_new(bitpacked.clone(), 100u32.into())?.into_array();
        assert!(!has_standalone_kernel(&for_bitpacked));

        let sliced = SliceArray::new(bitpacked, 100..1500).into_array();
        let for_sliced = FoR::try_new(sliced, 100u32.into())?.into_array();
        assert!(!has_standalone_kernel(&for_sliced));
        Ok(())
    }

    #[test]
    fn cast_to_non_primitive_target_is_not_dyn_dispatch_compatible() -> VortexResult<()> {
        let cast = PrimitiveArray::from_iter([0u8, 1])
            .into_array()
            .cast(DType::Bool(Nullability::NonNullable))?;

        assert!(!is_dyn_dispatch_cast_compatible(&cast));
        assert!(matches!(
            DispatchPlan::new(&cast, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));

        Ok(())
    }

    #[rstest]
    #[case::empty_zero_offset(0, 0, 4, 0)]
    #[case::unsliced_zero_offset(10_500, 0, 4, 10_500 * 4)]
    #[case::empty_nonzero_offset(0, 5, 4, 5 * 4)]
    #[case::exact_single_chunk_boundary(1, 1023, 4, 1024 * 4)]
    #[case::crosses_chunk_boundary(2, 1023, 4, 1025 * 4)]
    #[case::crosses_chunk_boundary_u64(600, 500, 8, 1100 * 8)]
    #[case::saturates_on_overflow(u32::MAX, 500, 8, u32::MAX)]
    fn test_smem_stage_bytes_bitunpack(
        #[case] len: u32,
        #[case] element_offset: u16,
        #[case] output_elem_bytes: u32,
        #[case] expected_bytes: u32,
    ) {
        let stage = Stage::bitunpack(0, ptype_to_tag(PType::U16), 8, element_offset, None);
        assert_eq!(
            FusedPlan::smem_stage_bytes(&stage, len, output_elem_bytes),
            expected_bytes
        );
    }

    /// Keep selection before a potentially fallible cast whether the mask keeps or drops the null.
    #[rstest]
    #[case::keep_null([0, 2])]
    #[case::drop_null([1, 3])]
    fn test_filter_stays_before_non_nullable_cast(#[case] rows: [usize; 2]) -> VortexResult<()> {
        let values =
            PrimitiveArray::from_option_iter([None, Some(1u8), Some(2), Some(3)]).into_array();
        let target = DType::Primitive(PType::I16, Nullability::NonNullable);
        let mask = Mask::from_indices(values.len(), rows);
        let original = values.cast(target.clone())?.filter(mask.clone())?;
        let optimized = values.filter(mask)?.cast(target)?;
        let mode = CudaDispatchMode::Auto;
        let plan = DispatchPlan::new(&optimized, mode)?.prefer_fused_filter(&original, mode)?;
        assert!(matches!(plan, DispatchPlan::PartiallyFused { .. }));
        Ok(())
    }

    /// Missing patch offsets on dictionary codes must not displace the partially fused plan.
    #[test]
    fn test_filter_without_chunk_offsets() -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let patches = Patches::new(
            4,
            0,
            buffer![2u32].into_array(),
            buffer![2u8].into_array(),
            None,
            &mut ctx,
        )?;
        let codes = BitPacked::try_new(
            BufferHandle::new_host(ByteBuffer::zeroed(128)),
            PType::U8,
            Validity::NonNullable,
            Some(patches),
            1,
            4,
            0,
        )?
        .into_array();
        let values = buffer![10u32, 20, 30].into_array();
        let mask = Mask::from_indices(4, [0, 2]);
        let original = DictArray::try_new(codes.clone(), values.clone())?
            .into_array()
            .filter(mask.clone())?;
        // After pushdown, only the codes need a fallback. The values can stay on device.
        let optimized = DictArray::try_new(codes.filter(mask)?, values)?.into_array();
        let mode = CudaDispatchMode::Auto;
        let plan = DispatchPlan::new(&optimized, mode)?.prefer_fused_filter(&original, mode)?;
        assert!(matches!(plan, DispatchPlan::PartiallyFused { .. }));
        Ok(())
    }

    #[test]
    fn test_dict_gather_requires_proven_bounds() -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let codes = buffer![1u32, 3, 0].into_array();
        let packed = BitPacked::encode(&codes, 2, &mut ctx)?.into_array();
        let patched = BitPacked::encode(&codes, 1, &mut ctx)?;
        assert!(patched.patches().is_some());
        let shifted = FoR::try_new(packed.clone(), 1u32.into())?.into_array();

        // A stray shared-memory load can also return zero, so check the guard itself.
        for (codes, len, expected) in [
            (packed.clone(), 4u64, ScalarOp_ScalarOpCode_DICT_BOUNDED),
            (packed, 3, ScalarOp_ScalarOpCode_DICT),
            (patched.into_array(), 3, ScalarOp_ScalarOpCode_DICT),
            (shifted, 4, ScalarOp_ScalarOpCode_DICT),
            (
                buffer![1u64 << 32].into_array(),
                4,
                ScalarOp_ScalarOpCode_DICT,
            ),
        ] {
            let values = PrimitiveArray::from_iter(0..len).into_array();
            let dict = DictArray::try_new(codes, values)?.into_array();
            let DispatchPlan::Fused(plan) =
                DispatchPlan::new(&dict, CudaDispatchMode::DynDispatchOnly)?
            else {
                vortex_bail!("expected fused dictionary");
            };
            let Some(StageOp::Ready(gather)) = plan.stages[1].0.scalar_ops.last() else {
                vortex_bail!("expected a dictionary gather");
            };
            assert_eq!(gather.op_code, expected);
        }
        Ok(())
    }

    #[rstest]
    #[case::unsliced(0, 200)]
    #[case::single_chunk(300, 200)]
    #[case::crosses_chunk_boundary(600, 600)]
    fn test_dict_sliced_bitpacked_values_smem_layout(
        #[case] slice_start: usize,
        #[case] slice_len: usize,
    ) -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let total_len = slice_start + slice_len + 128;
        let values =
            PrimitiveArray::from_iter((0..total_len).map(|i| (i as u32) % 16)).into_array();
        let bp = BitPacked::encode(&values, 4, &mut ctx)?.into_array();
        let sliced = SliceArray::new(bp, slice_start..slice_start + slice_len).into_array();
        let codes = PrimitiveArray::from_iter(0..slice_len as u32).into_array();
        let dict = DictArray::try_new(codes, sliced)?.into_array();

        let DispatchPlan::Fused(plan) =
            DispatchPlan::new(&dict, CudaDispatchMode::DynDispatchOnly)?
        else {
            vortex_bail!("expected Fused plan");
        };

        let elem_bytes = PType::U32.byte_width() as u32;
        let expected_offset = (slice_start as u32) % SMEM_TILE_SIZE;
        let expected_stage_bytes = (expected_offset + slice_len as u32) * elem_bytes;

        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].1, 0);
        assert_eq!(
            plan.stages[0].0.bitunpack_element_offset(),
            Some(expected_offset)
        );
        assert_eq!(plan.stages[1].1, expected_stage_bytes);
        assert_eq!(
            plan.dynamic_shared_mem_bytes(),
            expected_stage_bytes + SMEM_TILE_SIZE * elem_bytes
        );

        let Some(StageOp::Ready(dict_op)) = plan.stages[1].0.scalar_ops.last() else {
            vortex_bail!("expected DICT scalar op");
        };
        assert_eq!(dict_op.op_code, ScalarOp_ScalarOpCode_DICT);
        // SAFETY: `op_code == DICT` guarantees the `dict` union variant is active.
        assert_eq!(
            unsafe { dict_op.params.dict.values_smem_byte_offset },
            expected_offset * elem_bytes
        );
        Ok(())
    }

    #[test]
    fn test_runend_sliced_bitpacked_smem_layout() -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let ends = PrimitiveArray::from_iter(1..=1_164u16).into_array();
        let ends_bp = BitPacked::encode(&ends, 11, &mut ctx)?.into_array();
        let ends_sliced = SliceArray::new(ends_bp, 700..1_100).into_array();

        let values = PrimitiveArray::from_iter((0..714u32).map(|i| i % 32)).into_array();
        let values_bp = BitPacked::encode(&values, 5, &mut ctx)?.into_array();
        let values_sliced = SliceArray::new(values_bp, 250..650).into_array();

        let re = RunEnd::new(ends_sliced, values_sliced, &mut ctx).into_array();
        let DispatchPlan::Fused(plan) = DispatchPlan::new(&re, CudaDispatchMode::DynDispatchOnly)?
        else {
            vortex_bail!("expected Fused plan");
        };

        let elem_bytes = PType::U32.byte_width() as u32;
        let ends_reserved = (700 + 400) * elem_bytes;
        let values_reserved = (250 + 400) * elem_bytes;

        assert_eq!(plan.stages.len(), 3);
        assert_eq!(plan.stages[0].1, 0);
        assert_eq!(plan.stages[1].1, ends_reserved);
        assert_eq!(plan.stages[2].1, ends_reserved + values_reserved);

        assert_eq!(
            plan.stages[2].0.source.op_code,
            SourceOp_SourceOpCode_RUNEND
        );
        // SAFETY: `op_code == RUNEND` guarantees the `runend` union variant is active.
        let runend = unsafe { plan.stages[2].0.source.params.runend };
        assert_eq!(runend.ends_smem_byte_offset, 700 * elem_bytes);
        assert_eq!(
            runend.values_smem_byte_offset,
            ends_reserved + 250 * elem_bytes
        );
        Ok(())
    }

    #[test]
    fn test_sliced_bitpacked_exceeds_shared_mem_limit() -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..11_300u32).map(|i| i % 16)).into_array();
        let values_bp = BitPacked::encode(&values, 4, &mut ctx)?.into_array();
        let codes = PrimitiveArray::from_iter([0u16, 1, 2, 3]).into_array();

        let unshifted = SliceArray::new(values_bp.clone(), 0..10_800).into_array();
        let dict_unshifted = DictArray::try_new(codes.clone(), unshifted)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&dict_unshifted, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));

        let shifted = SliceArray::new(values_bp, 500..11_300).into_array();
        let dict_shifted = DictArray::try_new(codes, shifted)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&dict_shifted, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));
        Ok(())
    }

    #[test]
    fn test_delta_plan_fusion_boundaries() -> VortexResult<()> {
        let mut ctx = PLAN_SESSION.create_execution_ctx();
        let prim = PrimitiveArray::from_iter((0..2048u32).map(|i| i * 3));
        let delta = Delta::try_from_primitive_array(&prim, &mut ctx)?;
        let bases = delta.bases().clone();

        let bp_deltas = BitPacked::encode(delta.deltas(), 4, &mut ctx)?.into_array();
        let fused = Delta::try_new(
            bases.clone(),
            bp_deltas.clone(),
            Validity::NonNullable,
            0,
            2048,
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&fused, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));

        let bp_bases = BitPacked::encode(&bases, 14, &mut ctx)?.into_array();
        let partial =
            Delta::try_new(bp_bases, bp_deltas, Validity::NonNullable, 0, 2048)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&partial, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::PartiallyFused { pending_subtrees, .. } if pending_subtrees.len() == 1
        ));

        // Nested Delta -> Unfused.
        let inner = Delta::try_from_primitive_array(
            &delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?,
            &mut ctx,
        )?
        .into_array();
        let nested =
            Delta::try_new(bases.clone(), inner, Validity::NonNullable, 0, 2048)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&nested, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));

        // Width mismatch (Widen<u32>(Delta<u16>)) -> Unfused.
        let delta_u16 =
            Delta::try_from_primitive_array(&PrimitiveArray::from_iter(0..1024u16), &mut ctx)?
                .into_array();
        let widened = WidenArray::try_new(
            delta_u16,
            DType::Primitive(PType::U32, Nullability::NonNullable),
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&widened, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));

        // Sub-chunk BitPacked offset inside deltas -> Unfused.
        let longer = PrimitiveArray::from_iter((0..3072u32).map(|i| i % 8)).into_array();
        let shifted = SliceArray::new(
            BitPacked::encode(&longer, 3, &mut ctx)?.into_array(),
            5..2053,
        )
        .into_array();
        let unaligned =
            Delta::try_new(bases, shifted, Validity::NonNullable, 0, 2048)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&unaligned, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));

        Ok(())
    }
}
