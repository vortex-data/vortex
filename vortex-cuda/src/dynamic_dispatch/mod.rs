// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Host interface for dynamic CUDA kernel dispatch.
//!
//! [`DispatchPlan::new`] walks an encoding tree (e.g., `ALP(FoR(BitPacked))`)
//! in a single pass and returns one of four variants:
//!
//! - [`Standalone`](DispatchPlan::Standalone) — use a specialized kernel.
//! - [`Fused`](DispatchPlan::Fused) — call [`FusedPlan::materialize`].
//! - [`PartiallyFused`](DispatchPlan::PartiallyFused) — execute pending
//!   subtrees, then call [`FusedPlan::materialize_with_subtrees`].
//! - [`Unfused`](DispatchPlan::Unfused) — fall back to single-kernel dispatch.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(clippy::absolute_paths)]
#![allow(clippy::cast_possible_truncation)]

use std::mem::size_of;
use std::ops::Range;

use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::buffer::BufferHandle;
use vortex::array::buffer::DeviceBufferExt;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::array::scalar::Scalar;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure;
use vortex::error::vortex_err;
use vortex_cuda_driver::CudaFunction;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;
use vortex_cuda_driver::sys::CUdevice_attribute;

use crate::CudaDeviceBuffer;
use crate::CudaReadGuards;
use crate::executor::CudaExecutionCtx;
use crate::filter::FilterOffsets;

#[cfg(test)]
mod filter_tests;
pub(crate) mod plan_builder;
pub use plan_builder::DispatchPlan;
pub use plan_builder::FusedPlan;
pub use plan_builder::MaterializedPlan;

include!(concat!(env!("OUT_DIR"), "/dynamic_dispatch.rs"));

/// Convert a Rust `PType` to the C `PTypeTag` constant.
pub fn ptype_to_tag(ptype: PType) -> PTypeTag {
    match ptype {
        PType::U8 => PTypeTag_PTYPE_U8,
        PType::U16 => PTypeTag_PTYPE_U16,
        PType::U32 => PTypeTag_PTYPE_U32,
        PType::U64 => PTypeTag_PTYPE_U64,
        PType::I8 => PTypeTag_PTYPE_I8,
        PType::I16 => PTypeTag_PTYPE_I16,
        PType::I32 => PTypeTag_PTYPE_I32,
        PType::I64 => PTypeTag_PTYPE_I64,
        PType::F16 => unreachable!("F16 is not supported by CUDA dynamic dispatch"),
        PType::F32 => PTypeTag_PTYPE_F32,
        PType::F64 => PTypeTag_PTYPE_F64,
    }
}

/// Convert a C `PTypeTag` back to a Rust `PType`.
pub fn tag_to_ptype(tag: PTypeTag) -> PType {
    match tag {
        PTypeTag_PTYPE_U8 => PType::U8,
        PTypeTag_PTYPE_U16 => PType::U16,
        PTypeTag_PTYPE_U32 => PType::U32,
        PTypeTag_PTYPE_U64 => PType::U64,
        PTypeTag_PTYPE_I8 => PType::I8,
        PTypeTag_PTYPE_I16 => PType::I16,
        PTypeTag_PTYPE_I32 => PType::I32,
        PTypeTag_PTYPE_I64 => PType::I64,
        PTypeTag_PTYPE_F32 => PType::F32,
        PTypeTag_PTYPE_F64 => PType::F64,
        _ => unreachable!("unknown PTypeTag {tag}"),
    }
}

/// Reinterpret a reference to a packed type as a raw bytes slice.
///
/// # Safety
///
/// The caller must ensure `T` is a `#[repr(C)]` type whose layout is
/// compatible with the C ABI. Stage records are bindgen-generated, while
/// `FilterOffsets` matches the packed filter's device parameter layout.
/// Padding bytes may be uninitialised on the Rust side, but the C reader
/// never inspects them, so the values are irrelevant.
unsafe trait AsPackedBytes: Sized {
    /// Reinterpret a `&T` as a byte slice for serialization into the packed plan.
    fn as_packed_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(std::ptr::addr_of!(*self).cast(), size_of::<Self>()) }
    }
}

unsafe impl AsPackedBytes for PlanHeader {}
// SAFETY: Both fields are repr(C) or integers and match FilterOffsets in dynamic_dispatch.cu.
unsafe impl AsPackedBytes for FilterOffsets {}
unsafe impl AsPackedBytes for PackedStage {}
unsafe impl AsPackedBytes for ScalarOp {}

/// Fixed-size table of left parts indexed by an ALP-RD code on the GPU.
type AlpRdDictionary = [u16; ALPRD_DICTIONARY_CAPACITY as usize];

/// Returns a zero-padded CUDA dictionary, or an error if the entries do not fit.
pub(crate) fn pack_alprd_dictionary(entries: &[u16]) -> VortexResult<AlpRdDictionary> {
    let mut packed = AlpRdDictionary::default();
    vortex_ensure!(
        entries.len() <= packed.len(),
        "ALP-RD dictionary holds {} entries, more than {ALPRD_DICTIONARY_CAPACITY}",
        entries.len()
    );
    packed[..entries.len()].copy_from_slice(entries);
    Ok(packed)
}

/// Kernel entry point of a [`CudaDispatchPlan`], mirroring the instantiations in
/// `dynamic_dispatch.cu`.
#[derive(Clone, Copy)]
enum DispatchKernel {
    /// `dynamic_dispatch_<ptype>`: one block per output range.
    SingleRange,
    /// `dynamic_dispatch_<ptype>_loop_ranges`: resident blocks loop over output ranges,
    /// decoding their input stages once.
    LoopRanges,
    /// `dynamic_dispatch_<ptype>_delta`: loops over output ranges like `LoopRanges`.
    Delta,
    /// Loop over input ranges, writing only selected elements to the output.
    Filter {
        input_len: usize,
        output_len: usize,
        delta: bool,
    },
}

/// The kernel and number of blocks for a plan producing `len` elements of `ptype`.
///
/// Looping kernels launch a single wave of resident blocks so each block decodes its input
/// stages once for several ranges.
pub fn dispatch_kernel(
    ctx: &CudaExecutionCtx,
    ptype: PType,
    plan: &CudaDispatchPlan,
    len: usize,
    shared_mem_bytes: u32,
) -> VortexResult<(CudaFunction, u32)> {
    let input_len = match plan.kernel {
        DispatchKernel::Filter {
            input_len,
            output_len,
            ..
        } => {
            vortex_ensure!(
                len == output_len,
                "Filter output length must be {output_len}"
            );
            input_len
        }
        _ => len,
    };
    let ranges = u32::try_from(input_len.div_ceil(ELEMENTS_PER_BLOCK as usize))?;
    let ptype = ptype.to_string();
    let suffix = match plan.kernel {
        DispatchKernel::SingleRange => {
            let function = ctx.load_function_with_suffixes("dynamic_dispatch", &[&ptype])?;
            return Ok((function, ranges));
        }
        DispatchKernel::LoopRanges => "loop_ranges",
        DispatchKernel::Delta => "delta",
        DispatchKernel::Filter { delta: false, .. } => "filter",
        DispatchKernel::Filter { delta: true, .. } => "filter_delta",
    };
    let function = ctx.load_function_with_suffixes("dynamic_dispatch", &[&ptype, suffix])?;

    let blocks_per_multiprocessor = function
        .max_active_blocks_per_multiprocessor(BLOCK_SIZE, shared_mem_bytes)
        .map_err(|e| vortex_err!("dynamic dispatch occupancy: {e}"))?;
    let multiprocessors = ctx
        .stream()
        .context()
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map_err(|e| vortex_err!("multiprocessor count: {e}"))?;
    let resident_blocks = blocks_per_multiprocessor * u32::try_from(multiprocessors)?;
    Ok((function, ranges.min(resident_blocks.max(1))))
}

// SAFETY: `DispatchPlanParam` is a bindgen `#[repr(C)]` byte array matching the kernel parameter.
unsafe impl DeviceRepr for DispatchPlanParam {}

/// A dispatch plan serialized as packed bytes in a [`DispatchPlanParam`], which the kernel takes
/// by value.
///
/// Matching the C-side `PlanHeader` + `PackedStage` ABI in `dynamic_dispatch.h`:
///
/// ```text
/// [PlanHeader]                            — sizeof(PlanHeader) bytes
/// [FilterOffsets]                         — filtered kernels only
/// [PackedStage 0][ScalarOp × N0]          — variable
/// [PackedStage 1][ScalarOp × N1]          — variable
/// ...
/// [ALP-RD dictionaries]                   — 16 bytes per ALP-RD op
/// ```
#[derive(Clone)]
pub struct CudaDispatchPlan {
    param: DispatchPlanParam,
    /// Kernel entry point, which also determines the grid size.
    kernel: DispatchKernel,
}

/// Packs a dispatch plan into a single CUDA kernel parameter.
///
/// The kernel walks the stage headers and scalar ops in order, so their records must stay
/// contiguous. The packer writes those records from the front and puts payloads such as
/// ALP-RD dictionaries at the back, where ops can reference them by byte offset.
struct PlanPacker {
    /// Kernel parameter and launch configuration used for dispatch.
    packed_plan: CudaDispatchPlan,
    /// Unwritten bytes in the plan: the next record starts at `start`, the next payload ends at `end`.
    unwritten_range: Range<usize>,
}

impl PlanPacker {
    /// Bytes before the first stage, shared by the planner's limit check and the packer.
    fn header_bytes(filtered: bool) -> usize {
        size_of::<PlanHeader>()
            + if filtered {
                size_of::<FilterOffsets>()
            } else {
                0
            }
    }

    /// Reserves a kernel parameter for stages given in execution order by their packed bytes.
    fn new(
        output_ptype: PTypeTag,
        kernel: DispatchKernel,
        stage_bytes: impl ExactSizeIterator<Item = usize>,
    ) -> Self {
        let num_stages = stage_bytes.len();
        assert!(num_stages > 0);
        let filtered = matches!(kernel, DispatchKernel::Filter { .. });
        let total_size = Self::header_bytes(filtered) + stage_bytes.sum::<usize>();
        assert!(
            total_size <= MAX_PLAN_BYTES as usize,
            "packed plan size {total_size} exceeds MAX_PLAN_BYTES"
        );
        let mut packer = Self {
            packed_plan: CudaDispatchPlan {
                param: DispatchPlanParam {
                    bytes: [0; MAX_PLAN_BYTES as usize],
                },
                kernel,
            },
            unwritten_range: 0..total_size,
        };
        packer.push(&PlanHeader {
            num_stages: num_stages as u8,
            output_ptype,
            plan_size_bytes: total_size as u16,
        });
        packer
    }

    /// Appends a record at the front of the remaining space.
    ///
    /// The kernel reads records in insertion order: the plan header first, then each stage
    /// header followed by its scalar ops. Payloads written by [`Self::push_payload`] do not
    /// interrupt that sequence.
    fn push(&mut self, record: &impl AsPackedBytes) {
        let bytes = record.as_packed_bytes();
        self.packed_plan.param.bytes[self.unwritten_range.clone()][..bytes.len()]
            .copy_from_slice(bytes);
        self.unwritten_range.start += bytes.len();
    }

    /// Writes a payload at the back of the remaining space and returns its byte offset.
    ///
    /// The offset is measured from the start of the next record, not from the plan header.
    /// For example, an ALP-RD op writes its dictionary here, stores the returned offset in
    /// its record, then calls [`Self::push`]. The kernel adds the offset to the op's address.
    fn push_payload(&mut self, bytes: &[u8]) -> u32 {
        let offset = self.unwritten_range.len() - bytes.len();
        self.packed_plan.param.bytes[self.unwritten_range.clone()][offset..].copy_from_slice(bytes);
        self.unwritten_range.end -= bytes.len();
        offset as u32
    }

    /// Returns the packed plan once the records and tail payloads meet.
    ///
    /// # Panics
    ///
    /// Panics if any bytes in the planned size remain unwritten. Unused capacity beyond
    /// that size is expected and does not count.
    fn finish(self) -> CudaDispatchPlan {
        assert!(self.unwritten_range.is_empty());
        self.packed_plan
    }
}

impl CudaDispatchPlan {
    /// The plan as the kernel parameter it is launched with.
    pub fn kernel_param(&self) -> &DispatchPlanParam {
        &self.param
    }

    /// Number of stages in the plan.
    pub fn num_stages(&self) -> u8 {
        self.header().num_stages
    }

    /// PType of the final output array.
    pub fn output_ptype(&self) -> PType {
        tag_to_ptype(self.header().output_ptype)
    }

    fn header(&self) -> PlanHeader {
        // SAFETY: The plan starts with a `PlanHeader`, and `DispatchPlanParam` is 8-byte aligned.
        unsafe { *self.param.bytes.as_ptr().cast() }
    }
}

impl SourceOp {
    /// Unpack bit-packed data using FastLanes layout.
    ///
    /// `element_offset` (0..1023) is the sub-block position within the first
    /// FastLanes block. The device pointer already accounts for buffer slicing,
    /// but sub-block alignment cannot be expressed as pointer arithmetic on
    /// bit-packed data, so it is passed as a kernel parameter.
    pub fn bitunpack(bit_width: u8, element_offset: u16) -> Self {
        Self {
            op_code: SourceOp_SourceOpCode_BITUNPACK,
            params: SourceParams {
                bitunpack: SourceParams_BitunpackParams {
                    bit_width,
                    element_offset: u32::from(element_offset),
                    patches_ptr: 0,
                },
            },
        }
    }

    /// Copy elements verbatim from global memory to shared memory.
    pub fn load() -> Self {
        Self {
            op_code: SourceOp_SourceOpCode_LOAD,
            params: unsafe { std::mem::zeroed() },
        }
    }

    /// Decode run-end encoding.
    ///
    /// # Arguments
    ///
    /// * `ends_smem_byte_offset` - byte offset to decoded ends in smem
    /// * `values_smem_byte_offset` - byte offset to decoded values in smem
    /// * `num_runs` - number of runs (length of ends/values)
    /// * `offset` - logical offset for sliced arrays
    pub fn runend(
        ends_smem_byte_offset: u32,
        values_smem_byte_offset: u32,
        num_runs: u64,
        offset: u64,
    ) -> Self {
        Self {
            op_code: SourceOp_SourceOpCode_RUNEND,
            params: SourceParams {
                runend: SourceParams_RunEndParams {
                    ends_smem_byte_offset,
                    values_smem_byte_offset,
                    num_runs,
                    offset,
                },
            },
        }
    }

    /// Generate a linear sequence: `value[i] = base + i * multiplier`.
    /// Used for SequenceArray (e.g. monotonic run-end endpoints).
    pub fn sequence(base: i64, multiplier: i64) -> Self {
        Self {
            op_code: SourceOp_SourceOpCode_SEQUENCE,
            params: SourceParams {
                sequence: SourceParams_SequenceParams { base, multiplier },
            },
        }
    }
}

impl ScalarOp {
    /// Frame-of-reference: add a constant.
    pub fn frame_of_ref(reference: u64, output_ptype: PTypeTag) -> Self {
        Self {
            op_code: ScalarOp_ScalarOpCode_FOR,
            output_ptype,
            params: ScalarParams {
                frame_of_ref: ScalarParams_FoRParams { reference },
            },
        }
    }

    /// Zigzag decode.
    pub fn zigzag(output_ptype: PTypeTag) -> Self {
        // SAFETY: Zigzag has no parameters; zeroed union is valid.
        Self {
            op_code: ScalarOp_ScalarOpCode_ZIGZAG,
            output_ptype,
            params: unsafe { std::mem::zeroed() },
        }
    }

    /// ALP floating-point decode (f32 or f64).
    pub fn alp(f: f64, e: f64, output_ptype: PTypeTag) -> Self {
        Self {
            op_code: ScalarOp_ScalarOpCode_ALP,
            output_ptype,
            params: ScalarParams {
                alp: ScalarParams_AlpParams {
                    f,
                    e,
                    patches_ptr: 0,
                },
            },
        }
    }

    /// Cast to the requested output type.
    pub fn cast(output_ptype: PTypeTag) -> Self {
        Self {
            op_code: ScalarOp_ScalarOpCode_CAST,
            output_ptype,
            params: unsafe { std::mem::zeroed() },
        }
    }

    /// Extend the low bits of a narrower `source_ptype` integer to `output_ptype`, with sign
    /// extension for signed types.
    pub fn extend(source_ptype: PTypeTag, output_ptype: PTypeTag) -> Self {
        assert!(
            tag_to_ptype(source_ptype).byte_width() < tag_to_ptype(output_ptype).byte_width(),
            "EXTEND source must be strictly narrower than output"
        );
        Self {
            op_code: ScalarOp_ScalarOpCode_EXTEND,
            output_ptype,
            params: ScalarParams {
                extend: ScalarParams_ExtendParams { source_ptype },
            },
        }
    }

    /// Dictionary gather: use current value as index into decoded values
    /// in shared memory (populated by an earlier input stage).
    pub fn dict(values_smem_byte_offset: u32, values_len: u32, output_ptype: PTypeTag) -> Self {
        Self {
            op_code: ScalarOp_ScalarOpCode_DICT,
            output_ptype,
            params: ScalarParams {
                dict: ScalarParams_DictParams {
                    values_smem_byte_offset,
                    values_len,
                },
            },
        }
    }

    /// FastLanes delta decode: undo per-chunk delta encoding against `bases_ptr`.
    pub fn delta(bases_ptr: u64, offset: u16, output_ptype: PTypeTag) -> Self {
        Self {
            op_code: ScalarOp_ScalarOpCode_DELTA,
            output_ptype,
            params: ScalarParams {
                delta: ScalarParams_DeltaParams { bases_ptr, offset },
            },
        }
    }
}

impl MaterializedPlan {
    pub fn execute(self, len: usize, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
        let output_ptype = self.dispatch_plan.output_ptype();

        // All values are null — no need to touch the GPU.
        if self.validity.definitely_all_null() {
            let dtype = DType::Primitive(output_ptype, Nullability::Nullable);
            return ConstantArray::new(Scalar::null(dtype), len)
                .into_array()
                .execute::<Canonical>(ctx.execution_ctx());
        }

        // The CUDA kernels are instantiated for unsigned integer types only;
        // map signed/float ptypes to their same-width unsigned counterpart.
        let unsigned_ptype = match output_ptype {
            PType::U8 | PType::I8 => PType::U8,
            PType::U16 | PType::I16 => PType::U16,
            PType::U32 | PType::I32 | PType::F32 => PType::U32,
            PType::U64 | PType::I64 | PType::F64 => PType::U64,
            other => {
                vortex_bail!("dynamic dispatch does not support PType {:?}", other)
            }
        };
        match_each_unsigned_integer_ptype!(unsigned_ptype, |T| {
            self.execute_typed::<T>(output_ptype, len, ctx)
        })
    }

    fn execute_typed<T>(
        self,
        output_ptype: PType,
        len: usize,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical>
    where
        T: DeviceRepr + vortex::dtype::NativePType,
    {
        let nullability = self.validity.nullability();

        if len == 0 {
            return Canonical::try_empty(&DType::Primitive(output_ptype, nullability));
        }

        let (cuda_function, num_blocks) = dispatch_kernel(
            ctx,
            T::PTYPE,
            &self.dispatch_plan,
            len,
            self.shared_mem_bytes,
        )?;
        let capacity = match self.dispatch_plan.kernel {
            DispatchKernel::Filter { .. } => len,
            _ => len.next_multiple_of(1024),
        };
        let mut output = ctx.device_alloc::<T>(capacity)?;
        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: self.shared_mem_bytes,
        };

        // The packed dispatch plan stores raw input/patch pointers, so those buffers are not
        // passed through `LaunchArgs` as `CudaView`s. Track reads explicitly across launch so
        // cross-stream frees wait for this kernel to finish reading them.
        let stream = ctx.stream().clone();
        let mut guards = CudaReadGuards::with_capacity(self.device_buffers.len());
        for buffer in &self.device_buffers {
            guards.track_read(buffer, &stream)?;
        }

        let array_len_u64 = len as u64;

        let launch_result = ctx.launch_kernel_config(&cuda_function, config, len, |args| {
            args.arg(&mut output);
            args.arg(&array_len_u64);
            args.arg(self.dispatch_plan.kernel_param());
        });
        guards.finish_after(launch_result, "dynamic dispatch buffers")?;

        let output = CudaDeviceBuffer::new(output)?;
        Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
            BufferHandle::new_device(output.slice_typed::<T>(0..len)),
            output_ptype,
            self.validity,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::E;
    use std::f32::consts::LN_2;
    use std::f32::consts::PI;
    use std::f32::consts::SQRT_2;
    use std::mem::size_of_val;
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::WidenArray;
    use vortex::array::arrays::slice::SliceKernel;
    use vortex::array::builtins::ArrayBuiltins;
    use vortex::array::scalar::Scalar;
    use vortex::array::validity::Validity;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::dtype::NativePType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::encodings::alp::ALP;
    use vortex::encodings::alp::ALPArrayExt;
    use vortex::encodings::alp::ALPArraySlotsExt;
    use vortex::encodings::alp::ALPFloat;
    use vortex::encodings::alp::ALPRD;
    use vortex::encodings::alp::ALPRDArrayExt;
    use vortex::encodings::alp::ALPRDArraySlotsExt;
    use vortex::encodings::alp::Exponents;
    use vortex::encodings::alp::RDEncoder;
    use vortex::encodings::alp::RDEncoderExt;
    use vortex::encodings::alp::alp_encode;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::BitPackedArray;
    use vortex::encodings::fastlanes::BitPackedArrayExt;
    use vortex::encodings::fastlanes::FoR;
    use vortex::encodings::fastlanes::FoRArray;
    use vortex::encodings::fastlanes::FoRArrayExt;
    use vortex::encodings::fastlanes::FoRArraySlotsExt;
    use vortex::encodings::fastlanes::FoRReferences;
    use vortex::encodings::runend::RunEnd;
    use vortex::encodings::sequence::Sequence;
    use vortex::encodings::sparse::Sparse;
    use vortex::encodings::zigzag::ZigZag;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::error::vortex_bail;
    use vortex::mask::Mask;
    use vortex::session::VortexSession;
    use vortex_array::ExecutionCtx;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::FilterArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::patches::Patches;
    use vortex_cuda_driver::LaunchConfig;
    use vortex_cuda_driver::PushKernelArg;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::CudaBufferExt;
    use crate::CudaExecutionCtx;
    use crate::cuda_session;
    use crate::executor::CudaArrayExt;
    use crate::executor::CudaDispatchMode;
    use crate::hybrid_dispatch::try_gpu_dispatch;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// The reference of a FoR array built by `FoR::encode`, which is always global.
    fn global_reference(array: &FoRArray) -> VortexResult<Scalar> {
        match array.references() {
            FoRReferences::Global(reference) => Ok(reference.clone()),
            FoRReferences::Blocked(_) => {
                vortex_bail!("FoR::encode uses a global reference")
            }
        }
    }

    fn bitpacked_array_u32(bit_width: u8, len: usize, ctx: &mut ExecutionCtx) -> BitPackedArray {
        let max_val = (1u64 << bit_width).saturating_sub(1);
        let values: Vec<u32> = (0..len)
            .map(|i| ((i as u64) % (max_val + 1)) as u32)
            .collect();
        let primitive = PrimitiveArray::new(Buffer::from(values), NonNullable);
        BitPacked::encode(&primitive.into_array(), bit_width, ctx)
            .vortex_expect("failed to create BitPacked array")
    }

    async fn dispatch_plan(
        array: &ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<MaterializedPlan> {
        match DispatchPlan::new(array, CudaDispatchMode::DynDispatchOnly)? {
            DispatchPlan::Fused(plan) => plan.materialize(ctx).await,
            _ => vortex_bail!("array encoding not fusable"),
        }
    }

    #[test]
    fn test_cast_u64_to_i64_is_not_fused() -> VortexResult<()> {
        let supported = PrimitiveArray::from_iter([0u32, 1])
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))?;
        assert!(matches!(
            DispatchPlan::new(&supported, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));

        let u64_to_i64 = PrimitiveArray::from_iter([0u64, i64::MAX as u64 + 1])
            .into_array()
            .cast(DType::Primitive(PType::I64, Nullability::NonNullable))?;
        assert!(matches!(
            DispatchPlan::new(&u64_to_i64, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Unfused
        ));

        Ok(())
    }

    /// Packs a single output stage for kernel tests that supply their own device input.
    fn single_stage_plan(
        input_ptr: u64,
        len: u32,
        source_ptype: PTypeTag,
        source: SourceOp,
        ops: &[ScalarOp],
        output_ptype: PTypeTag,
    ) -> CudaDispatchPlan {
        let bytes = size_of::<PackedStage>() + size_of_val(ops);
        let kernel = if ops
            .iter()
            .any(|op| op.op_code == ScalarOp_ScalarOpCode_DELTA)
        {
            DispatchKernel::Delta
        } else {
            DispatchKernel::SingleRange
        };
        let mut packer = PlanPacker::new(output_ptype, kernel, [bytes].into_iter());
        packer.push(&PackedStage {
            input_ptr,
            smem_byte_offset: 0,
            len,
            source,
            num_scalar_ops: ops.len() as u8,
            source_ptype,
        });
        for op in ops {
            packer.push(op);
        }
        packer.finish()
    }

    #[crate::test]
    fn test_max_scalar_ops() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 6;
        let len = 2050;
        let references: [u32; 4] = [1, 2, 4, 8];
        let total_reference: u32 = references.iter().sum();

        let max_val = (1u64 << bit_width).saturating_sub(1);
        let expected: Vec<u32> = (0..len)
            .map(|i| ((i as u64) % (max_val + 1)) as u32 + total_reference)
            .collect();

        let bitpacked = bitpacked_array_u32(bit_width, len, &mut ctx);
        let cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let packed = bitpacked.packed().clone();
        let device_input = cuda_ctx.ensure_on_device(packed)?;
        let (input_ptr, read_guard) = device_input.cuda_device_ptr(cuda_ctx.stream())?;

        let scalar_ops: Vec<ScalarOp> = references
            .iter()
            .map(|&r| ScalarOp::frame_of_ref(r as u64, PTypeTag_PTYPE_U32))
            .collect();

        let plan = single_stage_plan(
            input_ptr,
            len as u32,
            PTypeTag_PTYPE_U32,
            SourceOp::bitunpack(bit_width, 0),
            &scalar_ops,
            PTypeTag_PTYPE_U32,
        );

        let actual = run_dynamic_dispatch_plan(&cuda_ctx, len, &plan, SMEM_TILE_SIZE * 4)?;
        read_guard.finish()?;
        assert_eq!(actual, expected);

        Ok(())
    }

    /// Copy a raw u32 slice to device memory and return (device_ptr, handle).
    fn copy_raw_to_device(
        cuda_ctx: &CudaExecutionCtx,
        data: &[u32],
    ) -> VortexResult<(u64, Arc<vortex_cuda_driver::CudaSlice<u32>>)> {
        let device_buf = Arc::new(
            cuda_ctx
                .stream()
                .clone_htod(data)
                .map_err(|e| vortex_err!("htod: {e}"))?,
        );
        let ptr = device_buf.device_address();
        Ok((ptr, device_buf))
    }

    #[crate::test]
    fn test_load_for_zigzag_alp() -> VortexResult<()> {
        // Max scalar ops depth with LOAD source: LOAD → FoR → ZigZag → ALP
        // (Exercises all four scalar op types without DICT)
        let len = 2048;
        let reference = 5u32;
        let alp_f = 10.0f32;
        let alp_e = 0.1f32;

        let data: Vec<u32> = (0..len).map(|i| (i as u32) % 64).collect();
        let expected: Vec<u32> = data
            .iter()
            .map(|&v| {
                let after_for = v + reference;
                let after_zz = (after_for >> 1) ^ (0u32.wrapping_sub(after_for & 1));
                let float_val = (after_zz as i32) as f32 * alp_f * alp_e;
                float_val.to_bits()
            })
            .collect();

        let cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let (input_ptr, _di) = copy_raw_to_device(&cuda_ctx, &data)?;

        let plan = single_stage_plan(
            input_ptr,
            len as u32,
            PTypeTag_PTYPE_U32,
            SourceOp::load(),
            &[
                ScalarOp::frame_of_ref(reference as u64, PTypeTag_PTYPE_U32),
                ScalarOp::zigzag(PTypeTag_PTYPE_U32),
                ScalarOp::alp(alp_f as f64, alp_e as f64, PTypeTag_PTYPE_F32),
            ],
            PTypeTag_PTYPE_U32,
        );

        let actual = run_dynamic_dispatch_plan(&cuda_ctx, len, &plan, SMEM_TILE_SIZE * 4)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    /// Runs a dynamic dispatch plan on the GPU.
    fn run_dynamic_dispatch_plan(
        cuda_ctx: &CudaExecutionCtx,
        output_len: usize,
        plan: &CudaDispatchPlan,
        shared_mem_bytes: u32,
    ) -> VortexResult<Vec<u32>> {
        let (cuda_function, num_blocks) =
            dispatch_kernel(cuda_ctx, PType::U32, plan, output_len, shared_mem_bytes)?;
        run_dynamic_dispatch_plan_with_grid(
            cuda_ctx,
            &cuda_function,
            output_len,
            plan,
            shared_mem_bytes,
            num_blocks,
        )
    }

    /// Runs a dynamic dispatch plan on the GPU with `cuda_function` and `num_blocks` blocks.
    fn run_dynamic_dispatch_plan_with_grid(
        cuda_ctx: &CudaExecutionCtx,
        cuda_function: &CudaFunction,
        output_len: usize,
        plan: &CudaDispatchPlan,
        shared_mem_bytes: u32,
        num_blocks: u32,
    ) -> VortexResult<Vec<u32>> {
        let mut output = cuda_ctx
            .device_alloc::<u32>(output_len)
            .vortex_expect("alloc output");

        let array_len_u64 = output_len as u64;

        cuda_ctx
            .stream()
            .synchronize()
            .map_err(|e| vortex_err!("sync: {e}"))?;

        let mut launch_builder = cuda_ctx.launch_builder(cuda_function);
        launch_builder.arg(&mut output);
        launch_builder.arg(&array_len_u64);
        launch_builder.arg(plan.kernel_param());

        let config = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes,
        };
        unsafe { launch_builder.launch(config) }.map_err(|e| vortex_err!("kernel launch: {e}"))?;

        cuda_ctx
            .stream()
            .clone_dtoh(&output)
            .map_err(|e| vortex_err!("copy back: {e}"))
    }

    fn run_dispatch_plan_f32(
        cuda_ctx: &CudaExecutionCtx,
        output_len: usize,
        plan: &CudaDispatchPlan,
        shared_mem_bytes: u32,
    ) -> VortexResult<Vec<f32>> {
        let actual = run_dynamic_dispatch_plan(cuda_ctx, output_len, plan, shared_mem_bytes)?;
        // SAFETY: f32 and u32 have identical size and alignment.
        Ok(unsafe { std::mem::transmute::<Vec<u32>, Vec<f32>>(actual) })
    }

    #[crate::test]
    async fn test_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 10;
        let len = 3000;
        let max_val = (1u64 << bit_width).saturating_sub(1);
        let expected: Vec<u32> = (0..len)
            .map(|i| ((i as u64) % (max_val + 1)) as u32)
            .collect();

        let bp = bitpacked_array_u32(bit_width, len, &mut ctx);
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&bp.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 6;
        let len = 3000;
        let reference = 42u32;
        let max_val = (1u64 << bit_width).saturating_sub(1);

        let raw: Vec<u32> = (0..len)
            .map(|i| ((i as u64) % (max_val + 1)) as u32)
            .collect();
        let expected: Vec<u32> = raw.iter().map(|&v| v + reference).collect();

        let bp = bitpacked_array_u32(bit_width, len, &mut ctx);
        let for_arr = FoR::try_new(bp.into_array(), Scalar::from(reference))?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&for_arr.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_runend() -> VortexResult<()> {
        let ends: Vec<u32> = vec![1000, 2000, 3000];
        let values: Vec<u32> = vec![10, 20, 30];
        let len = 3000;

        let mut expected = Vec::with_capacity(len);
        for i in 0..len {
            let run = ends.iter().position(|&e| (i as u32) < e).unwrap();
            expected.push(values[run]);
        }

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let ends_arr = PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array();
        let values_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        let re = RunEnd::new(ends_arr, values_arr, cuda_ctx.execution_ctx());

        let plan = dispatch_plan(&re.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_dict_for_bp_values_bp_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Dict where both codes and values are BitPacked+FoR.
        let dict_reference = 1_000_000u32;
        let dict_residuals: Vec<u32> = (0..64).collect();
        let dict_expected: Vec<u32> = dict_residuals.iter().map(|&r| r + dict_reference).collect();
        let dict_size = dict_residuals.len();

        let len = 3000;
        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();
        let expected: Vec<u32> = codes.iter().map(|&c| dict_expected[c as usize]).collect();

        // BitPack+FoR the dict values
        let dict_prim = PrimitiveArray::new(Buffer::from(dict_residuals), NonNullable);
        let dict_bp = BitPacked::encode(&dict_prim.into_array(), 6, &mut ctx)?;
        let dict_for = FoR::try_new(dict_bp.into_array(), Scalar::from(dict_reference))?;

        // BitPack the codes
        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), 6, &mut ctx)?;

        let dict = DictArray::try_new(codes_bp.into_array(), dict_for.into_array())?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&dict.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_alp_for_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // ALP(FoR(BitPacked)): encode each layer, then reassemble the tree
        // bottom-up because encode() methods produce flat outputs.
        let len = 3000;
        let exponents = Exponents { e: 2, f: 0 };
        let floats: Vec<f32> = (0..len)
            .map(|i| <f32 as ALPFloat>::decode_single(10 + (i as i32 % 64), exponents))
            .collect();
        let float_prim = PrimitiveArray::new(Buffer::from(floats.clone()), NonNullable);

        let alp = alp_encode(float_prim.as_view(), Some(exponents), &mut ctx)?;
        assert!(alp.patches().is_none());
        let for_arr = FoR::encode(
            alp.encoded().clone().execute::<PrimitiveArray>(&mut ctx)?,
            &mut ctx,
        )?;
        let bp = BitPacked::encode(for_arr.encoded(), 6, &mut ctx)?;

        let tree = ALP::new(
            FoR::try_new(bp.into_array(), global_reference(&for_arr)?)?.into_array(),
            exponents,
            None,
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&tree.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dispatch_plan_f32(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, floats);

        Ok(())
    }

    #[crate::test]
    async fn test_zigzag_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // ZigZag(BitPacked): unpack then zigzag-decode.
        let bit_width: u8 = 4;
        let len = 3000;
        let max_val = (1u64 << bit_width).saturating_sub(1);

        let raw: Vec<u32> = (0..len)
            .map(|i| ((i as u64) % (max_val + 1)) as u32)
            .collect();
        let expected: Vec<u32> = raw
            .iter()
            .map(|&v| (v >> 1) ^ (0u32.wrapping_sub(v & 1)))
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(raw), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        let zz = ZigZag::try_new(bp.into_array())?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&zz.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_for_runend() -> VortexResult<()> {
        // FoR(RunEnd): expand runs then add constant.
        let ends: Vec<u32> = vec![500, 1000, 1500, 2000, 2500, 3000];
        let values: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let len = 3000;
        let reference = 1000u32;

        let mut expected = Vec::with_capacity(len);
        for i in 0..len {
            let run = ends.iter().position(|&e| (i as u32) < e).unwrap();
            expected.push(values[run] + reference);
        }

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let ends_arr = PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array();
        let values_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        let re = RunEnd::new(ends_arr, values_arr, cuda_ctx.execution_ctx());
        let for_arr = FoR::try_new(re.into_array(), Scalar::from(reference))?;

        let plan = dispatch_plan(&for_arr.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_for_dict() -> VortexResult<()> {
        // FoR(Dict(codes=Primitive, values=Primitive)): gather then add constant.
        let dict_values: Vec<u32> = vec![100, 200, 300, 400];
        let dict_size = dict_values.len();
        let reference = 5000u32;
        let len = 3000;

        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();
        let expected: Vec<u32> = codes
            .iter()
            .map(|&c| dict_values[c as usize] + reference)
            .collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values), NonNullable);
        let dict = DictArray::try_new(codes_prim.into_array(), values_prim.into_array())?;
        let for_arr = FoR::try_new(dict.into_array(), Scalar::from(reference))?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&for_arr.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_dict_for_bp_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Dict(codes=FoR(BitPacked), values=primitive)
        let dict_values: Vec<u32> = (0..8).map(|i| i * 1000 + 7).collect();
        let dict_size = dict_values.len();
        let len = 3000;
        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();
        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();

        // BitPack codes, then wrap in FoR (reference=0 so values unchanged)
        let bit_width: u8 = 3;
        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), bit_width, &mut ctx)?;
        let codes_for = FoR::try_new(codes_bp.into_array(), Scalar::from(0u32))?;

        let values_prim = PrimitiveArray::new(Buffer::from(dict_values), NonNullable);
        let dict = DictArray::try_new(codes_for.into_array(), values_prim.into_array())?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&dict.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_widen_dict_for_codes_preserve_code_width() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::from_iter([1i16, 2]);
        let codes_for = FoR::try_new(codes.into_array(), Scalar::from(-1i16))?;
        let values = PrimitiveArray::from_iter([11i16, 22]);
        let dict = DictArray::try_new(codes_for.into_array(), values.into_array())?;
        let array = WidenArray::try_new(
            dict.into_array(),
            DType::Primitive(PType::I64, Nullability::NonNullable),
        )?
        .into_array();

        let unsigned_codes = PrimitiveArray::from_iter([u16::MAX, 0]);
        let unsigned_codes_for = FoR::try_new(unsigned_codes.into_array(), Scalar::from(1u16))?;
        let unsigned_values = PrimitiveArray::from_iter([11u16, 22]);
        let unsigned_dict = DictArray::try_new(
            unsigned_codes_for.into_array(),
            unsigned_values.into_array(),
        )?;
        let unsigned_array = WidenArray::try_new(
            unsigned_dict.into_array(),
            DType::Primitive(PType::U64, Nullability::NonNullable),
        )?
        .into_array();

        let cases = [
            (array, PrimitiveArray::from_iter([11i64, 22]).into_array()),
            (
                unsigned_array,
                PrimitiveArray::from_iter([11u64, 22]).into_array(),
            ),
        ];
        for (array, expected) in cases {
            assert!(matches!(
                DispatchPlan::new(&array, CudaDispatchMode::Auto)?,
                DispatchPlan::Fused(..)
            ));

            let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
            let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
            let actual = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(actual, expected, &mut cpu_ctx);
        }

        Ok(())
    }

    #[crate::test]
    async fn test_dict_primitive_values_bp_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict_values: Vec<u32> = vec![100, 200, 300, 400];
        let dict_size = dict_values.len();
        let len = 3000;
        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();
        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();

        let bit_width: u8 = 2;
        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), bit_width, &mut ctx)?;
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values), NonNullable);

        let dict = DictArray::try_new(codes_bp.into_array(), values_prim.into_array())?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&dict.into_array(), &mut cuda_ctx).await?;

        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_dict_mixed_width_u8_codes_u32_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict_values: Vec<u32> = vec![100, 200, 300, 400];
        let len = 3000;
        let codes: Vec<u8> = (0..len).map(|i| (i % dict_values.len()) as u8).collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes.clone()), NonNullable);
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_prim.into_array(), values_prim.into_array())?;
        let array = dict.into_array();

        // Mixed-width Dict (u8 codes, u32 values): both are Primitive, so
        // walk_mixed_width_child grabs the codes buffer directly as a LOAD
        // source. No pending subtrees → Fused.
        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width Dict with primitive codes"
        );

        // Execute through the hybrid dispatch path (handles widening).
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_dict_mixed_width_u16_codes_u32_values() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let dict_values: Vec<u32> = vec![1000, 2000, 3000, 4000, 5000];
        let len = 2048;
        let codes: Vec<u16> = (0..len).map(|i| (i % dict_values.len()) as u16).collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes.clone()), NonNullable);
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_prim.into_array(), values_prim.into_array())?;
        let array = dict.into_array();

        // Mixed-width Dict (u16 codes, u32 values): both are Primitive, so
        // walk_mixed_width_child grabs the codes buffer directly as a LOAD
        // source. No pending subtrees → Fused.
        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width Dict with primitive codes"
        );

        // Execute through the hybrid dispatch path (handles widening).
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_runend_mixed_width_u64_ends_u32_values() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let ends: Vec<u64> = vec![1000, 2000, 3000];
        let values: Vec<u32> = vec![10, 20, 30];
        let len = 3000;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let ends_arr = PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array();
        let values_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        let re = RunEnd::new(ends_arr, values_arr, cuda_ctx.execution_ctx());
        let array = re.into_array();

        // Ends (u64) are wider than values (u32), so the kernel would truncate
        // ends via load_element<T>. The plan builder rejects this as Unfused.
        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Unfused),
            "expected Unfused for RunEnd with wider ends"
        );

        // Execute through the non-fused dispatch path.
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u32> = (0..len as u64)
            .map(|i| {
                if i < 1000 {
                    10
                } else if i < 2000 {
                    20
                } else {
                    30
                }
            })
            .collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_primitive(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let len = 5000;
        let data: Vec<u32> = (0..len).map(|i| (i * 7) % 1000).collect();

        let prim = PrimitiveArray::new(Buffer::from(data.clone()), NonNullable);

        let sliced = prim.into_array().slice(slice_start..slice_end)?;

        let expected: Vec<u32> = data[slice_start..slice_end].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_zigzag_bitpacked(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width = 10u8;
        let max_val = (1u32 << bit_width) - 1;
        let len = 5000;

        let raw: Vec<u32> = (0..len).map(|i| (i as u32) % max_val).collect();
        let all_decoded: Vec<u32> = raw
            .iter()
            .map(|&v| (v >> 1) ^ (0u32.wrapping_sub(v & 1)))
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(raw), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        let zz = ZigZag::try_new(bp.into_array())?;

        let sliced = zz.into_array().slice(slice_start..slice_end)?;
        let expected: Vec<u32> = all_decoded[slice_start..slice_end].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_dict_with_primitive_codes(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let dict_values: Vec<u32> = vec![100, 200, 300, 400, 500];
        let dict_size = dict_values.len();
        let len = 5000;
        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes.clone()), NonNullable);
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_prim.into_array(), values_prim.into_array())?;

        let sliced = dict.into_array().slice(slice_start..slice_end)?;

        let expected: Vec<u32> = codes[slice_start..slice_end]
            .iter()
            .map(|&c| dict_values[c as usize])
            .collect();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_bitpacked(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width = 10u8;
        let max_val = (1u32 << bit_width) - 1;
        let len = 5000;

        let data: Vec<u32> = (0..len).map(|i| (i as u32) % max_val).collect();
        let prim = PrimitiveArray::new(Buffer::from(data.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;

        let sliced = bp.into_array().slice(slice_start..slice_end)?;
        let expected: Vec<u32> = data[slice_start..slice_end].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_for_bitpacked(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reference = 100u32;
        let bit_width = 10u8;
        let max_val = (1u32 << bit_width) - 1;
        let len = 5000;

        let encoded_data: Vec<u32> = (0..len).map(|i| (i as u32) % max_val).collect();
        let prim = PrimitiveArray::new(Buffer::from(encoded_data.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        let for_arr = FoR::try_new(bp.into_array(), Scalar::from(reference))?;

        let all_decoded: Vec<u32> = encoded_data.iter().map(|&v| v + reference).collect();

        let sliced = for_arr.into_array().slice(slice_start..slice_end)?;
        let expected: Vec<u32> = all_decoded[slice_start..slice_end].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0, 1024)]
    #[case(0, 3000)]
    #[case(0, 4096)]
    #[case(500, 600)]
    #[case(500, 1024)]
    #[case(500, 2048)]
    #[case(500, 4500)]
    #[case(777, 3333)]
    #[case(1024, 2048)]
    #[case(1024, 4096)]
    #[case(1500, 3500)]
    #[case(2048, 4096)]
    #[case(2500, 4500)]
    #[case(3333, 4444)]
    #[crate::test]
    async fn test_sliced_dict_for_bp_values_bp_codes(
        #[case] slice_start: usize,
        #[case] slice_end: usize,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict_reference = 1_000_000u32;
        let dict_residuals: Vec<u32> = (0..64).collect();
        let dict_expected: Vec<u32> = dict_residuals.iter().map(|&r| r + dict_reference).collect();
        let dict_size = dict_residuals.len();

        let len = 5000;
        let codes: Vec<u32> = (0..len).map(|i| (i % dict_size) as u32).collect();
        let all_decoded: Vec<u32> = codes.iter().map(|&c| dict_expected[c as usize]).collect();

        // BitPack+FoR the dict values
        let dict_prim = PrimitiveArray::new(Buffer::from(dict_residuals), NonNullable);
        let dict_bp = BitPacked::encode(&dict_prim.into_array(), 6, &mut ctx)?;
        let dict_for = FoR::try_new(dict_bp.into_array(), Scalar::from(dict_reference))?;

        // BitPack the codes
        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), 6, &mut ctx)?;

        let dict = DictArray::try_new(codes_bp.into_array(), dict_for.into_array())?;

        let sliced = dict.into_array().slice(slice_start..slice_end)?;
        let expected: Vec<u32> = all_decoded[slice_start..slice_end].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0u32, 1u32, 100)]
    #[case(5u32, 3u32, 2048)]
    #[case(0u32, 1u32, 4096)]
    #[case(100u32, 7u32, 5000)]
    #[crate::test]
    async fn test_sequence_unsigned(
        #[case] base: u32,
        #[case] multiplier: u32,
        #[case] len: usize,
    ) -> VortexResult<()> {
        use vortex::dtype::Nullability;
        use vortex::encodings::sequence::Sequence;

        let expected: Vec<u32> = (0..len).map(|i| base + (i as u32) * multiplier).collect();

        let seq = Sequence::try_new_typed(base, multiplier, Nullability::NonNullable, len)?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&seq.into_array(), &mut cuda_ctx).await?;

        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[rstest]
    #[case(0i32, 1i32, 100)]
    #[case(-10i32, 3i32, 2048)]
    #[case(100i32, -1i32, 100)]
    #[case(-500i32, -7i32, 50)]
    #[case(0i32, 1i32, 5000)]
    #[crate::test]
    async fn test_sequence_signed(
        #[case] base: i32,
        #[case] multiplier: i32,
        #[case] len: usize,
    ) -> VortexResult<()> {
        use vortex::dtype::Nullability;
        use vortex::encodings::sequence::Sequence;

        let expected: Vec<i32> = (0..len).map(|i| base + (i as i32) * multiplier).collect();

        let seq = Sequence::try_new_typed(base, multiplier, Nullability::NonNullable, len)?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&seq.into_array(), &mut cuda_ctx).await?;

        let actual_u32 = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        let actual: Vec<i32> = actual_u32.into_iter().map(|v| v as i32).collect();
        assert_eq!(actual, expected);

        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked_u8() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 4;
        let len = 3000;
        let reference = 100u8;
        let max_val = (1u64 << bit_width).saturating_sub(1);
        let residuals: Vec<u8> = (0..len).map(|i| (i as u64 % (max_val + 1)) as u8).collect();
        let expected: Vec<u8> = residuals
            .iter()
            .map(|&r| r.wrapping_add(reference))
            .collect();

        let primitive = PrimitiveArray::new(Buffer::from(residuals), NonNullable);
        let bp = BitPacked::encode(&primitive.into_array(), bit_width, &mut cpu_ctx)
            .vortex_expect("bitpack u8");
        let for_arr = FoR::try_new(
            bp.into_array(),
            Scalar::primitive(reference, Nullability::NonNullable),
        )?;
        let array = for_arr.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked_u16() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 10;
        let len = 3000;
        let reference = 1000u16;
        let max_val = (1u64 << bit_width).saturating_sub(1);
        let residuals: Vec<u16> = (0..len)
            .map(|i| (i as u64 % (max_val + 1)) as u16)
            .collect();
        let expected: Vec<u16> = residuals
            .iter()
            .map(|&r| r.wrapping_add(reference))
            .collect();

        let primitive = PrimitiveArray::new(Buffer::from(residuals), NonNullable);
        let bp = BitPacked::encode(&primitive.into_array(), bit_width, &mut cpu_ctx)
            .vortex_expect("bitpack u16");
        let for_arr = FoR::try_new(
            bp.into_array(),
            Scalar::primitive(reference, Nullability::NonNullable),
        )?;
        let array = for_arr.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked_u64() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 20;
        let len = 3000;
        let reference = 100_000u64;
        let max_val = (1u64 << bit_width).saturating_sub(1);
        let residuals: Vec<u64> = (0..len).map(|i| i as u64 % (max_val + 1)).collect();
        let expected: Vec<u64> = residuals
            .iter()
            .map(|&r| r.wrapping_add(reference))
            .collect();

        let primitive = PrimitiveArray::new(Buffer::from(residuals), NonNullable);
        let bp = BitPacked::encode(&primitive.into_array(), bit_width, &mut cpu_ctx)
            .vortex_expect("bitpack u64");
        let for_arr = FoR::try_new(
            bp.into_array(),
            Scalar::primitive(reference, Nullability::NonNullable),
        )?;
        let array = for_arr.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_empty_array() -> VortexResult<()> {
        let values: Vec<u32> = vec![];
        let primitive = PrimitiveArray::new(Buffer::from(values), NonNullable);
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&primitive.into_array(), &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_eq!(result.len(), 0);
        assert_eq!(
            result.dtype(),
            &DType::Primitive(PType::U32, Nullability::NonNullable)
        );
        Ok(())
    }

    #[crate::test]
    async fn test_single_element() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let values: Vec<u32> = vec![42];
        let primitive = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp =
            BitPacked::encode(&primitive.into_array(), 6, &mut cpu_ctx).vortex_expect("bitpack");
        let for_arr = FoR::try_new(
            bp.into_array(),
            Scalar::primitive(0u32, Nullability::NonNullable),
        )?;
        let array = for_arr.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        assert_arrays_eq!(result, expected, &mut cpu_ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_exactly_elements_per_block() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = ELEMENTS_PER_BLOCK as usize;
        let reference = 1000u32;
        let bp = bitpacked_array_u32(6, len, &mut ctx);
        let array = FoR::try_new(bp.into_array(), reference.into())?.into_array();
        let expected = PrimitiveArray::from_iter((reference..reference + 64).cycle().take(len));

        // Auto prefers the standalone FFOR kernel, so force each path on the same full block.
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        for mode in [
            CudaDispatchMode::DynDispatchOnly,
            CudaDispatchMode::StandaloneOnly,
        ] {
            cuda_ctx = cuda_ctx.with_dispatch_mode(mode);
            let actual = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
            assert!(
                actual.as_primitive().buffer_handle().is_on_device(),
                "{mode:?}"
            );
            let actual = actual
                .into_host(cuda_ctx.execution_ctx())
                .await?
                .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    // ---------------------------------------------------------------
    // has_standalone_kernel classification tests
    // ---------------------------------------------------------------

    #[test]
    fn test_has_standalone_kernel_true_cases() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // BitPacked — leaf encoding, no children.
        let bp = bitpacked_array_u32(6, 2048, &mut ctx);
        let bp_arr = bp.into_array();
        assert!(plan_builder::has_standalone_kernel(&bp_arr));

        // Sequence — leaf encoding, no children.
        use vortex::dtype::Nullability;
        use vortex::encodings::sequence::Sequence;
        let seq = Sequence::try_new_typed(0u32, 1u32, Nullability::NonNullable, 2048)?;
        assert!(plan_builder::has_standalone_kernel(&seq.into_array()));

        // FoR(BitPacked) — FFOR fusion, single launch.
        let for_bp = FoR::try_new(bp_arr.clone(), 100u32.into())?;
        assert!(plan_builder::has_standalone_kernel(&for_bp.into_array()));

        // FoR(Slice(BitPacked)) — FFOR + slice fusion, single launch.
        let sliced_bp = bp_arr.slice(100..1500)?;
        let for_sliced_bp = FoR::try_new(sliced_bp, 100u32.into())?;
        assert!(plan_builder::has_standalone_kernel(
            &for_sliced_bp.into_array()
        ));

        Ok(())
    }

    #[test]
    fn test_has_standalone_kernel_false_cases() -> VortexResult<()> {
        // ALP(Primitive) — ALP always calls execute_cuda on its encoded child.
        let encoded =
            PrimitiveArray::new(Buffer::from((0i32..2048).collect::<Vec<_>>()), NonNullable);
        let alp = ALP::try_new(encoded.into_array(), Exponents { e: 2, f: 0 }, None)?;
        assert!(!plan_builder::has_standalone_kernel(&alp.into_array()));

        // FoR(Primitive) — FoR standalone would recurse for non-BP child.
        let prim = PrimitiveArray::new(Buffer::from(vec![1u32, 2, 3]), NonNullable);
        let for_prim = FoR::try_new(prim.into_array(), 100u32.into())?;
        assert!(!plan_builder::has_standalone_kernel(&for_prim.into_array()));

        // Dict and RunEnd always recurse into children.
        let codes = PrimitiveArray::new(Buffer::from(vec![0u32, 1, 0, 1]), NonNullable);
        let values = PrimitiveArray::new(Buffer::from(vec![100u32, 200]), NonNullable);
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?;
        assert!(!plan_builder::has_standalone_kernel(&dict.into_array()));

        Ok(())
    }

    /// Every encoding `has_standalone_kernel` returns `true` for must have
    /// a kernel registered in the CUDA session.
    #[crate::test]
    fn test_has_standalone_kernel_implies_registered_kernel() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let session = CudaSession::create_execution_ctx(&cuda_session())?;
        let cuda_session = session.cuda_session();

        // Leaf encodings.
        let bp = bitpacked_array_u32(6, 2048, &mut ctx);
        let bp_arr = bp.into_array();
        let seq = Sequence::try_new_typed(0u32, 1u32, Nullability::NonNullable, 2048)?;
        let seq_arr = seq.into_array();

        // FoR fusions.
        let for_bp = FoR::try_new(bp_arr.clone(), 100u32.into())?;
        let sliced_bp = bp_arr.slice(100..1500)?;
        let for_sliced_bp = FoR::try_new(sliced_bp, 100u32.into())?;

        // With patches: some values exceed 2^4-1, creating overflow exceptions.
        let values: Vec<u32> = (0..2048)
            .map(|i| if i % 100 == 0 { 1000 } else { (i as u32) % 16 })
            .collect();
        let patched_bp = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
            4,
            &mut ctx,
        )?;
        assert!(patched_bp.patches().is_some(), "expected patches");
        let patched_bp_arr = patched_bp.into_array();
        let for_patched_bp = FoR::try_new(patched_bp_arr.clone(), 100u32.into())?;

        for array in [
            &bp_arr,
            &seq_arr,
            &for_bp.into_array(),
            &for_sliced_bp.into_array(),
            &patched_bp_arr,
            &for_patched_bp.into_array(),
        ] {
            assert!(
                plan_builder::has_standalone_kernel(array),
                "expected has_standalone_kernel=true for {:?}",
                array.encoding_id()
            );
            assert!(
                cuda_session.kernel(&array.encoding_id()).is_some(),
                "has_standalone_kernel=true but no kernel registered for {:?}",
                array.encoding_id()
            );
        }

        Ok(())
    }

    #[test]
    fn test_f64_primitive_fuses() {
        // Raw F64 primitives are now accepted — the kernel operates on uint64_t
        // (same bit width), so LOAD correctly preserves the f64 bit pattern.
        let values: Vec<f64> = vec![1.0, 2.0, 3.0];
        let primitive = PrimitiveArray::new(Buffer::from(values), NonNullable);
        let plan = DispatchPlan::new(&primitive.into_array(), CudaDispatchMode::Auto)
            .expect("DispatchPlan::new should not fail for f64 primitive");
        assert!(
            matches!(plan, DispatchPlan::Fused(_)),
            "expected F64 primitive to be classified as Fused"
        );
    }

    async fn decode_fused(array: &ArrayRef) -> VortexResult<ArrayRef> {
        let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(array, &mut ctx).await?;
        Ok(plan
            .execute(array.len(), &mut ctx)?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array())
    }

    #[rstest]
    #[case::unsliced(3500, None)]
    #[case::mid_chunk(3500, Some(1021..3300))]
    #[case::chunk_boundary(3500, Some(1024..2048))]
    #[crate::test]
    async fn test_fused_alp_rd_f64(
        #[case] len: usize,
        #[case] slice_range: Option<Range<usize>>,
    ) -> VortexResult<()> {
        let sample = [0.1f64, 0.2, 0.3];
        // Outliers at chunk boundaries; null at 1500 and null-on-outlier at 1024.
        let values = PrimitiveArray::from_option_iter((0..len).map(|i| match i {
            1024 | 1500 => None,
            0 | 1023 | 2048 | 3200 => Some(3e100),
            _ => Some(sample[i % 3]),
        }));
        let encoded = RDEncoder::new(&sample).encode(values.as_view());
        assert!(encoded.left_parts_patches().is_some());

        let mut ctx = SESSION.create_execution_ctx();
        let (array, expected) = if let Some(range) = &slice_range {
            let lazy = encoded.clone().into_array().slice(range.clone())?;
            let sliced = <ALPRD as SliceKernel>::slice(encoded.as_view(), range.clone(), &mut ctx)?
                .ok_or_else(|| vortex_err!("expected ALP-RD slice"))?;
            // Test both lazy Slice(ALPRD) and SliceKernel-reduced ALPRD.
            let expected = values.into_array().slice(range.clone())?;
            let actual = decode_fused(&sliced).await?;
            assert_arrays_eq!(actual, expected, &mut ctx);
            (lazy, expected)
        } else {
            (encoded.into_array(), values.into_array())
        };
        let actual = decode_fused(&array).await?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_alp_rd_dictionary_counts_toward_plan_limit() -> VortexResult<()> {
        let codes = BitPacked::encode(
            &buffer![0u16, 1].into_array(),
            1,
            &mut SESSION.create_execution_ctx(),
        )?
        .into_array();
        let array = |right| {
            ALPRD::try_new(
                DType::Primitive(PType::F32, Nullability::NonNullable),
                codes.clone(),
                buffer![0u16, 1],
                right,
                16,
                None,
            )
        };
        let max_ops = (MAX_PLAN_BYTES as usize
            - size_of::<PlanHeader>()
            - size_of::<PackedStage>()
            - size_of::<AlpRdDictionary>())
            / size_of::<ScalarOp>();
        let mut right = buffer![0u32, 1].into_array();
        for _ in 1..max_ops {
            right = FoR::try_new(right, 0u32.into())?.into_array();
        }
        let mode = CudaDispatchMode::DynDispatchOnly;
        assert!(matches!(
            DispatchPlan::new(&array(right.clone())?.into_array(), mode)?,
            DispatchPlan::Fused(_)
        ));
        let larger = FoR::try_new(right, 0u32.into())?.into_array();
        assert!(matches!(
            DispatchPlan::new(&array(larger)?.into_array(), mode)?,
            DispatchPlan::Unfused
        ));
        Ok(())
    }

    #[crate::test]
    async fn test_fused_alp_rd_slice_of_sliced_codes() -> VortexResult<()> {
        let sample = [0.1f64, 0.2, 0.3];
        let values = PrimitiveArray::from_iter((0..3500).map(|i| sample[i % sample.len()]));
        let encoded = RDEncoder::new(&sample).encode(values.as_view());
        let mut ctx = SESSION.create_execution_ctx();
        let sliced = <ALPRD as SliceKernel>::slice(encoded.as_view(), 1021..3300, &mut ctx)?
            .ok_or_else(|| vortex_err!("expected ALP-RD slice"))?;

        let actual = decode_fused(&sliced.slice(10..500)?).await?;
        let expected = values.into_array().slice(1031..1521)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_fused_alp_rd_dictionary_values() -> VortexResult<()> {
        let sample = [0.1f32, 0.2, 0.3];
        let values = PrimitiveArray::from_iter(
            (0..1500).map(|i| if i == 1100 { 3e30 } else { sample[i % 3] }),
        );
        let encoded = RDEncoder::new(&sample).encode(values.as_view());
        assert!(encoded.left_parts_patches().is_some());
        let codes = buffer![1100u16, 1, 0, 1100].into_array();
        let expected = values.into_array().take(codes.clone())?;
        let dict = DictArray::try_new(codes, encoded.into_array())?.into_array();
        let actual = decode_fused(&dict).await?;
        assert_arrays_eq!(actual, expected, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    #[crate::test]
    async fn test_alp_rd_with_uncompressed_codes_is_not_fused() -> VortexResult<()> {
        let sample = [0.1f64, 0.2, 0.3];
        let values = PrimitiveArray::from_option_iter((0..3000).map(|i| match i {
            5 | 2100 => Some(3e100),
            1500 => None,
            _ => Some(sample[i % 3]),
        }));
        let encoded = RDEncoder::new(&sample).encode(values.as_view());
        let mut ctx = SESSION.create_execution_ctx();
        let left_parts = encoded
            .left_parts()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        let uncompressed = ALPRD::try_new(
            encoded.dtype().clone(),
            left_parts.into_array(),
            encoded.left_parts_dictionary().clone(),
            encoded.right_parts().clone(),
            encoded.right_bit_width(),
            encoded.left_parts_patches(),
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&uncompressed, CudaDispatchMode::Auto)?,
            DispatchPlan::Unfused
        ));
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let gpu_result = try_gpu_dispatch(&uncompressed, &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(gpu_result, values, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_alp_f64_for_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // ALP(FoR(BitPacked)) with f64: same structure as the f32 test.
        let len = 3000;
        let exponents = Exponents { e: 2, f: 0 };
        let floats: Vec<f64> = (0..len)
            .map(|i| <f64 as ALPFloat>::decode_single(10 + (i as i64 % 64), exponents))
            .collect();
        let float_prim = PrimitiveArray::new(Buffer::from(floats), NonNullable);

        let alp = alp_encode(float_prim.as_view(), Some(exponents), &mut ctx)?;
        assert!(alp.patches().is_none());
        let for_arr = FoR::encode(
            alp.encoded().clone().execute::<PrimitiveArray>(&mut ctx)?,
            &mut ctx,
        )?;
        let bp = BitPacked::encode(for_arr.encoded(), 6, &mut ctx)?;

        let tree = ALP::new(
            FoR::try_new(bp.into_array(), global_reference(&for_arr)?)?.into_array(),
            exponents,
            None,
        );
        let array = tree.into_array();

        // GPU decode.
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let gpu = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(gpu, array, &mut ctx);

        Ok(())
    }

    #[rstest]
    #[case(4096, None)]
    #[case(4096, Some(100..3000))]
    #[crate::test]
    async fn test_alp_f64_with_patches(
        #[case] len: usize,
        #[case] slice_range: Option<Range<usize>>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values: Vec<f64> = (0..len).map(|i| (i as f64) * 1.1).collect();
        // Insert exception values that ALP can't encode.
        values[0] = 99.9;
        values[500] = std::f64::consts::PI;
        values[1024] = std::f64::consts::E;
        if len > 2048 {
            values[2048] = std::f64::consts::LN_2;
        }
        if len > 3333 {
            values[3333] = std::f64::consts::SQRT_2;
        }

        let float_prim = PrimitiveArray::new(Buffer::from(values), NonNullable);
        let encoded = alp_encode(float_prim.as_view(), None, &mut ctx)?.into_array();

        let (array, base_offset) = if let Some(range) = &slice_range {
            (encoded.slice(range.clone())?, range.start)
        } else {
            (encoded, 0)
        };

        // Decode on CPU as ground truth (accounts for ALP precision loss + patches).
        let cpu_decoded = array.clone().execute::<PrimitiveArray>(&mut ctx)?;
        let expected: Vec<f64> = cpu_decoded.as_slice::<f64>().to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx()).await?;
        let result_prim = result.as_primitive();
        assert_eq!(
            result_prim.dtype(),
            &DType::Primitive(PType::F64, Nullability::NonNullable)
        );
        let actual: Vec<f64> = result_prim.as_slice::<f64>().to_vec();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                a.to_bits() == e.to_bits(),
                "mismatch at index {i} (original index {}): gpu={a} cpu={e} (bits: {:#018x} vs {:#018x})",
                i + base_offset,
                a.to_bits(),
                e.to_bits(),
            );
        }
        Ok(())
    }

    #[crate::test]
    async fn test_alp_slice_with_sparse_integers() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda = CudaSession::create_execution_ctx(&cuda_session())?;
        let encoded = Sparse::try_new(
            buffer![2u32, 5, 7].into_array(),
            PrimitiveArray::from_option_iter([Some(125i64), Some(-250), Some(42)]).into_array(),
            8,
            Scalar::null_native::<i64>(),
            &mut ctx,
        )?;
        let alp = ALP::try_new(encoded.into_array(), Exponents { e: 2, f: 0 }, None)?;
        let slice = alp.into_array().slice(2..6)?;
        assert!(matches!(
            DispatchPlan::new(&slice, CudaDispatchMode::Auto)?,
            DispatchPlan::PartiallyFused { pending_subtrees, .. }
                if pending_subtrees.len() == 1 && pending_subtrees[0].len() == slice.len()
        ));
        let result = try_gpu_dispatch(&slice, &mut cuda).await?;
        let result = result.into_host(cuda.execution_ctx()).await?.into_array();
        let expected = PrimitiveArray::from_option_iter([Some(1.25f64), None, None, Some(-2.5)]);
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn alp_slice_device_patches() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        // Regression test for https://github.com/vortex-data/vortex/issues/7838#issuecomment-4452796116.
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let len = 4096;
        let exponents = Exponents { e: 0, f: 0 };

        async fn device_primitive<T: NativePType>(
            cuda_ctx: &mut CudaExecutionCtx,
            values: Vec<T>,
        ) -> VortexResult<ArrayRef> {
            let array = PrimitiveArray::new(Buffer::from(values), NonNullable);
            Ok(PrimitiveArray::from_buffer_handle(
                cuda_ctx.ensure_on_device(array.buffer_handle().clone())?,
                T::PTYPE,
                NonNullable,
            )
            .into_array())
        }

        let encoded = PrimitiveArray::new(Buffer::from(vec![0i64; len]), NonNullable).into_array();
        let device_indices = device_primitive(&mut cuda_ctx, vec![500u32, 1024, 2048]).await?;
        let device_values = device_primitive(
            &mut cuda_ctx,
            vec![
                std::f64::consts::PI,
                std::f64::consts::E,
                std::f64::consts::LN_2,
            ],
        )
        .await?;
        let device_chunk_offsets = device_primitive(&mut cuda_ctx, vec![0u32, 1, 2, 3]).await?;

        let patches = unsafe {
            Patches::new_unchecked(
                len,
                0,
                device_indices,
                device_values,
                Some(device_chunk_offsets),
                Some(0),
            )
        };
        let alp = ALP::try_new(encoded, exponents, Some(patches))?.into_array();
        let sliced = alp.slice(100..3000)?;

        let canonical = try_gpu_dispatch(&sliced, &mut cuda_ctx).await?;
        let gpu = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let mut expected = vec![0.0f64; sliced.len()];
        expected[500 - 100] = std::f64::consts::PI;
        expected[1024 - 100] = std::f64::consts::E;
        expected[2048 - 100] = std::f64::consts::LN_2;
        let expected = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();

        assert_arrays_eq!(gpu, expected, &mut cpu_ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_runend_u32_ends_u16_values() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        // RunEnd with u32 ends, u16 values. Output type = u16.
        // Ends (u32) differ from output (u16) → pending subtree.
        let ends: Vec<u32> = vec![500, 1000, 1500, 2000];
        let values: Vec<u16> = vec![100, 200, 300, 400];
        let len = 2000;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let ends_arr = PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array();
        let values_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        let re = RunEnd::new(ends_arr, values_arr, cuda_ctx.execution_ctx());
        let array = re.into_array();

        // Ends (u32) are wider than values (u16), so the kernel would truncate
        // ends via load_element<T>. The plan builder rejects this as Unfused.
        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Unfused),
            "expected Unfused for RunEnd with wider ends"
        );

        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u16> = (0..len as u64)
            .map(|i| {
                if i < 500 {
                    100u16
                } else if i < 1000 {
                    200
                } else if i < 1500 {
                    300
                } else {
                    400
                }
            })
            .collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_fused_dict_checks_codes_before_narrowing() -> VortexResult<()> {
        let dict = DictArray::try_new(
            buffer![1u64, 2, 1 << 32, 0].into_array(),
            buffer![11u64, 22].into_array(),
        )?;
        let actual = decode_fused(&dict.into_array()).await?;
        assert_arrays_eq!(
            actual,
            buffer![22u64, 0, 0, 11].into_array(),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[crate::test]
    async fn test_fused_dict_checks_unbounded_bitpacked_codes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = buffer![2u32, 3, 2].into_array();
        let offsets = BitPacked::encode(&buffer![0u32, 1, 0].into_array(), 1, &mut ctx)?;
        // Code 3 can come from a patch, from the packed bits, or from the FoR reference.
        for codes in [
            BitPacked::encode(&codes, 1, &mut ctx)?.into_array(),
            BitPacked::encode(&codes, 2, &mut ctx)?.into_array(),
            FoR::try_new(offsets.into_array(), 2u32.into())?.into_array(),
        ] {
            let dict = DictArray::try_new(codes, buffer![11u32, 22, 33].into_array())?;
            let actual = decode_fused(&dict.into_array()).await?;
            assert_arrays_eq!(actual, buffer![33u32, 0, 33].into_array(), &mut ctx);
        }
        Ok(())
    }

    #[crate::test]
    async fn test_dict_bitpacked_u8_codes_u32_values() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        // Dict with BitPacked u8 codes (narrower than u32 output) and u32 values.
        // The kernel's bitunpack_typed decodes at the source's native width and
        // widens to T, so this fuses into a single kernel launch.
        let dict_values: Vec<u32> = vec![100, 200, 300, 400];
        let len = 2048;
        let codes: Vec<u8> = (0..len).map(|i| (i % dict_values.len()) as u8).collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes.clone()), NonNullable);
        // BitPack the u8 codes at 2 bits (4 values need 2 bits)
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), 2, &mut cpu_ctx)
            .vortex_expect("bitpack codes");
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_bp.into_array(), values_prim.into_array())?;
        let array = dict.into_array();

        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width Dict with BitPacked codes"
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    /// Dict with non-Primitive narrower codes (BitPacked) at various
    /// code/value widths. These fuse into a single kernel because
    /// bitunpack_typed decodes at the source's native width and widens to T.
    #[rstest]
    #[case::bp_u8_codes_u16_values(PType::U8, 2u8, 3000usize, vec![100u16, 200, 300, 400])]
    #[case::bp_u8_codes_u32_values(PType::U8, 2u8, 3000usize, vec![100_000u32, 200_000, 300_000, 400_000])]
    #[case::bp_u8_codes_8_values_u32_values(PType::U8, 4u8, 2048usize, vec![1_000_000u32, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000, 8_000_000])]
    #[case::bp_u16_codes_u32_values(PType::U16, 4u8, 2048usize, vec![1_000_000u32, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000, 8_000_000])]
    #[crate::test]
    async fn test_dict_mixed_width_bitpacked_codes<V: NativePType>(
        #[case] codes_ptype: PType,
        #[case] bit_width: u8,
        #[case] len: usize,
        #[case] dict_values: Vec<V>,
    ) -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let dict_size = dict_values.len();
        let codes: Vec<u8> = (0..len).map(|i| (i % dict_size) as u8).collect();

        let codes_prim = match codes_ptype {
            PType::U8 => PrimitiveArray::from_iter(codes.iter().copied()),
            PType::U16 => PrimitiveArray::from_iter(codes.iter().copied().map(u16::from)),
            _ => unreachable!("fixture only uses U8/U16 dictionary codes"),
        };
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), bit_width, &mut cpu_ctx)
            .vortex_expect("bitpack codes");
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_bp.into_array(), values_prim.into_array())?;
        let array = dict.into_array();

        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width Dict with BitPacked codes"
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<V> = codes.iter().map(|&c| dict_values[c as usize]).collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    /// Dict with FoR(BitPacked) codes narrower than the value type.
    /// The entire codes decode chain runs at the narrower width; the kernel
    /// decodes at native width and widens to T, fusing everything.
    #[rstest]
    #[case::for_bp_u8_codes_u32_values(PType::U8, 3u8, 3000usize, vec![100u32, 200, 300, 400, 500, 600, 700, 800])]
    #[case::for_bp_u8_codes_8_values_u32_values(PType::U8, 4u8, 2048usize, vec![10_000u32, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000])]
    #[case::for_bp_u16_codes_u32_values(PType::U16, 4u8, 2048usize, vec![10_000u32, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000])]
    #[crate::test]
    async fn test_dict_mixed_width_for_bp_codes<V: NativePType>(
        #[case] codes_ptype: PType,
        #[case] bit_width: u8,
        #[case] len: usize,
        #[case] dict_values: Vec<V>,
    ) -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let dict_size = dict_values.len();
        let codes: Vec<u8> = (0..len).map(|i| (i % dict_size) as u8).collect();

        let codes_prim = match codes_ptype {
            PType::U8 => PrimitiveArray::from_iter(codes.iter().copied()),
            PType::U16 => PrimitiveArray::from_iter(codes.iter().copied().map(u16::from)),
            _ => unreachable!("fixture only uses U8/U16 dictionary codes"),
        };
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), bit_width, &mut cpu_ctx)
            .vortex_expect("bitpack codes");
        let reference = match codes_ptype {
            PType::U8 => Scalar::from(0u8),
            PType::U16 => Scalar::from(0u16),
            _ => unreachable!("fixture only uses U8/U16 dictionary codes"),
        };
        let codes_for = FoR::try_new(codes_bp.into_array(), reference)?;
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_for.into_array(), values_prim.into_array())?;
        let array = dict.into_array();

        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width Dict with FoR(BitPacked) codes"
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<V> = codes.iter().map(|&c| dict_values[c as usize]).collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);

        Ok(())
    }

    /// RunEnd with non-Primitive narrower ends (BitPacked) and wider output
    /// values. The kernel decodes at the source's native width and widens
    /// to T in shared memory, fusing everything into one launch.
    #[rstest]
    #[case::bp_u8_ends_u16_values(
        vec![25u8, 50, 75, 100],
        vec![10u16, 20, 30, 40],
    )]
    #[case::bp_u8_ends_u32_values(
        vec![40u8, 80, 120],
        vec![1000u32, 2000, 3000],
    )]
    #[case::bp_u16_ends_u32_values(
        vec![500u16, 1000, 1500, 2000],
        vec![100_000u32, 200_000, 300_000, 400_000],
    )]
    #[crate::test]
    async fn test_runend_mixed_width_bitpacked_ends<E: NativePType + Into<u64>, V: NativePType>(
        #[case] ends: Vec<E>,
        #[case] values: Vec<V>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let ends_u64: Vec<u64> = ends.iter().map(|e| (*e).into()).collect();
        let len = *ends_u64.last().unwrap() as usize;
        let bit_width = 64 - ends_u64.iter().max().unwrap().leading_zeros() as u8;
        let ends_prim = PrimitiveArray::new(Buffer::from(ends.clone()), NonNullable);
        let ends_bp = BitPacked::encode(&ends_prim.into_array(), bit_width, &mut ctx)
            .vortex_expect("bitpack ends");

        let values_prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let re = RunEnd::new(ends_bp.into_array(), values_prim.into_array(), &mut ctx);
        let array = re.into_array();

        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width RunEnd with BitPacked ends"
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let mut expected: Vec<V> = Vec::with_capacity(len);
        let mut prev: u64 = 0;
        for (end, val) in ends_u64.iter().zip(values.iter()) {
            let run_len = (*end - prev) as usize;
            expected.extend(std::iter::repeat_n(*val, run_len));
            prev = *end;
        }
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut ctx);

        Ok(())
    }

    /// RunEnd with FoR(BitPacked) narrower ends: the full decode chain for
    /// ends runs at a narrower width; the kernel's bitunpack_typed decodes
    /// at native width and widens to T, fusing everything.
    #[crate::test]
    async fn test_runend_mixed_width_for_bp_u16_ends_u32_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let ends: Vec<u16> = vec![500, 1000, 1500, 2000];
        let values: Vec<u32> = vec![100, 200, 300, 400];
        let len = 2000usize;

        let ends_prim = PrimitiveArray::new(Buffer::from(ends.clone()), NonNullable);
        let ends_bp =
            BitPacked::encode(&ends_prim.into_array(), 11, &mut ctx).vortex_expect("bitpack ends");
        let ends_for = FoR::try_new(ends_bp.into_array(), Scalar::from(0u16))?;

        let values_prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let re = RunEnd::new(ends_for.into_array(), values_prim.into_array(), &mut ctx);
        let array = re.into_array();

        let plan = DispatchPlan::new(&array, CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Fused(..)),
            "expected Fused for mixed-width RunEnd with FoR(BitPacked) ends"
        );

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&array, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let mut expected: Vec<u32> = Vec::with_capacity(len);
        let mut prev = 0u16;
        for (&end, &val) in ends.iter().zip(values.iter()) {
            expected.extend(std::iter::repeat_n(val, (end - prev) as usize));
            prev = end;
        }
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut ctx);

        Ok(())
    }

    #[crate::test]
    async fn test_sliced_dict_mixed_width() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Sliced Dict with u8 codes and u32 values — combines PartiallyFused + slice handling.
        let dict_values: Vec<u32> = vec![100, 200, 300, 400];
        let full_len = 4096;
        let codes: Vec<u8> = (0..full_len)
            .map(|i| (i % dict_values.len()) as u8)
            .collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes.clone()), NonNullable);
        let values_prim = PrimitiveArray::new(Buffer::from(dict_values.clone()), NonNullable);
        let dict = DictArray::try_new(codes_prim.into_array(), values_prim.into_array())?;

        // Slice from 1000..3000
        let sliced = dict.into_array().slice(1000..3000)?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&sliced, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected: Vec<u32> = codes[1000..3000]
            .iter()
            .map(|&c| dict_values[c as usize])
            .collect();
        let expected_arr = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut ctx);

        Ok(())
    }

    /// Verify that `load_element<T>` sign-extends signed narrow types when
    /// widening to a wider T. E.g. i8(-1) = 0xFF must become u32(0xFFFFFFFF)
    /// (the bit-pattern for i32(-1)), not u32(0x000000FF) = 255.
    #[crate::test]
    fn test_load_element_sign_extends_i8_to_u32() -> VortexResult<()> {
        let cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let i8_values: Vec<i8> = vec![-1, -2, -3, 127, -128, 0, 1, 42];
        let len = i8_values.len();
        let device_buf = Arc::new(
            cuda_ctx
                .stream()
                .clone_htod(&i8_values)
                .map_err(|e| vortex_err!("htod: {e}"))?,
        );
        let input_ptr = device_buf.device_address();

        // Build a single-stage LOAD plan: source ptype = I8, output ptype = U32.
        // The kernel (instantiated as u32) must sign-extend each i8 element.
        let plan = single_stage_plan(
            input_ptr,
            len as u32,
            PTypeTag_PTYPE_I8,
            SourceOp::load(),
            &[],
            PTypeTag_PTYPE_U32,
        );

        let actual = run_dynamic_dispatch_plan(&cuda_ctx, len, &plan, SMEM_TILE_SIZE * 4)?;

        // Expected: each i8 sign-extended to i32, then viewed as u32.
        let expected: Vec<u32> = i8_values.iter().map(|&v| (v as i32) as u32).collect();
        assert_eq!(actual, expected);

        Ok(())
    }

    /// Same as above but for i16 → u32 widening.
    #[crate::test]
    fn test_load_element_sign_extends_i16_to_u32() -> VortexResult<()> {
        let cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let i16_values: Vec<i16> = vec![-1, -256, -32768, 32767, 0, 1, -100, 12345];
        let len = i16_values.len();
        let device_buf = Arc::new(
            cuda_ctx
                .stream()
                .clone_htod(&i16_values)
                .map_err(|e| vortex_err!("htod: {e}"))?,
        );
        let input_ptr = device_buf.device_address();

        let plan = single_stage_plan(
            input_ptr,
            len as u32,
            PTypeTag_PTYPE_I16,
            SourceOp::load(),
            &[],
            PTypeTag_PTYPE_U32,
        );

        let actual = run_dynamic_dispatch_plan(&cuda_ctx, len, &plan, SMEM_TILE_SIZE * 4)?;

        let expected: Vec<u32> = i16_values.iter().map(|&v| (v as i32) as u32).collect();
        assert_eq!(actual, expected);

        Ok(())
    }

    // ═══════════════════════════════════════════════════════════════════
    // Validity propagation tests
    // ═══════════════════════════════════════════════════════════════════

    /// Nullable Primitive array — LOAD source with validity propagated.
    #[crate::test]
    async fn test_nullable_primitive() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let array = PrimitiveArray::from_option_iter(
            (0..2048u32).map(|i| if i % 3 == 0 { None } else { Some(i) }),
        );

        let gpu = try_gpu_dispatch(&array.clone().into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(gpu, array, &mut cpu_ctx);
        Ok(())
    }

    /// Nullable FoR(BitPacked) — validity from the root propagated through
    /// the fused plan. The standard encoding flow is: subtract FoR reference
    /// to get residuals, then bitpack. BitPacked::encode preserves input
    /// validity, so this produces a real nullable FoR(BitPacked) tree.
    #[crate::test]
    async fn test_nullable_for_bitpacked() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let len = 2048;
        let reference = 1000u32;

        // Original values in [reference, reference+63], every 5th null.
        let values: Vec<Option<u32>> = (0..len)
            .map(|i| {
                if i % 5 == 0 {
                    None
                } else {
                    Some((i as u32 % 64) + reference)
                }
            })
            .collect();
        let prim = PrimitiveArray::from_option_iter(values.iter().copied());

        // FoR encoding: subtract reference to get residuals [0..63].
        // Null positions get 0 (from from_option_iter), which is fine —
        // after subtracting reference it wraps, but validity masks it.
        let residuals =
            PrimitiveArray::from_option_iter(values.iter().map(|v| v.map(|x| x - reference)));

        // BitPacked::encode preserves nullable validity from the input.
        let bp = BitPacked::encode(&residuals.into_array(), 6, &mut cpu_ctx)?;
        let for_arr = FoR::try_new(bp.into_array(), reference.into())?;

        // Verify the plan actually fuses (not just a LOAD).
        assert!(
            matches!(
                DispatchPlan::new(&for_arr.clone().into_array(), CudaDispatchMode::Auto)?,
                DispatchPlan::Standalone | DispatchPlan::Fused(_)
            ),
            "FoR(BitPacked) with nullable validity should be fusable"
        );

        let gpu = try_gpu_dispatch(&for_arr.into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(prim, gpu, &mut cpu_ctx);
        Ok(())
    }

    /// AllInvalid array preserves its logical nulls and dtype.
    #[crate::test]
    async fn test_all_invalid_preserves_nulls() -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let array = PrimitiveArray::new(Buffer::from(vec![0u32; 2048]), Validity::AllInvalid);

        let result = try_gpu_dispatch(&array.into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?;

        let prim = result.into_primitive();
        assert_eq!(prim.len(), 2048);
        assert!(matches!(prim.validity()?, Validity::AllInvalid));
        assert_eq!(
            prim.dtype(),
            &DType::Primitive(PType::U32, Nullability::Nullable)
        );
        Ok(())
    }

    /// AllValid nullable array — should fuse and produce AllValid output.
    #[crate::test]
    async fn test_all_valid_nullable() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let values: Vec<u32> = (0..2048).collect();
        let array = PrimitiveArray::new(Buffer::from(values.clone()), Validity::AllValid);

        let gpu = try_gpu_dispatch(&array.clone().into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(gpu, array, &mut cpu_ctx);
        Ok(())
    }

    /// Dict with null codes must fall back to Unfused.
    #[test]
    fn test_dict_nullable_codes_rejected() -> VortexResult<()> {
        use vortex::buffer::buffer;

        let codes = PrimitiveArray::from_option_iter([Some(0u32), None, Some(1), None, Some(2)]);
        let values = PrimitiveArray::new(buffer![10u32, 20, 30], NonNullable);
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?;

        let plan = DispatchPlan::new(&dict.into_array(), CudaDispatchMode::Auto)?;
        assert!(
            matches!(plan, DispatchPlan::Unfused),
            "Dict with null codes should fall back to Unfused"
        );
        Ok(())
    }

    /// Known-valid codes can fuse even when the dictionary values contain nulls.
    #[rstest]
    #[case::non_nullable(NonNullable)]
    #[case::all_valid(Validity::AllValid)]
    #[crate::test]
    async fn test_dict_nullable_values_fuses(#[case] validity: Validity) -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let codes = PrimitiveArray::new(buffer![0u32, 1, 2, 2, 1, 0], validity);
        let values = PrimitiveArray::from_option_iter([Some(10u32), None, Some(30)]);
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?.into_array();
        let gpu = decode_fused(&dict).await?;
        assert_arrays_eq!(gpu, dict, &mut cpu_ctx);
        Ok(())
    }

    /// Force a single resident block to reuse its word ranks across disjoint ranges.
    #[crate::test]
    async fn test_filter_grid_stride() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let rows = 0..8197u32;
        let keep = |row: u32| !(2048..4096).contains(&row) && row.is_multiple_of(3);
        let mask = Mask::from_iter(rows.clone().map(keep));
        let expected = PrimitiveArray::from_iter(rows.clone().filter(|&row| keep(row)));
        let filter = PrimitiveArray::from_iter(rows).into_array().filter(mask)?;
        let plan = dispatch_plan(&filter, &mut ctx).await?;
        let (function, _) = dispatch_kernel(
            &ctx,
            PType::U32,
            &plan.dispatch_plan,
            filter.len(),
            plan.shared_mem_bytes,
        )?;
        let actual = run_dynamic_dispatch_plan_with_grid(
            &ctx,
            &function,
            filter.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
            1,
        )?;
        assert_arrays_eq!(
            PrimitiveArray::from_iter(actual),
            expected,
            ctx.execution_ctx()
        );
        Ok(())
    }

    /// Fused filtering must preserve nulls at the selected positions.
    #[rstest]
    #[case::primitive(false)]
    #[case::for_bitpacked(true)]
    #[crate::test]
    async fn test_nullable_fused_filter(#[case] compressed: bool) -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?
            .with_dispatch_mode(CudaDispatchMode::DynDispatchOnly);

        let len = 2048usize;
        let values: Vec<Option<u32>> = (0..len)
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some((i % 64) as u32)
                }
            })
            .collect();
        let prim = PrimitiveArray::from_option_iter(values.iter().copied());

        // Keep every other element.
        let mask = Mask::from_iter((0..len).map(|i| i % 2 == 0));
        let child = if compressed {
            let bp = BitPacked::encode(&prim.into_array(), 6, &mut cpu_ctx)?;
            FoR::try_new(bp.into_array(), 0u32.into())?.into_array()
        } else {
            prim.into_array()
        };
        let filter_array = FilterArray::try_new(child, mask)?.into_array();
        let gpu = try_gpu_dispatch(&filter_array, &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected = PrimitiveArray::from_option_iter(values.into_iter().step_by(2));
        assert_arrays_eq!(gpu, expected, &mut cpu_ctx);
        Ok(())
    }

    /// Empty nullable array should preserve nullability.
    #[crate::test]
    async fn test_empty_nullable_array() -> VortexResult<()> {
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let array = PrimitiveArray::new(Buffer::<u32>::empty(), Validity::AllValid);
        let result = try_gpu_dispatch(&array.into_array(), &mut cuda_ctx).await?;
        let prim = result.into_primitive();
        assert_eq!(prim.len(), 0);
        assert_eq!(prim.validity()?.nullability(), Nullability::Nullable);
        assert_eq!(
            prim.dtype(),
            &DType::Primitive(PType::U32, Nullability::Nullable)
        );
        Ok(())
    }

    // ---------------------------------------------------------------
    // Patch tests — fused dynamic dispatch with exception values
    // ---------------------------------------------------------------

    #[crate::test]
    async fn test_bitpacked_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 3000;
        let bit_width: u8 = 4;
        let max_val = (1u32 << bit_width) - 1;
        let values: Vec<u32> = (0..len)
            .map(|i| {
                if i % 100 == 0 {
                    1000
                } else {
                    (i as u32) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let array = bp.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            values.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, values);
        Ok(())
    }

    #[rstest]
    #[case::mid_slice(5000, Some(500..3500))]
    #[case::start_slice(5000, Some(0..1000))]
    #[case::chunk_aligned(5000, Some(1024..3000))]
    #[crate::test]
    async fn test_bitpacked_with_patches_sliced(
        #[case] len: usize,
        #[case] slice_range: Option<Range<usize>>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 4;
        let max_val = (1u32 << bit_width) - 1;
        let values: Vec<u32> = (0..len)
            .map(|i| {
                if i % 100 == 0 {
                    1000
                } else {
                    (i as u32) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let (array, expected) = if let Some(range) = slice_range {
            let sliced = bp.into_array().slice(range.clone())?;
            (sliced, values[range].to_vec())
        } else {
            (bp.into_array(), values)
        };

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 3000;
        let bit_width: u8 = 6;
        let reference = 42u32;
        let max_val = (1u32 << bit_width) - 1;
        let residuals: Vec<u32> = (0..len)
            .map(|i| {
                if i % 200 == 0 {
                    500
                } else {
                    (i as u32) % (max_val + 1)
                }
            })
            .collect();
        let all_values: Vec<u32> = residuals.iter().map(|&v| v + reference).collect();

        let prim = PrimitiveArray::new(Buffer::from(residuals), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");
        let for_arr = FoR::try_new(bp.into_array(), Scalar::from(reference))?;

        let array = for_arr.into_array();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            all_values.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, all_values);
        Ok(())
    }

    #[crate::test]
    async fn test_for_bitpacked_with_patches_sliced() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 5000;
        let bit_width: u8 = 6;
        let reference = 42u32;
        let max_val = (1u32 << bit_width) - 1;
        let residuals: Vec<u32> = (0..len)
            .map(|i| {
                if i % 200 == 0 {
                    500
                } else {
                    (i as u32) % (max_val + 1)
                }
            })
            .collect();
        let all_values: Vec<u32> = residuals.iter().map(|&v| v + reference).collect();

        let prim = PrimitiveArray::new(Buffer::from(residuals), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");
        let for_arr = FoR::try_new(bp.into_array(), Scalar::from(reference))?;

        let range = 500..3500;
        let sliced = for_arr.into_array().slice(range.clone())?;
        let expected = all_values[range].to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&sliced, &mut cuda_ctx).await?;
        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[rstest]
    #[case::unsliced(2000, None)]
    #[case::mid_slice(5000, Some(100..4000))]
    #[case::large_offset(5000, Some(1500..4500))]
    #[crate::test]
    async fn test_alp_with_patches(
        #[case] len: usize,
        #[case] slice_range: Option<Range<usize>>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values: Vec<f32> = (0..len).map(|i| (i as f32) * 1.1).collect();
        // Insert exception values that ALP can't encode.
        values[0] = 99.9;
        values[500] = PI;
        values[1024] = E;
        if len > 2048 {
            values[2048] = LN_2;
        }
        if len > 3333 {
            values[3333] = SQRT_2;
        }

        let float_prim = PrimitiveArray::new(Buffer::from(values), NonNullable);
        let encoded = alp_encode(float_prim.as_view(), None, &mut ctx)?.into_array();

        let (array, base_offset) = if let Some(range) = &slice_range {
            (encoded.slice(range.clone())?, range.start)
        } else {
            (encoded, 0)
        };

        // Decode on CPU as ground truth (accounts for ALP precision loss + patches).
        let cpu_decoded = array.clone().execute::<PrimitiveArray>(&mut ctx)?;
        let expected: Vec<f32> = cpu_decoded.as_slice::<f32>().to_vec();

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        let actual = run_dispatch_plan_f32(
            &cuda_ctx,
            expected.len(),
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                a.to_bits() == e.to_bits(),
                "mismatch at index {i} (original index {}): gpu={a} cpu={e} (bits: {:#010x} vs {:#010x})",
                i + base_offset,
                a.to_bits(),
                e.to_bits(),
            );
        }
        Ok(())
    }

    // ---------------------------------------------------------------
    // Additional patch tests — typed widths, edge cases, composites
    // ---------------------------------------------------------------

    /// u8 BitPacked with patches (bit_width=3, patch values > 7).
    #[crate::test]
    async fn test_bitpacked_with_patches_u8() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 3;
        let len = 3000usize;
        let max_val = (1u8 << bit_width) - 1;
        let values: Vec<u8> = (0..len)
            .map(|i| {
                if i % 100 == 0 {
                    200u8
                } else {
                    (i as u8) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&bp.into_array(), &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut ctx);
        Ok(())
    }

    /// u16 BitPacked with patches (bit_width=6, patch values > 63).
    #[crate::test]
    async fn test_bitpacked_with_patches_u16() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 6;
        let len = 3000usize;
        let max_val = (1u16 << bit_width) - 1;
        let values: Vec<u16> = (0..len)
            .map(|i| {
                if i % 150 == 0 {
                    5000u16
                } else {
                    (i as u16) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut cpu_ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&bp.into_array(), &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);
        Ok(())
    }

    /// u64 BitPacked with patches (bit_width=4, patch values > 15).
    #[crate::test]
    async fn test_bitpacked_with_patches_u64() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 4;
        let len = 3000usize;
        let max_val = (1u64 << bit_width) - 1;
        let values: Vec<u64> = (0..len)
            .map(|i| {
                if i % 200 == 0 {
                    1_000_000u64
                } else {
                    (i as u64) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut cpu_ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&bp.into_array(), &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();

        let expected_arr = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        assert_arrays_eq!(result, expected_arr, &mut cpu_ctx);
        Ok(())
    }

    /// Three `loop_ranges` blocks over eight ranges, so every block loops.
    #[rstest]
    #[case::dict_bitpacked_codes_for_values(dict_bp_codes_for_values())]
    #[case::dict_primitive_codes(dict_primitive_codes())]
    #[case::runend(runend_u32())]
    #[crate::test]
    async fn test_input_stages_with_fewer_blocks_than_ranges(
        #[case] array: VortexResult<ArrayRef>,
    ) -> VortexResult<()> {
        let array = array?;
        let len = array.len();
        let mut ctx = SESSION.create_execution_ctx();
        let expected = array.clone().execute::<PrimitiveArray>(&mut ctx)?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        assert!(plan.dispatch_plan.num_stages() > 1);
        let loop_ranges =
            cuda_ctx.load_function_with_suffixes("dynamic_dispatch", &["u32", "loop_ranges"])?;
        let actual = run_dynamic_dispatch_plan_with_grid(
            &cuda_ctx,
            &loop_ranges,
            len,
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
            3,
        )?;
        assert_eq!(actual, expected.as_slice::<u32>());
        Ok(())
    }

    const INPUT_STAGE_TEST_LEN: usize = ELEMENTS_PER_BLOCK as usize * 7 + 100;

    fn dict_bp_codes_for_values() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes: Vec<u32> = (0..INPUT_STAGE_TEST_LEN as u32)
            .map(|i| (i * 7) % 1000)
            .collect();
        let codes = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(codes), NonNullable).into_array(),
            10,
            &mut ctx,
        )?;
        let values: Vec<u32> = (0..1000).map(|i| i % 64).collect();
        let values = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
            6,
            &mut ctx,
        )?;
        let values = FoR::try_new(values.into_array(), Scalar::from(5000u32))?;
        Ok(DictArray::try_new(codes.into_array(), values.into_array())?.into_array())
    }

    fn dict_primitive_codes() -> VortexResult<ArrayRef> {
        let codes: Vec<u16> = (0..INPUT_STAGE_TEST_LEN)
            .map(|i| ((i * 13) % 300) as u16)
            .collect();
        let values: Vec<u32> = (0..300).map(|i| i * 1000 + 42).collect();
        Ok(DictArray::try_new(
            PrimitiveArray::new(Buffer::from(codes), NonNullable).into_array(),
            PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
        )?
        .into_array())
    }

    fn runend_u32() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let run_len = 37;
        let num_runs = INPUT_STAGE_TEST_LEN.div_ceil(run_len);
        let ends: Vec<u32> = (1..=num_runs)
            .map(|i| (i * run_len).min(INPUT_STAGE_TEST_LEN) as u32)
            .collect();
        let values: Vec<u32> = (0..num_runs as u32).map(|i| i * 3 + 1).collect();
        Ok(RunEnd::new(
            PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array(),
            PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
            &mut ctx,
        )
        .into_array())
    }

    /// The plan is passed by value in a `MAX_PLAN_BYTES` kernel parameter. Each nested FoR adds
    /// one scalar op, so the largest plan that fits is fused and decodes correctly, and one more
    /// op falls back to unfused dispatch.
    #[rstest]
    #[case::largest_fused_plan(0, true)]
    #[case::one_op_too_many(1, false)]
    #[crate::test]
    async fn test_plan_size_limit(
        #[case] extra_ops: usize,
        #[case] fused: bool,
    ) -> VortexResult<()> {
        let max_ops =
            (MAX_PLAN_BYTES as usize - size_of::<PlanHeader>() - size_of::<PackedStage>())
                / size_of::<ScalarOp>();
        let ops = max_ops + extra_ops;
        let len = 3000u32;

        let mut array = PrimitiveArray::new(Buffer::from_iter(0..len), NonNullable).into_array();
        for _ in 0..ops {
            array = FoR::try_new(array, Scalar::from(1u32))?.into_array();
        }

        let plan = DispatchPlan::new(&array, CudaDispatchMode::DynDispatchOnly)?;
        assert_eq!(matches!(plan, DispatchPlan::Fused(_)), fused);
        assert_eq!(matches!(plan, DispatchPlan::Unfused), !fused);
        if !fused {
            return Ok(());
        }

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&array, &mut cuda_ctx).await?;
        let actual = run_dynamic_dispatch_plan(
            &cuda_ctx,
            len as usize,
            &plan.dispatch_plan,
            plan.shared_mem_bytes,
        )?;
        let expected: Vec<u32> = (0..len).map(|i| i + ops as u32).collect();
        assert_eq!(actual, expected);
        Ok(())
    }

    /// Integer `Widen` fuses as an `EXTEND` op after its child's ops, which decode narrow values
    /// at the output width with zero extension. Each case has values at the narrow type's minimum
    /// and maximum, and the signed cases negative values, so a missing or wrong extension shows.
    #[rstest]
    #[case::i32_for_bitpacked_to_i64(widen_i32_for_bitpacked(), PType::I64)]
    #[case::i8_for_bitpacked_to_i32(widen_i8_for_bitpacked(), PType::I32)]
    #[case::i16_zigzag_to_i64(widen_i16_zigzag(), PType::I64)]
    #[case::i16_dict_to_i64(widen_i16_dict(), PType::I64)]
    #[case::i32_runend_to_i64(widen_i32_runend(), PType::I64)]
    #[case::i8_primitive_to_i16(widen_i8_primitive(), PType::I16)]
    #[case::u16_bitpacked_to_u64(widen_u16_bitpacked(), PType::U64)]
    #[crate::test]
    async fn test_widen_fused(
        #[case] child: VortexResult<ArrayRef>,
        #[case] ptype: PType,
    ) -> VortexResult<()> {
        let child = child?;
        let widen = WidenArray::try_new(child, DType::Primitive(ptype, Nullability::NonNullable))?
            .into_array();
        assert!(matches!(
            DispatchPlan::new(&widen, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));

        let mut ctx = SESSION.create_execution_ctx();
        let expected = widen.clone().execute::<PrimitiveArray>(&mut ctx)?;
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&widen, &mut cuda_ctx).await?;
        let actual = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(actual, expected.into_array(), &mut ctx);
        Ok(())
    }

    const WIDEN_TEST_LEN: usize = 3000;

    /// FoR over BitPacked residuals spanning the whole i32 range, from `i32::MIN`.
    fn widen_i32_for_bitpacked() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let residuals: Vec<i32> = (0..WIDEN_TEST_LEN)
            .map(|i| {
                if i == 1 {
                    i32::MAX
                } else {
                    (i * 1_000_003 % 4_000_000) as i32
                }
            })
            .collect();
        let residuals = PrimitiveArray::new(Buffer::from(residuals), NonNullable).into_array();
        let bp = BitPacked::encode(&residuals, 31, &mut ctx)?;
        Ok(FoR::try_new(bp.into_array(), Scalar::from(i32::MIN))?.into_array())
    }

    /// FoR over BitPacked residuals spanning the whole i8 range, from `i8::MIN`.
    fn widen_i8_for_bitpacked() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let residuals: Vec<i8> = (0..WIDEN_TEST_LEN).map(|i| (i % 128) as i8).collect();
        let residuals = PrimitiveArray::new(Buffer::from(residuals), NonNullable).into_array();
        let bp = BitPacked::encode(&residuals, 7, &mut ctx)?;
        Ok(FoR::try_new(bp.into_array(), Scalar::from(i8::MIN))?.into_array())
    }

    /// ZigZag-encoded i16 values, including `i16::MIN` and `i16::MAX` as BitPacked patches.
    fn widen_i16_zigzag() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let encoded: Vec<u16> = (0..WIDEN_TEST_LEN)
            .map(|i| match i {
                0 => u16::MAX,
                1 => u16::MAX - 1,
                _ => (i * 37 % 65536) as u16,
            })
            .collect();
        let encoded = PrimitiveArray::new(Buffer::from(encoded), NonNullable).into_array();
        // Values above 15 bits, `i16::MIN` and `i16::MAX` among them, become patches.
        let bp = BitPacked::encode(&encoded, 15, &mut ctx)?;
        Ok(ZigZag::try_new(bp.into_array())?.into_array())
    }

    /// Dict with i16 values, including `i16::MIN` and `i16::MAX`.
    fn widen_i16_dict() -> VortexResult<ArrayRef> {
        let values: Vec<i16> = vec![i16::MIN, -1, 0, 1, i16::MAX, -300];
        let codes: Vec<u8> = (0..WIDEN_TEST_LEN)
            .map(|i| (i % values.len()) as u8)
            .collect();
        Ok(DictArray::try_new(
            PrimitiveArray::new(Buffer::from(codes), NonNullable).into_array(),
            PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
        )?
        .into_array())
    }

    /// RunEnd with i32 values, including `i32::MIN` and `i32::MAX`.
    fn widen_i32_runend() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let ends: Vec<u32> = vec![700, 1500, 2200, 3000];
        let values: Vec<i32> = vec![i32::MIN, -5, i32::MAX, 0];
        Ok(RunEnd::new(
            PrimitiveArray::new(Buffer::from(ends), NonNullable).into_array(),
            PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
            &mut ctx,
        )
        .into_array())
    }

    /// Primitive i8 values over the whole i8 range.
    fn widen_i8_primitive() -> VortexResult<ArrayRef> {
        let values: Vec<i8> = (0..WIDEN_TEST_LEN).map(|i| (i % 256) as u8 as i8).collect();
        Ok(PrimitiveArray::new(Buffer::from(values), NonNullable).into_array())
    }

    /// BitPacked u16 values, including `u16::MAX` as patches.
    fn widen_u16_bitpacked() -> VortexResult<ArrayRef> {
        let mut ctx = SESSION.create_execution_ctx();
        let values: Vec<u16> = (0..WIDEN_TEST_LEN)
            .map(|i| {
                if i % 7 == 0 {
                    u16::MAX
                } else {
                    (i * 13) as u16
                }
            })
            .collect();
        let values = PrimitiveArray::new(Buffer::from(values), NonNullable).into_array();
        // Values above 15 bits, `u16::MAX` among them, become patches.
        Ok(BitPacked::encode(&values, 15, &mut ctx)?.into_array())
    }

    /// Dict where codes are BitPacked u32 with patches exceeding the bit width.
    #[crate::test]
    async fn test_dict_bitpacked_codes_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict_values: Vec<u32> = (0..256).map(|i| i * 1000 + 42).collect();
        let len = 3000;
        let bit_width: u8 = 4;
        let max_code = (1u32 << bit_width) - 1;
        // Some codes exceed max_code (15), creating patches in the BitPacked codes.
        let codes: Vec<u32> = (0..len)
            .map(|i| {
                if i % 100 == 0 {
                    100u32 // exceeds max_code=15, becomes a patch
                } else {
                    (i as u32) % (max_code + 1)
                }
            })
            .collect();
        let expected: Vec<u32> = codes.iter().map(|&c| dict_values[c as usize]).collect();

        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let codes_bp = BitPacked::encode(&codes_prim.into_array(), bit_width, &mut ctx)?;
        assert!(codes_bp.patches().is_some(), "expected patches on codes");

        let values_prim = PrimitiveArray::new(Buffer::from(dict_values), NonNullable);
        let dict = DictArray::try_new(codes_bp.into_array(), values_prim.into_array())?;

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&dict.into_array(), &mut cuda_ctx).await?;
        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, expected);
        Ok(())
    }

    /// Dict whose BitPacked values span several FastLanes chunks and carry patches.
    ///
    /// The values decode in an input stage, where the block splits each 32- and 64-bit lane
    /// into slices and spreads the slices of every chunk across its threads, then scatters
    /// the patches of all chunks. Codes reach every value so a misplaced slice or patch shows.
    async fn dict_with_patched_multi_chunk_values<T: NativePType + From<u32>>() -> VortexResult<()>
    {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 4;
        let values_len = 2500u32;
        let dict_values: Vec<T> = (0..values_len)
            .map(|i| <T as From<u32>>::from(if i % 300 == 0 { 100_000 } else { i % 16 }))
            .collect();
        let codes: Vec<u16> = (0..5000u32)
            .map(|i| ((i * 7) % values_len) as u16)
            .collect();
        let expected: Vec<T> = codes.iter().map(|&c| dict_values[c as usize]).collect();

        let values_prim = PrimitiveArray::new(Buffer::from(dict_values), NonNullable);
        let values_bp = BitPacked::encode(&values_prim.into_array(), bit_width, &mut ctx)?;
        assert!(values_bp.patches().is_some(), "expected patches on values");
        let codes_prim = PrimitiveArray::new(Buffer::from(codes), NonNullable);
        let dict =
            DictArray::try_new(codes_prim.into_array(), values_bp.into_array())?.into_array();
        assert!(matches!(
            DispatchPlan::new(&dict, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let canonical = try_gpu_dispatch(&dict, &mut cuda_ctx).await?;
        let result = CanonicalCudaExt::into_host(canonical, cuda_ctx.execution_ctx())
            .await?
            .into_array();
        let expected = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_dict_with_patched_multi_chunk_values_u32() -> VortexResult<()> {
        dict_with_patched_multi_chunk_values::<u32>().await
    }

    #[crate::test]
    async fn test_dict_with_patched_multi_chunk_values_u64() -> VortexResult<()> {
        dict_with_patched_multi_chunk_values::<u64>().await
    }

    /// Patches placed exactly at FastLanes chunk boundaries (1024-element chunks).
    #[crate::test]
    async fn test_bitpacked_patches_at_chunk_boundaries() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 4096usize;
        let bit_width: u8 = 4;
        let max_val = (1u32 << bit_width) - 1;
        let mut values: Vec<u32> = (0..len).map(|i| (i as u32) % (max_val + 1)).collect();
        // Place patches at FL chunk boundaries (1024 elements per chunk).
        values[1023] = 1000; // end of chunk 0
        values[1024] = 2000; // start of chunk 1
        values[2047] = 3000; // end of chunk 1
        values[2048] = 4000; // start of chunk 2

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&bp.into_array(), &mut cuda_ctx).await?;
        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, values);
        Ok(())
    }

    /// Large array (100k elements) spanning many blocks with sparse patches.
    #[crate::test]
    async fn test_bitpacked_large_array_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 100_000usize;
        let bit_width: u8 = 6;
        let max_val = (1u32 << bit_width) - 1;
        let values: Vec<u32> = (0..len)
            .map(|i| {
                if i % 500 == 0 {
                    1000
                } else {
                    (i as u32) % (max_val + 1)
                }
            })
            .collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&bp.into_array(), &mut cuda_ctx).await?;
        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, values);
        Ok(())
    }

    /// Nullable BitPacked with patches — validity must survive through fused
    /// dispatch alongside patch application.
    #[crate::test]
    async fn test_nullable_bitpacked_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;

        let len = 3000usize;
        let bit_width: u8 = 4;
        let max_val = (1u32 << bit_width) - 1;

        // Every 7th element is null; every 100th (non-null) element is a patch.
        let values: Vec<Option<u32>> = (0..len)
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else if i % 100 == 0 {
                    Some(1000u32) // exceeds max_val=15, becomes a patch
                } else {
                    Some((i as u32) % (max_val + 1))
                }
            })
            .collect();

        let prim = PrimitiveArray::from_option_iter(values.iter().copied());

        let bp = BitPacked::encode(&prim.clone().into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let gpu = try_gpu_dispatch(&bp.into_array(), &mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(prim, gpu, &mut ctx);
        Ok(())
    }

    /// Extreme case: ALL values are patches (bit_width=1, every value > 1).
    #[crate::test]
    async fn test_bitpacked_all_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let bit_width: u8 = 1;
        let len = 2000usize;
        // All values >= 2, so every single element exceeds max storable (1) and
        // becomes a patch.
        let values: Vec<u32> = (0..len).map(|i| (i as u32) + 2).collect();

        let prim = PrimitiveArray::new(Buffer::from(values.clone()), NonNullable);
        let bp = BitPacked::encode(&prim.into_array(), bit_width, &mut ctx)?;
        assert!(bp.patches().is_some(), "expected patches");

        let mut cuda_ctx = CudaSession::create_execution_ctx(&cuda_session())?;
        let plan = dispatch_plan(&bp.into_array(), &mut cuda_ctx).await?;
        let actual =
            run_dynamic_dispatch_plan(&cuda_ctx, len, &plan.dispatch_plan, plan.shared_mem_bytes)?;
        assert_eq!(actual, values);
        Ok(())
    }

    #[crate::test]
    async fn test_fused_dict_sliced_bitpacked_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..1_400u32).map(|i| i % 13)).into_array();
        let sliced = BitPacked::encode(&values, 4, &mut ctx)?
            .into_array()
            .slice(600..1_300)?;
        let codes = PrimitiveArray::from_iter(0..700u32).into_array();
        let dict = DictArray::try_new(codes, sliced)?.into_array();

        let actual = decode_fused(&dict).await?;
        assert_arrays_eq!(actual, dict, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_fused_dict_sliced_bitpacked_values_with_patches() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut raw: Vec<u32> = (0..1_400u32).map(|i| i % 13).collect();
        raw[700] = 100_000;
        raw[1_100] = 100_001;
        let bp = BitPacked::encode(&PrimitiveArray::from_iter(raw).into_array(), 4, &mut ctx)?;
        assert!(bp.patches().is_some());
        let sliced = bp.into_array().slice(600..1_300)?;
        let codes = PrimitiveArray::from_iter(0..700u32).into_array();
        let dict = DictArray::try_new(codes, sliced)?.into_array();

        let actual = decode_fused(&dict).await?;
        assert_arrays_eq!(actual, dict, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_fused_dict_sliced_bitpacked_values_with_for() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter((0..1_400u32).map(|i| i % 13)).into_array();
        let sliced = BitPacked::encode(&values, 4, &mut ctx)?
            .into_array()
            .slice(600..1_300)?;
        let for_values = FoR::try_new(sliced, 100u32.into())?.into_array();
        let codes = PrimitiveArray::from_iter(0..700u32).into_array();
        let dict = DictArray::try_new(codes, for_values)?.into_array();

        let actual = decode_fused(&dict).await?;
        assert_arrays_eq!(actual, dict, &mut ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_fused_runend_sliced_bitpacked_inputs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let ends = PrimitiveArray::from_iter(1..=1_164u16).into_array();
        let ends_sliced = BitPacked::encode(&ends, 11, &mut ctx)?
            .into_array()
            .slice(700..1_100)?;

        let mut raw_values: Vec<u32> = (0..714u32).map(|i| i % 13).collect();
        raw_values[300] = 100_000;
        raw_values[500] = 100_001;
        let values_bp = BitPacked::encode(
            &PrimitiveArray::from_iter(raw_values).into_array(),
            4,
            &mut ctx,
        )?;
        assert!(values_bp.patches().is_some());
        let values_sliced = values_bp.into_array().slice(250..650)?;

        let re = RunEnd::new(ends_sliced, values_sliced, &mut ctx).into_array();
        let actual = decode_fused(&re).await?;
        assert_arrays_eq!(actual, re, &mut ctx);
        Ok(())
    }
}
