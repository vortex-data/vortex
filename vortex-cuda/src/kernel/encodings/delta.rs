// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA executor for FastLanes delta.
//!
//! Delta stores its values in the FastLanes transposed layout: a 1024-element chunk is
//! `LANES` independent columns, each carrying its own running total seeded from that lane's
//! base. A chunk therefore decodes as `LANES` independent scans, not one scan of 1024
//! elements, so the whole array is data-parallel across both chunks and lanes.
//!
//! This mirrors the CPU decoder in `vortex-fastlanes`: `undelta` into the transposed layout,
//! then untranspose into natural order, then apply the array's logical slice.

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::primitive::PrimitiveDataParts;
use vortex::array::buffer::BufferHandle;
use vortex::array::match_each_unsigned_integer_ptype;
use vortex::dtype::NativePType;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArray;
use vortex::encodings::fastlanes::DeltaArrayExt;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_ensure_eq;
use vortex::error::vortex_err;
use vortex_cuda_driver::LaunchConfig;
use vortex_cuda_driver::PushKernelArg;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::executor::CudaArrayExt;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;
use crate::executor::execute_validity_cuda;
use crate::kernel::checked_grid_dim_x;

/// Elements per FastLanes chunk. Must match `FL_CHUNK` in `kernels/src/fastlanes_common.cuh`.
const FL_CHUNK: usize = 1024;
/// Threads per block: covers the widest lane count (128, for 8-bit values) in a single pass.
const BLOCK_THREADS: u32 = 128;

/// CUDA decoder for FastLanes delta.
#[derive(Debug)]
pub(crate) struct DeltaExecutor;

#[async_trait]
impl CudaExecute for DeltaExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let delta = array
            .try_downcast::<Delta>()
            .map_err(|_| vortex_err!("Expected DeltaArray"))?;
        decode_delta(delta, ctx).await
    }
}

#[instrument(skip_all)]
async fn decode_delta(array: DeltaArray, ctx: &mut CudaExecutionCtx) -> VortexResult<Canonical> {
    let dtype = array.dtype().clone();
    let len = array.len();
    if len == 0 {
        return Ok(Canonical::empty(&dtype));
    }

    // The vtable already narrows validity to the logical slice.
    let validity = execute_validity_cuda(array.validity()?, len, ctx).await?;

    let deltas = array
        .deltas()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();
    let bases = array
        .bases()
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_primitive();

    // Signed values decode through their unsigned counterpart: the kernel's wrapping add
    // inverts the wrapping subtract applied at compress time regardless of signedness. The
    // buffer is untyped, so only the kernel and the device view need the unsigned type.
    let ptype = deltas.ptype();
    let deltas_len = deltas.len();
    let offset = array.offset();
    vortex_ensure_eq!(
        deltas_len % FL_CHUNK,
        0,
        "Delta deltas child must be padded to a multiple of {FL_CHUNK}, got {deltas_len}"
    );
    vortex_ensure!(
        offset + len <= deltas_len,
        "Delta slice {offset}..{} exceeds its {deltas_len} decoded values",
        offset + len
    );
    let num_chunks = deltas_len / FL_CHUNK;
    let lanes = FL_CHUNK / (ptype.byte_width() * 8);
    let required_bases = num_chunks * lanes;
    vortex_ensure!(
        bases.len() >= required_bases,
        "Delta needs {required_bases} bases for {num_chunks} chunks, got {}",
        bases.len()
    );

    let PrimitiveDataParts {
        buffer: deltas_buffer,
        ..
    } = deltas.into_data_parts();
    let PrimitiveDataParts {
        buffer: bases_buffer,
        ..
    } = bases.into_data_parts();
    let deltas_device = ctx.ensure_on_device(deltas_buffer)?;
    let bases_device = ctx.ensure_on_device(bases_buffer)?;

    let num_chunks_u64 = num_chunks as u64;
    let config = LaunchConfig {
        grid_dim: (checked_grid_dim_x(num_chunks)?, 1, 1),
        block_dim: (BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };

    let decoded: BufferHandle = match_each_unsigned_integer_ptype!(ptype.to_unsigned(), |U| {
        let deltas_view = deltas_device.cuda_view::<U>()?;
        let bases_view = bases_device.cuda_view::<U>()?;
        let mut output = ctx.device_alloc::<U>(deltas_len)?;
        let function = ctx.load_function("delta", &[U::PTYPE])?;
        ctx.launch_kernel_config(&function, config, deltas_len, |args| {
            args.arg(&deltas_view)
                .arg(&bases_view)
                .arg(&mut output)
                .arg(&num_chunks_u64);
        })?;
        BufferHandle::new_device(Arc::new(CudaDeviceBuffer::new(output)?))
    });

    // Chunks are decoded whole; the logical slice is applied to the result.
    let width = ptype.byte_width();
    let sliced = decoded.slice(offset * width..(offset + len) * width);

    Ok(Canonical::Primitive(PrimitiveArray::from_buffer_handle(
        sliced, ptype, validity,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::DictArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::optimizer::ArrayOptimizer;
    use vortex::array::validity::Validity;
    use vortex::buffer::Buffer;
    use vortex::encodings::alp::ALP;
    use vortex::encodings::alp::Exponents;
    use vortex::encodings::fastlanes;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::FoR;
    use vortex::encodings::fastlanes::FoRArrayExt;
    use vortex::encodings::fastlanes::FoRArraySlotsExt;
    use vortex::encodings::fastlanes::FoRReferences;
    use vortex::encodings::runend::RunEnd;
    use vortex::error::VortexExpect;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::CudaDispatchMode;
    use crate::dynamic_dispatch::DispatchPlan;
    use crate::session::CudaSession;

    // The fastlanes rules reduce a slice of a Delta array to a Delta array.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        fastlanes::initialize(&session);
        session
    });

    /// Decodes on the GPU via both standalone and dynamic dispatch and compares against `expected`.
    async fn assert_gpu_matches_expected(
        delta: DeltaArray,
        expected: ArrayRef,
    ) -> VortexResult<()> {
        let array = delta.into_array();
        for mode in [
            CudaDispatchMode::StandaloneOnly,
            CudaDispatchMode::DynDispatchOnly,
        ] {
            let mut ctx = SESSION.create_execution_ctx();
            let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
                .vortex_expect("failed to create execution context")
                .with_dispatch_mode(mode);

            let gpu = array
                .clone()
                .execute_cuda(&mut cuda_ctx)
                .await
                .vortex_expect("GPU decompression failed")
                .into_host(cuda_ctx.execution_ctx())
                .await?
                .into_array();

            assert_arrays_eq!(gpu, expected, &mut ctx);
        }
        Ok(())
    }

    async fn assert_dyn_dispatch_matches(array: ArrayRef, expected: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context")
            .with_dispatch_mode(CudaDispatchMode::DynDispatchOnly);

        let gpu = array
            .execute_cuda(&mut cuda_ctx)
            .await?
            .into_host(cuda_ctx.execution_ctx())
            .await?
            .into_array();

        assert_arrays_eq!(gpu, expected, &mut ctx);
        Ok(())
    }

    /// Every element width is worth covering: lane count is `1024 / bit-width`, so each width
    /// splits the 1024-element chunk differently — 128 lanes of 8 rows for `u8` through 16
    /// lanes of 64 rows for `u64` — and each has its own kernel instantiation. Every case
    /// spans several chunks.
    #[crate::test]
    async fn test_cuda_delta_u8() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(
            Buffer::from_iter((0u8..=255).cycle().take(3000)),
            Validity::NonNullable,
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_delta_u16() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(Buffer::from_iter(0u16..3000), Validity::NonNullable);

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_delta_u32() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(
            Buffer::from_iter((0u32..3000).map(|i| i * 7)),
            Validity::NonNullable,
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    #[crate::test]
    async fn test_cuda_delta_u64() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(
            Buffer::from_iter((0u64..3000).map(|i| i * 1_000_003)),
            Validity::NonNullable,
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    /// Deltas across negative values wrap at compress time, so signed input must decode
    /// through the unsigned kernel unchanged.
    #[crate::test]
    async fn test_cuda_delta_signed_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(
            Buffer::from_iter((0..3000i32).map(|i| i - 1500)),
            Validity::NonNullable,
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    /// A sliced Delta keeps whole chunks and carries a nonzero offset, which the decode
    /// applies only after the chunks are decoded.
    #[rstest]
    #[case::within_first_chunk(5, 100)]
    #[case::across_chunks(1000, 1500)]
    #[crate::test]
    async fn test_cuda_delta_sliced(#[case] start: usize, #[case] end: usize) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::new(
            Buffer::from_iter((0..3000u32).map(|i| i * 3)),
            Validity::NonNullable,
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?
            .into_array()
            .slice(start..end)?
            .optimize_ctx(&SESSION)?;
        let delta = delta
            .try_downcast::<Delta>()
            .ok()
            .vortex_expect("slice fixture must exercise the Delta GPU decoder");
        assert_gpu_matches_expected(delta, primitive.slice(start..end)?).await
    }

    /// Nulls ride alongside the values, and the validity is narrowed to the logical slice.
    #[crate::test]
    async fn test_cuda_delta_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let primitive = PrimitiveArray::from_option_iter(
            (0..3000u32).map(|value| (value % 7 != 0).then_some(value)),
        );

        let delta = Delta::try_from_primitive_array(&primitive, &mut ctx)?;
        assert_gpu_matches_expected(delta, primitive.into_array()).await
    }

    /// Delta over BitPacked deltas (including patches and sliced Delta) fuses into one launch.
    #[crate::test]
    async fn test_cuda_delta_fused_bitpacked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut values: Vec<u32> = (0..3000u32).map(|i| i * 5).collect();
        // Inject large jumps so BitPacked emits patches at 4-bit width.
        values[17] = 100_000;
        values[1500] = 500_000;
        let expected = PrimitiveArray::new(Buffer::from(values), Validity::NonNullable);

        let delta = Delta::try_from_primitive_array(&expected, &mut ctx)?;
        let bp_deltas = BitPacked::encode(delta.deltas(), 4, &mut ctx)?.into_array();
        let fused = Delta::try_new(
            delta.bases().clone(),
            bp_deltas,
            Validity::NonNullable,
            0,
            expected.len(),
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&fused, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        assert_dyn_dispatch_matches(fused.clone(), expected.clone().into_array()).await?;

        // Sliced across chunk boundaries.
        let sliced = fused.slice(900..2200)?.optimize_ctx(&SESSION)?;
        assert!(matches!(
            DispatchPlan::new(&sliced, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        assert_dyn_dispatch_matches(sliced, expected.slice(900..2200)?).await
    }

    /// Pre-delta `FoR(BitPacked)` and post-delta `FoR` / `ALP` fuse into one launch.
    #[crate::test]
    async fn test_cuda_delta_fused_pre_and_post_ops() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expected = PrimitiveArray::new(
            Buffer::from_iter((0..2500i32).map(|i| i * 3 - 500)),
            Validity::NonNullable,
        );
        let delta = Delta::try_from_primitive_array(&expected, &mut ctx)?;
        let for_deltas = FoR::encode(
            delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?,
            &mut ctx,
        )?;
        let FoRReferences::Global(reference) = for_deltas.references() else {
            vortex::error::vortex_bail!("expected global FoR reference");
        };
        let bp_encoded = BitPacked::encode(for_deltas.encoded(), 4, &mut ctx)?.into_array();
        let pre_for = FoR::try_new(bp_encoded, reference.clone())?.into_array();
        let delta_pre_for = Delta::try_new(
            delta.bases().clone(),
            pre_for,
            Validity::NonNullable,
            0,
            expected.len(),
        )?
        .into_array();

        // Post-delta ALP over i32 -> f32.
        let alp = ALP::try_new(delta_pre_for, Exponents { e: 2, f: 0 }, None)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&alp, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        let expected_alp = alp
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_dyn_dispatch_matches(alp, expected_alp).await
    }

    /// Encoded `bases` materialize as a pending subtree (`PartiallyFused`).
    #[crate::test]
    async fn test_cuda_delta_fused_encoded_bases() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expected = PrimitiveArray::new(
            Buffer::from_iter((0..3000u32).map(|i| i * 3)),
            Validity::NonNullable,
        );
        let delta = Delta::try_from_primitive_array(&expected, &mut ctx)?;
        let bp_bases = BitPacked::encode(delta.bases(), 14, &mut ctx)?.into_array();
        let bp_deltas = BitPacked::encode(delta.deltas(), 4, &mut ctx)?.into_array();
        let array = Delta::try_new(
            bp_bases,
            bp_deltas,
            Validity::NonNullable,
            0,
            expected.len(),
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&array, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::PartiallyFused { .. }
        ));
        assert_dyn_dispatch_matches(array, expected.into_array()).await
    }

    /// `Delta` inside an input stage (`RunEnd::ends`, `Dict::values`) fuses into one launch
    /// by borrowing the output stage's scratch tile.
    #[crate::test]
    async fn test_cuda_delta_fused_in_input_stages() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // RunEnd with Delta(BitPacked) monotonic ends.
        let ends = PrimitiveArray::from_iter((1..=120u32).map(|i| i * 25));
        let ends_delta = Delta::try_from_primitive_array(&ends, &mut ctx)?;
        let ends_bp = BitPacked::encode(ends_delta.deltas(), 8, &mut ctx)?.into_array();
        let ends_fused = Delta::try_new(
            ends_delta.bases().clone(),
            ends_bp,
            Validity::NonNullable,
            0,
            ends.len(),
        )?
        .into_array();
        let re_values = PrimitiveArray::from_iter(0..120u32).into_array();
        let re = RunEnd::new(ends_fused, re_values, &mut ctx).into_array();
        assert!(matches!(
            DispatchPlan::new(&re, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        let re_expected = re.clone().execute::<PrimitiveArray>(&mut ctx)?.into_array();
        assert_dyn_dispatch_matches(re, re_expected).await?;

        // Dict with Delta(BitPacked) sorted values and BitPacked codes.
        let dict_vals = PrimitiveArray::from_iter((0..128u32).map(|i| i * 10 + 7));
        let vals_delta = Delta::try_from_primitive_array(&dict_vals, &mut ctx)?;
        let vals_bp = BitPacked::encode(vals_delta.deltas(), 8, &mut ctx)?.into_array();
        let vals_fused = Delta::try_new(
            vals_delta.bases().clone(),
            vals_bp,
            Validity::NonNullable,
            0,
            dict_vals.len(),
        )?
        .into_array();
        let codes = PrimitiveArray::from_iter((0..3000u32).map(|i| i % 128)).into_array();
        let bp_codes = BitPacked::encode(&codes, 7, &mut ctx)?.into_array();
        let dict = DictArray::try_new(bp_codes, vals_fused)?.into_array();
        assert!(matches!(
            DispatchPlan::new(&dict, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        let dict_expected = dict
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        assert_dyn_dispatch_matches(dict, dict_expected).await
    }

    /// Multi-stage output `Delta` whose deltas are `Dict`-encoded (exercises resident-grid looping).
    #[crate::test]
    async fn test_cuda_delta_fused_dict_deltas() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expected = PrimitiveArray::new(
            Buffer::from_iter((0..3072u32).map(|i| i * 3)),
            Validity::NonNullable,
        );
        let delta = Delta::try_from_primitive_array(&expected, &mut ctx)?;
        let deltas_prim = delta.deltas().clone().execute::<PrimitiveArray>(&mut ctx)?;
        // Build a small dict of delta values (all values in 0..1024 fit easily in 64 entries).
        let dict_vals = PrimitiveArray::from_iter(0..256u32).into_array();
        let codes =
            PrimitiveArray::from_iter(deltas_prim.as_slice::<u32>().iter().copied()).into_array();
        let bp_codes = BitPacked::encode(&codes, 8, &mut ctx)?.into_array();
        let dict_deltas = DictArray::try_new(bp_codes, dict_vals)?.into_array();
        let array = Delta::try_new(
            delta.bases().clone(),
            dict_deltas,
            Validity::NonNullable,
            0,
            expected.len(),
        )?
        .into_array();
        assert!(matches!(
            DispatchPlan::new(&array, CudaDispatchMode::DynDispatchOnly)?,
            DispatchPlan::Fused(_)
        ));
        assert_dyn_dispatch_matches(array, expected.into_array()).await
    }
}
