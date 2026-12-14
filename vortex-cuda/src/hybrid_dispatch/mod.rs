// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Hybrid dispatch: routes arrays to standalone kernels or fused dynamic-dispatch plans.
//!
//! When an array is executed on the GPU, we fuse as much of its encoding
//! tree as possible into a single decode kernel via [`DispatchPlan`].
//! Unfusable subtrees are identified automatically by [`DispatchPlan::new`],
//! executed by their own kernels, and their outputs fed back into the fused
//! plan as `LOAD` sources via `FusedPlan::materialize_with_subtrees`.
//!
//! ```text
//!   Dict                       <-- fusable
//!   ├── codes: FoR(BP)         <-- fusable
//!   └── values: Zstd(FoR(BP)) <-- Zstd is NOT fusable (unfusable node)
//!                 └── FoR(BP)  <-- fusable (fuses inside the subtree)
//! ```
//!
//! Strategies tried in order:
//!
//! 1. Standalone — a registered kernel covers the entire tree in a single
//!    launch without recursing into child encodings. Preferred when applicable
//!    because the kernel is hand-tuned for that exact scenario. Detected by
//!    `has_standalone_kernel`.
//!
//! 2. Fully fused — no unfusable nodes, entire tree compiles into one
//!    [`DispatchPlan`] → `MaterializedPlan` → kernel launch.
//!
//! 3. Partial fusion — `pending_subtrees` from the `PartiallyFused`
//!    variant are executed first (sequentially, same stream), their device buffers
//!    become `LOAD` ops in a fused plan via `FusedPlan::materialize_with_subtrees`.
//!    Each subtree re-enters [`try_gpu_dispatch`] and may itself fuse.
//!    When a subtree's ptype differs from the output ptype (e.g. `u8` dict
//!    codes in a `u32` Dict), widening from the subtree's native width to `T`
//!    happens in-kernel via `load_element<T>()` in the LOAD source op — no
//!    separate widen pass is needed.
//!
//! 4. Fallback — root is not fusable. Delegate to its registered
//!    `CudaExecute` kernel; its children re-enter [`try_gpu_dispatch`].
//!
//! All four compose recursively.
//!
//! ZonedReader prunes whole chunks before planning. Within a chunk, a root filter can
//! compact the final decode stores directly into the selected rows. The packed-mask
//! count and scan passes read only the mask, not a full-sized decoded intermediate.
//! Canonical inputs and unsupported plans retain the standalone filter in Auto mode.

use tracing::trace;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::Filter;
use vortex::error::VortexResult;
use vortex::error::vortex_err;

use crate::dynamic_dispatch::plan_builder::DispatchPlan;
use crate::executor::CudaArrayExt;
use crate::executor::CudaDispatchMode;
use crate::executor::CudaExecutionCtx;

/// Try to execute `array` on the GPU, attempting four strategies in order:
///
/// 1. Standalone — a registered kernel covers the entire tree without
///    recursing into child encodings (e.g. FFOR, ALP(Primitive)).
/// 2. Fully fused — [`DispatchPlan::new`] + `FusedPlan::materialize`.
/// 3. Partially fused — pending subtrees executed first, then
///    `FusedPlan::materialize_with_subtrees`.
/// 4. Fallback — root encoding's `CudaExecute` kernel; children
///    re-enter this function recursively.
///
/// Returns `Ok(Canonical)` on success. Returns `Err` when the array
/// cannot be handled (non-primitive output dtype, no registered kernel).
pub async fn try_gpu_dispatch(
    array: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    try_gpu_dispatch_optimized(array, array, ctx).await
}

/// The array optimizer may turn Filter(FoR(BP)) into FoR(Filter(BP)), or push a
/// filter into dictionary codes. Prefer the original tree when it removes that
/// materialization boundary. Keep reductions to slices and other complete plans.
fn plan_for_execution(
    original: &ArrayRef,
    optimized: &ArrayRef,
    mode: CudaDispatchMode,
) -> VortexResult<DispatchPlan> {
    let plan = DispatchPlan::new(optimized, mode)?;
    if let DispatchPlan::PartiallyFused {
        pending_subtrees, ..
    } = &plan
        && original.is::<Filter>()
        && !optimized.is::<Filter>()
        && pending_subtrees.iter().any(|child| child.is::<Filter>())
        && let DispatchPlan::Fused(fused) = DispatchPlan::new(original, mode)?
    {
        return Ok(DispatchPlan::Fused(fused));
    }
    Ok(plan)
}

#[allow(clippy::cognitive_complexity)]
pub(crate) async fn try_gpu_dispatch_optimized(
    original: &ArrayRef,
    array: &ArrayRef,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<Canonical> {
    trace!(encoding = %array.encoding_id(), dtype = ?array.dtype(), len = array.len(), "try GPU dispatch");

    // Short-circuit: standalone-only skips the plan builder entirely.
    if ctx.dispatch_mode() == CudaDispatchMode::StandaloneOnly {
        trace!(encoding = %array.encoding_id(), "standalone-only dispatch");
        return ctx
            .cuda_session()
            .kernel(&array.encoding_id())
            .ok_or_else(|| vortex_err!("No CUDA kernel for encoding {:?}", array.encoding_id()))?
            .execute(array.clone(), ctx)
            .await;
    }

    match plan_for_execution(original, array, ctx.dispatch_mode())? {
        DispatchPlan::Standalone => {
            trace!(encoding = %array.encoding_id(), "standalone dispatch");
            ctx.cuda_session()
                .kernel(&array.encoding_id())
                .ok_or_else(|| {
                    vortex_err!("No CUDA kernel for encoding {:?}", array.encoding_id())
                })?
                .execute(array.clone(), ctx)
                .await
        }
        DispatchPlan::Fused(plan) => {
            let materialized = plan.materialize(ctx).await?;
            let num_stages = materialized.dispatch_plan.num_stages();
            trace!(encoding = %array.encoding_id(), num_stages, "fully-fused dispatch");
            materialized.execute(array.len(), ctx)
        }
        DispatchPlan::PartiallyFused {
            plan,
            pending_subtrees,
        } => {
            let mut subtree_buffers = Vec::with_capacity(pending_subtrees.len());

            // TODO(0ax1): execute subtrees concurrently using separate CUDA streams.
            for subtree in &pending_subtrees {
                let canonical = subtree.clone().execute_cuda(ctx).await?;
                let buffer = canonical.into_primitive().into_data_parts().buffer;
                subtree_buffers.push(buffer);
            }

            let num_subtrees = subtree_buffers.len();
            let materialized = plan.materialize_with_subtrees(subtree_buffers, ctx).await?;
            let num_stages = materialized.dispatch_plan.num_stages();
            trace!(encoding = %array.encoding_id(), num_stages, num_subtrees, "partially-fused dispatch");
            materialized.execute(array.len(), ctx)
        }
        DispatchPlan::Unfused => {
            // In dyn-dispatch-only mode, don't fall back to standalone kernels.
            if ctx.dispatch_mode() == CudaDispatchMode::DynDispatchOnly {
                return Err(vortex_err!(
                    "Array with encoding {:?} is not dyn-dispatch-compatible",
                    array.encoding_id()
                ));
            }

            // Unfused kernel dispatch fallback.
            ctx.cuda_session()
                .kernel(&array.encoding_id())
                .ok_or_else(|| {
                    vortex_err!("No CUDA kernel for encoding {:?}", array.encoding_id())
                })?
                .execute(array.clone(), ctx)
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::arrays::ExtensionArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::extension::ExtensionArrayExt;
    use vortex::array::assert_arrays_eq;
    use vortex::array::optimizer::ArrayOptimizer;
    use vortex::array::patches::Patches;
    use vortex::array::validity::Validity::NonNullable;
    use vortex::buffer::Buffer;
    use vortex::dtype::NativePType;
    use vortex::dtype::Nullability;
    use vortex::encodings::alp::ALP;
    use vortex::encodings::alp::Exponents;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::FoR;
    use vortex::error::VortexExpect;
    use vortex::error::VortexResult;
    use vortex::extension::datetime::Date;
    use vortex::extension::datetime::TimeUnit;
    use vortex::extension::datetime::Timestamp;
    use vortex::mask::Mask;
    use vortex::scalar::Scalar;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;

    use super::DispatchPlan;
    use super::plan_for_execution;
    use super::try_gpu_dispatch;
    use crate::CanonicalCudaExt;
    use crate::executor::CudaArrayExt;
    use crate::session::CudaSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn for_bp<T: NativePType + Into<Scalar>>(values: Vec<T>, reference: T) -> ArrayRef {
        let mut ctx = SESSION.create_execution_ctx();
        let bp = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(values), NonNullable).into_array(),
            7,
            &mut ctx,
        )
        .vortex_expect("bp");
        FoR::try_new(bp.into_array(), reference.into())
            .vortex_expect("for")
            .into_array()
    }

    /// ALP(FoR(BP)) f32 — fully fused, output is f32 but kernel runs as u32.
    /// Exercises the unsigned type reinterpretation in CudaDispatchPlan::execute.
    #[crate::test]
    async fn test_fused_f32() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut ctx =
            CudaSession::create_execution_ctx(&crate::cuda_session()).vortex_expect("ctx");
        let encoded: Vec<i32> = (0i32..2048).map(|i| i % 500).collect();
        let bp = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(encoded), NonNullable).into_array(),
            9,
            &mut cpu_ctx,
        )
        .vortex_expect("bp");
        let alp = ALP::try_new(
            FoR::try_new(bp.into_array(), 0i32.into())
                .vortex_expect("for")
                .into_array(),
            Exponents { e: 0, f: 2 },
            None,
        )?;

        let gpu = alp
            .clone()
            .into_array()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(alp, gpu, &mut cpu_ctx);
        Ok(())
    }

    #[crate::test]
    async fn test_alp_patches_without_chunk_offsets_fall_back_to_cpu() -> VortexResult<()> {
        let mut ctx = CudaSession::create_execution_ctx(&crate::cuda_session())?;
        let encoded = PrimitiveArray::from_iter((0i32..2048).map(|i| i % 500)).into_array();
        let patches = Patches::new(
            encoded.len(),
            0,
            PrimitiveArray::from_iter([0u32, 1024]).into_array(),
            PrimitiveArray::from_iter([99.9f32, 88.8]).into_array(),
            None,
            ctx.execution_ctx(),
        )?;
        let array = ALP::try_new(encoded, Exponents { e: 0, f: 2 }, Some(patches))?.into_array();

        let error = try_gpu_dispatch(&array, &mut ctx)
            .await
            .expect_err("GPU patch materialization requires chunk offsets");
        assert!(
            error
                .to_string()
                .contains("cannot load CUDA patches without chunk_offsets"),
            "{error}"
        );

        let actual = array.execute_cuda(&mut ctx).await?.into_array();
        assert!(actual.is_host(), "expected CPU fallback");
        let expected = PrimitiveArray::from_iter((0u16..2048).map(|i| match i {
            0 => 99.9,
            1024 => 88.8,
            _ => f32::from(i % 500) * 100.0,
        }));
        assert_arrays_eq!(actual, expected, ctx.execution_ctx());
        Ok(())
    }

    /// Dict(values=ZstdBuffers(FoR(BP)), codes=FoR(BP)) — ZstdBuffers is
    /// executed separately, then Dict+FoR+BP fuses with its output as a LOAD.
    /// 3 launches: nvcomp + fused FoR+BP + fused LOAD+FoR+BP+DICT.
    #[crate::test]
    async fn test_partial_fusion() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        use vortex::array::arrays::DictArray;
        use vortex::array::session::ArraySessionExt;
        use vortex::encodings::fastlanes;
        use vortex::encodings::zstd::ZstdBuffers;

        let session = crate::cuda_session();
        fastlanes::initialize(&session);
        session.arrays().register(ZstdBuffers);
        let mut ctx = CudaSession::create_execution_ctx(&session).vortex_expect("ctx");

        let num_values: u32 = 64;
        let len: u32 = 2048;

        // values = ZstdBuffers(FoR(BitPacked))
        let vals = PrimitiveArray::new(
            Buffer::from((0..num_values).collect::<Vec<_>>()),
            NonNullable,
        )
        .into_array();
        let vals = FoR::try_new(
            BitPacked::encode(&vals, 6, &mut cpu_ctx)
                .vortex_expect("bp")
                .into_array(),
            0u32.into(),
        )
        .vortex_expect("for");
        let vals = ZstdBuffers::compress(&vals.into_array(), 3, &session).vortex_expect("zstd");

        // codes = FoR(BitPacked)
        let codes = PrimitiveArray::new(
            Buffer::from((0..len).map(|i| i % num_values).collect::<Vec<_>>()),
            NonNullable,
        )
        .into_array();
        let codes = FoR::try_new(
            BitPacked::encode(&codes, 6, &mut cpu_ctx)
                .vortex_expect("bp")
                .into_array(),
            0u32.into(),
        )
        .vortex_expect("for");

        let dict = DictArray::try_new(codes.into_array(), vals.into_array()).vortex_expect("dict");

        let cpu = PrimitiveArray::new(
            Buffer::from((0..len).map(|i| i % num_values).collect::<Vec<_>>()),
            NonNullable,
        )
        .into_array();
        let gpu = dict
            .into_array()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(gpu, cpu, &mut cpu_ctx);
        Ok(())
    }

    /// Filter(FoR(BP), mask) — compact the selected rows as FoR+BP decodes.
    #[crate::test]
    async fn test_filter_fused_child() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut ctx =
            CudaSession::create_execution_ctx(&crate::cuda_session()).vortex_expect("ctx");

        let len = 2048u32;
        let data: Vec<u32> = (0..len).map(|i| i % 128).collect();
        let bp = BitPacked::encode(
            &PrimitiveArray::new(Buffer::from(data.clone()), NonNullable).into_array(),
            7,
            &mut cpu_ctx,
        )
        .vortex_expect("bp");
        let for_arr = FoR::try_new(bp.into_array(), 100u32.into()).vortex_expect("for");

        // Keep every other element.
        let mask = Mask::from_iter((0..len as usize).map(|i| i % 2 == 0));
        let filtered = for_arr.into_array().filter(mask)?;
        let optimized = filtered.optimize_ctx(ctx.execution_ctx())?;
        assert!(matches!(
            plan_for_execution(&filtered, &optimized, ctx.dispatch_mode())?,
            DispatchPlan::Fused(_)
        ));

        let expected: Vec<u32> = data.iter().step_by(2).map(|v| v + 100).collect();
        let cpu = PrimitiveArray::new(Buffer::from(expected), NonNullable).into_array();
        let gpu = filtered
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(gpu, cpu, &mut cpu_ctx);
        Ok(())
    }

    /// Ext(FoR(BitPacked)) — extension-typed columns must decode their
    /// compressed storage on the GPU instead of being treated as already
    /// canonical (#8143).
    #[rstest]
    #[case::date(ExtensionArray::new(
        Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
        for_bp((0..2048i32).map(|i| i % 128).collect(), 10_000i32),
    ))]
    #[case::timestamp(ExtensionArray::new(
        Timestamp::new(TimeUnit::Microseconds, Nullability::NonNullable).erased(),
        for_bp((0..2048i64).map(|i| i % 128).collect(), 1_000_000i64),
    ))]
    #[crate::test]
    async fn test_ext_storage_gpu_decode(#[case] ext: ExtensionArray) -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut ctx =
            CudaSession::create_execution_ctx(&crate::cuda_session()).vortex_expect("ctx");

        let expected =
            ExtensionArray::new(ext.ext_dtype().clone(), ext.storage_array().clone()).into_array();

        let actual = ext.into_array().execute_cuda(&mut ctx).await?;
        let storage = actual.as_extension().storage_array();
        assert!(
            storage.is_canonical(),
            "storage still encoded as {}",
            storage.encoding_id()
        );
        assert!(!storage.is_host(), "storage was not decoded on the device");

        let actual = actual.into_host(ctx.execution_ctx()).await?.into_array();
        assert_arrays_eq!(actual, expected, &mut cpu_ctx);
        Ok(())
    }

    /// Extension over already-canonical storage executes unchanged.
    #[crate::test]
    async fn test_ext_canonical_storage() -> VortexResult<()> {
        let mut cpu_ctx = SESSION.create_execution_ctx();
        let mut ctx =
            CudaSession::create_execution_ctx(&crate::cuda_session()).vortex_expect("ctx");

        let ext = ExtensionArray::new(
            Date::new(TimeUnit::Days, Nullability::NonNullable).erased(),
            PrimitiveArray::new(Buffer::from((0..128i32).collect::<Vec<_>>()), NonNullable)
                .into_array(),
        );

        let actual = ext
            .clone()
            .into_array()
            .execute_cuda(&mut ctx)
            .await?
            .into_host(ctx.execution_ctx())
            .await?
            .into_array();
        assert_arrays_eq!(ext.into_array(), actual, &mut cpu_ctx);
        Ok(())
    }
}
