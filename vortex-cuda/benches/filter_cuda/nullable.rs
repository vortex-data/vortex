// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Executor-level timing for a nullable Filter(FoR(BitPacked), mask).

use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use futures::executor::block_on;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::FilterArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::assert_arrays_eq;
use vortex::dtype::PType;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::FoR;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::mask::Mask;
use vortex_array::test_harness::mark_decoded;
use vortex_cuda::CanonicalCudaExt;
use vortex_cuda::CudaDispatchMode;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::dynamic_dispatch::DispatchPlan;
use vortex_cuda::executor::CudaArrayExt;

use crate::operation_timing::Clock;
use crate::operation_timing::OperationTimer;

const LEN: u32 = (1 << 20) + 3;
const BIT_WIDTH: u8 = 10;
const REFERENCE: u32 = 100_000;

async fn checked_filter(ctx: &mut CudaExecutionCtx) -> VortexResult<ArrayRef> {
    let selected = |row: u32| row % 3 != 1;
    let values = (0..LEN).map(|row| {
        let residual = (37 * row + row / 1024) % (1 << BIT_WIDTH);
        (!row.is_multiple_of(7)).then_some(REFERENCE + residual)
    });
    let residuals =
        PrimitiveArray::from_option_iter(values.clone().map(|v| v.map(|v| v - REFERENCE)));
    let packed = BitPacked::encode(&residuals.into_array(), BIT_WIDTH, ctx.execution_ctx())?;

    // Keep the child encoded but device-resident: neither it nor its parent can fall back to CPU.
    let parts = BitPacked::into_parts(packed);
    let packed = BitPacked::try_new(
        ctx.ensure_on_device(parts.packed)?,
        PType::U32,
        parts.validity,
        parts.patches,
        BIT_WIDTH,
        parts.len,
        parts.offset,
    )?;
    let child = FoR::try_new(packed.into_array(), REFERENCE.into())?.into_array();
    assert!(matches!(
        DispatchPlan::new(&child, CudaDispatchMode::DynDispatchOnly)?,
        DispatchPlan::Fused(_)
    ));

    let mask = Mask::from_iter((0..LEN).map(selected));
    let filter = FilterArray::try_new(child, mask)?.into_array();
    // execute_cuda normally pushes Filter through FoR. Preserve this exact physical baseline.
    mark_decoded(&filter);

    let expected = PrimitiveArray::from_option_iter(
        (0..LEN)
            .zip(values)
            .filter_map(|(row, value)| selected(row).then_some(value)),
    );
    let actual = filter
        .clone()
        .execute_cuda(ctx)
        .await?
        .into_host(ctx.execution_ctx())
        .await?;
    assert_arrays_eq!(actual, expected, ctx.execution_ctx());
    Ok(filter)
}

/// Measures execution of the checked filter without fixture setup or result validation.
pub(super) fn benchmark_nullable_filter(c: &mut Criterion) {
    let clock = Clock::from_env();
    let mut group = c.benchmark_group(clock.group("cuda"));
    group.throughput(Throughput::Elements(u64::from(LEN)));
    let mut fixture = None;
    group.bench_function(
        BenchmarkId::new("filter_nullable_for_bitpacked_u32/auto", LEN),
        |b| {
            let (filter, ctx, timer) = fixture.get_or_insert_with(|| {
                let mut ctx = CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                    .vortex_expect("create CUDA context")
                    .with_dispatch_mode(CudaDispatchMode::Auto);
                let filter = block_on(checked_filter(&mut ctx))
                    .vortex_expect("check nullable filter fixture");
                let (timer, ctx) = OperationTimer::new(clock, ctx);
                (filter, ctx, timer)
            });
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let input = filter.clone();
                    let (duration, _output) = timer.measure(ctx, |ctx| {
                        block_on(input.execute_cuda(ctx)).vortex_expect("execute nullable filter")
                    });
                    total += duration;
                }
                total
            });
        },
    );
    group.finish();
}
