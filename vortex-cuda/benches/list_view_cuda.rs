// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for Arrow Device export of Vortex list-view arrays.

#![expect(clippy::cast_possible_truncation)]

mod bench_config;
mod operation_timing;
mod timed_launch_strategy;

use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use futures::executor::block_on;
use mimalloc::MiMalloc;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::ListViewArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::dtype::PType;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex_array::test_harness::mark_optimized;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::arrow::ArrowDeviceArray;
use vortex_cuda::arrow::DeviceArrayExt;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

use crate::operation_timing::Clock;
use crate::operation_timing::OperationTimer;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const LIST_VIEW_CONTIGUOUS_BENCH_SIZES: &[(usize, &str)] = &[(10_000_000, "10M")];
const LIST_VIEW_REBUILD_BENCH_SIZES: &[(usize, &str)] = &[(10_000_000, "10M")];

async fn primitive_i32_on_device(
    values: impl IntoIterator<Item = i32>,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let primitive = PrimitiveArray::from_iter(values);
    let handle = ctx.ensure_on_device(primitive.buffer_handle().clone())?;
    Ok(PrimitiveArray::from_buffer_handle(handle, PType::I32, Validity::NonNullable).into_array())
}

async fn contiguous_list_view(len: usize, ctx: &mut CudaExecutionCtx) -> VortexResult<ArrayRef> {
    let elements = primitive_i32_on_device((0..len).map(|value| value as i32), ctx).await?;
    let offsets = primitive_i32_on_device((0..len).map(|value| value as i32), ctx).await?;
    let sizes = primitive_i32_on_device(std::iter::repeat_n(1i32, len), ctx).await?;

    Ok(ListViewArray::new(
        elements,
        offsets,
        sizes,
        Validity::NonNullable,
        ctx.execution_ctx(),
    )
    .into_array())
}

async fn non_contiguous_primitive_list_view(
    len: usize,
    ctx: &mut CudaExecutionCtx,
) -> VortexResult<ArrayRef> {
    let elements = primitive_i32_on_device((0..len).map(|value| value as i32), ctx).await?;
    let offsets = primitive_i32_on_device((0..len).rev().map(|value| value as i32), ctx).await?;
    let sizes = primitive_i32_on_device(std::iter::repeat_n(1i32, len), ctx).await?;

    Ok(ListViewArray::new(
        elements,
        offsets,
        sizes,
        Validity::NonNullable,
        ctx.execution_ctx(),
    )
    .into_array())
}

unsafe fn release_arrow_device_array(array: &mut ArrowDeviceArray) {
    unsafe {
        if let Some(release) = array.array.release {
            release(&raw mut array.array);
        }
    }
}

fn benchmark_list_view_export(c: &mut Criterion) {
    let clock = Clock::from_env();
    let mut group = c.benchmark_group(clock.group("cuda"));

    for &(len, len_label) in LIST_VIEW_CONTIGUOUS_BENCH_SIZES {
        // Contiguous path reads offsets/sizes and writes Arrow offsets.
        group.throughput(Throughput::Bytes((len * size_of::<i32>() * 3) as u64));
        group.bench_with_input(
            BenchmarkId::new("cuda/list_view/contiguous_offsets", len_label),
            &len,
            |b, &len| {
                b.iter_custom(|iters| {
                    let mut cuda_ctx =
                        CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                            .vortex_expect("failed to create execution context");
                    let array = block_on(contiguous_list_view(len, &mut cuda_ctx))
                        .vortex_expect("failed to create list-view fixture");
                    mark_optimized(&array, &vortex_cuda::cuda_session())
                        .vortex_expect("optimize the benchmark input");

                    let (timer, mut cuda_ctx) = OperationTimer::new(clock, cuda_ctx);
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let (duration, mut exported) = timer.measure(&mut cuda_ctx, |ctx| {
                            block_on(array.clone().export_device_array(ctx))
                                .vortex_expect("failed to export device array")
                        });
                        total += duration;
                        unsafe { release_arrow_device_array(&mut exported) };
                    }
                    total
                });
            },
        );
    }

    for &(len, len_label) in LIST_VIEW_REBUILD_BENCH_SIZES {
        // Rebuild path scans sizes into Arrow offsets, then gathers primitive child values.
        group.throughput(Throughput::Bytes((len * size_of::<i32>() * 4) as u64));
        group.bench_with_input(
            BenchmarkId::new("cuda/list_view/rebuild_primitive", len_label),
            &len,
            |b, &len| {
                b.iter_custom(|iters| {
                    let mut cuda_ctx =
                        CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                            .vortex_expect("failed to create execution context");
                    let array = block_on(non_contiguous_primitive_list_view(len, &mut cuda_ctx))
                        .vortex_expect("failed to create list-view fixture");
                    mark_optimized(&array, &vortex_cuda::cuda_session())
                        .vortex_expect("optimize the benchmark input");

                    let (timer, mut cuda_ctx) = OperationTimer::new(clock, cuda_ctx);
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let (duration, mut exported) = timer.measure(&mut cuda_ctx, |ctx| {
                            block_on(array.clone().export_device_array(ctx))
                                .vortex_expect("failed to export device array")
                        });
                        total += duration;
                        unsafe { release_arrow_device_array(&mut exported) };
                    }
                    total
                });
            },
        );
    }

    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_list_view_export
}

#[cuda_available]
criterion::criterion_main!(benches);

#[cuda_not_available]
fn main() {}
