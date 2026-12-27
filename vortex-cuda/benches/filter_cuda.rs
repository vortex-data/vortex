// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for stable filtering with a packed bitmask.
//! Raw benchmark IDs retain `/select/` for comparison with historical runs.

#![expect(clippy::cast_possible_truncation)]

mod bench_config;
#[path = "filter_cuda/nullable.rs"]
mod nullable;
mod operation_timing;
mod timed_launch_strategy;

use std::mem::size_of_val;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use mimalloc::MiMalloc;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::BitBuffer;
use vortex::dtype::i256;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cuda::CudaBufferExt;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::filter_test_harness::FilterElement;
use vortex_cuda::filter_test_harness::FilterPlan;
use vortex_cuda::filter_test_harness::FilterScratch;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::sys::CUevent_flags;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

use crate::bench_config::BENCH_SIZES;
use crate::operation_timing::Clock;
use crate::operation_timing::OperationTimer;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

// (Benchmark label, selected rows per period, period in rows).
const MASK_PATTERNS: &[(&str, usize, usize)] = &[
    ("10%", 1, 10),
    ("50%", 1, 2),
    ("90%", 1, 1), // Historical ID: the original rounded stride selected every row.
    ("90%-exact", 9, 10),
];

/// Creates input data of the given length.
fn make_input_data<T: From<u8>>(len: usize) -> Vec<T> {
    (0..len).map(|i| T::from((i % 256) as u8)).collect()
}

fn make_bitmask(len: usize, selected: usize, period: usize, offset: usize) -> (BitBuffer, usize) {
    let end = offset + len;
    let parent = BitBuffer::collect_bool(end, |i| i % period < selected);
    let mask = parent.slice(offset..end);
    let prefix_count = |n: usize| n / period * selected + (n % period).min(selected);
    let expected = prefix_count(end) - prefix_count(offset);
    assert_eq!(mask.true_count(), expected);
    if offset != 0 {
        // Ignoring the offset must change the number of selected rows.
        assert_ne!(expected, parent.count_range(0, len));
    }
    (mask, expected)
}

enum FilterTimer {
    Historical(FilterPlan),
    Operation(OperationTimer),
}

fn upload_inputs<T: DeviceRepr + Send + Sync + 'static>(
    ctx: &CudaExecutionCtx,
    values: &[T],
    mask: &BitBuffer,
) -> VortexResult<(CudaSlice<T>, BufferHandle)> {
    // A typed upload needs no zero-padding trait (not implemented by i256).
    let mut input = ctx.device_alloc(values.len())?;
    ctx.stream()
        .memcpy_htod_borrowed(values, &mut input)
        .map_err(VortexError::external)?;
    Ok((input, ctx.copy_to_device(mask.inner().as_slice())?))
}

fn check_slice<T: FilterElement + Eq + Send + Sync>(
    values: &[T],
    mask: &BitBuffer,
    (selected, period): (usize, usize),
    offset: usize,
    sentinel: T,
) -> VortexResult<()> {
    // Use a separate session so the preflight doesn't load modules in the timed fixture.
    let mut ctx = CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())?;
    let (input, bitmask) = upload_inputs(&ctx, values, mask)?;
    let plan = FilterPlan::new::<T>(values.len())?;
    let mut scratch = plan.allocate(&ctx)?;
    let mut output = ctx.device_alloc(values.len())?;
    assert!(!values.contains(&sentinel));
    let mut actual = vec![sentinel; values.len()];
    ctx.stream()
        .memcpy_htod_borrowed(&actual, &mut output)
        .map_err(VortexError::external)?;
    // SAFETY: The mask covers the entire input at its bit offset. Even an offset-zero
    // launch fits in the initialized output, and scratch belongs to this plan.
    unsafe {
        plan.enqueue(
            &mut ctx,
            input.as_view(),
            bitmask.cuda_view()?,
            mask.offset(),
            &mut output,
            &mut scratch,
        )?;
    }
    ctx.stream()
        .memcpy_dtoh(&output, actual.as_mut_slice())
        .map_err(VortexError::external)?;
    let (prefix, guard) = actual.split_at(mask.true_count());
    let expected = values
        .iter()
        .enumerate()
        .filter_map(|(i, value)| ((i + offset) % period < selected).then_some(value));
    assert!(prefix.iter().eq(expected), "slice values or order differ");
    assert!(guard.iter().all(|v| *v == sentinel), "extra rows selected");
    Ok(())
}

fn historical_filter_time(
    cuda_ctx: &mut CudaExecutionCtx,
    enqueue: impl FnOnce(&mut CudaExecutionCtx) -> VortexResult<()>,
) -> VortexResult<Duration> {
    let start_event = cuda_ctx
        .stream()
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
        .map_err(|e| vortex_err!("Failed to create start event: {:?}", e))?;
    start_event
        .record(cuda_ctx.stream())
        .map_err(|e| vortex_err!("Failed to record start event: {:?}", e))?;

    enqueue(cuda_ctx)?;

    let end_event = cuda_ctx
        .stream()
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
        .map_err(|e| vortex_err!("Failed to create end event: {:?}", e))?;

    end_event
        .record(cuda_ctx.stream())
        .map_err(|e| vortex_err!("Failed to record end event: {:?}", e))?;

    let elapsed_ms = start_event
        .elapsed_ms(&end_event)
        .map_err(|e| vortex_err!("Failed to get elapsed time: {:?}", e))?;

    Ok(Duration::from_secs_f32(elapsed_ms / 1000.0))
}

fn benchmark_filter_case<T: FilterElement + Eq + Send + Sync>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    clock: Clock,
    id: BenchmarkId,
    input_data: &[T],
    (selected, period): (usize, usize),
    mut slice: Option<(usize, T)>,
) {
    let len = input_data.len();
    let offset = slice.map_or(0, |(offset, _)| offset);
    let (mask, true_count) = make_bitmask(len, selected, period, offset);
    group.throughput(Throughput::Bytes(size_of_val(input_data) as u64));
    group.bench_function(id, |b| {
        if let Some((offset, sentinel)) = slice.take() {
            check_slice(input_data, &mask, (selected, period), offset, sentinel)
                .vortex_expect("check sliced filter");
        }
        b.iter_custom(|iters| {
            let cuda_ctx = CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                .vortex_expect("failed to create execution context");
            let new_plan = || FilterPlan::new::<T>(len).vortex_expect("create filter plan");
            let (timer, mut cuda_ctx) = if clock == Clock::Historical {
                (FilterTimer::Historical(new_plan()), cuda_ctx)
            } else {
                let (timer, ctx) = OperationTimer::new(clock, cuda_ctx);
                (FilterTimer::Operation(timer), ctx)
            };
            let mut total_time = Duration::ZERO;

            for _ in 0..iters {
                let (d_input, d_bitmask) = upload_inputs(&cuda_ctx, input_data, &mask)
                    .vortex_expect("upload filter inputs");
                let input = d_input.as_view();
                let bitmask = d_bitmask.cuda_view().vortex_expect("get bitmask view");
                let bit_offset = mask.offset();
                let allocate = |ctx: &CudaExecutionCtx, plan: &FilterPlan| {
                    let output = ctx
                        .device_alloc(true_count)
                        .vortex_expect("allocate output");
                    let scratch = plan.allocate(ctx).vortex_expect("allocate filter scratch");
                    (output, scratch)
                };
                let enqueue =
                    |ctx: &mut CudaExecutionCtx,
                     plan: &FilterPlan,
                     (output, scratch): &mut (CudaSlice<T>, FilterScratch)| {
                        // SAFETY: The plan matches the typed input, the mask covers len bits at
                        // bit_offset, and output holds its true_count. All buffers outlive timing.
                        unsafe { plan.enqueue(ctx, input, bitmask, bit_offset, output, scratch) }
                    };
                let (duration, _buffers) = match &timer {
                    FilterTimer::Historical(plan) => {
                        let mut buffers = allocate(&cuda_ctx, plan);
                        let duration = historical_filter_time(&mut cuda_ctx, |ctx| {
                            enqueue(ctx, plan, &mut buffers)
                        })
                        .vortex_expect("filter execution failed");
                        (duration, buffers)
                    }
                    FilterTimer::Operation(timer) => timer.measure(&mut cuda_ctx, |ctx| {
                        let plan = new_plan();
                        let mut buffers = allocate(ctx, &plan);
                        enqueue(ctx, &plan, &mut buffers).vortex_expect("filter execution failed");
                        buffers
                    }),
                };
                total_time += duration;
            }
            total_time
        });
    });
}

fn benchmark_filter_type<T: FilterElement + Eq + From<u8> + Send + Sync>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    clock: Clock,
    type_name: &str,
) {
    for &(len, len_label) in BENCH_SIZES {
        for &(sel_label, selected, period) in MASK_PATTERNS {
            benchmark_filter_case(
                group,
                clock,
                BenchmarkId::new(
                    format!("cuda/filter_{type_name}/select/{sel_label}"),
                    len_label,
                ),
                &make_input_data::<T>(len),
                (selected, period),
                None,
            );
        }
    }
}

fn benchmark_filter(c: &mut Criterion) {
    let clock = Clock::from_env();
    let mut group = c.benchmark_group(clock.group("cuda"));
    benchmark_filter_type::<i32>(&mut group, clock, "i32");
    benchmark_filter_type::<i64>(&mut group, clock, "i64");

    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_u8/select/alternating-offset3", 31),
        &make_input_data::<u8>(31),
        (1, 2),
        Some((3, u8::MAX)),
    );
    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_i32/select/sparse-offset7", 4097),
        &make_input_data::<i32>(4097),
        (1, 64),
        Some((7, -1)),
    );
    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_u8/select/clustered", "100M"),
        &make_input_data::<u8>(100_000_000),
        (512, 1024),
        None,
    );
    let wide_len: usize = (1 << 22) - 1;
    let wide_input: Vec<_> = (0..wide_len)
        .map(|i| i256::from_parts(i as u128, i as i128 + 1))
        .collect();
    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_i256/select/dense-offset5", wide_len),
        &wide_input,
        (15, 16),
        Some((5, i256::MIN)),
    );
    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_filter, nullable::benchmark_nullable_filter
}

#[cuda_available]
criterion::criterion_main!(benches);

#[cuda_not_available]
fn main() {}
