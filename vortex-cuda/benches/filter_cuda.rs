// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for GPU filtering using CUB DeviceSelect::Flagged.

#![expect(clippy::unwrap_used)]
#![expect(clippy::cast_possible_truncation)]

mod bench_config;
#[path = "filter_cuda/nullable.rs"]
mod nullable;
mod operation_timing;
mod timed_launch_strategy;

use std::ffi::c_void;
use std::mem::size_of_val;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use mimalloc::MiMalloc;
use vortex::buffer::BitBuffer;
use vortex::dtype::i256;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_cub::filter::CubFilterable;
use vortex_cub::filter::cudaStream_t;
use vortex_cuda::CudaDeviceBuffer;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaView;
use vortex_cuda_driver::DevicePtr;
use vortex_cuda_driver::DevicePtrMut;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_driver::SyncOnDrop;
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
        // The device count alone must distinguish this slice from an offset-zero launch.
        assert_ne!(expected, parent.count_range(0, len));
    }
    (mask, expected)
}

// Raw CUB bypasses the launch strategy. Its historical events exclude query and allocation.
enum SelectTimer {
    Historical { temp_bytes: usize },
    Operation(OperationTimer),
}

struct FilterBuffers<T> {
    output: CudaSlice<T>,
    temp: CudaSlice<u8>,
    num_selected: CudaSlice<i64>,
}

impl<T: DeviceRepr + Send + Sync + 'static> FilterBuffers<T> {
    fn new(ctx: &CudaExecutionCtx, output_len: usize, temp_bytes: usize) -> Self {
        Self {
            output: ctx
                .device_alloc(output_len)
                .vortex_expect("failed to allocate output"),
            temp: ctx
                .device_alloc(temp_bytes.max(1))
                .vortex_expect("failed to allocate temp"),
            num_selected: ctx
                .device_alloc(1)
                .vortex_expect("failed to allocate num_selected"),
        }
    }
}

fn enqueue_filter<T: CubFilterable + DeviceRepr>(
    d_input: CudaView<'_, T>,
    d_bitmask: CudaView<'_, u8>,
    bit_offset: u64,
    buffers: &mut FilterBuffers<T>,
    num_items: i64,
    temp_bytes: usize,
    cuda_ctx: &CudaExecutionCtx,
) -> VortexResult<()> {
    let stream = cuda_ctx.stream();
    let stream_ptr = stream.cu_stream() as cudaStream_t;
    let (d_input_ptr, record_d_input) = d_input
        .device_ptr(stream)
        .map_err(|e| vortex_err!("Failed to access input: {e}"))?;
    let (d_bitmask_ptr, record_d_bitmask) = d_bitmask
        .device_ptr(stream)
        .map_err(|e| vortex_err!("Failed to access bitmask: {e}"))?;
    let (d_output_ptr, record_d_output) = buffers
        .output
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("Failed to access output: {e}"))?;
    let (d_temp_ptr, record_d_temp) = buffers
        .temp
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("Failed to access temporary buffer: {e}"))?;
    let (d_num_selected_ptr, record_d_num_selected) =
        buffers
            .num_selected
            .device_ptr_mut(stream)
            .map_err(|e| vortex_err!("Failed to access selected count: {e}"))?;

    // SAFETY: The caller uploads the slice's backing bytes, sizes each allocation for this
    // launch, and keeps the buffers alive until timing completes on the same stream.
    let launch = unsafe {
        T::filter_bitmask(
            d_temp_ptr as *mut c_void,
            temp_bytes,
            d_input_ptr as *const T,
            d_bitmask_ptr as *const u8,
            bit_offset,
            d_output_ptr as *mut T,
            d_num_selected_ptr as *mut i64,
            num_items,
            stream_ptr,
        )
    };
    let completion = SyncOnDrop::finish_all([
        record_d_input,
        record_d_bitmask,
        record_d_output,
        record_d_temp,
        record_d_num_selected,
    ]);
    launch
        .inspect_err(|_| {
            if let Err(error) = &completion {
                tracing::error!(%error, "Failed to track filter buffer access after launch failure");
            }
        })
        .map_err(|e| vortex_err!("Filter kernel execution failed: {e}"))?;
    completion.map_err(|e| vortex_err!("Failed to track filter buffer access: {e}"))
}

fn historical_filter_time(
    cuda_ctx: &CudaExecutionCtx,
    enqueue: impl FnOnce() -> VortexResult<()>,
) -> VortexResult<Duration> {
    let stream = cuda_ctx.stream();
    let ctx = stream.context();
    let start_event = ctx
        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
        .map_err(|e| vortex_err!("Failed to create start event: {:?}", e))?;
    start_event
        .record(stream)
        .map_err(|e| vortex_err!("Failed to record start event: {:?}", e))?;

    enqueue()?;

    let end_event = ctx
        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
        .map_err(|e| vortex_err!("Failed to create end event: {:?}", e))?;

    end_event
        .record(stream)
        .map_err(|e| vortex_err!("Failed to record end event: {:?}", e))?;

    let elapsed_ms = start_event
        .elapsed_ms(&end_event)
        .map_err(|e| vortex_err!("Failed to get elapsed time: {:?}", e))?;

    Ok(Duration::from_secs_f32(elapsed_ms / 1000.0))
}

fn benchmark_filter_case<T: CubFilterable + DeviceRepr + Eq + Send + Sync>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    clock: Clock,
    id: BenchmarkId,
    input_data: &[T],
    (selected, period): (usize, usize),
    offset: usize,
) {
    let len = input_data.len();
    let (mask, true_count) = make_bitmask(len, selected, period, offset);
    let mut check_slice = offset != 0;
    group.throughput(Throughput::Bytes(size_of_val(input_data) as u64));
    group.bench_function(id, |b| {
        b.iter_custom(|iters| {
            let cuda_ctx = CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                .vortex_expect("failed to create execution context");
            let num_items = len as i64;
            #[expect(clippy::expect_used)]
            let temp_size = || T::get_temp_size(num_items).expect("failed to get temp size");
            let (timer, mut cuda_ctx) = if clock == Clock::Historical {
                (
                    SelectTimer::Historical {
                        temp_bytes: temp_size(),
                    },
                    cuda_ctx,
                )
            } else {
                let (timer, ctx) = OperationTimer::new(clock, cuda_ctx);
                (SelectTimer::Operation(timer), ctx)
            };
            let mut total_time = Duration::ZERO;

            for _ in 0..iters {
                // A typed upload needs no zero-padding trait (not implemented by i256).
                let mut d_input = cuda_ctx
                    .device_alloc(len)
                    .vortex_expect("failed to allocate input");
                cuda_ctx
                    .stream()
                    .memcpy_htod_borrowed(input_data, &mut d_input)
                    .unwrap();
                let d_bitmask_handle = cuda_ctx
                    .copy_to_device(mask.inner().as_slice())
                    .vortex_expect("failed to copy bitmask to device");
                let d_bitmask = d_bitmask_handle
                    .as_device()
                    .as_any()
                    .downcast_ref::<CudaDeviceBuffer>()
                    .unwrap();
                // On the first sliced launch, an incorrect offset must fail the oracle, not overrun the output.
                let output_len = if check_slice { len } else { true_count };
                let input = d_input.as_view();
                let bitmask = d_bitmask.as_view();
                let bit_offset = mask.offset() as u64;
                let enqueue =
                    |ctx: &CudaExecutionCtx, buffers: &mut FilterBuffers<T>, temp_bytes| {
                        enqueue_filter(
                            input, bitmask, bit_offset, buffers, num_items, temp_bytes, ctx,
                        )
                    };
                let (duration, buffers) = match &timer {
                    SelectTimer::Historical { temp_bytes } => {
                        let mut buffers = FilterBuffers::new(&cuda_ctx, output_len, *temp_bytes);
                        let duration = historical_filter_time(&cuda_ctx, || {
                            enqueue(&cuda_ctx, &mut buffers, *temp_bytes)
                        })
                        .vortex_expect("kernel execution failed");
                        (duration, buffers)
                    }
                    SelectTimer::Operation(timer) => timer.measure(&mut cuda_ctx, |ctx| {
                        let temp_bytes = temp_size();
                        let mut buffers = FilterBuffers::new(ctx, output_len, temp_bytes);
                        enqueue(ctx, &mut buffers, temp_bytes)
                            .vortex_expect("kernel execution failed");
                        buffers
                    }),
                };
                total_time += duration;

                if check_slice {
                    let count = cuda_ctx.stream().clone_dtoh(&buffers.num_selected).unwrap();
                    assert_eq!(count[0], true_count as i64, "CUB selected count for slice");
                    let actual = cuda_ctx
                        .stream()
                        .clone_dtoh(&buffers.output.slice(..true_count))
                        .unwrap();
                    let expected = input_data.iter().enumerate().filter_map(|(i, value)| {
                        ((i + offset) % period < selected).then_some(value)
                    });
                    assert!(
                        actual.iter().eq(expected),
                        "CUB slice values or order differ"
                    );
                    check_slice = false;
                }
            }
            total_time
        });
    });
}

fn benchmark_filter_type<T: CubFilterable + DeviceRepr + Eq + From<u8> + Send + Sync>(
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
                0,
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
        3,
    );
    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_i32/select/sparse-offset7", 4097),
        &make_input_data::<i32>(4097),
        (1, 64),
        7,
    );
    benchmark_filter_case(
        &mut group,
        clock,
        BenchmarkId::new("cuda/filter_u8/select/clustered", "100M"),
        &make_input_data::<u8>(100_000_000),
        (512, 1024),
        0,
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
        5,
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
