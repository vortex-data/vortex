// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for GPU filtering using CUB DeviceSelect::Flagged.

#![expect(clippy::unwrap_used)]
#![expect(clippy::cast_possible_truncation)]

mod bench_config;
#[path = "filter_cuda/nullable.rs"]
mod nullable;
mod timed_launch_strategy;

use std::ffi::c_void;
use std::mem::size_of_val;
use std::time::Duration;

use criterion::BenchmarkGroup;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::measurement::WallTime;
use futures::executor::block_on;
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

/// Runs the CUB filter kernel and returns elapsed GPU time.
#[expect(clippy::too_many_arguments)]
async fn run_filter_timed<T: CubFilterable + DeviceRepr>(
    d_input: CudaView<'_, T>,
    d_bitmask: CudaView<'_, u8>,
    bit_offset: u64,
    d_output: &mut CudaSlice<T>,
    d_temp: &mut CudaSlice<u8>,
    d_num_selected: &mut CudaSlice<i64>,
    num_items: i64,
    temp_bytes: usize,
    cuda_ctx: &mut CudaExecutionCtx,
) -> VortexResult<Duration> {
    let stream = cuda_ctx.stream();
    let ctx = stream.context();

    let start_event = ctx
        .new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC))
        .map_err(|e| vortex_err!("Failed to create start event: {:?}", e))?;
    start_event
        .record(stream)
        .map_err(|e| vortex_err!("Failed to record start event: {:?}", e))?;

    // Get raw pointers
    let stream_ptr = stream.cu_stream() as cudaStream_t;
    let (d_input_ptr, record_d_input) = d_input
        .device_ptr(stream)
        .map_err(|e| vortex_err!("Failed to access input: {e}"))?;
    let (d_bitmask_ptr, record_d_bitmask) = d_bitmask
        .device_ptr(stream)
        .map_err(|e| vortex_err!("Failed to access bitmask: {e}"))?;
    let (d_output_ptr, record_d_output) = d_output
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("Failed to access output: {e}"))?;
    let (d_temp_ptr, record_d_temp) = d_temp
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("Failed to access temporary buffer: {e}"))?;
    let (d_num_selected_ptr, record_d_num_selected) = d_num_selected
        .device_ptr_mut(stream)
        .map_err(|e| vortex_err!("Failed to access selected count: {e}"))?;

    // SAFETY: The caller uploads the slice's backing bytes, sizes each allocation for this
    // launch, and keeps the buffers alive through the end event on the same stream.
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
    completion.map_err(|e| vortex_err!("Failed to track filter buffer access: {e}"))?;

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
            let mut cuda_ctx = CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                .vortex_expect("failed to create execution context");
            let num_items = len as i64;
            #[expect(clippy::expect_used)]
            let temp_bytes = T::get_temp_size(num_items).expect("failed to get temp size");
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
                let mut d_output = cuda_ctx
                    .device_alloc(if check_slice { len } else { true_count })
                    .vortex_expect("failed to allocate output");
                let mut d_temp = cuda_ctx
                    .device_alloc(temp_bytes.max(1))
                    .vortex_expect("failed to allocate temp");
                let mut d_num_selected = cuda_ctx
                    .device_alloc(1)
                    .vortex_expect("failed to allocate num_selected");

                total_time += block_on(run_filter_timed(
                    d_input.as_view(),
                    d_bitmask.as_view(),
                    mask.offset() as u64,
                    &mut d_output,
                    &mut d_temp,
                    &mut d_num_selected,
                    num_items,
                    temp_bytes,
                    &mut cuda_ctx,
                ))
                .vortex_expect("kernel execution failed");

                if check_slice {
                    let count = cuda_ctx.stream().clone_dtoh(&d_num_selected).unwrap();
                    assert_eq!(count[0], true_count as i64, "CUB selected count for slice");
                    let actual = cuda_ctx
                        .stream()
                        .clone_dtoh(&d_output.slice(..true_count))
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
    type_name: &str,
) {
    for &(len, len_label) in BENCH_SIZES {
        for &(sel_label, selected, period) in MASK_PATTERNS {
            benchmark_filter_case(
                group,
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
    let mut group = c.benchmark_group("cuda");
    benchmark_filter_type::<i32>(&mut group, "i32");
    benchmark_filter_type::<i64>(&mut group, "i64");

    benchmark_filter_case(
        &mut group,
        BenchmarkId::new("cuda/filter_u8/select/alternating-offset3", 31),
        &make_input_data::<u8>(31),
        (1, 2),
        3,
    );
    benchmark_filter_case(
        &mut group,
        BenchmarkId::new("cuda/filter_i32/select/sparse-offset7", 4097),
        &make_input_data::<i32>(4097),
        (1, 64),
        7,
    );
    benchmark_filter_case(
        &mut group,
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
