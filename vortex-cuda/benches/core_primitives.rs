// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::expect_used)]

mod bench_config;
// Unused here but suppresses dead_code warning for the shared module.
const _: &[(usize, &str)] = bench_config::BENCH_SIZES;

use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use mimalloc::MiMalloc;
use vortex_cuda::CudaSession;
use vortex_cuda::cuda_session;
use vortex_cuda_driver::CudaContext;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_driver::CudaStream;
use vortex_cuda_driver::SyncOnDrop;
use vortex_cuda_driver::device;
use vortex_cuda_driver::mem_pool;
use vortex_cuda_driver::memory;
use vortex_cuda_driver::sys;
use vortex_cuda_driver::sys::CU_MEMHOSTALLOC_WRITECOMBINED;
use vortex_cuda_driver::sys::CUmemPool_attribute_enum;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const BUFFER_SIZE: usize = 1024 * 1024 * 1024;
const BUFFER_SIZE_NAME: &str = "1GiB";
const DEVICE_MEM_POOL_RELEASE_THRESHOLD_PERCENT: usize = 50;
const CPU_WORK_DURATION: Duration = Duration::from_millis(4);
// The benchmarks measure transfer time, so use the same arbitrary byte for every source.
const COPY_FILL_BYTE: u8 = 0xA5;

const HOST_MEMORY_KINDS: &[(&str, Option<u32>)] = &[
    // Pageable host memory allocated through the Rust global allocator. CUDA may need to stage or
    // pin pages internally before the host-to-device copy can run.
    ("pageable", None),
    // Page-locked host memory from cuMemHostAlloc with no additional flags.
    ("pinned_default", Some(0)),
    // Page-locked write-combined host memory. This favors CPU writes into the source buffer but
    // makes CPU reads from it expensive.
    ("pinned_write_combined", Some(CU_MEMHOSTALLOC_WRITECOMBINED)),
];

fn synthetic_cpu_work(duration: Duration) {
    let start = Instant::now();
    let mut work = 0_u64;

    while start.elapsed() < duration {
        work = std::hint::black_box(work.wrapping_mul(31).wrapping_add(1));
    }

    std::hint::black_box(work);
}

struct PinnedHostBuffer {
    context: Arc<CudaContext>,
    pointer: *mut u8,
    len: usize,
}

// TODO(0ax1): Move PinnedHostBuffer out of the test logic and make
// explicit allocation with flags part of the vortex-cuda API.
impl PinnedHostBuffer {
    fn allocate_filled(context: &Arc<CudaContext>, len: usize, flags: u32) -> Self {
        context.bind_to_thread().expect("bind CUDA context");
        // SAFETY: The call above made the CUDA context current on this thread.
        let pointer = unsafe { memory::malloc_host(len, flags) }
            .expect("allocate pinned host buffer")
            .cast::<u8>();

        // SAFETY: CUDA returned `len` writable bytes. Fill them through the raw pointer because
        // Rust requires initialized bytes before we can borrow them as a byte slice.
        unsafe { pointer.write_bytes(COPY_FILL_BYTE, len) };

        Self {
            context: Arc::clone(context),
            pointer,
            len,
        }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self` owns these `len` bytes and keeps them alive for the borrow.
        // `allocate_filled` initialized every byte.
        unsafe { std::slice::from_raw_parts(self.pointer, self.len) }
    }
}

/// Finish stream-ordered allocation before timing a copy into an existing buffer.
fn allocate_destination(stream: &Arc<CudaStream>, size: usize) -> CudaSlice<u8> {
    // SAFETY: The copy overwrites every byte before the destination is read.
    let dest = unsafe { stream.alloc::<u8>(size) }.expect("allocate device buffer");
    stream.synchronize().expect("wait for device allocation");
    dest
}

/// Enqueues the copy, runs any requested CPU work, then waits for the transfer.
fn copy_to_and_wait(
    stream: &Arc<CudaStream>,
    source: &[u8],
    destination: &mut CudaSlice<u8>,
    cpu_work_duration: Option<Duration>,
) {
    let wait_for_copy = SyncOnDrop::wait_for(stream);
    // SAFETY: CUDA can keep reading the source after enqueueing. The shared borrow keeps it
    // alive and unchanged while the guard waits for the stream. If CPU work panics, dropping
    // the guard still waits for the stream.
    unsafe { stream.memcpy_htod_async(source, destination) }.expect("enqueue host copy");

    if let Some(duration) = cpu_work_duration {
        synthetic_cpu_work(duration);
    }

    wait_for_copy.finish().expect("wait for host copy");
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if let Err(error) = self.context.bind_to_thread() {
            tracing::error!(%error, "Failed to bind CUDA context; leaking host buffer");
            return;
        }

        // SAFETY: This pointer came from `malloc_host`. All copies go through `copy_to_and_wait`,
        // which waits for CUDA to stop reading the buffer before releasing its borrow.
        if let Err(error) = unsafe { memory::free_host(self.pointer.cast()) } {
            tracing::error!(%error, "Failed to free CUDA host buffer");
        }
    }
}

fn device_mem_pool_release_threshold(pool: sys::CUmemoryPool) -> u64 {
    let mut threshold = 0_u64;
    unsafe {
        mem_pool::get_attribute(
            pool,
            CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut threshold).cast(),
        )
    }
    .expect("get cuda memory pool release threshold");
    threshold
}

fn set_device_mem_pool_release_threshold(pool: sys::CUmemoryPool, threshold: u64) {
    let mut threshold = threshold;
    unsafe {
        mem_pool::set_attribute(
            pool,
            CUmemPool_attribute_enum::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut threshold).cast(),
        )
    }
    .expect("set cuda memory pool release threshold");
}

fn cuda_default_mem_pool() -> sys::CUmemoryPool {
    let device = device::get(0).expect("cuda device");
    unsafe { device::get_mem_pool(device) }.expect("cuda device memory pool")
}

// The CUDA default mempool setting is shared across this benchmark process.
// Restore it so later benchmark groups do not inherit the tuned threshold.
struct ThresholdGuard {
    pool: sys::CUmemoryPool,
    original_threshold: u64,
}

impl ThresholdGuard {
    fn set(pool: sys::CUmemoryPool, threshold: u64) -> Self {
        let original_threshold = device_mem_pool_release_threshold(pool);
        set_device_mem_pool_release_threshold(pool, threshold);
        Self {
            pool,
            original_threshold,
        }
    }
}

impl Drop for ThresholdGuard {
    fn drop(&mut self) {
        set_device_mem_pool_release_threshold(self.pool, self.original_threshold);
    }
}

fn high_device_mem_pool_release_threshold(ctx: &CudaContext) -> u64 {
    let (_, total_memory) = ctx.mem_get_info().expect("cuda memory info");

    // Cap retention at 50% of device memory so a peak allocation does not let the
    // pool unnecessarily hold the entire GPU and increase OOM/coexistence risk.
    (total_memory / 100 * DEVICE_MEM_POOL_RELEASE_THRESHOLD_PERCENT) as u64
}

fn benchmark_core_primitives(c: &mut Criterion) {
    // Measures steady-state host-call latency for CUDA device allocation strategies after
    // each allocation has been returned to the pool and the stream has synchronized.
    let mut device_alloc_group = c.benchmark_group("cuda/core_primitives/device_alloc_reuse");

    device_alloc_group.bench_with_input(
        BenchmarkId::new("default_pool", BUFFER_SIZE_NAME),
        &BUFFER_SIZE,
        |b, &size| {
            let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
            let stream = cuda_ctx.new_stream().expect("cuda stream");
            cuda_ctx.bind_to_thread().expect("bind cuda context");

            // Use cuMemAllocAsync to exercise the device's current pool, not the context's
            // owned retaining pool. Seed it so the timed loop measures reuse after free+sync.
            let mut dest = 0;
            // SAFETY: The context is current, the stream is live, and dest is a valid output.
            unsafe { sys::cuMemAllocAsync(&raw mut dest, size, stream.cu_stream()) }
                .result()
                .expect("allocate device buffer");
            // SAFETY: Free the unused allocation once, on the stream that allocated it.
            unsafe { sys::cuMemFreeAsync(dest, stream.cu_stream()) }
                .result()
                .expect("free device buffer");
            stream.synchronize().expect("synchronize stream");

            b.iter_custom(|iters| {
                cuda_ctx.bind_to_thread().expect("bind cuda context");
                let mut elapsed = Duration::ZERO;

                for _ in 0..iters {
                    let mut dest = 0;
                    let start = Instant::now();
                    // SAFETY: The context is current, the stream is live, and dest is a valid output.
                    unsafe { sys::cuMemAllocAsync(&raw mut dest, size, stream.cu_stream()) }
                        .result()
                        .expect("allocate device buffer");
                    elapsed += start.elapsed();

                    // SAFETY: Free the unused allocation once, on the stream that allocated it.
                    unsafe { sys::cuMemFreeAsync(dest, stream.cu_stream()) }
                        .result()
                        .expect("free device buffer");
                    stream.synchronize().expect("synchronize stream");
                }

                elapsed
            });
        },
    );

    device_alloc_group.bench_with_input(
        BenchmarkId::new("default_pool_50pct_threshold", BUFFER_SIZE_NAME),
        &BUFFER_SIZE,
        |b, &size| {
            let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
            let stream = cuda_ctx.new_stream().expect("cuda stream");
            cuda_ctx.bind_to_thread().expect("bind cuda context");

            let pool = cuda_default_mem_pool();
            let _release_threshold_guard =
                ThresholdGuard::set(pool, high_device_mem_pool_release_threshold(&cuda_ctx));

            // Use cuMemAllocAsync to exercise the device's current pool, not the context's
            // owned retaining pool. Seed it so the timed loop measures reuse after free+sync.
            let mut dest = 0;
            // SAFETY: The context is current, the stream is live, and dest is a valid output.
            unsafe { sys::cuMemAllocAsync(&raw mut dest, size, stream.cu_stream()) }
                .result()
                .expect("allocate device buffer");
            // SAFETY: Free the unused allocation once, on the stream that allocated it.
            unsafe { sys::cuMemFreeAsync(dest, stream.cu_stream()) }
                .result()
                .expect("free device buffer");
            stream.synchronize().expect("synchronize stream");

            b.iter_custom(|iters| {
                cuda_ctx.bind_to_thread().expect("bind cuda context");
                let mut elapsed = Duration::ZERO;

                for _ in 0..iters {
                    let mut dest = 0;
                    let start = Instant::now();
                    // SAFETY: The context is current, the stream is live, and dest is a valid output.
                    unsafe { sys::cuMemAllocAsync(&raw mut dest, size, stream.cu_stream()) }
                        .result()
                        .expect("allocate device buffer");
                    elapsed += start.elapsed();

                    // SAFETY: Free the unused allocation once, on the stream that allocated it.
                    unsafe { sys::cuMemFreeAsync(dest, stream.cu_stream()) }
                        .result()
                        .expect("free device buffer");
                    stream.synchronize().expect("synchronize stream");
                }

                elapsed
            });
        },
    );

    device_alloc_group.finish();

    // Measures a synchronized host-to-device copy after both host source and device
    // destination have already been allocated and the source has been initialized.
    // This isolates copy throughput for each host allocation mode as much as possible.
    // All H2D groups return both buffers so Criterion drops them after timing each iteration.
    let mut copy_group =
        c.benchmark_group("cuda/core_primitives/allocated_host_to_device_copy_and_sync");

    copy_group.throughput(Throughput::Bytes(BUFFER_SIZE as u64));

    for &(name, flags) in HOST_MEMORY_KINDS {
        copy_group.bench_with_input(
            BenchmarkId::new(name, BUFFER_SIZE_NAME),
            &BUFFER_SIZE,
            |b, &size| {
                let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
                let stream = cuda_ctx.new_stream().expect("cuda stream");

                match flags {
                    Some(flags) => b.iter_batched(
                        || {
                            let source = PinnedHostBuffer::allocate_filled(&cuda_ctx, size, flags);
                            (source, allocate_destination(&stream, size))
                        },
                        |(source, mut dest)| {
                            copy_to_and_wait(&stream, source.as_slice(), &mut dest, None);
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                    None => b.iter_batched(
                        || {
                            let mut source = vec![0u8; size];
                            source.fill(COPY_FILL_BYTE);
                            (source, allocate_destination(&stream, size))
                        },
                        |(source, mut dest)| {
                            copy_to_and_wait(&stream, &source, &mut dest, None);
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                }
            },
        );
    }

    copy_group.finish();

    // Measures host-to-device copy with a fixed CPU-side workload between enqueue
    // and synchronization. Pinned host memory should let memcpy_htod_async return after
    // enqueueing the DMA, so more of the CPU work can overlap the transfer.
    let mut overlap_group = c.benchmark_group(
        "cuda/core_primitives/allocated_host_to_device_copy_4ms_cpu_work_then_sync",
    );

    overlap_group.throughput(Throughput::Bytes(BUFFER_SIZE as u64));

    for &(name, flags) in HOST_MEMORY_KINDS {
        overlap_group.bench_with_input(
            BenchmarkId::new(name, BUFFER_SIZE_NAME),
            &BUFFER_SIZE,
            |b, &size| {
                let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
                let stream = cuda_ctx.new_stream().expect("cuda stream");

                match flags {
                    Some(flags) => b.iter_batched(
                        || {
                            let source = PinnedHostBuffer::allocate_filled(&cuda_ctx, size, flags);
                            (source, allocate_destination(&stream, size))
                        },
                        |(source, mut dest)| {
                            copy_to_and_wait(
                                &stream,
                                source.as_slice(),
                                &mut dest,
                                Some(CPU_WORK_DURATION),
                            );
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                    None => b.iter_batched(
                        || {
                            let mut source = vec![0u8; size];
                            source.fill(COPY_FILL_BYTE);
                            (source, allocate_destination(&stream, size))
                        },
                        |(source, mut dest)| {
                            copy_to_and_wait(&stream, &source, &mut dest, Some(CPU_WORK_DURATION));
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                }
            },
        );
    }

    overlap_group.finish();

    // Measures device allocation plus host-to-device copy. Host source allocation and
    // initialization stay in Criterion setup, so this separates device allocation cost
    // from host allocation cost.
    let mut alloc_copy_group =
        c.benchmark_group("cuda/core_primitives/device_alloc_host_to_device_copy_and_sync");

    alloc_copy_group.throughput(Throughput::Bytes(BUFFER_SIZE as u64));

    for &(name, flags) in HOST_MEMORY_KINDS {
        alloc_copy_group.bench_with_input(
            BenchmarkId::new(name, BUFFER_SIZE_NAME),
            &BUFFER_SIZE,
            |b, &size| {
                let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
                let stream = cuda_ctx.new_stream().expect("cuda stream");

                match flags {
                    Some(flags) => b.iter_batched(
                        || PinnedHostBuffer::allocate_filled(&cuda_ctx, size, flags),
                        |source| {
                            let mut dest = unsafe { stream.alloc::<u8>(size) }
                                .expect("allocate device buffer");
                            copy_to_and_wait(&stream, source.as_slice(), &mut dest, None);
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                    None => b.iter_batched(
                        || {
                            let mut source = vec![0u8; size];
                            source.fill(COPY_FILL_BYTE);
                            source
                        },
                        |source| {
                            let mut dest = unsafe { stream.alloc::<u8>(size) }
                                .expect("allocate device buffer");
                            copy_to_and_wait(&stream, &source, &mut dest, None);
                            (source, dest)
                        },
                        BatchSize::PerIteration,
                    ),
                }
            },
        );
    }

    alloc_copy_group.finish();
}

fn benchmark_pageable_upload_latency(c: &mut Criterion) {
    let mut group = c.benchmark_group("cuda/core_primitives/pageable_4KiB_upload_host_latency");
    for (name, busy) in [("idle_stream", false), ("after_1GiB_memset", true)] {
        group.bench_function(name, |b| {
            let session = cuda_session();
            let ctx = CudaSession::create_execution_ctx(&session).expect("CUDA execution context");
            let source = [COPY_FILL_BYTE; 4096];
            let mut scratch =
                busy.then(|| ctx.device_alloc::<u8>(BUFFER_SIZE).expect("scratch buffer"));
            ctx.synchronize_stream().expect("wait for setup");

            b.iter_custom(|iters| {
                let mut elapsed = Duration::ZERO;
                for _ in 0..iters {
                    if let Some(scratch) = &mut scratch {
                        ctx.stream().memset_zeros(scratch).expect("enqueue memset");
                    }
                    let start = Instant::now();
                    let uploaded = ctx.copy_to_device(&source).expect("upload pageable slice");
                    elapsed += start.elapsed();

                    // Measure when the caller regains control, not when cleanup finishes.
                    drop(uploaded);
                    ctx.synchronize_stream().expect("drain before next upload");
                }
                elapsed
            });
        });
    }
    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_core_primitives, benchmark_pageable_upload_latency
}

#[cuda_available]
criterion::criterion_main!(benches);

#[cuda_not_available]
fn main() {}
