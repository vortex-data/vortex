// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for standalone offsets on device-resident inputs.

#![expect(clippy::expect_used)]

mod bench_config;
mod operation_timing;
mod timed_launch_strategy;

use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use mimalloc::MiMalloc;
use vortex::error::VortexResult;
use vortex_cuda::CudaExecutionCtx;
use vortex_cuda::CudaSession;
use vortex_cuda::cuda_session;
use vortex_cuda::offsets_test_harness::exclusive_sum_i32;
use vortex_cuda::offsets_test_harness::onpair_batch_offsets;
use vortex_cuda_driver::CudaSlice;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

use crate::operation_timing::Clock;
use crate::operation_timing::OperationTimer;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const TOKENS_PER_BATCH: usize = 128;
const TOKENS_PER_TILE: usize = 16 * TOKENS_PER_BATCH;

fn timed_launch<T>(
    clock: Clock,
    ctx: CudaExecutionCtx,
    mut launch: impl FnMut(&mut CudaExecutionCtx) -> VortexResult<CudaSlice<T>>,
) -> impl FnMut(u64) -> Duration {
    let (timer, mut ctx) = OperationTimer::new(clock, ctx);
    move |iters| {
        let mut total = Duration::ZERO;
        for _ in 0..iters {
            let (duration, _output) =
                timer.measure(&mut ctx, |ctx| launch(ctx).expect("offsets launch failed"));
            total += duration;
        }
        total
    }
}

fn scan_fixture(clock: Clock, num_items: usize) -> impl FnMut(u64) -> Duration {
    let mut ctx = CudaSession::create_execution_ctx(&cuda_session()).expect("CUDA context");
    // As in the Arrow offset scan, the final input is a sentinel so the final output is the total.
    let lengths: Vec<i32> = (0..=14).cycle().take(num_items - 1).chain([0]).collect();
    let input = ctx.stream().clone_htod(&lengths).expect("upload lengths");
    let launch = move |ctx: &mut CudaExecutionCtx| exclusive_sum_i32(&input, ctx);

    let offsets = launch(&mut ctx).expect("scan preflight");
    let offsets = ctx
        .stream()
        .clone_dtoh(&offsets)
        .expect("read scan offsets");
    assert_eq!(offsets.len(), num_items);
    let mut total = 0;
    for (i, &length) in lengths[..num_items - 1].iter().enumerate() {
        assert_eq!(offsets[i], total, "scan offset {i}");
        total += length;
    }
    assert_eq!(offsets[num_items - 1], total, "scan trailing total");
    timed_launch(clock, ctx, launch)
}

fn onpair_fixture(clock: Clock, num_tokens: usize, code_width: u32) -> impl FnMut(u64) -> Duration {
    let mut ctx = CudaSession::create_execution_ctx(&cuda_session()).expect("CUDA context");
    let dict_size: u16 = if code_width == 1 { 251 } else { 1021 };
    // High u16 codes have distinct lengths from their low-byte aliases.
    let lens: Vec<u8> = (1..=7)
        .cycle()
        .take(256)
        .chain((8..=16).cycle())
        .take(usize::from(dict_size))
        .collect();
    let codes: Vec<u16> = (0..dict_size)
        .map(|i| i * 31 % dict_size)
        .cycle()
        .take(num_tokens)
        .collect();
    let codes_dev = if code_width == 1 {
        let narrow: Vec<_> = codes
            .iter()
            .map(|&code| u8::try_from(code).expect("u8 code"))
            .collect();
        ctx.copy_to_device(&narrow)
    } else {
        ctx.copy_to_device(&codes)
    }
    .expect("upload OnPair codes");
    let lens_dev = ctx
        .copy_to_device(&lens)
        .expect("upload dictionary lengths");
    let mut status = ctx.stream().clone_htod(&[0u32]).expect("initialize status");
    let launch = move |ctx: &mut CudaExecutionCtx, status: &mut CudaSlice<u32>| {
        onpair_batch_offsets(&codes_dev, code_width, &lens_dev, status, ctx)
    };

    let offsets = launch(&mut ctx, &mut status).expect("OnPair preflight");
    assert_eq!(ctx.stream().clone_dtoh(&status).expect("read status"), [0]);
    let offsets = ctx
        .stream()
        .clone_dtoh(&offsets)
        .expect("read batch offsets");
    let batches = codes.chunks(TOKENS_PER_BATCH);
    assert_eq!(offsets.len(), batches.len() + 1);
    let mut total = 0;
    for (i, batch) in batches.enumerate() {
        assert_eq!(offsets[i], total, "OnPair batch {i}");
        for &code in batch {
            total += u64::from(lens[usize::from(code)]);
        }
    }
    assert_eq!(offsets.last(), Some(&total), "OnPair trailing total");
    // Valid codes leave the status word zero across launches.
    timed_launch(clock, ctx, move |ctx| launch(ctx, &mut status))
}

fn benchmark_offsets(c: &mut Criterion) {
    let clock = Clock::from_env();
    let mut group = c.benchmark_group(clock.group("cuda/offsets"));
    for (case, num_items) in [("small", 128), ("ragged", 65_537), ("100M", 100_000_000)] {
        group.throughput(Throughput::Elements(num_items as u64));
        let mut fixture = None;
        group.bench_function(BenchmarkId::new("exclusive_sum_i32", case), |b| {
            b.iter_custom(fixture.get_or_insert_with(|| scan_fixture(clock, num_items)));
        });
    }
    for (op, width) in [
        ("onpair_batch_offsets_u8", 1),
        ("onpair_batch_offsets_u16", 2),
    ] {
        for (case, num_tokens) in [
            ("one_tile", TOKENS_PER_TILE - 11),
            ("many_tiles_ragged", 4096 * TOKENS_PER_TILE + 37),
        ] {
            group.throughput(Throughput::Elements(num_tokens as u64));
            let mut fixture = None;
            group.bench_function(BenchmarkId::new(op, case), |b| {
                b.iter_custom(
                    fixture.get_or_insert_with(|| onpair_fixture(clock, num_tokens, width)),
                );
            });
        }
    }
    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_offsets
}

#[cuda_available]
criterion::criterion_main!(benches);

#[cuda_not_available]
fn main() {}
