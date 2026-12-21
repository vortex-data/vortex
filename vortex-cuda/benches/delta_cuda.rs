// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for FastLanes delta decompression.
//!
//! Compare standalone and fused dispatch for `u32` with primitive or bit-packed deltas.

#![expect(clippy::unwrap_used)]

mod bench_config;
mod timed_launch_strategy;

use std::mem::size_of;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::Ordering;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use futures::executor::block_on;
use mimalloc::MiMalloc;
use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArray;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::error::VortexExpect;
use vortex::session::VortexSession;
use vortex_array::test_harness::mark_optimized;
use vortex_cuda::CudaDispatchMode;
use vortex_cuda::CudaSession;
use vortex_cuda::executor::CudaArrayExt;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

use crate::bench_config::BENCH_SIZES;
use crate::timed_launch_strategy::TimedLaunchStrategy;

static SESSION: LazyLock<VortexSession> = LazyLock::new(vortex_cuda::cuda_session);

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn make_delta_array(len: usize) -> DeltaArray {
    let primitive =
        PrimitiveArray::from_iter((0..len).map(|i| u32::try_from((i / 128) % 251).unwrap()));

    let mut ctx = SESSION.create_execution_ctx();
    Delta::try_from_primitive_array(&primitive, &mut ctx).vortex_expect("failed to delta encode")
}

fn make_delta_bitpacked(delta: &DeltaArray) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let bp = BitPacked::encode(delta.deltas(), 4, &mut ctx)
        .vortex_expect("failed to bitpack deltas")
        .into_array();
    Delta::try_new(
        delta.bases().clone(),
        bp,
        Validity::NonNullable,
        0,
        delta.len(),
    )
    .vortex_expect("failed to build Delta(BitPacked)")
    .into_array()
}

fn bench_array_modes(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    len_str: &str,
    array: &ArrayRef,
) {
    mark_optimized(array, &vortex_cuda::cuda_session()).unwrap();

    for (mode_name, mode) in [
        ("standalone", CudaDispatchMode::StandaloneOnly),
        ("dispatch", CudaDispatchMode::DynDispatchOnly),
    ] {
        group.bench_with_input(
            BenchmarkId::new(format!("{name}/{mode_name}"), len_str),
            array,
            |b, array| {
                b.iter_custom(|iters| {
                    let timed = TimedLaunchStrategy::default();
                    let timer = timed.timer();

                    let mut cuda_ctx =
                        CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                            .vortex_expect("failed to create execution context")
                            .with_dispatch_mode(mode)
                            .with_launch_strategy(Arc::new(timed));

                    for _ in 0..iters {
                        block_on(array.clone().execute_cuda(&mut cuda_ctx)).unwrap();
                    }

                    Duration::from_nanos(timer.load(Ordering::Relaxed))
                });
            },
        );
    }
}

fn benchmark_delta(c: &mut Criterion) {
    let mut group = c.benchmark_group("cuda");

    for &(len, len_str) in BENCH_SIZES {
        group.throughput(Throughput::Bytes((len * size_of::<u32>()) as u64));

        let delta = make_delta_array(len);
        bench_array_modes(
            &mut group,
            "cuda/delta_primitive/u32",
            len_str,
            delta.as_array(),
        );

        let delta_bp = make_delta_bitpacked(&delta);
        bench_array_modes(
            &mut group,
            "cuda/delta_bitpacked_4bw/u32",
            len_str,
            &delta_bp,
        );
    }

    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_delta
}

#[cuda_available]
fn main() {
    LazyLock::force(&SESSION);
    benches();
    Criterion::default().configure_from_args().final_summary();
}

#[cuda_not_available]
fn main() {}
