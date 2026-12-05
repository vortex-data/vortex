// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for FastLanes delta decompression.
//!
//! Each element width is its own case: the lane count is `1024 / bit-width`, so the width sets
//! both how a chunk is split (128 lanes of 8 rows for `u8` through 16 lanes of 64 rows for
//! `u64`) and how much of a block is busy during the scan.

#![expect(clippy::unwrap_used)]

mod bench_config;
mod timed_launch_strategy;

use std::iter;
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
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::NativePType;
use vortex::encodings::fastlanes::BitPacked;
use vortex::encodings::fastlanes::Delta;
use vortex::encodings::fastlanes::DeltaArray;
use vortex::encodings::fastlanes::DeltaArraySlotsExt;
use vortex::encodings::runend::RunEnd;
use vortex::error::VortexExpect;
use vortex::session::VortexSession;
use vortex_array::test_harness::mark_optimized;
use vortex_cuda::CudaDispatchMode;
use vortex_cuda::CudaSession;
use vortex_cuda::executor::CudaArrayExt;
use vortex_cuda_driver::DeviceRepr;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;

use crate::bench_config::BENCH_SIZES;
use crate::timed_launch_strategy::TimedLaunchStrategy;

static SESSION: LazyLock<VortexSession> = LazyLock::new(vortex_cuda::cuda_session);

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Builds a delta-encoded array of `len` values with small deltas (fitting in 4 bits).
fn make_delta_array<T>(len: usize) -> DeltaArray
where
    T: NativePType + From<u8>,
{
    let data: Vec<T> = (0..len)
        .map(|i| {
            <T as From<u8>>::from(u8::try_from((i / 128) % 251).vortex_expect("modulo fits u8"))
        })
        .collect();
    let primitive = PrimitiveArray::new(Buffer::from(data), Validity::NonNullable);

    let mut ctx = SESSION.create_execution_ctx();
    Delta::try_from_primitive_array(&primitive, &mut ctx).vortex_expect("failed to delta encode")
}

/// Wraps `delta`'s deltas child in `BitPacked` at `bit_width` bits.
fn make_delta_bitpacked(delta: &DeltaArray, bit_width: u8) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let bp = BitPacked::encode(delta.deltas(), bit_width, &mut ctx)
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

fn benchmark_delta_typed<T>(c: &mut Criterion, type_name: &str)
where
    T: NativePType + DeviceRepr + From<u8>,
{
    let mut group = c.benchmark_group("cuda");

    for &(len, len_str) in BENCH_SIZES {
        group.throughput(Throughput::Bytes((len * size_of::<T>()) as u64));

        let delta = make_delta_array::<T>(len);
        bench_array_modes(
            &mut group,
            &format!("cuda/delta_primitive/{type_name}"),
            len_str,
            &delta.clone().into_array(),
        );

        let delta_bp = make_delta_bitpacked(&delta, 4);
        bench_array_modes(
            &mut group,
            &format!("cuda/delta_bitpacked_4bw/{type_name}"),
            len_str,
            &delta_bp,
        );
    }

    group.finish();
}

fn benchmark_delta_compositions(c: &mut Criterion) {
    let mut group = c.benchmark_group("cuda");
    let mut ctx = SESSION.create_execution_ctx();

    for &(len, len_str) in BENCH_SIZES {
        group.throughput(Throughput::Bytes((len * size_of::<u32>()) as u64));

        // Input-stage Delta: RunEnd(ends = Delta(BitPacked), values = Primitive)
        let num_runs = 1024u32;
        let run_len = (len / num_runs as usize).max(1);
        let ends = PrimitiveArray::from_iter(
            (1..=num_runs).map(|i| u32::try_from((i as usize * run_len).min(len)).unwrap()),
        );
        let ends_delta = Delta::try_from_primitive_array(&ends, &mut ctx).unwrap();
        let ends_fused = make_delta_bitpacked(&ends_delta, 18);
        let values = PrimitiveArray::from_iter(0..num_runs).into_array();
        let runend = RunEnd::new(ends_fused, values, &mut ctx).into_array();
        bench_array_modes(
            &mut group,
            "cuda/runend_delta_bp_ends/u32",
            len_str,
            &runend,
        );

        // Multi-stage output Delta: Delta(deltas = Dict(codes = BitPacked, values = Primitive))
        let padded_len = len.next_multiple_of(1024);
        let bases =
            PrimitiveArray::from_iter(iter::repeat_n(0u32, (padded_len / 1024) * 32)).into_array();
        let codes =
            PrimitiveArray::from_iter((0..padded_len).map(|i| u32::try_from(i % 256).unwrap()))
                .into_array();
        let bp_codes = BitPacked::encode(&codes, 8, &mut ctx).unwrap().into_array();
        let dict_vals = PrimitiveArray::from_iter(0..256u32).into_array();
        let dict_deltas = DictArray::try_new(bp_codes, dict_vals)
            .unwrap()
            .into_array();
        let delta_dict = Delta::try_new(bases, dict_deltas, Validity::NonNullable, 0, len)
            .unwrap()
            .into_array();
        bench_array_modes(
            &mut group,
            "cuda/delta_dict_bp8bw/u32",
            len_str,
            &delta_dict,
        );
    }

    group.finish();
}

fn benchmark_delta(c: &mut Criterion) {
    benchmark_delta_typed::<u8>(c, "u8");
    benchmark_delta_typed::<u16>(c, "u16");
    benchmark_delta_typed::<u32>(c, "u32");
    benchmark_delta_typed::<u64>(c, "u64");
    benchmark_delta_compositions(c);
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
