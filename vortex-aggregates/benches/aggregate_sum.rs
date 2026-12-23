// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use divan::black_box;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use rand::prelude::*;
use vortex_aggregates::sum::sum;
use vortex_aggregates::sum_v2::SumV2;
use vortex_aggregates::sum_v2::sum_v2;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::stats::Stat;
use vortex_array::test_harness::mark_optimized;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

// Sized to keep the CodSpeed simulation under 1ms per benchmark.
const N: usize = 15_000;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<KernelSession>()
        .with::<AggregateFnSession>();
    vortex_aggregates::initialize(&session);
    session
});

#[divan::bench]
fn sum_u8(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(9);
    let values: Buffer<u8> = (0..N).map(|_| rng.random()).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::new(values.clone(), Validity::NonNullable).into_array();
            mark_optimized(&array, &SESSION).unwrap();
            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(array, ctx)| sum(array, ctx));
}

#[divan::bench]
fn sum_u8_nulls_scattered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(10);
    let values: Buffer<u8> = (0..N).map(|_| rng.random()).collect();
    let validity = Validity::from_iter((0..N).map(|_| rng.random_bool(0.5)));
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::new(values.clone(), validity.clone()).into_array();
            mark_optimized(&array, &SESSION).unwrap();
            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(array, ctx)| sum(array, ctx));
}

#[divan::bench]
fn sum_i32(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(1);
    let data: Vec<i32> = (0..N).map(|_| rng.random_range(-1000..1000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<i64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_i32(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(1);
    let data: Vec<i32> = (0..N).map(|_| rng.random_range(-1000..1000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

#[divan::bench]
fn sum_u32(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(2);
    let data: Vec<u32> = (0..N).map(|_| rng.random_range(0..2000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<u64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_u32(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(2);
    let data: Vec<u32> = (0..N).map(|_| rng.random_range(0..2000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

#[divan::bench]
fn sum_i64(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(3);
    let data: Vec<i64> = (0..N).map(|_| rng.random_range(-1000..1000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<i64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_i64(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(3);
    let data: Vec<i64> = (0..N).map(|_| rng.random_range(-1000..1000)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

#[divan::bench]
fn sum_f64(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(6);
    let data: Vec<f64> = (0..N).map(|_| rng.random_range(-1000.0..1000.0)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<f64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_f64(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(6);
    let data: Vec<f64> = (0..N).map(|_| rng.random_range(-1000.0..1000.0)).collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

#[divan::bench]
fn sum_f64_nulls_clustered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(7);
    let data: Vec<Option<f64>> = (0..N)
        .map(|i| {
            if (i / 64) % 10 == 0 {
                None
            } else {
                Some(rng.random_range(-1000.0..1000.0))
            }
        })
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<f64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_f64_nulls_clustered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(7);
    let data: Vec<Option<f64>> = (0..N)
        .map(|i| {
            if (i / 64) % 10 == 0 {
                None
            } else {
                Some(rng.random_range(-1000.0..1000.0))
            }
        })
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

// Clustered nulls: long runs of valid values broken up by occasional null blocks. This is the
// case the run-based valid path is expected to accelerate.
#[divan::bench]
fn sum_i32_nulls_clustered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(4);
    let data: Vec<Option<i32>> = (0..N)
        .map(|i| {
            if (i / 64) % 10 == 0 {
                None
            } else {
                Some(rng.random_range(-1000..1000))
            }
        })
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<i64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_i32_nulls_clustered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(4);
    let data: Vec<Option<i32>> = (0..N)
        .map(|i| {
            if (i / 64) % 10 == 0 {
                None
            } else {
                Some(rng.random_range(-1000..1000))
            }
        })
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

// Scattered nulls: ~50% nulls placed at random, producing many short runs. This is the worst case
// for a run-based valid path, used to guard against regressions versus a per-element loop.
#[divan::bench]
fn sum_i32_nulls_scattered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(5);
    let data: Vec<Option<i32>> = (0..N)
        .map(|_| rng.random_bool(0.5).then(|| rng.random_range(-1000..1000)))
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| a.statistics().compute_as::<i64>(Stat::Sum, ctx));
}

#[divan::bench]
fn sum_v2_i32_nulls_scattered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(5);
    let data: Vec<Option<i32>> = (0..N)
        .map(|_| rng.random_bool(0.5).then(|| rng.random_range(-1000..1000)))
        .collect();
    bencher
        .with_inputs(|| {
            let array = PrimitiveArray::from_option_iter(data.iter().copied()).into_array();
            mark_optimized(&array, &SESSION).unwrap();

            (array, SESSION.create_execution_ctx())
        })
        .bench_refs(|(a, ctx)| sum_v2(a, ctx));
}

#[divan::bench]
fn sum_decimal_i32_nulls_scattered(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(8);
    let values: Buffer<i32> = (0..N).map(|_| rng.random_range(-1000..1000)).collect();
    let validity = Validity::from_iter((0..N).map(|_| rng.random_bool(0.5)));

    bencher
        .with_inputs(|| {
            let mut ctx = SESSION.create_execution_ctx();
            let array = DecimalArray::new(
                values.clone(),
                DecimalDType::new(9, 2),
                validity.clone(),
                &mut ctx,
            )
            .into_array();
            mark_optimized(&array, &SESSION).unwrap();
            (array, ctx)
        })
        .bench_refs(|(array, ctx)| sum(array, ctx));
}

/// Number of accumulators created per iteration of `accumulator_sum_v2`.
const ACCUMULATORS: usize = 1024;

#[divan::bench]
fn accumulator_sum_v2(bencher: Bencher) {
    let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
    let aggregate_fn = SumV2.bind(NumericalAggregateOpts::default());
    bencher
        .counter(ItemsCount::new(ACCUMULATORS))
        .bench_local(|| {
            for _ in 0..ACCUMULATORS {
                black_box(
                    aggregate_fn
                        .accumulator(black_box(&dtype))
                        .vortex_expect("accumulator"),
                );
            }
        });
}
