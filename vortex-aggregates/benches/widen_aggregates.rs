// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregates on integer `Widen` arrays.
//!
//! Each case runs one aggregate on a `Widen` with logical dtype `i64` over an `i16` child, which
//! the `Widen` aggregate kernel computes on the narrower child.

use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::aggregate_fn::fns::min_max;
use vortex_array::aggregate_fn::fns::sum;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::memory::MemorySession;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::test_harness::mark_optimized;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);

    // The first execution initializes process-wide state. Without this call, that work lands in the
    // single measured iteration of the first benchmark under the CodSpeed simulation.
    widen(&random_values())
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
        .vortex_expect("a Widen of i64 always executes to a PrimitiveArray");

    divan::main();
}

// The session variables are created here, so that no timed case pays for their default
// constructors. No case serializes, so the session needs no `ArraySession`.
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<KernelSession>()
        .with::<AggregateFnSession>()
        .with::<MemorySession>();
    vortex_aggregates::initialize(&session);
    session
});

// The decoded values hold 256 KiB. The inputs are sized so that every case does a few
// microseconds of real work above the CodSpeed harness floor, while staying far under 1 ms.
const LEN: usize = 32_768;

const I64: DType = DType::Primitive(PType::I64, Nullability::NonNullable);

/// [`LEN`] non-nullable values, uniform in `-10_000..=10_000`.
fn random_values() -> Buffer<i16> {
    let mut rng = StdRng::seed_from_u64(0);
    (0..LEN)
        .map(|_| rng.random_range(-10_000..=10_000))
        .collect()
}

/// Builds a new `Widen` of `values`.
///
/// The aggregates cache their result as a statistic on the array that they read, so each
/// iteration builds a new array. It shares the memory of `values`, but not the statistics.
fn widen(values: &Buffer<i16>) -> ArrayRef {
    let values = PrimitiveArray::new(values.clone(), Validity::NonNullable).into_array();
    let array = WidenArray::try_new(values, I64)
        .vortex_expect("non-nullable i16 values can widen to non-nullable i64")
        .into_array();
    mark_optimized(&array, &SESSION).vortex_expect("optimize the benchmark input");

    array
}

#[divan::bench]
fn sum(bencher: Bencher) {
    let values = random_values();
    bencher
        .with_inputs(|| (widen(&values), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| {
            sum::sum(&array, &mut ctx).vortex_expect("sum is valid for every benchmark input")
        });
}

#[divan::bench]
fn min_max(bencher: Bencher) {
    let values = random_values();
    bencher
        .with_inputs(|| (widen(&values), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| {
            min_max::min_max(&array, &mut ctx, NumericalAggregateOpts::default())
                .vortex_expect("min_max is valid for every benchmark input")
        });
}
