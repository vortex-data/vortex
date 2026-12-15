// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode throughput of `vortex.binned` on skewed integer and float columns.

#![expect(clippy::unwrap_used)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test data generation"
)]

use std::sync::LazyLock;

use divan::Bencher;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::session::ArraySession;
use vortex_array::test_harness::mark_optimized;
use vortex_pivco::Binned;
use vortex_pivco::BinnedArraySlotsExt;
use vortex_session::VortexSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<ArraySession>();
    vortex_pivco::initialize(&session);
    session
});

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

/// Eight default blocks.
const ROWS: usize = 65_536;

/// Mostly small values with a wide tail, the shape that `Pow2` bins pay off on.
fn skewed_u64(rng: &mut StdRng) -> u64 {
    match rng.random_range(0..100u32) {
        0..80 => rng.random_range(0..100),
        80..95 => rng.random_range(0..10_000),
        _ => rng.random_range(0..1_000_000),
    }
}

fn encode(prim: PrimitiveArray, pow2: bool) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let array = if pow2 {
        Binned::encode_pow2(prim.as_view(), &mut ctx)
    } else {
        Binned::encode(prim.as_view(), &mut ctx)
    }
    .unwrap()
    .into_array();
    mark_optimized(&array, &SESSION).unwrap();
    array
}

fn input(kind: &str) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    match kind {
        "i32_pow2" => encode(
            PrimitiveArray::from_iter((0..ROWS).map(|_| skewed_u64(&mut rng) as i32)),
            true,
        ),
        "u16_pow2" => encode(
            PrimitiveArray::from_iter((0..ROWS).map(|_| (skewed_u64(&mut rng) % 60_000) as u16)),
            true,
        ),
        "i64_explicit" => encode(
            PrimitiveArray::from_iter((0..ROWS).map(|_| skewed_u64(&mut rng) as i64 - 50_000)),
            false,
        ),
        "f64_prices" => encode(
            PrimitiveArray::from_iter((0..ROWS).map(|_| (skewed_u64(&mut rng) as f64) / 100.0)),
            false,
        ),
        _ => unreachable!(),
    }
}

const KINDS: &[&str] = &["i32_pow2", "u16_pow2", "i64_explicit", "f64_prices"];

#[divan::bench(args = KINDS)]
fn decode(bencher: Bencher, kind: &str) {
    let array = input(kind);
    bencher
        .counter(divan::counter::ItemsCount::new(ROWS))
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}

/// Decodes only the `vortex.pivco` bin IDs, the part of [`decode`] spent outside the bit unpack.
#[divan::bench(args = KINDS)]
fn decode_bin_ids(bencher: Bencher, kind: &str) {
    let array = input(kind);
    let bin_ids = array.as_opt::<Binned>().unwrap().bin_ids().clone();
    bencher
        .counter(divan::counter::ItemsCount::new(ROWS))
        .with_inputs(|| (bin_ids.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}
