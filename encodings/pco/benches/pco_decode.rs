// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode signed integers stored as ZigZag over Pco pages, the layout the compact compressor writes.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::session::ArraySession;
use vortex_array::test_harness::mark_optimized;
use vortex_pco::Pco;
use vortex_session::VortexSession;
use vortex_zigzag::ZigZag;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<ArraySession>();
    vortex_zigzag::initialize(&session);
    vortex_pco::initialize(&session);
    session
});

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

/// Rows in the benchmark: above the 2,048 that block fusion needs, and few enough that an
/// iteration stays within CodSpeed's 1 ms budget, because Pco decodes each value slowly.
const ROWS: usize = 2_304;

/// Smaller than the compressor's 8 Ki pages, so that the rows span three pages.
const VALUES_PER_PAGE: usize = 1_024;

/// Runs of ZigZag-encoded integers with one value in eleven missing, over three Pco pages.
#[divan::bench]
fn pco_nullable_runs(bencher: Bencher) {
    let mut rng = StdRng::seed_from_u64(103);
    let mut values = Vec::with_capacity(ROWS);
    while values.len() < ROWS {
        let value = rng.random_range(-50_000..50_000i32);
        let encoded = ((value << 1) ^ (value >> 31)).cast_unsigned();
        let run = rng.random_range(8..25);
        values.extend(std::iter::repeat_n(encoded, run));
    }
    values.truncate(ROWS);
    let encoded = PrimitiveArray::from_option_iter(
        values
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i % 11 != 0).then_some(v)),
    );
    let pco = Pco::from_primitive(
        encoded.as_view(),
        8,
        VALUES_PER_PAGE,
        &mut SESSION.create_execution_ctx(),
    )
    .unwrap();
    let array = ZigZag::try_new(pco.into_array()).unwrap().into_array();
    mark_optimized(&array, &SESSION).unwrap();
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}
