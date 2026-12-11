// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode throughput of `vortex.pivco` on a skewed `u8` column.

#![expect(clippy::unwrap_used)]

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
use vortex_pivco::ByteOptions;
use vortex_pivco::DEFAULT_BLOCK_SIZE;
use vortex_pivco::Pivco;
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

/// Four default blocks.
const ROWS: usize = 65_536;

/// Mostly one byte, then a second, digits and a uniform tail: about 1.5 bits of entropy.
fn skewed(opts: ByteOptions) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let values: Vec<u8> = (0..ROWS)
        .map(|_| match rng.random_range(0..100u32) {
            0..70 => b'a',
            70..88 => b'b',
            88..97 => rng.random_range(b'0'..=b'9'),
            _ => rng.random::<u8>(),
        })
        .collect();
    let prim = PrimitiveArray::from_iter(values);
    let array =
        Pivco::encode_with_options(prim.as_view(), opts, &mut SESSION.create_execution_ctx())
            .unwrap()
            .into_array();
    mark_optimized(&array, &SESSION).unwrap();
    array
}

#[divan::bench(args = ["pha", "op_pha"])]
fn decode(bencher: Bencher, mode: &str) {
    let opts = match mode {
        "pha" => ByteOptions::pha(),
        _ => ByteOptions::op_pha(),
    };
    let array = skewed(opts.with_block_size(DEFAULT_BLOCK_SIZE));
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}
