// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decode and compare-against-constant throughput of `vortex.pivco` on a skewed `u8`
//! column.

#![expect(clippy::unwrap_used)]

use std::sync::LazyLock;

use divan::Bencher;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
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
    let array = Pivco::encode_with_options(
        prim.as_view(),
        opts.with_block_size(DEFAULT_BLOCK_SIZE),
        &mut SESSION.create_execution_ctx(),
    )
    .unwrap()
    .into_array();
    mark_optimized(&array, &SESSION).unwrap();
    array
}

#[divan::bench(args = [("pha", ByteOptions::pha()), ("op_pha", ByteOptions::op_pha())])]
fn decode(bencher: Bencher, (_, opts): (&str, ByteOptions)) {
    let array = skewed(opts);
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}

#[divan::bench(args = [CompareOperator::Eq, CompareOperator::Lt])]
fn compare_constant(bencher: Bencher, op: CompareOperator) {
    let array = skewed(ByteOptions::op_pha());
    let rhs = ConstantArray::new(Scalar::from(b'b'), ROWS).into_array();
    bencher
        .with_inputs(|| (array.clone(), rhs.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, rhs, mut ctx)| {
            array
                .compare(rhs, op, CompareMode::TOTAL_ORDER)
                .unwrap()
                .execute::<BoolArray>(&mut ctx)
                .unwrap()
        });
}
