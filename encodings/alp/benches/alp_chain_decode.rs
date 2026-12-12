// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Executing ALP over compressed integers: FoR over BitPacked, the layout the compressor writes for
//! decimal floats, dictionary integers, and Delta-encoded integers.
//!
//! Run with `cargo bench -p vortex-alp --bench alp_chain_decode`.

#![expect(clippy::unwrap_used)]
#![allow(clippy::cast_possible_truncation)]

use std::f64::consts::PI;
use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPArraySlotsExt;
use vortex_alp::Exponents;
use vortex_alp::alp_encode;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PiecewiseSequenceArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::scalar::Scalar;
use vortex_array::session::ArraySession;
use vortex_fastlanes::Delta;
use vortex_fastlanes::DeltaArraySlotsExt;
use vortex_fastlanes::FoR;
use vortex_fastlanes::bitpack_compress::bitpack_encode;
use vortex_session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<ArraySession>();
    vortex_fastlanes::initialize(&session);
    vortex_alp::initialize(&session);
    session
});

/// A scan split's rows, whose intermediates fit in L2.
const LEN: usize = 64 * 1024;

/// Values of which every 997th is not representable, so ALP patches it.
fn alp_for_bp() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter((0..LEN).map(|i| {
        if i % 997 == 0 {
            PI * i as f64
        } else {
            100.0 + (i % 1000) as f64 * 0.25
        }
    }));
    let alp = alp_encode(values.as_view(), None, &mut ctx).unwrap();
    let encoded = alp
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let min = encoded.as_slice::<i64>().iter().copied().min().unwrap();
    let shifted = PrimitiveArray::from_iter(encoded.as_slice::<i64>().iter().map(|&e| e - min));
    let max = shifted.as_slice::<i64>().iter().copied().max().unwrap();
    let bp = bitpack_encode(&shifted, (64 - max.leading_zeros()) as u8, None, &mut ctx).unwrap();
    let for_bp = FoR::try_new(bp.into_array(), Scalar::from(min))
        .unwrap()
        .into_array();
    ALP::try_new(for_bp, alp.exponents(), alp.patches())
        .unwrap()
        .into_array()
}

#[divan::bench]
fn alp_for_bp_execute(bencher: Bencher) {
    run(bencher, alp_for_bp());
}

fn run(bencher: Bencher, array: ArrayRef) {
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}

/// Rows of the dictionary benchmarks: a quarter of a scan split, to stay under CodSpeed's 1 ms
/// budget.
const DICT_LEN: usize = LEN / 4;

/// Repeated invoice amounts share a dictionary of integer cents under the ALP decoder.
#[divan::bench]
fn alp_dictionary_prices(bencher: Bencher) {
    let mut ctx = SESSION.create_execution_ctx();
    let amount = |index: u16| 100_i64 + i64::from(index) * 73;
    let code = |row: u32| (row.wrapping_mul(2_654_435_761) >> 23) as u16;
    let codes = PrimitiveArray::from_iter((0..DICT_LEN as u32).map(code));
    let table = PrimitiveArray::from_iter((0..512u16).map(amount));
    let dict = DictArray::try_new(codes.into_array(), table.into_array(), &mut ctx).unwrap();
    let array = ALP::try_new(dict.into_array(), Exponents { e: 2, f: 0 }, None)
        .unwrap()
        .into_array();
    run(bencher, array);
}

/// Dictionary prices sorted into runs of variable length, using the codes from RunEnd::to_dict.
#[divan::bench]
fn alp_dictionary_runs(bencher: Bencher) {
    let mut ctx = SESSION.create_execution_ctx();
    // Runs average 16 rows, so about half of DICT_LEN rows in all.
    let runs = 512u64;
    let lengths = (0..runs).map(|run| 1 + (run * 7) % 31);
    let rows = lengths.clone().sum::<u64>() as usize;
    let codes = PiecewiseSequenceArray::try_new(
        PrimitiveArray::from_iter(0..runs).into_array(),
        PrimitiveArray::from_iter(lengths).into_array(),
        ConstantArray::new(0u64, runs as usize).into_array(),
        rows,
    )
    .unwrap();
    let table = PrimitiveArray::from_iter((0..runs).map(|run| (100 + run * 73) as i64));
    let dict = DictArray::try_new(codes.into_array(), table.into_array(), &mut ctx).unwrap();
    let array = ALP::try_new(dict.into_array(), Exponents { e: 2, f: 0 }, None)
        .unwrap()
        .into_array();
    run(bencher, array);
}

/// Rows of the Delta benchmark: a quarter of [`LEN`], so that it stays within CodSpeed's time
/// budget.
const DELTA_LEN: usize = 16 * 1024;

#[divan::bench]
fn alp_packed_delta_counter(bencher: Bencher) {
    let mut ctx = SESSION.create_execution_ctx();
    // A meter reading in eighths of a unit with occasional two-step increases.
    let values =
        PrimitiveArray::from_iter((0..DELTA_LEN).map(|i| 100_000.0 + (i + i / 11) as f64 * 0.125));
    let alp = alp_encode(values.as_view(), None, &mut ctx).unwrap();
    let counts = alp
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let delta = Delta::try_from_primitive_array(&counts, &mut ctx).unwrap();
    let residuals = delta
        .deltas()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let bits = (64
        - residuals
            .as_slice::<i64>()
            .iter()
            .max()
            .unwrap()
            .leading_zeros()) as u8;
    let packed = bitpack_encode(&residuals, bits, None, &mut ctx).unwrap();
    let delta = Delta::try_new(
        delta.bases().clone(),
        packed.into_array(),
        delta.validity().unwrap(),
        0,
        DELTA_LEN,
    )
    .unwrap();
    let array = ALP::try_new(delta.into_array(), alp.exponents(), alp.patches())
        .unwrap()
        .into_array();
    run(bencher, array);
}
