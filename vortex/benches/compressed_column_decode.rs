// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Decoding the multi-level trees that the BtrBlocks compressor writes for common columns. Each tree is built explicitly, in the shape the compressor writes, so a
//! compressor change does not silently change what is measured.
//!
//! Run with `cargo bench -p vortex --bench compressed_column_decode`.

#![expect(clippy::unwrap_used)]
#![allow(clippy::cast_possible_truncation)]

use std::f64::consts::PI;
use std::sync::LazyLock;

use divan::Bencher;
use mimalloc::MiMalloc;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::TemporalArray;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::dtype::DType;
use vortex::array::dtype::Nullability;
use vortex::array::dtype::PType;
use vortex::array::scalar::Scalar;
use vortex::encodings::alp::ALP;
use vortex::encodings::alp::ALPArrayExt;
use vortex::encodings::alp::ALPArraySlotsExt;
use vortex::encodings::alp::alp_encode;
use vortex::encodings::datetime_parts::DateTimeParts;
use vortex::encodings::datetime_parts::DateTimePartsArraySlotsExt;
use vortex::encodings::fastlanes::FoR;
use vortex::encodings::fastlanes::bitpack_compress::bitpack_encode;
use vortex::extension::datetime::TimeUnit;
use vortex::session::VortexSession;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    LazyLock::force(&SESSION);
    divan::main();
}

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::default);

/// Eight blocks, enough for block fusion, and few enough to keep the slowest tree under CodSpeed's
/// 1 ms budget.
const LEN: usize = 8 * 1024;

/// `values`, which must be non-negative, bit-packed at the narrowest width that holds them.
fn pack(values: &PrimitiveArray) -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let wide = values
        .clone()
        .into_array()
        .cast(DType::Primitive(PType::U64, values.dtype().nullability()))
        .unwrap()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let max = wide.as_slice::<u64>().iter().copied().max().unwrap();
    let width = (64 - max.leading_zeros()).max(1) as u8;
    bitpack_encode(values, width, None, &mut ctx)
        .unwrap()
        .into_array()
}

/// A nullable price column of cents, one row in twenty null and one in 211 an outlier that ALP
/// patches: ALP over BitPacked, which the compressor writes when the encoded integers start near
/// zero and so need no FoR.
fn nullable_prices() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(0);
    let values = PrimitiveArray::from_option_iter((0..LEN).map(|i| {
        let cents = rng.random_range(100..100_000);
        (i % 20 != 7).then(|| {
            if i % 211 == 0 {
                PI * i as f64
            } else {
                f64::from(cents) / 100.0
            }
        })
    }));
    let alp = alp_encode(values.as_view(), None, &mut ctx).unwrap();
    let encoded = alp
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    ALP::try_new(pack(&encoded), alp.exponents(), alp.patches())
        .unwrap()
        .into_array()
}

/// An integer category column of twenty distinct values: a dictionary whose codes are bit-packed
/// at five bits.
fn categories() -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(1);
    let codes = PrimitiveArray::from_iter((0..LEN).map(|_| rng.random_range(0u8..20)));
    let values = PrimitiveArray::from_iter((0..20i32).map(|v| v * 1_009 - 4_000));
    DictArray::try_new(pack(&codes), values.into_array())
        .unwrap()
        .into_array()
}

/// Microsecond event timestamps over thirty days, with every part packed as the compressor writes
/// them: days as FoR over BitPacked, and seconds and subseconds bit-packed.
fn timestamps() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(2);
    let start = 1_600_000_000_000_000i64;
    let values = PrimitiveArray::from_iter(
        (0..LEN).map(|_| start + rng.random_range(0..30 * 86_400_000_000i64)),
    );
    let temporal = TemporalArray::new_timestamp(values.into_array(), TimeUnit::Microseconds, None);
    let parts = DateTimeParts::try_from_temporal(temporal, &mut ctx).unwrap();
    let part =
        |array: &ArrayRef, ctx: &mut _| array.clone().execute::<PrimitiveArray>(ctx).unwrap();

    let days = parts
        .days()
        .clone()
        .cast(DType::Primitive(PType::I64, Nullability::NonNullable))
        .unwrap();
    let days = part(&days, &mut ctx);
    let min = days.as_slice::<i64>().iter().copied().min().unwrap();
    let shifted = PrimitiveArray::from_iter(days.as_slice::<i64>().iter().map(|&d| d - min));
    let days = FoR::try_new(pack(&shifted), Scalar::from(min))
        .unwrap()
        .into_array();
    let seconds = pack(&part(parts.seconds(), &mut ctx));
    let subseconds = pack(&part(parts.subseconds(), &mut ctx));
    DateTimeParts::try_new(parts.dtype().clone(), days, seconds, subseconds)
        .unwrap()
        .into_array()
}

fn run(bencher: Bencher, array: ArrayRef) {
    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<Canonical>(&mut ctx).unwrap());
}

#[divan::bench]
fn nullable_prices_decode(bencher: Bencher) {
    run(bencher, nullable_prices());
}

#[divan::bench]
fn categories_decode(bencher: Bencher) {
    run(bencher, categories());
}

#[divan::bench]
fn timestamps_decode(bencher: Bencher) {
    run(bencher, timestamps());
}
