// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CodSpeed benchmarks for arbitrary-multiplier `vortex.float_mult` estimation, encoding,
//! fused `FoR(BitPacked)` decoding, and probing.
//!
//! Run with `cargo bench -p vortex-alp --bench float_mult_decode`.

#![expect(clippy::unwrap_used)]
#![allow(clippy::cast_possible_truncation)]

use std::f32::consts::PI as PI_F32;
use std::f64::consts::PI as PI_F64;
use std::sync::LazyLock;

use divan::Bencher;
use divan::counter::ItemsCount;
use mimalloc::MiMalloc;
use vortex_alp::ALP;
use vortex_alp::ALPArrayExt;
use vortex_alp::ALPArraySlotsExt;
use vortex_alp::alp_encode_adaptive;
use vortex_alp::alp_encode_multiplier;
use vortex_alp::estimate_multiplier;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::scalar::Scalar;
use vortex_array::session::ArraySession;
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

/// Rows for decode/probe benchmarks (L2-resident, < 1 ms in CodSpeed simulation).
const DECODE_LEN: usize = 64 * 1024;

/// Rows for estimate/encode benchmarks (< 1 ms in CodSpeed simulation).
const ENCODE_LEN: usize = 16 * 1024;

fn make_f64_input(len: usize) -> PrimitiveArray {
    let mult = 1.0_f64 / 53.0;
    PrimitiveArray::from_iter((0..len).map(|i| {
        if i % 997 == 0 {
            PI_F64 * (i as f64 + 1.0)
        } else {
            ((i % 1000) as f64) * mult
        }
    }))
}

fn make_f32_input(len: usize) -> PrimitiveArray {
    let mult = 1.0_f32 / 53.0;
    PrimitiveArray::from_iter((0..len).map(|i| {
        if i % 997 == 0 {
            PI_F32 * (i as f32 + 1.0)
        } else {
            ((i % 1000) as f32) * mult
        }
    }))
}

fn float_mult_for_bp_f64() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let values = make_f64_input(DECODE_LEN);
    let alp = alp_encode_multiplier(values.as_view(), 1.0_f64 / 53.0, &mut ctx).unwrap();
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
    ALP::try_new_with_scale(for_bp, alp.scale(), alp.patches())
        .unwrap()
        .into_array()
}

fn float_mult_for_bp_f32() -> ArrayRef {
    let mut ctx = SESSION.create_execution_ctx();
    let values = make_f32_input(DECODE_LEN);
    let alp = alp_encode_multiplier(values.as_view(), 1.0_f64 / 53.0, &mut ctx).unwrap();
    let encoded = alp
        .encoded()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)
        .unwrap();
    let min = encoded.as_slice::<i32>().iter().copied().min().unwrap();
    let shifted = PrimitiveArray::from_iter(encoded.as_slice::<i32>().iter().map(|&e| e - min));
    let max = shifted.as_slice::<i32>().iter().copied().max().unwrap();
    let bp = bitpack_encode(&shifted, (32 - max.leading_zeros()) as u8, None, &mut ctx).unwrap();
    let for_bp = FoR::try_new(bp.into_array(), Scalar::from(min))
        .unwrap()
        .into_array();
    ALP::try_new_with_scale(for_bp, alp.scale(), alp.patches())
        .unwrap()
        .into_array()
}

#[divan::bench]
fn float_mult_estimate_f64(bencher: Bencher) {
    let input = make_f64_input(ENCODE_LEN);
    bencher
        .counter(ItemsCount::new(ENCODE_LEN))
        .with_inputs(|| (&input, SESSION.create_execution_ctx()))
        .bench_refs(|(input, ctx)| {
            divan::black_box(estimate_multiplier(input.as_view(), ctx).unwrap())
        });
}

#[divan::bench]
fn float_mult_adaptive_encode_f64(bencher: Bencher) {
    // Leave room for both scale searches in the CodSpeed simulation budget.
    let len = 4096;
    let input = make_f64_input(len);
    bencher
        .counter(ItemsCount::new(len))
        .with_inputs(|| (&input, SESSION.create_execution_ctx()))
        .bench_refs(|(input, ctx)| alp_encode_adaptive(input.as_view(), ctx).unwrap());
}

#[divan::bench]
fn float_mult_for_bp_decode_f64(bencher: Bencher) {
    let array = float_mult_for_bp_f64();
    bencher
        .counter(ItemsCount::new(DECODE_LEN))
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}

#[divan::bench]
fn float_mult_for_bp_decode_f32(bencher: Bencher) {
    let array = float_mult_for_bp_f32();
    bencher
        .counter(ItemsCount::new(DECODE_LEN))
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .bench_values(|(array, mut ctx)| array.execute::<PrimitiveArray>(&mut ctx).unwrap());
}

#[divan::bench]
fn float_mult_probe_f64(bencher: Bencher) {
    let array = float_mult_for_bp_f64();
    let rows = [0usize, 997, 2048, 8192, 16384, 32768, 49152, 65500];
    bencher
        .counter(ItemsCount::new(rows.len()))
        .with_inputs(|| (array.repeated_probe(), SESSION.create_execution_ctx()))
        .bench_refs(|(probe, ctx)| {
            for &index in &rows {
                divan::black_box(probe.execute_scalar(index, ctx).unwrap());
            }
        });
}
