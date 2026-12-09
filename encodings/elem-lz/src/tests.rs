// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use std::sync::LazyLock;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::assert_arrays_eq;
use vortex_array::buffer::BufferHandle;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::half::f16;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::ArrayChildren;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_pivco::Pivco;
use vortex_pivco::PivcoOptions;
use vortex_pivco_bytes::PivcoBytes;
use vortex_session::VortexSession;

use crate::ElemLZ;
use crate::ElemLZArray;
use crate::ElemLZArraySlotsExt;
use crate::ElemLZPlugin;
use crate::initialize;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    initialize(&session);
    vortex_pivco::initialize(&session);
    vortex_pivco_bytes::initialize(&session);
    session
});

struct VecChildren(Vec<ArrayRef>);

impl ArrayChildren for VecChildren {
    fn get(&self, index: usize, dtype: &DType, len: usize) -> VortexResult<ArrayRef> {
        let child = self.0[index].clone();
        assert_eq!(child.dtype(), dtype);
        assert_eq!(child.len(), len);
        Ok(child)
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

fn roundtrip_plugin(array: &ArrayRef) -> VortexResult<ArrayRef> {
    let serialized = ElemLZPlugin
        .serialize(array, &SESSION)?
        .expect("ElemLZPlugin must serialize ElemLZArray");
    let children = VecChildren(serialized.children);
    let buffers: Vec<BufferHandle> = serialized
        .buffers
        .into_iter()
        .map(BufferHandle::new_host)
        .collect();
    let parts = ArrayDeserialization {
        serialized_id: serialized.serialized_id,
        dtype: array.dtype(),
        len: array.len(),
        metadata: &serialized.metadata,
        buffers: &buffers,
        children: &children,
    };
    ElemLZPlugin.deserialize(parts, &SESSION)
}

fn check_roundtrip_prim(
    prim: PrimitiveArray,
    ctx: &mut vortex_array::ExecutionCtx,
) -> VortexResult<()> {
    let encoded = ElemLZ::encode(&prim, ctx)?;
    assert_arrays_eq!(encoded.clone().into_array(), prim.clone().into_array(), ctx);
    let rt = roundtrip_plugin(&encoded.into_array())?;
    assert_arrays_eq!(rt, prim.into_array(), ctx);
    Ok(())
}

#[test]
fn roundtrip_all_primitive_types() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Repeating patterns + RLE + unique elements for every primitive type.
    let pattern: Vec<usize> = (0..500)
        .map(|i| match i % 25 {
            0..=5 => 7,
            6..=12 => i % 3,
            13..=19 => (i / 25) % 4,
            _ => i,
        })
        .collect();

    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| v as u8)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| v as u16)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| v as u32)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| v as u64)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v as i8).wrapping_sub(50))),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v as i16) - 200)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v as i32) - 200)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v as i64) - 200)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(
            pattern
                .iter()
                .map(|&v| f16::from_f32((v % 17) as f32 * 0.5)),
        ),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v % 17) as f32 * 0.25)),
        &mut ctx,
    )?;
    check_roundtrip_prim(
        PrimitiveArray::from_iter(pattern.iter().map(|&v| (v % 17) as f64 * 0.125)),
        &mut ctx,
    )?;
    Ok(())
}

#[test]
fn edge_cases_empty_single_constant_rle_overlapping_chains() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Empty
    let empty = PrimitiveArray::new(Buffer::<u32>::empty(), Validity::NonNullable);
    let enc_empty = ElemLZ::encode(&empty, &mut ctx)?;
    assert_eq!(enc_empty.len(), 0);
    assert_arrays_eq!(enc_empty.clone().into_array(), empty.into_array(), &mut ctx);
    let rt_empty = roundtrip_plugin(&enc_empty.into_array())?;
    assert_eq!(rt_empty.len(), 0);

    // 1 element
    let single = PrimitiveArray::from_iter([42u64]);
    let enc_single = ElemLZ::encode(&single, &mut ctx)?;
    assert_arrays_eq!(
        enc_single.clone().into_array(),
        single.clone().into_array(),
        &mut ctx
    );
    assert_eq!(
        enc_single.into_array().execute_scalar(0, &mut ctx)?,
        Scalar::from(42u64)
    );

    // Constant (long RLE1 run > 300 elements to exercise extra_ml continuation bytes)
    let constant = PrimitiveArray::from_iter(vec![999i32; 1000]);
    let enc_const = ElemLZ::encode(&constant, &mut ctx)?;
    assert_eq!(enc_const.literals().len(), 1);
    assert_arrays_eq!(enc_const.into_array(), constant.into_array(), &mut ctx);

    // Overlapping periodic pattern (period 3, length 600 -> off == 3, ml >> off)
    let periodic: Vec<u32> = (0..600).map(|i| [10, 20, 30][i % 3]).collect();
    let periodic_prim = PrimitiveArray::from_iter(periodic);
    let enc_periodic = ElemLZ::encode(&periodic_prim, &mut ctx)?;
    assert!(enc_periodic.literals().len() <= 10);
    assert_arrays_eq!(
        enc_periodic.into_array(),
        periodic_prim.into_array(),
        &mut ctx
    );

    // Multi-hop lookback chains + u16 offset (> 255) + long literal run (> 270 unique elements)
    let mut chain: Vec<u32> = (0..400).collect(); // 400 unique literals (tests extra_ll > 255)
    // Repeat slices from > 300 elements ago (tests u16 offset + rep1)
    let block_a: Vec<u32> = (0..30).collect();
    chain.extend_from_slice(&block_a);
    chain.extend_from_slice(&[777, 888]);
    chain.extend_from_slice(&block_a);
    // Repeat from the first copy (multi-hop lookback)
    chain.extend_from_slice(&block_a);
    let chain_prim = PrimitiveArray::from_iter(chain);
    let enc_chain = ElemLZ::encode(&chain_prim, &mut ctx)?;
    assert!(enc_chain.literals().len() < chain_prim.len());
    assert_arrays_eq!(enc_chain.into_array(), chain_prim.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn nullable_arrays_and_slicing_and_scalar_at() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Mixed validity
    let values: Vec<i32> = (0..200).map(|i| (i / 5) * 10 + (i % 3)).collect();
    let mask_bits: BitBuffer = (0..200).map(|i| i % 7 != 0).collect();
    let prim = PrimitiveArray::new(Buffer::from(values), Validity::from(mask_bits));
    let enc = ElemLZ::encode(&prim, &mut ctx)?;
    assert_arrays_eq!(
        enc.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    // Slicing via SliceReduce (start, middle, nested)
    let s1 = ElemLZ::slice(enc.as_view(), 13..150)?.expect("ElemLZ SliceReduce must reduce");
    let p1 = prim.clone().into_array().slice(13..150)?;
    assert_arrays_eq!(s1, p1, &mut ctx);

    let s2 = ElemLZ::slice(s1.as_opt::<ElemLZ>().expect("ElemLZ"), 20..80)?
        .expect("ElemLZ SliceReduce must reduce nested slice");
    let p2 = p1.slice(20..80)?;
    assert_arrays_eq!(s2.clone(), p2.clone(), &mut ctx);

    // Plugin roundtrip of sliced nullable ElemLZArray
    let rt = roundtrip_plugin(&s2)?;
    assert_arrays_eq!(rt, p2.clone(), &mut ctx);

    // scalar_at on valid and null indices
    for idx in [0, 1, 5, 10, 59] {
        assert_eq!(
            s2.execute_scalar(idx, &mut ctx)?,
            p2.execute_scalar(idx, &mut ctx)?
        );
    }

    // AllInvalid
    let all_null = PrimitiveArray::new(Buffer::from(vec![1i64; 100]), Validity::AllInvalid);
    let enc_null = ElemLZ::encode(&all_null, &mut ctx)?;
    assert_arrays_eq!(enc_null.into_array(), all_null.into_array(), &mut ctx);

    // AllValid (nullable dtype)
    let all_valid = PrimitiveArray::new(Buffer::from(vec![7u16; 100]), Validity::AllValid);
    let enc_valid = ElemLZ::encode(&all_valid, &mut ctx)?;
    assert_arrays_eq!(enc_valid.into_array(), all_valid.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn compare_pushdown_all_operators_and_pivco_composition() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let mut rng = StdRng::seed_from_u64(0xE1E1_1277);

    // Construct a structured non-negative u32 array with RLE, periodic motifs, and random literals.
    let motifs: [&[u32]; 4] = [
        &[10, 20, 30, 40, 50],
        &[100, 100, 100, 100],
        &[5, 15, 25, 15, 5],
        &[1000, 2000, 3000],
    ];
    let mut raw = Vec::with_capacity(2048);
    while raw.len() < 2048 {
        let pick: u8 = rng.random_range(0..10);
        if pick < 7 {
            let m = motifs[rng.random_range(0..motifs.len())];
            raw.extend_from_slice(m);
        } else {
            raw.push(rng.random_range(0..5000));
        }
    }
    raw.truncate(2048);

    let mask_bits: BitBuffer = (0..2048).map(|i| i % 19 != 0).collect();
    let prim_nonnull = PrimitiveArray::new(Buffer::from(raw.clone()), Validity::NonNullable);
    let prim_nullable = PrimitiveArray::new(Buffer::from(raw), Validity::from(mask_bits));

    // Build ElemLZ(Pivco(literals)) with OrderPreserving PIVCO!
    let (lits_prim, lz_data) =
        ElemLZ::encode_parts(prim_nonnull.as_view(), &Validity::NonNullable, &mut ctx)?;
    let pivco_lits = Pivco::encode_with_options(&lits_prim, PivcoOptions::op_pha(), &mut ctx)?;
    let elem_lz_pivco: ElemLZArray = ElemLZ::try_new(
        prim_nonnull.dtype().clone(),
        prim_nonnull.len(),
        lz_data,
        pivco_lits.into_array(),
        Validity::NonNullable,
    )?;

    // Also test nullable ElemLZ(Pivco(literals)) and sliced ElemLZ(Pivco(literals)).
    let (lits_null, lz_data_null) = ElemLZ::encode_parts(
        prim_nullable.as_view(),
        &prim_nullable.validity()?,
        &mut ctx,
    )?;
    let pivco_lits_null = Pivco::encode_with_options(&lits_null, PivcoOptions::op_pha(), &mut ctx)?;
    let elem_lz_pivco_null = ElemLZ::try_new(
        prim_nullable.dtype().clone(),
        prim_nullable.len(),
        lz_data_null,
        pivco_lits_null.into_array(),
        prim_nullable.validity()?,
    )?;

    let ops = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];
    let probes = [0u32, 10, 25, 100, 1000, 4999, 999_999];

    for &op in &ops {
        for &probe in &probes {
            let rhs = ConstantArray::new(probe, prim_nonnull.len()).into_array();
            let got = elem_lz_pivco.clone().into_array().compare(
                rhs.clone(),
                op,
                CompareMode::TOTAL_ORDER,
            )?;
            let expected = prim_nonnull.clone().into_array().compare(
                rhs.clone(),
                op,
                CompareMode::TOTAL_ORDER,
            )?;
            assert_arrays_eq!(got, expected, &mut ctx);

            // Verify all-false / all-true short-circuit returns ConstantArray when probe is out of range.
            if probe == 999_999 && matches!(op, CompareOperator::Eq | CompareOperator::Gt) {
                let executed = got.execute::<ArrayRef>(&mut ctx)?;
                assert!(
                    executed.is::<Constant>() || executed.as_constant().is_some(),
                    "expected constant short-circuit for out-of-range probe"
                );
            }

            // Reversed operand order (Constant on LHS, ElemLZ on RHS).
            let got_rev = rhs.compare(
                elem_lz_pivco.clone().into_array(),
                op,
                CompareMode::TOTAL_ORDER,
            )?;
            let exp_rev = ConstantArray::new(probe, prim_nonnull.len())
                .into_array()
                .compare(
                    prim_nonnull.clone().into_array(),
                    op,
                    CompareMode::TOTAL_ORDER,
                )?;
            assert_arrays_eq!(got_rev, exp_rev, &mut ctx);

            // Nullable ElemLZ(Pivco(literals))
            let rhs_n = ConstantArray::new(probe, prim_nullable.len()).into_array();
            let got_n = elem_lz_pivco_null.clone().into_array().compare(
                rhs_n.clone(),
                op,
                CompareMode::TOTAL_ORDER,
            )?;
            let exp_n =
                prim_nullable
                    .clone()
                    .into_array()
                    .compare(rhs_n, op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(got_n, exp_n, &mut ctx);

            // Sliced ElemLZ(Pivco(literals))
            let sliced_enc = elem_lz_pivco.clone().into_array().slice(177..1503)?;
            let sliced_ref = prim_nonnull.clone().into_array().slice(177..1503)?;
            let rhs_s = ConstantArray::new(probe, sliced_enc.len()).into_array();
            let got_s = sliced_enc.compare(rhs_s.clone(), op, CompareMode::TOTAL_ORDER)?;
            let exp_s = sliced_ref.compare(rhs_s, op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(got_s, exp_s, &mut ctx);
        }
    }

    // Also test ElemLZ(PivcoBytes(literals)) for u8!
    let u8_vals: Vec<u8> = (0..1024)
        .map(|i| [1u8, 2, 3, 2, 1, 9, 9, 9][i % 8])
        .collect();
    let u8_prim = PrimitiveArray::from_iter(u8_vals);
    let (u8_lits, u8_lz) =
        ElemLZ::encode_parts(u8_prim.as_view(), &Validity::NonNullable, &mut ctx)?;
    let pb_lits = PivcoBytes::encode(u8_lits.as_view(), &mut ctx)?;
    let elem_lz_pb = ElemLZ::try_new(
        u8_prim.dtype().clone(),
        u8_prim.len(),
        u8_lz,
        pb_lits.into_array(),
        Validity::NonNullable,
    )?;
    assert_arrays_eq!(
        elem_lz_pb.clone().into_array(),
        u8_prim.clone().into_array(),
        &mut ctx
    );
    for &op in &ops {
        let rhs = ConstantArray::new(3u8, u8_prim.len()).into_array();
        let got =
            elem_lz_pb
                .clone()
                .into_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let exp = u8_prim
            .clone()
            .into_array()
            .compare(rhs, op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(got, exp, &mut ctx);
    }

    Ok(())
}

#[test]
fn compare_floats_special_values() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let vals = vec![
        -0.0f32,
        0.0,
        1.5,
        -0.0,
        0.0,
        1.5,
        f32::NAN,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
    ];
    let prim = PrimitiveArray::from_iter(vals);
    let enc = ElemLZ::encode(&prim, &mut ctx)?;
    assert_arrays_eq!(
        enc.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    for probe in [-0.0f32, 0.0, 1.5, f32::INFINITY, f32::NAN] {
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ] {
            let rhs = ConstantArray::new(probe, prim.len()).into_array();
            let got =
                enc.clone()
                    .into_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let exp = prim
                .clone()
                .into_array()
                .compare(rhs, op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(got, exp, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn property_random_distributions_roundtrip_and_compare() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ops = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];

    for seed in 0u64..24 {
        let mut rng = StdRng::seed_from_u64(0xCAFE_0000 + seed);
        let len: usize = rng.random_range(1..=1500);
        let mode = seed % 4;
        let mut vals = Vec::with_capacity(len);
        while vals.len() < len {
            match mode {
                0 => {
                    // RLE + random jumps
                    let v: i32 = rng.random_range(-500..500);
                    let run = rng.random_range(1..=20);
                    vals.extend(std::iter::repeat_n(v, run));
                }
                1 => {
                    // Repeating motifs with long offsets
                    let motif_len = rng.random_range(2..=12);
                    if vals.len() >= 20 && rng.random_bool(0.65) {
                        let start = rng.random_range(0..vals.len() - motif_len.min(vals.len()));
                        let take = motif_len.min(vals.len() - start);
                        let copy = vals[start..start + take].to_vec();
                        vals.extend_from_slice(&copy);
                    } else {
                        vals.push(rng.random_range(-10_000..10_000));
                    }
                }
                2 => {
                    // Small alphabet (high LZ77 + rep1 density)
                    vals.push(rng.random_range(0..6));
                }
                _ => {
                    // Mostly random (incompressible literals)
                    vals.push(rng.random());
                }
            }
        }
        vals.truncate(len);

        let validity = if seed % 3 == 0 {
            let bits: BitBuffer = (0..len).map(|_| rng.random_bool(0.85)).collect();
            Validity::from(bits)
        } else {
            Validity::NonNullable
        };

        let prim = PrimitiveArray::new(Buffer::from(vals.clone()), validity);
        let enc = ElemLZ::encode(&prim, &mut ctx)?;
        assert_arrays_eq!(
            enc.clone().into_array(),
            prim.clone().into_array(),
            &mut ctx
        );

        let rt = roundtrip_plugin(&enc.clone().into_array())?;
        assert_arrays_eq!(rt, prim.clone().into_array(), &mut ctx);

        let probe = vals[rng.random_range(0..len)];
        let op = ops[(seed as usize) % ops.len()];
        let rhs = ConstantArray::new(probe, len).into_array();
        let got = enc
            .into_array()
            .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let exp = prim
            .into_array()
            .compare(rhs, op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(got, exp, &mut ctx);
    }
    Ok(())
}

#[test]
fn pivco_compressed_sequence_buffers_roundtrip_and_compare() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Generate many sequences (> 500) with skewed token/offset distributions so PIVCO shrinks
    // sequence buffers by >= 10% and sets `compressed_buffers_mask != 0`.
    let mut vals = Vec::with_capacity(8192);
    for block in 0..512u32 {
        // 1 unique literal + 15-element match at rep1/u8 offset -> skewed tokens & off_kinds.
        vals.push(block.wrapping_mul(2654435761));
        for k in 0..15u32 {
            vals.push((k % 5) + 100);
        }
    }
    let prim = PrimitiveArray::from_iter(vals.clone());
    let enc = ElemLZ::encode(&prim, &mut ctx)?;
    assert_ne!(
        enc.data().compressed_buffers_mask(),
        0,
        "expected at least one sequence buffer to be PIVCO-compressed"
    );

    // Full execute roundtrip
    assert_arrays_eq!(
        enc.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    // Plugin serde roundtrip preserves compressed_buffers_mask and decodes identically
    let rt = roundtrip_plugin(&enc.clone().into_array())?;
    let rt_elem = rt.as_opt::<ElemLZ>().expect("expected ElemLZ after serde");
    assert_eq!(
        rt_elem.data().compressed_buffers_mask(),
        enc.data().compressed_buffers_mask()
    );
    assert_arrays_eq!(rt.clone(), prim.clone().into_array(), &mut ctx);

    // Slice + scalar_at + CompareKernel on PIVCO-compressed sequence buffers
    let sliced = ElemLZ::slice(rt_elem, 37..4099)?.expect("ElemLZ slice should succeed");
    assert_arrays_eq!(sliced, prim.clone().into_array().slice(37..4099)?, &mut ctx);

    let rhs = ConstantArray::new(102u32, vals.len()).into_array();
    let got = rt.compare(rhs.clone(), CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    let exp = prim
        .into_array()
        .compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(got, exp, &mut ctx);
    Ok(())
}

#[test]
fn overlapping_periodic_matches_decode_exact() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for period in [2usize, 3, 5, 7, 13] {
        let mut vals = Vec::with_capacity(2048);
        for i in 0..2048 {
            vals.push(((i % period) as u32) * 1000 + 7);
        }
        let prim = PrimitiveArray::from_iter(vals);
        check_roundtrip_prim(prim, &mut ctx)?;
    }
    Ok(())
}

#[test]
fn probe_elem_lz_fast_distinguishes_compressible_and_random() {
    let compressible: Vec<u32> = (0..1024).map(|i| ((i % 8) as u32) * 10_000 + 1).collect();
    let p_comp = crate::probe_elem_lz_fast(&compressible);
    assert!(p_comp.num_lits < 64);
    assert!(p_comp.num_matches >= 1);
    assert!(p_comp.matched_elems as f64 / p_comp.num_matches as f64 >= 2.5);

    let mut rng = StdRng::seed_from_u64(0x1234_5678);
    let random: Vec<u32> = (0..1024).map(|_| rng.random()).collect();
    let p_rand = crate::probe_elem_lz_fast(&random);
    assert_eq!(p_rand.num_lits, 1024);
    assert_eq!(p_rand.num_matches, 0);
}
