// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::Binned;
use super::BinnedData;
use super::empty_aligned_u32;
use crate::Pivco;

fn test_session() -> VortexSession {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
}

#[test]
fn test_binned_f64_roundtrip_specials_and_nulls() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();

    let mut vals = Vec::with_capacity(20_000);
    let mut valid = Vec::with_capacity(20_000);
    for i in 0..20_000usize {
        let v = match i % 20 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            5..=9 => (i as f64) * 0.123456789 - 500.0,
            _ => 42.0,
        };
        vals.push(v);
        valid.push(i % 7 != 0);
    }
    let prim = PrimitiveArray::new(Buffer::from(vals), Validity::from_iter(valid));
    let encoded = Binned::encode(prim.as_view(), &mut ctx)?;
    assert_arrays_eq!(
        encoded.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    // Slice across block boundary (8192)
    let sliced = encoded.as_array().slice(5000..12_000)?;
    let expected_slice = prim.as_array().slice(5000..12_000)?;
    assert_arrays_eq!(sliced, expected_slice, &mut ctx);

    // Scalar access across blocks
    for idx in [0, 7, 100, 8191, 8192, 19_999] {
        let actual = encoded.as_array().execute_scalar(idx, &mut ctx)?;
        let expected = prim.as_array().execute_scalar(idx, &mut ctx)?;
        assert_eq!(actual, expected, "scalar_at mismatch at {idx}");
    }
    Ok(())
}

#[test]
fn test_binned_f32_quantized_and_compare() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();

    let vals: Vec<f32> = (0..18_000)
        .map(|i| {
            if i % 3 == 0 {
                0.0f32
            } else {
                (i % 500) as f32 * 0.25 - 50.0
            }
        })
        .collect();
    let prim = PrimitiveArray::new(Buffer::from(vals), Validity::NonNullable);
    let encoded = Binned::encode(prim.as_view(), &mut ctx)?;
    assert_arrays_eq!(
        encoded.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    let rhs = ConstantArray::new(Scalar::from(10.5f32), prim.len()).into_array();
    for op in [
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ] {
        let actual = encoded
            .as_array()
            .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let expected = prim
            .as_array()
            .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }
    Ok(())
}

/// Regression test for Critical #1 (continuous nullable f64 where modal bin has `ebits > 0`)
/// and Critical #4 (Compare with `c_ord < lowers[0]` preserving nulls + `eb == 0 && rem_thresh > 0`).
#[test]
fn test_binned_nullable_continuous_and_compare_edge_cases() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();

    let n = 20_000usize;
    let vals: Vec<f64> = (0..n)
        .map(|i| {
            if i % 5 == 0 {
                100.0 // singleton heavy-hitter at top
            } else {
                10.0 + (i as f64) * 0.00137 // continuous values -> modal bin has ebits > 0
            }
        })
        .collect();
    let valid: Vec<bool> = (0..n).map(|i| i % 4 != 1).collect();
    let prim = PrimitiveArray::new(Buffer::from(vals), Validity::from_iter(valid));
    let encoded = Binned::encode(prim.as_view(), &mut ctx)?;
    assert_arrays_eq!(
        encoded.clone().into_array(),
        prim.clone().into_array(),
        &mut ctx
    );

    // c_ord < lowers[0] with nulls (must preserve NULLs!) AND c_ord > singleton top bin (rem_thresh > 0)
    for thresh in [1.0f64, 200.0f64] {
        let rhs = ConstantArray::new(Scalar::from(thresh), n).into_array();
        for op in [
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ] {
            let actual = encoded
                .as_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected = prim
                .as_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }
    Ok(())
}

/// Regression test for Critical #2 (sparse valid rows that strided sample misses).
#[test]
fn test_binned_sparse_valid_rows_missed_by_sample() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();

    let n = 40_000usize;
    let mut vals = vec![0.0f64; n];
    let mut valid = vec![false; n];
    vals[1] = 1.25;
    vals[2] = 999.5;
    valid[1] = true;
    valid[2] = true;
    let prim = PrimitiveArray::new(Buffer::from(vals), Validity::from_iter(valid));
    let encoded = Binned::encode(prim.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), prim.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn test_binned_i64_u64_compare_take_filter() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let n = 20_000usize;

    // Signed i64 with extremes + clusters + nulls
    let vals_i64: Vec<i64> = (0..n)
        .map(|i| match i % 10 {
            0 => i64::MIN,
            1 => i64::MAX,
            2..=5 => -500 + (i as i64 % 300),
            _ => 1_000_000 + (i as i64 % 1024),
        })
        .collect();
    let valid: Vec<bool> = (0..n).map(|i| i % 11 != 0).collect();
    let prim_i64 = PrimitiveArray::new(Buffer::from(vals_i64), Validity::from_iter(valid));
    let enc_i64 = Binned::encode_with_options(
        prim_i64.as_view(),
        crate::ByteOptions::op_pha().with_block_size(super::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        enc_i64.clone().into_array(),
        prim_i64.clone().into_array(),
        &mut ctx
    );

    // Compare pushdown on i64 across negative, positive, and extreme thresholds
    for thresh in [i64::MIN, -400i64, 0i64, 1_000_500i64, i64::MAX] {
        let rhs = ConstantArray::new(Scalar::from(thresh), n).into_array();
        for op in [
            CompareOperator::Lt,
            CompareOperator::Lte,
            CompareOperator::Gt,
            CompareOperator::Gte,
        ] {
            let actual = enc_i64
                .as_array()
                .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected =
                prim_i64
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    // Sparse Take (1%) with unsorted + duplicate indices
    let take_idx: Vec<u32> = (0..200).map(|i| ((i * 97) % n) as u32).collect();
    let take_arr = PrimitiveArray::new(Buffer::from(take_idx), Validity::NonNullable).into_array();
    let actual_take = enc_i64.as_array().take(take_arr.clone())?;
    let expected_take = prim_i64.as_array().take(take_arr)?;
    assert_arrays_eq!(actual_take, expected_take, &mut ctx);

    // Sparse Filter (2%)
    let mask = vortex_mask::Mask::from_indices(n, (0..n).step_by(50));
    let actual_filt = enc_i64.as_array().filter(mask.clone())?;
    let expected_filt = prim_i64.as_array().filter(mask)?;
    assert_arrays_eq!(actual_filt, expected_filt, &mut ctx);

    // Unsigned u64 with 4 clusters + u64::MAX
    let vals_u64: Vec<u64> = (0..n)
        .map(|i| match i % 4 {
            0 => 0,
            1 => 1_700_000_000_000 + (i as u64 % 4096),
            2 => 1_700_500_000_000 + (i as u64 % 4096),
            _ => u64::MAX,
        })
        .collect();
    let prim_u64 = PrimitiveArray::new(Buffer::from(vals_u64), Validity::NonNullable);
    let enc_u64 = Binned::encode_with_options(
        prim_u64.as_view(),
        crate::ByteOptions::op_pha().with_block_size(super::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        enc_u64.clone().into_array(),
        prim_u64.clone().into_array(),
        &mut ctx
    );
    let rhs_u64 = ConstantArray::new(Scalar::from(1_700_000_002_000u64), n).into_array();
    let actual_gt = enc_u64.as_array().compare(
        rhs_u64.clone(),
        CompareOperator::Gt,
        CompareMode::TOTAL_ORDER,
    )?;
    let expected_gt =
        prim_u64
            .as_array()
            .compare(rhs_u64, CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual_gt, expected_gt, &mut ctx);
    Ok(())
}

#[test]
#[expect(clippy::cognitive_complexity)]
fn unified_pow2_and_explicit_all_int_widths_and_wire_roundtrip() -> VortexResult<()> {
    use prost::Message;
    use vortex_array::ArrayDeserialization;
    use vortex_array::ArrayPlugin;
    use vortex_array::buffer::BufferHandle;

    use super::BinnedIntStrategy;
    use super::BinnedMetadata;
    use super::estimate_int_binned_bpv;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let n = 12_000usize;

    // 1. Implicit Pow2 on skewed-zero u32 and non-negative nullable i32.
    let u32_vals: Vec<u32> = (0..n)
        .map(|i| match i % 10 {
            0..=5 => 0,
            6..=7 => (i % 8) as u32,
            8 => (i % 1024) as u32,
            _ => (i * 13) as u32,
        })
        .collect();
    let prim_u32 = PrimitiveArray::new(Buffer::from(u32_vals), Validity::NonNullable);
    let enc_pow2 = Binned::encode_pow2_with_options(
        prim_u32.as_view(),
        crate::ByteOptions::op_pha().with_block_size(super::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert!(enc_pow2.data().is_pow2_table());
    assert_arrays_eq!(
        enc_pow2.clone().into_array(),
        prim_u32.clone().into_array(),
        &mut ctx
    );

    // Wire roundtrip verifies pow2_table == true with 0 explicit table bytes and trailing-children tolerance.
    let ser = Binned
        .serialize(&enc_pow2.clone().into_array(), &session)?
        .expect("Binned serializes pow2");
    let meta = BinnedMetadata::decode(ser.metadata.as_slice())?;
    assert!(meta.pow2_table);
    assert!(meta.lowers.is_empty() && meta.ebits.is_empty());
    let mut children = ser.children.to_vec();
    children.push(PrimitiveArray::from_iter([0u8; 4]).into_array());
    let buffers: Vec<BufferHandle> = ser
        .buffers
        .iter()
        .cloned()
        .map(BufferHandle::new_host)
        .collect();
    let rebuilt = Binned.deserialize(
        ArrayDeserialization::new(
            ser.serialized_id,
            prim_u32.dtype(),
            n,
            &ser.metadata,
            &buffers,
            &children,
        ),
        &session,
    )?;
    assert_arrays_eq!(rebuilt, prim_u32.clone().into_array(), &mut ctx);

    // Slice + wire trim roundtrip on Pow2.
    let sliced = enc_pow2.as_array().slice(1_000..9_500)?;
    assert_arrays_eq!(sliced, prim_u32.as_array().slice(1_000..9_500)?, &mut ctx);

    // Non-negative nullable i32 with Pow2 + negative constant compare shortcut.
    let i32_nonneg: Vec<Option<i32>> = (0..n)
        .map(|i| (i % 13 != 0).then_some((i % 2048) as i32))
        .collect();
    let prim_i32_nn = PrimitiveArray::from_option_iter(i32_nonneg);
    let enc_i32_pow2 = Binned::encode_pow2_with_options(
        prim_i32_nn.as_view(),
        crate::ByteOptions::op_pha().with_block_size(super::DEFAULT_BINNED_BLOCK_SIZE),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        enc_i32_pow2.clone().into_array(),
        prim_i32_nn.clone().into_array(),
        &mut ctx
    );
    for thresh in [-5i32, 0, 500, 3000] {
        let rhs = ConstantArray::new(Scalar::from(thresh), n).into_array();
        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Lt,
            CompareOperator::Gt,
        ] {
            let actual =
                enc_i32_pow2
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            let expected =
                prim_i32_nn
                    .as_array()
                    .compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
    }

    // Negative signed integers must be rejected by encode_pow2 and handled by Explicit DP.
    let i16_signed: Vec<i16> = (0..n)
        .map(|i| match i % 3 {
            0 => -10_000 + (i % 64) as i16,
            1 => 0,
            _ => 10_000 + (i % 64) as i16,
        })
        .collect();
    let prim_i16 = PrimitiveArray::new(Buffer::from(i16_signed), Validity::NonNullable);
    assert!(Binned::encode_pow2(prim_i16.as_view(), &mut ctx).is_err());
    let enc_i16 = Binned::encode(prim_i16.as_view(), &mut ctx)?;
    assert!(!enc_i16.data().is_pow2_table());
    assert_arrays_eq!(
        enc_i16.into_array(),
        prim_i16.clone().into_array(),
        &mut ctx
    );

    // Strategy estimator picks Pow2 on a power-of-2 geometric u32 column and Explicit on negative i16.
    let geom_u32: Vec<u32> = (0..n)
        .map(|i| {
            let bucket = (i % 10) as u32;
            if bucket < 5 {
                0
            } else {
                let shift = bucket - 4;
                (1u32 << shift) + (((i / 10) as u32) & ((1u32 << shift) - 1))
            }
        })
        .collect();
    let prim_geom = PrimitiveArray::new(Buffer::from(geom_u32), Validity::NonNullable);
    let mask_all = vortex_mask::Mask::new_true(n);
    let u32_est = estimate_int_binned_bpv(prim_geom.as_view(), &mask_all)
        .expect("u32 estimate should succeed");
    assert_eq!(u32_est.strategy, BinnedIntStrategy::Pow2);
    let i16_est = estimate_int_binned_bpv(prim_i16.as_view(), &mask_all)
        .expect("i16 estimate should succeed");
    assert_eq!(i16_est.strategy, BinnedIntStrategy::Explicit);

    // Pow2 max_ebits == 0 ({0, 1}) fast path with empty raw_bits.
    let binary_u16: Vec<u16> = (0..2_048).map(|i| (i % 2) as u16).collect();
    let prim_bin = PrimitiveArray::new(Buffer::from(binary_u16), Validity::NonNullable);
    let enc_bin = Binned::encode_pow2(prim_bin.as_view(), &mut ctx)?;
    assert_eq!(enc_bin.data().max_ebits(), 0);
    assert!(enc_bin.data().raw_bits().is_empty());
    assert_arrays_eq!(enc_bin.into_array(), prim_bin.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn pow2_checks_all_signed_values_and_ignores_null_payloads() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let mut values = vec![1_i64; 16_385];
    values[16_384] = i64::MAX;
    let input = PrimitiveArray::from_iter(values.iter().copied());
    let encoded = Binned::encode_pow2(input.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);

    values[16_383] = -1;
    let negative = PrimitiveArray::from_iter(values.iter().copied());
    assert!(Binned::encode_pow2(negative.as_view(), &mut ctx).is_err());
    let validity = Validity::from_iter(values.iter().map(|&x| x >= 0));
    let nullable = PrimitiveArray::new(Buffer::from(values), validity);
    let encoded = Binned::encode_pow2(nullable.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), nullable.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn narrow_integers_validate_only_non_null_rows() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let mut values = vec![1_i16; 16_385];
    values[16_383] = -1;
    values[16_384] = i16::MAX;
    let negative = PrimitiveArray::from_iter(values.iter().copied());
    assert!(Binned::encode_pow2(negative.as_view(), &mut ctx).is_err());

    for valid in [16_383, 16_384] {
        let validity = Validity::from_iter((0..values.len()).map(|i| i == valid));
        let input = PrimitiveArray::new(Buffer::copy_from(&values), validity);
        let encoded = Binned::encode(input.as_view(), &mut ctx)?;
        assert_arrays_eq!(encoded.into_array(), input.clone().into_array(), &mut ctx);
        let pow2 = Binned::encode_pow2(input.as_view(), &mut ctx);
        if valid == 16_383 {
            assert!(pow2.is_err());
        } else {
            assert_arrays_eq!(pow2?.into_array(), input.into_array(), &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn pow2_i64_slice_preserves_signed_type_and_nulls() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let values = [Some(i64::MAX), None, Some(0), Some(1023)];
    let input = PrimitiveArray::from_option_iter(values.into_iter().cycle().take(300));
    let encoded = Binned::encode_pow2_with_options(
        input.as_view(),
        crate::ByteOptions::pha().with_block_size(64),
        &mut ctx,
    )?;
    assert_arrays_eq!(
        encoded.as_array().slice(3..299)?,
        input.as_array().slice(3..299)?,
        &mut ctx
    );
    Ok(())
}

#[test]
fn raw_pivco_tail_block_non_multiple_of_four_roundtrips() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    // High-entropy values force the last `Pivco` bin_ids block to be stored raw.
    // Lengths not divisible by 4 test that `for_each_block` truncates 4-byte raw block padding
    // to `view.block_len(block)` before 4-way unpacking.
    for len in [1_001usize, 1_002, 1_003, 8_192 + 1_002] {
        let mut rng = StdRng::seed_from_u64(len as u64);
        let vals: Vec<u16> = (0..len).map(|_| rng.random::<u16>()).collect();
        let prim = PrimitiveArray::new(Buffer::from(vals), Validity::NonNullable);
        let enc_exp = Binned::encode(prim.as_view(), &mut ctx)?;
        assert_arrays_eq!(enc_exp.into_array(), prim.clone().into_array(), &mut ctx);
        let enc_pow2 = Binned::encode_pow2(prim.as_view(), &mut ctx)?;
        assert_arrays_eq!(enc_pow2.into_array(), prim.into_array(), &mut ctx);
    }
    Ok(())
}

#[test]
fn undefined_ids_fail_scalar_and_batch_reads() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    for pow2 in [false, true] {
        let data = if pow2 {
            BinnedData::try_new_pow2(0, 8192, 0, empty_aligned_u32(), empty_aligned_u32())?
        } else {
            BinnedData::try_new(
                0,
                8192,
                0,
                vec![42].into(),
                vec![0].into(),
                empty_aligned_u32(),
                empty_aligned_u32(),
            )?
        };
        let ids = PrimitiveArray::from_iter([0u8, if pow2 { 2 } else { 1 }]);
        let packed = Pivco::encode_with_options(
            ids.as_view(),
            crate::ByteOptions::ph().with_block_size(8192),
            &mut ctx,
        )?;
        for child in [ids.clone().into_array(), packed.into_array()] {
            let array = Binned::try_new(
                ids.dtype().clone(),
                2,
                data.clone(),
                child,
                Validity::NonNullable,
            )?
            .into_array();
            assert!(array.execute_scalar(0, &mut ctx).is_ok());
            assert!(array.execute_scalar(1, &mut ctx).is_err());
            assert!(array.execute::<PrimitiveArray>(&mut ctx).is_err());
        }
    }
    Ok(())
}

#[test]
fn scalar_residuals_in_partial_quads() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    for len in 9..=11 {
        let input = PrimitiveArray::from_iter((0..len).map(|i| 1000u64 + i as u64 * 321));
        let array = Binned::encode_pow2(input.as_view(), &mut ctx)?;
        for i in 0..len {
            assert_eq!(
                array.as_array().execute_scalar(i, &mut ctx)?,
                input.as_array().execute_scalar(i, &mut ctx)?
            );
        }
    }
    Ok(())
}

#[test]
fn sparse_gather_on_sliced_blocks() -> VortexResult<()> {
    use vortex_array::arrays::dict::TakeExecute;
    use vortex_array::arrays::filter::FilterKernel;
    use vortex_array::arrays::slice::SliceReduce;
    use vortex_mask::Mask;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = PrimitiveArray::new(
        Buffer::from_iter((0..40_003u64).map(|i| i * 197)),
        Validity::from_iter((0..40_003).map(|i| i % 7 != 0)),
    );
    let range = 9_001..40_003;
    let expected = input.as_array().slice(range.clone())?;
    let last = expected.len() - 1;
    let mask = Mask::from_indices(expected.len(), [0, 1, 2, last]);
    let indices = PrimitiveArray::new(
        Buffer::from(vec![last as i64, 1, -1, 0, 1, 2]),
        Validity::from_iter([true, true, false, true, true, true]),
    )
    .into_array();
    for encoded in [
        Binned::encode(input.as_view(), &mut ctx)?,
        Binned::encode_pow2(input.as_view(), &mut ctx)?,
    ] {
        let sliced = Binned::slice(encoded.as_view(), range.clone())?.unwrap();
        let view = sliced.as_opt::<Binned>().unwrap();
        let filtered = Binned::filter(view, &mask, &mut ctx)?.unwrap();
        assert_arrays_eq!(filtered, expected.filter(mask.clone())?, &mut ctx);
        let taken = Binned::take(view, &indices, &mut ctx)?.unwrap();
        assert_arrays_eq!(taken, expected.take(indices.clone())?, &mut ctx);
        let bad = PrimitiveArray::from_iter([-1i64]).into_array();
        assert!(Binned::take(view, &bad, &mut ctx).is_err());
    }
    Ok(())
}

#[test]
fn compare_sliced_boundary_bins_without_fallback() -> VortexResult<()> {
    use CompareOperator::Eq;
    use CompareOperator::Gt;
    use CompareOperator::Gte;
    use CompareOperator::Lt;
    use CompareOperator::Lte;
    use CompareOperator::NotEq;
    use vortex_array::arrays::slice::SliceReduce;
    use vortex_array::scalar_fn::builtin::compare::CompareKernel;

    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let values = [0i32, 1, 2, 4, 5, 7, 127, 1023, 1024, 1025, 65_537];
    let input = PrimitiveArray::new(
        Buffer::from_iter(values.into_iter().cycle().take(19003)),
        Validity::from_iter((0..19003).map(|i| i % 9 != 0)),
    );
    let opts = crate::ByteOptions::op_pha().with_block_size(8192);
    let expected = input.as_array().slice(103..19003)?;
    for encoded in [
        Binned::encode_with_options(input.as_view(), opts, &mut ctx)?,
        Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx)?,
    ] {
        let sliced = Binned::slice(encoded.as_view(), 103..19003)?.unwrap();
        for value in [-1i32, 0, 1, 4, 5, 6, 7, 1025, 65_537, 100_000] {
            let rhs = ConstantArray::new(Scalar::from(value), sliced.len()).into_array();
            for op in [Eq, NotEq, Lt, Lte, Gt, Gte] {
                let actual =
                    Binned::compare(sliced.as_opt::<Binned>().unwrap(), &rhs, op, &mut ctx)?
                        .unwrap();
                let want = expected.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
                assert_arrays_eq!(actual, want, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn binary_estimate_preserves_dictionary_cost() {
    use vortex_mask::Mask;

    use super::BinnedIntStrategy;
    use super::estimate_int_binned_bpv;

    let n = 16_384;
    let values = PrimitiveArray::from_iter((0..n).map(|i| [0i32, 1, -1, 0][i % 4]));
    for (valid, expected) in [
        ([true, true, false, true], 1.0 + 64.0 / 16_384.0),
        ([false, true, false, false], 32.0 / 16_384.0),
    ] {
        let mask = Mask::from_iter(valid.into_iter().cycle().take(n));
        let est = estimate_int_binned_bpv(values.as_view(), &mask).unwrap();
        assert_eq!(est.strategy, BinnedIntStrategy::Pow2);
        assert_eq!(est.dict_bpv, Some(expected));
    }
    let signed = estimate_int_binned_bpv(values.as_view(), &Mask::new_true(n)).unwrap();
    assert_eq!(signed.strategy, BinnedIntStrategy::Explicit);
}
