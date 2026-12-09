// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
