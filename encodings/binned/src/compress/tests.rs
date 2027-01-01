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
use vortex_array::dtype::half::f16;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;

use super::check_residual_payload_len;
use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::test_session;

#[test]
fn residual_payload_limit_matches_u32_offsets_plus_slack() -> VortexResult<()> {
    check_residual_payload_len(0)?;
    check_residual_payload_len(16)?;
    #[cfg(target_pointer_width = "64")]
    {
        let max_len = (u32::MAX as usize) + 16;
        check_residual_payload_len(max_len)?;
        assert!(check_residual_payload_len(max_len + 1).is_err());
    }
    Ok(())
}

#[test]
fn reject_oversized_encoder_blocks() {
    let mut ctx = test_session().create_execution_ctx();
    let input = PrimitiveArray::from_iter([0u64, 42]);
    let opts = ByteOptions::pha().with_block_size(vortex_pivco::MAX_BYTE_BLOCK_SIZE + 1);
    assert!(Binned::encode_with_options(input.as_view(), opts, &mut ctx).is_err());
    assert!(Binned::encode_pow2_with_options(input.as_view(), opts, &mut ctx).is_err());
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

    // Slice across several blocks.
    let sliced = encoded.as_array().slice(5000..12_000)?;
    let expected_slice = prim.as_array().slice(5000..12_000)?;
    assert_arrays_eq!(sliced, expected_slice, &mut ctx);

    // Scalar access across blocks
    for idx in [0, 7, 100, 2047, 2048, 8191, 8192, 19_999] {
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
        ByteOptions::op_pha().with_block_size(crate::DEFAULT_BINNED_BLOCK_SIZE),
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
    let rows = u32::try_from(n)?;
    let take_idx: Vec<u32> = (0..200).map(|i| (i * 97) % rows).collect();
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
        ByteOptions::op_pha().with_block_size(crate::DEFAULT_BINNED_BLOCK_SIZE),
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
fn pow2_checks_the_entire_signed_input_and_ignores_null_payloads() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let mut values = vec![1_i16; 16_385];
    values[16_384] = i16::MAX;
    let input = PrimitiveArray::from_iter(values.iter().copied());
    let encoded = Binned::encode_pow2(input.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);

    values[16_383] = -1;
    let negative = PrimitiveArray::from_iter(values.iter().copied());
    let err = Binned::encode_pow2(negative.as_view(), &mut ctx).unwrap_err();
    assert!(err.to_string().contains("non-negative signed integers"));
    let validity = Validity::from_iter(values.iter().map(|&x| x >= 0));
    let nullable = PrimitiveArray::new(Buffer::from(values), validity);
    let encoded = Binned::encode_pow2(nullable.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), nullable.into_array(), &mut ctx);
    Ok(())
}

#[test]
fn pow2_accepts_only_nonnegative_i64_values() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let input = PrimitiveArray::from_iter([0_i64, 1, i64::MAX]);
    let encoded = Binned::encode_pow2(input.as_view(), &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);

    // The all-valid path borrows the i64 buffer. The nullable path must check
    // valid lanes even when a more negative value is hidden behind a null.
    let negative = PrimitiveArray::from_iter([0_i64, 1, i64::MIN]);
    let mixed = PrimitiveArray::new(
        Buffer::from(vec![i64::MIN, -1, i64::MAX]),
        Validity::from_iter([false, true, true]),
    );
    for (array, expected) in [(negative, i64::MIN), (mixed, -1)] {
        let err = Binned::encode_pow2(array.as_view(), &mut ctx).unwrap_err();
        let message = format!("non-negative signed integers, got {expected}");
        assert!(err.to_string().contains(&message));
    }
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
fn nullable_learned_widths_round_trip() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    macro_rules! round_trip {
        ($ty:ty) => {{
            let input = PrimitiveArray::from_option_iter(
                [
                    Some(<$ty>::MIN),
                    None,
                    Some(<$ty>::MAX),
                    Some(<$ty>::default()),
                ]
                .into_iter()
                .cycle()
                .take(257),
            );
            let encoded = Binned::encode(input.as_view(), &mut ctx)?;
            assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);
        }};
    }
    round_trip!(i8);
    round_trip!(i16);
    round_trip!(i32);
    round_trip!(i64);
    round_trip!(u8);
    round_trip!(u16);
    round_trip!(u32);
    round_trip!(u64);
    round_trip!(f16);
    round_trip!(f32);
    round_trip!(f64);
    Ok(())
}

#[test]
fn periodic_alternating_f64_learns_singleton_bins() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let vals: Vec<f64> = (0..32_768)
        .map(|i| if i % 2 == 0 { 1.0 } else { 2.0_f64.next_up() })
        .collect();
    let input = PrimitiveArray::from_iter(vals);
    let encoded = Binned::encode(input.as_view(), &mut ctx)?;
    // Both values land in singleton bins (ebits == 0), so no residual payload bytes are written
    // beyond the 16-byte trailing slack.
    assert!(encoded.raw_bits().len() <= 16);
    assert_arrays_eq!(encoded.into_array(), input.into_array(), &mut ctx);
    Ok(())
}
