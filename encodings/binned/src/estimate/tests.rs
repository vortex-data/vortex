// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::Binned;
use crate::BinnedIntStrategy;
use crate::estimate_int_binned_bpv;
use crate::estimate_learned_f32_bpv;
use crate::estimate_learned_f64_bpv;
use crate::test_session;

#[test]
fn reject_mismatched_sample_masks() {
    let integers = PrimitiveArray::from_iter(0..256i32);
    for mask in [Mask::from_iter([true, false]), Mask::new_true(257)] {
        assert!(estimate_int_binned_bpv(integers.as_view(), &mask).is_none());
        assert!(estimate_learned_f32_bpv(&[1.0; 256], &mask).is_none());
        assert!(estimate_learned_f64_bpv(&[1.0; 256], &mask).is_none());
    }
}

#[test]
fn sample_periodic_values_outside_the_first_run() {
    let n = 16_384;
    let input = PrimitiveArray::from_iter((0..n).map(|i| if i % 128 < 16 { 0i32 } else { -5 }));
    let mask = Mask::from_iter((0..n).map(|i| i % 128 >= 16));
    let estimate = estimate_int_binned_bpv(input.as_view(), &mask).unwrap();
    assert_eq!(estimate.strategy, BinnedIntStrategy::Explicit);
}

#[test]
fn binary_estimate_preserves_dictionary_cost() {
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

#[test]
fn select_bins_for_unsigned_and_signed_samples() {
    let n = 12_000usize;
    let i16_signed: Vec<i16> = (0i16..)
        .take(n)
        .map(|i| match i % 3 {
            0 => -10_000 + i % 64,
            1 => 0,
            _ => 10_000 + i % 64,
        })
        .collect();
    let prim_i16 = PrimitiveArray::new(Buffer::from(i16_signed), Validity::NonNullable);
    // Strategy estimator picks Pow2 on a power-of-2 geometric u32 column and Explicit on negative i16.
    let geom_u32: Vec<u32> = (0u32..)
        .take(n)
        .map(|i| {
            let bucket = i % 10;
            if bucket < 5 {
                0
            } else {
                let shift = bucket - 4;
                (1u32 << shift) + ((i / 10) & ((1u32 << shift) - 1))
            }
        })
        .collect();
    let prim_geom = PrimitiveArray::new(Buffer::from(geom_u32), Validity::NonNullable);
    let mask_all = Mask::new_true(n);
    let u32_est = estimate_int_binned_bpv(prim_geom.as_view(), &mask_all)
        .expect("u32 estimate should succeed");
    assert_eq!(u32_est.strategy, BinnedIntStrategy::Pow2);
    let i16_est = estimate_int_binned_bpv(prim_i16.as_view(), &mask_all)
        .expect("i16 estimate should succeed");
    assert_eq!(i16_est.strategy, BinnedIntStrategy::Explicit);
}

#[test]
fn estimated_and_actual_sizes_agree_on_periodic_alternating_f64() -> VortexResult<()> {
    let mut ctx = test_session().create_execution_ctx();
    let vals: Vec<f64> = (0..32_768)
        .map(|i| if i % 2 == 0 { 1.0 } else { 2.0_f64.next_up() })
        .collect();
    let mask = Mask::new_true(vals.len());
    let estimated_bpv = estimate_learned_f64_bpv(&vals, &mask).expect("estimate should succeed");
    let input = PrimitiveArray::from_iter(vals.iter().copied());
    let encoded = Binned::encode(input.as_view(), &mut ctx)?;
    let actual_bpv = (encoded.as_array().nbytes() * 8) as f64 / vals.len() as f64;
    assert!(
        (actual_bpv - estimated_bpv).abs() < 1.0,
        "estimated {estimated_bpv:.2} bpv vs actual {actual_bpv:.2} bpv"
    );
    Ok(())
}

#[test]
fn stratum_with_37_runs_does_not_collapse_rotation() {
    let n = 75_776usize;
    let stratum = 37 * 16;
    let mask = Mask::from_iter((0..n).map(|i| i % stratum >= 16));
    let floats: Vec<f64> = (0..17).cycle().take(n).map(f64::from).collect();
    assert!(estimate_learned_f64_bpv(&floats, &mask).is_some());

    let ints = PrimitiveArray::from_iter((0..17i32).cycle().take(n));
    assert!(estimate_int_binned_bpv(ints.as_view(), &mask).is_some());
}

#[test]
fn repeated_prices_keep_zero_width_bins_in_float_estimates() -> VortexResult<()> {
    // More prices than the old quantile budget, but each fits in its own bin.
    // Missing a price puts it in a gap spanning most of the mantissa.
    let mut ctx = test_session().create_execution_ctx();
    for n in [8192, 32_768] {
        let cents = (0..96u16).map(|i| 100 + i * 37 % 96).cycle().take(n);
        let prices: Vec<_> = cents.clone().map(|v| f64::from(v) / 100.0).collect();
        let mask = Mask::new_true(n);
        let estimate = estimate_learned_f64_bpv(&prices, &mask).expect("valid prices");
        let input = PrimitiveArray::from_iter(prices.iter().copied());
        let encoded = Binned::encode(input.as_view(), &mut ctx)?;
        let actual = (encoded.as_array().nbytes() * 8) as f64 / n as f64;
        assert!(
            (estimate - actual).abs() < 1.0,
            "estimated {estimate} vs {actual}"
        );

        let prices: Vec<_> = cents.map(|v| f32::from(v) / 100.0).collect();
        let estimate = estimate_learned_f32_bpv(&prices, &mask).expect("valid prices");
        let input = PrimitiveArray::from_iter(prices);
        let encoded = Binned::encode(input.as_view(), &mut ctx)?;
        let actual = (encoded.as_array().nbytes() * 8) as f64 / n as f64;
        assert!(
            (estimate - actual).abs() < 1.0,
            "estimated {estimate} vs {actual}"
        );
    }
    Ok(())
}
