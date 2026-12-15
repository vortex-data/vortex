// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::arrays::PrimitiveArray;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_mask::Mask;

use crate::BinnedIntStrategy;
use crate::estimate_int_binned_bpv;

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
    let i16_signed: Vec<i16> = (0..n)
        .map(|i| match i % 3 {
            0 => -10_000 + (i % 64) as i16,
            1 => 0,
            _ => 10_000 + (i % 64) as i16,
        })
        .collect();
    let prim_i16 = PrimitiveArray::new(Buffer::from(i16_signed), Validity::NonNullable);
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
    let mask_all = Mask::new_true(n);
    let u32_est = estimate_int_binned_bpv(prim_geom.as_view(), &mask_all)
        .expect("u32 estimate should succeed");
    assert_eq!(u32_est.strategy, BinnedIntStrategy::Pow2);
    let i16_est = estimate_int_binned_bpv(prim_i16.as_view(), &mask_all)
        .expect("i16 estimate should succeed");
    assert_eq!(i16_est.strategy, BinnedIntStrategy::Explicit);
}
