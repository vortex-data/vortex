// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reusable Hegel generators for arrays, validity, and masks.
//!
//! Downstream crates enable `vortex-array`'s `_test-harness-hegel` feature in `[dev-dependencies]`
//! and draw from these generators with `tc.draw(...)`. Dtype generators live in
//! [`crate::dtype::generate`].

use std::cmp::Ordering;

use half::f16;
use hegel::TestCase;
use hegel::generators as gs;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_mask::Mask;

use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinViewArray;
use crate::dtype::NativePType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_integer_ptype;
use crate::validity::Validity;

/// Generates a boolean pattern of exact length `len` mixing constant masks, single-bit pulses,
/// short-pattern cycling (for periodic/word-boundary coverage), and dense random draws.
#[hegel::composite]
pub fn bool_patterns(tc: &TestCase, len: usize) -> Vec<bool> {
    if len == 0 {
        return Vec::new();
    }

    match tc.draw(gs::integers::<u8>().max_value(4)) {
        0 => vec![true; len],
        1 => vec![false; len],
        2 => {
            let background = tc.draw(gs::booleans());
            let mut bits = vec![background; len];
            let pos = tc.draw(gs::integers::<usize>().max_value(len - 1));
            bits[pos] = !background;
            bits
        }
        3 => {
            let period = tc.draw(gs::integers::<usize>().min_value(1).max_value(len.min(8)));
            let pattern: Vec<bool> =
                tc.draw(gs::vecs(gs::booleans()).min_size(period).max_size(period));
            let phase = tc.draw(gs::integers::<usize>().max_value(period - 1));
            (0..len).map(|i| pattern[(i + phase) % period]).collect()
        }
        _ => tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len)),
    }
}

/// Generates a [`Mask`] of length `len` from [`bool_patterns`].
#[hegel::composite]
pub fn masks(tc: &TestCase, len: usize) -> Mask {
    Mask::from_iter(tc.draw(bool_patterns(len)))
}

/// Generates a [`Validity`] of length `len` matching `nullability`.
///
/// Nullable validity covers `AllValid`, `AllInvalid`, and [`bool_patterns`] bitmaps.
#[hegel::composite]
pub fn validities(tc: &TestCase, nullability: Nullability, len: usize) -> Validity {
    match nullability {
        Nullability::NonNullable => Validity::NonNullable,
        Nullability::Nullable => match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => Validity::AllValid,
            1 => Validity::AllInvalid,
            _ => Validity::from_iter(tc.draw(bool_patterns(len))),
        },
    }
}

/// Generates a length in `0..=max_len`, biased towards short arrays with occasional lengths past
/// one 64-element word and near `max_len`.
#[hegel::composite]
pub fn biased_lens(tc: &TestCase, max_len: usize) -> usize {
    if max_len <= 64 {
        tc.draw(gs::integers::<usize>().max_value(max_len))
    } else {
        match tc.draw(gs::integers::<u8>().max_value(9)) {
            0..=1 => tc.draw(
                gs::integers::<usize>()
                    .min_value(max_len.saturating_sub(64))
                    .max_value(max_len),
            ),
            2 => tc.draw(gs::integers::<usize>().min_value(65).max_value(max_len)),
            _ => tc.draw(gs::integers::<usize>().max_value(64)),
        }
    }
}

fn fill_clustered<T: Copy>(
    tc: &TestCase,
    len: usize,
    mut draw_one: impl FnMut(&TestCase) -> T,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }

    match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => {
            // Run clustering for RLE / frame-based encodings.
            let mut vals = Vec::with_capacity(len);
            while vals.len() < len {
                let value = draw_one(tc);
                let run_len = tc
                    .draw(gs::integers::<usize>().min_value(1).max_value(12))
                    .min(len - vals.len());
                vals.extend(std::iter::repeat_n(value, run_len));
            }
            vals
        }
        1 => {
            // Small-alphabet value clustering for dictionary / sparse encodings.
            let dict_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
            let alphabet: Vec<T> = (0..dict_len).map(|_| draw_one(tc)).collect();
            (0..len)
                .map(|_| alphabet[tc.draw(gs::integers::<usize>().max_value(dict_len - 1))])
                .collect()
        }
        _ => (0..len).map(|_| draw_one(tc)).collect(),
    }
}

fn draw_int_primitive<T: NativePType + gs::Integer + Ord + Copy>(
    tc: &TestCase,
    len: usize,
    validity: Validity,
) -> PrimitiveArray {
    let zero = T::default();
    let max_narrow = num_traits::cast::<u8, T>(63).vortex_expect("63 fits integer ptype");
    let narrow_range = tc.draw(gs::booleans());
    let mut vals = fill_clustered(tc, len, |tc| {
        if narrow_range {
            tc.draw(gs::integers::<T>().min_value(zero).max_value(max_narrow))
        } else {
            tc.draw(gs::integers::<T>())
        }
    });
    if tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        vals.sort_unstable();
    }
    PrimitiveArray::new(Buffer::from(vals), validity)
}

fn draw_float_primitive<T: NativePType + Copy>(
    tc: &TestCase,
    len: usize,
    validity: Validity,
    specials: &[T],
    draw_decimal: impl Fn(&TestCase) -> T,
    draw_any: impl Fn(&TestCase) -> T,
    cmp: fn(&T, &T) -> Ordering,
) -> PrimitiveArray {
    let mut vals = fill_clustered(tc, len, |tc| {
        match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => tc.draw(gs::sampled_from(specials)),
            1..=2 => draw_decimal(tc),
            _ => draw_any(tc),
        }
    });
    if tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        vals.sort_by(cmp);
    }
    PrimitiveArray::new(Buffer::from(vals), validity)
}

/// Generates a [`PrimitiveArray`] with a [`PType`] sampled from `ptypes` and a length from
/// [`biased_lens`].
///
/// Covers edge/finite/NaN floats, narrow and full-range integers, run and small-alphabet value
/// clustering, occasional sorting, and [`validities`] of either nullability.
#[hegel::composite]
pub fn primitive_arrays(tc: &TestCase, ptypes: &[PType], max_len: usize) -> PrimitiveArray {
    let ptype = tc.draw(gs::sampled_from(ptypes));
    let len = tc.draw(biased_lens(max_len));
    let validity = tc.draw(validities(tc.draw(gs::default::<Nullability>()), len));
    let tc = &tc;

    match ptype {
        PType::F16 => draw_float_primitive(
            tc,
            len,
            validity,
            &[
                f16::from_f32(0.0),
                f16::from_f32(-0.0),
                f16::from_bits(1),
                -f16::from_bits(1),
                f16::MIN_POSITIVE,
                -f16::MIN_POSITIVE,
                f16::MIN,
                f16::MAX,
                f16::INFINITY,
                f16::NEG_INFINITY,
                f16::NAN,
                f16::from_bits(0xfe00),
            ],
            |tc| {
                let mantissa = tc.draw(gs::integers::<i16>().min_value(-1_000).max_value(1_000));
                f16::from_f32(f32::from(mantissa) / 100.0)
            },
            |tc| f16::from_bits(tc.draw(gs::integers::<u16>())),
            f16::total_cmp,
        ),
        PType::F32 => draw_float_primitive(
            tc,
            len,
            validity,
            &[
                0.0,
                -0.0,
                f32::from_bits(1),
                -f32::from_bits(1),
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                f32::MIN,
                f32::MAX,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::from_bits(0xffc0_0000),
            ],
            |tc| {
                let mantissa = tc.draw(gs::integers::<i16>().min_value(-10_000).max_value(10_000));
                f32::from(mantissa) / 100.0
            },
            |tc| tc.draw(gs::floats::<f32>()),
            f32::total_cmp,
        ),
        PType::F64 => draw_float_primitive(
            tc,
            len,
            validity,
            &[
                0.0,
                -0.0,
                f64::from_bits(1),
                -f64::from_bits(1),
                f64::MIN_POSITIVE,
                -f64::MIN_POSITIVE,
                f64::MIN,
                f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::from_bits(0xfff8_0000_0000_0000),
            ],
            |tc| {
                let mantissa = tc.draw(gs::integers::<i16>().min_value(-10_000).max_value(10_000));
                f64::from(mantissa) / 100.0
            },
            |tc| tc.draw(gs::floats::<f64>()),
            f64::total_cmp,
        ),
        _ => match_each_integer_ptype!(ptype, |T| { draw_int_primitive::<T>(tc, len, validity) }),
    }
}

/// Generates a UTF-8 or binary [`VarBinViewArray`] with a length from [`biased_lens`].
///
/// Mixes empty, inline (`<= 12` bytes), and out-of-line (`> 12` bytes) values with run/dictionary
/// clustering, occasional sorting, and [`validities`] of either nullability.
#[hegel::composite]
pub fn varbinview_arrays(tc: &TestCase, is_binary: bool, max_len: usize) -> VarBinViewArray {
    const SAMPLES: [&str; 7] = [
        "",
        "a",
        "short",
        "short_inline",
        "a_longer_string_that_exceeds_inline_limit",
        "another_very_long_string_with_repeated_content_repeated_content",
        "utf8_日本語_🚀_long_payload",
    ];
    let len = tc.draw(biased_lens(max_len));
    let mut values = fill_clustered(tc, len, |tc| tc.draw(gs::sampled_from(&SAMPLES)));
    if tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
        values.sort_unstable();
    }

    if !tc.draw(gs::booleans()) {
        return if is_binary {
            VarBinViewArray::from_iter_bin(values.iter().map(|s| s.as_bytes()))
        } else {
            VarBinViewArray::from_iter_str(values)
        };
    }

    let valid_bits = tc.draw(bool_patterns(len));
    if is_binary {
        VarBinViewArray::from_iter_nullable_bin(
            values
                .iter()
                .zip(valid_bits)
                .map(|(s, valid)| valid.then_some(s.as_bytes())),
        )
    } else {
        VarBinViewArray::from_iter_nullable_str(
            values
                .iter()
                .zip(valid_bits)
                .map(|(&s, valid)| valid.then_some(s)),
        )
    }
}
