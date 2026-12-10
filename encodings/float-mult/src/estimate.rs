// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Multiplier base estimation for [`FloatMult`](crate::FloatMult).

use vortex_array::ArrayView;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::PType;
use vortex_utils::aliases::hash_set::HashSet;

use crate::array::narrow_f32;
use crate::array::split_f32;
use crate::array::split_f64;

const MIN_ANALYSIS_VALUES: usize = 32;

/// Estimate a common multiplier base from a bounded canonical float sample.
pub fn estimate_float_mult_base(array: ArrayView<'_, Primitive>) -> Option<f64> {
    match array.ptype() {
        PType::F32 => estimate_base(
            &array
                .as_slice::<f32>()
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>(),
            u32::BITS,
        )
        .map(|base| f64::from(narrow_f32(base))),
        PType::F64 => estimate_base(array.as_slice::<f64>(), u64::BITS),
        _ => None,
    }
}

/// Estimate a base that produces zero ULP adjustments for every sampled value.
pub fn estimate_float_mult_constant_base(array: ArrayView<'_, Primitive>) -> Option<f64> {
    let values = match array.ptype() {
        PType::F32 => array
            .as_slice::<f32>()
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>(),
        PType::F64 => array.as_slice::<f64>().to_vec(),
        _ => return None,
    };
    let finite = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    if finite.len() < MIN_ANALYSIS_VALUES {
        return None;
    }
    match array.ptype() {
        PType::F32 => constant_candidate_bases_f32(&finite)
            .into_iter()
            .filter_map(|base| {
                constant_score_f32(&finite, narrow_f32(base)).map(|score| (score, base))
            })
            .filter(|(score, _)| *score + 2 < u32::BITS)
            .min_by(|(left_score, left_base), (right_score, right_base)| {
                left_score
                    .cmp(right_score)
                    .then_with(|| right_base.total_cmp(left_base))
            })
            .map(|(_, base)| f64::from(narrow_f32(base))),
        PType::F64 => constant_candidate_bases_f64(&finite)
            .into_iter()
            .filter_map(|base| constant_score_f64(&finite, base).map(|score| (score, base)))
            .filter(|(score, _)| *score + 2 < u64::BITS)
            .min_by(|(left_score, left_base), (right_score, right_base)| {
                left_score
                    .cmp(right_score)
                    .then_with(|| right_base.total_cmp(left_base))
            })
            .map(|(_, base)| base),
        _ => None,
    }
}

fn constant_candidate_bases_f32(values: &[f64]) -> Vec<f64> {
    let mut candidates = Vec::with_capacity(20);
    for exponent in -6..=6 {
        push_candidate(&mut candidates, 10.0_f64.powi(exponent));
    }
    let mut binary_exponent = i32::MAX;
    for value in values {
        let value = narrow_f32(*value);
        if value == 0.0 {
            continue;
        }
        let exponent = (value.abs().to_bits() >> 23) as i32 - 127;
        let trailing_zeros = value.to_bits().trailing_zeros();
        let divisor_exponent = exponent - 23_u32.saturating_sub(trailing_zeros) as i32;
        binary_exponent = binary_exponent.min(divisor_exponent);
    }
    if binary_exponent != i32::MAX {
        push_candidate(&mut candidates, 2.0_f64.powi(binary_exponent));
    }
    push_common_divisor_candidates(&mut candidates, values, f64::from(f32::EPSILON));
    candidates
}

fn constant_candidate_bases_f64(values: &[f64]) -> Vec<f64> {
    let mut candidates = Vec::with_capacity(32);
    for exponent in -12..=12 {
        push_candidate(&mut candidates, 10.0_f64.powi(exponent));
    }
    let mut binary_exponent = i32::MAX;
    for value in values {
        if *value == 0.0 {
            continue;
        }
        let exponent = (value.abs().to_bits() >> 52) as i32 - 1023;
        let trailing_zeros = value.to_bits().trailing_zeros();
        let divisor_exponent = exponent - 52_u32.saturating_sub(trailing_zeros) as i32;
        binary_exponent = binary_exponent.min(divisor_exponent);
    }
    if binary_exponent != i32::MAX {
        push_candidate(&mut candidates, 2.0_f64.powi(binary_exponent));
    }
    push_common_divisor_candidates(&mut candidates, values, f64::EPSILON);
    candidates
}

fn push_common_divisor_candidates(candidates: &mut Vec<f64>, values: &[f64], epsilon: f64) {
    if let Some(base) = approximate_common_divisor(values, epsilon) {
        push_candidate(candidates, base);
        push_candidate(candidates, snap_base(base));
    }
}

fn estimate_base(values: &[f64], source_bits: u32) -> Option<f64> {
    let finite = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    if finite.len() < MIN_ANALYSIS_VALUES {
        return None;
    }

    let epsilon = if source_bits == u32::BITS {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    let candidates = candidate_bases(&finite, epsilon);

    candidates
        .into_iter()
        .filter_map(|base| score_base(&finite, base).map(|score| (score, base)))
        .filter(|(score, _)| *score + 2.0 < f64::from(source_bits))
        .min_by(|(left, _), (right, _)| left.total_cmp(right))
        .map(|(_, base)| base)
}

fn candidate_bases(values: &[f64], epsilon: f64) -> Vec<f64> {
    let mut candidates = Vec::with_capacity(112);
    for exponent in -12..=12 {
        push_candidate(&mut candidates, 10.0_f64.powi(exponent));
    }
    for exponent in -40..=40 {
        push_candidate(&mut candidates, 2.0_f64.powi(exponent));
    }
    if let Some(base) = approximate_common_divisor(values, epsilon) {
        push_candidate(&mut candidates, base);
        push_candidate(&mut candidates, snap_base(base));
    }
    candidates
}

fn push_candidate(candidates: &mut Vec<f64>, base: f64) {
    if !base.is_finite() || base <= 0.0 {
        return;
    }
    if candidates
        .iter()
        .any(|candidate| ((candidate - base) / base).abs() < 1e-12)
    {
        return;
    }
    candidates.push(base);
}

fn score_base(values: &[f64], base: f64) -> Option<f64> {
    let mut primary_min = u64::MAX;
    let mut primary_max = u64::MIN;
    let mut secondary_min = u64::MAX;
    let mut secondary_max = u64::MIN;
    let mut primary_distinct = HashSet::new();
    let mut secondary_distinct = HashSet::new();
    let mut primary_runs = 0usize;
    let mut secondary_runs = 0usize;
    let mut previous_primary = None;
    let mut previous_secondary = None;
    for value in values {
        let (primary, secondary) = split_f64(*value, base);
        primary_min = primary_min.min(primary);
        primary_max = primary_max.max(primary);
        secondary_min = secondary_min.min(secondary);
        secondary_max = secondary_max.max(secondary);
        primary_distinct.insert(primary);
        secondary_distinct.insert(secondary);
        primary_runs += usize::from(previous_primary != Some(primary));
        secondary_runs += usize::from(previous_secondary != Some(secondary));
        previous_primary = Some(primary);
        previous_secondary = Some(secondary);
    }
    let primary_bits = u64::BITS - primary_max.wrapping_sub(primary_min).leading_zeros();
    let secondary_bits = u64::BITS - secondary_max.wrapping_sub(secondary_min).leading_zeros();
    Some(
        estimated_latent_cost(
            primary_bits,
            primary_distinct.len(),
            primary_runs,
            values.len(),
        ) + estimated_latent_cost(
            secondary_bits,
            secondary_distinct.len(),
            secondary_runs,
            values.len(),
        ),
    )
}

fn constant_score_f32(values: &[f64], base: f32) -> Option<u32> {
    let mut primary_min = u32::MAX;
    let mut primary_max = u32::MIN;
    for value in values {
        let (primary, secondary) = split_f32(narrow_f32(*value), base);
        if secondary != 1_u32 << 31 {
            return None;
        }
        primary_min = primary_min.min(primary);
        primary_max = primary_max.max(primary);
    }
    Some(u32::BITS - (primary_max - primary_min).leading_zeros())
}

fn constant_score_f64(values: &[f64], base: f64) -> Option<u32> {
    let mut primary_min = u64::MAX;
    let mut primary_max = u64::MIN;
    for value in values {
        let (primary, secondary) = split_f64(*value, base);
        if secondary != 1_u64 << 63 {
            return None;
        }
        primary_min = primary_min.min(primary);
        primary_max = primary_max.max(primary);
    }
    Some(u64::BITS - (primary_max - primary_min).leading_zeros())
}

fn estimated_latent_cost(
    span_bits: u32,
    distinct_count: usize,
    run_count: usize,
    len: usize,
) -> f64 {
    if span_bits == 0 {
        return 0.0;
    }
    let span_bits = f64::from(span_bits);
    let code_bits = usize::BITS - distinct_count.saturating_sub(1).leading_zeros();
    let dict_cost = f64::from(code_bits) + distinct_count as f64 / len as f64 * span_bits;
    let index_bits = usize::BITS - len.saturating_sub(1).leading_zeros();
    let run_cost = run_count as f64 / len as f64 * (span_bits + f64::from(index_bits));
    span_bits.min(dict_cost).min(run_cost)
}

fn approximate_common_divisor(values: &[f64], epsilon: f64) -> Option<f64> {
    let mut divisors = values
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|&[first, second]| {
            let a = first.abs();
            let b = second.abs();
            approximate_pair_divisor(a.max(b), a.min(b), epsilon)
        })
        .collect::<Vec<_>>();
    if divisors.len() < 2 {
        return None;
    }
    divisors.sort_unstable_by(f64::total_cmp);
    for percentile in [1usize, 3, 5] {
        let candidate = divisors[percentile * divisors.len() / 10];
        let similar = divisors
            .iter()
            .filter(|divisor| (**divisor - candidate).abs() < candidate * 0.01)
            .count();
        if similar >= 2 {
            return Some(candidate);
        }
    }
    None
}

fn approximate_pair_divisor(greater: f64, lesser: f64, epsilon: f64) -> Option<f64> {
    if lesser == 0.0 || lesser == greater || lesser <= greater * 2.0_f64.powi(-46) {
        return None;
    }
    let mut greater_value = greater;
    let mut greater_error = greater * epsilon;
    let mut lesser_value = lesser;
    let mut lesser_error = lesser * epsilon;
    for _ in 0..64 {
        let ratio = (greater_value / lesser_value).round();
        greater_error += ratio * lesser_error + greater_value * epsilon;
        let previous = greater_value;
        greater_value = (greater_value - ratio * lesser_value).abs();
        if greater_value <= previous * 2.0_f64.powi(-16) || greater_value <= greater_error {
            return Some(lesser_value);
        }
        if greater_value <= greater * 2.0_f64.powi(-46)
            || greater_value <= greater_error * 2.0_f64.powi(6)
        {
            return None;
        }
        std::mem::swap(&mut greater_value, &mut lesser_value);
        std::mem::swap(&mut greater_error, &mut lesser_error);
    }
    None
}

fn snap_base(base: f64) -> f64 {
    let inverse = base.recip();
    let rounded = inverse.round();
    let decimal = 10.0_f64.powf(inverse.log10().round());
    let integer_tolerance = (inverse * 0.005).clamp(0.02, 0.25);
    if rounded >= 1.0 && (inverse - rounded).abs() < integer_tolerance {
        rounded.recip()
    } else if (inverse - decimal).abs() / inverse < 0.01 {
        decimal.recip()
    } else {
        base
    }
}
