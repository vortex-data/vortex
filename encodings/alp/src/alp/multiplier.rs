// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arbitrary-multiplier ALP (`vortex.float_mult`) encoding and base estimation.
//!
//! TODO: Move the slice-level multiplier estimation and encode/decode primitives upstream into
//! `spiraldb/alp` once the `vortex.float_mult` heuristic and wire contract stabilize out of
//! `Edition::Unstable`.

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ALPFloat;
use crate::sample_valid_values;

const ESTIMATE_SAMPLE_SIZE: usize = 256;
// Use short runs like classic ALP so the sample covers more of a heterogeneous column.
const ESTIMATE_SAMPLE_BLOCK: usize = 8;
const MIN_ESTIMATE_VALUES: usize = 4;

/// Floating-point operations for arbitrary-multiplier ALP (`vortex.float_mult`).
pub(crate) trait ALPMultiplier: ALPFloat + NativePType {
    /// Largest integer magnitude exactly representable without rounding in `Self`.
    const MAX_EXACT_INT: Self;
    /// Bit width of `Self`.
    const SOURCE_BITS: u32;
    /// Machine epsilon as `f64` for approximate common divisor estimation.
    const ESTIMATE_EPSILON: f64;

    fn from_f64_multiplier(multiplier: f64) -> VortexResult<Self>;
    fn from_scale_bits(bits: u64) -> VortexResult<Self>;
    fn to_scale_bits(self) -> u64;
    fn into_f64(self) -> f64;
    fn decode_multiplier(encoded: Self::ALPInt, multiplier: Self) -> Self;
    fn encode_multiplier(value: Self, multiplier: Self) -> Option<Self::ALPInt>;
    fn inv_multiplier(multiplier: Self) -> Self;
    fn encode_multiplier_fast(
        value: Self,
        multiplier: Self,
        inv_multiplier: Self,
    ) -> (Self::ALPInt, bool);
    fn to_alp_int_bits(self) -> Self::ALPInt;
    fn alp_int_span_bits(min: Self::ALPInt, max: Self::ALPInt) -> u32;
}

impl ALPMultiplier for f32 {
    const MAX_EXACT_INT: Self = (1_u32 << 24) as f32;
    const SOURCE_BITS: u32 = u32::BITS;
    const ESTIMATE_EPSILON: f64 = f32::EPSILON as f64;

    #[inline]
    fn from_f64_multiplier(multiplier: f64) -> VortexResult<Self> {
        #[expect(clippy::cast_possible_truncation)]
        let m = multiplier as f32;
        vortex_ensure!(
            m.is_finite() && m != 0.0,
            "vortex.float_mult f32 multiplier must be finite and nonzero, got {m}"
        );
        Ok(m)
    }

    #[inline]
    fn from_scale_bits(bits: u64) -> VortexResult<Self> {
        let bits32 = u32::try_from(bits).map_err(|_| {
            vortex_err!("vortex.float_mult f32 multiplier bits out of u32 range: {bits}")
        })?;
        let m = f32::from_bits(bits32);
        vortex_ensure!(
            m.is_finite() && m != 0.0,
            "vortex.float_mult f32 multiplier must be finite and nonzero, got {m}"
        );
        Ok(m)
    }

    #[inline]
    fn to_scale_bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    #[inline]
    fn into_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn decode_multiplier(encoded: i32, multiplier: f32) -> f32 {
        (encoded as f32) * multiplier
    }

    #[inline]
    fn encode_multiplier(value: f32, multiplier: f32) -> Option<i32> {
        let q_f = (value / multiplier).round();
        if !q_f.is_finite() || q_f.abs() > Self::MAX_EXACT_INT {
            return None;
        }
        #[expect(clippy::cast_possible_truncation)]
        let q = q_f as i32;
        (((q as f32) * multiplier).to_bits() == value.to_bits()).then_some(q)
    }

    #[inline]
    fn inv_multiplier(multiplier: f32) -> f32 {
        1.0_f32 / multiplier
    }

    #[inline]
    fn encode_multiplier_fast(value: f32, multiplier: f32, inv_multiplier: f32) -> (i32, bool) {
        let q_f = (value * inv_multiplier).round();
        #[expect(clippy::cast_possible_truncation)]
        let q = q_f as i32;
        let ok = q_f.abs() <= Self::MAX_EXACT_INT
            && ((q as f32) * multiplier).to_bits() == value.to_bits();
        (q, ok)
    }

    #[inline]
    fn to_alp_int_bits(self) -> i32 {
        self.to_bits().cast_signed()
    }

    #[inline]
    fn alp_int_span_bits(min: i32, max: i32) -> u32 {
        u32::BITS - max.abs_diff(min).leading_zeros()
    }
}

impl ALPMultiplier for f64 {
    const MAX_EXACT_INT: Self = (1_u64 << 53) as f64;
    const SOURCE_BITS: u32 = u64::BITS;
    const ESTIMATE_EPSILON: f64 = f64::EPSILON;

    #[inline]
    fn from_f64_multiplier(multiplier: f64) -> VortexResult<Self> {
        vortex_ensure!(
            multiplier.is_finite() && multiplier != 0.0,
            "vortex.float_mult f64 multiplier must be finite and nonzero, got {multiplier}"
        );
        Ok(multiplier)
    }

    #[inline]
    fn from_scale_bits(bits: u64) -> VortexResult<Self> {
        let m = f64::from_bits(bits);
        vortex_ensure!(
            m.is_finite() && m != 0.0,
            "vortex.float_mult f64 multiplier must be finite and nonzero, got {m}"
        );
        Ok(m)
    }

    #[inline]
    fn to_scale_bits(self) -> u64 {
        self.to_bits()
    }

    #[inline]
    fn into_f64(self) -> f64 {
        self
    }

    #[inline]
    fn decode_multiplier(encoded: i64, multiplier: f64) -> f64 {
        (encoded as f64) * multiplier
    }

    #[inline]
    fn encode_multiplier(value: f64, multiplier: f64) -> Option<i64> {
        let q_f = (value / multiplier).round();
        if !q_f.is_finite() || q_f.abs() > Self::MAX_EXACT_INT {
            return None;
        }
        #[expect(clippy::cast_possible_truncation)]
        let q = q_f as i64;
        (((q as f64) * multiplier).to_bits() == value.to_bits()).then_some(q)
    }

    #[inline]
    fn inv_multiplier(multiplier: f64) -> f64 {
        1.0_f64 / multiplier
    }

    #[inline]
    fn encode_multiplier_fast(value: f64, multiplier: f64, inv_multiplier: f64) -> (i64, bool) {
        let q_f = (value * inv_multiplier).round();
        #[expect(clippy::cast_possible_truncation)]
        let q = q_f as i64;
        let ok = q_f.abs() <= Self::MAX_EXACT_INT
            && ((q as f64) * multiplier).to_bits() == value.to_bits();
        (q, ok)
    }

    #[inline]
    fn to_alp_int_bits(self) -> i64 {
        self.to_bits().cast_signed()
    }

    #[inline]
    fn alp_int_span_bits(min: i64, max: i64) -> u32 {
        u64::BITS - max.abs_diff(min).leading_zeros()
    }
}

/// Estimates a common finite, nonzero float multiplier base from a bounded sample of valid values.
///
/// Returns `None` when no candidate multiplier achieves meaningful compression on the sample.
pub fn estimate_multiplier(
    parray: ArrayView<'_, Primitive>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    match parray.ptype() {
        PType::F32 => estimate_multiplier_typed::<f32>(parray, ctx),
        PType::F64 => estimate_multiplier_typed::<f64>(parray, ctx),
        _ => Ok(None),
    }
}

fn estimate_multiplier_typed<T: ALPMultiplier>(
    parray: ArrayView<'_, Primitive>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let mask = parray.validity()?.execute_mask(parray.len(), ctx)?;
    let sample = sample_values(parray.as_slice::<T>(), &mask);
    Ok(best_multiplier(&sample, f64::INFINITY).map(T::into_f64))
}

/// Use the same valid rows for both scale families, including non-finite values in patch costs.
pub(super) fn sample_values<T: Copy>(values: &[T], mask: &Mask) -> Vec<T> {
    match mask {
        Mask::AllFalse(_) => Vec::new(),
        Mask::AllTrue(_) => sample_all_valid(values, ESTIMATE_SAMPLE_SIZE, ESTIMATE_SAMPLE_BLOCK),
        Mask::Values(mask_values) => sample_valid_values(
            values,
            mask_values,
            ESTIMATE_SAMPLE_SIZE,
            ESTIMATE_SAMPLE_BLOCK,
        ),
    }
}

/// Reject multipliers that cannot beat the incumbent's budget in bits per value.
pub(super) fn best_multiplier<T: ALPMultiplier>(sample: &[T], budget: f64) -> Option<T> {
    let max_bits = budget.min(f64::from(T::SOURCE_BITS) - 2.0);
    if max_bits <= 0.0 || sample.len() < MIN_ESTIMATE_VALUES {
        return None;
    }
    let finite_f64: Vec<f64> = sample
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(T::into_f64)
        .collect();
    if finite_f64.len() < MIN_ESTIMATE_VALUES {
        return None;
    }

    let candidates = candidate_bases(&finite_f64, T::ESTIMATE_EPSILON);
    let mut best: Option<(MultiplierScore, T)> = None;
    for base in candidates {
        let Ok(m) = T::from_f64_multiplier(base) else {
            continue;
        };
        let cutoff = best.as_ref().map_or(max_bits, |(s, _)| s.estimated_bits);
        let Some(score) = score_multiplier(sample, m, cutoff) else {
            continue;
        };
        if score.estimated_bits >= max_bits {
            continue;
        }
        let is_better = match &best {
            None => true,
            Some((cur, _)) => score
                .estimated_bits
                .total_cmp(&cur.estimated_bits)
                .then_with(|| score.patch_count.cmp(&cur.patch_count))
                .then_with(|| score.span_bits.cmp(&cur.span_bits))
                .is_lt(),
        };
        if is_better {
            best = Some((score, m));
        }
    }

    best.map(|(_, m)| m)
}

fn sample_all_valid<T: Copy>(values: &[T], max_sample: usize, block: usize) -> Vec<T> {
    if values.len() <= max_sample {
        return values.to_vec();
    }
    let num_blocks = (max_sample / block.max(1)).max(1);
    let base_quota = max_sample / num_blocks;
    let quota_rem = max_sample % num_blocks;
    let gap_total = values.len() - max_sample;
    let (base_gap, gap_rem) = if num_blocks > 1 {
        (gap_total / (num_blocks - 1), gap_total % (num_blocks - 1))
    } else {
        (0, 0)
    };

    let mut sample = Vec::with_capacity(max_sample);
    let mut pos = 0;
    for b in 0..num_blocks {
        let quota = base_quota + usize::from(b < quota_rem);
        sample.extend_from_slice(&values[pos..pos + quota]);
        pos += quota + base_gap + usize::from(b < gap_rem);
    }
    sample
}

struct MultiplierScore {
    estimated_bits: f64,
    patch_count: usize,
    span_bits: u32,
}

fn score_multiplier<T: ALPMultiplier>(
    values: &[T],
    multiplier: T,
    cutoff_bits: f64,
) -> Option<MultiplierScore> {
    let inv_multiplier = T::inv_multiplier(multiplier);
    let patch_bits = f64::from(T::SOURCE_BITS) + 16.0;
    let n = values.len();
    #[expect(clippy::cast_possible_truncation)]
    let max_patches = ((cutoff_bits / patch_bits) * (n as f64))
        .ceil()
        .clamp(1.0, n as f64) as usize;
    let patch_limit = (n / 2).min(max_patches);

    let mut patch_count = 0usize;
    let mut min_q: Option<T::ALPInt> = None;
    let mut max_q: Option<T::ALPInt> = None;

    for &v in values {
        let (q, ok) = T::encode_multiplier_fast(v, multiplier, inv_multiplier);
        let encoded = if ok {
            Some(q)
        } else {
            T::encode_multiplier(v, multiplier)
        };
        if let Some(q) = encoded {
            min_q = Some(match min_q {
                Some(cur) if cur <= q => cur,
                _ => q,
            });
            max_q = Some(match max_q {
                Some(cur) if cur >= q => cur,
                _ => q,
            });
        } else {
            patch_count += 1;
            if patch_count >= patch_limit {
                return None;
            }
        }
    }

    let (min_q, max_q) = (min_q?, max_q?);
    let patch_ratio = patch_count as f64 / n as f64;
    if patch_ratio >= 0.5 {
        return None;
    }

    let span_bits = T::alp_int_span_bits(min_q, max_q);
    // Account for encoded integer bit-width plus patched value + index overhead.
    let estimated_bits = f64::from(span_bits) + patch_ratio * patch_bits;

    Some(MultiplierScore {
        estimated_bits,
        patch_count,
        span_bits,
    })
}

fn candidate_bases(values: &[f64], epsilon: f64) -> Vec<f64> {
    let mut candidates = Vec::with_capacity(112);
    // Test GCD-derived bases first so `score_multiplier` establishes a tight cutoff before
    // sweeping the power-of-2 / power-of-10 grids.
    if let Some(base) = approximate_common_divisor(values, epsilon) {
        push_candidate(&mut candidates, snap_base(base));
        push_candidate(&mut candidates, base);
    }
    for exponent in -12..=12 {
        push_candidate(&mut candidates, 10.0_f64.powi(exponent));
    }
    for exponent in -40..=40 {
        push_candidate(&mut candidates, 2.0_f64.powi(exponent));
    }
    candidates
}

fn push_candidate(candidates: &mut Vec<f64>, base: f64) {
    if !base.is_finite() || base <= 0.0 {
        return;
    }
    if candidates
        .iter()
        .any(|candidate| candidate.to_bits() == base.to_bits())
    {
        return;
    }
    candidates.push(base);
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
    } else if base >= 1.0 && (base - base.round()).abs() < base * 0.005 {
        base.round()
    } else {
        base
    }
}
