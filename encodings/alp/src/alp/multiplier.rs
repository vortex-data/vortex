// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Arbitrary-multiplier ALP (`vortex.float_mult`) encoding and base estimation.
//!
//! TODO: Move the slice-level multiplier estimation and encode/decode primitives upstream into
//! `spiraldb/alp` once the `vortex.float_mult` heuristic and wire contract stabilize out of
//! `Edition::Unstable`.

use ::alp::ENCODE_CHUNK_SIZE;
use fearless_simd::Simd;
use fearless_simd::dispatch;
use fearless_simd_macros::simd;
use num_traits::Zero;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::patches::Patches;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferView;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::simd_level;
use vortex_compute::lane_kernels::for_each_mask_word;
use vortex_compute::lane_kernels::low_bits_mask;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::ALP;
use crate::ALPArray;
use crate::ALPFloat;
use crate::ALPScale;
use crate::sample_valid_values;

const ESTIMATE_SAMPLE_SIZE: usize = 256;
const ESTIMATE_SAMPLE_BLOCK: usize = 16;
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

/// Encodes a primitive `f32` or `f64` array as an [`ALPArray`] with an arbitrary finite, nonzero
/// float `multiplier` (`vortex.float_mult`).
///
/// Any valid element that does not round-trip bit-identically through `(q as T) * multiplier`
/// (including `-0.0`, `NaN`, `±Inf`, subnormals, and non-exact outliers) is stored as a patch.
pub fn alp_encode_multiplier(
    parray: ArrayView<'_, Primitive>,
    multiplier: f64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ALPArray> {
    let (scale, encoded, patches) = match parray.ptype() {
        PType::F32 => encode_multiplier_components::<f32>(parray, multiplier, ctx)?,
        PType::F64 => encode_multiplier_components::<f64>(parray, multiplier, ctx)?,
        _ => vortex_bail!("ALP can only encode f32 and f64"),
    };

    // SAFETY: `encode_multiplier_components` produces validated scale, encoded ints, and patches.
    unsafe { Ok(ALP::new_with_scale_unchecked(encoded, scale, patches)) }
}

fn encode_multiplier_components<T>(
    values: ArrayView<'_, Primitive>,
    multiplier: f64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ALPScale, ArrayRef, Option<Patches>)>
where
    T: ALPMultiplier,
    T::ALPInt: NativePType,
{
    let multiplier = T::from_f64_multiplier(multiplier)?;
    let scale = ALPScale::Multiplier(multiplier.to_scale_bits());
    let values_slice = values.as_slice::<T>();
    let len = values_slice.len();
    let validity = values.validity()?;
    let validity_mask = validity.execute_mask(len, ctx)?;

    if matches!(validity_mask, Mask::AllFalse(_)) {
        let encoded_array =
            PrimitiveArray::new(Buffer::<T::ALPInt>::zeroed(len), validity).into_array();
        return Ok((scale, encoded_array, None));
    }

    let mut encoded = BufferMut::<T::ALPInt>::with_capacity(len);
    let mut exceptional_positions = Vec::with_capacity(len / 32);
    let mut exceptional_values = Vec::with_capacity(len / 32);
    let mut chunk_offsets = Vec::with_capacity(len.div_ceil(ENCODE_CHUNK_SIZE));

    let out_slice = &mut encoded.spare_capacity_mut()[..len];

    match validity_mask {
        Mask::AllFalse(_) => unreachable!("handled above"),
        Mask::AllTrue(_) => {
            encode_all_valid::<T>(
                values_slice,
                multiplier,
                out_slice,
                &mut exceptional_positions,
                &mut exceptional_values,
                &mut chunk_offsets,
            );
        }
        Mask::Values(mask_values) => {
            encode_masked::<T>(
                values_slice,
                mask_values.bit_buffer().into(),
                multiplier,
                out_slice,
                &mut exceptional_positions,
                &mut exceptional_values,
                &mut chunk_offsets,
            );
        }
    }

    // SAFETY: Every element of `out_slice` was initialized above.
    unsafe { encoded.set_len(len) };

    let encoded_array = PrimitiveArray::new(encoded.freeze(), validity).into_array();

    let patches = if exceptional_positions.is_empty() {
        None
    } else {
        let patches_validity = if values.dtype().is_nullable() {
            Validity::AllValid
        } else {
            Validity::NonNullable
        };
        let patch_values =
            PrimitiveArray::new(Buffer::from(exceptional_values), patches_validity).into_array();

        Some(Patches::new(
            len,
            0,
            Buffer::from(exceptional_positions).into_array(),
            patch_values,
            Some(Buffer::from(chunk_offsets).into_array()),
            ctx,
        )?)
    };

    Ok((scale, encoded_array, patches))
}

#[simd]
fn encode_chunk_simd<S: Simd, T: ALPMultiplier>(
    _: S,
    values: &[T],
    multiplier: T,
    inv_multiplier: T,
    out: &mut [std::mem::MaybeUninit<T::ALPInt>],
    is_exc: &mut [u8],
) -> usize {
    let mut exc_count = 0usize;
    for ((&v, dst), flag) in values.iter().zip(out.iter_mut()).zip(is_exc.iter_mut()) {
        let (q, ok) = T::encode_multiplier_fast(v, multiplier, inv_multiplier);
        dst.write(q);
        let exc = u8::from(!ok);
        *flag = exc;
        exc_count += usize::from(exc);
    }
    exc_count
}

fn encode_all_valid<T: ALPMultiplier>(
    values: &[T],
    multiplier: T,
    encoded: &mut [std::mem::MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
) {
    let inv_multiplier = T::inv_multiplier(multiplier);
    let level = simd_level();
    let mut fill_value: Option<T::ALPInt> = None;
    let mut pending_patch_fills = 0usize;
    let mut is_exc = [0u8; ENCODE_CHUNK_SIZE];

    for (chunk_idx, (chunk_values, chunk_out)) in values
        .chunks(ENCODE_CHUNK_SIZE)
        .zip(encoded.chunks_mut(ENCODE_CHUNK_SIZE))
        .enumerate()
    {
        let chunk_base = chunk_idx * ENCODE_CHUNK_SIZE;
        let chunk_len = chunk_values.len();
        chunk_offsets.push(patch_indices.len() as u64);

        let exc_flags = &mut is_exc[..chunk_len];
        let exc_count = dispatch!(level, simd => encode_chunk_simd::<_, T>(
            simd,
            chunk_values,
            multiplier,
            inv_multiplier,
            chunk_out,
            exc_flags,
        ));

        if exc_count == 0 {
            if fill_value.is_none() && chunk_len > 0 {
                // SAFETY: `encode_chunk_simd` initialized every element of `chunk_out`.
                fill_value = Some(unsafe { chunk_out[0].assume_init() });
            }
            continue;
        }

        if fill_value.is_none() {
            for (local_idx, &flag) in exc_flags.iter().enumerate() {
                if flag == 0 {
                    // SAFETY: `encode_chunk_simd` initialized every element of `chunk_out`.
                    fill_value = Some(unsafe { chunk_out[local_idx].assume_init() });
                    break;
                }
            }
        }

        for (local_idx, &flag) in exc_flags.iter().enumerate() {
            if flag == 0 {
                continue;
            }
            let v = chunk_values[local_idx];
            // Re-check with exact division in case `v * inv_multiplier` differed by 1 ULP.
            if let Some(q) = T::encode_multiplier(v, multiplier) {
                if fill_value.is_none() {
                    fill_value = Some(q);
                }
                chunk_out[local_idx].write(q);
            } else {
                let idx = chunk_base + local_idx;
                patch_indices.push(idx as u64);
                patch_values.push(v);
                if let Some(fill) = fill_value {
                    chunk_out[local_idx].write(fill);
                } else {
                    pending_patch_fills = patch_indices.len();
                    chunk_out[local_idx].write(T::ALPInt::zero());
                }
            }
        }
    }

    if pending_patch_fills > 0 {
        let fill = fill_value.unwrap_or_else(T::ALPInt::zero);
        for &idx in &patch_indices[..pending_patch_fills] {
            #[expect(clippy::cast_possible_truncation)]
            encoded[idx as usize].write(fill);
        }
    }
}

fn encode_masked<T: ALPMultiplier>(
    values: &[T],
    mask: BitBufferView<'_>,
    multiplier: T,
    encoded: &mut [std::mem::MaybeUninit<T::ALPInt>],
    patch_indices: &mut Vec<u64>,
    patch_values: &mut Vec<T>,
    chunk_offsets: &mut Vec<u64>,
) {
    let mut fill_value: Option<T::ALPInt> = None;
    let mut had_deferred_fills = false;

    for (chunk_idx, chunk_values) in values.chunks(ENCODE_CHUNK_SIZE).enumerate() {
        let chunk_base = chunk_idx * ENCODE_CHUNK_SIZE;
        let chunk_len = chunk_values.len();
        chunk_offsets.push(patch_indices.len() as u64);

        let chunk_mask = mask.slice(chunk_base..chunk_base + chunk_len);
        for_each_mask_word(chunk_mask, |valid_word, word_start, word_len| {
            let mut valid = valid_word;
            while valid != 0 {
                let bit = valid.trailing_zeros() as usize;
                let local_idx = word_start + bit;
                let idx = chunk_base + local_idx;
                let v = chunk_values[local_idx];
                if let Some(q) = T::encode_multiplier(v, multiplier) {
                    if fill_value.is_none() {
                        fill_value = Some(q);
                    }
                    encoded[idx].write(q);
                } else {
                    patch_indices.push(idx as u64);
                    patch_values.push(v);
                    if let Some(fill) = fill_value {
                        encoded[idx].write(fill);
                    } else {
                        had_deferred_fills = true;
                        encoded[idx].write(T::ALPInt::zero());
                    }
                }
                valid &= valid - 1;
            }

            let mut nulls = !valid_word & low_bits_mask(word_len);
            if nulls != 0 {
                let fill = match fill_value {
                    Some(fill) => fill,
                    None => {
                        had_deferred_fills = true;
                        T::ALPInt::zero()
                    }
                };
                while nulls != 0 {
                    let bit = nulls.trailing_zeros() as usize;
                    encoded[chunk_base + word_start + bit].write(fill);
                    nulls &= nulls - 1;
                }
            }
        });
    }

    if had_deferred_fills && let Some(fill) = fill_value {
        for &idx in patch_indices.iter() {
            #[expect(clippy::cast_possible_truncation)]
            encoded[idx as usize].write(fill);
        }
        for_each_mask_word(mask, |valid_word, word_start, word_len| {
            let mut nulls = !valid_word & low_bits_mask(word_len);
            while nulls != 0 {
                let bit = nulls.trailing_zeros() as usize;
                encoded[word_start + bit].write(fill);
                nulls &= nulls - 1;
            }
        });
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
    let values = parray.as_slice::<T>();
    let len = values.len();
    if len < MIN_ESTIMATE_VALUES {
        return Ok(None);
    }

    let validity_mask = parray.validity()?.execute_mask(len, ctx)?;
    let sample: Vec<T> = match validity_mask {
        Mask::AllFalse(_) => return Ok(None),
        Mask::AllTrue(_) => sample_all_valid(values, ESTIMATE_SAMPLE_SIZE, ESTIMATE_SAMPLE_BLOCK),
        Mask::Values(mask_values) => sample_valid_values(
            values,
            &mask_values,
            ESTIMATE_SAMPLE_SIZE,
            ESTIMATE_SAMPLE_BLOCK,
        ),
    };

    let finite: Vec<T> = sample.into_iter().filter(|v| v.is_finite()).collect();
    if finite.len() < MIN_ESTIMATE_VALUES {
        return Ok(None);
    }

    let finite_f64: Vec<f64> = finite.iter().copied().map(T::into_f64).collect();
    let candidates = candidate_bases(&finite_f64, T::ESTIMATE_EPSILON);

    let max_bits = f64::from(T::SOURCE_BITS) - 2.0;
    let mut best: Option<(MultiplierScore, T)> = None;
    for base in candidates {
        let Ok(m) = T::from_f64_multiplier(base) else {
            continue;
        };
        let cutoff = best.as_ref().map_or(max_bits, |(s, _)| s.estimated_bits);
        let Some(score) = score_multiplier(&finite, m, cutoff) else {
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

    Ok(best.map(|(_, m)| m.into_f64()))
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
