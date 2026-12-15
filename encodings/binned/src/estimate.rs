// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

use binned::POW2_EBITS;
use binned::f32_to_ordered_quant;
use binned::f64_to_ordered_quant;
use binned::learn_bins_dp;
use binned::pow2_sym;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_mask::Mask;
use vortex_pivco::ByteOptions;

use crate::DEFAULT_BINNED_BLOCK_SIZE;

/// Strategy selected by `BinnedIntScheme` for encoding an integer column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-2 bins anchored at `0` (0 table bytes in metadata; non-negative values).
    Pow2,
    /// Sampled DP-learned contiguous variable-width bins (supports negative values and clusters).
    Explicit,
}

// Estimation is repeated across candidates and children. Bound the quadratic
// interval search with quantiles, then score the bins against the entire sample.
// The actual encoder still learns its table from the full training sample.
fn estimate_explicit(sample: &mut [u64], n: usize, ordered_tree: bool) -> Option<f64> {
    const QUANTILES: usize = 32;
    sample.sort_unstable();
    let sample_len = sample.len();
    let min = *sample.first()?;
    let max = *sample.last()?;
    let mut training = [0; QUANTILES];
    let points = if sample_len <= QUANTILES {
        &mut *sample
    } else {
        for (i, q) in training.iter_mut().enumerate() {
            *q = sample[i * (sample_len - 1) / (QUANTILES - 1)];
        }
        &mut training[..]
    };
    let (lowers, widths) = learn_bins_dp(points, n, min, max);
    let mut counts = [0u64; 256];
    let mut start = 0;
    let mut raw_bits = 0;
    for (bin, &width) in widths.iter().enumerate() {
        let end = match lowers.get(bin + 1) {
            Some(&next) => start + sample[start..].partition_point(|&q| q < next),
            None => sample_len,
        };
        counts[bin] = (end - start) as u64;
        raw_bits += counts[bin] * u64::from(width);
        start = end;
    }
    let estimate = |opts: ByteOptions| {
        vortex_pivco::estimate_byte_compressed_bits(
            &counts,
            sample_len,
            DEFAULT_BINNED_BLOCK_SIZE,
            opts.with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
        )
        .ok()
        .map(|(bits, _)| bits)
    };
    let mut bits = estimate(ByteOptions::pha())?;
    if ordered_tree {
        bits = bits.min(estimate(ByteOptions::op_pha())?);
    }
    let overhead = (lowers.len() * 9 + n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE) * 16 + 32) * 8;
    Some((bits as f64 + raw_bits as f64) / sample_len as f64 + overhead as f64 / n as f64)
}

// Use short consecutive runs spread over the column. A single fixed stride
// can keep sampling the same value in periodic inputs.
fn sample_values<T: Copy>(values: &[T], mask: &Mask) -> impl Iterator<Item = T> + Clone {
    const RUN: usize = 16;
    let stride = values.len().div_ceil(2048).max(1) * RUN;
    let all_valid = mask.all_true();
    values
        .chunks(stride)
        .enumerate()
        .flat_map(move |(i, chunk)| {
            // Rotate the run within each stratum so a periodic column cannot
            // hide every value outside its first 16 rows. A prime step also
            // spreads the sample when a stratum contains many runs.
            let start = (i * 37 % chunk.len().div_ceil(RUN)) * RUN;
            chunk[start..]
                .iter()
                .take(RUN)
                .enumerate()
                .filter_map(move |(j, &x)| {
                    (all_valid || mask.value(i * stride + start + j)).then_some(x)
                })
        })
}

/// Fast estimated bits-per-value for an explicit f64 bin table.
pub fn estimate_learned_f64_bpv(vals: &[f64], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 {
        return None;
    }
    let values = sample_values(vals, mask);
    let tz = values
        .clone()
        .map(|x| x.to_bits().trailing_zeros())
        .min()?
        .min(52) as u8;
    let mut sample: Vec<_> = values
        .map(|x| f64_to_ordered_quant(x, tz, u64::MAX >> tz, 1 << (63 - tz)))
        .collect();
    estimate_explicit(&mut sample, vals.len(), true)
}

/// Fast estimated bits-per-value for an explicit f32 bin table.
pub fn estimate_learned_f32_bpv(vals: &[f32], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 {
        return None;
    }
    let values = sample_values(vals, mask);
    let tz = values
        .clone()
        .map(|x| x.to_bits().trailing_zeros())
        .min()?
        .min(23) as u8;
    let mut sample: Vec<_> = values
        .map(|x| f32_to_ordered_quant(x, tz, u32::MAX >> tz, 1 << (31 - tz)))
        .collect();
    estimate_explicit(&mut sample, vals.len(), true)
}

/// Sampled compression estimate for an integer column under `vortex.binned`.
#[derive(Debug, Clone, Copy)]
pub struct IntBinnedEstimate {
    /// Winning bin-table strategy (`Pow2` or `Explicit`).
    pub strategy: BinnedIntStrategy,
    /// Estimated compressed bits per value.
    pub bpv: f64,
    /// Analytical dictionary bits-per-value baseline when the sample is low-cardinality.
    pub dict_bpv: Option<f64>,
}

/// Estimate integer compression from a sample, trying `Pow2` first when all
/// sampled values are non-negative. Binary samples need no learned table.
pub fn estimate_int_binned_bpv(
    prim: vortex_array::ArrayView<'_, vortex_array::arrays::Primitive>,
    mask: &Mask,
) -> Option<IntBinnedEstimate> {
    let n = prim.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return None;
    }
    let ptype = prim.ptype();
    if !ptype.is_int() {
        return None;
    }
    // Bias signed values into their natural sort order. Subtract the same
    // bias to recover non-negative inputs for the implicit Pow2 histogram.
    let bias = if ptype.is_signed_int() {
        1u64 << (ptype.bit_width() - 1)
    } else {
        0
    };
    let mut sample_ordered = vortex_array::match_each_integer_ptype!(ptype, |I| {
        sample_integers(prim.as_slice::<I>(), mask, bias)
    });
    if sample_ordered.is_empty() {
        return None;
    }
    let all_nonneg = bias == 0 || sample_ordered.iter().all(|&q| q >= bias);
    let sample_len = sample_ordered.len();
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let block_overhead_bpv = ((num_blocks * 16 + 32) * 8) as f64 / (n as f64);

    let dict_bpv = |distinct: usize| {
        (distinct * 4 <= sample_len).then(|| {
            let full_width = ptype.bit_width() as f64;
            f64::from(usize::BITS - distinct.saturating_sub(1).leading_zeros())
                + (distinct as f64 * full_width) / (n as f64)
        })
    };

    let pow2_bpv = if all_nonneg {
        let mut counts = [0u64; 256];
        let mut raw_bits_total = 0u64;
        for &v in &sample_ordered {
            let s = pow2_sym(v - bias);
            counts[usize::from(s)] += 1;
            raw_bits_total += u64::from(POW2_EBITS[usize::from(s)]);
        }
        let sym_bits = vortex_pivco::estimate_byte_compressed_bits(
            &counts,
            sample_len,
            DEFAULT_BINNED_BLOCK_SIZE,
            ByteOptions::pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
        )
        .ok()?
        .0;
        let bpv =
            (sym_bits as f64 + raw_bits_total as f64) / sample_len as f64 + block_overhead_bpv;
        // Only symbols 0 and 1 have no residuals. Their ID stream already
        // represents every sampled value exactly without a learned table.
        if raw_bits_total == 0 {
            let distinct = usize::from(counts[0] != 0) + usize::from(counts[1] != 0);
            return Some(IntBinnedEstimate {
                strategy: BinnedIntStrategy::Pow2,
                bpv,
                dict_bpv: dict_bpv(distinct),
            });
        }
        Some(bpv)
    } else {
        None
    };

    let explicit_bpv = estimate_explicit(&mut sample_ordered, n, false)?;
    // The estimator sorted the sample, so adjacent changes count distinct values.
    let distinct = 1 + sample_ordered
        .windows(2)
        .map(|w| usize::from(w[0] != w[1]))
        .sum::<usize>();

    let (strategy, bpv) = match pow2_bpv {
        // Prefer Pow2 on ties or within 0.05 bpv (faster encode + 0 table metadata).
        Some(p) if p <= explicit_bpv + 0.05 => (BinnedIntStrategy::Pow2, p),
        _ => (BinnedIntStrategy::Explicit, explicit_bpv),
    };
    Some(IntBinnedEstimate {
        strategy,
        bpv,
        dict_bpv: dict_bpv(distinct),
    })
}

fn sample_integers<T: Copy + Into<i128>>(values: &[T], mask: &Mask, bias: u64) -> Vec<u64> {
    sample_values(values, mask)
        .map(|x| (x.into() + i128::from(bias)) as u64)
        .collect()
}

#[cfg(test)]
mod tests;
