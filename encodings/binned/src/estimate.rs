// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

mod compat;

use binned::f32_to_ordered_quant;
use binned::f64_to_ordered_quant;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_mask::Mask;
use vortex_pivco::ByteOptions;

use self::compat::BinStats;
pub use self::compat::BinnedIntStrategy;
use crate::DEFAULT_BINNED_BLOCK_SIZE;
use crate::compress::sample_values;

// Repeated floating-point values can save a full mantissa per occurrence.
// Keep enough observations to find the same frequent runs as the encoder.
const FLOAT_SAMPLE_TARGET: usize = 8192;
const INTEGER_SAMPLE_TARGET: usize = 2048;
// Bound the cost of evaluating each candidate. BinStats scores the full sample.
const INTEGER_TRAINING_QUANTILES: usize = 32;

fn estimate_float(sample: &mut [u64], n: usize) -> Option<f64> {
    let stats = BinStats::estimate_learned(sample, n)?;
    let payload = estimate_payload_bpv(&stats, sample.len(), true)?;
    // Array::nbytes counts the four lane offsets per block, the end offset
    // and padding. The explicit bin table is stored in metadata.
    let overhead = if stats.residual_bits == 0 {
        0
    } else {
        n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE) * 16 + 4 + 16
    };
    Some(payload + (overhead * 8) as f64 / n as f64)
}

fn estimate_integer(stats: &BinStats, sample_len: usize, n: usize) -> Option<f64> {
    // Integer selection charges for the table when comparing against Pow2.
    let payload = estimate_payload_bpv(stats, sample_len, false)?;
    let overhead = stats.explicit_bins * 9 + n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE) * 16 + 32;
    Some(payload + (overhead * 8) as f64 / n as f64)
}

fn estimate_payload_bpv(stats: &BinStats, sample_len: usize, ordered_tree: bool) -> Option<f64> {
    let estimate = |opts: ByteOptions| {
        vortex_pivco::estimate_byte_compressed_bits(
            &stats.counts,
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
    Some((bits as f64 + stats.residual_bits as f64) / sample_len as f64)
}

/// Estimated bits per value for an explicit `f64` bin table.
/// Returns `None` for a mismatched mask or insufficient valid samples.
pub fn estimate_learned_f64_bpv(vals: &[f64], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 || mask.len() != vals.len() || mask.all_false() {
        return None;
    }
    let values = sample_values(vals, mask, FLOAT_SAMPLE_TARGET);
    let tz = values
        .clone()
        .map(|x| x.to_bits().trailing_zeros())
        .min()?
        .min(52) as u8;
    let mut sample: Vec<_> = values
        .map(|x| f64_to_ordered_quant(x, tz, u64::MAX >> tz, 1 << (63 - tz)))
        .collect();
    estimate_float(&mut sample, vals.len())
}

/// Estimated bits per value for an explicit `f32` bin table.
/// Returns `None` for a mismatched mask or insufficient valid samples.
pub fn estimate_learned_f32_bpv(vals: &[f32], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 || mask.len() != vals.len() || mask.all_false() {
        return None;
    }
    let values = sample_values(vals, mask, FLOAT_SAMPLE_TARGET);
    let tz = values
        .clone()
        .map(|x| x.to_bits().trailing_zeros())
        .min()?
        .min(23) as u8;
    let mut sample: Vec<_> = values
        .map(|x| f32_to_ordered_quant(x, tz, u32::MAX >> tz, 1 << (31 - tz)))
        .collect();
    estimate_float(&mut sample, vals.len())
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
/// Returns `None` for a mismatched mask or a sample without valid integers.
pub fn estimate_int_binned_bpv(
    prim: vortex_array::ArrayView<'_, vortex_array::arrays::Primitive>,
    mask: &Mask,
) -> Option<IntBinnedEstimate> {
    let n = prim.len();
    if mask.len() != n || mask.all_false() {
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

    let dict_bpv = |distinct: usize| {
        (distinct * 4 <= sample_len).then(|| {
            let full_width = ptype.bit_width() as f64;
            f64::from(usize::BITS - distinct.saturating_sub(1).leading_zeros())
                + (distinct as f64 * full_width) / (n as f64)
        })
    };

    let pow2_bpv = if all_nonneg {
        let stats = BinStats::pow2(sample_ordered.iter().map(|&v| v - bias));
        let bpv = estimate_integer(&stats, sample_len, n)?;
        // Only symbols 0 and 1 have no residuals. Their ID stream already
        // represents every sampled value exactly without a learned table.
        if stats.residual_bits == 0 {
            let distinct = usize::from(stats.counts[0] != 0) + usize::from(stats.counts[1] != 0);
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

    let stats = BinStats::learned(&mut sample_ordered, n, &mut [0; INTEGER_TRAINING_QUANTILES])?;
    let explicit_bpv = estimate_integer(&stats, sample_len, n)?;
    // BinStats::learned sorts in place, so adjacent changes count distinct values.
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
    sample_values(values, mask, INTEGER_SAMPLE_TARGET)
        .map(|x| (x.into() + i128::from(bias)) as u64)
        .collect()
}

#[cfg(test)]
mod tests;
