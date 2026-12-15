// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex adapter over the [`binned`] crate for `Pow2` and DP-learned `Explicit` binned encoding.
//!
//! All DP bin learning, `FloatQuant` bit-bijections, implicit `Pow2` tables, and SIMD-accelerated
//! 4-way interleaved bit-packing/unpacking live in the [`binned`] crate. This module adds
//! Vortex-specific `Mask`-aware encoding/sampling and `pivco` `OP-PHA` auto-promotion.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

pub use binned::DEFAULT_BLOCK_SIZE as DEFAULT_BINNED_BLOCK_SIZE;

/// Strategy selected by `BinnedIntScheme` for encoding an integer column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-2 bins anchored at `0` (0 table bytes in metadata; non-negative values).
    Pow2,
    /// Sampled DP-learned contiguous variable-width bins (supports negative values and clusters).
    Explicit,
}
pub(crate) use binned::DecodeLuts;
pub(crate) use binned::POW2_EBITS;
pub(crate) use binned::POW2_LOWERS;
pub(crate) use binned::f32_to_ordered_quant;
pub(crate) use binned::f64_to_ordered_quant;
pub(crate) use binned::f64_to_ordered_tz0;
pub(crate) use binned::learn_bins_dp;
pub(crate) use binned::ordered_quant_to_f32;
pub(crate) use binned::ordered_quant_to_f64;
pub(crate) use binned::ordered_to_f64_tz0;
pub(crate) use binned::pack_4way_from_ordered;
pub(crate) use binned::pack_4way_streaming;
pub(crate) use binned::pow2_sym;
pub(crate) use binned::read_lane_offsets;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_mask::Mask;

/// Maximum extra bits/value tolerated to auto-promote `PHA` -> `OP-PHA` for `bin_ids` so range
/// predicates (`<`, `<=`, `>`, `>=`) can execute via `vortex.pivco` spine-walking.
const OP_PHA_PROMOTE_MAX_PENALTY_BPV: f64 = 0.02;

#[inline]
pub(crate) fn f16_to_ordered_quant(x: f16, tz: u8, width_mask: u16, top_bit: u16) -> u64 {
    binned::f16_bits_to_ordered_quant(x.to_bits(), tz, width_mask, top_bit)
}

#[inline]
pub(crate) fn ordered_quant_to_f16(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> f16 {
    f16::from_bits(binned::ordered_quant_to_f16_bits(
        q, tz, width_mask, top_bit,
    ))
}

#[inline]
pub(crate) const fn max_tz_for(ptype: PType) -> u8 {
    match ptype {
        PType::F64 => binned::MAX_TZ_F64,
        PType::F32 => binned::MAX_TZ_F32,
        PType::F16 => binned::MAX_TZ_F16,
        _ => 0,
    }
}

/// Encoded intermediate parts ready to wrap into a [`BinnedArray`](super::BinnedArray).
pub(crate) struct EncodedBinnedParts {
    pub syms: Vec<u8>,
    pub raw_lane_offsets: Vec<u8>,
    pub raw_bits: Vec<u8>,
    pub tz: u8,
    pub lowers: Vec<u64>,
    pub ebits: Vec<u8>,
}

impl From<binned::EncodedBinned> for EncodedBinnedParts {
    fn from(enc: binned::EncodedBinned) -> Self {
        Self {
            syms: enc.bin_ids,
            raw_lane_offsets: enc.raw_lane_offsets,
            raw_bits: enc.raw_bits,
            tz: enc.tz,
            lowers: enc.lowers,
            ebits: enc.ebits,
        }
    }
}

/// Chooses `OP-PHA` when its estimated cost is within `OP_PHA_PROMOTE_MAX_PENALTY_BPV`
/// (`0.02 bpv`) of `PHA`, otherwise chooses `PHA`.
pub(crate) fn choose_auto_byte_options(syms: &[u8], block_size: usize) -> crate::ByteOptions {
    let n = syms.len();
    if n == 0 {
        return crate::ByteOptions::op_pha().with_block_size(block_size);
    }
    let mut counts = [0u64; 256];
    let step = (n / 16_384).max(1);
    let mut sn = 0usize;
    let mut i = 0usize;
    while i < n {
        counts[usize::from(syms[i])] += 1;
        sn += 1;
        i += step;
    }
    let pha_opts = crate::ByteOptions::pha().with_block_size(block_size);
    let op_opts = crate::ByteOptions::op_pha().with_block_size(block_size);
    let pha_bits = pivco::estimate_byte_compressed_bits(&counts, sn, block_size, pha_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let op_bits = pivco::estimate_byte_compressed_bits(&counts, sn, block_size, op_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let penalty_bits = (OP_PHA_PROMOTE_MAX_PENALTY_BPV * (sn as f64)).round() as usize;
    if op_bits <= pha_bits.saturating_add(penalty_bits) {
        op_opts
    } else {
        pha_opts
    }
}

/// Learn bins for narrow integers using a monotone map to ordered u64 values.
pub(super) fn encode_narrow_learned<T: Copy + Ord>(
    values: &[T],
    mask: &Mask,
    block_size: usize,
    to_ordered: impl Fn(T) -> u64,
) -> EncodedBinnedParts {
    let n = values.len();
    if n == 0 || mask.all_false() {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    let step = (n / 16_384).max(1);
    let mut sample = Vec::with_capacity(n.div_ceil(step));
    let (ordered, global_min, global_max) = if let Mask::Values(valid) = mask {
        let bits = valid.bit_buffer();
        let mut ordered = vec![0; n];
        let mut min = u64::MAX;
        let mut max = 0;
        bits.for_each_set_index(|i| {
            let q = to_ordered(values[i]);
            min = min.min(q);
            max = max.max(q);
            ordered[i] = q;
        });
        // Nulls must be encodable but must not influence the learned table.
        bits.for_each_unset_index(|i| ordered[i] = min);
        for i in (0..n).step_by(step) {
            if bits.value(i) {
                sample.push(ordered[i]);
            }
        }
        (ordered, min, max)
    } else {
        // Reduce at the original integer width so the loops can vectorize.
        let (min, max) = values
            .iter()
            .copied()
            .fold((values[0], values[0]), |(lo, hi), x| (lo.min(x), hi.max(x)));
        let ordered: Vec<_> = values.iter().copied().map(&to_ordered).collect();
        sample.extend(ordered.iter().step_by(step).copied());
        (ordered, to_ordered(min), to_ordered(max))
    };
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, &lowers, &ebits, block_size);
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers,
        ebits,
    }
}

/// Encodes `f64` slices with `Mask::AllTrue` or general `Mask`.
pub(crate) fn encode_f64_learned(
    vals: &[f64],
    mask: &Mask,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = vals.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    if mask.all_true() {
        return binned::encode_f64_learned(vals, block_size).into();
    }
    let mut tz = 52u32;
    for (idx, &x) in vals.iter().enumerate() {
        if mask.value(idx) {
            let b = x.to_bits();
            if b != 0 && b != (1u64 << 63) {
                tz = tz.min(b.trailing_zeros());
                if tz == 0 {
                    break;
                }
            }
        }
    }
    let tz = tz as u8;
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    for (idx, &x) in vals.iter().enumerate() {
        if mask.value(idx) {
            let q = if tz == 0 {
                f64_to_ordered_tz0(x)
            } else {
                f64_to_ordered_quant(x, tz, width_mask, top_bit)
            };
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            if idx % step == 0 {
                sample.push(q);
            }
        }
    }
    if global_min > global_max {
        global_min = 0;
        global_max = 0;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let fill = global_min;
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            if tz == 0 {
                for (j, (d, &x)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                    *d = if mask.value(start + j) {
                        f64_to_ordered_tz0(x)
                    } else {
                        fill
                    };
                }
            } else {
                for (j, (d, &x)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                    *d = if mask.value(start + j) {
                        f64_to_ordered_quant(x, tz, width_mask, top_bit)
                    } else {
                        fill
                    };
                }
            }
        });
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
    }
}

/// Encoder for `f32` slices.
pub(crate) fn encode_f32_learned(
    vals: &[f32],
    mask: &Mask,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = vals.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    if mask.all_true() {
        return binned::encode_f32_learned(vals, block_size).into();
    }
    let mut tz = 23u32;
    for (idx, &x) in vals.iter().enumerate() {
        if mask.value(idx) {
            let b = x.to_bits();
            if b != 0 && b != (1u32 << 31) {
                tz = tz.min(b.trailing_zeros());
                if tz == 0 {
                    break;
                }
            }
        }
    }
    let tz = tz as u8;
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    for (idx, &x) in vals.iter().enumerate() {
        if mask.value(idx) {
            let q = f32_to_ordered_quant(x, tz, width_mask, top_bit);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            if idx % step == 0 {
                sample.push(q);
            }
        }
    }
    if global_min > global_max {
        global_min = 0;
        global_max = 0;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let fill = global_min;
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            for (j, (d, &x)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                *d = if mask.value(start + j) {
                    f32_to_ordered_quant(x, tz, width_mask, top_bit)
                } else {
                    fill
                };
            }
        });
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
    }
}

/// Encoder for `f16` slices.
pub(crate) fn encode_f16_learned(
    vals: &[f16],
    mask: &Mask,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = vals.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    let all_valid = mask.all_true();
    let mut tz = 10u32;
    for (idx, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(idx) {
            let b = x.to_bits();
            if b != 0 && b != (1u16 << 15) {
                tz = tz.min(b.trailing_zeros());
                if tz == 0 {
                    break;
                }
            }
        }
    }
    let tz = tz as u8;
    let width_mask = u16::MAX >> tz;
    let top_bit = 1u16 << (15 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    for (idx, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(idx) {
            let q = f16_to_ordered_quant(x, tz, width_mask, top_bit);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            if idx % step == 0 {
                sample.push(q);
            }
        }
    }
    if global_min > global_max {
        global_min = 0;
        global_max = 0;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let fill = global_min;
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            if all_valid {
                for (d, &x) in dst.iter_mut().zip(slice.iter()) {
                    *d = f16_to_ordered_quant(x, tz, width_mask, top_bit);
                }
            } else {
                for (j, (d, &x)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                    *d = if mask.value(start + j) {
                        f16_to_ordered_quant(x, tz, width_mask, top_bit)
                    } else {
                        fill
                    };
                }
            }
        });
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
    }
}

/// Encodes `i64` values via order-preserving `x ^ (1 << 63)` + DP-learned bins + 4-way packing.
pub(crate) fn encode_i64_learned(
    vals: &[i64],
    mask: &Mask,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = vals.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    if mask.all_true() {
        return binned::encode_i64_learned(vals, block_size).into();
    }
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    for (idx, &x) in vals.iter().enumerate() {
        if mask.value(idx) {
            let q = x.cast_unsigned() ^ (1u64 << 63);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            if idx % step == 0 {
                sample.push(q);
            }
        }
    }
    if global_min > global_max {
        global_min = 0;
        global_max = 0;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let fill = global_min;
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            for (j, (d, &x)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                *d = if mask.value(start + j) {
                    x.cast_unsigned() ^ (1u64 << 63)
                } else {
                    fill
                };
            }
        });
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers,
        ebits,
    }
}

/// Encodes `u64` values via DP-learned bins + 4-way packing.
pub(crate) fn encode_u64_learned(
    vals: &[u64],
    mask: &Mask,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = vals.len();
    if n == 0 || matches!(mask, Mask::AllFalse(_)) {
        return EncodedBinnedParts {
            syms: vec![0u8; n],
            raw_lane_offsets: Vec::new(),
            raw_bits: Vec::new(),
            tz: 0,
            lowers: vec![0],
            ebits: vec![0],
        };
    }
    if mask.all_true() {
        return binned::encode_u64_learned(vals, block_size).into();
    }
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    for (idx, &q) in vals.iter().enumerate() {
        if mask.value(idx) {
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            if idx % step == 0 {
                sample.push(q);
            }
        }
    }
    if global_min > global_max {
        global_min = 0;
        global_max = 0;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let fill = global_min;
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
            let slice = &vals[start..start + dst.len()];
            for (j, (d, &q)) in dst.iter_mut().zip(slice.iter()).enumerate() {
                *d = if mask.value(start + j) { q } else { fill };
            }
        });
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz: 0,
        lowers,
        ebits,
    }
}

// Estimation is repeated across candidates and children. Bound the quadratic
// interval search with quantiles, then score the bins against the entire sample.
// The actual encoder still learns its table from the full training sample.
fn estimate_explicit(sample: &mut [u64], n: usize, ordered_tree: bool) -> Option<f64> {
    const QUANTILES: usize = 32;
    sample.sort_unstable();
    let sn = sample.len();
    let min = *sample.first()?;
    let max = *sample.last()?;
    let mut training = [0; QUANTILES];
    let points = if sn <= QUANTILES {
        &mut *sample
    } else {
        for (i, q) in training.iter_mut().enumerate() {
            *q = sample[i * (sn - 1) / (QUANTILES - 1)];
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
            None => sn,
        };
        counts[bin] = (end - start) as u64;
        raw_bits += counts[bin] * u64::from(width);
        start = end;
    }
    let estimate = |opts: crate::ByteOptions| {
        pivco::estimate_byte_compressed_bits(
            &counts,
            sn,
            DEFAULT_BINNED_BLOCK_SIZE,
            opts.with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
        )
        .ok()
        .map(|(bits, _)| bits)
    };
    let mut bits = estimate(crate::ByteOptions::pha())?;
    if ordered_tree {
        bits = bits.min(estimate(crate::ByteOptions::op_pha())?);
    }
    let overhead = (lowers.len() * 9 + n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE) * 16 + 32) * 8;
    Some((bits as f64 + raw_bits as f64) / sn as f64 + overhead as f64 / n as f64)
}

// Use short consecutive runs spread over the column. A single fixed stride
// can keep sampling the same value in periodic inputs.
fn sample_values<T: Copy, U>(values: &[T], mask: &Mask, map: impl Fn(T) -> U) -> Vec<U> {
    const RUN: usize = 16;
    const LIMIT: usize = 2048;
    let stride = values.len().div_ceil(LIMIT).max(1) * RUN;
    let mut sample = Vec::with_capacity(values.len().min(LIMIT));
    let all_valid = mask.all_true();
    for (i, chunk) in values.chunks(stride).enumerate() {
        let run = &chunk[..RUN.min(chunk.len())];
        if all_valid {
            sample.extend(run.iter().copied().map(&map));
        } else {
            for (j, &x) in run.iter().enumerate() {
                if mask.value(i * stride + j) {
                    sample.push(map(x));
                }
            }
        }
    }
    sample
}

/// Fast estimated bits-per-value for an explicit f64 bin table.
pub fn estimate_learned_f64_bpv(vals: &[f64], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 {
        return None;
    }
    let values = sample_values(vals, mask, std::convert::identity);
    let bits = values.iter().fold(0, |acc, v| acc | v.to_bits());
    let tz = bits.trailing_zeros().min(52) as u8;
    let mut sample: Vec<_> = values
        .into_iter()
        .map(|x| f64_to_ordered_quant(x, tz, u64::MAX >> tz, 1 << (63 - tz)))
        .collect();
    estimate_explicit(&mut sample, vals.len(), true)
}

/// Fast estimated bits-per-value for an explicit f32 bin table.
pub fn estimate_learned_f32_bpv(vals: &[f32], mask: &Mask) -> Option<f64> {
    if vals.len() < 256 {
        return None;
    }
    let values = sample_values(vals, mask, std::convert::identity);
    let bits = values.iter().fold(0, |acc, v| acc | v.to_bits());
    let tz = bits.trailing_zeros().min(23) as u8;
    let mut sample: Vec<_> = values
        .into_iter()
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
    let all_nonneg = *sample_ordered.iter().min()? >= bias;
    let sn = sample_ordered.len();
    let m = sn as f64;
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let block_overhead_bpv = ((num_blocks * 16 + 32) * 8) as f64 / (n as f64);

    let dict_bpv = |distinct: usize| {
        (distinct * 4 <= sn).then(|| {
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
        let sym_bits = pivco::estimate_byte_compressed_bits(
            &counts,
            sn,
            DEFAULT_BINNED_BLOCK_SIZE,
            crate::ByteOptions::pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
        )
        .ok()?
        .0;
        let bpv = (sym_bits as f64 + raw_bits_total as f64) / m + block_overhead_bpv;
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
    sample_values(values, mask, |x| (x.into() + i128::from(bias)) as u64)
}
