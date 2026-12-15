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
pub(crate) use binned::find_bin_256;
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

/// Unpacks one full 4-way interleaved block of `syms` into `dst_ordered` (`u64` quantized ordered
/// values). Caller guarantees `dst_ordered.len() == syms.len()` and `raw_bits` has >=16B trailing
/// slack when `max_ebits > 0`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn unpack_block_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_lut: &[u64; 256],
    eb_lut: &[u8; 256],
    mask_lut: &[u64; 256],
    max_ebits: u8,
    dst_ordered: &mut [u64],
) {
    let luts = DecodeLuts {
        lo: *lo_lut,
        eb: *eb_lut,
        mask: *mask_lut,
    };
    // SAFETY: Caller guarantees `raw_bits` has 16 bytes of trailing slack when `max_ebits > 0`.
    unsafe {
        binned::unpack_block_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            &luts,
            max_ebits,
            dst_ordered,
        );
    }
}

/// Unpacks one full 4-way interleaved block of `syms`, converting each ordered value with `conv`
/// and writing it straight into `dst`.
///
/// Writing the output type directly avoids staging the block as `u64` and narrowing it in a
/// second pass.
///
/// # Safety
///
/// `dst.len() == syms.len()`, and when `max_ebits > 0`, `raw_bits` must hold every lane of this
/// block starting at `lane_byte_offs` plus 16 bytes of trailing slack.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::inline_always,
    reason = "plain #[inline] leaves the per-value conversion behind a call and decodes 6-25% slower"
)]
#[inline(always)]
pub(crate) unsafe fn unpack_block_4way_map<T>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
    conv: impl Fn(u64) -> T,
) {
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms) {
            *d = conv(luts.lo[usize::from(s)]);
        }
        return;
    }
    let raw = raw_bits.as_ptr();
    let mut bo = lane_byte_offs.map(|o| o * 8);
    // One value of `lane`: its bits start at `bo[lane]`; read a word covering them, shift, mask
    // and rebase on the bin's lower bound.
    macro_rules! value {
        ($s:expr, $lane:expr, $word:ty) => {{
            let s = usize::from($s);
            let b = bo[$lane];
            let w = raw.add(b >> 3).cast::<$word>().read_unaligned();
            bo[$lane] = b + usize::from(*luts.eb.get_unchecked(s));
            conv(
                luts.lo
                    .get_unchecked(s)
                    .wrapping_add(((w >> (b & 7)) as u64) & *luts.mask.get_unchecked(s)),
            )
        }};
    }
    macro_rules! unpack {
        ($word:ty) => {
            // SAFETY: The caller guarantees `dst.len() == blen` and that `raw_bits` covers every
            // read, including a 16-byte over-read past the last lane.
            unsafe {
                let mut quads = syms.chunks_exact(4).zip(dst.chunks_exact_mut(4));
                for (s, d) in &mut quads {
                    d[0] = value!(s[0], 0, $word);
                    d[1] = value!(s[1], 1, $word);
                    d[2] = value!(s[2], 2, $word);
                    d[3] = value!(s[3], 3, $word);
                }
                let tail = blen - blen % 4;
                for (s, d) in syms[tail..].iter().zip(&mut dst[tail..]) {
                    *d = value!(*s, 0, $word);
                }
            }
        };
    }
    // A `u64` read covers any value of at most 57 bits at a bit offset of up to 7.
    if max_ebits <= 57 {
        unpack!(u64);
    } else {
        unpack!(u128);
    }
}

/// Encodes non-negative `u64` values using the implicit `Pow2` bin table (`O(1)` `leading_zeros`,
/// zero DP, zero binary search) and 4-way interleaved `raw_bits`.
pub(crate) fn encode_ordered_pow2(
    vals: &[u64],
    _max_val: u64,
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    binned::encode_pow2_u64(vals, block_size)
}

/// Encodes already-ordered `u64` integer values (with nulls filled to `global_min`) via DP-learned
/// bins and 4-way packing.
pub(crate) fn encode_ordered_learned(
    ordered: &[u64],
    mask: &Mask,
    global_min: u64,
    global_max: u64,
    block_size: usize,
) -> EncodedBinnedParts {
    let n = ordered.len();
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
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let all_valid = mask.all_true();
    let mut i = 0;
    while i < n {
        if all_valid || mask.value(i) {
            sample.push(ordered[i]);
        }
        i += step;
    }
    if sample.is_empty() {
        sample.push(global_min);
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(ordered, &lowers, &ebits, block_size);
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

/// Fast estimated bits-per-value for `BinTable::Explicit` on an `f64` sample.
pub fn estimate_learned_f64_bpv(vals: &[f64], mask: &Mask) -> Option<f64> {
    let n = vals.len();
    if n < 256 || matches!(mask, Mask::AllFalse(_)) {
        return None;
    }
    let sample_cap = 8_192usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut tz = 52u32;
    let mut i = 0;
    while i < n {
        if mask.value(i) {
            let b = vals[i].to_bits();
            if b != 0 && b != (1u64 << 63) {
                tz = tz.min(b.trailing_zeros());
            }
        }
        i += step;
    }
    let tz = tz as u8;
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);

    let mut sample = Vec::with_capacity(sample_cap);
    let mut mn = u64::MAX;
    let mut mx = 0u64;
    i = 0;
    while i < n {
        if mask.value(i) {
            let q = if tz == 0 {
                f64_to_ordered_tz0(vals[i])
            } else {
                f64_to_ordered_quant(vals[i], tz, width_mask, top_bit)
            };
            mn = mn.min(q);
            mx = mx.max(q);
            sample.push(q);
        }
        i += step;
    }
    if sample.is_empty() {
        return None;
    }
    if mn == mx {
        return Some(0.1);
    }
    let sn = sample.len();
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, mn, mx);
    let num_bins = lowers.len();
    let mut counts = [0u64; 256];
    for &u in &sample {
        let idx = lowers.partition_point(|&lo| lo <= u).saturating_sub(1);
        counts[idx] += 1;
    }
    let pha_bits = pivco::estimate_byte_compressed_bits(
        &counts,
        sn,
        DEFAULT_BINNED_BLOCK_SIZE,
        crate::ByteOptions::pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
    )
    .ok()?
    .0;
    let op_bits = pivco::estimate_byte_compressed_bits(
        &counts,
        sn,
        DEFAULT_BINNED_BLOCK_SIZE,
        crate::ByteOptions::op_pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
    )
    .ok()?
    .0;
    let sym_bits = pha_bits.min(op_bits) as f64;
    let raw_bits: f64 = counts
        .iter()
        .enumerate()
        .take(num_bins)
        .map(|(i, &c)| (c as f64) * f64::from(ebits[i]))
        .sum();
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let overhead_bpv = ((num_bins * 9 + num_blocks * 16 + 32) * 8) as f64 / (n as f64);
    Some((sym_bits + raw_bits) / (sn as f64) + overhead_bpv)
}

/// Fast estimated bits-per-value for `BinTable::Explicit` on an `f32` sample.
pub fn estimate_learned_f32_bpv(vals: &[f32], mask: &Mask) -> Option<f64> {
    let n = vals.len();
    if n < 256 || matches!(mask, Mask::AllFalse(_)) {
        return None;
    }
    let sample_cap = 8_192usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut tz = 23u32;
    let mut i = 0;
    while i < n {
        if mask.value(i) {
            let b = vals[i].to_bits();
            if b != 0 && b != (1u32 << 31) {
                tz = tz.min(b.trailing_zeros());
            }
        }
        i += step;
    }
    let tz = tz as u8;
    let width_mask = u32::MAX >> tz;
    let top_bit = 1u32 << (31 - tz);

    let mut sample = Vec::with_capacity(sample_cap);
    let mut mn = u64::MAX;
    let mut mx = 0u64;
    i = 0;
    while i < n {
        if mask.value(i) {
            let q = f32_to_ordered_quant(vals[i], tz, width_mask, top_bit);
            mn = mn.min(q);
            mx = mx.max(q);
            sample.push(q);
        }
        i += step;
    }
    if sample.is_empty() {
        return None;
    }
    if mn == mx {
        return Some(0.1);
    }
    let sn = sample.len();
    let (lowers, ebits) = learn_bins_dp(&mut sample, n, mn, mx);
    let num_bins = lowers.len();
    let mut counts = [0u64; 256];
    for &u in &sample {
        let idx = lowers.partition_point(|&lo| lo <= u).saturating_sub(1);
        counts[idx] += 1;
    }
    let pha_bits = pivco::estimate_byte_compressed_bits(
        &counts,
        sn,
        DEFAULT_BINNED_BLOCK_SIZE,
        crate::ByteOptions::pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
    )
    .ok()?
    .0;
    let op_bits = pivco::estimate_byte_compressed_bits(
        &counts,
        sn,
        DEFAULT_BINNED_BLOCK_SIZE,
        crate::ByteOptions::op_pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
    )
    .ok()?
    .0;
    let sym_bits = pha_bits.min(op_bits) as f64;
    let raw_bits: f64 = counts
        .iter()
        .enumerate()
        .take(num_bins)
        .map(|(i, &c)| (c as f64) * f64::from(ebits[i]))
        .sum();
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let overhead_bpv = ((num_bins * 9 + num_blocks * 16 + 32) * 8) as f64 / (n as f64);
    Some((sym_bits + raw_bits) / (sn as f64) + overhead_bpv)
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

/// Evaluates both `Pow2` (when `min >= 0`) and DP-learned `Explicit` bin tables on a sampled
/// integer array, returning the winning [`BinnedIntStrategy`] and its estimated bits per value.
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
    let sample_cap = 4_096usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample_ordered = Vec::with_capacity(sample_cap + 1);
    let mut sample_raw_nonneg = Vec::with_capacity(sample_cap + 1);
    let mut all_nonneg = true;
    let mut gmin = u64::MAX;
    let mut gmax = 0u64;

    let all_valid = mask.all_true();
    let push_sample = |ord: u64,
                       nonneg: Option<u64>,
                       sample_ordered: &mut Vec<u64>,
                       sample_raw_nonneg: &mut Vec<u64>,
                       all_nonneg: &mut bool,
                       gmin: &mut u64,
                       gmax: &mut u64| {
        *gmin = (*gmin).min(ord);
        *gmax = (*gmax).max(ord);
        sample_ordered.push(ord);
        if let Some(v) = nonneg {
            sample_raw_nonneg.push(v);
        } else {
            *all_nonneg = false;
        }
    };

    let mut i = 0;
    while i < n {
        if all_valid || mask.value(i) {
            match ptype {
                PType::U8 => {
                    let v = u64::from(prim.as_slice::<u8>()[i]);
                    push_sample(
                        v,
                        Some(v),
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::U16 => {
                    let v = u64::from(prim.as_slice::<u16>()[i]);
                    push_sample(
                        v,
                        Some(v),
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::U32 => {
                    let v = u64::from(prim.as_slice::<u32>()[i]);
                    push_sample(
                        v,
                        Some(v),
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::U64 => {
                    let v = prim.as_slice::<u64>()[i];
                    push_sample(
                        v,
                        Some(v),
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::I8 => {
                    let x = prim.as_slice::<i8>()[i];
                    let ord = u64::from((x as u8) ^ 0x80);
                    let nonneg = (x >= 0).then_some(x as u64);
                    push_sample(
                        ord,
                        nonneg,
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::I16 => {
                    let x = prim.as_slice::<i16>()[i];
                    let ord = u64::from((x as u16) ^ 0x8000);
                    let nonneg = (x >= 0).then_some(x as u64);
                    push_sample(
                        ord,
                        nonneg,
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::I32 => {
                    let x = prim.as_slice::<i32>()[i];
                    let ord = u64::from((x as u32) ^ 0x8000_0000);
                    let nonneg = (x >= 0).then_some(x as u64);
                    push_sample(
                        ord,
                        nonneg,
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                PType::I64 => {
                    let x = prim.as_slice::<i64>()[i];
                    let ord = (x as u64) ^ (1u64 << 63);
                    let nonneg = (x >= 0).then_some(x as u64);
                    push_sample(
                        ord,
                        nonneg,
                        &mut sample_ordered,
                        &mut sample_raw_nonneg,
                        &mut all_nonneg,
                        &mut gmin,
                        &mut gmax,
                    );
                }
                _ => return None,
            }
        }
        i += step;
    }

    if sample_ordered.is_empty() {
        return None;
    }
    let sn = sample_ordered.len();
    let m = sn as f64;
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let block_overhead_bpv = ((num_blocks * 16 + 32) * 8) as f64 / (n as f64);

    // 1. Evaluate implicit Pow2 table when every sampled value is non-negative.
    let pow2_bpv = if all_nonneg {
        let mut counts = [0u64; 256];
        let mut raw_bits_total = 0u64;
        for &v in &sample_raw_nonneg {
            let s = pow2_sym(v);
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
        Some((sym_bits as f64 + raw_bits_total as f64) / m + block_overhead_bpv)
    } else {
        None
    };

    // 2. Evaluate DP-learned Explicit bin table (include amortized table metadata cost).
    let mut dp_sample = sample_ordered.clone();
    let (lowers, ebits) = learn_bins_dp(&mut dp_sample, n, gmin, gmax);
    let mut counts = [0u64; 256];
    let mut raw_bits_total = 0u64;
    let last_bin = lowers.len() - 1;
    let mut lowers_256 = [u64::MAX; 256];
    for (idx, &lo) in lowers.iter().enumerate() {
        lowers_256[idx] = lo;
    }
    for &u in &sample_ordered {
        let b = find_bin_256(&lowers_256, last_bin, u);
        counts[b] += 1;
        raw_bits_total += u64::from(ebits[b]);
    }
    let sym_bits = pivco::estimate_byte_compressed_bits(
        &counts,
        sn,
        DEFAULT_BINNED_BLOCK_SIZE,
        crate::ByteOptions::pha().with_block_size(DEFAULT_BINNED_BLOCK_SIZE),
    )
    .ok()?
    .0;
    let table_bpv = ((lowers.len() * 9) * 8) as f64 / (n as f64);
    let explicit_bpv =
        (sym_bits as f64 + raw_bits_total as f64) / m + block_overhead_bpv + table_bpv;

    let distinct = dp_sample.chunk_by(|a, b| a == b).count();
    let dict_bpv = (distinct * 4 <= sn).then(|| {
        let full_width = ptype.bit_width() as f64;
        f64::from(usize::BITS - distinct.saturating_sub(1).leading_zeros())
            + (distinct as f64 * full_width) / (n as f64)
    });

    let (strategy, bpv) = match pow2_bpv {
        // Prefer Pow2 on ties or within 0.05 bpv (faster encode + 0 table metadata).
        Some(p) if p <= explicit_bpv + 0.05 => (BinnedIntStrategy::Pow2, p),
        _ => (BinnedIntStrategy::Explicit, explicit_bpv),
    };
    Some(IntBinnedEstimate {
        strategy,
        bpv,
        dict_bpv,
    })
}
