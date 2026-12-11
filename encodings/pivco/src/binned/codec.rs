// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DP-learned bin table, order-preserving float bijection (`FloatOrdered` + `FloatQuant`),
//! and 4-way interleaved branchless `raw_bits` packing and unpacking for [`Binned`](super::Binned).

#![expect(
    clippy::cast_possible_truncation,
    clippy::cognitive_complexity,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]

use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_mask::Mask;

/// Default rows per independently decodable block (`8,192`).
pub const DEFAULT_BINNED_BLOCK_SIZE: usize = 8192;

/// Maximum DP-learned bins before contiguous gap insertion (`<= 256` total bins after gaps).
const MAX_DP_BINS: usize = 120;

/// Maximum `bpv` penalty allowed when auto-promoting default `PHA` to `OrderPreserving` (`OP-PHA`).
const OP_PHA_PROMOTE_MAX_PENALTY_BPV: f64 = 0.02;

// ---------------------------------------------------------------------------
// Order-preserving float <-> u64 bijection with FloatQuant trailing-zero shift
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn f64_to_ordered_tz0(x: f64) -> u64 {
    let b = x.to_bits();
    let mask = ((b as i64) >> 63) as u64 | (1u64 << 63);
    b ^ mask
}

#[inline]
pub(crate) fn ordered_to_f64_tz0(u: u64) -> f64 {
    let mask = (((u ^ (1u64 << 63)) as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(u ^ mask)
}

#[inline]
pub(crate) fn f64_to_ordered_quant(x: f64, tz: u8, width_mask: u64, top_bit: u64) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i64) < 0 { width_mask } else { top_bit };
    shifted ^ mask
}

#[inline]
pub(crate) fn ordered_quant_to_f64(q: u64, tz: u8, width_mask: u64, top_bit: u64) -> f64 {
    let mask = if (q & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f64::from_bits((q ^ mask) << tz)
}

#[inline]
pub(crate) fn f32_to_ordered_quant(x: f32, tz: u8, width_mask: u32, top_bit: u32) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i32) < 0 { width_mask } else { top_bit };
    u64::from(shifted ^ mask)
}

#[inline]
pub(crate) fn ordered_quant_to_f32(q: u64, tz: u8, width_mask: u32, top_bit: u32) -> f32 {
    let q32 = q as u32;
    let mask = if (q32 & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f32::from_bits((q32 ^ mask) << tz)
}

#[inline]
pub(crate) fn f16_to_ordered_quant(x: f16, tz: u8, width_mask: u16, top_bit: u16) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i16) < 0 { width_mask } else { top_bit };
    u64::from(shifted ^ mask)
}

#[inline]
pub(crate) fn ordered_quant_to_f16(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> f16 {
    let q16 = q as u16;
    let mask = if (q16 & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f16::from_bits((q16 ^ mask) << tz)
}

/// Maximum valid `tz` shift for a float `PType`.
pub(crate) fn max_tz_for(ptype: PType) -> u8 {
    match ptype {
        PType::F16 => 10,
        PType::F32 => 23,
        PType::F64 => 52,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Branchless 6/7-step binary search on padded `lowers`
// ---------------------------------------------------------------------------

#[inline]
fn find_bin_8(lowers: &[u64; 8], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_16(lowers: &[u64; 16], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_32(lowers: &[u64; 32], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_64(lowers: &[u64; 64], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_128(lowers: &[u64; 128], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_256(lowers: &[u64; 256], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 128] <= u {
        idx += 128;
    }
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

// ---------------------------------------------------------------------------
// Sampled O(M^2 * K) DP bin learner with heavy-hitter isolation & zero patches
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ElemInterval {
    min: u64,
    max: u64,
    count: u64,
}

/// Learns `<= 128` sorted, contiguous bins `(lowers, ebits)` covering `[global_min, global_max]`
/// with zero patches from a strided sample `sample`.
pub(crate) fn learn_bins_dp(
    sample: &mut [u64],
    total_valid: usize,
    global_min: u64,
    global_max: u64,
) -> (Vec<u64>, Vec<u8>) {
    if global_min >= global_max {
        return (vec![global_min], vec![0]);
    }
    if sample.is_empty() {
        let span = global_max - global_min;
        let eb = (64 - span.leading_zeros()) as u8;
        return (vec![global_min], vec![eb]);
    }
    sample.sort_unstable();
    let sn = sample.len();

    let mut splitters: Vec<u64> = Vec::with_capacity(256);
    const QUANTILE_SPLITS: usize = 160;
    for k in 1..QUANTILE_SPLITS {
        splitters.push(sample[k * sn / QUANTILE_SPLITS]);
    }
    let hh_thresh = (sn / 300).max(2);
    let mut idx = 0;
    while idx < sn {
        let v = sample[idx];
        let mut end = idx + 1;
        while end < sn && sample[end] == v {
            end += 1;
        }
        if end - idx >= hh_thresh {
            splitters.push(v);
            if let Some(next_v) = v.checked_add(1) {
                splitters.push(next_v);
            }
        }
        idx = end;
    }
    splitters.sort_unstable();
    splitters.dedup();
    if splitters.len() > 220 {
        let stride_s = splitters.len() as f64 / 220.0;
        splitters = (0..220)
            .map(|k| splitters[(k as f64 * stride_s) as usize])
            .collect();
        splitters.dedup();
    }

    let mut intervals: Vec<ElemInterval> = Vec::with_capacity(splitters.len() + 1);
    let mut s_idx = 0usize;
    let mut sp_idx = 0usize;
    while s_idx < sn {
        while sp_idx < splitters.len() && splitters[sp_idx] <= sample[s_idx] {
            sp_idx += 1;
        }
        let limit = if sp_idx < splitters.len() {
            splitters[sp_idx]
        } else {
            u64::MAX
        };
        let start = s_idx;
        let lo = sample[start];
        while s_idx < sn && (sp_idx == splitters.len() || sample[s_idx] < limit) {
            s_idx += 1;
        }
        intervals.push(ElemInterval {
            min: lo,
            max: sample[s_idx - 1],
            count: (s_idx - start) as u64,
        });
    }

    let m = intervals.len();
    let k_max = MAX_DP_BINS.min(m);
    let scale = (total_valid.max(1) as f64) / (sn as f64);
    let mut pref = vec![0u64; m + 1];
    for i in 0..m {
        pref[i + 1] = pref[i] + intervals[i].count;
    }
    let log2_sn = (sn as f64).log2();
    const BIN_META_BITS: f64 = 80.0;

    let bin_cost = |l: usize, r: usize| -> f64 {
        let c = pref[r] - pref[l];
        let span = intervals[r - 1].max - intervals[l].min;
        let ebits = if span == 0 {
            0u32
        } else {
            64 - span.leading_zeros()
        };
        let c_f = c as f64;
        (c_f * scale) * (log2_sn - c_f.log2() + ebits as f64) + BIN_META_BITS
    };

    let mut prev = vec![f64::INFINITY; m + 1];
    let mut curr = vec![f64::INFINITY; m + 1];
    let mut parent = vec![vec![0u16; m + 1]; k_max + 1];
    for j in 1..=m {
        prev[j] = bin_cost(0, j);
    }
    let mut best_k = 1usize;
    let mut best_cost = prev[m];
    for k in 2..=k_max {
        curr.fill(f64::INFINITY);
        for j in k..=m {
            let mut best = f64::INFINITY;
            let mut best_i = k - 1;
            for l in (k - 1)..j {
                let c = prev[l] + bin_cost(l, j);
                if c < best {
                    best = c;
                    best_i = l;
                }
            }
            curr[j] = best;
            parent[k][j] = best_i as u16;
        }
        if curr[m] < best_cost {
            best_cost = curr[m];
            best_k = k;
        }
        std::mem::swap(&mut prev, &mut curr);
        if k >= best_k + 4 {
            break;
        }
    }

    let mut dp_ranges = Vec::with_capacity(best_k);
    let mut j = m;
    for k in (1..=best_k).rev() {
        let l = parent[k][j] as usize;
        dp_ranges.push((intervals[l].min, intervals[j - 1].max));
        j = l;
    }
    dp_ranges.reverse();

    let mut lowers = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut ebits = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut push = |lo: u64, hi: u64| {
        let span = hi - lo;
        let eb = if span == 0 {
            0
        } else {
            (64 - span.leading_zeros()) as u8
        };
        lowers.push(lo);
        ebits.push(eb);
    };
    if global_min < dp_ranges[0].0 {
        push(global_min, dp_ranges[0].0 - 1);
    }
    for (idx, &(lo, hi)) in dp_ranges.iter().enumerate() {
        push(lo, hi);
        if idx + 1 < dp_ranges.len() {
            let next_lo = dp_ranges[idx + 1].0;
            if let Some(gap_lo) = hi.checked_add(1)
                && gap_lo < next_lo
            {
                push(gap_lo, next_lo - 1);
            }
        }
    }
    if let Some(&(_, last_hi)) = dp_ranges.last()
        && last_hi < global_max
    {
        push(last_hi + 1, global_max);
    }
    (lowers, ebits)
}

/// Fast estimated bits-per-value for `BinTable::Learned` on a sample (used by BtrBlocks scheme).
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
    // Amortized bin metadata (9B/bin) + 16B/block lane offsets
    let num_blocks = n.div_ceil(DEFAULT_BINNED_BLOCK_SIZE);
    let overhead_bpv = ((num_bins * 9 + num_blocks * 16 + 32) * 8) as f64 / (n as f64);
    Some((sym_bits + raw_bits) / (sn as f64) + overhead_bpv)
}

/// Fast estimated bits-per-value for `BinTable::Learned` on `f32` values.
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

// ---------------------------------------------------------------------------
// 4-way interleaved branchless packing & unpacking
// ---------------------------------------------------------------------------

#[inline]
unsafe fn write_bits_u64(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u64>();
        p.write_unaligned(p.read_unaligned() | (delta << (bit_off & 7)));
    }
}

#[inline]
unsafe fn write_bits_u128(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u128>();
        p.write_unaligned(p.read_unaligned() | ((delta as u128) << (bit_off & 7)));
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

/// Packs a single block of `ordered` values into `block_syms` + 4 lane scratch buffers.
#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_block_4way(
    block_vals: &[u64],
    block_syms: &mut [u8],
    lowers_256: &[u64; 256],
    ebits_256: &[u8; 256],
    num_bins: usize,
    max_ebits: u8,
    p0: *mut u8,
    p1: *mut u8,
    p2: *mut u8,
    p3: *mut u8,
) -> [usize; 4] {
    let blen = block_vals.len();
    let quads = blen / 4;
    let last_bin = num_bins - 1;
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);

    macro_rules! pack_loop_u64 {
        ($n:expr, $find:ident) => {{
            let mut l = [u64::MAX; $n];
            l.copy_from_slice(&lowers_256[..$n]);
            for q in 0..quads {
                let base = q * 4;
                let (u0, u1, u2, u3) = (
                    block_vals[base],
                    block_vals[base + 1],
                    block_vals[base + 2],
                    block_vals[base + 3],
                );
                let i0 = $find(&l, last_bin, u0);
                let i1 = $find(&l, last_bin, u1);
                let i2 = $find(&l, last_bin, u2);
                let i3 = $find(&l, last_bin, u3);
                block_syms[base] = i0 as u8;
                block_syms[base + 1] = i1 as u8;
                block_syms[base + 2] = i2 as u8;
                block_syms[base + 3] = i3 as u8;
                // SAFETY: `p0..p3` have >= 16B slack past max written bit.
                unsafe {
                    write_bits_u64(p0, bo0, u0.wrapping_sub(l[i0]));
                    write_bits_u64(p1, bo1, u1.wrapping_sub(l[i1]));
                    write_bits_u64(p2, bo2, u2.wrapping_sub(l[i2]));
                    write_bits_u64(p3, bo3, u3.wrapping_sub(l[i3]));
                }
                bo0 += usize::from(ebits_256[i0]);
                bo1 += usize::from(ebits_256[i1]);
                bo2 += usize::from(ebits_256[i2]);
                bo3 += usize::from(ebits_256[i3]);
            }
            for i in (quads * 4)..blen {
                let u = block_vals[i];
                let idx = $find(&l, last_bin, u);
                block_syms[i] = idx as u8;
                // SAFETY: `p0` has >= 16B slack.
                unsafe { write_bits_u64(p0, bo0, u.wrapping_sub(l[idx])) };
                bo0 += usize::from(ebits_256[idx]);
            }
        }};
    }

    if max_ebits <= 56 {
        if num_bins <= 8 {
            pack_loop_u64!(8, find_bin_8);
        } else if num_bins <= 16 {
            pack_loop_u64!(16, find_bin_16);
        } else if num_bins <= 32 {
            pack_loop_u64!(32, find_bin_32);
        } else if num_bins <= 64 {
            pack_loop_u64!(64, find_bin_64);
        } else if num_bins <= 128 {
            pack_loop_u64!(128, find_bin_128);
        } else {
            pack_loop_u64!(256, find_bin_256);
        }
    } else {
        for q in 0..quads {
            let base = q * 4;
            let (u0, u1, u2, u3) = (
                block_vals[base],
                block_vals[base + 1],
                block_vals[base + 2],
                block_vals[base + 3],
            );
            let i0 = find_bin_256(lowers_256, last_bin, u0);
            let i1 = find_bin_256(lowers_256, last_bin, u1);
            let i2 = find_bin_256(lowers_256, last_bin, u2);
            let i3 = find_bin_256(lowers_256, last_bin, u3);
            block_syms[base] = i0 as u8;
            block_syms[base + 1] = i1 as u8;
            block_syms[base + 2] = i2 as u8;
            block_syms[base + 3] = i3 as u8;
            // SAFETY: `p0..p3` have >= 16B slack.
            unsafe {
                write_bits_u128(p0, bo0, u0.wrapping_sub(lowers_256[i0]));
                write_bits_u128(p1, bo1, u1.wrapping_sub(lowers_256[i1]));
                write_bits_u128(p2, bo2, u2.wrapping_sub(lowers_256[i2]));
                write_bits_u128(p3, bo3, u3.wrapping_sub(lowers_256[i3]));
            }
            bo0 += usize::from(ebits_256[i0]);
            bo1 += usize::from(ebits_256[i1]);
            bo2 += usize::from(ebits_256[i2]);
            bo3 += usize::from(ebits_256[i3]);
        }
        for i in (quads * 4)..blen {
            let u = block_vals[i];
            let idx = find_bin_256(lowers_256, last_bin, u);
            block_syms[i] = idx as u8;
            // SAFETY: `p0` has >= 16B slack.
            unsafe { write_bits_u128(p0, bo0, u.wrapping_sub(lowers_256[idx])) };
            bo0 += usize::from(ebits_256[idx]);
        }
    }
    [bo0, bo1, bo2, bo3]
}

/// Packs `ordered` values (already mapped to `[global_min, global_max]`) into `syms` + 4-way
/// interleaved `raw_bits` with `block_size`-row blocks.
pub(crate) fn pack_4way_from_ordered(
    ordered: &[u64],
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    pack_4way_streaming(ordered.len(), lowers, ebits, block_size, |start, dst| {
        dst.copy_from_slice(&ordered[start..start + dst.len()]);
    })
}

/// Zero-heap-copy block-streaming 4-way packer: `fill_block(start, &mut buf[..blen])` fills an
/// L1-resident scratch block of ordered `u64` values, which is immediately packed.
pub(crate) fn pack_4way_streaming(
    n: usize,
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
    mut fill_block: impl FnMut(usize, &mut [u64]),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let num_bins = lowers.len();
    let mut lowers_256 = [u64::MAX; 256];
    let mut ebits_256 = [0u8; 256];
    let mut max_ebits = 0u8;
    for i in 0..num_bins {
        lowers_256[i] = lowers[i];
        ebits_256[i] = ebits[i];
        max_ebits = max_ebits.max(ebits[i]);
    }

    let mut syms = vec![0u8; n];
    let mut block_buf = vec![0u64; block_size.min(n)];
    if max_ebits == 0 {
        let last_bin = num_bins - 1;
        for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
            let blen = block_syms.len();
            fill_block(b_idx * block_size, &mut block_buf[..blen]);
            if num_bins <= 8 {
                let mut l = [u64::MAX; 8];
                l.copy_from_slice(&lowers_256[..8]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_8(&l, last_bin, u) as u8;
                }
            } else if num_bins <= 64 {
                let mut l = [u64::MAX; 64];
                l.copy_from_slice(&lowers_256[..64]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_64(&l, last_bin, u) as u8;
                }
            } else if num_bins <= 128 {
                let mut l = [u64::MAX; 128];
                l.copy_from_slice(&lowers_256[..128]);
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_128(&l, last_bin, u) as u8;
                }
            } else {
                for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                    *dst = find_bin_256(&lowers_256, last_bin, u) as u8;
                }
            }
        }
        return (syms, Vec::new(), Vec::new());
    }

    let num_blocks = n.div_ceil(block_size);
    let lane_cap = block_size.div_ceil(4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity((num_blocks * 4 + 1) * 4);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
        let blen = block_syms.len();
        fill_block(b_idx * block_size, &mut block_buf[..blen]);
        l0[..prev_b[0].min(lane_max_bytes)].fill(0);
        l1[..prev_b[1].min(lane_max_bytes)].fill(0);
        l2[..prev_b[2].min(lane_max_bytes)].fill(0);
        l3[..prev_b[3].min(lane_max_bytes)].fill(0);
        let [bo0, bo1, bo2, bo3] = pack_block_4way(
            &block_buf[..blen],
            block_syms,
            &lowers_256,
            &ebits_256,
            num_bins,
            max_ebits,
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );

        let b0 = bo0.div_ceil(8);
        let b1 = bo1.div_ceil(8);
        let b2 = bo2.div_ceil(8);
        let b3 = bo3.div_ceil(8);
        prev_b = [b0 + 16, b1 + 16, b2 + 16, b3 + 16];

        let o0 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l0[..b0]);
        let o1 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l1[..b1]);
        let o2 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l2[..b2]);
        let o3 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l3[..b3]);

        raw_lane_offsets.extend_from_slice(&o0.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o1.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o2.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o3.to_le_bytes());
    }
    // Trailing end sentinel so prefix+suffix trimming on sliced arrays is exact.
    let end_off = raw_bits.len() as u32;
    raw_lane_offsets.extend_from_slice(&end_off.to_le_bytes());
    raw_bits.resize(raw_bits.len() + 16, 0);
    (syms, raw_lane_offsets, raw_bits)
}

/// Fast zero-intermediate-alloc encoder for `f64` slices with `Mask::AllTrue` or general `Mask`.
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

    let all_valid = mask.all_true();
    let tz = {
        let step = (n / 16_384).max(1);
        let mut t = 52u32;
        let mut i = 0;
        while i < n {
            if all_valid || mask.value(i) {
                let b = vals[i].to_bits();
                if b != 0 && b != (1u64 << 63) {
                    t = t.min(b.trailing_zeros());
                    if t == 0 {
                        break;
                    }
                }
            }
            i += step;
        }
        if t > 0 {
            for (idx, &x) in vals.iter().enumerate() {
                if all_valid || mask.value(idx) {
                    let b = x.to_bits();
                    if b != 0 && b != (1u64 << 63) {
                        t = t.min(b.trailing_zeros());
                        if t == 0 {
                            break;
                        }
                    }
                }
            }
        }
        t as u8
    };

    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;

    if all_valid {
        if tz == 0 {
            for &x in vals {
                let q = f64_to_ordered_tz0(x);
                global_min = global_min.min(q);
                global_max = global_max.max(q);
            }
        } else {
            for &x in vals {
                let q = f64_to_ordered_quant(x, tz, width_mask, top_bit);
                global_min = global_min.min(q);
                global_max = global_max.max(q);
            }
        }
        let sample_cap = 16_384usize.min(n);
        let step = (n / sample_cap).max(1);
        let mut sample = Vec::with_capacity(sample_cap + 1);
        let mut si = 0;
        while si < n {
            let q = if tz == 0 {
                f64_to_ordered_tz0(vals[si])
            } else {
                f64_to_ordered_quant(vals[si], tz, width_mask, top_bit)
            };
            sample.push(q);
            si += step;
        }
        let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
        let (syms, raw_lane_offsets, raw_bits) =
            pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
                let src = &vals[start..start + dst.len()];
                if tz == 0 {
                    for (d, &x) in dst.iter_mut().zip(src.iter()) {
                        *d = f64_to_ordered_tz0(x);
                    }
                } else {
                    for (d, &x) in dst.iter_mut().zip(src.iter()) {
                        *d = f64_to_ordered_quant(x, tz, width_mask, top_bit);
                    }
                }
            });
        return EncodedBinnedParts {
            syms,
            raw_lane_offsets,
            raw_bits,
            tz,
            lowers,
            ebits,
        };
    }

    let mut ordered = Vec::with_capacity(n);
    for (i, &x) in vals.iter().enumerate() {
        if mask.value(i) {
            let q = if tz == 0 {
                f64_to_ordered_tz0(x)
            } else {
                f64_to_ordered_quant(x, tz, width_mask, top_bit)
            };
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            ordered.push(q);
        } else {
            ordered.push(0);
        }
    }
    for (i, slot) in ordered.iter_mut().enumerate() {
        if !mask.value(i) {
            *slot = global_min;
        }
    }

    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut si = 0;
    while si < n {
        if mask.value(si) {
            sample.push(ordered[si]);
        }
        si += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, mask.true_count(), global_min, global_max);
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, &lowers, &ebits, block_size);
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
    let all_valid = mask.all_true();
    let mut tz = 23u32;
    for (i, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(i) {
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
    let mut ordered = Vec::with_capacity(n);
    for (i, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(i) {
            let q = f32_to_ordered_quant(x, tz, width_mask, top_bit);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            ordered.push(q);
        } else {
            ordered.push(0);
        }
    }
    if !all_valid {
        for (i, slot) in ordered.iter_mut().enumerate() {
            if !mask.value(i) {
                *slot = global_min;
            }
        }
    }

    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut si = 0;
    while si < n {
        if all_valid || mask.value(si) {
            sample.push(ordered[si]);
        }
        si += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, mask.true_count(), global_min, global_max);
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, &lowers, &ebits, block_size);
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
    for (i, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(i) {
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
    let mut ordered = Vec::with_capacity(n);
    for (i, &x) in vals.iter().enumerate() {
        if all_valid || mask.value(i) {
            let q = f16_to_ordered_quant(x, tz, width_mask, top_bit);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            ordered.push(q);
        } else {
            ordered.push(0);
        }
    }
    if !all_valid {
        for (i, slot) in ordered.iter_mut().enumerate() {
            if !mask.value(i) {
                *slot = global_min;
            }
        }
    }

    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut si = 0;
    while si < n {
        if all_valid || mask.value(si) {
            sample.push(ordered[si]);
        }
        si += step;
    }
    let (lowers, ebits) = learn_bins_dp(&mut sample, mask.true_count(), global_min, global_max);
    let (syms, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, &lowers, &ebits, block_size);
    EncodedBinnedParts {
        syms,
        raw_lane_offsets,
        raw_bits,
        tz,
        lowers,
        ebits,
    }
}

/// Reads the 4 little-endian `u32` lane byte offsets for `block_idx` from `raw_lane_offsets`.
#[inline]
pub(crate) fn read_lane_offsets(raw_lane_offsets: &[u8], block_idx: usize) -> [usize; 4] {
    let base = block_idx * 16;
    [
        u32::from_le_bytes([
            raw_lane_offsets[base],
            raw_lane_offsets[base + 1],
            raw_lane_offsets[base + 2],
            raw_lane_offsets[base + 3],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 4],
            raw_lane_offsets[base + 5],
            raw_lane_offsets[base + 6],
            raw_lane_offsets[base + 7],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 8],
            raw_lane_offsets[base + 9],
            raw_lane_offsets[base + 10],
            raw_lane_offsets[base + 11],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 12],
            raw_lane_offsets[base + 13],
            raw_lane_offsets[base + 14],
            raw_lane_offsets[base + 15],
        ]) as usize,
    ]
}

/// Unpacks one full 4-way interleaved block of `syms` into `dst_ordered` (`u64` quantized ordered
/// values). Caller guarantees `dst_ordered.len() == syms.len()`.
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
    let blen = syms.len();
    if max_ebits == 0 {
        for (dst, &s) in dst_ordered.iter_mut().zip(syms.iter()) {
            *dst = lo_lut[usize::from(s)];
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: `raw_bits` is validated to have >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *mask_lut.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *mask_lut.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *mask_lut.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = lo_lut
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
            }
        }
    } else {
        // SAFETY: `raw_bits` has >= 16 bytes trailing slack for u128 unaligned reads.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u128>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u128>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add(((w0 >> (bo0 & 7)) as u64) & *mask_lut.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add(((w1 >> (bo1 & 7)) as u64) & *mask_lut.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add(((w2 >> (bo2 & 7)) as u64) & *mask_lut.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add(((w3 >> (bo3 & 7)) as u64) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = lo_lut
                    .get_unchecked(s)
                    .wrapping_add(((w >> (bo0 & 7)) as u64) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
            }
        }
    }
}

/// Fast direct `f64` block unpacker (fuses `ordered_to_f64` directly in register, no scratch u64).
pub(crate) fn unpack_block_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_lut: &[u64; 256],
    eb_lut: &[u8; 256],
    mask_lut: &[u64; 256],
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) {
    let blen = syms.len();
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms.iter()) {
            let q = lo_lut[usize::from(s)];
            *d = if tz == 0 {
                ordered_to_f64_tz0(q)
            } else {
                ordered_quant_to_f64(q, tz, width_mask, top_bit)
            };
        }
        return;
    }

    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;

    if max_ebits <= 57 && tz == 0 {
        // SAFETY: `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *mask_lut.get_unchecked(s0));
                let u1 = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *mask_lut.get_unchecked(s1));
                let u2 = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *mask_lut.get_unchecked(s2));
                let u3 = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_to_f64_tz0(u0);
                *dst.get_unchecked_mut(base + 1) = ordered_to_f64_tz0(u1);
                *dst.get_unchecked_mut(base + 2) = ordered_to_f64_tz0(u2);
                *dst.get_unchecked_mut(base + 3) = ordered_to_f64_tz0(u3);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = lo_lut
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u);
            }
        }
    } else if max_ebits <= 57 {
        // SAFETY: `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *mask_lut.get_unchecked(s0));
                let u1 = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *mask_lut.get_unchecked(s1));
                let u2 = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *mask_lut.get_unchecked(s2));
                let u3 = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_quant_to_f64(u0, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 1) =
                    ordered_quant_to_f64(u1, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 2) =
                    ordered_quant_to_f64(u2, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 3) =
                    ordered_quant_to_f64(u3, tz, width_mask, top_bit);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = lo_lut
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit);
            }
        }
    } else {
        let mut scratch = [0u64; DEFAULT_BINNED_BLOCK_SIZE];
        let buf = if blen <= DEFAULT_BINNED_BLOCK_SIZE {
            &mut scratch[..blen]
        } else {
            // Fallback for non-default huge block_size
            let mut v = vec![0u64; blen];
            unpack_block_4way_u64(
                syms,
                lane_byte_offs,
                raw_bits,
                lo_lut,
                eb_lut,
                mask_lut,
                max_ebits,
                &mut v,
            );
            for (d, &q) in dst.iter_mut().zip(v.iter()) {
                *d = ordered_quant_to_f64(q, tz, width_mask, top_bit);
            }
            return;
        };
        unpack_block_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            lo_lut,
            eb_lut,
            mask_lut,
            max_ebits,
            buf,
        );
        for (d, &q) in dst.iter_mut().zip(buf.iter()) {
            *d = ordered_quant_to_f64(q, tz, width_mask, top_bit);
        }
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
    let all_valid = mask.all_true();
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    if all_valid {
        for &x in vals {
            let q = (x as u64) ^ (1u64 << 63);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
        }
        let sample_cap = 16_384usize.min(n);
        let step = (n / sample_cap).max(1);
        let mut sample = Vec::with_capacity(sample_cap + 1);
        let mut i = 0;
        while i < n {
            sample.push((vals[i] as u64) ^ (1u64 << 63));
            i += step;
        }
        let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
        let (syms, raw_lane_offsets, raw_bits) =
            pack_4way_streaming(n, &lowers, &ebits, block_size, |start, dst| {
                let blen = dst.len();
                for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                    *d = (x as u64) ^ (1u64 << 63);
                }
            });
        return EncodedBinnedParts {
            syms,
            raw_lane_offsets,
            raw_bits,
            tz: 0,
            lowers,
            ebits,
        };
    }
    let mut ordered = Vec::with_capacity(n);
    for (i, &x) in vals.iter().enumerate() {
        if mask.value(i) {
            let q = (x as u64) ^ (1u64 << 63);
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            ordered.push(q);
        } else {
            ordered.push(0);
        }
    }
    for (i, slot) in ordered.iter_mut().enumerate() {
        if !mask.value(i) {
            *slot = global_min;
        }
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        if mask.value(i) {
            sample.push(ordered[i]);
        }
        i += step;
    }
    let total_valid = mask.true_count();
    let (lowers, ebits) = learn_bins_dp(&mut sample, total_valid, global_min, global_max);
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
    let all_valid = mask.all_true();
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    if all_valid {
        for &q in vals {
            global_min = global_min.min(q);
            global_max = global_max.max(q);
        }
        let sample_cap = 16_384usize.min(n);
        let step = (n / sample_cap).max(1);
        let mut sample = Vec::with_capacity(sample_cap + 1);
        let mut i = 0;
        while i < n {
            sample.push(vals[i]);
            i += step;
        }
        let (lowers, ebits) = learn_bins_dp(&mut sample, n, global_min, global_max);
        let (syms, raw_lane_offsets, raw_bits) =
            pack_4way_from_ordered(vals, &lowers, &ebits, block_size);
        return EncodedBinnedParts {
            syms,
            raw_lane_offsets,
            raw_bits,
            tz: 0,
            lowers,
            ebits,
        };
    }
    let mut ordered = Vec::with_capacity(n);
    for (i, &q) in vals.iter().enumerate() {
        if mask.value(i) {
            global_min = global_min.min(q);
            global_max = global_max.max(q);
            ordered.push(q);
        } else {
            ordered.push(0);
        }
    }
    for (i, slot) in ordered.iter_mut().enumerate() {
        if !mask.value(i) {
            *slot = global_min;
        }
    }
    let sample_cap = 16_384usize.min(n);
    let step = (n / sample_cap).max(1);
    let mut sample = Vec::with_capacity(sample_cap + 1);
    let mut i = 0;
    while i < n {
        if mask.value(i) {
            sample.push(ordered[i]);
        }
        i += step;
    }
    let total_valid = mask.true_count();
    let (lowers, ebits) = learn_bins_dp(&mut sample, total_valid, global_min, global_max);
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

/// Fused 4-way branchless block unpack directly into `i64` (unbiasing `^ (1 << 63)` in registers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_block_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_lut: &[u64; 256],
    eb_lut: &[u8; 256],
    mask_lut: &[u64; 256],
    max_ebits: u8,
    dst: &mut [i64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms.iter()) {
            *d = (lo_lut[usize::from(s)] ^ (1u64 << 63)) as i64;
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *mask_lut.get_unchecked(s0));
                let u1 = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *mask_lut.get_unchecked(s1));
                let u2 = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *mask_lut.get_unchecked(s2));
                let u3 = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = (u0 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 1) = (u1 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 2) = (u2 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 3) = (u3 ^ (1u64 << 63)) as i64;
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = lo_lut
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
                *dst.get_unchecked_mut(i) = (u ^ (1u64 << 63)) as i64;
            }
        }
    } else {
        let mut scratch = vec![0u64; blen];
        unpack_block_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            lo_lut,
            eb_lut,
            mask_lut,
            max_ebits,
            &mut scratch,
        );
        for (d, &u) in dst.iter_mut().zip(scratch.iter()) {
            *d = (u ^ (1u64 << 63)) as i64;
        }
    }
}

// ---------------------------------------------------------------------------
// Implicit Pow2 bin table (`0, 1, 2..3, 4..7, ..., 2^63..2^64-1`) + unified
// integer encoding and estimator
// ---------------------------------------------------------------------------

/// Implicit power-of-2 bin lower bounds (`0, 1, 2, 4, ..., 1 << 63`).
pub(crate) const POW2_LOWERS: [u64; 65] = {
    let mut arr = [0u64; 65];
    let mut i = 1;
    while i < 65 {
        arr[i] = 1u64 << (i - 1);
        i += 1;
    }
    arr
};

/// Implicit power-of-2 per-bin extra bit widths (`0, 0, 1, 2, ..., 63`).
pub(crate) const POW2_EBITS: [u8; 65] = {
    let mut arr = [0u8; 65];
    let mut i = 2;
    while i < 65 {
        arr[i] = (i - 1) as u8;
        i += 1;
    }
    arr
};

/// Maps a non-negative `u64` to its `Pow2` bin symbol in `0..=64` in `O(1)`.
#[inline]
pub(crate) fn pow2_sym(v: u64) -> u8 {
    if v == 0 {
        0
    } else {
        (64 - v.leading_zeros()) as u8
    }
}

/// Strategy selected for encoding an integer column with `vortex.binned`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BinnedIntStrategy {
    /// Implicit power-of-2 bins anchored at `0` (0 table bytes in metadata; non-negative values).
    Pow2,
    /// Sampled DP-learned contiguous variable-width bins (supports negative values and clusters).
    Explicit,
}

/// Encodes non-negative `u64` values using the implicit `Pow2` bin table (`O(1)` `leading_zeros`,
/// zero DP, zero binary search) and 4-way interleaved `raw_bits`.
pub(crate) fn encode_ordered_pow2(
    vals: &[u64],
    max_val: u64,
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, u8) {
    let n = vals.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let max_sym = pow2_sym(max_val);
    let max_ebits = POW2_EBITS[usize::from(max_sym)];
    let mut syms = vec![0u8; n];
    if max_ebits == 0 {
        for (dst, &u) in syms.iter_mut().zip(vals.iter()) {
            *dst = u as u8;
        }
        return (syms, Vec::new(), Vec::new(), 0);
    }

    let num_blocks = n.div_ceil(block_size);
    let lane_cap = block_size.div_ceil(4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity((num_blocks * 4 + 1) * 4);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (block_vals, block_syms) in vals.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        let blen = block_vals.len();
        l0[..prev_b[0].min(lane_max_bytes)].fill(0);
        l1[..prev_b[1].min(lane_max_bytes)].fill(0);
        l2[..prev_b[2].min(lane_max_bytes)].fill(0);
        l3[..prev_b[3].min(lane_max_bytes)].fill(0);

        let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);
        let quads = blen / 4;
        let (p0, p1, p2, p3) = (
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );
        // SAFETY: lane scratch buffers are sized for `lane_cap * max_ebits` bits + 16 bytes slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let u0 = *block_vals.get_unchecked(base);
                let u1 = *block_vals.get_unchecked(base + 1);
                let u2 = *block_vals.get_unchecked(base + 2);
                let u3 = *block_vals.get_unchecked(base + 3);
                let s0 = pow2_sym(u0);
                let s1 = pow2_sym(u1);
                let s2 = pow2_sym(u2);
                let s3 = pow2_sym(u3);
                *block_syms.get_unchecked_mut(base) = s0;
                *block_syms.get_unchecked_mut(base + 1) = s1;
                *block_syms.get_unchecked_mut(base + 2) = s2;
                *block_syms.get_unchecked_mut(base + 3) = s3;
                let eb0 = *POW2_EBITS.get_unchecked(usize::from(s0));
                let eb1 = *POW2_EBITS.get_unchecked(usize::from(s1));
                let eb2 = *POW2_EBITS.get_unchecked(usize::from(s2));
                let eb3 = *POW2_EBITS.get_unchecked(usize::from(s3));
                write_bits_u128(
                    p0,
                    bo0,
                    u0.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s0))),
                );
                write_bits_u128(
                    p1,
                    bo1,
                    u1.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s1))),
                );
                write_bits_u128(
                    p2,
                    bo2,
                    u2.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s2))),
                );
                write_bits_u128(
                    p3,
                    bo3,
                    u3.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s3))),
                );
                bo0 += usize::from(eb0);
                bo1 += usize::from(eb1);
                bo2 += usize::from(eb2);
                bo3 += usize::from(eb3);
            }
            for i in (quads * 4)..blen {
                let u = *block_vals.get_unchecked(i);
                let s = pow2_sym(u);
                *block_syms.get_unchecked_mut(i) = s;
                let eb = *POW2_EBITS.get_unchecked(usize::from(s));
                write_bits_u128(
                    p0,
                    bo0,
                    u.wrapping_sub(*POW2_LOWERS.get_unchecked(usize::from(s))),
                );
                bo0 += usize::from(eb);
            }
        }

        let b0 = bo0.div_ceil(8);
        let b1 = bo1.div_ceil(8);
        let b2 = bo2.div_ceil(8);
        let b3 = bo3.div_ceil(8);
        prev_b = [b0 + 16, b1 + 16, b2 + 16, b3 + 16];

        let o0 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l0[..b0]);
        let o1 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l1[..b1]);
        let o2 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l2[..b2]);
        let o3 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l3[..b3]);

        raw_lane_offsets.extend_from_slice(&o0.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o1.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o2.to_le_bytes());
        raw_lane_offsets.extend_from_slice(&o3.to_le_bytes());
    }
    let end_off = raw_bits.len() as u32;
    raw_lane_offsets.extend_from_slice(&end_off.to_le_bytes());
    raw_bits.resize(raw_bits.len() + 16, 0);
    (syms, raw_lane_offsets, raw_bits, max_ebits)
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
    let mut i = 0;
    if mask.all_true() {
        while i < n {
            sample.push(ordered[i]);
            i += step;
        }
    } else {
        while i < n {
            if mask.value(i) {
                sample.push(ordered[i]);
            }
            i += step;
        }
    }
    let total_valid = mask.true_count();
    let (lowers, ebits) = learn_bins_dp(&mut sample, total_valid, global_min, global_max);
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
