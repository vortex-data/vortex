// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validate the bin IDs and residual streams as each block is read.

use binned::DecodeLuts;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::read_lane_offsets;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::dtype::half::f16;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_pivco::Pivco;

use crate::BinnedData;

const POW2_LUTS: DecodeLuts = {
    let mut lo = [0u64; 256];
    let mut eb = [0u8; 256];
    let mut mask = [0u64; 256];
    let mut i = 0;
    while i < POW2_LOWERS.len() {
        lo[i] = POW2_LOWERS[i];
        eb[i] = POW2_EBITS[i];
        mask[i] = if eb[i] >= 64 {
            u64::MAX
        } else {
            (1u64 << eb[i]) - 1
        };
        i += 1;
    }
    DecodeLuts { lo, eb, mask }
};

impl BinnedData {
    /// Stream Pivco blocks only when they align with the residuals.
    pub(crate) fn aligned_pivco<'a>(&self, ids: &'a ArrayRef) -> Option<ArrayView<'a, Pivco>> {
        ids.as_opt::<Pivco>().filter(|p| {
            p.data().block_size() == self.block_size()
                && p.data().offset() == 0
                && p.data().encoded_len() == ids.len()
        })
    }
}

enum DecoderLuts {
    Pow2,
    Explicit(Box<DecodeLuts>),
}

impl DecoderLuts {
    #[inline]
    fn as_luts(&self) -> &DecodeLuts {
        match self {
            Self::Pow2 => &POW2_LUTS,
            Self::Explicit(luts) => luts,
        }
    }
}

pub(super) struct Decoder {
    luts: DecoderLuts,
    bins: usize,
    pow2: bool,
    max_ebits: u8,
    tz: u8,
    offsets: ByteBuffer,
    bits: ByteBuffer,
}

impl Decoder {
    pub(super) fn new(data: &BinnedData) -> VortexResult<Self> {
        Self::new_with_sign_flip(data, 0)
    }

    /// Constructs a decoder whose explicit lower bounds have `sign_flip` XORed once up front.
    ///
    /// Flipping the sign bit of an N-bit signed integer is addition by `2^(N-1) mod 2^N`, so
    /// pre-flipping `luts.lo` lets the unsigned unpackers produce signed output directly without
    /// copying and flipping the 256-entry table on every block.
    pub(super) fn new_with_sign_flip(data: &BinnedData, sign_flip: u64) -> VortexResult<Self> {
        let pow2 = data.is_pow2_table();
        debug_assert!(!pow2 || sign_flip == 0);
        let luts = if pow2 {
            DecoderLuts::Pow2
        } else {
            let mut luts = DecodeLuts::from_slices(data.lowers(), data.ebits());
            if sign_flip != 0 {
                for lo in &mut luts.lo[..data.bin_count()] {
                    *lo ^= sign_flip;
                }
            }
            DecoderLuts::Explicit(Box::new(luts))
        };
        let bins = data.bin_count();
        Ok(Self {
            luts,
            bins,
            pow2,
            max_ebits: data.max_ebits(),
            tz: data.tz(),
            offsets: data.raw_lane_offsets().try_to_host_sync()?,
            bits: data.raw_bits().try_to_host_sync()?,
        })
    }

    pub(super) fn block<'a>(&'a self, index: usize, ids: &'a [u8]) -> VortexResult<Block<'a>> {
        if self.max_ebits == 0 {
            if self.bins < 256 {
                let max = max_id(ids);
                vortex_ensure!(usize::from(max) < self.bins, "Undefined bin ID {max}");
            }
            return Ok(Block {
                decoder: self,
                ids,
                bits: &[],
                offsets: [0; 4],
            });
        }

        let offsets = read_lane_offsets(self.offsets.as_slice(), index);
        let end = (index + 1) * 16;
        let last = u32::from_le_bytes(
            *self.offsets[end..]
                .first_chunk()
                .ok_or_else(|| vortex_err!("Missing lane end"))?,
        ) as usize;
        vortex_ensure!(
            last <= self.bits.len().saturating_sub(16),
            "Missing residual padding"
        );

        // Check monotonic lane offsets and test whether the worst-case width bound already proves
        // all four lanes fit without summing per-row widths.
        let quads = (ids.len() / 4) as u64;
        let tail = (ids.len() % 4) as u64;
        let max_eb = u64::from(self.max_ebits);
        let lane_bounds = [
            ((quads + tail) * max_eb).div_ceil(8),
            (quads * max_eb).div_ceil(8),
            (quads * max_eb).div_ceil(8),
            (quads * max_eb).div_ceil(8),
        ];
        let mut avail = [0u64; 4];
        let mut worst_case_fits = true;
        for lane in 0..4 {
            let next = offsets.get(lane + 1).copied().unwrap_or(last);
            let len = next
                .checked_sub(offsets[lane])
                .ok_or_else(|| vortex_err!("Truncated residual lane {lane} in block {index}"))?
                as u64;
            avail[lane] = len;
            if len < lane_bounds[lane] {
                worst_case_fits = false;
            }
        }

        if worst_case_fits {
            if self.bins < 256 {
                let max = max_id(ids);
                vortex_ensure!(usize::from(max) < self.bins, "Undefined bin ID {max}");
            }
        } else {
            // Complete quads use all four lanes. The final one to three rows use lane zero.
            let (bits, max) = if self.pow2 {
                lane_bits_pow2(ids)
            } else {
                lane_bits_table(ids, &self.luts.as_luts().eb, self.bins)
            };
            if self.bins < 256 {
                vortex_ensure!(usize::from(max) < self.bins, "Undefined bin ID {max}");
            }
            for lane in 0..4 {
                vortex_ensure!(
                    avail[lane] >= bits[lane].div_ceil(8),
                    "Truncated residual lane {lane} in block {index}"
                );
            }
        }

        // Rebase the residual slice to this block so lane bit positions stay small even in columns
        // exceeding 512 MiB on 32-bit targets (and stay below the 2 GiB AVX2 lane-offset limit).
        let base = offsets[0];
        let rel_end = last - base;
        vortex_ensure!(
            rel_end.checked_mul(8).is_some(),
            "Residual block {index} bit length overflows usize"
        );
        Ok(Block {
            decoder: self,
            ids,
            bits: &self.bits[base..],
            offsets: offsets.map(|o| o - base),
        })
    }
}

pub(super) struct Block<'a> {
    decoder: &'a Decoder,
    ids: &'a [u8],
    bits: &'a [u8],
    offsets: [usize; 4],
}

impl Block<'_> {
    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }

    /// Locate one residual without allocating a decoded block.
    pub(super) fn value(&self, pos: usize) -> VortexResult<u64> {
        let id = usize::from(
            *self
                .ids
                .get(pos)
                .ok_or_else(|| vortex_err!("Missing bin ID at {pos}"))?,
        );
        let luts = self.decoder.luts.as_luts();
        if luts.eb[id] == 0 {
            return Ok(luts.lo[id]);
        }
        let tail = self.ids.len() / 4 * 4;
        let lane = if pos < tail { pos % 4 } else { 0 };
        let mut bit = 0;
        for i in (lane..pos.min(tail)).step_by(4) {
            bit += usize::from(luts.eb[usize::from(self.ids[i])]);
        }
        for i in tail..pos {
            bit += usize::from(luts.eb[usize::from(self.ids[i])]);
        }
        let start = self.offsets[lane] + bit / 8;
        let word = u128::from_le_bytes(
            *self.bits[start..]
                .first_chunk()
                .ok_or_else(|| vortex_err!("Missing residual"))?,
        );
        let residual = (word >> (bit % 8)) & u128::from(luts.mask[id]);
        Ok(luts.lo[id].wrapping_add(u64::try_from(residual)?))
    }

    pub(super) fn unpack(&self, dst: &mut [u64]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths, bit-offset bounds, and 16B slack.
        unsafe {
            binned::unpack_block_4way_u64(
                self.ids,
                self.offsets,
                self.bits,
                d.luts.as_luts(),
                d.max_ebits,
                dst,
            )
        }
    }

    pub(super) fn unpack_u32(&self, dst: &mut [u32]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths, bit-offset bounds, and 16B slack.
        unsafe {
            binned::unpack_block_4way_u32(
                self.ids,
                self.offsets,
                self.bits,
                d.luts.as_luts(),
                d.max_ebits,
                dst,
            )
        }
    }

    pub(super) fn unpack_u16(&self, dst: &mut [u16]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths, bit-offset bounds, and 16B slack.
        unsafe {
            binned::unpack_block_4way_u16(
                self.ids,
                self.offsets,
                self.bits,
                d.luts.as_luts(),
                d.max_ebits,
                dst,
            )
        }
    }

    pub(super) fn unpack_f64(&self, dst: &mut [f64]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths, bit-offset bounds, and 16B slack.
        unsafe {
            binned::unpack_block_4way_f64(
                self.ids,
                self.offsets,
                self.bits,
                d.luts.as_luts(),
                d.max_ebits,
                d.tz,
                dst,
            )
        }
    }

    pub(super) fn unpack_f32(&self, dst: &mut [f32]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: `f32` and `u32` have identical size and alignment and every bit pattern is valid.
        let words =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u32>(), dst.len()) };
        self.unpack_u32(words);
        unorder_f32_inplace(words, d.tz);
    }

    pub(super) fn unpack_f16(&self, dst: &mut [f16]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: `f16` is `#[repr(transparent)]` over `u16` and every bit pattern is valid.
        let words =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), dst.len()) };
        self.unpack_u16(words);
        unorder_f16_inplace(words, d.tz);
    }
}

#[inline]
fn unorder_f32_inplace(words: &mut [u32], tz: u8) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support was checked at runtime.
            return unsafe { avx512::unorder_f32_inplace(words, tz) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { avx2::unorder_f32_inplace(words, tz) };
        }
    }
    unorder_f32_scalar(words, tz);
}

#[inline]
fn unorder_f32_scalar(words: &mut [u32], tz: u8) {
    if tz == 0 {
        for q in words {
            let u = *q;
            let mask = (((u ^ (1u32 << 31)) as i32) >> 31) as u32 | (1u32 << 31);
            *q = u ^ mask;
        }
    } else {
        let width_mask = u32::MAX >> tz;
        let top_bit = 1u32 << (31 - tz);
        for q in words {
            let u = *q;
            let mask = if (u & top_bit) == 0 {
                width_mask
            } else {
                top_bit
            };
            *q = (u ^ mask) << tz;
        }
    }
}

#[inline]
fn unorder_f16_inplace(words: &mut [u16], tz: u8) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F and AVX-512BW support were checked at runtime.
            return unsafe { avx512::unorder_f16_inplace(words, tz) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { avx2::unorder_f16_inplace(words, tz) };
        }
    }
    unorder_f16_scalar(words, tz);
}

#[inline]
fn unorder_f16_scalar(words: &mut [u16], tz: u8) {
    let width_mask = u16::MAX >> tz;
    let top_bit = 1u16 << (15 - tz);
    for q in words {
        let u = *q;
        let mask = if (u & top_bit) == 0 {
            width_mask
        } else {
            top_bit
        };
        *q = (u ^ mask) << tz;
    }
}

#[inline]
fn max_id(ids: &[u8]) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F and AVX-512BW support were checked at runtime.
            return unsafe { avx512::max_id(ids) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { avx2::max_id(ids) };
        }
    }
    ids.iter().copied().fold(0u8, u8::max)
}

#[inline]
fn lane_bits_pow2(ids: &[u8]) -> ([u64; 4], u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: NEON is baseline on this target.
        unsafe { neon::lane_bits_pow2(ids) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F and AVX-512BW were checked at runtime.
            return unsafe { avx512::lane_bits_pow2(ids) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { avx2::lane_bits_pow2(ids) };
        }
        lane_bits_scalar(ids, |id| id.saturating_sub(1))
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    {
        lane_bits_scalar(ids, |id| id.saturating_sub(1))
    }
}

#[inline]
fn lane_bits_table(ids: &[u8], eb: &[u8; 256], bins: usize) -> ([u64; 4], u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: NEON is baseline on this target; callers reject any returned `max >= bins`.
        unsafe { neon::lane_bits_table(ids, eb, bins) }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi") {
                // SAFETY: AVX-512 F, BW, and VBMI were checked at runtime.
                return unsafe { avx512::lane_bits_table_vbmi(ids, eb, bins) };
            }
            if bins <= 64 {
                // SAFETY: AVX-512 F and BW were checked at runtime; callers reject `max >= bins`.
                return unsafe { avx512::lane_bits_table_bw(ids, eb, bins) };
            }
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked at runtime; callers reject any returned `max >= bins`.
            return unsafe { avx2::lane_bits_table(ids, eb, bins) };
        }
        lane_bits_scalar(ids, |id| eb[usize::from(id)])
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    {
        let _ = bins;
        lane_bits_scalar(ids, |id| eb[usize::from(id)])
    }
}

#[inline]
fn lane_bits_scalar(ids: &[u8], width: impl Fn(u8) -> u8) -> ([u64; 4], u8) {
    let (quads, tail) = ids.as_chunks::<4>();
    let mut bits = [0u64; 4];
    let mut max = 0u8;
    for quad in quads {
        for lane in 0..4 {
            let id = quad[lane];
            max = max.max(id);
            bits[lane] += u64::from(width(id));
        }
    }
    for &id in tail {
        max = max.max(id);
        bits[0] += u64::from(width(id));
    }
    (bits, max)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::vaddlvq_u16;
    use std::arch::aarch64::vdupq_n_u8;
    use std::arch::aarch64::vdupq_n_u16;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vld1q_u8_x2;
    use std::arch::aarch64::vld1q_u8_x4;
    use std::arch::aarch64::vld4q_u8;
    use std::arch::aarch64::vmaxq_u8;
    use std::arch::aarch64::vmaxvq_u8;
    use std::arch::aarch64::vorrq_u8;
    use std::arch::aarch64::vpadalq_u8;
    use std::arch::aarch64::vqsubq_u8;
    use std::arch::aarch64::vqtbl1q_u8;
    use std::arch::aarch64::vqtbl2q_u8;
    use std::arch::aarch64::vqtbl4q_u8;
    use std::arch::aarch64::vsubq_u8;

    use super::lane_bits_scalar;

    // Each `u16` lane holds up to 65,535; summing 2 arbitrary bytes adds at most 510 per step, so
    // flush into `u64` every 128 chunks (8,192 rows) to guarantee no overflow even on invalid IDs.
    const FLUSH_CHUNKS: usize = 128;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sum_lanes_64(
        ids: &[u8],
        mut map_lane: impl FnMut(uint8x16_t) -> uint8x16_t,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8) {
        let (chunks, rest) = ids.as_chunks::<64>();
        let mut totals = [0u64; 4];
        // SAFETY: NEON is enabled; each chunk has 64 bytes.
        let mut max = unsafe {
            let mut max0 = vdupq_n_u8(0);
            let mut max1 = vdupq_n_u8(0);
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = [vdupq_n_u16(0); 4];
                for chunk in batch {
                    let lanes = vld4q_u8(chunk.as_ptr());
                    max0 = vmaxq_u8(max0, vmaxq_u8(lanes.0, lanes.1));
                    max1 = vmaxq_u8(max1, vmaxq_u8(lanes.2, lanes.3));
                    let v = [lanes.0, lanes.1, lanes.2, lanes.3];
                    for lane in 0..4 {
                        acc[lane] = vpadalq_u8(acc[lane], map_lane(v[lane]));
                    }
                }
                for lane in 0..4 {
                    totals[lane] += u64::from(vaddlvq_u16(acc[lane]));
                }
            }
            vmaxvq_u8(vmaxq_u8(max0, max1))
        };
        if !rest.is_empty() {
            let (tail, tail_max) = lane_bits_scalar(rest, scalar_width);
            max = max.max(tail_max);
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn lane_bits_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = vdupq_n_u8(1);
        // SAFETY: NEON is enabled.
        unsafe { sum_lanes_64(ids, |v| vqsubq_u8(v, ones), |id| id.saturating_sub(1)) }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn lane_bits_table(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8) {
        let p = eb.as_ptr();
        // SAFETY: `eb` has 256 bytes and out-of-range IDs are caught via the returned `max`.
        unsafe {
            if bins <= 16 {
                let t = vld1q_u8(p);
                sum_lanes_64(ids, |v| vqtbl1q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 32 {
                let t = vld1q_u8_x2(p);
                sum_lanes_64(ids, |v| vqtbl2q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 64 {
                let t = vld1q_u8_x4(p);
                sum_lanes_64(ids, |v| vqtbl4q_u8(t, v), |id| eb[usize::from(id)])
            } else if bins <= 128 {
                let t0 = vld1q_u8_x4(p);
                let t1 = vld1q_u8_x4(p.add(64));
                let c64 = vdupq_n_u8(64);
                sum_lanes_64(
                    ids,
                    |v| vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, c64))),
                    |id| eb[usize::from(id)],
                )
            } else {
                let t0 = vld1q_u8_x4(p);
                let t1 = vld1q_u8_x4(p.add(64));
                let t2 = vld1q_u8_x4(p.add(128));
                let t3 = vld1q_u8_x4(p.add(192));
                let c64 = vdupq_n_u8(64);
                let c128 = vdupq_n_u8(128);
                let c192 = vdupq_n_u8(192);
                sum_lanes_64(
                    ids,
                    |v| {
                        vorrq_u8(
                            vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, c64))),
                            vorrq_u8(
                                vqtbl4q_u8(t2, vsubq_u8(v, c128)),
                                vqtbl4q_u8(t3, vsubq_u8(v, c192)),
                            ),
                        )
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512 {
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm_cvtsi32_si128;
    use std::arch::x86_64::_mm_cvtsi128_si32;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_max_epu8;
    use std::arch::x86_64::_mm_setr_epi8;
    use std::arch::x86_64::_mm_srli_si128;
    use std::arch::x86_64::_mm512_add_epi32;
    use std::arch::x86_64::_mm512_and_si512;
    use std::arch::x86_64::_mm512_broadcast_i32x4;
    use std::arch::x86_64::_mm512_castsi512_si128;
    use std::arch::x86_64::_mm512_extracti32x4_epi32;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_madd_epi16;
    use std::arch::x86_64::_mm512_maddubs_epi16;
    use std::arch::x86_64::_mm512_mask_blend_epi8;
    use std::arch::x86_64::_mm512_max_epu8;
    use std::arch::x86_64::_mm512_movepi8_mask;
    use std::arch::x86_64::_mm512_permutex2var_epi8;
    use std::arch::x86_64::_mm512_permutexvar_epi8;
    use std::arch::x86_64::_mm512_set1_epi8;
    use std::arch::x86_64::_mm512_set1_epi16;
    use std::arch::x86_64::_mm512_set1_epi32;
    use std::arch::x86_64::_mm512_setzero_si512;
    use std::arch::x86_64::_mm512_shuffle_epi8;
    use std::arch::x86_64::_mm512_sll_epi16;
    use std::arch::x86_64::_mm512_sll_epi32;
    use std::arch::x86_64::_mm512_slli_epi16;
    use std::arch::x86_64::_mm512_srai_epi16;
    use std::arch::x86_64::_mm512_srai_epi32;
    use std::arch::x86_64::_mm512_storeu_si512;
    use std::arch::x86_64::_mm512_subs_epu8;
    use std::arch::x86_64::_mm512_ternarylogic_epi32;

    use super::lane_bits_scalar;
    use super::unorder_f16_scalar;
    use super::unorder_f32_scalar;

    const FLUSH_CHUNKS: usize = 65_536;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn hmax_u8(v: __m512i) -> u8 {
        let m0 = _mm_max_epu8(_mm512_castsi512_si128(v), _mm512_extracti32x4_epi32::<1>(v));
        let m1 = _mm_max_epu8(
            _mm512_extracti32x4_epi32::<2>(v),
            _mm512_extracti32x4_epi32::<3>(v),
        );
        let m = _mm_max_epu8(m0, m1);
        let m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
        #[expect(clippy::cast_possible_truncation)]
        {
            _mm_cvtsi128_si32(m) as u8
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn unorder_f32_inplace(words: &mut [u32], tz: u8) {
        let (chunks, tail) = words.as_chunks_mut::<16>();
        let sign = _mm512_set1_epi32(i32::MIN);
        // SAFETY: AVX-512F is enabled and each chunk holds 16 `u32`s (64 bytes).
        unsafe {
            if tz == 0 {
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm512_loadu_si512(p);
                    let out =
                        _mm512_ternarylogic_epi32::<0x4B>(u, _mm512_srai_epi32::<31>(u), sign);
                    _mm512_storeu_si512(p, out);
                }
            } else {
                let shift = _mm_cvtsi32_si128(i32::from(tz));
                #[expect(clippy::cast_possible_wrap)]
                let shifted_mask = _mm512_set1_epi32((u32::MAX << tz) as i32);
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm512_loadu_si512(p);
                    let shifted = _mm512_sll_epi32(u, shift);
                    let out = _mm512_and_si512(
                        _mm512_ternarylogic_epi32::<0x4B>(
                            shifted,
                            _mm512_srai_epi32::<31>(shifted),
                            sign,
                        ),
                        shifted_mask,
                    );
                    _mm512_storeu_si512(p, out);
                }
            }
        }
        unorder_f32_scalar(tail, tz);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn unorder_f16_inplace(words: &mut [u16], tz: u8) {
        let (chunks, tail) = words.as_chunks_mut::<32>();
        let sign = _mm512_set1_epi16(i16::MIN);
        // SAFETY: AVX-512F and AVX-512BW are enabled and each chunk holds 32 `u16`s (64 bytes).
        unsafe {
            if tz == 0 {
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm512_loadu_si512(p);
                    let out =
                        _mm512_ternarylogic_epi32::<0x4B>(u, _mm512_srai_epi16::<15>(u), sign);
                    _mm512_storeu_si512(p, out);
                }
            } else {
                let shift = _mm_cvtsi32_si128(i32::from(tz));
                #[expect(clippy::cast_possible_wrap)]
                let shifted_mask = _mm512_set1_epi16((u16::MAX << tz) as i16);
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm512_loadu_si512(p);
                    let shifted = _mm512_sll_epi16(u, shift);
                    let out = _mm512_and_si512(
                        _mm512_ternarylogic_epi32::<0x4B>(
                            shifted,
                            _mm512_srai_epi16::<15>(shifted),
                            sign,
                        ),
                        shifted_mask,
                    );
                    _mm512_storeu_si512(p, out);
                }
            }
        }
        unorder_f16_scalar(tail, tz);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn max_id(ids: &[u8]) -> u8 {
        let (chunks, tail) = ids.as_chunks::<64>();
        let mut max_v = _mm512_setzero_si512();
        // SAFETY: AVX-512F and AVX-512BW are enabled and each chunk holds 64 bytes.
        unsafe {
            for chunk in chunks {
                max_v = _mm512_max_epu8(max_v, _mm512_loadu_si512(chunk.as_ptr().cast()));
            }
        }
        tail.iter().copied().fold(hmax_u8(max_v), u8::max)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn sum_lanes_64(
        ids: &[u8],
        mut map_chunk: impl FnMut(__m512i) -> __m512i,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8) {
        let (chunks, rest) = ids.as_chunks::<64>();
        let mut totals = [0u64; 4];
        // SAFETY: AVX-512 F and BW are enabled; each chunk has 64 bytes.
        let mut max = unsafe {
            let lane_shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            ));
            let ones_u8 = _mm512_set1_epi8(1);
            let ones_i16 = _mm512_set1_epi16(1);
            let mut max_v = _mm512_setzero_si512();
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = _mm512_setzero_si512();
                for chunk in batch {
                    let v = _mm512_loadu_si512(chunk.as_ptr().cast());
                    max_v = _mm512_max_epu8(max_v, v);
                    let w = map_chunk(v);
                    let deint = _mm512_shuffle_epi8(w, lane_shuf);
                    let pairs = _mm512_maddubs_epi16(deint, ones_u8);
                    let sums = _mm512_madd_epi16(pairs, ones_i16);
                    acc = _mm512_add_epi32(acc, sums);
                }
                let mut out = [0u32; 16];
                _mm512_storeu_si512(out.as_mut_ptr().cast(), acc);
                for lane in 0..4 {
                    totals[lane] += u64::from(out[lane])
                        + u64::from(out[lane + 4])
                        + u64::from(out[lane + 8])
                        + u64::from(out[lane + 12]);
                }
            }
            hmax_u8(max_v)
        };
        if !rest.is_empty() {
            let (tail, tail_max) = lane_bits_scalar(rest, scalar_width);
            max = max.max(tail_max);
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn lane_bits_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = _mm512_set1_epi8(1);
        // SAFETY: AVX-512 F and BW are enabled.
        unsafe {
            sum_lanes_64(
                ids,
                |v| _mm512_subs_epu8(v, ones),
                |id| id.saturating_sub(1),
            )
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn lane_bits_table_bw(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX-512 F and BW are enabled, `eb` has 256 bytes, and `bins <= 64`.
        unsafe {
            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.cast()));
            if bins <= 16 {
                sum_lanes_64(
                    ids,
                    |v| _mm512_shuffle_epi8(t0, v),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 32 {
                let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(16).cast()));
                sum_lanes_64(
                    ids,
                    |v| {
                        let bit4 = _mm512_movepi8_mask(_mm512_slli_epi16::<3>(v));
                        _mm512_mask_blend_epi8(
                            bit4,
                            _mm512_shuffle_epi8(t0, v),
                            _mm512_shuffle_epi8(t1, v),
                        )
                    },
                    |id| eb[usize::from(id)],
                )
            } else {
                let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(16).cast()));
                let t2 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(32).cast()));
                let t3 = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(48).cast()));
                sum_lanes_64(
                    ids,
                    |v| {
                        let bit4 = _mm512_movepi8_mask(_mm512_slli_epi16::<3>(v));
                        let bit5 = _mm512_movepi8_mask(_mm512_slli_epi16::<2>(v));
                        let v01 = _mm512_mask_blend_epi8(
                            bit4,
                            _mm512_shuffle_epi8(t0, v),
                            _mm512_shuffle_epi8(t1, v),
                        );
                        let v23 = _mm512_mask_blend_epi8(
                            bit4,
                            _mm512_shuffle_epi8(t2, v),
                            _mm512_shuffle_epi8(t3, v),
                        );
                        _mm512_mask_blend_epi8(bit5, v01, v23)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    pub(super) unsafe fn lane_bits_table_vbmi(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX-512 F, BW, and VBMI are enabled and `eb` has 256 bytes.
        unsafe {
            let t0 = _mm512_loadu_si512(p.cast());
            if bins <= 64 {
                sum_lanes_64(
                    ids,
                    |v| _mm512_permutexvar_epi8(v, t0),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 128 {
                let t1 = _mm512_loadu_si512(p.add(64).cast());
                sum_lanes_64(
                    ids,
                    |v| _mm512_permutex2var_epi8(t0, v, t1),
                    |id| eb[usize::from(id)],
                )
            } else {
                let t1 = _mm512_loadu_si512(p.add(64).cast());
                let t2 = _mm512_loadu_si512(p.add(128).cast());
                let t3 = _mm512_loadu_si512(p.add(192).cast());
                sum_lanes_64(
                    ids,
                    |v| {
                        let low = _mm512_permutex2var_epi8(t0, v, t1);
                        let high = _mm512_permutex2var_epi8(t2, v, t3);
                        _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), low, high)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2 {
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_cvtsi32_si128;
    use std::arch::x86_64::_mm_cvtsi128_si32;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_max_epu8;
    use std::arch::x86_64::_mm_srli_si128;
    use std::arch::x86_64::_mm256_add_epi32;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_blendv_epi8;
    use std::arch::x86_64::_mm256_broadcastsi128_si256;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_madd_epi16;
    use std::arch::x86_64::_mm256_maddubs_epi16;
    use std::arch::x86_64::_mm256_max_epu8;
    use std::arch::x86_64::_mm256_set1_epi8;
    use std::arch::x86_64::_mm256_set1_epi16;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setr_epi8;
    use std::arch::x86_64::_mm256_setzero_si256;
    use std::arch::x86_64::_mm256_shuffle_epi8;
    use std::arch::x86_64::_mm256_sll_epi16;
    use std::arch::x86_64::_mm256_sll_epi32;
    use std::arch::x86_64::_mm256_slli_epi16;
    use std::arch::x86_64::_mm256_srai_epi16;
    use std::arch::x86_64::_mm256_srai_epi32;
    use std::arch::x86_64::_mm256_srli_epi16;
    use std::arch::x86_64::_mm256_srli_epi32;
    use std::arch::x86_64::_mm256_storeu_si256;
    use std::arch::x86_64::_mm256_subs_epu8;
    use std::arch::x86_64::_mm256_xor_si256;

    use super::lane_bits_scalar;
    use super::unorder_f16_scalar;
    use super::unorder_f32_scalar;

    const FLUSH_CHUNKS: usize = 65_536;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hmax_u8(v: __m256i) -> u8 {
        let m = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
        let m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
        #[expect(clippy::cast_possible_truncation)]
        {
            _mm_cvtsi128_si32(m) as u8
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unorder_f32_inplace(words: &mut [u32], tz: u8) {
        let (chunks, tail) = words.as_chunks_mut::<8>();
        let sign = _mm256_set1_epi32(i32::MIN);
        // SAFETY: AVX2 is enabled and each chunk holds 8 `u32`s (32 bytes).
        unsafe {
            if tz == 0 {
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm256_loadu_si256(p);
                    let flipped = _mm256_xor_si256(u, sign);
                    let neg = _mm256_srai_epi32::<31>(flipped);
                    let out = _mm256_xor_si256(flipped, _mm256_srli_epi32::<1>(neg));
                    _mm256_storeu_si256(p, out);
                }
            } else {
                let shift = _mm_cvtsi32_si128(i32::from(tz));
                #[expect(clippy::cast_possible_wrap)]
                let low_mask = _mm256_set1_epi32(((u32::MAX << tz) & 0x7fff_ffff) as i32);
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm256_loadu_si256(p);
                    let shifted = _mm256_sll_epi32(u, shift);
                    let flipped = _mm256_xor_si256(shifted, sign);
                    let neg = _mm256_srai_epi32::<31>(flipped);
                    let out = _mm256_xor_si256(flipped, _mm256_and_si256(neg, low_mask));
                    _mm256_storeu_si256(p, out);
                }
            }
        }
        unorder_f32_scalar(tail, tz);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unorder_f16_inplace(words: &mut [u16], tz: u8) {
        let (chunks, tail) = words.as_chunks_mut::<16>();
        let sign = _mm256_set1_epi16(i16::MIN);
        // SAFETY: AVX2 is enabled and each chunk holds 16 `u16`s (32 bytes).
        unsafe {
            if tz == 0 {
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm256_loadu_si256(p);
                    let flipped = _mm256_xor_si256(u, sign);
                    let neg = _mm256_srai_epi16::<15>(flipped);
                    let out = _mm256_xor_si256(flipped, _mm256_srli_epi16::<1>(neg));
                    _mm256_storeu_si256(p, out);
                }
            } else {
                let shift = _mm_cvtsi32_si128(i32::from(tz));
                #[expect(clippy::cast_possible_wrap)]
                let low_mask = _mm256_set1_epi16(((u16::MAX << tz) & 0x7fff) as i16);
                for chunk in chunks {
                    let p = chunk.as_mut_ptr().cast();
                    let u = _mm256_loadu_si256(p);
                    let shifted = _mm256_sll_epi16(u, shift);
                    let flipped = _mm256_xor_si256(shifted, sign);
                    let neg = _mm256_srai_epi16::<15>(flipped);
                    let out = _mm256_xor_si256(flipped, _mm256_and_si256(neg, low_mask));
                    _mm256_storeu_si256(p, out);
                }
            }
        }
        unorder_f16_scalar(tail, tz);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max_id(ids: &[u8]) -> u8 {
        let (chunks, tail) = ids.as_chunks::<32>();
        let mut max_v = _mm256_setzero_si256();
        // SAFETY: AVX2 is enabled and each chunk holds 32 bytes.
        unsafe {
            for chunk in chunks {
                max_v = _mm256_max_epu8(max_v, _mm256_loadu_si256(chunk.as_ptr().cast()));
            }
        }
        tail.iter().copied().fold(hmax_u8(max_v), u8::max)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn lookup_64(t: &[__m256i; 4], v: __m256i, bit4: __m256i, bit5: __m256i) -> __m256i {
        let v01 = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[0], v),
            _mm256_shuffle_epi8(t[1], v),
            bit4,
        );
        let v23 = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[2], v),
            _mm256_shuffle_epi8(t[3], v),
            bit4,
        );
        _mm256_blendv_epi8(v01, v23, bit5)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_lanes_32(
        ids: &[u8],
        mut map_chunk: impl FnMut(__m256i) -> __m256i,
        scalar_width: impl Fn(u8) -> u8,
    ) -> ([u64; 4], u8) {
        let (chunks, rest) = ids.as_chunks::<32>();
        let mut totals = [0u64; 4];
        // SAFETY: AVX2 is enabled; each chunk is 32 bytes.
        let mut max = unsafe {
            let lane_shuf = _mm256_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, // low 128b
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, // high 128b
            );
            let ones_u8 = _mm256_set1_epi8(1);
            let ones_i16 = _mm256_set1_epi16(1);
            let mut max_v = _mm256_setzero_si256();
            for batch in chunks.chunks(FLUSH_CHUNKS) {
                let mut acc = _mm256_setzero_si256();
                for chunk in batch {
                    let v = _mm256_loadu_si256(chunk.as_ptr().cast());
                    max_v = _mm256_max_epu8(max_v, v);
                    let w = map_chunk(v);
                    let deint = _mm256_shuffle_epi8(w, lane_shuf);
                    let pairs = _mm256_maddubs_epi16(deint, ones_u8);
                    let sums = _mm256_madd_epi16(pairs, ones_i16);
                    acc = _mm256_add_epi32(acc, sums);
                }
                let mut out = [0u32; 8];
                _mm256_storeu_si256(out.as_mut_ptr().cast(), acc);
                for lane in 0..4 {
                    totals[lane] += u64::from(out[lane]) + u64::from(out[lane + 4]);
                }
            }
            hmax_u8(max_v)
        };
        if !rest.is_empty() {
            let (tail, tail_max) = lane_bits_scalar(rest, scalar_width);
            max = max.max(tail_max);
            for lane in 0..4 {
                totals[lane] += tail[lane];
            }
        }
        (totals, max)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn lane_bits_pow2(ids: &[u8]) -> ([u64; 4], u8) {
        let ones = _mm256_set1_epi8(1);
        // SAFETY: AVX2 is enabled.
        unsafe {
            sum_lanes_32(
                ids,
                |v| _mm256_subs_epu8(v, ones),
                |id| id.saturating_sub(1),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn lane_bits_table(
        ids: &[u8],
        eb: &[u8; 256],
        bins: usize,
    ) -> ([u64; 4], u8) {
        let p = eb.as_ptr();
        // SAFETY: AVX2 is enabled, `eb` has 256 bytes, and out-of-range IDs are caught via `max`.
        unsafe {
            let load16 =
                |off: usize| _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(off).cast()));
            let t0 = load16(0);
            if bins <= 16 {
                sum_lanes_32(
                    ids,
                    |v| _mm256_shuffle_epi8(t0, v),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 32 {
                let t1 = load16(16);
                sum_lanes_32(
                    ids,
                    |v| {
                        let lo = _mm256_shuffle_epi8(t0, v);
                        let hi = _mm256_shuffle_epi8(t1, v);
                        _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16::<3>(v))
                    },
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 64 {
                let t = [t0, load16(16), load16(32), load16(48)];
                sum_lanes_32(
                    ids,
                    |v| lookup_64(&t, v, _mm256_slli_epi16::<3>(v), _mm256_slli_epi16::<2>(v)),
                    |id| eb[usize::from(id)],
                )
            } else if bins <= 128 {
                let lo = [t0, load16(16), load16(32), load16(48)];
                let hi = [load16(64), load16(80), load16(96), load16(112)];
                sum_lanes_32(
                    ids,
                    |v| {
                        let bit4 = _mm256_slli_epi16::<3>(v);
                        let bit5 = _mm256_slli_epi16::<2>(v);
                        let bit6 = _mm256_slli_epi16::<1>(v);
                        _mm256_blendv_epi8(
                            lookup_64(&lo, v, bit4, bit5),
                            lookup_64(&hi, v, bit4, bit5),
                            bit6,
                        )
                    },
                    |id| eb[usize::from(id)],
                )
            } else {
                let g0 = [t0, load16(16), load16(32), load16(48)];
                let g1 = [load16(64), load16(80), load16(96), load16(112)];
                let g2 = [load16(128), load16(144), load16(160), load16(176)];
                let g3 = [load16(192), load16(208), load16(224), load16(240)];
                let mask7 = _mm256_set1_epi8(0x7f);
                sum_lanes_32(
                    ids,
                    |v| {
                        let v7 = _mm256_and_si256(v, mask7);
                        let bit4 = _mm256_slli_epi16::<3>(v7);
                        let bit5 = _mm256_slli_epi16::<2>(v7);
                        let bit6 = _mm256_slli_epi16::<1>(v7);
                        let lo128 = _mm256_blendv_epi8(
                            lookup_64(&g0, v7, bit4, bit5),
                            lookup_64(&g1, v7, bit4, bit5),
                            bit6,
                        );
                        let hi128 = _mm256_blendv_epi8(
                            lookup_64(&g2, v7, bit4, bit5),
                            lookup_64(&g3, v7, bit4, bit5),
                            bit6,
                        );
                        _mm256_blendv_epi8(lo128, hi128, v)
                    },
                    |id| eb[usize::from(id)],
                )
            }
        }
    }
}
