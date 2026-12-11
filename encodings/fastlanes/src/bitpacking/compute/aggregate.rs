// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use fastlanes::BitPacking;
use num_traits::AsPrimitive;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::sum::Sum;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::unpack_iter::BitPacked as BitPackedUnpack;

/// BitPacked-specific `Sum`, `Max`, and `Min` kernel.
///
/// For full 1,024-element all-valid chunks, `Sum` unpacks and accumulates all FastLanes lanes
/// directly in SIMD registers without materializing or transposing a `[T; 1024]` scratch buffer.
#[derive(Debug)]
pub(crate) struct BitPackedAggregateKernel;

macro_rules! unroll_rows {
    (8, $row:ident, $body:block) => {{
        { const $row: usize = 0; $body } { const $row: usize = 1; $body }
        { const $row: usize = 2; $body } { const $row: usize = 3; $body }
        { const $row: usize = 4; $body } { const $row: usize = 5; $body }
        { const $row: usize = 6; $body } { const $row: usize = 7; $body }
    }};
    (16, $row:ident, $body:block) => {{
        { const $row: usize = 0; $body }  { const $row: usize = 1; $body }
        { const $row: usize = 2; $body }  { const $row: usize = 3; $body }
        { const $row: usize = 4; $body }  { const $row: usize = 5; $body }
        { const $row: usize = 6; $body }  { const $row: usize = 7; $body }
        { const $row: usize = 8; $body }  { const $row: usize = 9; $body }
        { const $row: usize = 10; $body } { const $row: usize = 11; $body }
        { const $row: usize = 12; $body } { const $row: usize = 13; $body }
        { const $row: usize = 14; $body } { const $row: usize = 15; $body }
    }};
    (32, $row:ident, $body:block) => {{
        { const $row: usize = 0; $body }  { const $row: usize = 1; $body }
        { const $row: usize = 2; $body }  { const $row: usize = 3; $body }
        { const $row: usize = 4; $body }  { const $row: usize = 5; $body }
        { const $row: usize = 6; $body }  { const $row: usize = 7; $body }
        { const $row: usize = 8; $body }  { const $row: usize = 9; $body }
        { const $row: usize = 10; $body } { const $row: usize = 11; $body }
        { const $row: usize = 12; $body } { const $row: usize = 13; $body }
        { const $row: usize = 14; $body } { const $row: usize = 15; $body }
        { const $row: usize = 16; $body } { const $row: usize = 17; $body }
        { const $row: usize = 18; $body } { const $row: usize = 19; $body }
        { const $row: usize = 20; $body } { const $row: usize = 21; $body }
        { const $row: usize = 22; $body } { const $row: usize = 23; $body }
        { const $row: usize = 24; $body } { const $row: usize = 25; $body }
        { const $row: usize = 26; $body } { const $row: usize = 27; $body }
        { const $row: usize = 28; $body } { const $row: usize = 29; $body }
        { const $row: usize = 30; $body } { const $row: usize = 31; $body }
    }};
    (64, $row:ident, $body:block) => {{
        { const $row: usize = 0; $body }  { const $row: usize = 1; $body }
        { const $row: usize = 2; $body }  { const $row: usize = 3; $body }
        { const $row: usize = 4; $body }  { const $row: usize = 5; $body }
        { const $row: usize = 6; $body }  { const $row: usize = 7; $body }
        { const $row: usize = 8; $body }  { const $row: usize = 9; $body }
        { const $row: usize = 10; $body } { const $row: usize = 11; $body }
        { const $row: usize = 12; $body } { const $row: usize = 13; $body }
        { const $row: usize = 14; $body } { const $row: usize = 15; $body }
        { const $row: usize = 16; $body } { const $row: usize = 17; $body }
        { const $row: usize = 18; $body } { const $row: usize = 19; $body }
        { const $row: usize = 20; $body } { const $row: usize = 21; $body }
        { const $row: usize = 22; $body } { const $row: usize = 23; $body }
        { const $row: usize = 24; $body } { const $row: usize = 25; $body }
        { const $row: usize = 26; $body } { const $row: usize = 27; $body }
        { const $row: usize = 28; $body } { const $row: usize = 29; $body }
        { const $row: usize = 30; $body } { const $row: usize = 31; $body }
        { const $row: usize = 32; $body } { const $row: usize = 33; $body }
        { const $row: usize = 34; $body } { const $row: usize = 35; $body }
        { const $row: usize = 36; $body } { const $row: usize = 37; $body }
        { const $row: usize = 38; $body } { const $row: usize = 39; $body }
        { const $row: usize = 40; $body } { const $row: usize = 41; $body }
        { const $row: usize = 42; $body } { const $row: usize = 43; $body }
        { const $row: usize = 44; $body } { const $row: usize = 45; $body }
        { const $row: usize = 46; $body } { const $row: usize = 47; $body }
        { const $row: usize = 48; $body } { const $row: usize = 49; $body }
        { const $row: usize = 50; $body } { const $row: usize = 51; $body }
        { const $row: usize = 52; $body } { const $row: usize = 53; $body }
        { const $row: usize = 54; $body } { const $row: usize = 55; $body }
        { const $row: usize = 56; $body } { const $row: usize = 57; $body }
        { const $row: usize = 58; $body } { const $row: usize = 59; $body }
        { const $row: usize = 60; $body } { const $row: usize = 61; $body }
        { const $row: usize = 62; $body } { const $row: usize = 63; $body }
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshr_u32_imm(v: std::arch::aarch64::uint32x4_t, n: usize) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u32(v, vdupq_n_s32(-(n as i32)));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshrq_n_u32::<1>(v),   2 => vshrq_n_u32::<2>(v),   3 => vshrq_n_u32::<3>(v),
            4 => vshrq_n_u32::<4>(v),   5 => vshrq_n_u32::<5>(v),   6 => vshrq_n_u32::<6>(v),
            7 => vshrq_n_u32::<7>(v),   8 => vshrq_n_u32::<8>(v),   9 => vshrq_n_u32::<9>(v),
            10 => vshrq_n_u32::<10>(v), 11 => vshrq_n_u32::<11>(v), 12 => vshrq_n_u32::<12>(v),
            13 => vshrq_n_u32::<13>(v), 14 => vshrq_n_u32::<14>(v), 15 => vshrq_n_u32::<15>(v),
            16 => vshrq_n_u32::<16>(v), 17 => vshrq_n_u32::<17>(v), 18 => vshrq_n_u32::<18>(v),
            19 => vshrq_n_u32::<19>(v), 20 => vshrq_n_u32::<20>(v), 21 => vshrq_n_u32::<21>(v),
            22 => vshrq_n_u32::<22>(v), 23 => vshrq_n_u32::<23>(v), 24 => vshrq_n_u32::<24>(v),
            25 => vshrq_n_u32::<25>(v), 26 => vshrq_n_u32::<26>(v), 27 => vshrq_n_u32::<27>(v),
            28 => vshrq_n_u32::<28>(v), 29 => vshrq_n_u32::<29>(v), 30 => vshrq_n_u32::<30>(v),
            31 => vshrq_n_u32::<31>(v),
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshl_u32_imm(v: std::arch::aarch64::uint32x4_t, n: usize) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u32(v, vdupq_n_s32(n as i32));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshlq_n_u32::<1>(v),   2 => vshlq_n_u32::<2>(v),   3 => vshlq_n_u32::<3>(v),
            4 => vshlq_n_u32::<4>(v),   5 => vshlq_n_u32::<5>(v),   6 => vshlq_n_u32::<6>(v),
            7 => vshlq_n_u32::<7>(v),   8 => vshlq_n_u32::<8>(v),   9 => vshlq_n_u32::<9>(v),
            10 => vshlq_n_u32::<10>(v), 11 => vshlq_n_u32::<11>(v), 12 => vshlq_n_u32::<12>(v),
            13 => vshlq_n_u32::<13>(v), 14 => vshlq_n_u32::<14>(v), 15 => vshlq_n_u32::<15>(v),
            16 => vshlq_n_u32::<16>(v), 17 => vshlq_n_u32::<17>(v), 18 => vshlq_n_u32::<18>(v),
            19 => vshlq_n_u32::<19>(v), 20 => vshlq_n_u32::<20>(v), 21 => vshlq_n_u32::<21>(v),
            22 => vshlq_n_u32::<22>(v), 23 => vshlq_n_u32::<23>(v), 24 => vshlq_n_u32::<24>(v),
            25 => vshlq_n_u32::<25>(v), 26 => vshlq_n_u32::<26>(v), 27 => vshlq_n_u32::<27>(v),
            28 => vshlq_n_u32::<28>(v), 29 => vshlq_n_u32::<29>(v), 30 => vshlq_n_u32::<30>(v),
            31 => vshlq_n_u32::<31>(v),
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshr_u64_imm(v: std::arch::aarch64::uint64x2_t, n: usize) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u64(v, vdupq_n_s64(-(n as i64)));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshrq_n_u64::<1>(v),   2 => vshrq_n_u64::<2>(v),   3 => vshrq_n_u64::<3>(v),
            4 => vshrq_n_u64::<4>(v),   5 => vshrq_n_u64::<5>(v),   6 => vshrq_n_u64::<6>(v),
            7 => vshrq_n_u64::<7>(v),   8 => vshrq_n_u64::<8>(v),   9 => vshrq_n_u64::<9>(v),
            10 => vshrq_n_u64::<10>(v), 11 => vshrq_n_u64::<11>(v), 12 => vshrq_n_u64::<12>(v),
            13 => vshrq_n_u64::<13>(v), 14 => vshrq_n_u64::<14>(v), 15 => vshrq_n_u64::<15>(v),
            16 => vshrq_n_u64::<16>(v), 17 => vshrq_n_u64::<17>(v), 18 => vshrq_n_u64::<18>(v),
            19 => vshrq_n_u64::<19>(v), 20 => vshrq_n_u64::<20>(v), 21 => vshrq_n_u64::<21>(v),
            22 => vshrq_n_u64::<22>(v), 23 => vshrq_n_u64::<23>(v), 24 => vshrq_n_u64::<24>(v),
            25 => vshrq_n_u64::<25>(v), 26 => vshrq_n_u64::<26>(v), 27 => vshrq_n_u64::<27>(v),
            28 => vshrq_n_u64::<28>(v), 29 => vshrq_n_u64::<29>(v), 30 => vshrq_n_u64::<30>(v),
            31 => vshrq_n_u64::<31>(v), 32 => vshrq_n_u64::<32>(v), 33 => vshrq_n_u64::<33>(v),
            34 => vshrq_n_u64::<34>(v), 35 => vshrq_n_u64::<35>(v), 36 => vshrq_n_u64::<36>(v),
            37 => vshrq_n_u64::<37>(v), 38 => vshrq_n_u64::<38>(v), 39 => vshrq_n_u64::<39>(v),
            40 => vshrq_n_u64::<40>(v), 41 => vshrq_n_u64::<41>(v), 42 => vshrq_n_u64::<42>(v),
            43 => vshrq_n_u64::<43>(v), 44 => vshrq_n_u64::<44>(v), 45 => vshrq_n_u64::<45>(v),
            46 => vshrq_n_u64::<46>(v), 47 => vshrq_n_u64::<47>(v), 48 => vshrq_n_u64::<48>(v),
            49 => vshrq_n_u64::<49>(v), 50 => vshrq_n_u64::<50>(v), 51 => vshrq_n_u64::<51>(v),
            52 => vshrq_n_u64::<52>(v), 53 => vshrq_n_u64::<53>(v), 54 => vshrq_n_u64::<54>(v),
            55 => vshrq_n_u64::<55>(v), 56 => vshrq_n_u64::<56>(v), 57 => vshrq_n_u64::<57>(v),
            58 => vshrq_n_u64::<58>(v), 59 => vshrq_n_u64::<59>(v), 60 => vshrq_n_u64::<60>(v),
            61 => vshrq_n_u64::<61>(v), 62 => vshrq_n_u64::<62>(v), 63 => vshrq_n_u64::<63>(v),
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vshl_u64_imm(v: std::arch::aarch64::uint64x2_t, n: usize) -> std::arch::aarch64::uint64x2_t {
    use std::arch::aarch64::*;
    #[cfg(debug_assertions)]
    unsafe {
        return vshlq_u64(v, vdupq_n_s64(n as i64));
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        match n {
            0 => v,
            1 => vshlq_n_u64::<1>(v),   2 => vshlq_n_u64::<2>(v),   3 => vshlq_n_u64::<3>(v),
            4 => vshlq_n_u64::<4>(v),   5 => vshlq_n_u64::<5>(v),   6 => vshlq_n_u64::<6>(v),
            7 => vshlq_n_u64::<7>(v),   8 => vshlq_n_u64::<8>(v),   9 => vshlq_n_u64::<9>(v),
            10 => vshlq_n_u64::<10>(v), 11 => vshlq_n_u64::<11>(v), 12 => vshlq_n_u64::<12>(v),
            13 => vshlq_n_u64::<13>(v), 14 => vshlq_n_u64::<14>(v), 15 => vshlq_n_u64::<15>(v),
            16 => vshlq_n_u64::<16>(v), 17 => vshlq_n_u64::<17>(v), 18 => vshlq_n_u64::<18>(v),
            19 => vshlq_n_u64::<19>(v), 20 => vshlq_n_u64::<20>(v), 21 => vshlq_n_u64::<21>(v),
            22 => vshlq_n_u64::<22>(v), 23 => vshlq_n_u64::<23>(v), 24 => vshlq_n_u64::<24>(v),
            25 => vshlq_n_u64::<25>(v), 26 => vshlq_n_u64::<26>(v), 27 => vshlq_n_u64::<27>(v),
            28 => vshlq_n_u64::<28>(v), 29 => vshlq_n_u64::<29>(v), 30 => vshlq_n_u64::<30>(v),
            31 => vshlq_n_u64::<31>(v), 32 => vshlq_n_u64::<32>(v), 33 => vshlq_n_u64::<33>(v),
            34 => vshlq_n_u64::<34>(v), 35 => vshlq_n_u64::<35>(v), 36 => vshlq_n_u64::<36>(v),
            37 => vshlq_n_u64::<37>(v), 38 => vshlq_n_u64::<38>(v), 39 => vshlq_n_u64::<39>(v),
            40 => vshlq_n_u64::<40>(v), 41 => vshlq_n_u64::<41>(v), 42 => vshlq_n_u64::<42>(v),
            43 => vshlq_n_u64::<43>(v), 44 => vshlq_n_u64::<44>(v), 45 => vshlq_n_u64::<45>(v),
            46 => vshlq_n_u64::<46>(v), 47 => vshlq_n_u64::<47>(v), 48 => vshlq_n_u64::<48>(v),
            49 => vshlq_n_u64::<49>(v), 50 => vshlq_n_u64::<50>(v), 51 => vshlq_n_u64::<51>(v),
            52 => vshlq_n_u64::<52>(v), 53 => vshlq_n_u64::<53>(v), 54 => vshlq_n_u64::<54>(v),
            55 => vshlq_n_u64::<55>(v), 56 => vshlq_n_u64::<56>(v), 57 => vshlq_n_u64::<57>(v),
            58 => vshlq_n_u64::<58>(v), 59 => vshlq_n_u64::<59>(v), 60 => vshlq_n_u64::<60>(v),
            61 => vshlq_n_u64::<61>(v), 62 => vshlq_n_u64::<62>(v), 63 => vshlq_n_u64::<63>(v),
            _ => unreachable!(),
        }
    }
}

const INV_FL_ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

/// Branch-minimal O(1) FastLanes `u64` single-element unpacker without a 64-way `match bw`.
#[inline(always)]
pub(crate) unsafe fn unpack_single_u64_fast(bw: usize, mask: u64, chunk: &[u64], pos: usize) -> u64 {
    let lane = pos & 15;
    let o = INV_FL_ORDER[(pos >> 4) & 7];
    let s = pos >> 7;
    let row = (o << 3) | s;
    let bit = row * bw;
    let w = bit >> 6;
    let sh = bit & 63;
    unsafe {
        let lo = *chunk.get_unchecked((w << 4) | lane) >> sh;
        if sh + bw <= 64 {
            lo & mask
        } else {
            let hi = *chunk.get_unchecked(((w + 1) << 4) | lane) << (64 - sh);
            (lo | hi) & mask
        }
    }
}

/// Zero-materialization immediate-shift NEON sum of `num_chunks` consecutive 1,024-element
/// FastLanes `u64` blocks at bit-width `W`.
///
/// Hoists all masks and loop overhead across all `num_chunks` blocks with 8 lanes/pass
/// (9 NEON registers total, zero stack spills, compile-time immediate `ushr.2d`/`shl.2d`).
#[inline(never)]
fn sum_fl_blocks_u64<const W: usize>(packed: &[u64], num_chunks: usize) -> u128 {
    if W == 0 || num_chunks == 0 {
        return 0;
    }
    let chunk_words = 16 * W;
    assert!(packed.len() >= num_chunks * chunk_words);

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: `packed.len() >= num_chunks * 16 * W` is asserted above, and `W` is in `1..=52`.
        unsafe {
            // 4-wide 32-bit NEON fast path for `1 <= W <= 25`:
            // Splits each loaded 4×u64 stripe once via `uzp1.4s`/`uzp2.4s` into `lo32`/`hi32`,
            // then extracts & sums ALL 64 rows 4 lanes at a time (`ushr.4s` + `and.16b` + `add.4s`)
            // — cutting vector instruction count in HALF vs 2-wide `uint64x2_t`!
            if W <= 25 {
                let mut grand_total: u128 = 0;
                let vmask32 = vdupq_n_u32(((1u64 << W) - 1) as u32);
                let mut base_ptr = packed.as_ptr().cast::<u32>();
                let chunk_u32s = chunk_words * 2;
                for _ in 0..num_chunks {
                    let mut vblock = vdupq_n_u64(0);
                    for half in 0..2usize {
                        let base_u32 = half * 16;
                        let p0 = vld1q_u32(base_ptr.add(base_u32));
                        let p1 = vld1q_u32(base_ptr.add(base_u32 + 4));
                        let p2 = vld1q_u32(base_ptr.add(base_u32 + 8));
                        let p3 = vld1q_u32(base_ptr.add(base_u32 + 12));
                        let mut lo01 = vuzp1q_u32(p0, p1);
                        let mut hi01 = vuzp2q_u32(p0, p1);
                        let mut lo23 = vuzp1q_u32(p2, p3);
                        let mut hi23 = vuzp2q_u32(p2, p3);
                        let mut a01 = vdupq_n_u32(0);
                        let mut a23 = vdupq_n_u32(0);

                        unroll_rows!(64, ROW, {
                            let curr_word: usize = (ROW * W) / 64;
                            let next_word: usize = ((ROW + 1) * W) / 64;
                            let shift: usize = (ROW * W) % 64;
                            if next_word > curr_word {
                                let rem_bits: usize = ((ROW + 1) * W) % 64;
                                let cur_bits: usize = W - rem_bits;
                                // Since W <= 25, `shift = 64 - cur_bits >= 39 >= 32`.
                                let hi_sh = shift - 32;
                                let lo_part01 = vshr_u32_imm(hi01, hi_sh);
                                let lo_part23 = vshr_u32_imm(hi23, hi_sh);
                                if next_word < W {
                                    let off = next_word * 32 + base_u32;
                                    let q0 = vld1q_u32(base_ptr.add(off));
                                    let q1 = vld1q_u32(base_ptr.add(off + 4));
                                    let q2 = vld1q_u32(base_ptr.add(off + 8));
                                    let q3 = vld1q_u32(base_ptr.add(off + 12));
                                    let nlo01 = vuzp1q_u32(q0, q1);
                                    let nhi01 = vuzp2q_u32(q0, q1);
                                    let nlo23 = vuzp1q_u32(q2, q3);
                                    let nhi23 = vuzp2q_u32(q2, q3);
                                    if rem_bits > 0 {
                                        let vrem = vdupq_n_u32(((1u64 << rem_bits) - 1) as u32);
                                        a01 = vaddq_u32(
                                            a01,
                                            vorrq_u32(
                                                lo_part01,
                                                vshl_u32_imm(vandq_u32(nlo01, vrem), cur_bits),
                                            ),
                                        );
                                        a23 = vaddq_u32(
                                            a23,
                                            vorrq_u32(
                                                lo_part23,
                                                vshl_u32_imm(vandq_u32(nlo23, vrem), cur_bits),
                                            ),
                                        );
                                    } else {
                                        a01 = vaddq_u32(a01, lo_part01);
                                        a23 = vaddq_u32(a23, lo_part23);
                                    }
                                    #[allow(unused_assignments)]
                                    {
                                        lo01 = nlo01;
                                        hi01 = nhi01;
                                        lo23 = nlo23;
                                        hi23 = nhi23;
                                    }
                                } else {
                                    a01 = vaddq_u32(a01, lo_part01);
                                    a23 = vaddq_u32(a23, lo_part23);
                                }
                            } else if shift + W <= 32 {
                                a01 = vaddq_u32(a01, vandq_u32(vshr_u32_imm(lo01, shift), vmask32));
                                a23 = vaddq_u32(a23, vandq_u32(vshr_u32_imm(lo23, shift), vmask32));
                            } else if shift >= 32 {
                                let hi_sh = shift - 32;
                                a01 = vaddq_u32(a01, vandq_u32(vshr_u32_imm(hi01, hi_sh), vmask32));
                                a23 = vaddq_u32(a23, vandq_u32(vshr_u32_imm(hi23, hi_sh), vmask32));
                            } else {
                                // Straddles the 32-bit boundary inside the 64-bit word.
                                let lo_bits = 32 - shift;
                                let v01 = vorrq_u32(
                                    vshr_u32_imm(lo01, shift),
                                    vshl_u32_imm(hi01, lo_bits),
                                );
                                let v23 = vorrq_u32(
                                    vshr_u32_imm(lo23, shift),
                                    vshl_u32_imm(hi23, lo_bits),
                                );
                                a01 = vaddq_u32(a01, vandq_u32(v01, vmask32));
                                a23 = vaddq_u32(a23, vandq_u32(v23, vmask32));
                            }
                        });
                        vblock = vpadalq_u32(vblock, a01);
                        vblock = vpadalq_u32(vblock, a23);
                    }
                    grand_total += u128::from(vgetq_lane_u64(vblock, 0))
                        + u128::from(vgetq_lane_u64(vblock, 1));
                    base_ptr = base_ptr.add(chunk_u32s);
                }
                return grand_total;
            }

            let mut grand_total: u128 = 0;
            let vmask = vdupq_n_u64((1u64 << W) - 1);
            let mut base_ptr = packed.as_ptr();
            for _ in 0..num_chunks {
                let mut vtotal = vdupq_n_u64(0);
                for half in 0..2usize {
                    let base_l = half * 8;
                    let mut c0 = vld1q_u64(base_ptr.add(base_l));
                    let mut c1 = vld1q_u64(base_ptr.add(base_l + 2));
                    let mut c2 = vld1q_u64(base_ptr.add(base_l + 4));
                    let mut c3 = vld1q_u64(base_ptr.add(base_l + 6));
                    let mut a0 = vdupq_n_u64(0);
                    let mut a1 = vdupq_n_u64(0);
                    let mut a2 = vdupq_n_u64(0);
                    let mut a3 = vdupq_n_u64(0);

                    unroll_rows!(64, ROW, {
                        let curr_word: usize = (ROW * W) / 64;
                        let next_word: usize = ((ROW + 1) * W) / 64;
                        let shift: usize = (ROW * W) % 64;
                        if next_word > curr_word {
                            let rem_bits: usize = ((ROW + 1) * W) % 64;
                            let cur_bits: usize = W - rem_bits;
                            let vcur_mask = vdupq_n_u64((1u64 << cur_bits) - 1);
                            let lo0 = vandq_u64(vshr_u64_imm(c0, shift), vcur_mask);
                            let lo1 = vandq_u64(vshr_u64_imm(c1, shift), vcur_mask);
                            let lo2 = vandq_u64(vshr_u64_imm(c2, shift), vcur_mask);
                            let lo3 = vandq_u64(vshr_u64_imm(c3, shift), vcur_mask);
                            if next_word < W {
                                let off = next_word * 16 + base_l;
                                let n0 = vld1q_u64(base_ptr.add(off));
                                let n1 = vld1q_u64(base_ptr.add(off + 2));
                                let n2 = vld1q_u64(base_ptr.add(off + 4));
                                let n3 = vld1q_u64(base_ptr.add(off + 6));
                                if rem_bits > 0 {
                                    let vrem_mask = vdupq_n_u64((1u64 << rem_bits) - 1);
                                    a0 = vaddq_u64(a0, vorrq_u64(lo0, vshl_u64_imm(vandq_u64(n0, vrem_mask), cur_bits)));
                                    a1 = vaddq_u64(a1, vorrq_u64(lo1, vshl_u64_imm(vandq_u64(n1, vrem_mask), cur_bits)));
                                    a2 = vaddq_u64(a2, vorrq_u64(lo2, vshl_u64_imm(vandq_u64(n2, vrem_mask), cur_bits)));
                                    a3 = vaddq_u64(a3, vorrq_u64(lo3, vshl_u64_imm(vandq_u64(n3, vrem_mask), cur_bits)));
                                } else {
                                    a0 = vaddq_u64(a0, lo0);
                                    a1 = vaddq_u64(a1, lo1);
                                    a2 = vaddq_u64(a2, lo2);
                                    a3 = vaddq_u64(a3, lo3);
                                }
                                #[allow(unused_assignments)]
                                {
                                    c0 = n0;
                                    c1 = n1;
                                    c2 = n2;
                                    c3 = n3;
                                }
                            } else {
                                a0 = vaddq_u64(a0, lo0);
                                a1 = vaddq_u64(a1, lo1);
                                a2 = vaddq_u64(a2, lo2);
                                a3 = vaddq_u64(a3, lo3);
                            }
                        } else {
                            a0 = vaddq_u64(a0, vandq_u64(vshr_u64_imm(c0, shift), vmask));
                            a1 = vaddq_u64(a1, vandq_u64(vshr_u64_imm(c1, shift), vmask));
                            a2 = vaddq_u64(a2, vandq_u64(vshr_u64_imm(c2, shift), vmask));
                            a3 = vaddq_u64(a3, vandq_u64(vshr_u64_imm(c3, shift), vmask));
                        }
                    });
                    vtotal = vaddq_u64(vtotal, vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3)));
                }
                grand_total += u128::from(vgetq_lane_u64(vtotal, 0))
                    + u128::from(vgetq_lane_u64(vtotal, 1));
                base_ptr = base_ptr.add(chunk_words);
            }
            return grand_total;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mask: u64 = (1u64 << W) - 1;
        let mut grand_total: u128 = 0;
        for c in 0..num_chunks {
            let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
            let mut total = 0u64;
            for half in 0..2 {
                let base_l = half * 8;
                let mut cur = [0u64; 8];
                cur.copy_from_slice(&chunk[base_l..base_l + 8]);
                let mut acc = [0u64; 8];
                unroll_rows!(64, ROW, {
                    let curr_word: usize = (ROW * W) / 64;
                    let next_word: usize = ((ROW + 1) * W) / 64;
                    let shift: usize = (ROW * W) % 64;
                    if next_word > curr_word {
                        let rem_bits: usize = ((ROW + 1) * W) % 64;
                        let cur_bits: usize = W - rem_bits;
                        let cur_mask: u64 = (1u64 << cur_bits) - 1;
                        if next_word < W {
                            let mut next = [0u64; 8];
                            let off = next_word * 16 + base_l;
                            next.copy_from_slice(&chunk[off..off + 8]);
                            let rem_mask: u64 = (1u64 << rem_bits) - 1;
                            for l in 0..8 {
                                let lo = (cur[l] >> shift) & cur_mask;
                                let hi = (next[l] & rem_mask) << cur_bits;
                                acc[l] = acc[l].wrapping_add(lo | hi);
                            }
                            #[allow(unused_assignments)]
                            {
                                cur = next;
                            }
                        } else {
                            for l in 0..8 {
                                let lo = (cur[l] >> shift) & cur_mask;
                                acc[l] = acc[l].wrapping_add(lo);
                            }
                        }
                    } else {
                        for l in 0..8 {
                            acc[l] = acc[l].wrapping_add((cur[l] >> shift) & mask);
                        }
                    }
                });
                for v in acc {
                    total = total.wrapping_add(v);
                }
            }
            grand_total += u128::from(total);
        }
        grand_total
    }
}

/// Zero-materialization in-register sum of one 1,024-element FastLanes `u32` block at width `W`.
#[inline(always)]
fn sum_fl_block_u32<const W: usize>(packed: &[u32]) -> u64 {
    if W == 0 {
        return 0;
    }
    if W == 32 {
        let mut total = 0u64;
        for &v in &packed[..1024] {
            total = total.wrapping_add(u64::from(v));
        }
        return total;
    }
    let mask: u32 = (1u32 << W) - 1;
    let mut cur = [0u32; 32];
    cur.copy_from_slice(&packed[0..32]);
    let mut acc = [0u64; 32];
    unroll_rows!(32, ROW, {
        let curr_word: usize = (ROW * W) / 32;
        let next_word: usize = ((ROW + 1) * W) / 32;
        let shift: usize = (ROW * W) % 32;
        if next_word > curr_word {
            let rem_bits: usize = ((ROW + 1) * W) % 32;
            let cur_bits: usize = W - rem_bits;
            let cur_mask: u32 = (1u32 << cur_bits) - 1;
            if next_word < W {
                let mut next = [0u32; 32];
                next.copy_from_slice(&packed[next_word * 32..(next_word + 1) * 32]);
                let rem_mask: u32 = (1u32 << rem_bits) - 1;
                for l in 0..32 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    let hi = (next[l] & rem_mask) << cur_bits;
                    acc[l] = acc[l].wrapping_add(u64::from(lo | hi));
                }
                #[allow(unused_assignments)]
                {
                    cur = next;
                }
            } else {
                for l in 0..32 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    acc[l] = acc[l].wrapping_add(u64::from(lo));
                }
            }
        } else {
            for l in 0..32 {
                acc[l] = acc[l].wrapping_add(u64::from((cur[l] >> shift) & mask));
            }
        }
    });
    let mut total = 0u64;
    for v in acc {
        total = total.wrapping_add(v);
    }
    total
}

/// Zero-materialization in-register sum of one 1,024-element FastLanes `u16` block at width `W`.
#[inline(always)]
fn sum_fl_block_u16<const W: usize>(packed: &[u16]) -> u64 {
    if W == 0 {
        return 0;
    }
    if W == 16 {
        let mut total = 0u64;
        for &v in &packed[..1024] {
            total = total.wrapping_add(u64::from(v));
        }
        return total;
    }
    let mask: u16 = (1u16 << W) - 1;
    let mut cur = [0u16; 64];
    cur.copy_from_slice(&packed[0..64]);
    let mut acc = [0u32; 64];
    unroll_rows!(16, ROW, {
        let curr_word: usize = (ROW * W) / 16;
        let next_word: usize = ((ROW + 1) * W) / 16;
        let shift: usize = (ROW * W) % 16;
        if next_word > curr_word {
            let rem_bits: usize = ((ROW + 1) * W) % 16;
            let cur_bits: usize = W - rem_bits;
            let cur_mask: u16 = (1u16 << cur_bits) - 1;
            if next_word < W {
                let mut next = [0u16; 64];
                next.copy_from_slice(&packed[next_word * 64..(next_word + 1) * 64]);
                let rem_mask: u16 = (1u16 << rem_bits) - 1;
                for l in 0..64 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    let hi = (next[l] & rem_mask) << cur_bits;
                    acc[l] = acc[l].wrapping_add(u32::from(lo | hi));
                }
                #[allow(unused_assignments)]
                {
                    cur = next;
                }
            } else {
                for l in 0..64 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    acc[l] = acc[l].wrapping_add(u32::from(lo));
                }
            }
        } else {
            for l in 0..64 {
                acc[l] = acc[l].wrapping_add(u32::from((cur[l] >> shift) & mask));
            }
        }
    });
    let mut total = 0u64;
    for v in acc {
        total = total.wrapping_add(u64::from(v));
    }
    total
}

/// Zero-materialization in-register sum of one 1,024-element FastLanes `u8` block at width `W`.
#[inline(always)]
fn sum_fl_block_u8<const W: usize>(packed: &[u8]) -> u64 {
    if W == 0 {
        return 0;
    }
    if W == 8 {
        let mut total = 0u64;
        for &v in &packed[..1024] {
            total = total.wrapping_add(u64::from(v));
        }
        return total;
    }
    let mask: u8 = (1u8 << W) - 1;
    let mut cur = [0u8; 128];
    cur.copy_from_slice(&packed[0..128]);
    let mut acc = [0u16; 128];
    unroll_rows!(8, ROW, {
        let curr_word: usize = (ROW * W) / 8;
        let next_word: usize = ((ROW + 1) * W) / 8;
        let shift: usize = (ROW * W) % 8;
        if next_word > curr_word {
            let rem_bits: usize = ((ROW + 1) * W) % 8;
            let cur_bits: usize = W - rem_bits;
            let cur_mask: u8 = (1u8 << cur_bits) - 1;
            if next_word < W {
                let mut next = [0u8; 128];
                next.copy_from_slice(&packed[next_word * 128..(next_word + 1) * 128]);
                let rem_mask: u8 = (1u8 << rem_bits) - 1;
                for l in 0..128 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    let hi = (next[l] & rem_mask) << cur_bits;
                    acc[l] = acc[l].wrapping_add(u16::from(lo | hi));
                }
                #[allow(unused_assignments)]
                {
                    cur = next;
                }
            } else {
                for l in 0..128 {
                    let lo = (cur[l] >> shift) & cur_mask;
                    acc[l] = acc[l].wrapping_add(u16::from(lo));
                }
            }
        } else {
            for l in 0..128 {
                acc[l] = acc[l].wrapping_add(u16::from((cur[l] >> shift) & mask));
            }
        }
    });
    let mut total = 0u64;
    for v in acc {
        total = total.wrapping_add(u64::from(v));
    }
    total
}

fn dispatch_sum_fl_blocks_u64(bw: usize, packed: &[u64], num_chunks: usize) -> Option<u128> {
    Some(match bw {
        0 => 0,
        1 => sum_fl_blocks_u64::<1>(packed, num_chunks),
        2 => sum_fl_blocks_u64::<2>(packed, num_chunks),
        3 => sum_fl_blocks_u64::<3>(packed, num_chunks),
        4 => sum_fl_blocks_u64::<4>(packed, num_chunks),
        5 => sum_fl_blocks_u64::<5>(packed, num_chunks),
        6 => sum_fl_blocks_u64::<6>(packed, num_chunks),
        7 => sum_fl_blocks_u64::<7>(packed, num_chunks),
        8 => sum_fl_blocks_u64::<8>(packed, num_chunks),
        9 => sum_fl_blocks_u64::<9>(packed, num_chunks),
        10 => sum_fl_blocks_u64::<10>(packed, num_chunks),
        11 => sum_fl_blocks_u64::<11>(packed, num_chunks),
        12 => sum_fl_blocks_u64::<12>(packed, num_chunks),
        13 => sum_fl_blocks_u64::<13>(packed, num_chunks),
        14 => sum_fl_blocks_u64::<14>(packed, num_chunks),
        15 => sum_fl_blocks_u64::<15>(packed, num_chunks),
        16 => sum_fl_blocks_u64::<16>(packed, num_chunks),
        17 => sum_fl_blocks_u64::<17>(packed, num_chunks),
        18 => sum_fl_blocks_u64::<18>(packed, num_chunks),
        19 => sum_fl_blocks_u64::<19>(packed, num_chunks),
        20 => sum_fl_blocks_u64::<20>(packed, num_chunks),
        21 => sum_fl_blocks_u64::<21>(packed, num_chunks),
        22 => sum_fl_blocks_u64::<22>(packed, num_chunks),
        23 => sum_fl_blocks_u64::<23>(packed, num_chunks),
        24 => sum_fl_blocks_u64::<24>(packed, num_chunks),
        25 => sum_fl_blocks_u64::<25>(packed, num_chunks),
        26 => sum_fl_blocks_u64::<26>(packed, num_chunks),
        27 => sum_fl_blocks_u64::<27>(packed, num_chunks),
        28 => sum_fl_blocks_u64::<28>(packed, num_chunks),
        29 => sum_fl_blocks_u64::<29>(packed, num_chunks),
        30 => sum_fl_blocks_u64::<30>(packed, num_chunks),
        31 => sum_fl_blocks_u64::<31>(packed, num_chunks),
        32 => sum_fl_blocks_u64::<32>(packed, num_chunks),
        33 => sum_fl_blocks_u64::<33>(packed, num_chunks),
        34 => sum_fl_blocks_u64::<34>(packed, num_chunks),
        35 => sum_fl_blocks_u64::<35>(packed, num_chunks),
        36 => sum_fl_blocks_u64::<36>(packed, num_chunks),
        37 => sum_fl_blocks_u64::<37>(packed, num_chunks),
        38 => sum_fl_blocks_u64::<38>(packed, num_chunks),
        39 => sum_fl_blocks_u64::<39>(packed, num_chunks),
        40 => sum_fl_blocks_u64::<40>(packed, num_chunks),
        41 => sum_fl_blocks_u64::<41>(packed, num_chunks),
        42 => sum_fl_blocks_u64::<42>(packed, num_chunks),
        43 => sum_fl_blocks_u64::<43>(packed, num_chunks),
        44 => sum_fl_blocks_u64::<44>(packed, num_chunks),
        45 => sum_fl_blocks_u64::<45>(packed, num_chunks),
        46 => sum_fl_blocks_u64::<46>(packed, num_chunks),
        47 => sum_fl_blocks_u64::<47>(packed, num_chunks),
        48 => sum_fl_blocks_u64::<48>(packed, num_chunks),
        49 => sum_fl_blocks_u64::<49>(packed, num_chunks),
        50 => sum_fl_blocks_u64::<50>(packed, num_chunks),
        51 => sum_fl_blocks_u64::<51>(packed, num_chunks),
        52 => sum_fl_blocks_u64::<52>(packed, num_chunks),
        _ => return None,
    })
}

fn dispatch_sum_fl_block_u64(bw: usize, packed: &[u64]) -> Option<u64> {
    dispatch_sum_fl_blocks_u64(bw, packed, 1).map(|v| v as u64)
}

fn dispatch_sum_fl_block_u32(bw: usize, packed: &[u32]) -> Option<u64> {
    Some(match bw {
        0 => 0,
        1 => sum_fl_block_u32::<1>(packed),
        2 => sum_fl_block_u32::<2>(packed),
        3 => sum_fl_block_u32::<3>(packed),
        4 => sum_fl_block_u32::<4>(packed),
        5 => sum_fl_block_u32::<5>(packed),
        6 => sum_fl_block_u32::<6>(packed),
        7 => sum_fl_block_u32::<7>(packed),
        8 => sum_fl_block_u32::<8>(packed),
        9 => sum_fl_block_u32::<9>(packed),
        10 => sum_fl_block_u32::<10>(packed),
        11 => sum_fl_block_u32::<11>(packed),
        12 => sum_fl_block_u32::<12>(packed),
        13 => sum_fl_block_u32::<13>(packed),
        14 => sum_fl_block_u32::<14>(packed),
        15 => sum_fl_block_u32::<15>(packed),
        16 => sum_fl_block_u32::<16>(packed),
        17 => sum_fl_block_u32::<17>(packed),
        18 => sum_fl_block_u32::<18>(packed),
        19 => sum_fl_block_u32::<19>(packed),
        20 => sum_fl_block_u32::<20>(packed),
        21 => sum_fl_block_u32::<21>(packed),
        22 => sum_fl_block_u32::<22>(packed),
        23 => sum_fl_block_u32::<23>(packed),
        24 => sum_fl_block_u32::<24>(packed),
        25 => sum_fl_block_u32::<25>(packed),
        26 => sum_fl_block_u32::<26>(packed),
        27 => sum_fl_block_u32::<27>(packed),
        28 => sum_fl_block_u32::<28>(packed),
        29 => sum_fl_block_u32::<29>(packed),
        30 => sum_fl_block_u32::<30>(packed),
        31 => sum_fl_block_u32::<31>(packed),
        32 => sum_fl_block_u32::<32>(packed),
        _ => return None,
    })
}

fn dispatch_sum_fl_block_u16(bw: usize, packed: &[u16]) -> Option<u64> {
    Some(match bw {
        0 => 0,
        1 => sum_fl_block_u16::<1>(packed),
        2 => sum_fl_block_u16::<2>(packed),
        3 => sum_fl_block_u16::<3>(packed),
        4 => sum_fl_block_u16::<4>(packed),
        5 => sum_fl_block_u16::<5>(packed),
        6 => sum_fl_block_u16::<6>(packed),
        7 => sum_fl_block_u16::<7>(packed),
        8 => sum_fl_block_u16::<8>(packed),
        9 => sum_fl_block_u16::<9>(packed),
        10 => sum_fl_block_u16::<10>(packed),
        11 => sum_fl_block_u16::<11>(packed),
        12 => sum_fl_block_u16::<12>(packed),
        13 => sum_fl_block_u16::<13>(packed),
        14 => sum_fl_block_u16::<14>(packed),
        15 => sum_fl_block_u16::<15>(packed),
        16 => sum_fl_block_u16::<16>(packed),
        _ => return None,
    })
}

fn dispatch_sum_fl_block_u8(bw: usize, packed: &[u8]) -> Option<u64> {
    Some(match bw {
        0 => 0,
        1 => sum_fl_block_u8::<1>(packed),
        2 => sum_fl_block_u8::<2>(packed),
        3 => sum_fl_block_u8::<3>(packed),
        4 => sum_fl_block_u8::<4>(packed),
        5 => sum_fl_block_u8::<5>(packed),
        6 => sum_fl_block_u8::<6>(packed),
        7 => sum_fl_block_u8::<7>(packed),
        8 => sum_fl_block_u8::<8>(packed),
        _ => return None,
    })
}

/// Sums a global all-valid `BitPacked` array (with an optional logical `slice_start..slice_start+len`
/// subrange) directly in registers without calling `BitPacked::slice` or `Patches::slice`.
pub(crate) fn try_sum_global_slice_in_register_i64(
    array: ArrayView<'_, BitPacked>,
    slice_start: usize,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    let BitWidthsView::Global(bw_u8) = array.bit_widths() else {
        return Ok(None);
    };
    let bw = usize::from(bw_u8);
    if bw > 52 {
        return Ok(None);
    }
    let packed = array.packed_slice::<u64>();
    let bp_offset = usize::from(array.offset());
    let start_phys = bp_offset + slice_start;
    let end_phys = start_phys + len;
    let chunk_words = 16 * bw;
    let mask = if bw == 0 { 0u64 } else { (1u64 << bw) - 1 };
    let mut acc: i128 = 0;

    if bw > 0 {
        let mut cur_phys = start_phys;
        let start_in_chunk = cur_phys % FL_CHUNK_SIZE;
        if start_in_chunk > 0 {
            let c = cur_phys / FL_CHUNK_SIZE;
            let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
            let first_end_in_chunk = (start_in_chunk + len).min(FL_CHUNK_SIZE);
            for pos in start_in_chunk..first_end_in_chunk {
                let v = unsafe { unpack_single_u64_fast(bw, mask, chunk, pos) };
                acc += i128::from(v as i64);
            }
            cur_phys += first_end_in_chunk - start_in_chunk;
        }
        let full_start_c = cur_phys / FL_CHUNK_SIZE;
        let full_count = (end_phys - cur_phys) / FL_CHUNK_SIZE;
        if full_count > 0 {
            let Some(blocks_sum) =
                dispatch_sum_fl_blocks_u64(bw, &packed[full_start_c * chunk_words..], full_count)
            else {
                return Ok(None);
            };
            acc += blocks_sum as i128;
            cur_phys += full_count * FL_CHUNK_SIZE;
        }
        if cur_phys < end_phys {
            let c = cur_phys / FL_CHUNK_SIZE;
            let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
            for pos in 0..(end_phys - cur_phys) {
                let v = unsafe { unpack_single_u64_fast(bw, mask, chunk, pos) };
                acc += i128::from(v as i64);
            }
        }
    }

    if let Some(p) = array.patches() {
        let p_offset = p.offset();
        let idx_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let val_prim = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        let vals = val_prim.as_slice::<i64>();
        let slice_end = slice_start + len;
        match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
            for (&raw_idx, &new_v) in idx_prim.as_slice::<I>().iter().zip(vals.iter()) {
                let logical = AsPrimitive::<usize>::as_(raw_idx) - p_offset;
                if logical < slice_start {
                    continue;
                }
                if logical >= slice_end {
                    break;
                }
                let old_v = if bw == 0 {
                    0i64
                } else {
                    let phys = bp_offset + logical;
                    let c = phys / FL_CHUNK_SIZE;
                    let pos = phys % FL_CHUNK_SIZE;
                    let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
                    unsafe { unpack_single_u64_fast(bw, mask, chunk, pos) as i64 }
                };
                acc += i128::from(new_v) - i128::from(old_v);
            }
        });
    }

    Ok(Some(match i64::try_from(acc) {
        Ok(v) => Scalar::primitive(v, Nullability::Nullable),
        Err(_) => Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
    }))
}

fn try_sum_global_in_register_i64(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    try_sum_global_slice_in_register_i64(array, 0, array.len(), ctx)
}

fn try_sum_global_in_register_u64(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    let BitWidthsView::Global(bw_u8) = array.bit_widths() else {
        return Ok(None);
    };
    let bw = usize::from(bw_u8);
    if bw > 52 {
        return Ok(None);
    }
    let packed = array.packed_slice::<u64>();
    let offset = usize::from(array.offset());
    let len = array.len();
    let chunk_words = 16 * bw;
    let mut acc: u128 = 0;

    if bw > 0 {
        let mut cur_phys = offset;
        let end_phys = offset + len;
        if offset > 0 {
            let first_end = end_phys.min(FL_CHUNK_SIZE);
            let chunk = &packed[0..chunk_words];
            for pos in offset..first_end {
                let v = unsafe { u64::unchecked_unpack_single(bw, chunk, pos) };
                acc += u128::from(v);
            }
            cur_phys = first_end;
        }
        let full_start_c = cur_phys / FL_CHUNK_SIZE;
        let full_count = (end_phys - cur_phys) / FL_CHUNK_SIZE;
        if full_count > 0 {
            let Some(blocks_sum) =
                dispatch_sum_fl_blocks_u64(bw, &packed[full_start_c * chunk_words..], full_count)
            else {
                return Ok(None);
            };
            acc += blocks_sum;
            cur_phys += full_count * FL_CHUNK_SIZE;
        }
        if cur_phys < end_phys {
            let c = cur_phys / FL_CHUNK_SIZE;
            let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
            for pos in 0..(end_phys - cur_phys) {
                let v = unsafe { u64::unchecked_unpack_single(bw, chunk, pos) };
                acc += u128::from(v);
            }
        }
    }

    if let Some(p) = array.patches() {
        let p_offset = p.offset();
        let idx_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let val_prim = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        let vals = val_prim.as_slice::<u64>();
        match_each_unsigned_integer_ptype!(idx_prim.ptype(), |I| {
            for (&raw_idx, &new_v) in idx_prim.as_slice::<I>().iter().zip(vals.iter()) {
                let rel_idx = AsPrimitive::<usize>::as_(raw_idx) - p_offset;
                let old_v = if bw == 0 {
                    0u64
                } else {
                    let phys = offset + rel_idx;
                    let c = phys / FL_CHUNK_SIZE;
                    let pos = phys % FL_CHUNK_SIZE;
                    let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
                    unsafe { u64::unchecked_unpack_single(bw, chunk, pos) }
                };
                acc = acc + u128::from(new_v) - u128::from(old_v);
            }
        });
    }

    Ok(Some(match u64::try_from(acc) {
        Ok(v) => Scalar::primitive(v, Nullability::Nullable),
        Err(_) => Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
    }))
}

impl DynAggregateKernel for BitPackedAggregateKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(array) = batch.as_opt::<BitPacked>() else {
            return Ok(None);
        };

        // Fast path for both global and per-chunk BitPacked.v2 (including patches on Sum).
        if let BitWidthsView::Blocked(offsets_arr) = array.bit_widths() {
            if !aggregate_fn.is::<Sum>() || array.patches().is_some() {
                return Ok(None);
            }
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(zero_sum_scalar(batch.dtype().as_ptype())));
            }
            let offsets_prim = offsets_arr.clone().execute::<PrimitiveArray>(ctx)?;
            let offsets: Vec<usize> = match_each_unsigned_integer_ptype!(offsets_prim.ptype(), |O| {
                offsets_prim
                    .as_slice::<O>()
                    .iter()
                    .map(|&v| AsPrimitive::<usize>::as_(v))
                    .collect()
            });
            let ptype = batch.dtype().as_ptype();
            let result = match ptype {
                PType::U8 => sum_blocked_unsigned::<u8>(array, &offsets, &validity),
                PType::U16 => sum_blocked_unsigned::<u16>(array, &offsets, &validity),
                PType::U32 => sum_blocked_unsigned::<u32>(array, &offsets, &validity),
                PType::U64 => sum_blocked_unsigned::<u64>(array, &offsets, &validity),
                PType::I8 => sum_blocked_signed::<i8, u8>(array, &offsets, &validity),
                PType::I16 => sum_blocked_signed::<i16, u16>(array, &offsets, &validity),
                PType::I32 => sum_blocked_signed::<i32, u32>(array, &offsets, &validity),
                PType::I64 => sum_blocked_signed::<i64, u64>(array, &offsets, &validity),
                _ => return Ok(None),
            };
            return Ok(Some(result));
        }

        if aggregate_fn.is::<Sum>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(zero_sum_scalar(batch.dtype().as_ptype())));
            }
            let ptype = batch.dtype().as_ptype();
            if matches!(validity, Mask::AllTrue(_)) {
                match ptype {
                    PType::I64 => {
                        if let Some(res) = try_sum_global_in_register_i64(array, ctx)? {
                            return Ok(Some(res));
                        }
                    }
                    PType::U64 => {
                        if let Some(res) = try_sum_global_in_register_u64(array, ctx)? {
                            return Ok(Some(res));
                        }
                    }
                    _ => {}
                }
            }
            let result = match ptype {
                PType::U8 => sum_unsigned::<u8>(array, &validity, ctx)?,
                PType::U16 => sum_unsigned::<u16>(array, &validity, ctx)?,
                PType::U32 => sum_unsigned::<u32>(array, &validity, ctx)?,
                PType::U64 => sum_unsigned::<u64>(array, &validity, ctx)?,
                PType::I8 => sum_signed::<i8>(array, &validity, ctx)?,
                PType::I16 => sum_signed::<i16>(array, &validity, ctx)?,
                PType::I32 => sum_signed::<i32>(array, &validity, ctx)?,
                PType::I64 => sum_signed::<i64>(array, &validity, ctx)?,
                _ => return Ok(None),
            };
            return Ok(Some(result));
        }

        if array.patches().is_some() {
            return Ok(None);
        }

        if aggregate_fn.is::<Max>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let result = match_each_integer_ptype!(batch.dtype().as_ptype(), |T| {
                max_int::<T>(array, &validity)?
            });
            return Ok(Some(result));
        }

        if aggregate_fn.is::<Min>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let result = match_each_integer_ptype!(batch.dtype().as_ptype(), |T| {
                min_int::<T>(array, &validity)?
            });
            return Ok(Some(result));
        }

        Ok(None)
    }
}

fn zero_sum_scalar(ptype: PType) -> Scalar {
    if ptype.is_unsigned_int() {
        Scalar::primitive(0u64, Nullability::Nullable)
    } else {
        Scalar::primitive(0i64, Nullability::Nullable)
    }
}

fn sum_blocked_unsigned<T>(
    array: ArrayView<'_, BitPacked>,
    offsets: &[usize],
    validity: &Mask,
) -> Scalar
where
    T: BitPacking + Copy + Into<u64>,
{
    let packed_bytes = array.packed().as_host().as_slice();
    let offset = usize::from(array.offset());
    let len = array.len();
    let num_blocks = offsets.len().saturating_sub(1);
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; FL_CHUNK_SIZE];
    let mut acc: u64 = 0;
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    for b in 0..num_blocks {
        let start_in_block = if b == 0 { offset } else { 0 };
        let remaining = len - out_idx;
        if remaining == 0 {
            break;
        }
        let end_in_block = (start_in_block + remaining).min(FL_CHUNK_SIZE);
        let count = end_in_block - start_in_block;

        let byte_start = offsets[b];
        let byte_end = offsets[b + 1];
        let bw = (byte_end - byte_start) / 128;
        if bw == 0 {
            out_idx += count;
            continue;
        }

        let block_bytes = &packed_bytes[byte_start..byte_end];
        // SAFETY: `packed` buffer is aligned to `T` and holds exact FastLanes packed words.
        let packed_words = unsafe {
            std::slice::from_raw_parts(
                block_bytes.as_ptr().cast::<T>(),
                block_bytes.len() / size_of::<T>(),
            )
        };

        // Zero-materialization in-register fast path for full all-valid blocks!
        if bits.is_none() && start_in_block == 0 && end_in_block == FL_CHUNK_SIZE {
            let fast_sum = match size_of::<T>() {
                1 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u8>(), packed_words.len()) };
                    dispatch_sum_fl_block_u8(bw, s)
                }
                2 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u16>(), packed_words.len()) };
                    dispatch_sum_fl_block_u16(bw, s)
                }
                4 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u32>(), packed_words.len()) };
                    dispatch_sum_fl_block_u32(bw, s)
                }
                8 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u64>(), packed_words.len()) };
                    dispatch_sum_fl_block_u64(bw, s)
                }
                _ => None,
            };
            if let Some(block_sum) = fast_sum {
                match acc.checked_add(block_sum) {
                    Some(s) => acc = s,
                    None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                }
                out_idx += count;
                continue;
            }
        }

        // SAFETY: `unchecked_unpack_uninit` initializes all 1,024 elements of `scratch`.
        let unpacked: &[T] = unsafe {
            BitPacking::unchecked_unpack_uninit(bw, packed_words, &mut scratch);
            std::slice::from_raw_parts(scratch.as_ptr().cast::<T>(), FL_CHUNK_SIZE)
        };

        if let Some(bb) = bits {
            for &v in &unpacked[start_in_block..end_in_block] {
                if bb.value(out_idx) {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                    }
                }
                out_idx += 1;
            }
        } else if bw <= 52 {
            // For bw <= 52, 1,024 elements cannot overflow u64; auto-vectorizable SIMD reduction.
            let mut block_sum: u64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                block_sum = block_sum.wrapping_add(v.into());
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
            }
            out_idx += count;
        } else {
            let mut block_sum: u64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                match block_sum.checked_add(v.into()) {
                    Some(s) => block_sum = s,
                    None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                }
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
            }
            out_idx += count;
        }
    }

    Scalar::primitive(acc, Nullability::Nullable)
}

fn sum_blocked_signed<S, U>(
    array: ArrayView<'_, BitPacked>,
    offsets: &[usize],
    validity: &Mask,
) -> Scalar
where
    U: BitPacking + Copy,
    S: Copy + Into<i64>,
{
    let packed_bytes = array.packed().as_host().as_slice();
    let offset = usize::from(array.offset());
    let len = array.len();
    let num_blocks = offsets.len().saturating_sub(1);
    let mut scratch = [const { MaybeUninit::<U>::uninit() }; FL_CHUNK_SIZE];
    let mut acc: i64 = 0;
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    for b in 0..num_blocks {
        let start_in_block = if b == 0 { offset } else { 0 };
        let remaining = len - out_idx;
        if remaining == 0 {
            break;
        }
        let end_in_block = (start_in_block + remaining).min(FL_CHUNK_SIZE);
        let count = end_in_block - start_in_block;

        let byte_start = offsets[b];
        let byte_end = offsets[b + 1];
        let bw = (byte_end - byte_start) / 128;
        if bw == 0 {
            out_idx += count;
            continue;
        }

        let block_bytes = &packed_bytes[byte_start..byte_end];
        let packed_words = unsafe {
            std::slice::from_raw_parts(
                block_bytes.as_ptr().cast::<U>(),
                block_bytes.len() / size_of::<U>(),
            )
        };

        // Zero-materialization in-register fast path for full all-valid non-negative signed blocks!
        if bits.is_none()
            && start_in_block == 0
            && end_in_block == FL_CHUNK_SIZE
            && bw < size_of::<U>() * 8
        {
            let fast_sum = match size_of::<U>() {
                1 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u8>(), packed_words.len()) };
                    dispatch_sum_fl_block_u8(bw, s)
                }
                2 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u16>(), packed_words.len()) };
                    dispatch_sum_fl_block_u16(bw, s)
                }
                4 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u32>(), packed_words.len()) };
                    dispatch_sum_fl_block_u32(bw, s)
                }
                8 => {
                    let s = unsafe { std::slice::from_raw_parts(packed_words.as_ptr().cast::<u64>(), packed_words.len()) };
                    dispatch_sum_fl_block_u64(bw, s)
                }
                _ => None,
            };
            if let Some(block_sum) = fast_sum {
                match acc.checked_add(block_sum as i64) {
                    Some(s) => acc = s,
                    None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }
                out_idx += count;
                continue;
            }
        }

        let unpacked: &[S] = unsafe {
            BitPacking::unchecked_unpack_uninit(bw, packed_words, &mut scratch);
            std::slice::from_raw_parts(scratch.as_ptr().cast::<S>(), FL_CHUNK_SIZE)
        };

        if let Some(bb) = bits {
            for &v in &unpacked[start_in_block..end_in_block] {
                if bb.value(out_idx) {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                    }
                }
                out_idx += 1;
            }
        } else if bw <= 52 {
            // For bw <= 52, 1,024 elements cannot overflow i64; auto-vectorizable SIMD reduction.
            let mut block_sum: i64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                block_sum = block_sum.wrapping_add(v.into());
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
            }
            out_idx += count;
        } else {
            for &v in &unpacked[start_in_block..end_in_block] {
                match acc.checked_add(v.into()) {
                    Some(s) => acc = s,
                    None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }
            }
            out_idx += count;
        }
    }

    Scalar::primitive(acc, Nullability::Nullable)
}

fn apply_chunk_patches<T: Copy>(
    chunk: &mut [T],
    range_start: usize,
    indices: &[usize],
    values: &[T],
    cursor: &mut usize,
) {
    let range_end = range_start + chunk.len();
    while *cursor < indices.len() && indices[*cursor] < range_start {
        *cursor += 1;
    }
    while *cursor < indices.len() && indices[*cursor] < range_end {
        chunk[indices[*cursor] - range_start] = values[*cursor];
        *cursor += 1;
    }
}

fn load_patches_typed<T: vortex_array::dtype::NativePType>(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(Vec<usize>, PrimitiveArray)>> {
    let Some(p) = array.patches() else {
        return Ok(None);
    };
    let p_offset = p.offset();
    let indices_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let indices: Vec<usize> = match_each_unsigned_integer_ptype!(indices_prim.ptype(), |I| {
        indices_prim
            .as_slice::<I>()
            .iter()
            .map(|&v| AsPrimitive::<usize>::as_(v) - p_offset)
            .collect()
    });
    let values = p.values().clone().execute::<PrimitiveArray>(ctx)?;
    Ok(Some((indices, values)))
}

fn sum_unsigned<T>(
    array: ArrayView<'_, BitPacked>,
    validity: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Into<u64>,
{
    let patches = load_patches_typed::<T>(array, ctx)?;
    let mut patch_cursor = 0usize;
    let bw = match array.bit_widths() {
        BitWidthsView::Global(w) => usize::from(w),
        BitWidthsView::Blocked(_) => 64,
    };
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut acc: u64 = 0;
    let mut cur_idx = 0usize;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                    }
                }
                cur_idx += header.len();
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut had_patch = false;
                if let Some((ref idxs, ref vals)) = patches {
                    let before = patch_cursor;
                    apply_chunk_patches(chunk, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                    had_patch = patch_cursor != before;
                }
                if !had_patch && bw <= 52 {
                    let mut chunk_acc: u64 = 0;
                    for &v in chunk.iter() {
                        chunk_acc = chunk_acc.wrapping_add(v.into());
                    }
                    match acc.checked_add(chunk_acc) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                    }
                } else {
                    for &v in chunk.iter() {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                        }
                    }
                }
                cur_idx += chunk.len();
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                    }
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals_mask) => {
            let bits = vals_mask.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(chunk, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(Scalar::primitive(acc, Nullability::Nullable))
}

fn sum_signed<T>(
    array: ArrayView<'_, BitPacked>,
    validity: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Into<i64>,
{
    let patches = load_patches_typed::<T>(array, ctx)?;
    let mut patch_cursor = 0usize;
    let bw = match array.bit_widths() {
        BitWidthsView::Global(w) => usize::from(w),
        BitWidthsView::Blocked(_) => 64,
    };
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut acc: i64 = 0;
    let mut cur_idx = 0usize;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                    }
                }
                cur_idx += header.len();
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut had_patch = false;
                if let Some((ref idxs, ref vals)) = patches {
                    let before = patch_cursor;
                    apply_chunk_patches(chunk, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                    had_patch = patch_cursor != before;
                }
                if !had_patch && bw <= 52 {
                    let mut chunk_acc: i64 = 0;
                    for &v in chunk.iter() {
                        chunk_acc = chunk_acc.wrapping_add(v.into());
                    }
                    match acc.checked_add(chunk_acc) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                    }
                } else {
                    for &v in chunk.iter() {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                        }
                    }
                }
                cur_idx += chunk.len();
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                    }
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals_mask) => {
            let bits = vals_mask.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(chunk, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable))),
                        }
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(Scalar::primitive(acc, Nullability::Nullable))
}

fn max_int<T>(array: ArrayView<'_, BitPacked>, validity: &Mask) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Ord + Into<Scalar>,
{
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut best: Option<T> = None;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    best = Some(match best {
                        Some(b) => b.max(v),
                        None => v,
                    });
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut local = chunk[0];
                for &v in &chunk[1..] {
                    if v > local {
                        local = v;
                    }
                }
                best = Some(match best {
                    Some(b) => b.max(local),
                    None => local,
                });
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    best = Some(match best {
                        Some(b) => b.max(v),
                        None => v,
                    });
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            let bits = vals.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(match best {
        Some(v) => v.into().into_nullable(),
        None => Scalar::null(array.dtype().as_nullable()),
    })
}

fn min_int<T>(array: ArrayView<'_, BitPacked>, validity: &Mask) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Ord + Into<Scalar>,
{
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut best: Option<T> = None;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    best = Some(match best {
                        Some(b) => b.min(v),
                        None => v,
                    });
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut local = chunk[0];
                for &v in &chunk[1..] {
                    if v < local {
                        local = v;
                    }
                }
                best = Some(match best {
                    Some(b) => b.min(local),
                    None => local,
                });
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    best = Some(match best {
                        Some(b) => b.min(v),
                        None => v,
                    });
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            let bits = vals.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(match best {
        Some(v) => v.into().into_nullable(),
        None => Scalar::null(array.dtype().as_nullable()),
    })
}

#[cfg(test)]
mod tests {
    use vortex_aggregates::sum::sum;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::BitPacked;

    #[test]
    fn test_bitpacked_sum_kernels() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_aggregates::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        for bw in [0u8, 1, 3, 7, 13, 16, 25, 31] {
            let mask: u64 = if bw == 0 { 0 } else { (1u64 << bw) - 1 };
            let vals: Vec<u64> = (0..2500u64)
                .map(|i| (i.wrapping_mul(2654435761) ^ (i >> 3)) & mask)
                .collect();
            let expected: u64 = vals.iter().sum();
            let prim = PrimitiveArray::new(Buffer::from(vals), Validity::NonNullable);
            let bp = BitPacked::encode(&prim.into_array(), bw, &mut ctx)?.into_array();
            let got = sum(&bp, &mut ctx)?.as_primitive().as_::<u64>().unwrap();
            assert_eq!(got, expected, "u64 bw={bw}");

            // Sliced sub-range crossing chunk boundaries
            let sliced = bp.slice(137..1900)?;
            let got_slice = sum(&sliced, &mut ctx)?.as_primitive().as_::<u64>().unwrap();
            let exp_slice = sum(&sliced.execute::<PrimitiveArray>(&mut ctx)?.into_array(), &mut ctx)?
                .as_primitive()
                .as_::<u64>()
                .unwrap();
            assert_eq!(got_slice, exp_slice, "u64 slice bw={bw}");
        }

        Ok(())
    }
}
