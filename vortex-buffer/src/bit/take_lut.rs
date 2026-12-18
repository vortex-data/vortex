// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Take bits from small bitmaps with byte table lookups instead of gathers.
//!
//! A u8 index addresses at most 256 bits, which fit in a table of 32 bytes. A bitmap of at most
//! 4096 bits fits in eight tables of 64 bytes, and a lookup of 128 bytes from two of them is one
//! VPERMI2B with AVX-512 VBMI, or a TBL and a TBX on NEON. Four of these lookups and three selects
//! find the byte of 64 u16 indices.

use std::slice::from_raw_parts;

use fearless_simd::Simd;
use fearless_simd::prelude::*;
use fearless_simd::u8x16;
#[cfg(target_arch = "x86_64")]
use fearless_simd::u8x32;
use fearless_simd::u8x64;
use fearless_simd::u16x32;
use fearless_simd_macros::simd;
use num_traits::AsPrimitive;

use super::collect_words;
use super::padded_table;
use crate::BitBuffer;
use crate::BitBufferView;
use crate::byte_table::block_tables;
use crate::byte_table::dispatch_byte_lookup;
use crate::byte_table::lookup_32;
use crate::simd_level;

/// The byte `i` holds `1 << (i % 8)`, the mask of bit `i % 8` in a byte.
const BIT_MASKS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Takes the bits at `indices` with a table lookup, or returns `None` if the CPU or the index type
/// has no table kernel.
///
/// The caller must make sure that every index is less than `bits.len()`.
pub(super) fn take<I: AsPrimitive<usize>>(
    bits: BitBufferView<'_>,
    indices: &[I],
) -> Option<BitBuffer> {
    if size_of::<I>() == size_of::<u8>() {
        // A u8 index addresses at most 256 bits.
        let table = padded_table::<32>(bits.slice(..bits.len().min(256)));

        // SAFETY: I has the size of a u8 and the caller checked that the indices are not negative.
        let indices = unsafe { from_raw_parts(indices.as_ptr().cast::<u8>(), indices.len()) };

        return dispatch_byte_lookup!(simd => take_u8(simd, &table, indices));
    }

    if size_of::<I>() == size_of::<u16>() && bits.len() <= 4096 {
        let table = padded_table::<512>(bits);

        // SAFETY: I has the size of a u16 and the caller checked that the indices are not
        // negative.
        let indices = unsafe { from_raw_parts(indices.as_ptr().cast::<u16>(), indices.len()) };

        return take_u16_dispatch(&table, indices);
    }

    None
}

/// Runs the u16 kernel where a lookup of 128 bytes is fast: with AVX-512 VBMI, and with NEON
/// except on Neoverse V1. Without VBMI, the AVX2 gather is faster.
fn take_u16_dispatch(table: &[u8; 512], indices: &[u16]) -> Option<BitBuffer> {
    let level = simd_level();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(simd) = level.as_avx512() {
        return Some(take_u16(simd, table, indices));
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon()
        && fast_table_lookups()
    {
        return Some(take_u16(simd, table, indices));
    }

    let _ = (level, table, indices);
    None
}

/// TBX is slow on Neoverse V1 (Graviton3), the only common core with SVE but not SVE2.
#[cfg(target_arch = "aarch64")]
fn fast_table_lookups() -> bool {
    !std::arch::is_aarch64_feature_detected!("sve")
        || std::arch::is_aarch64_feature_detected!("sve2")
}

/// Returns the bit of each byte in `bytes` that the low 3 bits of `bit_index` select, as a word.
#[inline]
fn select_bits<S: Simd>(simd: S, bytes: u8x64<S>, bit_index: u8x64<S>) -> u64 {
    let bit_masks = u8x64::block_splat(u8x16::from_slice(simd, &BIT_MASKS));
    let mask = bit_masks.swizzle_dyn_within_blocks(bit_index & u8x64::splat(simd, 0x07));
    (bytes & mask).simd_eq(mask).to_bitmask()
}

fn take_u8<S: Simd>(simd: S, table: &[u8; 32], indices: &[u8]) -> BitBuffer {
    collect_words(indices, |chunks, words| {
        take_u8_words(simd, table, chunks, words)
    })
}

/// Writes the bits of each chunk of 64 indices to a word. The loop has no closure, so all of it
/// runs with the target features of `S`.
#[simd]
fn take_u8_words<S: Simd>(simd: S, table: &[u8; 32], chunks: &[[u8; 64]], words: &mut [u64]) {
    // VBMI can select all 64 bytes with a single permutation. Shifting a u8 index
    // right by three limits the lookup to the low 32 bytes of the register.
    #[cfg(target_arch = "x86_64")]
    if simd.level().as_avx512().is_some() {
        let half = u8x32::from_slice(simd, table);
        let wide = simd.combine_u8x32(half, half);
        for (word, chunk) in words.iter_mut().zip(chunks) {
            let indices = u8x64::from_slice(simd, chunk);
            let bytes = wide.swizzle_dyn(indices >> 3);
            *word = select_bits(simd, bytes, indices);
        }
        return;
    }

    let (low, high) = block_tables(simd, table);

    for (word, chunk) in words.iter_mut().zip(chunks) {
        let indices = u8x64::from_slice(simd, chunk);
        let bytes = lookup_32(simd, low, high, indices >> 3);
        *word = select_bits(simd, bytes, indices);
    }
}

fn take_u16<S: Simd>(simd: S, table: &[u8; 512], indices: &[u16]) -> BitBuffer {
    collect_words(indices, |chunks, words| {
        take_u16_words(simd, table, chunks, words)
    })
}

/// Writes the bits of each chunk of 64 indices to a word. The loop has no closure, so all of it
/// runs with the target features of `S`.
#[simd]
fn take_u16_words<S: Simd>(simd: S, table: &[u8; 512], chunks: &[[u16; 64]], words: &mut [u64]) {
    let (tables, _) = table.as_chunks::<64>();
    let load = |i: usize| u8x64::from_slice(simd, &tables[i]);
    let tables = [
        load(0),
        load(1),
        load(2),
        load(3),
        load(4),
        load(5),
        load(6),
        load(7),
    ];
    let zero = u8x64::splat(simd, 0);

    for (word, chunk) in words.iter_mut().zip(chunks) {
        let (first, second) = chunk.split_at(32);
        let first = u16x32::from_slice(simd, first);
        let second = u16x32::from_slice(simd, second);

        // The byte index has 9 bits. Its low 7 bits select a byte from a pair of tables, and its
        // top two bits select the pair.
        let byte_index = simd.narrow_u16x32(first >> 3, second >> 3);
        let pair_index = byte_index & u8x64::splat(simd, 0x7F);
        let bit_7 = byte_index.simd_ge(u8x64::splat(simd, 0x80));
        let bit_8 = simd.narrow_u16x32(first >> 11, second >> 11).simd_gt(zero);

        let pair_0 = tables[0].concat_swizzle_dyn(tables[1], pair_index);
        let pair_1 = tables[2].concat_swizzle_dyn(tables[3], pair_index);
        let pair_2 = tables[4].concat_swizzle_dyn(tables[5], pair_index);
        let pair_3 = tables[6].concat_swizzle_dyn(tables[7], pair_index);
        let low_half = bit_7.select(pair_1, pair_0);
        let high_half = bit_7.select(pair_3, pair_2);
        let bytes = bit_8.select(high_half, low_half);

        *word = select_bits(simd, bytes, simd.narrow_u16x32(first, second));
    }
}
