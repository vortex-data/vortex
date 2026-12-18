// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Kernels that collect bits into a [`BitBuffer`].

use fearless_simd::Level;
use fearless_simd::prelude::*;
use fearless_simd::u8x64;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;

use crate::lane_kernels::IndexedSourceExt;
use crate::lane_kernels::LaneZip;

/// Pack up to 64 predicate results in lane order, starting at the low bit.
///
/// Collecting bytes separates the per-lane work from the reduction. The build's
/// baseline SIMD level keeps the predicate inline without runtime dispatch per word.
#[inline]
pub(super) fn pack_lanes(count: usize, mut predicate: impl FnMut(usize) -> bool) -> u64 {
    if count != 64 {
        return vortex_buffer::collect_bool_word_scalar(count, predicate);
    }
    let flags: [u8; 64] = std::array::from_fn(|i| u8::from(predicate(i)));
    fearless_simd::dispatch!(Level::baseline(), simd => {
        u8x64::from_slice(simd, &flags).simd_ne(0).to_bitmask()
    })
}

/// Freeze `len` bits packed into `words` (LSB-first, 64 lanes per word) into a [`BitBuffer`].
pub fn bit_buffer_from_words(words: BufferMut<u64>, len: usize) -> BitBuffer {
    debug_assert!(words.len() * 64 >= len);

    let mut bytes = words.into_byte_buffer();
    bytes.truncate(len.div_ceil(8));
    BitBuffer::new(bytes.freeze(), len)
}

/// Build a bitmap filled with `fill`, with the opposite bit at each supplied index.
///
/// # Panics
///
/// Panics if an index is outside `0..len`.
pub fn collect_sparse_bits(
    len: usize,
    fill: bool,
    exceptions: impl IntoIterator<Item = usize>,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let byte_len = len.div_ceil(8);
    let mut bytes = BufferMut::full_in(if fill { u8::MAX } else { 0 }, byte_len, allocator.clone());
    let dst = &mut bytes.as_mut_slice()[..byte_len];
    if fill {
        for index in exceptions {
            assert!(index < len, "bit index {index} exceeds length {len}");
            dst[index / 8] &= !(1 << (index % 8));
        }
        if !len.is_multiple_of(8) {
            dst[len / 8] &= (1 << (len % 8)) - 1;
        }
    } else {
        for index in exceptions {
            assert!(index < len, "bit index {index} exceeds length {len}");
            dst[index / 8] |= 1 << (index % 8);
        }
    }
    BitBuffer::new(bytes.freeze(), len)
}

/// Bit-pack the predicate `f(values[i])` over a slice into a [`BitBuffer`].
pub fn collect_bits<T: Copy>(
    values: &[T],
    f: impl Fn(T) -> bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let len = values.len();
    let mut words = BufferMut::<u64>::zeroed_in(len.div_ceil(64), allocator.clone());
    values.map_bits_into(words.as_mut_slice(), f);
    bit_buffer_from_words(words, len)
}

/// Bit-pack the predicate `f(lhs[i], rhs[i])` over two equal-length slices into a [`BitBuffer`].
pub fn collect_zip_bits<T: Copy>(
    lhs: &[T],
    rhs: &[T],
    f: impl Fn(T, T) -> bool,
    allocator: &BufferAllocatorRef,
) -> BitBuffer {
    let len = lhs.len();
    let mut words = BufferMut::<u64>::zeroed_in(len.div_ceil(64), allocator.clone());
    LaneZip::new(lhs, rhs).map_bits_into(words.as_mut_slice(), |(a, b)| f(a, b));
    bit_buffer_from_words(words, len)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_buffer::BufferAllocatorRef;

    use super::collect_sparse_bits;

    #[rstest]
    fn sparse_exceptions_cross_words(#[values(false, true)] fill: bool) {
        let allocator = BufferAllocatorRef::statically_allocated();
        let bits = collect_sparse_bits(67, fill, [66, 0, 64, 0], &allocator);
        assert!(
            bits.iter()
                .eq((0..67).map(|i| fill ^ matches!(i, 0 | 64 | 66)))
        );
    }
}
