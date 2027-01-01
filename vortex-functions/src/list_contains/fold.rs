// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Word-level bit-range checks and constant-stride folding for list membership predicates.

use vortex_array::dtype::IntegerPType;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferView;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;

/// Returns whether any bit in the logical range `[start, end)` is set.
///
/// `bytes` and `bit_offset` (`< 8`) are the backing storage and bit offset of a [`BitBufferView`].
/// Caller must ensure `start <= end` and `(bit_offset + end).div_ceil(8) <= bytes.len()`.
#[inline]
pub(super) fn any_bit_set(bytes: &[u8], bit_offset: usize, start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }

    let abs_start = bit_offset + start;
    let abs_end = bit_offset + end;
    let len = abs_end - abs_start;
    let first_byte = abs_start / 8;
    let start_bit = abs_start & 7;
    let span = start_bit + len;

    // Fast path: the entire bit range fits in a single unaligned 64-bit load.
    if span <= 64
        && let Some(slice) = bytes.get(first_byte..first_byte + 8)
        && let Ok(chunk) = <[u8; 8]>::try_from(slice)
    {
        let word = u64::from_le_bytes(chunk);
        let mask = (u64::MAX << start_bit) & (u64::MAX >> (64 - span));
        return (word & mask) != 0;
    }

    let last_byte = (abs_end - 1) / 8;
    if first_byte == last_byte {
        let end_bit = ((abs_end - 1) & 7) + 1;
        let mask = (u8::MAX << start_bit) & (u8::MAX >> (8 - end_bit));
        return (bytes[first_byte] & mask) != 0;
    }

    let mut cur = first_byte;
    if start_bit != 0 {
        if (bytes[cur] & (u8::MAX << start_bit)) != 0 {
            return true;
        }
        cur += 1;
    }

    let full_end = abs_end / 8;
    if cur < full_end {
        let (chunks, rem) = bytes[cur..full_end].as_chunks::<8>();
        for chunk in chunks {
            if u64::from_le_bytes(*chunk) != 0 {
                return true;
            }
        }
        for &byte in rem {
            if byte != 0 {
                return true;
            }
        }
    }

    let tail_bits = abs_end & 7;
    if tail_bits != 0 {
        let mask = (1u8 << tail_bits) - 1;
        if (bytes[full_end] & mask) != 0 {
            return true;
        }
    }

    false
}

/// Folds `list_len` contiguous slices of constant `stride` bits from `matches` using logical OR.
pub(super) fn fold_constant_stride(
    matches: &BitBuffer,
    list_len: usize,
    stride: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    if list_len == 0 {
        return BitBuffer::empty();
    }

    match stride {
        0 => BitBuffer::new_unset_in(list_len, allocator),
        1 => matches.slice(0..list_len),
        2 => fold_stride_2(
            matches.as_view().slice(0..list_len * 2),
            list_len,
            allocator,
        ),
        4 => fold_stride_4(
            matches.as_view().slice(0..list_len * 4),
            list_len,
            allocator,
        ),
        8 => fold_stride_8(
            matches.as_view().slice(0..list_len * 8),
            list_len,
            allocator,
        ),
        _ => {
            let bits = matches.as_view();
            let bytes = bits.inner();
            let bit_offset = bits.offset();
            BitBuffer::collect_bool_in(
                list_len,
                |idx| {
                    let start = idx * stride;
                    any_bit_set(bytes, bit_offset, start, start + stride)
                },
                allocator,
            )
        }
    }
}

/// Folds 32 adjacent 2-bit groups in `word` into 32 output bits.
#[inline]
#[expect(clippy::cast_possible_truncation)]
pub(super) fn fold_u64_stride_2(word: u64) -> u32 {
    let mut folded = (word | (word >> 1)) & 0x5555_5555_5555_5555;
    folded = (folded | (folded >> 1)) & 0x3333_3333_3333_3333;
    folded = (folded | (folded >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    folded = (folded | (folded >> 4)) & 0x00FF_00FF_00FF_00FF;
    folded = (folded | (folded >> 8)) & 0x0000_FFFF_0000_FFFF;
    folded = (folded | (folded >> 16)) & 0x0000_0000_FFFF_FFFF;
    folded as u32
}

/// Folds 16 adjacent 4-bit nibbles in `word` into 16 output bits.
#[inline]
#[expect(clippy::cast_possible_truncation)]
pub(super) fn fold_u64_stride_4(word: u64) -> u16 {
    let mut folded = word | (word >> 1);
    folded = (folded | (folded >> 2)) & 0x1111_1111_1111_1111;
    folded = (folded | (folded >> 3)) & 0x0303_0303_0303_0303;
    folded = (folded | (folded >> 6)) & 0x000F_000F_000F_000F;
    folded = (folded | (folded >> 12)) & 0x0000_00FF_0000_00FF;
    folded = (folded | (folded >> 24)) & 0x0000_0000_0000_FFFF;
    folded as u16
}

/// Folds 8 adjacent bytes in `word` into 8 output bits.
#[inline]
pub(super) fn fold_u64_stride_8(word: u64) -> u8 {
    let mut folded = word | (word >> 1);
    folded |= folded >> 2;
    folded = (folded | (folded >> 4)) & 0x0101_0101_0101_0101;
    // Bit `8 * i` moves to bit `56 + i` without carries from lower positions.
    (folded.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

fn fold_stride_2(
    bits: BitBufferView<'_>,
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    let num_words = list_len.div_ceil(32);
    let mut words = BufferMut::<u32>::with_capacity_in(num_words, allocator);
    for word in bits.chunks().iter_padded().take(num_words) {
        words.push(fold_u64_stride_2(word).to_le());
    }
    let mut bytes = words.into_byte_buffer();
    bytes.truncate(list_len.div_ceil(8));
    BitBuffer::new(bytes.freeze(), list_len)
}

fn fold_stride_4(
    bits: BitBufferView<'_>,
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    let num_words = list_len.div_ceil(16);
    let mut words = BufferMut::<u16>::with_capacity_in(num_words, allocator);
    for word in bits.chunks().iter_padded().take(num_words) {
        words.push(fold_u64_stride_4(word).to_le());
    }
    let mut bytes = words.into_byte_buffer();
    bytes.truncate(list_len.div_ceil(8));
    BitBuffer::new(bytes.freeze(), list_len)
}

fn fold_stride_8(
    bits: BitBufferView<'_>,
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    let num_bytes = list_len.div_ceil(8);
    let mut bytes = BufferMut::<u8>::with_capacity_in(num_bytes, allocator);
    for word in bits.chunks().iter_padded().take(num_bytes) {
        bytes.push(fold_u64_stride_8(word));
    }
    BitBuffer::new(bytes.freeze(), list_len)
}

/// Folds `bits` over consecutive ranges `[offsets[i] - first_offset, offsets[i + 1] - first_offset)`.
pub(super) fn fold_primitive_offsets<O: IntegerPType>(
    bits: BitBufferView<'_>,
    offsets: &[O],
    first_offset: usize,
    list_len: usize,
    allocator: BufferAllocatorRef,
) -> BitBuffer {
    let bytes = bits.inner();
    let bit_offset = bits.offset();
    BitBuffer::collect_bool_in(
        list_len,
        |idx| {
            let start = offsets[idx].as_() - first_offset;
            let end = offsets[idx + 1].as_() - first_offset;
            any_bit_set(bytes, bit_offset, start, end)
        },
        allocator,
    )
}
