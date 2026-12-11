// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Encode and decode kernels for [`StridedXor`](crate::StridedXor).

use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::StridedXor;
use crate::StridedXorArray;
use crate::delta::codec::block_len_opt;

/// Encodes a [`BoolArray`] using strided vertical XOR.
///
/// For each bit `i`:
/// - On the first row of a reset block (`block_pos < stride`), `xor[i] = bit[i]`.
/// - On subsequent rows (`block_pos >= stride`), `xor[i] = bit[i] ^ bit[i - stride]`.
///
/// Null positions carry forward the previous bit at `i - stride` (or `false` on row 0) so that
/// nulls emit `false` (zero) flips.
///
/// `reset_rows == 0` disables periodic resets (only row 0 of the array is a seed row).
///
/// # Errors
///
/// Returns an error if `stride == 0` or if `reset_rows * stride` overflows `usize`.
pub fn strided_xor_encode(
    array: &BoolArray,
    stride: usize,
    reset_rows: u32,
    ctx: &mut ExecutionCtx,
) -> VortexResult<StridedXorArray> {
    vortex_ensure!(stride >= 1, "StridedXor stride must be >= 1");

    let block_len = block_len_opt(stride, reset_rows)?;
    let validity = array.validity()?;
    let mask = validity.execute_mask(array.len(), ctx)?;
    let bits = array.to_bit_buffer();

    let xors_bits = match &mask {
        Mask::AllTrue(_) => encode_bits_dense(&bits, stride, block_len),
        Mask::AllFalse(_) => BitBuffer::new_unset(bits.len()),
        Mask::Values(valid) => encode_bits_nullable(&bits, valid.bit_buffer(), stride, block_len),
    };

    let xors = BoolArray::new(xors_bits, Validity::NonNullable).into_array();
    StridedXor::try_new(xors, stride, reset_rows, 0, array.len(), validity)
}

/// Decodes a strided XOR boolean array back into a canonical [`BoolArray`].
///
/// # Errors
///
/// Returns an error if `stride == 0` or if `offset + len > xors.len()`.
pub fn strided_xor_decode(
    xors: &BoolArray,
    stride: usize,
    reset_rows: u32,
    offset: usize,
    len: usize,
    validity: Validity,
) -> VortexResult<BoolArray> {
    vortex_ensure!(stride >= 1, "StridedXor stride must be >= 1");
    let end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_err!("StridedXor offset + len overflow"))?;
    vortex_ensure!(
        end <= xors.len(),
        "StridedXor offset + len ({end}) exceeds xors length ({})",
        xors.len()
    );

    let block_len = block_len_opt(stride, reset_rows)?;
    let bits = xors.to_bit_buffer();
    let decoded = decode_bits(&bits, stride, block_len, offset, len);
    Ok(BoolArray::new(decoded, validity))
}

/// Copies a [`BitBuffer`] slice into little-endian `u64` words with trailing bits masked to 0.
fn bit_buffer_to_words(bits: &BitBuffer) -> Vec<u64> {
    let len = bits.len();
    if len == 0 {
        return Vec::new();
    }
    let chunks = bits.chunks();
    let mut words = Vec::with_capacity(len.div_ceil(64));
    words.extend(chunks.iter());
    if chunks.remainder_len() > 0 {
        let rem_mask = (1u64 << chunks.remainder_len()) - 1;
        words.push(chunks.remainder_bits() & rem_mask);
    }
    words
}

/// Converts little-endian `u64` words into a [`BitBuffer`] of length `len`.
fn words_to_bit_buffer(mut words: Vec<u64>, len: usize) -> BitBuffer {
    if len == 0 {
        return BitBuffer::empty();
    }
    let rem = len % 64;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1u64 << rem) - 1;
    }
    #[cfg(target_endian = "big")]
    for w in &mut words {
        *w = w.to_le();
    }
    let bytes = Buffer::from(words).into_byte_buffer();
    BitBuffer::new(bytes, len)
}

#[inline]
fn get_bit(words: &[u64], idx: usize) -> bool {
    ((words[idx / 64] >> (idx % 64)) & 1) != 0
}

#[inline]
fn set_bit(words: &mut [u64], idx: usize, val: bool) {
    let mask = 1u64 << (idx % 64);
    if val {
        words[idx / 64] |= mask;
    } else {
        words[idx / 64] &= !mask;
    }
}

/// Reads 64 bits starting at `bit_pos` from `words`. Caller guarantees `bit_pos + 64 <= words.len() * 64`.
#[inline]
fn read_unaligned_u64(words: &[u64], bit_pos: usize) -> u64 {
    let w = bit_pos / 64;
    let sh = bit_pos % 64;
    if sh == 0 {
        words[w]
    } else {
        (words[w] >> sh) | (words[w + 1] << (64 - sh))
    }
}

fn encode_bits_dense(bits: &BitBuffer, stride: usize, block_len: Option<usize>) -> BitBuffer {
    let len = bits.len();
    if len == 0 {
        return BitBuffer::empty();
    }

    // Fast path: single block (no periodic reset) with word-level XOR when `stride >= 64`.
    if block_len.is_none() && stride >= 64 {
        let src = bit_buffer_to_words(bits);
        let mut out = src.clone();
        encode_block_words_ge64(&src, &mut out, len, stride);
        return words_to_bit_buffer(out, len);
    }

    let step = block_len.unwrap_or(len).max(1);
    let mut out = vec![0u64; len.div_ceil(64)];
    let mut block_start = 0;
    while block_start < len {
        let block_end = (block_start + step).min(len);
        let seed_end = (block_start + stride).min(block_end);
        for i in block_start..seed_end {
            if bits.value(i) {
                set_bit(&mut out, i, true);
            }
        }
        for i in seed_end..block_end {
            if bits.value(i) ^ bits.value(i - stride) {
                set_bit(&mut out, i, true);
            }
        }
        block_start = block_end;
    }
    words_to_bit_buffer(out, len)
}

fn encode_block_words_ge64(src: &[u64], out: &mut [u64], len: usize, stride: usize) {
    debug_assert!(stride >= 64);
    if len <= stride {
        return;
    }

    let first_full_word = stride.div_ceil(64);
    let partial_end = (first_full_word * 64).min(len);
    for bit in stride..partial_end {
        let prev = get_bit(src, bit - stride);
        if prev {
            out[bit / 64] ^= 1u64 << (bit % 64);
        }
    }

    let num_words = len.div_ceil(64);
    for w in first_full_word..num_words {
        let prev_word = read_unaligned_u64(src, w * 64 - stride);
        out[w] = src[w] ^ prev_word;
    }
}

fn encode_bits_nullable(
    bits: &BitBuffer,
    valid: &BitBuffer,
    stride: usize,
    block_len: Option<usize>,
) -> BitBuffer {
    let len = bits.len();
    if len == 0 {
        return BitBuffer::empty();
    }

    let mut filled = vec![0u64; len.div_ceil(64)];
    let mut out = vec![0u64; len.div_ceil(64)];
    let step = block_len.unwrap_or(len).max(1);
    let mut block_start = 0;
    while block_start < len {
        let block_end = (block_start + step).min(len);
        let seed_end = (block_start + stride).min(block_end);
        for i in block_start..seed_end {
            let v = valid.value(i) && bits.value(i);
            if v {
                set_bit(&mut filled, i, true);
                set_bit(&mut out, i, true);
            }
        }
        for i in seed_end..block_end {
            let prev = get_bit(&filled, i - stride);
            if valid.value(i) {
                let v = bits.value(i);
                set_bit(&mut filled, i, v);
                if v ^ prev {
                    set_bit(&mut out, i, true);
                }
            } else {
                set_bit(&mut filled, i, prev);
            }
        }
        block_start = block_end;
    }
    words_to_bit_buffer(out, len)
}

fn decode_bits(
    xors: &BitBuffer,
    stride: usize,
    block_len: Option<usize>,
    offset: usize,
    len: usize,
) -> BitBuffer {
    if len == 0 {
        return BitBuffer::empty();
    }

    let end = offset + len;
    let decode_start = match block_len {
        Some(block) => (offset / block) * block,
        None => 0,
    };
    let decode_len = end - decode_start;
    let sub = xors.slice(decode_start..end);

    let mut words = bit_buffer_to_words(&sub);
    match block_len {
        None => decode_block_in_place(&mut words, decode_len, stride),
        Some(block) => {
            if block % 64 == 0 && stride >= 64 {
                let block_words = block / 64;
                let mut bit_start = 0;
                let mut word_start = 0;
                while bit_start < decode_len {
                    let cur_bits = (decode_len - bit_start).min(block);
                    let cur_words = cur_bits.div_ceil(64);
                    decode_block_in_place(
                        &mut words[word_start..word_start + cur_words],
                        cur_bits,
                        stride,
                    );
                    bit_start += block;
                    word_start += block_words;
                }
            } else {
                // Arbitrary non-word-aligned block boundary: decode bit-by-bit per block.
                let mut block_start = 0;
                while block_start < decode_len {
                    let block_end = (block_start + block).min(decode_len);
                    for i in (block_start + stride)..block_end {
                        if get_bit(&words, i - stride) {
                            words[i / 64] ^= 1u64 << (i % 64);
                        }
                    }
                    block_start = block_end;
                }
            }
        }
    }

    let decoded = words_to_bit_buffer(words, decode_len);
    let rel_offset = offset - decode_start;
    if rel_offset == 0 && decode_len == len {
        decoded
    } else {
        decoded.slice(rel_offset..rel_offset + len)
    }
}

/// Reconstructs a single reset block of `len` bits in place: `bit[i] ^= bit[i - stride]`.
///
/// Uses 64-bit word-level unaligned reads when `stride >= 64` (disjoint from the word being
/// written) and a clean bit-level loop when `stride < 64`.
fn decode_block_in_place(words: &mut [u64], len: usize, stride: usize) {
    if len <= stride {
        return;
    }

    if stride < 64 {
        for i in stride..len {
            if get_bit(words, i - stride) {
                words[i / 64] ^= 1u64 << (i % 64);
            }
        }
        return;
    }

    let first_full_word = stride.div_ceil(64);
    let partial_end = (first_full_word * 64).min(len);
    for bit in stride..partial_end {
        if get_bit(words, bit - stride) {
            words[bit / 64] ^= 1u64 << (bit % 64);
        }
    }

    let num_words = len.div_ceil(64);
    for w in first_full_word..num_words {
        // Because `stride >= 64`, `prev_bit + 63 < w * 64`, so `read_unaligned_u64` only reads
        // words strictly preceding `w`.
        let prev_word = read_unaligned_u64(words, w * 64 - stride);
        words[w] ^= prev_word;
    }
}
