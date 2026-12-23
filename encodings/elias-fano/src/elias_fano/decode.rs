// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::marker::PhantomData;

use num_traits::AsPrimitive;
use vortex_array::ArrayView;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::block::Block;
use vortex_array::block::BlockOp;
use vortex_array::block::Written;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use super::EliasFano;
use super::EliasFanoArray;
use super::EliasFanoArraySlotsExt;
use crate::Unary;

/// Decode every value. `lower` must be primitive, and `upper` must be [`Unary`], whose bits are
/// read directly, or primitive, whose counts are read bucket by bucket.
pub(super) fn elias_fano_decode(array: &EliasFanoArray) -> VortexResult<PrimitiveArray> {
    if let Some(upper) = array.upper().as_opt::<Unary>() {
        return decode_bits(array, &upper.to_bit_buffer());
    }

    let counts = array.upper().as_::<Primitive>();
    let counts = counts.as_slice::<u64>();

    // `validate` cannot see the children's values, so a malformed file is caught here.
    let total: u128 = counts.iter().map(|&count| u128::from(count)).sum();
    vortex_ensure_eq!(total, u128::try_from(array.len())?);

    let lower = array.lower().as_::<Primitive>();
    let lower_bits = usize::from(array.lower_bits);
    match_each_unsigned_integer_ptype!(array.dtype().as_ptype(), |T| {
        elias_fano_decode_typed(counts, lower.as_slice::<T>(), lower_bits)
    })
}

/// Decode every value from the bits of a [`Unary`] upper. The value at `index` is the `index`-th
/// set bit, and the unset bits before it, one closing each earlier bucket, give its bucket.
fn decode_bits(array: &EliasFanoArray, bits: &BitBuffer) -> VortexResult<PrimitiveArray> {
    // Each set bit is one value, so a malformed file with too many or too few is caught here.
    vortex_ensure_eq!(bits.true_count(), array.len());

    let lower = array.lower().as_::<Primitive>();
    let lower_bits = usize::from(array.lower_bits);
    match_each_unsigned_integer_ptype!(array.dtype().as_ptype(), |T| {
        decode_bits_typed(bits, lower.as_slice::<T>(), lower_bits)
    })
}

/// [`elias_fano_decode`] for the values of one unsigned type. The counts must sum to
/// `lows.len()`.
fn elias_fano_decode_typed<T: UnsignedPType>(
    counts: &[u64],
    lows: &[T],
    lower_bits: usize,
) -> VortexResult<PrimitiveArray>
where
    usize: AsPrimitive<T>,
{
    let mut lows = lows.iter();
    let mut values = BufferMut::<T>::with_capacity(lows.len());
    let mut stray = T::zero();

    for (bucket, &count) in counts.iter().enumerate() {
        let high = AsPrimitive::<T>::as_(bucket) << lower_bits;
        for &low in lows.by_ref().take(count.as_()) {
            stray = stray | low;
            values.push(high | low);
        }
    }

    vortex_ensure_eq!(
        stray >> lower_bits,
        T::zero(),
        "EliasFanoArray low bits must fit in lower_bits"
    );

    Ok(PrimitiveArray::new(values, Validity::NonNullable))
}

/// [`decode_bits`] for the values of one unsigned type. `bits` must have one set bit per value in
/// `lows`.
fn decode_bits_typed<T: UnsignedPType>(
    bits: &BitBuffer,
    lows: &[T],
    lower_bits: usize,
) -> VortexResult<PrimitiveArray>
where
    usize: AsPrimitive<T>,
{
    let mut values = BufferMut::<T>::with_capacity(lows.len());
    values.extend_from_slice(lows);
    let mut cursor = UpperCursor::new(bits.clone());
    cursor.merge_block(0, values.as_mut_slice(), lower_bits)?;
    Ok(PrimitiveArray::new(values, Validity::NonNullable))
}

pub(super) fn lower_block_op(
    array: ArrayView<'_, EliasFano>,
) -> VortexResult<Option<Box<dyn BlockOp>>> {
    let Some(unary) = array.upper().as_opt::<Unary>() else {
        return Ok(None);
    };
    let bits = unary.to_bit_buffer();
    vortex_ensure_eq!(bits.true_count(), array.len());
    Ok(Some(match_each_unsigned_integer_ptype!(
        array.dtype().as_ptype(),
        |T| {
            Box::new(MergeLower::<T> {
                cursor: UpperCursor::new(bits),
                lower_bits: usize::from(array.lower_bits),
                _type: PhantomData,
            })
        }
    )))
}

/// Streams set-bit positions of a [`Unary`] upper bitmap word by word across blocks without
/// slicing or rescanning the [`BitBuffer`].
struct UpperCursor {
    bits: BitBuffer,
    byte_len: usize,
    next_word: usize,
    word_raw_bit: usize,
    cur_word: u64,
}

impl UpperCursor {
    fn new(bits: BitBuffer) -> Self {
        let raw_end = bits.offset() + bits.len();
        let byte_len = raw_end.div_ceil(8);
        let mut cursor = Self {
            bits,
            byte_len,
            next_word: 0,
            word_raw_bit: 0,
            cur_word: 0,
        };
        cursor.advance_word();
        cursor.cur_word &= !0u64 << cursor.bits.offset();
        cursor
    }

    #[inline]
    fn advance_word(&mut self) -> bool {
        let byte_start = self.next_word * 8;
        if byte_start >= self.byte_len {
            return false;
        }
        let bytes = &self.bits.inner().as_slice()[..self.byte_len];
        let mut raw = if let Some(chunk) = bytes[byte_start..].first_chunk::<8>() {
            u64::from_le_bytes(*chunk)
        } else {
            let mut tail = [0u8; 8];
            let rem = &bytes[byte_start..];
            tail[..rem.len()].copy_from_slice(rem);
            u64::from_le_bytes(tail)
        };
        let raw_end = self.bits.offset() + self.bits.len();
        let word_start = self.next_word * 64;
        if raw_end < word_start + 64 {
            raw &= (1u64 << (raw_end - word_start)) - 1;
        }
        self.word_raw_bit = word_start;
        self.next_word += 1;
        self.cur_word = raw;
        true
    }

    fn merge_block<T: UnsignedPType>(
        &mut self,
        start: usize,
        lows: &mut [T],
        lower_bits: usize,
    ) -> VortexResult<()>
    where
        usize: AsPrimitive<T>,
    {
        let bit_offset = self.bits.offset();
        let raw_end = bit_offset + self.bits.len();
        let mut row = 0;
        let mut stray = T::zero();

        while row < lows.len() {
            // Fast 4-word ILP path: decode four independent 64-bit bitmasks in parallel when at a
            // word boundary with plenty of rows and whole words ahead, breaking the serial
            // `w &= w - 1` dependency chain across four ALU streams.
            if self.cur_word == 0
                && lows.len() - row >= 256
                && (self.next_word + 4) * 64 <= raw_end
                && let Some(quad) = self.bits.inner().as_slice()[..self.byte_len]
                    .get(self.next_word * 8..self.next_word * 8 + 32)
                && let &[b0_bytes, b1_bytes, b2_bytes, b3_bytes] = quad.as_chunks::<8>().0
            {
                let mut w0 = u64::from_le_bytes(b0_bytes);
                let mut w1 = u64::from_le_bytes(b1_bytes);
                let mut w2 = u64::from_le_bytes(b2_bytes);
                let mut w3 = u64::from_le_bytes(b3_bytes);
                let c0 = w0.count_ones() as usize;
                let c1 = w1.count_ones() as usize;
                let c2 = w2.count_ones() as usize;
                let c3 = w3.count_ones() as usize;
                let b0 = self.next_word * 64;
                self.next_word += 4;
                self.word_raw_bit = b0 + 192;

                let total = c0 + c1 + c2 + c3;
                if total == 256 {
                    let bucket = b0 - (bit_offset + start + row);
                    let high = AsPrimitive::<T>::as_(bucket) << lower_bits;
                    for low in &mut lows[row..row + 256] {
                        let v = *low;
                        stray = stray | v;
                        *low = high | v;
                    }
                    row += 256;
                    continue;
                }

                let sub0 = bit_offset + start + row;
                let sub1 = sub0 + c0;
                let sub2 = sub1 + c1;
                let sub3 = sub2 + c2;
                let (s01, s23) = lows[row..row + total].split_at_mut(c0 + c1);
                let (s0, s1) = s01.split_at_mut(c0);
                let (s2, s3) = s23.split_at_mut(c2);

                let common = c0.min(c1).min(c2).min(c3);
                for (k, (((o0, o1), o2), o3)) in s0[..common]
                    .iter_mut()
                    .zip(&mut s1[..common])
                    .zip(&mut s2[..common])
                    .zip(&mut s3[..common])
                    .enumerate()
                {
                    let tz0 = w0.trailing_zeros() as usize;
                    let tz1 = w1.trailing_zeros() as usize;
                    let tz2 = w2.trailing_zeros() as usize;
                    let tz3 = w3.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    w1 &= w1 - 1;
                    w2 &= w2 - 1;
                    w3 &= w3 - 1;
                    let v0 = *o0;
                    let v1 = *o1;
                    let v2 = *o2;
                    let v3 = *o3;
                    stray = stray | v0 | v1 | v2 | v3;
                    *o0 = (AsPrimitive::<T>::as_((b0 + tz0) - (sub0 + k)) << lower_bits) | v0;
                    *o1 = (AsPrimitive::<T>::as_((b0 + 64 + tz1) - (sub1 + k)) << lower_bits) | v1;
                    *o2 = (AsPrimitive::<T>::as_((b0 + 128 + tz2) - (sub2 + k)) << lower_bits) | v2;
                    *o3 = (AsPrimitive::<T>::as_((b0 + 192 + tz3) - (sub3 + k)) << lower_bits) | v3;
                }
                for (k, low) in s0[common..].iter_mut().enumerate() {
                    let tz = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    let v = *low;
                    stray = stray | v;
                    *low =
                        (AsPrimitive::<T>::as_((b0 + tz) - (sub0 + common + k)) << lower_bits) | v;
                }
                for (k, low) in s1[common..].iter_mut().enumerate() {
                    let tz = w1.trailing_zeros() as usize;
                    w1 &= w1 - 1;
                    let v = *low;
                    stray = stray | v;
                    *low = (AsPrimitive::<T>::as_((b0 + 64 + tz) - (sub1 + common + k))
                        << lower_bits)
                        | v;
                }
                for (k, low) in s2[common..].iter_mut().enumerate() {
                    let tz = w2.trailing_zeros() as usize;
                    w2 &= w2 - 1;
                    let v = *low;
                    stray = stray | v;
                    *low = (AsPrimitive::<T>::as_((b0 + 128 + tz) - (sub2 + common + k))
                        << lower_bits)
                        | v;
                }
                for (k, low) in s3[common..].iter_mut().enumerate() {
                    let tz = w3.trailing_zeros() as usize;
                    w3 &= w3 - 1;
                    let v = *low;
                    stray = stray | v;
                    *low = (AsPrimitive::<T>::as_((b0 + 192 + tz) - (sub3 + common + k))
                        << lower_bits)
                        | v;
                }
                row += total;
                continue;
            }

            while self.cur_word == 0 {
                if !self.advance_word() {
                    return Err(vortex_err!("missing Elias-Fano upper bit"));
                }
            }
            let ones = self.cur_word.count_ones() as usize;
            let rem = lows.len() - row;
            if self.cur_word == u64::MAX && rem >= 64 {
                let bucket = self.word_raw_bit - (bit_offset + start + row);
                let high = AsPrimitive::<T>::as_(bucket) << lower_bits;
                for low in &mut lows[row..row + 64] {
                    let v = *low;
                    stray = stray | v;
                    *low = high | v;
                }
                row += 64;
                self.cur_word = 0;
            } else {
                let take = ones.min(rem);
                let base_sub = bit_offset + start + row;
                let word_raw_bit = self.word_raw_bit;
                let mut w = self.cur_word;
                for (k, low) in lows[row..row + take].iter_mut().enumerate() {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let bucket = (word_raw_bit + tz) - (base_sub + k);
                    let v = *low;
                    stray = stray | v;
                    *low = (AsPrimitive::<T>::as_(bucket) << lower_bits) | v;
                }
                self.cur_word = w;
                row += take;
            }
        }

        vortex_ensure_eq!(
            stray >> lower_bits,
            T::zero(),
            "EliasFanoArray low bits must fit in lower_bits"
        );
        Ok(())
    }
}

struct MergeLower<T> {
    cursor: UpperCursor,
    lower_bits: usize,
    _type: PhantomData<T>,
}

impl<T: UnsignedPType> BlockOp for MergeLower<T>
where
    usize: AsPrimitive<T>,
{
    fn process<'a>(&mut self, block: Block<'a>) -> VortexResult<Written<'a>> {
        let start = block.start();
        let mut written = block.map(|low: T| low);
        self.cursor
            .merge_block(start, written.as_mut_slice::<T>(), self.lower_bits)?;
        Ok(written)
    }
}
