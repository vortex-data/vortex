// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Not;

use crate::BitBuffer;
use crate::BufferAllocatorRef;
use crate::BufferMut;
use crate::ByteBufferMut;
use crate::bit::collect_bool_words;
use crate::bit::get_bit_unchecked;
use crate::bit::ops;
use crate::bit::pack::collect_bool_words_multiversioned;
use crate::bit::set_bit_unchecked;
use crate::bit::unset_bit_unchecked;
use crate::buffer_mut;

/// Overwrites the `len` bits of `dst` from bit `dst_bit` with the `len` bits of `src` from bit
/// `src_bit`, least significant bit first, leaving every other bit of `dst` as it is.
///
/// Once the destination is byte-aligned, 64 bits move per step: a word read from `src` at its bit
/// offset is stored as 8 whole bytes. A head up to the first destination byte boundary, and a tail
/// shorter than a word, move as masked partial words.
pub(crate) fn copy_bits(src: &[u8], src_bit: usize, dst: &mut [u8], dst_bit: usize, len: usize) {
    assert!(src_bit + len <= src.len() * 8, "source bits out of range");
    assert!(
        dst_bit + len <= dst.len() * 8,
        "destination bits out of range"
    );
    if len <= PARTIAL_STEP {
        copy_partial(src, src_bit, dst, dst_bit, len);
        return;
    }
    let head = (8 - dst_bit % 8) % 8;
    copy_partial(src, src_bit, dst, dst_bit, head);
    let mut done = head;
    while len - done >= 64 {
        let Some(word) = read_word(src, src_bit + done) else {
            break;
        };
        let at = (dst_bit + done) / 8;
        dst[at..at + 8].copy_from_slice(&word.to_le_bytes());
        done += 64;
    }
    copy_partial(src, src_bit + done, dst, dst_bit + done, len - done);
}

/// The most bits one partial step moves: a read or write at any bit offset then fits in a `u64`.
const PARTIAL_STEP: usize = 56;

/// [`copy_bits`] through masked partial words, for the head, the tail and the end of `src`.
fn copy_partial(src: &[u8], src_bit: usize, dst: &mut [u8], dst_bit: usize, len: usize) {
    let mut done = 0;
    while done < len {
        let take = (len - done).min(PARTIAL_STEP);
        let bits = read_bits(src, src_bit + done, take);
        write_bits(dst, dst_bit + done, take, bits);
        done += take;
    }
}

/// The 64 bits of `bytes` from bit `bit`, if `bytes` has a byte past them to shift in.
fn read_word(bytes: &[u8], bit: usize) -> Option<u64> {
    let (byte, shift) = (bit / 8, bit % 8);
    let (word, next) = bytes.get(byte..byte + 9)?.split_first_chunk::<8>()?;
    let word = u64::from_le_bytes(*word);
    Some(if shift == 0 {
        word
    } else {
        (word >> shift) | (u64::from(next[0]) << (64 - shift))
    })
}

/// The byte at which the 8-byte window holding bits `bit..bit + take <= PARTIAL_STEP` of `bytes`
/// starts, and `bit`'s position within it: the window from `bit`'s byte, or the last 8 bytes when
/// fewer remain, so one load covers the bits either way. `None` if `bytes` is shorter than 8.
#[inline]
fn window(bytes: &[u8], bit: usize) -> Option<(usize, usize)> {
    let start = (bit / 8).min(bytes.len().checked_sub(8)?);
    Some((start, bit - start * 8))
}

/// The `take <= PARTIAL_STEP` bits of `bytes` from bit `bit`, in the low bits of the result.
#[inline]
fn read_bits(bytes: &[u8], bit: usize, take: usize) -> u64 {
    if let Some((start, shift)) = window(bytes, bit)
        && let Some(word) = bytes[start..].first_chunk::<8>()
    {
        return (u64::from_le_bytes(*word) >> shift) & low_bits(take);
    }
    // Fewer than 8 bytes in all: read the ones there are.
    let mut word = [0u8; 8];
    for (to, from) in word.iter_mut().zip(bytes) {
        *to = *from;
    }
    (u64::from_le_bytes(word) >> bit) & low_bits(take)
}

/// Overwrites the `take <= PARTIAL_STEP` bits of `bytes` from bit `bit` with the low bits of
/// `bits`.
#[inline]
fn write_bits(bytes: &mut [u8], bit: usize, take: usize, bits: u64) {
    let merge = |word: u64, shift: usize| {
        let mask = low_bits(take) << shift;
        (word & !mask) | ((bits << shift) & mask)
    };
    if let Some((start, shift)) = window(bytes, bit)
        && let Some(word) = bytes[start..].first_chunk_mut::<8>()
    {
        *word = merge(u64::from_le_bytes(*word), shift).to_le_bytes();
        return;
    }
    // Fewer than 8 bytes in all: write back only the ones there are.
    let mut word = [0u8; 8];
    for (to, from) in word.iter_mut().zip(bytes.iter()) {
        *to = *from;
    }
    let word = merge(u64::from_le_bytes(word), bit).to_le_bytes();
    for (to, from) in bytes.iter_mut().zip(word) {
        *to = from;
    }
}

/// Sets all bits in the bit-range `[start_bit, end_bit)` of `slice` to `value`.
///
/// Bits within the slice's whole 64-bit words are filled a word at a time, while bits in the
/// trailing bytes that do not make up a whole word, where appends usually land, are filled a byte
/// at a time.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn fill_bits(slice: &mut [u8], start_bit: usize, end_bit: usize, value: bool) {
    if start_bit >= end_bit {
        return;
    }
    debug_assert!(end_bit <= slice.len() * 8);

    let word_bits = slice.len() / 8 * 64;
    if end_bit <= word_bits {
        fill_word_bits(slice, start_bit, end_bit, value);
        return;
    }
    if start_bit < word_bits {
        fill_word_bits(slice, start_bit, word_bits, value);
    }
    fill_byte_bits(slice, start_bit.max(word_bits), end_bit, value);
}

/// Fills the non-empty bit-range `[start_bit, end_bit)`, which must lie within whole 64-bit words
/// of `slice`. The partial words at either end get one masked read-modify-write each and the
/// whole words between them are filled directly.
#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_word_bits(slice: &mut [u8], start_bit: usize, end_bit: usize, value: bool) {
    let words = slice.as_chunks_mut::<8>().0;
    let (start_word, start_rem) = (start_bit / 64, start_bit % 64);
    let (end_word, end_rem) = (end_bit / 64, end_bit % 64);

    if start_word == end_word {
        // `start_rem < end_rem` because the range is non-empty and within one word.
        fill_word_mask(
            &mut words[start_word],
            low_bits(end_rem) & !low_bits(start_rem),
            value,
        );
        return;
    }

    fill_word_mask(&mut words[start_word], !low_bits(start_rem), value);
    words[start_word + 1..end_word].fill(if value { [0xFF; 8] } else { [0x00; 8] });
    if end_rem != 0 {
        fill_word_mask(&mut words[end_word], low_bits(end_rem), value);
    }
}

/// A `u64` with the low `n < 64` bits set.
#[allow(clippy::inline_always)]
#[inline(always)]
const fn low_bits(n: usize) -> u64 {
    (1u64 << n) - 1
}

/// Sets the bits of the little-endian `word` selected by `mask` to `value`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_word_mask(word: &mut [u8; 8], mask: u64, value: bool) {
    let current = u64::from_le_bytes(*word);
    let updated = if value {
        current | mask
    } else {
        current & !mask
    };
    *word = updated.to_le_bytes();
}

/// Fills the non-empty bit-range `[start_bit, end_bit)` of `slice` a byte at a time.
#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_byte_bits(slice: &mut [u8], start_bit: usize, end_bit: usize, value: bool) {
    let fill_byte: u8 = if value { 0xFF } else { 0x00 };

    let start_byte = start_bit / 8;
    let start_rem = start_bit % 8;
    let end_byte = end_bit / 8;
    let end_rem = end_bit % 8;

    if start_byte == end_byte {
        // All bits are in the same byte
        let mask = ((1u8 << (end_rem - start_rem)) - 1) << start_rem;
        if value {
            slice[start_byte] |= mask;
        } else {
            slice[start_byte] &= !mask;
        }
    } else {
        // First partial byte
        if start_rem != 0 {
            let mask = !((1u8 << start_rem) - 1);
            if value {
                slice[start_byte] |= mask;
            } else {
                slice[start_byte] &= !mask;
            }
        }

        // Middle bytes
        let fill_start = if start_rem != 0 {
            start_byte + 1
        } else {
            start_byte
        };
        if fill_start < end_byte {
            slice[fill_start..end_byte].fill(fill_byte);
        }

        // Last partial byte
        if end_rem != 0 {
            let mask = (1u8 << end_rem) - 1;
            if value {
                slice[end_byte] |= mask;
            } else {
                slice[end_byte] &= !mask;
            }
        }
    }
}

/// A mutable bitset buffer that allows random access to individual bits for set and get.
///
///
/// # Example
/// ```
/// use vortex_buffer::BitBufferMut;
///
/// let mut bools = BitBufferMut::new_unset(10);
/// bools.set_to(9, true);
/// for i in 0..9 {
///    assert!(!bools.value(i));
/// }
/// assert!(bools.value(9));
///
/// // Freeze into a new bools vector.
/// let bools = bools.freeze();
/// ```
///
/// See also: [`BitBuffer`].
#[derive(Debug, Clone)]
pub struct BitBufferMut {
    buffer: ByteBufferMut,
    /// Represents the offset in bits at which the bit buffer starts.
    ///
    /// Unlike [`BitBuffer`], this is not normalised into the first byte: [`Self::from_buffer`]
    /// stores what the caller passed, and `BitPackedArray` passes a whole-chunk offset.
    offset: usize,
    len: usize,
}

impl BitBufferMut {
    /// Create new bit buffer from given byte buffer and logical bit length
    ///
    /// Panics if the buffer is not large enough to hold `len` bits after the offset.
    #[inline]
    pub fn from_buffer(buffer: ByteBufferMut, offset: usize, len: usize) -> Self {
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end.div_ceil(8) <= buffer.len()),
            "Buffer len {} is too short for offset {offset} and length {len}",
            buffer.len()
        );
        let mut this = Self {
            buffer,
            offset,
            len,
        };
        this.clear_trailing_bits();
        this
    }

    /// Creates a `BitBufferMut` from a [`BitBuffer`] by copying all of the data over.
    pub fn copy_from(bit_buffer: &BitBuffer) -> Self {
        Self::copy_from_in(bit_buffer, bit_buffer.inner().allocator().clone())
    }

    /// Copies a bit buffer with the provided allocator.
    pub fn copy_from_in(bit_buffer: &BitBuffer, allocator: BufferAllocatorRef) -> Self {
        let mut this = Self {
            buffer: ByteBufferMut::copy_from_in(bit_buffer.inner(), allocator),
            offset: bit_buffer.offset(),
            len: bit_buffer.len(),
        };
        this.clear_trailing_bits();
        this
    }

    /// Create a new empty mutable bit buffer with requested capacity (in bits).
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_in(capacity, BufferAllocatorRef::statically_allocated())
    }

    /// Create a mutable bit buffer with the provided allocator.
    #[inline]
    pub fn with_capacity_in(capacity: usize, allocator: BufferAllocatorRef) -> Self {
        Self {
            buffer: BufferMut::with_capacity_in(capacity.div_ceil(8), allocator),
            offset: 0,
            len: 0,
        }
    }

    /// Create a new mutable buffer with requested `len` and all bits set to `true`.
    pub fn new_set(len: usize) -> Self {
        let mut buffer = buffer_mut![0xFF; len.div_ceil(8)];
        if !len.is_multiple_of(8)
            && let Some(last) = buffer.as_mut_slice().last_mut()
        {
            *last = (1u8 << (len % 8)) - 1;
        }
        Self {
            buffer,
            offset: 0,
            len,
        }
    }

    /// Create a new mutable buffer with requested `len` and all bits set to `false`.
    #[inline]
    pub fn new_unset(len: usize) -> Self {
        Self {
            buffer: BufferMut::zeroed(len.div_ceil(8)),
            offset: 0,
            len,
        }
    }

    /// Create a new empty `BitBufferMut`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn empty() -> Self {
        Self::with_capacity(0)
    }

    /// Create an empty mutable bit buffer with the provided allocator.
    pub fn empty_in(allocator: BufferAllocatorRef) -> Self {
        Self::with_capacity_in(0, allocator)
    }

    /// Takes the buffer, leaving an empty buffer with the same allocator.
    pub fn take(&mut self) -> Self {
        Self {
            buffer: self.buffer.take(),
            offset: std::mem::take(&mut self.offset),
            len: std::mem::take(&mut self.len),
        }
    }

    /// Create a new mutable buffer with requested `len` and all bits set to `value`.
    #[inline]
    pub fn full(value: bool, len: usize) -> Self {
        if value {
            Self::new_set(len)
        } else {
            Self::new_unset(len)
        }
    }

    /// Create a bit buffer of `len` with `indices` set as true.
    pub fn from_indices(len: usize, indices: impl IntoIterator<Item = usize>) -> BitBufferMut {
        let mut buffer = BufferMut::<u64>::zeroed(len.div_ceil(64));
        for idx in indices {
            assert!(idx < len, "index {idx} exceeds len {len}");
            buffer.as_mut_slice()[idx / 64] |= 1 << (idx % 64);
        }

        let mut buffer = buffer.into_byte_buffer();
        buffer.truncate(len.div_ceil(8));

        Self {
            buffer,
            offset: 0,
            len,
        }
    }

    /// Mutable-buffer form of [`BitBuffer::collect_bool`].
    ///
    /// Calls `f` in the same order and uses the same packing path.
    #[inline]
    pub fn collect_bool<F: FnMut(usize) -> bool>(len: usize, f: F) -> Self {
        Self::collect_bool_in(len, f, BufferAllocatorRef::statically_allocated())
    }

    /// Collects predicate results with the provided allocator.
    #[inline]
    pub fn collect_bool_in<F: FnMut(usize) -> bool>(
        len: usize,
        f: F,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self::collect_words_in(len, allocator, |words| collect_bool_words(words, len, f))
    }

    /// Mutable-buffer form of [`BitBuffer::collect_bool_multiversioned`].
    ///
    /// Calls `f` in the same order and uses the same packing path.
    #[inline]
    pub fn collect_bool_multiversioned<F: FnMut(usize) -> bool>(len: usize, f: F) -> Self {
        Self::collect_bool_multiversioned_in(len, f, BufferAllocatorRef::statically_allocated())
    }

    /// Collects multiversioned predicate results with the provided allocator.
    #[inline]
    pub fn collect_bool_multiversioned_in<F: FnMut(usize) -> bool>(
        len: usize,
        f: F,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self::collect_words_in(len, allocator, |words| {
            collect_bool_words_multiversioned(words, len, f)
        })
    }

    /// Allocates the zeroed words of `len` bits and lets `fill` write them.
    #[inline]
    pub(crate) fn collect_words_in(
        len: usize,
        allocator: BufferAllocatorRef,
        fill: impl FnOnce(&mut [u64]),
    ) -> Self {
        let num_words = len.div_ceil(64);
        // Allocate the words already initialised. Calling `set_len` on a `with_capacity`
        // allocation and then passing `as_mut_slice()` to `fill` would materialise a `&mut [u64]`
        // over uninitialised memory, which is Undefined Behaviour regardless of `u64` having no
        // invalid bit patterns. `fill` overwrites every word, so the zeroing costs one memset.
        let mut buffer = BufferMut::<u64>::zeroed_in(num_words, allocator);
        fill(buffer.as_mut_slice());

        let mut bytes = buffer.into_byte_buffer();
        bytes.truncate(len.div_ceil(8));

        Self {
            buffer: bytes,
            offset: 0,
            len,
        }
    }

    /// Return the underlying byte buffer.
    #[inline]
    pub fn inner(&self) -> &ByteBufferMut {
        &self.buffer
    }

    /// Consumes the buffer and return the underlying byte buffer.
    #[inline]
    pub fn into_inner(self) -> ByteBufferMut {
        self.buffer
    }

    /// Get the current populated length of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if the buffer has length 0.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the current bit offset of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Get the value at the requested index.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn value(&self, index: usize) -> bool {
        assert!(index < self.len);
        // SAFETY: checked by assertion
        unsafe { self.value_unchecked(index) }
    }

    /// Get the value at the requested index without bounds checking.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `index` is less than the length of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn value_unchecked(&self, index: usize) -> bool {
        unsafe { get_bit_unchecked(self.buffer.as_ptr(), self.offset + index) }
    }

    /// Get the bit capacity of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        (self.buffer.capacity() * 8) - self.offset
    }

    /// Reserve additional bit capacity for the buffer.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let required_bits = self.offset + self.len + additional;
        let required_bytes = required_bits.div_ceil(8); // Rounds up.

        let additional_bytes = required_bytes.saturating_sub(self.buffer.len());
        self.buffer.reserve(additional_bytes);
    }

    /// Clears the bit buffer (but keeps any allocated memory).
    #[inline]
    pub fn clear(&mut self) {
        // Also clear the byte buffer (not just `len`) so the "bits beyond len are zero"
        // invariant holds.
        self.buffer.clear();
        self.len = 0;
        self.offset = 0;
    }

    /// Set the bit at `index` to the given boolean value.
    ///
    /// This operation is checked so if `index` exceeds the buffer length, this will panic.
    #[inline]
    pub fn set_to(&mut self, index: usize, value: bool) {
        if value {
            self.set(index);
        } else {
            self.unset(index);
        }
    }

    /// Set the bit at `index` to the given boolean value without checking bounds.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `index < self.len()`. Setting a bit at or past `self.len()`
    /// violates the invariant that all bits past `offset + len` are zero.
    #[inline]
    pub unsafe fn set_to_unchecked(&mut self, index: usize, value: bool) {
        if value {
            // SAFETY: checked by caller
            unsafe { self.set_unchecked(index) }
        } else {
            // SAFETY: checked by caller
            unsafe { self.unset_unchecked(index) }
        }
    }

    /// Set a position to `true`.
    ///
    /// This operation is checked so if `index` exceeds the buffer length, this will panic.
    #[inline]
    pub fn set(&mut self, index: usize) {
        assert!(index < self.len, "index {index} exceeds len {}", self.len);

        // SAFETY: checked by assertion
        unsafe { self.set_unchecked(index) };
    }

    /// Set a position to `false`.
    ///
    /// This operation is checked so if `index` exceeds the buffer length, this will panic.
    #[inline]
    pub fn unset(&mut self, index: usize) {
        assert!(index < self.len, "index {index} exceeds len {}", self.len);

        // SAFETY: checked by assertion
        unsafe { self.unset_unchecked(index) };
    }

    /// Set the bit at `index` to `true` without checking bounds.
    ///
    /// Note: Do not call this in a tight loop. Prefer to use [`set_bit_unchecked`].
    ///
    /// # Safety
    ///
    /// The caller must ensure that `index < self.len()`. Setting a bit at or past `self.len()`
    /// violates the invariant that all bits past `offset + len` are zero.
    #[inline]
    pub unsafe fn set_unchecked(&mut self, index: usize) {
        // SAFETY: checked by caller
        unsafe { set_bit_unchecked(self.buffer.as_mut_ptr(), self.offset + index) }
    }

    /// Unset the bit at `index` without checking bounds.
    ///
    /// Note: Do not call this in a tight loop. Prefer to use [`unset_bit_unchecked`].
    ///
    /// # Safety
    ///
    /// The caller must ensure that `index < self.len()`.
    #[inline]
    pub unsafe fn unset_unchecked(&mut self, index: usize) {
        // SAFETY: checked by caller
        unsafe { unset_bit_unchecked(self.buffer.as_mut_ptr(), self.offset + index) }
    }

    /// Forces the length of the `BitBufferMut` to `new_len`.
    ///
    /// # Safety
    ///
    /// - `new_len` must be less than or equal to [`capacity()`](Self::capacity)
    /// - The elements at `old_len..new_len` must be initialized
    /// - All unused trailing bits at or past `offset + new_len` in the final byte must be zero
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn set_len(&mut self, new_len: usize) {
        debug_assert!(
            new_len <= self.capacity(),
            "`set_len` requires that new_len <= capacity()"
        );

        // Calculate the new byte length required to hold the bits
        let bytes_len = (self.offset + new_len).div_ceil(8);
        unsafe { self.buffer.set_len(bytes_len) };

        self.len = new_len;
    }

    /// Truncates excess trailing bytes and zeroes unused high bits in the final partial byte so
    /// the "bits beyond `offset + len` are zero" invariant holds.
    #[inline]
    fn clear_trailing_bits(&mut self) {
        let end_bit = self.offset + self.len;
        let needed_bytes = end_bit.div_ceil(8);
        self.buffer.truncate(needed_bytes);
        if !end_bit.is_multiple_of(8)
            && let Some(last) = self.buffer.as_mut_slice().last_mut()
        {
            *last &= (1u8 << (end_bit % 8)) - 1;
        }
    }

    /// Truncate the buffer to the given length.
    ///
    /// If the given length is greater than the current length, this is a no-op.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len > self.len {
            return;
        }

        assert!(
            self.offset <= usize::MAX - len,
            "Truncate on BitBufferMut overflowed"
        );
        self.len = len;

        // Clear stale bits in the final partial byte so the "bits beyond len are zero" invariant
        // holds.
        self.clear_trailing_bits();
    }

    /// Append a new boolean into the bit buffer, incrementing the length.
    #[inline]
    pub fn append(&mut self, value: bool) {
        let bit = self.offset + self.len;
        let index = bit / 8;
        let shift = bit % 8;
        let encoded = u8::from(value) << shift;
        if index == self.buffer.len() {
            self.buffer.push(encoded);
        } else {
            // Clear only the destination bit, even if a mutable byte view dirtied it.
            let byte = &mut self.buffer.as_mut_slice()[index];
            *byte = (*byte & !(1 << shift)) | encoded;
        }
        self.len += 1;
    }

    /// Append a new true value to the buffer.
    #[inline]
    pub fn append_true(&mut self) {
        let bit_pos = self.offset + self.len;
        let byte_pos = bit_pos / 8;
        let bit_in_byte = bit_pos % 8;

        // Ensure buffer has enough bytes
        if byte_pos >= self.buffer.len() {
            self.buffer.push(0u8);
        }

        // Set the bit
        self.buffer.as_mut_slice()[byte_pos] |= 1 << bit_in_byte;
        self.len += 1;
    }

    /// Append a new false value to the buffer.
    #[inline]
    pub fn append_false(&mut self) {
        let bit_pos = self.offset + self.len;
        let byte_pos = bit_pos / 8;

        if byte_pos >= self.buffer.len() {
            self.buffer.push(0u8);
        } else {
            // Safe callers can mutate spare trailing bits via `as_mut_slice()`, so clear the bit.
            self.buffer.as_mut_slice()[byte_pos] &= !(1 << (bit_pos % 8));
        }

        self.len += 1;
    }

    /// Append several boolean values into the bit buffer. After this operation,
    /// the length will be incremented by `n`.
    ///
    /// Panics if the buffer does not have `n` slots left.
    #[inline]
    pub fn append_n(&mut self, value: bool, n: usize) {
        if n == 0 {
            return;
        }

        assert!(
            self.offset
                .checked_add(self.len)
                .and_then(|v| v.checked_add(n))
                .is_some(),
            "Append on BitBufferMut overflowed"
        );
        let end_bit_pos = self.offset + self.len + n;
        let required_bytes = end_bit_pos.div_ceil(8);

        // Ensure buffer has enough bytes
        if required_bytes > self.buffer.len() {
            self.buffer.push_n(0x00, required_bytes - self.buffer.len());
        }

        let start = self.offset + self.len;
        self.len += n;
        // Appends write the trailing bytes, which rarely form whole words, so fill bytewise
        // rather than splitting the range between the word and byte paths of `fill_bits`.
        fill_byte_bits(self.buffer.as_mut_slice(), start, end_bit_pos, value);
    }

    /// Sets all bits in the range `[start, end)` to `value`.
    ///
    /// This operates on an arbitrary range within the existing length of the buffer.
    /// Panics if `end > self.len` or `start > end`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn fill_range(&mut self, start: usize, end: usize, value: bool) {
        assert!(end <= self.len, "end {end} exceeds len {}", self.len);
        assert!(start <= end, "start {start} exceeds end {end}");

        // SAFETY: assertions above guarantee start <= end <= self.len,
        // so offset + end fits within the buffer.
        unsafe { self.fill_range_unchecked(start, end, value) }
    }

    /// Sets all bits in the range `[start, end)` to `value` without bounds checking.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `start <= end <= self.len`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn fill_range_unchecked(&mut self, start: usize, end: usize, value: bool) {
        fill_bits(
            self.buffer.as_mut_slice(),
            self.offset + start,
            self.offset + end,
            value,
        );
    }

    /// Append a [`BitBuffer`] to this [`BitBufferMut`]
    ///
    /// This efficiently copies all bits from the source buffer to the end of this buffer.
    pub fn append_buffer(&mut self, buffer: &BitBuffer) {
        let bit_len = buffer.len();
        if bit_len == 0 {
            return;
        }

        let start_bit_pos = self.offset + self.len;
        let end_bit_pos = start_bit_pos + bit_len;
        let required_bytes = end_bit_pos.div_ceil(8);

        // Ensure the buffer holds the appended bits; `copy_bits` overwrites them.
        if required_bytes > self.buffer.len() {
            self.buffer.push_n(0x00, required_bytes - self.buffer.len());
        }

        copy_bits(
            buffer.inner().as_slice(),
            buffer.offset(),
            self.buffer.as_mut_slice(),
            start_bit_pos,
            bit_len,
        );

        self.len += bit_len;
    }

    /// Freeze the buffer in its current state into an immutable `BoolBuffer`.
    #[inline]
    pub fn freeze(self) -> BitBuffer {
        BitBuffer::new_with_offset(self.buffer.freeze(), self.len, self.offset)
    }

    /// Get the underlying bytes as a slice
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    /// Get the underlying bytes as a mutable slice.
    ///
    /// Callers mutating the slice must keep spare trailing bits beyond `offset + len` zeroed, as
    /// `append_false` and `append_buffer` rely on that invariant.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buffer.as_mut_slice()
    }
}

impl Default for BitBufferMut {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

// Mutate-in-place implementation of bitwise NOT.
impl Not for BitBufferMut {
    type Output = BitBufferMut;

    #[inline]
    fn not(mut self) -> Self::Output {
        ops::bitwise_unary_op_mut(&mut self, |b| !b);
        self.clear_trailing_bits();
        self
    }
}

impl From<&[bool]> for BitBufferMut {
    fn from(value: &[bool]) -> Self {
        // SAFETY: the predicate is invoked with indices `0..value.len()` only.
        // Skipping the bounds check lets the gather loop vectorize.
        BitBufferMut::collect_bool_multiversioned(value.len(), |i| unsafe {
            *value.get_unchecked(i)
        })
    }
}

// allow building a buffer from a set of truthy byte values.
impl From<&[u8]> for BitBufferMut {
    fn from(value: &[u8]) -> Self {
        // SAFETY: the predicate is invoked with indices `0..value.len()` only.
        // Skipping the bounds check lets the gather loop vectorize.
        BitBufferMut::collect_bool_multiversioned(
            value.len(),
            |i| unsafe { *value.get_unchecked(i) } > 0,
        )
    }
}

impl From<Vec<bool>> for BitBufferMut {
    fn from(value: Vec<bool>) -> Self {
        value.as_slice().into()
    }
}

impl FromIterator<bool> for BitBufferMut {
    #[inline]
    fn from_iter<T: IntoIterator<Item = bool>>(iter: T) -> Self {
        let mut iter = iter.into_iter();

        // Since we do not know the length of the iterator, we can only guess how much memory we
        // need to reserve. Note that these hints may be inaccurate.
        let (lower_bound, _) = iter.size_hint();

        // We choose not to use the optional upper bound size hint to match the standard library.

        // Initialize all bits to 0 with the given length. By doing this, we only need to set bits
        // that are true (and this is faster from benchmarks).
        let mut buf = BitBufferMut::new_unset(lower_bound);
        assert_eq!(buf.offset, 0);

        // Directly write within our known capacity.
        let ptr = buf.buffer.as_mut_ptr();
        for i in 0..lower_bound {
            let Some(v) = iter.next() else {
                // SAFETY: `i <= lower_bound <= capacity()`, all bits are initialized from
                // `new_unset`, and only bits `< i` were set, so bits `>= i` remain zero.
                unsafe { buf.set_len(i) };
                return buf;
            };

            if v {
                // SAFETY: We have ensured that we are within the capacity.
                unsafe { set_bit_unchecked(ptr, i) }
            }
        }

        // Append any remaining items one at a time, as we do not know how many more there are.
        // (`append` is already a single branch + bit set, see `append_true`/`append_false`.)
        for v in iter {
            buf.append(v);
        }

        buf
    }
}

#[cfg(test)]
mod tests {
    use allocator_api2::alloc::Global;
    use rstest::rstest;

    use crate::BufferAllocatorRef;
    use crate::BufferMut;
    use crate::bit::buf_mut::BitBufferMut;
    use crate::bit::buf_mut::copy_bits;
    use crate::bit::buf_mut::fill_bits;
    use crate::bitbuffer;
    use crate::bitbuffer_mut;
    use crate::buffer_mut;

    /// Checks copies at every pairing of source and destination bit offset, shorter and longer
    /// than a word and running to the end of the source and of the destination, against a bit-by-bit copy that leaves the
    /// destination's other bits alone.
    #[rstest]
    fn copy_bits_matches_bitwise_copy(
        #[values(0, 1, 7, 8, 13)] src_bit: usize,
        #[values(0, 3, 8, 61)] dst_bit: usize,
        #[values(0, 1, 9, 63, 64, 65, 200)] len: usize,
        #[values(0, 3)] dst_slack: usize,
    ) {
        let bit = |bytes: &[u8], i: usize| bytes[i / 8] & (1 << (i % 8)) != 0;
        // The source ends exactly at the copy, so the last words take the partial path.
        let src: Vec<u8> = (0u8..)
            .take((src_bit + len).div_ceil(8).max(1))
            .map(|i| i.wrapping_mul(0x5B) ^ 0xA6)
            .collect();
        let before = vec![0b1010_0101u8; (dst_bit + len).div_ceil(8).max(1) + dst_slack];
        let mut actual = before.clone();
        copy_bits(&src, src_bit, &mut actual, dst_bit, len);
        for i in 0..actual.len() * 8 {
            let expected = if (dst_bit..dst_bit + len).contains(&i) {
                bit(&src, src_bit + i - dst_bit)
            } else {
                bit(&before, i)
            };
            assert_eq!(bit(&actual, i), expected, "bit {i}");
        }
    }

    /// Checks every range of slices that end on and off a word boundary against a bit-by-bit
    /// fill, starting from a pattern so that bits outside the range must be preserved.
    #[rstest]
    fn fill_bits_matches_bitwise_fill(
        #[values(1, 7, 8, 9, 16, 17)] slice_len: usize,
        #[values(false, true)] value: bool,
    ) {
        let pattern: Vec<u8> = (0u8..)
            .take(slice_len)
            .map(|i| i.wrapping_mul(0x5B) ^ 0xA6)
            .collect();
        for start in 0..=slice_len * 8 {
            for end in start..=slice_len * 8 {
                let mut actual = pattern.clone();
                fill_bits(&mut actual, start, end, value);

                let mut expected = pattern.clone();
                for bit in start..end {
                    if value {
                        expected[bit / 8] |= 1 << (bit % 8);
                    } else {
                        expected[bit / 8] &= !(1 << (bit % 8));
                    }
                }
                assert_eq!(actual, expected, "range {start}..{end}");
            }
        }
    }

    #[test]
    fn test_bits_mut() {
        let mut bools = bitbuffer_mut![false; 10];
        bools.set_to(0, true);
        bools.set_to(9, true);

        let bools = bools.freeze();
        assert!(bools.value(0));
        for i in 1..=8 {
            assert!(!bools.value(i));
        }
        assert!(bools.value(9));
    }

    #[test]
    fn take_preserves_allocator() {
        let allocator = BufferAllocatorRef::new(Global);
        let mut buffer = BitBufferMut::with_capacity_in(4, allocator.clone());
        buffer.append(true);
        buffer.append(false);
        buffer.append(true);

        let taken = buffer.take();

        assert_eq!(
            (0..taken.len())
                .map(|index| taken.value(index))
                .collect::<Vec<_>>(),
            [true, false, true]
        );
        assert!(taken.buffer.allocation.allocator().ptr_eq(&allocator));
        assert!(buffer.is_empty());
        assert!(buffer.buffer.allocation.allocator().ptr_eq(&allocator));
    }

    #[test]
    fn test_append_n() {
        let mut bools = BitBufferMut::with_capacity(10);
        assert_eq!(bools.len(), 0);
        assert!(bools.is_empty());

        bools.append(true);
        bools.append_n(false, 8);
        bools.append_n(true, 1);

        let bools = bools.freeze();

        assert_eq!(bools.true_count(), 2);
        assert!(bools.value(0));
        assert!(bools.value(9));
    }

    #[test]
    fn append_false_after_truncate_reads_back_false() {
        // `truncate` leaves stale bits in the final partial byte; a subsequent `append_false`
        // must still read back as false. Regression test for the `append_false` fast path.
        let mut bools = BitBufferMut::new_set(16);
        bools.truncate(12);
        bools.append_false();
        bools.append_true();

        let bools = bools.freeze();
        assert_eq!(bools.len(), 14);
        assert!(
            !bools.value(12),
            "appended false must read back false after truncate"
        );
        assert!(bools.value(13));
    }

    #[test]
    fn test_reserve_ensures_len_plus_additional() {
        // This test documents the fix for the bug where reserve was incorrectly
        // calculating additional bytes from capacity instead of len.

        let mut bits = BitBufferMut::with_capacity(10);
        assert_eq!(bits.len(), 0);

        bits.reserve(100);

        // Should have capacity for at least len + 100 = 0 + 100 = 100 bits.
        assert!(bits.capacity() >= 100);

        bits.append_n(true, 50);
        assert_eq!(bits.len(), 50);

        bits.reserve(100);

        // Should have capacity for at least len + 100 = 50 + 100 = 150 bits.
        assert!(bits.capacity() >= 150);
    }

    #[test]
    fn test_with_offset_zero() {
        // Test basic operations when offset is 0
        let buf = BufferMut::zeroed(2);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 0, 16);

        // Set some bits
        bit_buf.set(0);
        bit_buf.set(7);
        bit_buf.set(8);
        bit_buf.set(15);

        // Verify values
        assert!(bit_buf.value(0));
        assert!(bit_buf.value(7));
        assert!(bit_buf.value(8));
        assert!(bit_buf.value(15));
        assert!(!bit_buf.value(1));
        assert!(!bit_buf.value(9));

        // Verify underlying bytes
        assert_eq!(bit_buf.as_slice()[0], 0b10000001);
        assert_eq!(bit_buf.as_slice()[1], 0b10000001);
    }

    #[test]
    fn test_with_offset_within_byte() {
        // Test operations with offset=3 (within first byte)
        let buf = buffer_mut![0b11111111, 0b00000000, 0b00000000];
        let mut bit_buf = BitBufferMut::from_buffer(buf, 3, 10);

        // Initially, bits 3-7 from first byte are set (5 bits)
        // and bits 0-4 from second byte are unset (5 bits more)
        assert!(bit_buf.value(0)); // bit 3 of byte 0
        assert!(bit_buf.value(4)); // bit 7 of byte 0
        assert!(!bit_buf.value(5)); // bit 0 of byte 1

        // Set a bit in the second byte's range
        bit_buf.set(7);
        assert!(bit_buf.value(7));

        // Unset a bit in the first byte's range
        bit_buf.unset(0);
        assert!(!bit_buf.value(0));
    }

    #[test]
    fn test_with_offset_byte_boundary() {
        // Test operations with offset=8 (exactly one byte)
        let buf = buffer_mut![0xFF, 0x00, 0xFF];
        let mut bit_buf = BitBufferMut::from_buffer(buf, 8, 16);

        // Buffer starts at byte 1, so all bits should be unset initially
        for i in 0..8 {
            assert!(!bit_buf.value(i));
        }
        // Next byte has all bits set
        for i in 8..16 {
            assert!(bit_buf.value(i));
        }

        // Set some bits
        bit_buf.set(0);
        bit_buf.set(3);
        assert!(bit_buf.value(0));
        assert!(bit_buf.value(3));
    }

    #[test]
    fn test_with_large_offset() {
        // Test with offset=13 (one byte + 5 bits)
        let buf = buffer_mut![0xFF, 0xFF, 0xFF, 0xFF];
        let mut bit_buf = BitBufferMut::from_buffer(buf, 13, 10);

        // All bits should initially be set
        for i in 0..10 {
            assert!(bit_buf.value(i));
        }

        // Unset some bits
        bit_buf.unset(0);
        bit_buf.unset(5);
        bit_buf.unset(9);

        assert!(!bit_buf.value(0));
        assert!(bit_buf.value(1));
        assert!(!bit_buf.value(5));
        assert!(!bit_buf.value(9));
    }

    #[test]
    fn test_append_with_offset() {
        // Create buffer with offset
        let buf = buffer_mut![0b11100000]; // First 3 bits unset, last 5 set
        let mut bit_buf = BitBufferMut::from_buffer(buf, 3, 0); // Start at bit 3, len=0

        // Append some bits
        bit_buf.append(false); // Should use bit 3
        bit_buf.append(true); // Should use bit 4
        bit_buf.append(true); // Should use bit 5

        assert_eq!(bit_buf.len(), 3);
        assert!(!bit_buf.value(0));
        assert!(bit_buf.value(1));
        assert!(bit_buf.value(2));
    }

    #[test]
    fn test_append_n_with_offset_crossing_boundary() {
        // Create buffer with offset that will cross byte boundary when appending
        let buf = BufferMut::zeroed(4);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 5, 0);

        // Append enough bits to cross into next byte
        bit_buf.append_n(true, 10); // 5 bits left in first byte, then 5 in second

        assert_eq!(bit_buf.len(), 10);
        for i in 0..10 {
            assert!(bit_buf.value(i));
        }

        // Verify the underlying bytes
        // Bits 5-7 of byte 0 should be set (3 bits)
        // Bits 0-6 of byte 1 should be set (7 bits)
        assert_eq!(bit_buf.as_slice()[0], 0b11100000);
        assert_eq!(bit_buf.as_slice()[1], 0b01111111);
    }

    #[test]
    fn test_truncate_with_offset() {
        let buf = buffer_mut![0xFF, 0xFF];
        let mut bit_buf = BitBufferMut::from_buffer(buf, 4, 12);

        assert_eq!(bit_buf.len(), 12);

        // Truncate to 8 bits
        bit_buf.truncate(8);
        assert_eq!(bit_buf.len(), 8);

        // Truncate to 3 bits
        bit_buf.truncate(3);
        assert_eq!(bit_buf.len(), 3);

        // Truncating to larger length should be no-op
        bit_buf.truncate(10);
        assert_eq!(bit_buf.len(), 3);
    }

    #[test]
    fn test_capacity_with_offset() {
        // Use exact buffer size to test capacity calculation
        let buf = buffer_mut![0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; // Exactly 10 bytes = 80 bits
        let bit_buf = BitBufferMut::from_buffer(buf, 5, 0);

        // Capacity should be at least buffer length minus offset
        // (may be more due to allocator rounding)
        assert!(bit_buf.capacity() >= 75);
        // And should account for offset
        assert_eq!(bit_buf.capacity() % 8, (80 - 5) % 8);
    }

    #[test]
    fn test_reserve_with_offset() {
        // Use exact buffer to test reserve
        let buf = buffer_mut![0, 0]; // Exactly 2 bytes = 16 bits
        let mut bit_buf = BitBufferMut::from_buffer(buf, 3, 0);

        // Current capacity should be at least 13 bits (16 - 3)
        let initial_capacity = bit_buf.capacity();
        assert!(initial_capacity >= 13);

        // Reserve 20 more bits (need total of offset 3 + len 0 + additional 20 = 23 bits)
        bit_buf.reserve(20);

        // Should now have at least 20 bits of capacity
        assert!(bit_buf.capacity() >= 20);
    }

    #[test]
    fn test_freeze_with_offset() {
        let buf = buffer_mut![0b11110000, 0b00001111];
        let mut bit_buf = BitBufferMut::from_buffer(buf, 4, 8);

        // Set some bits
        bit_buf.set(0);
        bit_buf.set(7);

        // Freeze and verify offset is preserved
        let frozen = bit_buf.freeze();
        assert_eq!(frozen.offset(), 4);
        assert_eq!(frozen.len(), 8);

        // Verify values through frozen buffer
        assert!(frozen.value(0));
        assert!(frozen.value(7));
    }

    #[test]
    fn append_after_clear_reads_back_false() {
        // `clear` must not leave stale set bits behind: `append_false` and `append_buffer`
        // rely on bits beyond `len` being zero.
        let mut bools = BitBufferMut::new_set(16);
        bools.clear();
        bools.append_false();
        bools.append_buffer(&crate::BitBuffer::new_unset(8));

        let bools = bools.freeze();
        assert_eq!(bools.len(), 9);
        assert_eq!(bools.true_count(), 0);
    }

    #[test]
    fn test_append_buffer_after_truncate() {
        // Truncating leaves stale set bits in the last partial byte; an append after that
        // must overwrite them rather than OR into them.
        let mut buf = BitBufferMut::new_set(16);
        buf.truncate(3);
        buf.append_buffer(&crate::BitBuffer::new_unset(8));

        let frozen = buf.freeze();
        assert_eq!(frozen.len(), 11);
        for i in 0..3 {
            assert!(frozen.value(i), "bit {i} should be set");
        }
        for i in 3..11 {
            assert!(!frozen.value(i), "bit {i} should be unset");
        }
    }

    #[rstest]
    #[case::both_aligned(0, 0)]
    #[case::dst_unaligned(3, 0)]
    #[case::src_unaligned(0, 5)]
    #[case::mismatched(3, 5)]
    #[case::equal_nonzero(5, 5)]
    fn test_append_buffer_long(#[case] dst_prefix: usize, #[case] src_start: usize) {
        // Exercise every alignment combination across many words.
        let source = crate::BitBuffer::from_iter((0..301).map(|i| i % 3 == 0));
        let source = source.slice(src_start..301);

        let mut dest = BitBufferMut::with_capacity(512);
        dest.append_n(true, dst_prefix);
        dest.append_buffer(&source);

        assert_eq!(dest.len(), dst_prefix + source.len());
        for i in 0..dst_prefix {
            assert!(dest.value(i), "prefix bit {i}");
        }
        for i in 0..source.len() {
            assert_eq!(dest.value(dst_prefix + i), source.value(i), "bit {i}");
        }
    }

    #[test]
    fn test_append_buffer_with_offsets() {
        // Create source buffer with offset
        let source = bitbuffer![false, false, true, true, false, true];

        // Create destination buffer with offset
        let buf = BufferMut::zeroed(4);
        let mut dest = BitBufferMut::from_buffer(buf, 3, 0);

        // Append 2 initial bits
        dest.append(true);
        dest.append(false);

        // Append the source buffer
        dest.append_buffer(&source);

        assert_eq!(dest.len(), 8);
        assert!(dest.value(0)); // Our first append
        assert!(!dest.value(1)); // Our second append
        assert!(!dest.value(2)); // From source[0]
        assert!(!dest.value(3)); // From source[1]
        assert!(dest.value(4)); // From source[2]
        assert!(dest.value(5)); // From source[3]
        assert!(!dest.value(6)); // From source[4]
        assert!(dest.value(7)); // From source[5]
    }

    #[test]
    fn test_set_unset_unchecked_with_offset() {
        let buf = BufferMut::zeroed(3);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 7, 10);

        unsafe {
            bit_buf.set_unchecked(0);
            bit_buf.set_unchecked(5);
            bit_buf.set_unchecked(9);
        }

        assert!(bit_buf.value(0));
        assert!(bit_buf.value(5));
        assert!(bit_buf.value(9));

        unsafe {
            bit_buf.unset_unchecked(5);
        }

        assert!(!bit_buf.value(5));
    }

    #[test]
    fn test_value_unchecked_with_offset() {
        let buf = buffer_mut![0b11110000, 0b00001111];
        let bit_buf = BitBufferMut::from_buffer(buf, 4, 8);

        unsafe {
            // First 4 bits of logical buffer come from bits 4-7 of first byte (all 1s)
            assert!(bit_buf.value_unchecked(0));
            assert!(bit_buf.value_unchecked(3));

            // Next 4 bits come from bits 0-3 of second byte (all 1s)
            assert!(bit_buf.value_unchecked(4));
            assert!(bit_buf.value_unchecked(7));
        }
    }

    #[test]
    fn test_append_alternating_with_offset() {
        let buf = BufferMut::zeroed(4);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 2, 0);

        // Append alternating pattern across byte boundaries
        for i in 0..20 {
            bit_buf.append(i % 2 == 0);
        }

        assert_eq!(bit_buf.len(), 20);
        for i in 0..20 {
            assert_eq!(bit_buf.value(i), i % 2 == 0);
        }
    }

    #[test]
    fn test_new_set_new_unset() {
        let set_buf = bitbuffer_mut![true; 10];
        let unset_buf = bitbuffer_mut![false; 10];

        for i in 0..10 {
            assert!(set_buf.value(i));
            assert!(!unset_buf.value(i));
        }

        assert_eq!(set_buf.len(), 10);
        assert_eq!(unset_buf.len(), 10);
    }

    #[test]
    fn test_append_n_false_with_offset() {
        let buf = BufferMut::zeroed(4);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 5, 0);

        bit_buf.append_n(false, 15);

        assert_eq!(bit_buf.len(), 15);
        for i in 0..15 {
            assert!(!bit_buf.value(i));
        }
    }

    #[test]
    fn test_append_n_true_with_offset() {
        let buf = BufferMut::zeroed(4);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 5, 0);

        bit_buf.append_n(true, 15);

        assert_eq!(bit_buf.len(), 15);
        for i in 0..15 {
            assert!(bit_buf.value(i));
        }
    }

    #[test]
    fn test_mixed_operations_with_offset() {
        // Complex test combining multiple operations with offset
        let buf = BufferMut::zeroed(5);
        let mut bit_buf = BitBufferMut::from_buffer(buf, 3, 0);

        // Append some bits
        bit_buf.append_n(true, 5);
        bit_buf.append_n(false, 3);
        bit_buf.append(true);

        assert_eq!(bit_buf.len(), 9);

        // Set and unset
        bit_buf.set(6); // Was false, now true
        bit_buf.unset(2); // Was true, now false

        // Verify
        assert!(bit_buf.value(0));
        assert!(bit_buf.value(1));
        assert!(!bit_buf.value(2)); // Unset
        assert!(bit_buf.value(3));
        assert!(bit_buf.value(4));
        assert!(!bit_buf.value(5));
        assert!(bit_buf.value(6)); // Set
        assert!(!bit_buf.value(7));
        assert!(bit_buf.value(8));

        // Truncate
        bit_buf.truncate(6);
        assert_eq!(bit_buf.len(), 6);

        // Freeze and verify offset preserved
        let frozen = bit_buf.freeze();
        assert_eq!(frozen.offset(), 3);
        assert_eq!(frozen.len(), 6);
    }

    #[test]
    fn test_from_iterator_with_incorrect_size_hint() {
        // This test catches a bug where FromIterator assumed the upper bound
        // from size_hint was accurate. The iterator contract allows the actual
        // count to exceed the upper bound, which could cause UB if we used
        // append_unchecked beyond the allocated capacity.

        // Custom iterator that lies about its size hint.
        struct LyingIterator {
            values: Vec<bool>,
            index: usize,
        }

        impl Iterator for LyingIterator {
            type Item = bool;

            fn next(&mut self) -> Option<Self::Item> {
                (self.index < self.values.len()).then(|| {
                    let val = self.values[self.index];
                    self.index += 1;
                    val
                })
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                // Deliberately return an incorrect upper bound that's smaller
                // than the actual number of elements we'll yield.
                let remaining = self.values.len() - self.index;
                let lower = remaining.min(5); // Correct lower bound (but capped).
                let upper = Some(5); // Incorrect upper bound - we actually have more!
                (lower, upper)
            }
        }

        // Create an iterator that claims to have at most 5 elements but actually has 10.
        let lying_iter = LyingIterator {
            values: vec![
                true, false, true, false, true, false, true, false, true, false,
            ],
            index: 0,
        };

        // Collect the iterator. This would cause UB in the old implementation
        // if it trusted the upper bound and used append_unchecked beyond capacity.
        let bit_buf: BitBufferMut = lying_iter.collect();

        // Verify all 10 elements were collected correctly.
        assert_eq!(bit_buf.len(), 10);
        for i in 0..10 {
            assert_eq!(bit_buf.value(i), i % 2 == 0);
        }
    }

    /// The bound has to cover the offset as well as the length, matching
    /// `BitBuffer::new_with_offset`. One byte backs eight bits, so an offset of one leaves room
    /// for seven.
    #[rstest]
    #[case(0, 8)]
    #[case(1, 7)]
    #[case(7, 1)]
    #[case(8, 0)]
    fn from_buffer_accepts_offset_plus_len_within_the_buffer(
        #[case] offset: usize,
        #[case] len: usize,
    ) {
        let bits = BitBufferMut::from_buffer(buffer_mut![0u8; 1], offset, len);
        assert_eq!(bits.len(), len);
    }

    #[rstest]
    #[case::offset_pushes_past_the_end(1, 8)]
    #[case::offset_alone_past_the_end(9, 0)]
    #[case::len_alone_past_the_end(0, 9)]
    #[should_panic(expected = "is too short for offset")]
    fn from_buffer_rejects_offset_plus_len_past_the_buffer(
        #[case] offset: usize,
        #[case] len: usize,
    ) {
        BitBufferMut::from_buffer(buffer_mut![0u8; 1], offset, len);
    }

    /// `BitPackedArray` passes a whole-chunk offset, so an offset far above eight is legitimate
    /// as long as the buffer backs it.
    #[test]
    fn from_buffer_allows_offsets_beyond_one_byte() {
        let bits = BitBufferMut::from_buffer(buffer_mut![0u8; 128], 1000, 24);
        assert_eq!(bits.len(), 24);
    }

    /// Saturating arithmetic keeps a huge offset from wrapping into an accepted bound.
    #[test]
    #[should_panic(expected = "is too short for offset")]
    fn from_buffer_does_not_wrap_on_a_huge_offset() {
        BitBufferMut::from_buffer(buffer_mut![0u8; 1], usize::MAX, 8);
    }

    #[test]
    fn test_append_false_clears_dirty_trailing_bits() {
        let mut from_new_set = BitBufferMut::new_set(5);
        from_new_set.append_false();
        from_new_set.append_true();
        from_new_set.append_false();
        assert_eq!(
            from_new_set.freeze(),
            bitbuffer![true, true, true, true, true, false, true, false]
        );

        let mut from_not = !BitBufferMut::new_unset(5);
        from_not.append_false();
        assert_eq!(
            from_not.freeze(),
            bitbuffer![true, true, true, true, true, false]
        );

        let mut from_buf_unaligned = BitBufferMut::from_buffer(buffer_mut![0xFF, 0xFF], 0, 5);
        from_buf_unaligned.append_false();
        assert_eq!(
            from_buf_unaligned.freeze(),
            bitbuffer![true, true, true, true, true, false]
        );

        let mut from_buf_aligned = BitBufferMut::from_buffer(buffer_mut![0xFF, 0xFF], 0, 8);
        from_buf_aligned.append_false();
        assert_eq!(
            from_buf_aligned.freeze(),
            bitbuffer![true, true, true, true, true, true, true, true, false]
        );

        let mut from_try_into_mut = crate::BitBuffer::new_set(5).try_into_mut().unwrap();
        from_try_into_mut.append_false();
        assert_eq!(
            from_try_into_mut.freeze(),
            bitbuffer![true, true, true, true, true, false]
        );

        let mut from_copy_from = BitBufferMut::copy_from(&crate::BitBuffer::new_set(5));
        from_copy_from.append_false();
        assert_eq!(
            from_copy_from.freeze(),
            bitbuffer![true, true, true, true, true, false]
        );

        let mut dirtied_via_mut_slice = BitBufferMut::new_unset(3);
        dirtied_via_mut_slice.as_mut_slice().fill(0xFF);
        dirtied_via_mut_slice.append_false();
        dirtied_via_mut_slice.append_true();
        assert_eq!(
            dirtied_via_mut_slice.freeze(),
            bitbuffer![true, true, true, false, true]
        );
    }

    #[test]
    fn test_bitbuffer_mut_single_literal_macro() {
        let mut zero: BitBufferMut = bitbuffer_mut![0];
        let mut one: BitBufferMut = bitbuffer_mut![1];
        zero.append_true();
        one.append_false();
        assert_eq!(zero.freeze(), bitbuffer![false, true]);
        assert_eq!(one.freeze(), bitbuffer![true, false]);
    }
}
