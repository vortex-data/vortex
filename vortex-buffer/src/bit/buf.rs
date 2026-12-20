// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::convert::Infallible;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result as FmtResult;
use std::ops::BitAnd;
use std::ops::BitOr;
use std::ops::BitXor;
use std::ops::Not;
use std::ops::RangeBounds;

use crate::Alignment;
use crate::BitBufferMeta;
use crate::BitBufferMut;
use crate::Buffer;
use crate::BufferAllocatorRef;
use crate::BufferMut;
use crate::ByteBuffer;
use crate::bit::BitChunks;
use crate::bit::BitIndexIterator;
use crate::bit::BitIterator;
use crate::bit::BitSliceIterator;
use crate::bit::UnalignedBitChunk;
use crate::bit::collect_bool_word;
use crate::bit::count_ones::count_ones;
use crate::bit::get_bit_unchecked;
use crate::bit::ops::bitwise_binary_op;
use crate::bit::ops::bitwise_binary_op_both_owned;
use crate::bit::ops::bitwise_binary_op_lhs_owned;
use crate::bit::ops::bitwise_unary_op;
use crate::bit::ops::bitwise_unary_op_copy;
use crate::bit::select::bit_select;
use crate::bit::select::bit_select_unset;

/// An immutable bitset stored as a packed byte buffer.
#[derive(Debug, Clone, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "BitBufferSerde"))]
pub struct BitBuffer {
    buffer: ByteBuffer,
    /// Represents the offset of the bit buffer into the first byte.
    ///
    /// This is always less than 8 (for when the bit buffer is not aligned to a byte).
    offset: usize,
    len: usize,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(rename = "BitBuffer")]
struct BitBufferSerde {
    buffer: ByteBuffer,
    offset: usize,
    len: usize,
}

#[cfg(feature = "serde")]
impl TryFrom<BitBufferSerde> for BitBuffer {
    type Error = String;

    fn try_from(raw: BitBufferSerde) -> Result<Self, Self::Error> {
        if raw.offset >= 8 {
            return Err(format!("BitBuffer offset must be < 8, got {}", raw.offset));
        }
        let end_bit = raw
            .offset
            .checked_add(raw.len)
            .ok_or_else(|| "BitBuffer offset + len overflow".to_string())?;
        let available_bits = raw
            .buffer
            .len()
            .checked_mul(8)
            .ok_or_else(|| "BitBuffer byte length * 8 overflow".to_string())?;
        if end_bit > available_bits {
            return Err(format!(
                "ByteBuffer (len={}) not large enough to back BitBuffer with offset {} and len {}",
                raw.buffer.len(),
                raw.offset,
                raw.len
            ));
        }
        Ok(Self {
            buffer: raw.buffer.aligned(Alignment::none()),
            offset: raw.offset,
            len: raw.len,
        })
    }
}

const LIMIT_LEN: usize = 16;
impl Display for BitBuffer {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let limit = f.precision().unwrap_or(LIMIT_LEN);
        let buf: Vec<bool> = self.into_iter().take(limit).collect();
        f.debug_struct("BitBuffer")
            .field("len", &self.len)
            .field("buffer", &buf)
            .finish()
    }
}

impl PartialEq for BitBuffer {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }

        if self.len == 0 {
            return true;
        }

        // Fast path: both byte-aligned and same length — direct byte comparison.
        if self.offset == 0 && other.offset == 0 {
            let full_bytes = self.len / 8;
            let self_bytes = &self.buffer.as_slice()[..full_bytes];
            let other_bytes = &other.buffer.as_slice()[..full_bytes];
            if self_bytes != other_bytes {
                return false;
            }
            // Compare remaining bits in the last partial byte.
            let rem = self.len % 8;
            if rem != 0 {
                let mask = (1u8 << rem) - 1;
                let a = self.buffer.as_slice()[full_bytes] & mask;
                let b = other.buffer.as_slice()[full_bytes] & mask;
                return a == b;
            }
            return true;
        }

        self.chunks()
            .iter_padded()
            .zip(other.chunks().iter_padded())
            .all(|(a, b)| a == b)
    }
}

impl BitBuffer {
    /// Create a new `BoolBuffer` backed by a [`ByteBuffer`] with `len` bits in view.
    ///
    /// Panics if the buffer is not large enough to hold `len` bits.
    #[inline]
    pub fn new(buffer: ByteBuffer, len: usize) -> Self {
        assert!(
            len.div_ceil(8) <= buffer.len(),
            "provided ByteBuffer not large enough to back BoolBuffer with len {len}"
        );

        // BitBuffers make no assumptions on byte alignment, so we strip any alignment.
        let buffer = buffer.aligned(Alignment::none());

        Self {
            buffer,
            len,
            offset: 0,
        }
    }

    /// Create a new `BoolBuffer` backed by a [`ByteBuffer`] with `len` bits in view, starting at
    /// the given `offset` (in bits).
    ///
    /// Panics if the buffer is not large enough to hold `len` bits after the offset.
    #[inline]
    pub fn new_with_offset(buffer: ByteBuffer, len: usize, offset: usize) -> Self {
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end.div_ceil(8) <= buffer.len()),
            "provided ByteBuffer (len={}) not large enough to back BoolBuffer with offset {offset} len {len}",
            buffer.len()
        );

        // BitBuffers make no assumptions on byte alignment, so we strip any alignment.
        let buffer = buffer.aligned(Alignment::none());

        // Slice the buffer to ensure the offset is within the first byte
        let byte_offset = offset / 8;
        let offset = offset % 8;
        let buffer = if byte_offset != 0 {
            buffer.slice(byte_offset..)
        } else {
            buffer
        };

        Self {
            buffer,
            offset,
            len,
        }
    }

    /// Create a new `BoolBuffer` of length `len` where all bits are set (true).
    #[inline]
    pub fn new_set(len: usize) -> Self {
        Self::new_set_in(len, BufferAllocatorRef::statically_allocated())
    }

    /// Create a set bit buffer with the provided allocator.
    #[inline]
    pub fn new_set_in(len: usize, allocator: BufferAllocatorRef) -> Self {
        let words = len.div_ceil(8);
        let buffer = Buffer::full_in(0xFF, words, allocator);

        Self {
            buffer,
            len,
            offset: 0,
        }
    }

    /// Create a new `BoolBuffer` of length `len` where all bits are unset (false).
    #[inline]
    pub fn new_unset(len: usize) -> Self {
        Self::new_unset_in(len, BufferAllocatorRef::statically_allocated())
    }

    /// Create an unset bit buffer with the provided allocator.
    #[inline]
    pub fn new_unset_in(len: usize, allocator: BufferAllocatorRef) -> Self {
        let words = len.div_ceil(8);
        let buffer = Buffer::zeroed_in(words, allocator);

        Self {
            buffer,
            len,
            offset: 0,
        }
    }

    /// Create a bit buffer of `len` with `indices` set as true.
    pub fn from_indices(len: usize, indices: impl IntoIterator<Item = usize>) -> BitBuffer {
        BitBufferMut::from_indices(len, indices).freeze()
    }

    /// Create a new empty `BitBuffer`.
    #[inline]
    pub fn empty() -> Self {
        Self::new_set(0)
    }

    /// Create a new `BitBuffer` of length `len` where all bits are set to `value`.
    #[inline]
    pub fn full(value: bool, len: usize) -> Self {
        Self::full_in(value, len, BufferAllocatorRef::statically_allocated())
    }

    /// Create a full bit buffer with the provided allocator.
    #[inline]
    pub fn full_in(value: bool, len: usize, allocator: BufferAllocatorRef) -> Self {
        if value {
            Self::new_set_in(len, allocator)
        } else {
            Self::new_unset_in(len, allocator)
        }
    }

    /// Collects `len` Boolean values from `f` into a packed [`BitBuffer`].
    ///
    /// Calls `f` exactly once for each index in `0..len`, in order.
    ///
    /// # Code generation
    ///
    /// The word loop fills a `[bool; 64]` with predicate results and packs it into one word.
    /// On x86-64 the pack is an inline vector comparison. For simple predicates, LLVM can
    /// vectorize the fill and eliminate the temporary array.
    ///
    /// # Performance
    ///
    /// `collect_bool_words_inline` and `collect_bool_words_with` can inline into the caller, so LLVM
    /// sees `f` and the fill loop together. A retained bounds check inside `f`
    /// can prevent vectorization. A caller that proves `len <= values.len()` can use
    /// `unsafe { *values.get_unchecked(i) }` because this method only passes indices in `0..len`.
    ///
    /// Use this method for general predicates. Use [`Self::collect_bool_multiversioned`] only for
    /// the specialized predicates described there.
    #[inline]
    pub fn collect_bool<F: FnMut(usize) -> bool>(len: usize, f: F) -> Self {
        BitBufferMut::collect_bool(len, f).freeze()
    }

    /// Collects predicate results with the provided allocator.
    #[inline]
    pub fn collect_bool_in<F: FnMut(usize) -> bool>(
        len: usize,
        f: F,
        allocator: BufferAllocatorRef,
    ) -> Self {
        BitBufferMut::collect_bool_in(len, f, allocator).freeze()
    }

    /// Collects Boolean values with a fill-and-pack loop selected for the current CPU.
    ///
    /// This has the same callback contract as [`Self::collect_bool`]. On x86-64,
    /// the CPU selects an AVX-512BW, AVX2, SSE2, or portable loop. Each wider version is a
    /// `#[target_feature]` function, so Rust cannot inline it into a caller compiled without those
    /// features.
    /// On AVX-512, LLVM can expand comparison masks into bytes and compare the bytes again
    /// to recreate the mask. [LLVM issue #219235](https://github.com/llvm/llvm-project/issues/219235)
    /// tracks eliminating that round trip.
    ///
    /// Use this method only for a small, bounds-check-free predicate whose wider loop has been
    /// benchmarked. Use [`Self::collect_bool`] for general predicates.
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
        BitBufferMut::collect_bool_multiversioned_in(len, f, allocator).freeze()
    }

    /// Maps over each bit in this buffer, calling `f(index, bit_value)` and collecting results.
    ///
    /// This is more efficient than `collect_bool` when you need to read the current bit value,
    /// as it unpacks each u64 chunk only once rather than doing random access for each bit.
    pub fn map_cmp<F>(&self, mut f: F) -> Self
    where
        F: FnMut(usize, bool) -> bool,
    {
        let len = self.len;
        let mut buffer: BufferMut<u64> = BufferMut::with_capacity(len.div_ceil(64));

        let chunks_count = len / 64;
        let remainder = len % 64;
        let chunks = self.chunks();

        for (chunk_idx, src_chunk) in chunks.iter().enumerate() {
            let packed = collect_bool_word(64, |bit_idx| {
                let i = bit_idx + chunk_idx * 64;
                let bit_value = (src_chunk >> bit_idx) & 1 == 1;
                f(i, bit_value)
            });

            // SAFETY: Already allocated sufficient capacity
            unsafe { buffer.push_unchecked(packed) }
        }

        if remainder != 0 {
            let src_chunk = chunks.remainder_bits();
            let packed = collect_bool_word(remainder, |bit_idx| {
                let i = bit_idx + chunks_count * 64;
                let bit_value = (src_chunk >> bit_idx) & 1 == 1;
                f(i, bit_value)
            });

            // SAFETY: Already allocated sufficient capacity
            unsafe { buffer.push_unchecked(packed) }
        }

        let mut bytes = buffer.into_byte_buffer();
        bytes.truncate(len.div_ceil(8));

        Self {
            buffer: bytes.freeze(),
            offset: 0,
            len,
        }
    }

    /// Clear all bits in the buffer, preserving existing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.len = 0;
        self.offset = 0;
    }

    /// Get the logical length of this `BoolBuffer`.
    ///
    /// This may differ from the physical length of the backing buffer, for example if it was
    /// created using the `new_with_offset` constructor, or if it was sliced.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the `BoolBuffer` is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Offset of the start of the buffer in bits.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Get a reference to the underlying buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn inner(&self) -> &ByteBuffer {
        &self.buffer
    }

    /// Return the backing bytes for this bit buffer when its logical offset is byte-aligned.
    ///
    /// The returned slice contains exactly `self.len().div_ceil(8)` bytes. Bits past the logical
    /// length in the final byte are outside the buffer's logical range and should be ignored by
    /// callers.
    #[inline]
    pub fn byte_aligned_bytes(&self) -> Option<&[u8]> {
        if !self.offset.is_multiple_of(8) {
            return None;
        }

        let n_bytes = self.len.div_ceil(8);
        let start = self.offset / 8;
        let end = start + n_bytes;
        Some(&self.buffer.as_slice()[start..end])
    }

    /// Retrieve the value at the given index.
    ///
    /// Panics if the index is out of bounds.
    ///
    /// Please note for repeatedly calling this function, please prefer [`crate::get_bit`].
    #[inline]
    pub fn value(&self, index: usize) -> bool {
        assert!(index < self.len);
        unsafe { self.value_unchecked(index) }
    }

    /// Retrieve the value at the given index without bounds checking
    ///
    /// # SAFETY
    /// Caller must ensure that index is within the range of the buffer
    #[inline]
    pub unsafe fn value_unchecked(&self, index: usize) -> bool {
        unsafe { get_bit_unchecked(self.buffer.as_ptr(), index + self.offset) }
    }

    /// Create a new zero-copy slice of this BoolBuffer that begins at the `start` index and extends
    /// for `len` bits.
    ///
    /// Panics if the slice would extend beyond the end of the buffer.
    #[inline]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        let (byte_offset, meta) = BitBufferMeta::new(self.offset, self.len).slice(range);

        // Trim whole bytes off the front directly rather than going through `new_with_offset`,
        // which would slice (and re-clone) the clone we'd have to pass it.
        let buffer = if byte_offset != 0 {
            self.buffer.slice_unaligned(byte_offset..)
        } else {
            self.buffer.clone().aligned(Alignment::none())
        };

        Self {
            buffer,
            offset: meta.offset(),
            len: meta.len(),
        }
    }

    /// Slice any full bytes from the buffer, leaving the offset < 8.
    pub fn shrink_offset(self) -> Self {
        let word_start = self.offset / 8;
        let word_end = (self.offset + self.len).div_ceil(8);

        let buffer = self.buffer.slice(word_start..word_end);

        let bit_offset = self.offset % 8;
        let len = self.len;
        BitBuffer::new_with_offset(buffer, len, bit_offset)
    }

    /// Detaches the underlying byte buffer if it retains more backing slack than alignment
    /// padding or 25% of the visible byte span.
    ///
    /// Returns an empty unbacked buffer when `self.is_empty()`, and leaves tightly backed buffers
    /// unchanged.
    pub fn detach_if_oversized(self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let (offset, len, buffer) = self.shrink_offset().into_inner();
        BitBuffer::new_with_offset(buffer.detach_if_oversized(), len, offset)
    }

    /// Access chunks of the buffer aligned to 8 byte boundary as [prefix, \<full chunks\>, suffix]
    #[inline]
    pub fn unaligned_chunks(&self) -> UnalignedBitChunk<'_> {
        UnalignedBitChunk::new(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Access chunks of the underlying buffer as 8 byte chunks with a final trailer
    ///
    /// If you're performing operations on a single buffer, prefer [BitBuffer::unaligned_chunks]
    #[inline]
    pub fn chunks(&self) -> BitChunks<'_> {
        BitChunks::new(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Get the number of set bits in the buffer.
    #[inline]
    pub fn true_count(&self) -> usize {
        count_ones(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Get the number of set bits in the bit range `[start, end)`.
    ///
    /// Unlike `self.slice(start..end).true_count()`, this counts directly over the
    /// existing backing buffer without allocating or cloning a new [`BitBuffer`],
    /// making it cheap to call repeatedly over many small ranges.
    ///
    /// Panics if `start > end` or `end > len`.
    #[inline]
    pub fn count_range(&self, start: usize, end: usize) -> usize {
        assert!(start <= end, "start {start} exceeds end {end}");
        assert!(end <= self.len, "end {end} exceeds len {}", self.len);
        count_ones(self.buffer.as_slice(), self.offset + start, end - start)
    }

    /// Returns the position of the `nth` set bit (0-indexed).
    ///
    /// This is the "select" operation on a bitmap: given a rank `nth`, find
    /// which logical bit position holds that rank.
    ///
    /// Returns `None` if `nth` is greater than or equal to the number of set bits.
    #[inline]
    pub fn select(&self, nth: usize) -> Option<usize> {
        bit_select(self.buffer.as_slice(), self.offset, self.len, nth)
    }

    /// Returns the position of the `nth` unset bit (0-indexed).
    ///
    /// This is the "select0" operation, the counterpart of [`Self::select`] for unset bits:
    /// given a rank `nth` among the unset bits, find which logical bit position holds it.
    ///
    /// Returns `None` if `nth` is greater than or equal to the number of unset bits.
    #[inline]
    pub fn select_unset(&self, nth: usize) -> Option<usize> {
        bit_select_unset(self.buffer.as_slice(), self.offset, self.len, nth)
    }

    /// Returns the index of the last set bit, or `None` if every bit is unset.
    ///
    /// This scans from the end a word at a time, avoiding the full forward scan required by
    /// [`Self::select`] when selecting the final set bit.
    #[inline]
    pub fn last_set_index(&self) -> Option<usize> {
        let chunks = self.unaligned_chunks();
        let lead = chunks.lead_padding();
        let prefix_words = usize::from(chunks.prefix().is_some());

        if let Some(word) = chunks.suffix()
            && word != 0
        {
            let word_index = prefix_words + chunks.chunks().len();
            return Some(word_index * 64 + 63 - word.leading_zeros() as usize - lead);
        }

        for (index, &word) in chunks.chunks().iter().enumerate().rev() {
            if word != 0 {
                let word_index = prefix_words + index;
                return Some(word_index * 64 + 63 - word.leading_zeros() as usize - lead);
            }
        }

        chunks.prefix().filter(|word| *word != 0).map(|word| {
            debug_assert!(word.trailing_zeros() as usize >= lead);
            63 - word.leading_zeros() as usize - lead
        })
    }

    /// Get the number of unset bits in the buffer.
    #[inline]
    pub fn false_count(&self) -> usize {
        self.len - self.true_count()
    }

    /// Iterator over bits in the buffer
    #[inline]
    pub fn iter(&self) -> BitIterator<'_> {
        BitIterator::new(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Iterator over set indices of the underlying buffer
    #[inline]
    pub fn set_indices(&self) -> BitIndexIterator<'_> {
        BitIndexIterator::new(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Iterator over set slices of the underlying buffer
    #[inline]
    pub fn set_slices(&self) -> BitSliceIterator<'_> {
        BitSliceIterator::new(self.buffer.as_slice(), self.offset, self.len)
    }

    /// Invoke `f(index)` for every set bit, in ascending order, processing a `u64`
    /// word at a time.
    ///
    /// This is the fast way to "do something for each set bit": it skips all-zero
    /// words, fast-paths all-one words, and walks the remaining bits with
    /// `trailing_zeros`. Prefer it over `for i in 0..len { if buf.value(i) { f(i) } }`
    /// (which pays a branch per element) and over collecting [`Self::set_indices`]
    /// (whose per-`next` iterator state does not inline as well).
    #[inline]
    pub fn for_each_set_index<F: FnMut(usize)>(&self, mut f: F) {
        let Ok(()) = self.try_for_each_set_index(|index| {
            f(index);
            Ok::<_, Infallible>(())
        });
    }

    /// Fallible variant of [`for_each_set_index`](Self::for_each_set_index).
    ///
    /// Stops and returns the first error from `f`.
    #[inline]
    pub fn try_for_each_set_index<E, F>(&self, f: F) -> Result<(), E>
    where
        F: FnMut(usize) -> Result<(), E>,
    {
        self.try_for_each_index::<false, E, F>(f)
    }

    /// Invoke `f(index)` for every unset bit, in ascending order, processing a `u64` word at a
    /// time.
    ///
    /// This is the counterpart of [`for_each_set_index`](Self::for_each_set_index) for unset bits.
    #[inline]
    pub fn for_each_unset_index<F: FnMut(usize)>(&self, mut f: F) {
        let Ok(()) = self.try_for_each_index::<true, _, _>(|index| {
            f(index);
            Ok::<_, Infallible>(())
        });
    }

    /// The scan behind [`try_for_each_set_index`](Self::try_for_each_set_index). With `UNSET`,
    /// each word is inverted as it is read, so the same scan visits the unset bits instead.
    #[inline]
    fn try_for_each_index<const UNSET: bool, E, F>(&self, mut f: F) -> Result<(), E>
    where
        F: FnMut(usize) -> Result<(), E>,
    {
        let mut base = 0usize;
        for word in self.chunks().iter_padded() {
            let word = if UNSET {
                // The last word is zero padded past `len`. Setting the padding before inverting
                // keeps it from being visited.
                let held = self.len - base;
                let padding = if held < 64 { u64::MAX << held } else { 0 };
                !(word | padding)
            } else {
                word
            };
            if word == u64::MAX {
                for k in 0..64 {
                    f(base + k)?;
                }
            } else {
                let mut w = word;
                while w != 0 {
                    f(base + w.trailing_zeros() as usize)?;
                    w &= w - 1;
                }
            }
            base += 64;
        }

        Ok(())
    }

    /// Return the logical bits packed from offset zero, sharing storage when byte-aligned.
    pub fn sliced(&self) -> Self {
        if self.offset == 0 {
            return Self::new(self.buffer.slice(..self.len.div_ceil(8)), self.len);
        }

        let mut packed = BitBufferMut::with_capacity(self.len);
        packed.append_buffer(self);
        packed.freeze()
    }
}

// Conversions

impl BitBuffer {
    /// Returns the offset, len and underlying buffer.
    #[inline]
    pub fn into_inner(self) -> (usize, usize, ByteBuffer) {
        (self.offset, self.len, self.buffer)
    }

    /// Attempt to convert this `BitBuffer` into a mutable version.
    #[inline]
    pub fn try_into_mut(self) -> Result<BitBufferMut, Self> {
        match self.buffer.try_into_mut() {
            Ok(buffer) => Ok(BitBufferMut::from_buffer(buffer, self.offset, self.len)),
            Err(buffer) => Err(BitBuffer::new_with_offset(buffer, self.len, self.offset)),
        }
    }
}

impl From<&[bool]> for BitBuffer {
    fn from(value: &[bool]) -> Self {
        BitBufferMut::from(value).freeze()
    }
}

impl From<Vec<bool>> for BitBuffer {
    fn from(value: Vec<bool>) -> Self {
        BitBufferMut::from(value).freeze()
    }
}

impl FromIterator<bool> for BitBuffer {
    #[inline]
    fn from_iter<T: IntoIterator<Item = bool>>(iter: T) -> Self {
        BitBufferMut::from_iter(iter).freeze()
    }
}

impl BitOr for BitBuffer {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        bitwise_binary_op_both_owned(self, rhs, |a, b| a | b)
    }
}

impl BitOr for &BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        bitwise_binary_op(self, rhs, |a, b| a | b)
    }
}

impl BitOr<&BitBuffer> for BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitor(self, rhs: &BitBuffer) -> Self::Output {
        bitwise_binary_op_lhs_owned(self, rhs, |a, b| a | b)
    }
}

impl BitAnd for &BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        bitwise_binary_op(self, rhs, |a, b| a & b)
    }
}

impl BitAnd<BitBuffer> for &BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitand(self, rhs: BitBuffer) -> Self::Output {
        self.bitand(&rhs)
    }
}

impl BitAnd<&BitBuffer> for BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitand(self, rhs: &BitBuffer) -> Self::Output {
        bitwise_binary_op_lhs_owned(self, rhs, |a, b| a & b)
    }
}

impl BitAnd<BitBuffer> for BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitand(self, rhs: BitBuffer) -> Self::Output {
        bitwise_binary_op_both_owned(self, rhs, |a, b| a & b)
    }
}

impl Not for &BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn not(self) -> Self::Output {
        // Allocate directly rather than clone+try_into_mut, which always fails
        // since the clone shares the Arc with the original reference.
        bitwise_unary_op_copy(self, |a| !a)
    }
}

impl Not for BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn not(self) -> Self::Output {
        bitwise_unary_op(self, |a| !a)
    }
}

impl BitXor for &BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self::Output {
        bitwise_binary_op(self, rhs, |a, b| a ^ b)
    }
}

impl BitXor<&BitBuffer> for BitBuffer {
    type Output = BitBuffer;

    #[inline]
    fn bitxor(self, rhs: &BitBuffer) -> Self::Output {
        bitwise_binary_op_lhs_owned(self, rhs, |a, b| a ^ b)
    }
}

impl BitBuffer {
    /// Create a new BitBuffer by performing a bitwise AND NOT operation between two BitBuffers.
    ///
    /// This operation is sufficiently common that we provide a dedicated method for it avoid
    /// making two passes over the data.
    pub fn bitand_not(&self, rhs: &BitBuffer) -> BitBuffer {
        bitwise_binary_op(self, rhs, |a, b| a & !b)
    }

    /// Owned variant of [`bitand_not`](Self::bitand_not) that can mutate in-place when possible.
    pub fn into_bitand_not(self, rhs: &BitBuffer) -> BitBuffer {
        bitwise_binary_op_lhs_owned(self, rhs, |a, b| a & !b)
    }

    /// Iterate through bits in a buffer.
    ///
    /// # Arguments
    ///
    /// * `f` - Callback function taking (bit_index, is_set)
    ///
    /// # Panics
    ///
    /// Panics if the range is outside valid bounds of the buffer.
    #[inline]
    pub fn iter_bits<F>(&self, mut f: F)
    where
        F: FnMut(usize, bool),
    {
        let total_bits = self.len;
        if total_bits == 0 {
            return;
        }

        // Process in 64-bit chunks for better ILP and fewer loop iterations.
        let chunks = self.chunks();
        let chunks_count = total_bits / 64;
        let remainder = total_bits % 64;

        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let base = chunk_idx * 64;
            for bit_idx in 0..64 {
                f(base + bit_idx, (chunk >> bit_idx) & 1 == 1);
            }
        }

        if remainder != 0 {
            let rem_chunk = chunks.remainder_bits();
            let base = chunks_count * 64;
            for bit_idx in 0..remainder {
                f(base + bit_idx, (rem_chunk >> bit_idx) & 1 == 1);
            }
        }
    }
}

impl<'a> IntoIterator for &'a BitBuffer {
    type Item = bool;
    type IntoIter = BitIterator<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use std::iter::repeat_n;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;
    use vortex_error::VortexResult;

    use crate::Alignment;
    use crate::ByteBuffer;
    use crate::bit::BitBuffer;
    use crate::buffer;

    fn random_bits(len: usize, seed: u64) -> Vec<bool> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..len).map(|_| rng.random_bool(0.5)).collect()
    }

    fn padded_slice(bits: &[bool], offset: usize) -> BitBuffer {
        BitBuffer::from_iter(
            repeat_n(true, offset)
                .chain(bits.iter().copied())
                .chain(repeat_n(true, 16)),
        )
        .slice(offset..offset + bits.len())
    }

    #[test]
    fn test_bool() {
        // Create a new Buffer<u64> of length 1024 where the 8th bit is set.
        let buffer: ByteBuffer = buffer![1 << 7; 1024];
        let bools = BitBuffer::new(buffer, 1024 * 8);

        // sanity checks
        assert_eq!(bools.len(), 1024 * 8);
        assert!(!bools.is_empty());
        assert_eq!(bools.true_count(), 1024);
        assert_eq!(bools.false_count(), 1024 * 7);

        // Check all the values
        for word in 0..1024 {
            for bit in 0..8 {
                if bit == 7 {
                    assert!(bools.value(word * 8 + bit));
                } else {
                    assert!(!bools.value(word * 8 + bit));
                }
            }
        }

        // Slice the buffer to create a new subset view.
        let sliced = bools.slice(64..72);

        // sanity checks
        assert_eq!(sliced.len(), 8);
        assert!(!sliced.is_empty());
        assert_eq!(sliced.true_count(), 1);
        assert_eq!(sliced.false_count(), 7);

        // Check all of the values like before
        for bit in 0..8 {
            if bit == 7 {
                assert!(sliced.value(bit));
            } else {
                assert!(!sliced.value(bit));
            }
        }
    }

    #[test]
    fn test_padded_equaltiy() {
        let buf1 = BitBuffer::new_set(64); // All bits set.
        let buf2 = BitBuffer::collect_bool(64, |x| x < 32); // First half set, other half unset.

        for i in 0..32 {
            assert_eq!(buf1.value(i), buf2.value(i), "Bit {} should be the same", i);
        }

        for i in 32..64 {
            assert_ne!(buf1.value(i), buf2.value(i), "Bit {} should differ", i);
        }

        assert_eq!(
            buf1.slice(0..32),
            buf2.slice(0..32),
            "Buffer slices with same bits should be equal (`PartialEq` needs `iter_padded()`)"
        );
        assert_ne!(
            buf1.slice(32..64),
            buf2.slice(32..64),
            "Buffer slices with different bits should not be equal (`PartialEq` needs `iter_padded()`)"
        );
    }

    #[test]
    fn test_slice_offset_calculation() {
        let buf = BitBuffer::collect_bool(16, |_| true);
        let sliced = buf.slice(10..16);
        assert_eq!(sliced.len(), 6);
        // Ensure the offset is modulo 8
        assert_eq!(sliced.offset(), 2);
    }

    #[test]
    fn test_byte_aligned_bytes() {
        let bytes: ByteBuffer = buffer![0b1010_0101u8, 0b0000_0011];
        let buf = BitBuffer::new(bytes.clone(), 10);
        assert_eq!(buf.byte_aligned_bytes(), Some(bytes.as_slice()));

        let byte_sliced = buf.slice(8..10);
        assert_eq!(byte_sliced.byte_aligned_bytes(), Some(&[0b0000_0011][..]));

        let bit_sliced = buf.slice(1..9);
        assert!(bit_sliced.byte_aligned_bytes().is_none());
    }

    #[test]
    fn test_from_indices_dense_crosses_words() {
        let len = 130;
        let indices = (0..len).filter(|idx| idx % 3 != 1);
        let buf = BitBuffer::from_indices(len, indices);

        assert_eq!(buf.len(), len);
        for idx in 0..len {
            assert_eq!(buf.value(idx), idx % 3 != 1, "mismatch at {idx}");
        }
    }

    #[test]
    #[should_panic(expected = "index 5 exceeds len 5")]
    fn test_from_indices_out_of_bounds() {
        BitBuffer::from_indices(5, [0, 5]);
    }

    #[rstest]
    #[case(0, 0, None)]
    #[case(3, 7, None)]
    #[case(0, 1, Some(0))]
    #[case(8, 64, Some(63))]
    #[case(13, 65, Some(0))]
    #[case(13, 65, Some(64))]
    #[case(67, 151, Some(97))]
    #[case(67, 151, Some(150))]
    fn last_set_index_handles_offsets_and_padding(
        #[case] offset: usize,
        #[case] len: usize,
        #[case] expected: Option<usize>,
    ) {
        let backing = BitBuffer::from_iter(
            repeat_n(true, offset)
                .chain((0..len).map(|index| Some(index) == expected))
                .chain(repeat_n(true, 7)),
        );
        let buffer = BitBuffer::new_with_offset(backing.inner().clone(), len, offset);

        assert_eq!(buffer.last_set_index(), expected);
    }

    #[rstest]
    #[case(5)]
    #[case(8)]
    #[case(10)]
    #[case(13)]
    #[case(16)]
    #[case(23)]
    #[case(100)]
    fn test_iter_bits(#[case] len: usize) {
        let buf = BitBuffer::collect_bool(len, |i| i % 2 == 0);

        let mut collected = Vec::new();
        buf.iter_bits(|idx, is_set| {
            collected.push((idx, is_set));
        });

        let expected: Vec<_> = (0..len).map(|idx| (idx, idx % 2 == 0)).collect();
        assert_eq!(collected, expected);
    }

    #[rstest]
    #[case(3, 5)]
    #[case(3, 8)]
    #[case(5, 10)]
    #[case(2, 16)]
    #[case(8, 16)]
    #[case(9, 16)]
    #[case(17, 16)]
    fn test_iter_bits_with_offset(#[case] offset: usize, #[case] len: usize) {
        let total_bits = offset + len;
        let buf = BitBuffer::collect_bool(total_bits, |i| i % 2 == 0);
        let buf_with_offset = BitBuffer::new_with_offset(buf.inner().clone(), len, offset);

        let mut collected = Vec::new();
        buf_with_offset.iter_bits(|idx, is_set| {
            collected.push((idx, is_set));
        });

        let expected: Vec<_> = (0..len)
            .map(|idx| (idx, (offset + idx).is_multiple_of(2)))
            .collect();
        assert_eq!(collected, expected);
    }

    #[rstest]
    #[case(8, 10)]
    #[case(9, 7)]
    #[case(16, 8)]
    #[case(17, 10)]
    fn test_iter_bits_catches_wrong_byte_offset(#[case] offset: usize, #[case] len: usize) {
        let total_bits = offset + len;
        // Alternating pattern to catch byte offset errors: Bits are set for even indexed bytes.
        let buf = BitBuffer::collect_bool(total_bits, |i| (i / 8) % 2 == 0);

        let buf_with_offset = BitBuffer::new_with_offset(buf.inner().clone(), len, offset);

        let mut collected = Vec::new();
        buf_with_offset.iter_bits(|idx, is_set| {
            collected.push((idx, is_set));
        });

        let expected: Vec<_> = (0..len)
            .map(|idx| (idx, ((offset + idx) / 8).is_multiple_of(2)))
            .collect();
        assert_eq!(collected, expected);
    }

    #[rstest]
    #[case(5)]
    #[case(8)]
    #[case(10)]
    #[case(64)]
    #[case(65)]
    #[case(100)]
    #[case(128)]
    fn test_map_cmp_identity(#[case] len: usize) {
        // map_cmp with identity function should return the same buffer
        let buf = BitBuffer::collect_bool(len, |i| i % 3 == 0);
        let mapped = buf.map_cmp(|_idx, bit| bit);

        assert_eq!(buf.len(), mapped.len());
        for i in 0..len {
            assert_eq!(buf.value(i), mapped.value(i), "Mismatch at index {}", i);
        }
    }

    #[rstest]
    #[case(5)]
    #[case(8)]
    #[case(64)]
    #[case(65)]
    #[case(100)]
    fn test_map_cmp_negate(#[case] len: usize) {
        // map_cmp negating all bits
        let buf = BitBuffer::collect_bool(len, |i| i % 2 == 0);
        let mapped = buf.map_cmp(|_idx, bit| !bit);

        assert_eq!(buf.len(), mapped.len());
        for i in 0..len {
            assert_eq!(!buf.value(i), mapped.value(i), "Mismatch at index {}", i);
        }
    }

    #[rstest]
    #[case(0, 0)]
    #[case(0, 64)]
    #[case(5, 70)]
    #[case(64, 130)]
    #[case(0, 200)]
    fn test_count_range(#[case] start: usize, #[case] end: usize) {
        let len = 200;
        let buf = BitBuffer::collect_bool(len, |i| i % 3 == 0);
        let expected = (start..end).filter(|i| i % 3 == 0).count();
        assert_eq!(buf.count_range(start, end), expected);
        // Must agree with slicing then counting.
        assert_eq!(
            buf.count_range(start, end),
            buf.slice(start..end).true_count()
        );
    }

    #[rstest]
    #[case(3)]
    #[case(7)]
    fn test_count_range_with_offset(#[case] offset: usize) {
        let len = 150;
        let buf = BitBuffer::collect_bool(offset + len, |i| i % 2 == 0);
        let view = BitBuffer::new_with_offset(buf.inner().clone(), len, offset);
        for (start, end) in [(0, len), (10, 100), (1, 2), (63, 129)] {
            let expected = (offset + start..offset + end)
                .filter(|i| i % 2 == 0)
                .count();
            assert_eq!(view.count_range(start, end), expected, "[{start}, {end})");
        }
    }

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(63)]
    #[case(64)]
    #[case(65)]
    #[case(200)]
    #[case(1000)]
    fn test_set_index_visitors_match_set_indices(#[case] len: usize) {
        let buf = BitBuffer::collect_bool(len, |i| i % 5 == 0 || i % 7 == 0);
        let expected: Vec<usize> = buf.set_indices().collect();

        let mut got = Vec::new();
        buf.for_each_set_index(|i| got.push(i));
        assert_eq!(got, expected);

        let mut fallible_got = Vec::new();
        let result = buf.try_for_each_set_index(|i| {
            fallible_got.push(i);
            Ok::<(), ()>(())
        });
        assert_eq!(result, Ok(()));
        assert_eq!(fallible_got, expected);
    }

    #[rstest]
    #[case(3, 200)]
    #[case(7, 130)]
    fn test_for_each_set_index_with_offset(#[case] offset: usize, #[case] len: usize) {
        let base = BitBuffer::collect_bool(offset + len, |i| i % 3 == 0);
        let view = BitBuffer::new_with_offset(base.inner().clone(), len, offset);
        let expected: Vec<usize> = view.set_indices().collect();
        let mut got = Vec::new();
        view.for_each_set_index(|i| got.push(i));
        assert_eq!(got, expected);
    }

    #[test]
    fn test_for_each_set_index_all_set() {
        let buf = BitBuffer::new_set(130);
        let mut got = Vec::new();
        buf.for_each_set_index(|i| got.push(i));
        assert_eq!(got, (0..130).collect::<Vec<_>>());
    }

    #[test]
    fn test_try_for_each_set_index_stops_on_error() {
        for (buffer, stop) in [
            (BitBuffer::new_set(130), 65),
            (BitBuffer::collect_bool(130, |i| i % 3 == 0), 66),
        ] {
            let mut visited = Vec::new();
            let result = buffer.try_for_each_set_index(|index| {
                visited.push(index);
                if index == stop {
                    return Err(index);
                }

                Ok(())
            });

            assert_eq!(result, Err(stop));
            assert_eq!(
                visited,
                buffer
                    .set_indices()
                    .take_while(|&i| i <= stop)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(63)]
    #[case(64)]
    #[case(65)]
    #[case(128)]
    #[case(200)]
    fn test_for_each_unset_index_agrees_with_naive(#[case] len: usize) -> VortexResult<()> {
        let mut rng = StdRng::seed_from_u64(u64::try_from(len)?);
        let random: BitBuffer = (0..len).map(|_| rng.random_bool(0.5)).collect();
        // The same kind of bits, starting 3 bits into their buffer.
        let offset: BitBuffer = (0..len + 3).map(|_| rng.random_bool(0.5)).collect();
        for bits in [
            random,
            offset.slice(3..),
            BitBuffer::new_set(len),
            BitBuffer::new_unset(len),
        ] {
            let expected: Vec<usize> = bits
                .iter()
                .enumerate()
                .filter_map(|(index, set)| (!set).then_some(index))
                .collect();
            let mut found = Vec::new();
            bits.for_each_unset_index(|index| found.push(index));
            assert_eq!(found, expected);
        }
        Ok(())
    }

    #[test]
    fn test_map_cmp_conditional() {
        let bits = random_bits(130, 3);
        let buf = padded_slice(&bits, 5);
        let mut inputs = Vec::new();
        let mapped = buf.map_cmp(|index, bit| {
            inputs.push((index, bit));
            bit && index.is_multiple_of(4)
        });

        let indexed_bits = bits.iter().copied().enumerate();
        assert_eq!(inputs, indexed_bits.clone().collect::<Vec<_>>());
        let expected: BitBuffer = indexed_bits
            .map(|(i, bit)| bit && i.is_multiple_of(4))
            .collect();
        assert_eq!(mapped, expected);
    }

    #[rstest]
    #[case(0, 200)]
    #[case(3, 197)]
    #[case(13, 600)]
    fn test_select_unset_sliced(#[case] start: usize, #[case] len: usize) {
        let buf = BitBuffer::collect_bool(start + len, |i| i % 3 == 0 || i % 7 == 0);
        let sliced = buf.slice(start..start + len);
        let expected: Vec<usize> = sliced
            .iter()
            .enumerate()
            .filter_map(|(index, set)| (!set).then_some(index))
            .collect();

        for (nth, &index) in expected.iter().enumerate() {
            assert_eq!(
                sliced.select_unset(nth),
                Some(index),
                "start={start} nth={nth}"
            );
        }
        assert_eq!(sliced.select_unset(expected.len()), None);
    }

    #[rstest]
    #[case::empty(0, 0, 0)]
    #[case::aligned_word(0, 0, 64)]
    #[case::equal_offsets(3, 3, 130)]
    #[case::different_offsets(6, 1, 65)]
    fn binary_operators_match_naive(
        #[case] left_offset: usize,
        #[case] right_offset: usize,
        #[case] len: usize,
    ) {
        let lhs = random_bits(len, 1);
        let rhs = random_bits(len, 2);
        let left = || padded_slice(&lhs, left_offset);
        let right = || padded_slice(&rhs, right_offset);
        let shared_left = left();
        let shared_right = right();
        let expected = |op: fn(bool, bool) -> bool| -> BitBuffer {
            lhs.iter().zip(&rhs).map(|(&a, &b)| op(a, b)).collect()
        };

        let and = expected(|a, b| a & b);
        assert_eq!(left() & right(), and);
        assert_eq!(shared_left.clone() & right(), and);
        assert_eq!(shared_left.clone() & shared_right.clone(), and);
        assert_eq!(&shared_left & right(), and);
        assert_eq!(left() & &shared_right, and);
        assert_eq!(shared_left.clone() & &shared_right, and);
        assert_eq!(&shared_left & &shared_right, and);

        let or = expected(|a, b| a | b);
        assert_eq!(left() | right(), or);
        assert_eq!(shared_left.clone() | right(), or);
        assert_eq!(shared_left.clone() | shared_right.clone(), or);
        assert_eq!(left() | &shared_right, or);
        assert_eq!(shared_left.clone() | &shared_right, or);
        assert_eq!(&shared_left | &shared_right, or);

        let xor = expected(|a, b| a ^ b);
        assert_eq!(left() ^ &shared_right, xor);
        assert_eq!(shared_left.clone() ^ &shared_right, xor);
        assert_eq!(&shared_left ^ &shared_right, xor);

        let and_not = expected(|a, b| a & !b);
        assert_eq!(left().into_bitand_not(&shared_right), and_not);
        assert_eq!(shared_left.clone().into_bitand_not(&shared_right), and_not);
        assert_eq!(shared_left.bitand_not(&shared_right), and_not);

        assert_eq!(shared_left.iter().collect::<Vec<_>>(), lhs);
        assert_eq!(shared_right.iter().collect::<Vec<_>>(), rhs);
    }

    #[test]
    #[should_panic(expected = "unequal bit lengths")]
    fn owned_and_rejects_unequal_lengths() {
        drop(BitBuffer::new_set(7) & BitBuffer::new_set(8));
    }

    #[test]
    #[should_panic(expected = "unequal bit lengths")]
    fn owned_or_rejects_unequal_lengths() {
        let left = BitBuffer::new_set(16);
        drop(left.slice(..8) | BitBuffer::new_set(7));
    }

    #[rstest]
    #[case::empty_aligned(8, 0)]
    #[case::empty_unaligned(3, 0)]
    #[case::byte_aligned(16, 13)]
    #[case::unaligned_word(5, 64)]
    #[case::unaligned_with_tail(15, 130)]
    fn sliced_packs_logical_bits_at_offset_zero(#[case] offset: usize, #[case] len: usize) {
        for bits in [random_bits(len, 5), vec![false; len], vec![true; len]] {
            let sliced = padded_slice(&bits, offset).sliced();
            assert_eq!(sliced.offset(), 0);
            assert_eq!(sliced.inner().len(), len.div_ceil(8));
            assert_eq!(sliced.iter().collect::<Vec<_>>(), bits);
        }
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::ends_on_byte(3, 5)]
    #[case::ends_past_byte(3, 6)]
    #[case::whole_byte_prefix(15, 130)]
    fn test_shrink_offset(#[case] offset: usize, #[case] len: usize) {
        let bits = random_bits(len, 7);
        let shrunk = padded_slice(&bits, offset).shrink_offset();

        assert_eq!(shrunk.offset(), offset % 8);
        assert_eq!(shrunk.inner().len(), (offset % 8 + len).div_ceil(8));
        assert_eq!(shrunk.iter().collect::<Vec<_>>(), bits);
    }

    #[test]
    fn test_bitbuffer_detach_if_oversized() {
        let bits = random_bits(16_384, 42);
        let full = BitBuffer::from_iter(bits.iter().copied());
        let full_cap = full.inner().backing_capacity();
        assert!(full_cap >= 2048);

        // Non-byte-aligned small slice detaches both leading and trailing backing.
        let small = full.slice(5003..5020);
        let small_ptr = small.inner().as_ptr();
        let detached = small.detach_if_oversized();
        assert_ne!(detached.inner().as_ptr(), small_ptr);
        assert_eq!(detached.offset(), 3);
        assert_eq!(detached.len(), 17);
        assert_eq!(detached.inner().len(), 3);
        assert!(detached.inner().backing_capacity() <= 3 + Alignment::DEFAULT_ALIGNMENT.as_usize());
        assert_eq!(detached.iter().collect::<Vec<_>>(), bits[5003..5020]);

        // Byte-aligned prefix slice still drops trailing slack.
        let prefix = full.slice(0..17);
        let detached_prefix = prefix.detach_if_oversized();
        assert!(
            detached_prefix.inner().backing_capacity()
                <= 3 + Alignment::DEFAULT_ALIGNMENT.as_usize()
        );
        assert_eq!(detached_prefix.iter().collect::<Vec<_>>(), bits[0..17]);

        // Tight bit buffer is kept zero-copy.
        let tight = full.slice(0..15_000);
        let tight_ptr = tight.inner().as_ptr();
        let kept = tight.detach_if_oversized();
        assert_eq!(kept.inner().as_ptr(), tight_ptr);
        assert_eq!(kept.iter().collect::<Vec<_>>(), bits[0..15_000]);

        // Empty slices (aligned or unaligned) return an empty unbacked BitBuffer.
        for range in [0..0, 5003..5003] {
            let empty = full.slice(range).detach_if_oversized();
            assert!(empty.is_empty());
            assert_eq!(empty.offset(), 0);
            assert_eq!(empty.inner().backing_capacity(), 0);
        }
    }

    #[cfg(feature = "serde")]
    mod serde_tests {
        use serde::Deserialize;
        use serde::Serialize;
        use serde::de::IntoDeserializer;
        use serde::de::value::BytesDeserializer;
        use serde::de::value::Error as ValueError;
        use serde::de::value::MapDeserializer;
        use serde::ser::SerializeStruct;

        use crate::BitBuffer;

        #[derive(Clone, Debug)]
        enum FieldVal {
            Bytes(Vec<u8>),
            Usize(usize),
        }

        impl<'de> IntoDeserializer<'de, ValueError> for FieldVal {
            type Deserializer = FieldValDeserializer;

            fn into_deserializer(self) -> Self::Deserializer {
                FieldValDeserializer(self)
            }
        }

        struct FieldValDeserializer(FieldVal);

        impl<'de> serde::Deserializer<'de> for FieldValDeserializer {
            type Error = ValueError;

            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                match self.0 {
                    FieldVal::Bytes(b) => BytesDeserializer::new(&b).deserialize_bytes(visitor),
                    FieldVal::Usize(n) => visitor.visit_u64(n as u64),
                }
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        struct CaptureStruct(Vec<(&'static str, FieldVal)>);

        macro_rules! unsupported_ser {
            ($($name:ident($($arg:ty),*) -> $ret:ty;)*) => {
                $(fn $name(self, $(_: $arg),*) -> Result<$ret, ValueError> {
                    Err(serde::ser::Error::custom("unsupported"))
                })*
            };
        }

        impl serde::Serializer for &mut CaptureStruct {
            type Ok = ();
            type Error = ValueError;
            type SerializeSeq = serde::ser::Impossible<(), ValueError>;
            type SerializeTuple = serde::ser::Impossible<(), ValueError>;
            type SerializeTupleStruct = serde::ser::Impossible<(), ValueError>;
            type SerializeTupleVariant = serde::ser::Impossible<(), ValueError>;
            type SerializeMap = serde::ser::Impossible<(), ValueError>;
            type SerializeStruct = Self;
            type SerializeStructVariant = serde::ser::Impossible<(), ValueError>;

            fn serialize_bytes(self, v: &[u8]) -> Result<(), ValueError> {
                self.0.push(("", FieldVal::Bytes(v.to_vec())));
                Ok(())
            }
            fn serialize_u64(self, v: u64) -> Result<(), ValueError> {
                let n = usize::try_from(v).map_err(serde::ser::Error::custom)?;
                self.0.push(("", FieldVal::Usize(n)));
                Ok(())
            }
            fn serialize_struct(
                self,
                _name: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeStruct, ValueError> {
                Ok(self)
            }
            fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), ValueError> {
                Err(serde::ser::Error::custom("unsupported"))
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: &T,
            ) -> Result<(), ValueError> {
                Err(serde::ser::Error::custom("unsupported"))
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _: &'static str,
                _: u32,
                _: &'static str,
                _: &T,
            ) -> Result<(), ValueError> {
                Err(serde::ser::Error::custom("unsupported"))
            }
            unsupported_ser! {
                serialize_bool(bool) -> ();
                serialize_i8(i8) -> ();
                serialize_i16(i16) -> ();
                serialize_i32(i32) -> ();
                serialize_i64(i64) -> ();
                serialize_u8(u8) -> ();
                serialize_u16(u16) -> ();
                serialize_u32(u32) -> ();
                serialize_f32(f32) -> ();
                serialize_f64(f64) -> ();
                serialize_char(char) -> ();
                serialize_str(&str) -> ();
                serialize_none() -> ();
                serialize_unit() -> ();
                serialize_unit_struct(&'static str) -> ();
                serialize_unit_variant(&'static str, u32, &'static str) -> ();
                serialize_seq(Option<usize>) -> Self::SerializeSeq;
                serialize_tuple(usize) -> Self::SerializeTuple;
                serialize_tuple_struct(&'static str, usize) -> Self::SerializeTupleStruct;
                serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Self::SerializeTupleVariant;
                serialize_map(Option<usize>) -> Self::SerializeMap;
                serialize_struct_variant(&'static str, u32, &'static str, usize) -> Self::SerializeStructVariant;
            }
        }

        impl SerializeStruct for &mut CaptureStruct {
            type Ok = ();
            type Error = ValueError;

            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), ValueError> {
                value.serialize(&mut **self)?;
                if let Some(last) = self.0.last_mut() {
                    last.0 = key;
                }
                Ok(())
            }

            fn end(self) -> Result<(), ValueError> {
                Ok(())
            }
        }

        fn deserialize_raw(
            bytes: Vec<u8>,
            offset: usize,
            len: usize,
        ) -> Result<BitBuffer, ValueError> {
            BitBuffer::deserialize(MapDeserializer::new(
                [
                    ("buffer", FieldVal::Bytes(bytes)),
                    ("offset", FieldVal::Usize(offset)),
                    ("len", FieldVal::Usize(len)),
                ]
                .into_iter(),
            ))
        }

        #[test]
        fn test_bitbuffer_serde_round_trip_and_rejects_invalid() -> Result<(), ValueError> {
            for original in [
                BitBuffer::empty(),
                BitBuffer::new_set(13),
                BitBuffer::from_iter((0..24).map(|i| i % 3 == 0)).slice(3..19),
            ] {
                let mut captured = CaptureStruct(Vec::new());
                original.serialize(&mut captured)?;
                let decoded = BitBuffer::deserialize(MapDeserializer::new(captured.0.into_iter()))?;
                assert_eq!(decoded, original);
                assert!(decoded.offset() < 8);
            }

            // Unnormalized offset >= 8 must fail.
            assert!(deserialize_raw(vec![0xFF, 0xFF], 8, 4).is_err());
            // offset + len exceeding backing bit capacity must fail.
            assert!(deserialize_raw(vec![0xFF], 0, 9).is_err());
            assert!(deserialize_raw(vec![0xFF], 5, 4).is_err());
            // Overflowing offset + len must fail.
            assert!(deserialize_raw(vec![0xFF], 1, usize::MAX).is_err());
            Ok(())
        }
    }
}
