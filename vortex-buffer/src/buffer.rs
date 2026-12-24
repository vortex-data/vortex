// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::type_name;
use std::cmp::Ordering;
use std::collections::Bound;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ops::RangeBounds;
use std::ptr::NonNull;
use std::sync::Arc;

use bytes::Buf;
use bytes::Bytes;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;

use crate::Alignment;
use crate::Allocation;
use crate::BufferAllocatorRef;
use crate::BufferBacking;
use crate::BufferMut;
use crate::ByteBuffer;
use crate::ByteRepr;
use crate::DroppedAllocation;
use crate::debug::TruncatedDebug;
use crate::trusted_len::TrustedLen;

/// An immutable buffer of items of `T`.
///
/// Zero-sized element types are rejected at compile time when constructing a buffer.
///
/// ```compile_fail
/// use vortex_buffer::Buffer;
/// let _ = Buffer::<()>::empty();
/// ```
///
/// ```compile_fail
/// use vortex_buffer::Buffer;
/// let _ = Buffer::from(vec![(); 3]);
/// ```
///
/// ```compile_fail
/// use vortex_buffer::{Buffer, ByteBuffer};
/// let _ = Buffer::<()>::from_byte_buffer(ByteBuffer::empty());
/// ```
///
/// ```compile_fail
/// use bytes::Bytes;
/// use vortex_buffer::{Alignment, Buffer};
/// let _ = Buffer::<()>::from_bytes_aligned(Bytes::new(), Alignment::none());
/// ```
///
/// Elements that borrow data and implement `Drop` cannot outlive the borrowed data:
///
/// ```compile_fail,E0597
/// use vortex_buffer::{Buffer, BufferMut};
///
/// struct ReadOnDrop<'a>(&'a str);
/// impl Drop for ReadOnDrop<'_> {
///     fn drop(&mut self) {
///         let _ = self.0.len();
///     }
/// }
///
/// let mut buf = Buffer::empty();
/// let s = String::from("hello");
/// let mut mut_buf = BufferMut::with_capacity(1);
/// mut_buf.push(ReadOnDrop(&s));
/// buf = mut_buf.freeze();
/// let _ = &buf;
/// ```
pub struct Buffer<T> {
    /// The first element in this view; may dangle for an empty buffer.
    pub(crate) ptr: NonNull<T>,
    /// The number of initialized `T` values visible from `ptr`.
    pub(crate) length: usize,
    /// The minimum alignment promised for `ptr` and preserved by aligned slices.
    pub(crate) alignment: Alignment,
    /// Shared ownership of the storage containing `ptr`, if any; `Buffer::empty` has no backing.
    pub(crate) backing: Option<Arc<BufferBacking>>,
    /// Marks the buffer as logically owning values of `T` for drop checking, since `backing`
    /// erases `T` behind a drop function pointer.
    pub(crate) _marker: PhantomData<T>,
}

impl<T> Clone for Buffer<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            length: self.length,
            alignment: self.alignment,
            backing: self.backing.clone(),
            _marker: PhantomData,
        }
    }
}

// SAFETY: Buffer is an immutable view over backing memory. Its pointer remains valid while the
// backing is live, and sharing elements follows the same bounds as sharing a slice.
unsafe impl<T: Send> Send for Buffer<T> {}
// SAFETY: see the Send implementation above.
unsafe impl<T: Sync> Sync for Buffer<T> {}

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self {
            ptr: empty_ptr(),
            length: 0,
            alignment: Alignment::of::<T>(),
            backing: None,
            _marker: PhantomData,
        }
    }
}

impl<T: PartialEq> PartialEq for Buffer<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for Buffer<T> {}

impl<T: Ord> Ord for Buffer<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl<T: PartialOrd> PartialOrd for Buffer<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
    }
}

impl<T: Hash> Hash for Buffer<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state)
    }
}

impl<T> Buffer<T> {
    pub(crate) fn from_allocation(
        allocation: Allocation,
        offset: usize,
        length: usize,
        alignment: Alignment,
    ) -> Self {
        // SAFETY: BufferMut keeps offset within allocation, including for empty buffers.
        let ptr = unsafe { allocation.ptr().add(offset).cast() };
        Self {
            ptr,
            length,
            alignment,
            backing: Some(Arc::new(BufferBacking::Owned(allocation))),
            _marker: PhantomData,
        }
    }

    /// Transfer ownership of initialized elements to a shared buffer.
    ///
    /// # Safety
    ///
    /// The byte offset must be in bounds for the allocation. Starting there, the
    /// allocation must contain `length` initialized elements of `T`, aligned for
    /// both `T` and `alignment`. No other owner may mutate or drop those elements.
    /// An empty allocation requires zero offset and length.
    pub(crate) unsafe fn from_dropped_allocation(
        allocation: Allocation,
        offset: usize,
        length: usize,
        alignment: Alignment,
    ) -> Self {
        if allocation.size() == 0 {
            debug_assert_eq!(length, 0);
            return Self::empty_aligned(alignment);
        }
        // SAFETY: BufferMut and Vec keep offset within allocation.
        let ptr: NonNull<T> = unsafe { allocation.ptr().add(offset).cast() };
        let dropped = DroppedAllocation {
            allocation,
            data_ptr: ptr.cast(),
            len: length,
            elem_size: size_of::<T>(),
            drop_fn: drop_slice::<T>,
        };
        Self {
            ptr,
            length,
            alignment,
            backing: Some(Arc::new(BufferBacking::Dropped(Box::new(dropped)))),
            _marker: PhantomData,
        }
    }

    fn from_bytes(bytes: Bytes, alignment: Alignment) -> Self
    where
        T: ByteRepr,
    {
        let length = bytes.len() / size_of::<T>();
        if length == 0 {
            return Self::empty_aligned(alignment);
        }
        let ptr =
            NonNull::new(bytes.as_ptr().cast_mut().cast()).vortex_expect("Bytes pointer is null");
        Self {
            ptr,
            length,
            alignment,
            backing: Some(Arc::new(BufferBacking::Bytes(bytes))),
            _marker: PhantomData,
        }
    }

    #[cfg(feature = "arrow")]
    pub(crate) fn from_arrow_owner(
        arrow: arrow_buffer::Buffer,
        length: usize,
        alignment: Alignment,
    ) -> Self {
        if length == 0 {
            return Self::empty_aligned(alignment);
        }
        let ptr = NonNull::new(arrow.as_ptr().cast_mut().cast())
            .vortex_expect("Arrow buffer pointer is null");
        Self {
            ptr,
            length,
            alignment,
            backing: Some(Arc::new(BufferBacking::Arrow(arrow))),
            _marker: PhantomData,
        }
    }

    /// Returns a new `Buffer<T>` copied from the provided `Vec<T>`, `&[T]`, etc.
    ///
    /// Due to our underlying usage of `bytes::Bytes`, we are unable to take zero-copy ownership
    /// of the provided `Vec<T>` while maintaining the ability to convert it back into a mutable
    /// buffer. We could fix this by forking `Bytes`, or in many other complex ways, but for now
    /// callers should prefer to construct `Buffer<T>` from a `BufferMut<T>`.
    pub fn copy_from(values: impl AsRef<[T]>) -> Self
    where
        T: Copy,
    {
        BufferMut::copy_from(values).freeze()
    }

    /// Returns a new `Buffer<T>` copied with the provided allocator.
    pub fn copy_from_in(values: impl AsRef<[T]>, allocator: BufferAllocatorRef) -> Self
    where
        T: Copy,
    {
        BufferMut::copy_from_in(values, allocator).freeze()
    }

    /// Returns a new `Buffer<T>` copied from the provided slice and with the requested alignment.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`copy_from_preferred_aligned`] to control the over-alignment.
    ///
    /// [`copy_from_preferred_aligned`]: Self::copy_from_preferred_aligned
    pub fn copy_from_aligned(values: impl AsRef<[T]>, alignment: Alignment) -> Self
    where
        T: Copy,
    {
        Self::copy_from_preferred_aligned(values, alignment, Some(Alignment::DEFAULT_ALIGNMENT))
    }

    /// Returns a new `Buffer<T>` copied from the provided slice and with the requested alignment.
    ///
    /// The buffer reports `alignment`, but the underlying allocation is over-aligned to the larger
    /// of `alignment` and `preferred_alignment`.
    pub fn copy_from_preferred_aligned(
        values: impl AsRef<[T]>,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
    ) -> Self
    where
        T: Copy,
    {
        BufferMut::copy_from_preferred_aligned(values, alignment, preferred_alignment).freeze()
    }

    /// Create a new zeroed `Buffer` with the given value.
    ///
    /// Types with validity niches such as [`std::num::NonZeroU8`] or `bool` do not implement
    /// [`ByteRepr`] and are rejected at compile time:
    ///
    /// ```compile_fail,E0277
    /// use std::num::NonZeroU8;
    /// use vortex_buffer::Buffer;
    ///
    /// let _ = Buffer::<NonZeroU8>::zeroed(1);
    /// ```
    pub fn zeroed(len: usize) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_aligned(len, Alignment::of::<T>())
    }

    /// Create a new zeroed `Buffer` with the provided allocator.
    pub fn zeroed_in(len: usize, allocator: BufferAllocatorRef) -> Self
    where
        T: ByteRepr,
    {
        BufferMut::zeroed_in(len, allocator).freeze()
    }

    /// Create a new zeroed `Buffer` with the requested alignment.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`zeroed_preferred_aligned`] to control the over-alignment.
    ///
    /// [`zeroed_preferred_aligned`]: Self::zeroed_preferred_aligned
    pub fn zeroed_aligned(len: usize, alignment: Alignment) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_preferred_aligned(len, alignment, Some(Alignment::DEFAULT_ALIGNMENT))
    }

    /// Create a new zeroed `Buffer` with the requested alignment.
    ///
    /// The buffer reports `alignment`, but the underlying allocation is over-aligned to the larger
    /// of `alignment` and `preferred_alignment`.
    pub fn zeroed_preferred_aligned(
        len: usize,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
    ) -> Self
    where
        T: ByteRepr,
    {
        BufferMut::zeroed_preferred_aligned(len, alignment, preferred_alignment).freeze()
    }

    /// Create a new empty `ByteBuffer` with the provided alignment.
    pub fn empty() -> Self {
        Self::empty_aligned(Alignment::of::<T>())
    }

    /// Create a new empty `ByteBuffer` with the provided alignment.
    ///
    /// This does not allocate. Empty buffers use an aligned dangling pointer.
    pub fn empty_aligned(alignment: Alignment) -> Self {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }
        Self {
            ptr: empty_ptr(),
            length: 0,
            alignment,
            backing: None,
            _marker: PhantomData,
        }
    }

    /// Create a new full `ByteBuffer` with the given value.
    pub fn full(item: T, len: usize) -> Self
    where
        T: Copy,
    {
        BufferMut::full(item, len).freeze()
    }

    /// Create a full `Buffer` with the given value and allocator.
    pub fn full_in(item: T, len: usize, allocator: BufferAllocatorRef) -> Self
    where
        T: Copy,
    {
        BufferMut::full_in(item, len, allocator).freeze()
    }

    /// Create a `Buffer<T>` zero-copy from a `ByteBuffer`.
    ///
    /// Element types that do not accept arbitrary byte patterns (such as `bool`) are rejected at
    /// compile time:
    ///
    /// ```compile_fail,E0277
    /// use vortex_buffer::{Buffer, ByteBuffer};
    ///
    /// let _ = Buffer::<bool>::from_byte_buffer(ByteBuffer::copy_from([2u8]));
    /// ```
    ///
    /// ## Panics
    ///
    /// Panics if the buffer is not aligned to the size of `T`, or the length is not a multiple of
    /// the size of `T`.
    pub fn from_byte_buffer(buffer: ByteBuffer) -> Self
    where
        T: ByteRepr,
    {
        // TODO(ngates): should this preserve the current alignment of the buffer?
        Self::from_byte_buffer_aligned(buffer, Alignment::of::<T>())
    }

    /// Create a `Buffer<T>` zero-copy from a `ByteBuffer`.
    ///
    /// Empty buffers return an unbacked [`Self::empty_aligned`] regardless of pointer alignment.
    ///
    /// ## Panics
    ///
    /// Panics if the given alignment is not aligned to that of `T`, or (for non-empty buffers) if
    /// the buffer is not aligned to the given alignment or its length is not a multiple of the
    /// size of `T`.
    pub fn from_byte_buffer_aligned(buffer: ByteBuffer, alignment: Alignment) -> Self
    where
        T: ByteRepr,
    {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            incompatible_scalar_alignment(alignment, Alignment::of::<T>());
        }
        if buffer.is_empty() {
            return Self::empty_aligned(alignment);
        }
        if !alignment.is_ptr_aligned(buffer.as_ptr()) {
            buffer_not_aligned(alignment);
        }
        if !buffer.len().is_multiple_of(size_of::<T>()) {
            buffer_len_not_multiple(buffer.len(), size_of::<T>());
        }
        Self {
            ptr: buffer.ptr.cast(),
            length: buffer.length / size_of::<T>(),
            alignment,
            backing: buffer.backing,
            _marker: PhantomData,
        }
    }

    /// Create a `Buffer<T>` zero-copy from a `Bytes`.
    ///
    /// Empty inputs return an unbacked [`Self::empty_aligned`] regardless of pointer alignment.
    ///
    /// ## Panics
    ///
    /// Panics if the given alignment is not aligned to that of `T`, or (for non-empty inputs) if
    /// the buffer is not aligned to the given alignment or its length is not a multiple of the
    /// size of `T`.
    pub fn from_bytes_aligned(bytes: Bytes, alignment: Alignment) -> Self
    where
        T: ByteRepr,
    {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            incompatible_scalar_alignment(alignment, Alignment::of::<T>());
        }
        if bytes.is_empty() {
            return Self::empty_aligned(alignment);
        }
        if !alignment.is_ptr_aligned(bytes.as_ptr()) {
            bytes_not_aligned(alignment);
        }
        if !bytes.len().is_multiple_of(size_of::<T>()) {
            bytes_len_not_multiple(bytes.len(), size_of::<T>());
        }
        Self::from_bytes(bytes, alignment)
    }

    /// Create a buffer with values from the TrustedLen iterator.
    /// Should be preferred over `from_iter` when the iterator is known to be `TrustedLen`.
    pub fn from_trusted_len_iter<I: TrustedLen<Item = T>>(iter: I) -> Self {
        BufferMut::from_trusted_len_iter(iter).freeze()
    }

    /// Clear the buffer, preserving existing capacity.
    pub fn clear(&mut self) {
        self.length = 0;
    }

    /// Returns the length of the buffer in elements of type T.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Returns whether the buffer is empty.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Returns the alignment of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn alignment(&self) -> Alignment {
        self.alignment
    }

    /// Returns the byte capacity of the underlying backing allocation retained by this buffer,
    /// or `size_of_val(self.as_slice())` when unbacked or externally owned with unknown capacity.
    ///
    /// Useful for detecting when a small slice pins a much larger coalesced I/O buffer in RAM.
    pub fn backing_capacity(&self) -> usize {
        let slice_bytes = size_of_val(self.as_slice());
        self.backing
            .as_deref()
            .and_then(BufferBacking::capacity_bytes)
            .map_or(slice_bytes, |cap| cap.max(slice_bytes))
    }

    /// Copies the visible slice into a fresh tightly sized allocation with the same alignment,
    /// releasing any oversized shared backing allocation (e.g. a coalesced S3 range read).
    ///
    /// Returns an empty unbacked buffer when `self.is_empty()`.
    pub fn detach(&self) -> Self
    where
        T: Copy,
    {
        if self.is_empty() {
            return Self::empty_aligned(self.alignment);
        }
        let mut out = BufferMut::<T>::with_capacity_aligned_in(
            self.length,
            self.alignment,
            self.allocator().clone(),
        );
        out.extend_from_slice(self.as_slice());
        out.freeze()
    }

    pub(crate) fn allocator(&self) -> &BufferAllocatorRef {
        match self.backing.as_deref() {
            Some(backing) => backing.allocator(),
            None => BufferAllocatorRef::static_ref(),
        }
    }

    /// Returns a raw pointer to the buffer's data.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a slice over the buffer of elements of type T.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: ptr points into the live backing and construction checks its alignment.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.length) }
    }

    /// Return mutable slice if this buffer is unique owner of its allocation
    pub fn try_as_mut_slice(&mut self) -> Option<&mut [T]> {
        let Some(backing) = self.backing.as_mut() else {
            return Some(&mut []);
        };
        let owned = matches!(Arc::get_mut(backing)?, BufferBacking::Owned(_));
        owned.then(|| unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.length) })
    }

    /// Return a view over the buffer as an opaque byte slice.
    ///
    /// Types with padding or interior mutability do not implement [`ByteRepr`] and cannot be
    /// exposed as `&[u8]`:
    ///
    /// ```compile_fail,E0277
    /// use vortex_buffer::Buffer;
    ///
    /// let buf = Buffer::from(vec![(1u8, 2u32)]);
    /// let _ = buf.as_bytes();
    /// ```
    ///
    /// ```compile_fail,E0277
    /// use std::cell::Cell;
    /// use vortex_buffer::BufferMut;
    ///
    /// let mut buf = BufferMut::with_capacity(1);
    /// buf.push(Cell::new(1u8));
    /// let _ = buf.freeze().as_bytes();
    /// ```
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8]
    where
        T: ByteRepr,
    {
        // SAFETY: `T: ByteRepr` guarantees all element bytes are initialized with no padding or
        // `UnsafeCell`, and the element range remains live through `backing`.
        unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr().cast(), size_of_val(self.as_slice()))
        }
    }

    /// Returns an iterator over the buffer of elements of type T.
    pub fn iter(&self) -> Iter<'_, T> {
        Iter {
            inner: self.as_slice().iter(),
        }
    }

    /// Returns a slice of self for the provided range.
    ///
    /// # Panics
    ///
    /// Requires that `begin <= end` and `end <= self.len()`.
    /// Also requires that both `begin` and `end` are aligned to the buffer's required alignment.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        self.slice_with_alignment(range, self.alignment)
    }

    /// Returns a slice of self for the provided range, with no guarantees about the resulting
    /// alignment.
    ///
    /// # Panics
    ///
    /// Requires that `begin <= end` and `end <= self.len()`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn slice_unaligned(&self, range: impl RangeBounds<usize>) -> Self {
        self.slice_with_alignment(range, Alignment::of::<u8>())
    }

    /// Returns a slice of self for the provided range, ensuring the resulting slice has the
    /// given alignment.
    ///
    /// # Panics
    ///
    /// Requires that `begin <= end` and `end <= self.len()`.
    /// Also requires that both `begin` and `end` are aligned to the given alignment.
    pub fn slice_with_alignment(
        &self,
        range: impl RangeBounds<usize>,
        alignment: Alignment,
    ) -> Self {
        let len = self.len();
        let begin = match range.start_bound() {
            Bound::Included(&n) => n,
            Bound::Excluded(&n) => n.checked_add(1).vortex_expect("out of range"),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&n) => n.checked_add(1).vortex_expect("out of range"),
            Bound::Excluded(&n) => n,
            Bound::Unbounded => len,
        };

        if begin > end {
            slice_range_inverted(begin, end);
        }
        if end > len {
            slice_range_out_of_bounds(end, len);
        }

        if end == begin {
            // We prefer to return a new empty buffer instead of sharing this one and creating a
            // strong reference just to hold an empty slice.
            return Self::empty_aligned(alignment);
        }

        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            vortex_panic!("Slice alignment must at least align to type T")
        }

        // SAFETY: `begin <= end <= self.len()`, so `self.ptr.add(begin)` stays within the
        // allocation.
        let ptr = unsafe { self.ptr.add(begin) };
        if !alignment.is_ptr_aligned(ptr.as_ptr()) {
            slice_start_misaligned(alignment, begin * size_of::<T>());
        }

        Self {
            ptr,
            length: end - begin,
            alignment,
            backing: self.backing.clone(),
            _marker: PhantomData,
        }
    }

    /// Returns a slice of self that is equivalent to the given subset.
    ///
    /// When processing the buffer you will often end up with `&[T]` that is a subset
    /// of the underlying buffer. This function turns the slice into a slice of the buffer
    /// it has been taken from.
    ///
    /// # Panics:
    /// Requires that the given sub slice is in fact contained within the Bytes buffer; otherwise this function will panic.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn slice_ref(&self, subset: &[T]) -> Self {
        self.slice_ref_with_alignment(subset, Alignment::of::<T>())
    }

    /// Returns a slice of self that is equivalent to the given subset.
    ///
    /// When processing the buffer you will often end up with `&[T]` that is a subset
    /// of the underlying buffer. This function turns the slice into a slice of the buffer
    /// it has been taken from.
    ///
    /// # Panics:
    /// Requires that the given sub slice is in fact contained within the buffer and that
    /// `alignment` aligns to `T`; otherwise this function will panic.
    /// Empty subsets return an unbacked [`Self::empty_aligned`]. For non-empty subsets,
    /// `alignment` must also be smaller than or equal to the buffer's alignment and the subset
    /// pointer must be aligned to `alignment`.
    pub fn slice_ref_with_alignment(&self, subset: &[T], alignment: Alignment) -> Self {
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            vortex_panic!("slice_ref alignment must at least align to type T")
        }

        let start = self.as_ptr().addr();
        let end = start + size_of_val(self.as_slice());
        let subset_start = subset.as_ptr().addr();
        let subset_end = subset_start
            .checked_add(size_of_val(subset))
            .vortex_expect("slice_ref address overflow");
        if subset_start < start || subset_end > end {
            vortex_panic!("slice_ref subset must be contained in the buffer");
        }

        if subset.is_empty() {
            return Self::empty_aligned(alignment);
        }

        if !self.alignment.is_aligned_to(alignment) {
            vortex_panic!("slice_ref subset alignment must at least align to the buffer alignment")
        }

        if !alignment.is_ptr_aligned(subset.as_ptr()) {
            vortex_panic!("slice_ref subset must be aligned to {:?}", alignment);
        }

        // SAFETY: `subset_start >= start` and `subset_end <= end`, so `subset_start - start` is
        // within `self`'s allocation and preserves `self.ptr`'s provenance for later mutation.
        let ptr = unsafe { self.ptr.byte_add(subset_start - start) };

        Self {
            ptr,
            length: subset.len(),
            alignment,
            backing: self.backing.clone(),
            _marker: PhantomData,
        }
    }

    /// Returns the underlying bytes without copying.
    pub fn into_bytes(self) -> Bytes
    where
        T: ByteRepr,
    {
        if let Some(backing) = self.backing.as_ref()
            && let BufferBacking::Bytes(bytes) = backing.as_ref()
        {
            let offset = self.ptr.cast::<u8>().addr().get() - bytes.as_ptr().addr();
            let length = self.length * size_of::<T>();
            if offset == 0 && length == bytes.len() && Arc::strong_count(backing) == 1 {
                return match self.backing {
                    Some(backing) => match Arc::try_unwrap(backing) {
                        Ok(BufferBacking::Bytes(bytes)) => bytes,
                        _ => unreachable!(),
                    },
                    None => unreachable!(),
                };
            }
            return bytes.slice(offset..offset + length);
        }
        match self.backing {
            Some(backing) => Bytes::from_owner(BufferBytesOwner::<T> {
                ptr: self.ptr.cast(),
                length: self.length * size_of::<T>(),
                backing,
                _marker: PhantomData,
            }),
            None => Bytes::new(),
        }
    }

    /// Return the ByteBuffer for this `Buffer<T>`.
    pub fn into_byte_buffer(self) -> ByteBuffer
    where
        T: ByteRepr,
    {
        ByteBuffer {
            ptr: self.ptr.cast(),
            length: self.length * size_of::<T>(),
            alignment: self.alignment,
            backing: self.backing,
            _marker: PhantomData,
        }
    }

    /// Try to convert self into `BufferMut<T>` if there is only a single strong reference.
    pub fn try_into_mut(self) -> Result<BufferMut<T>, Self> {
        let Self {
            ptr,
            length,
            alignment,
            backing,
            _marker: _,
        } = self;
        let Some(backing) = backing else {
            return Ok(BufferMut::empty_aligned(alignment));
        };
        if const { std::mem::needs_drop::<T>() } {
            return Self::try_into_mut_dropped(ptr, length, alignment, backing);
        }
        if !matches!(backing.as_ref(), BufferBacking::Owned(_)) {
            return Err(Self {
                ptr,
                length,
                alignment,
                backing: Some(backing),
                _marker: PhantomData,
            });
        }
        match Arc::try_unwrap(backing) {
            Ok(BufferBacking::Owned(allocation)) => {
                let offset = ptr.addr().get() - allocation.ptr().addr().get();
                let capacity = if allocation.size() == 0 {
                    0
                } else {
                    (allocation.size() - offset) / size_of::<T>()
                };
                Ok(BufferMut {
                    allocation,
                    ptr,
                    length,
                    capacity,
                    alignment,
                    _marker: Default::default(),
                })
            }
            Ok(_) => unreachable!(),
            Err(backing) => Err(Self {
                ptr,
                length,
                alignment,
                backing: Some(backing),
                _marker: PhantomData,
            }),
        }
    }

    fn try_into_mut_dropped(
        ptr: NonNull<T>,
        length: usize,
        alignment: Alignment,
        backing: Arc<BufferBacking>,
    ) -> Result<BufferMut<T>, Self> {
        let can_unwrap = matches!(
            backing.as_ref(),
            BufferBacking::Dropped(dropped)
                if dropped.elem_size == size_of::<T>()
                    && ptr
                        .addr()
                        .get()
                        .checked_sub(dropped.data_ptr.addr().get())
                        .is_some_and(|off| {
                            off.is_multiple_of(size_of::<T>())
                                && off / size_of::<T>() + length <= dropped.len
                        })
        );
        if !can_unwrap {
            return Err(Self {
                ptr,
                length,
                alignment,
                backing: Some(backing),
                _marker: PhantomData,
            });
        }
        let dropped = match Arc::try_unwrap(backing) {
            Ok(BufferBacking::Dropped(dropped)) => dropped,
            Ok(_) => unreachable!(),
            Err(backing) => {
                return Err(Self {
                    ptr,
                    length,
                    alignment,
                    backing: Some(backing),
                    _marker: PhantomData,
                });
            }
        };

        let dropped = ManuallyDrop::new(*dropped);
        let orig_ptr: NonNull<T> = dropped.data_ptr.cast();
        let orig_len = dropped.len;
        // SAFETY: `dropped` is wrapped in `ManuallyDrop`, moving `allocation` out once.
        let allocation = unsafe { std::ptr::read(&raw const dropped.allocation) };

        let offset = ptr.addr().get() - allocation.ptr().addr().get();
        let capacity = if allocation.size() == 0 {
            0
        } else {
            (allocation.size() - offset) / size_of::<T>()
        };
        let prefix_len = (ptr.addr().get() - orig_ptr.addr().get()) / size_of::<T>();
        let suffix_len = orig_len - prefix_len - length;

        let buf_mut = BufferMut {
            allocation,
            ptr,
            length,
            capacity,
            alignment,
            _marker: PhantomData,
        };
        let suffix_guard = (suffix_len > 0).then(|| {
            // SAFETY: `ptr + length .. ptr + length + suffix_len` is within the original slice.
            let suffix_ptr = unsafe { ptr.as_ptr().add(length) };
            SliceDropGuard(std::ptr::slice_from_raw_parts_mut(suffix_ptr, suffix_len))
        });
        if prefix_len > 0 {
            // SAFETY: `orig_ptr .. orig_ptr + prefix_len` is within the original slice and
            // disjoint from `ptr .. ptr + length` and `suffix_guard`.
            unsafe {
                std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                    orig_ptr.as_ptr(),
                    prefix_len,
                ));
            }
        }
        drop(suffix_guard);
        Ok(buf_mut)
    }

    /// Convert self into `BufferMut<T>`, cloning the data if there are multiple strong references.
    pub fn into_mut(self) -> BufferMut<T>
    where
        T: Copy,
    {
        self.try_into_mut().unwrap_or_else(|buffer| {
            let allocator = buffer.allocator().clone();
            BufferMut::<T>::copy_from_aligned_in(&buffer, buffer.alignment, allocator)
        })
    }

    /// Returns whether a `Buffer<T>` is aligned to the given alignment.
    pub fn is_aligned(&self, alignment: Alignment) -> bool {
        alignment.is_ptr_aligned(self.as_ptr())
    }

    /// Return a `Buffer<T>` with the given alignment. Where possible, this will be zero-copy.
    ///
    /// # Panics
    ///
    /// Panics if `alignment` is smaller than [`Alignment::of::<T>()`].
    pub fn aligned(mut self, alignment: Alignment) -> Self
    where
        T: Copy,
    {
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }
        if alignment.is_ptr_aligned(self.as_ptr()) {
            self.alignment = alignment;
            self
        } else {
            #[cfg(feature = "warn-copy")]
            {
                let bt = std::backtrace::Backtrace::capture();
                tracing::warn!(
                    "Buffer is not aligned to requested alignment {alignment}, copying: {bt}"
                )
            }
            let allocator = self.allocator().clone();
            BufferMut::copy_from_aligned_in(self, alignment, allocator).freeze()
        }
    }

    /// Return a `Buffer<T>` with the given alignment. Panics if the buffer is not aligned.
    ///
    /// # Panics
    ///
    /// Panics if `alignment` is smaller than [`Alignment::of::<T>()`] or if the buffer is not
    /// aligned to `alignment`.
    pub fn ensure_aligned(mut self, alignment: Alignment) -> Self {
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }
        if alignment.is_ptr_aligned(self.as_ptr()) {
            self.alignment = alignment;
            self
        } else {
            vortex_panic!("Buffer is not aligned to requested alignment {}", alignment)
        }
    }
}

impl<T> Buffer<T> {
    /// Transmute a `Buffer<T>` into a `Buffer<U>`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that all possible bit representations of type `T` are valid when
    /// interpreted as type `U`.
    /// See [`std::mem::transmute`] for more details.
    ///
    /// # Panics
    ///
    /// Panics if the type `U` does not have the same size and alignment as `T`.
    pub unsafe fn transmute<U>(self) -> Buffer<U> {
        assert_eq!(size_of::<T>(), size_of::<U>(), "Buffer type size mismatch");
        assert_eq!(
            align_of::<T>(),
            align_of::<U>(),
            "Buffer type alignment mismatch"
        );

        Buffer {
            ptr: self.ptr.cast(),
            length: self.length,
            alignment: self.alignment,
            backing: self.backing,
            _marker: PhantomData,
        }
    }
}

/// An iterator over Buffer elements.
///
/// This is an analog to the `std::slice::Iter` type.
pub struct Iter<'a, T> {
    inner: std::slice::Iter<'a, T>,
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }

    #[inline]
    fn count(self) -> usize {
        self.inner.count()
    }

    #[inline]
    fn last(self) -> Option<Self::Item> {
        self.inner.last()
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        self.inner.nth(n)
    }
}

impl<T> ExactSizeIterator for Iter<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<T: Debug> Debug for Buffer<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(&format!("Buffer<{}>", type_name::<T>()))
            .field("length", &self.length)
            .field("alignment", &self.alignment)
            .field("as_slice", &TruncatedDebug(self.as_slice()))
            .finish()
    }
}

impl<T> Deref for Buffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> AsRef<[T]> for Buffer<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> FromIterator<T> for Buffer<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        BufferMut::from_iter(iter).freeze()
    }
}

impl<T> From<Vec<T>> for Buffer<T>
where
    T: Send + Sync + 'static,
{
    fn from(value: Vec<T>) -> Self {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        let length = value.len();
        let alignment = Alignment::of::<T>();
        if const { std::mem::needs_drop::<T>() } {
            if length == 0 {
                return Self::empty_aligned(alignment);
            }
            // SAFETY: `from_dropped_allocation` wraps the allocation in `DroppedAllocation`, which
            // drops all `length` initialized elements before `Allocation` deallocates the memory.
            let allocation = unsafe { Allocation::from_vec_unchecked(value) };
            // SAFETY: The consumed Vec owned its aligned allocation and initialized
            // the first `length` elements. Its destructor no longer runs.
            unsafe { Self::from_dropped_allocation(allocation, 0, length, alignment) }
        } else {
            Self::from_allocation(Allocation::from_vec(value), 0, length, alignment)
        }
    }
}

impl From<Bytes> for ByteBuffer {
    fn from(bytes: Bytes) -> Self {
        Self::from_bytes(bytes, Alignment::of::<u8>())
    }
}

impl Buf for ByteBuffer {
    #[inline]
    fn remaining(&self) -> usize {
        self.len()
    }

    #[inline]
    fn chunk(&self) -> &[u8] {
        self.as_slice()
    }

    #[inline]
    fn advance(&mut self, cnt: usize) {
        if cnt == 0 {
            return;
        }
        assert!(cnt <= self.length, "cannot advance past the buffer length");
        if cnt == self.length {
            *self = Self::empty_aligned(self.alignment);
            return;
        }
        if !self.alignment.is_offset_aligned(cnt) {
            vortex_panic!(
                "Cannot advance buffer by {} items, resulting alignment is not {}",
                cnt,
                self.alignment
            );
        }
        // SAFETY: cnt is within the initialized byte range.
        self.ptr = unsafe { self.ptr.add(cnt) };
        self.length -= cnt;
    }
}

struct BufferBytesOwner<T> {
    ptr: NonNull<u8>,
    length: usize,
    backing: Arc<BufferBacking>,
    _marker: PhantomData<T>,
}

// SAFETY: `T: ByteRepr` guarantees `T: Send + Sync`, initialized bytes with no padding, and no
// interior mutability; `backing` keeps the storage live.
unsafe impl<T: ByteRepr> Send for BufferBytesOwner<T> {}
// SAFETY: see the `Send` implementation above.
unsafe impl<T: ByteRepr> Sync for BufferBytesOwner<T> {}

impl<T: ByteRepr> AsRef<[u8]> for BufferBytesOwner<T> {
    fn as_ref(&self) -> &[u8] {
        let _ = &self.backing;
        // SAFETY: `ptr` and `length` came from a live `Buffer<T>` where `T: ByteRepr`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.length) }
    }
}

unsafe fn drop_slice<T>(ptr: *mut u8, len: usize) {
    // SAFETY: caller guarantees `ptr` points to `len` initialized `T` values.
    unsafe { std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(ptr.cast::<T>(), len)) };
}

struct SliceDropGuard<T>(*mut [T]);

impl<T> Drop for SliceDropGuard<T> {
    fn drop(&mut self) {
        // SAFETY: `self.0` points to initialized, disjoint `T` values inside a live `Allocation`.
        unsafe { std::ptr::drop_in_place(self.0) };
    }
}

fn empty_ptr<T>() -> NonNull<T> {
    let addr = 1usize << (usize::BITS - 1);
    NonNull::new(std::ptr::without_provenance_mut(addr)).vortex_expect("empty pointer is non-null")
}

/// Owned iterator over a [`Buffer`].
pub struct BufferIterator<T: Copy> {
    // Keep the buffer alive for the duration of the iteration.
    _buffer: Buffer<T>,
    ptr: *const T,
    end: *const T,
}

// SAFETY: `BufferIterator` is a `Buffer<T>` plus two cursors into it, so it can safely be
// `Send`/`Sync` exactly when `Buffer<T>` is. Same bounds as `std::vec::IntoIter`.
unsafe impl<T: Copy + Send> Send for BufferIterator<T> {}
unsafe impl<T: Copy + Sync> Sync for BufferIterator<T> {}

impl<T: Copy> Iterator for BufferIterator<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.ptr == self.end {
            None
        } else {
            // SAFETY: ptr is within the buffer and has not reached end.
            let value = unsafe { self.ptr.read() };
            self.ptr = unsafe { self.ptr.add(1) };
            Some(value)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = unsafe { self.end.offset_from(self.ptr) } as usize;
        (remaining, Some(remaining))
    }
}

impl<T: Copy> ExactSizeIterator for BufferIterator<T> {}

impl<T: Copy> IntoIterator for Buffer<T> {
    type Item = T;
    type IntoIter = BufferIterator<T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let ptr = self.as_slice().as_ptr();
        let end = unsafe { ptr.add(self.len()) };
        BufferIterator {
            _buffer: self,
            ptr,
            end,
        }
    }
}

impl<T> From<BufferMut<T>> for Buffer<T> {
    #[inline]
    fn from(value: BufferMut<T>) -> Self {
        value.freeze()
    }
}

// If panic helpers are inlined, this makes callers of BufferMut's functions
// not inline-eligible. This is more ugly than direct panics but helps with
// performance

#[cold]
#[inline(never)]
fn misaligned_scalar_type(alignment: Alignment, scalar_align: Alignment) -> ! {
    vortex_panic!("Alignment {alignment} must align to the scalar type's alignment {scalar_align}")
}

#[cold]
#[inline(never)]
fn incompatible_scalar_alignment(alignment: Alignment, scalar_align: Alignment) -> ! {
    vortex_panic!(
        "Alignment {alignment} must be compatible with the scalar type's alignment {scalar_align}"
    )
}

#[cold]
#[inline(never)]
fn buffer_not_aligned(alignment: Alignment) -> ! {
    vortex_panic!("Buffer must align to the requested alignment {alignment}")
}

#[cold]
#[inline(never)]
fn bytes_not_aligned(alignment: Alignment) -> ! {
    vortex_panic!("Bytes alignment must align to the requested alignment {alignment}")
}

#[cold]
#[inline(never)]
fn buffer_len_not_multiple(len: usize, scalar_size: usize) -> ! {
    vortex_panic!("Buffer length {len} must be a multiple of the scalar type's size {scalar_size}")
}

#[cold]
#[inline(never)]
fn bytes_len_not_multiple(len: usize, scalar_size: usize) -> ! {
    vortex_panic!("Bytes length {len} must be a multiple of the scalar type's size {scalar_size}")
}

#[cold]
#[inline(never)]
fn slice_range_inverted(begin: usize, end: usize) -> ! {
    vortex_panic!("range start must not be greater than end: {begin:?} <= {end:?}")
}

#[cold]
#[inline(never)]
fn slice_range_out_of_bounds(end: usize, len: usize) -> ! {
    vortex_panic!("range end out of bounds: {end:?} > {len:?}")
}

#[cold]
#[inline(never)]
fn slice_start_misaligned(alignment: Alignment, begin_byte: usize) -> ! {
    vortex_panic!("range start must be aligned to {alignment:?}, byte {begin_byte}")
}

#[cfg(test)]
mod test {
    use std::mem::align_of;
    use std::ops::Bound;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use bytes::Buf;
    use bytes::Bytes;
    use rstest::rstest;

    use crate::Alignment;
    use crate::Buffer;
    use crate::BufferBacking;
    use crate::ByteBuffer;
    use crate::assert_panics_with;
    use crate::buffer;

    #[test]
    fn try_as_mut_slice() {
        let mut unique = buffer![1i32, 2, 3];
        unique.try_as_mut_slice().unwrap()[1] = 20;
        assert_eq!(unique.as_slice(), &[1, 20, 3]);

        let alias = unique.clone();
        assert!(unique.try_as_mut_slice().is_none());
        drop(alias);

        let mut foreign = ByteBuffer::from(Bytes::from_static(b"abc"));
        assert!(foreign.try_as_mut_slice().is_none());
    }

    #[test]
    fn align() {
        let buf = buffer![0u8, 1, 2];
        let aligned = buf.aligned(Alignment::new(32));
        assert_eq!(aligned.alignment(), Alignment::new(32));
        assert_eq!(aligned.as_slice(), &[0, 1, 2]);
    }

    #[test]
    fn buffer_iterator_send_sync() {
        fn assert_send_sync<T: Send + Sync>(_: &T) {}

        let mut iter = buffer![0i32, 1, 2, 3].into_iter();
        assert_send_sync(&iter);
        iter.next();
        let remaining: Vec<i32> = std::thread::spawn(move || iter.collect()).join().unwrap();
        assert_eq!(remaining, vec![1, 2, 3]);
    }

    #[test]
    fn slice() {
        let buf = buffer![0, 1, 2, 3, 4];
        assert_eq!(buf.slice(1..3).as_slice(), &[1, 2]);
        assert_eq!(buf.slice(1..=3).as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn slice_unaligned() {
        let buf = buffer![0i32, 1, 2, 3, 4].into_byte_buffer();
        // With a regular slice, this would panic. See [`slice_bad_alignment`].
        let sliced = buf.slice_unaligned(1..2);
        // Verify the slice has the expected length (1 byte from index 1 to 2).
        assert_eq!(sliced.len(), 1);
        // The original buffer has i32 values [0, 1, 2, 3, 4].
        // In little-endian bytes, 0i32 = [0, 0, 0, 0], so byte at index 1 is 0.
        assert_eq!(sliced.as_slice(), &[0]);
    }

    #[test]
    #[should_panic]
    fn slice_bad_alignment() {
        let buf = buffer![0i32, 1, 2, 3, 4].into_byte_buffer();
        // We should only be able to slice this buffer on 4-byte (i32) boundaries.
        buf.slice(1..2);
    }

    #[test]
    fn bytes_buf() {
        let mut buf = ByteBuffer::copy_from("helloworld".as_bytes());
        assert_eq!(buf.remaining(), 10);
        assert_eq!(buf.chunk(), b"helloworld");

        buf.advance(5);
        assert_eq!(buf.remaining(), 5);
        assert_eq!(buf.as_slice(), b"world");
        assert_eq!(buf.chunk(), b"world");
    }

    #[test]
    fn buffer_zeroed_aligned() {
        const LEN: usize = 17;
        let alignment = Alignment::new(64);

        let buf = Buffer::<u32>::zeroed_aligned(LEN, alignment);

        assert!(buf.is_aligned(alignment));
        assert_eq!(buf.as_slice(), &[0; LEN]);
    }

    #[test]
    fn copy_from_over_aligns_to_default() {
        let values = [1u32, 2, 3];
        let buf = Buffer::<u32>::copy_from(values);

        // The buffer reports the scalar type's alignment, ...
        assert_eq!(buf.alignment(), Alignment::of::<u32>());
        // ... but the underlying allocation is over-aligned to DEFAULT_ALIGNMENT.
        assert!(buf.is_aligned(Alignment::DEFAULT_ALIGNMENT));
        assert_eq!(buf.as_slice(), &values);
    }

    #[test]
    fn zeroed_over_aligns_to_default() {
        const LEN: usize = 17;

        let buf = Buffer::<u32>::zeroed(LEN);

        assert_eq!(buf.alignment(), Alignment::of::<u32>());
        assert!(buf.is_aligned(Alignment::DEFAULT_ALIGNMENT));
        assert_eq!(buf.as_slice(), &[0; LEN]);
    }

    #[test]
    fn from_vec() {
        let vec = vec![1, 2, 3, 4, 5];
        let buff = Buffer::from(vec.clone());
        assert!(buff.is_aligned(Alignment::of::<i32>()));
        assert_eq!(vec, buff.as_ref());
    }

    #[test]
    fn from_vec_adopts_allocation() {
        let mut vec = Vec::with_capacity(16);
        vec.extend([1u32, 2, 3, 4, 5]);
        let ptr = vec.as_ptr();
        let capacity = vec.capacity();

        let buffer = Buffer::from(vec);
        assert_eq!(buffer.as_ptr(), ptr);

        let Ok(mut buffer) = buffer.try_into_mut() else {
            panic!("Vec-backed buffer should be uniquely owned")
        };
        assert_eq!(buffer.capacity(), capacity);
        assert_eq!(buffer.allocation.alignment(), align_of::<u32>());

        buffer.extend(6..=32);
        assert_eq!(buffer.as_slice(), (1..=32).collect::<Vec<_>>());
        assert_eq!(buffer.allocation.alignment(), align_of::<u32>());
    }

    #[test]
    fn byte_owner_preserves_slice_and_lifetime() {
        struct Owner {
            values: Vec<u8>,
            drops: Arc<AtomicUsize>,
        }

        impl AsRef<[u8]> for Owner {
            fn as_ref(&self) -> &[u8] {
                &self.values[1..4]
            }
        }

        impl Drop for Owner {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let owner = Owner {
            values: vec![0, 1, 2, 3, 4],
            drops: Arc::clone(&drops),
        };
        let ptr = owner.as_ref().as_ptr();
        let buffer = ByteBuffer::from(Bytes::from_owner(owner));
        assert_eq!(buffer.as_ptr(), ptr);
        assert_eq!(buffer.as_slice(), [1, 2, 3]);
        let view = buffer.slice(1..);
        drop(buffer);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        assert_eq!(view.as_slice(), [2, 3]);
        drop(view);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn bytes_round_trip_reuses_owner() {
        let bytes = Bytes::from_static(&[1, 2, 3, 4]);
        let ptr = bytes.as_ptr();

        let buffer = ByteBuffer::from(bytes);
        assert!(matches!(
            buffer.backing.as_deref(),
            Some(BufferBacking::Bytes(_))
        ));
        let bytes = buffer.into_bytes();

        assert_eq!(bytes.as_ptr(), ptr);
        assert_eq!(bytes.as_ref(), &[1, 2, 3, 4]);
    }

    #[test]
    fn external_try_into_mut_preserves_backing() {
        let buffer = ByteBuffer::from(Bytes::from_static(&[1, 2, 3, 4]));
        let Some(original_backing) = buffer.backing.as_ref() else {
            panic!("external buffer has no backing")
        };
        let backing = Arc::as_ptr(original_backing);

        let Err(buffer) = buffer.try_into_mut() else {
            panic!("external buffer became mutable")
        };

        let Some(new_backing) = buffer.backing.as_ref() else {
            panic!("external buffer has no backing")
        };
        assert_eq!(Arc::as_ptr(new_backing), backing);
    }

    #[test]
    fn from_u8_vec_preserves_capacity() {
        let mut vec = Vec::with_capacity(16);
        vec.extend([1u8, 2, 3]);

        let buffer = Buffer::from(vec);
        let Ok(buffer) = buffer.try_into_mut() else {
            panic!("Vec-backed buffer should be uniquely owned")
        };
        assert_eq!(buffer.capacity(), 16);
    }

    #[test]
    fn sliced_buffer_into_mut_has_safe_capacity() {
        let mut original = crate::BufferMut::with_capacity(128);
        original.extend(0u32..100);
        let original = original.freeze();
        let sliced = original.slice(64..96);
        drop(original);

        let Ok(mut sliced) = sliced.try_into_mut() else {
            panic!("uniquely owned slice should become mutable")
        };
        let ptr = sliced.as_ptr();
        let capacity = sliced.capacity();
        sliced.push_n(0, capacity - sliced.len());
        assert_eq!(sliced.len(), capacity);
        assert_eq!(sliced.as_ptr(), ptr);
        sliced.push(42);
        assert_eq!(&sliced[..32], (64u32..96).collect::<Vec<_>>());
        assert_eq!(&sliced[32..capacity], vec![0; capacity - 32]);
        assert_eq!(sliced[capacity], 42);
    }

    #[test]
    fn from_vec_preserves_drop_glue() {
        struct DropValue(Arc<AtomicUsize>);

        impl Drop for DropValue {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let values = (0..3)
            .map(|_| DropValue(Arc::clone(&drops)))
            .collect::<Vec<_>>();
        let buffer = Buffer::from(values);

        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(buffer);
        assert_eq!(drops.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn empty_aligned_max_alignment() {
        // Empty buffers are backed by a static and must satisfy any valid alignment.
        let buf = Buffer::<u8>::empty_aligned(Alignment::MAX);
        assert!(buf.is_empty());
        assert!(buf.is_aligned(Alignment::MAX));
    }

    #[test]
    fn empty_has_no_backing() {
        assert!(Buffer::<u8>::empty().backing.is_none());
    }

    #[test]
    fn empty_slice_preserves_alignment() {
        let buf = Buffer::<u64>::zeroed_aligned(8, Alignment::new(64));
        let sliced = buf.slice(0..0);
        assert!(sliced.is_empty());
        assert_eq!(sliced.alignment(), Alignment::new(64));
        assert!(sliced.is_aligned(Alignment::new(64)));
    }

    #[test]
    fn empty_into_mut_preserves_alignment() {
        let buf = Buffer::<u8>::empty_aligned(Alignment::new(64));
        let buf_mut = buf.into_mut();
        assert_eq!(buf_mut.alignment(), Alignment::new(64));
        assert!(buf_mut.is_empty());
    }

    #[test]
    fn test_slice_unaligned_end_pos() {
        let data = vec![0u8; 2];
        // Overalign the u8 vector.
        let aligned_buffer = Buffer::copy_from_aligned(&data, Alignment::new(8));
        // Previously, `Buffer::slice` incorrectly asserted that the end position
        // must be aligned. That assertion has been removed such that the end
        // position can be arbitrary and only the beginning of the slice needs
        // to be aligned.
        aligned_buffer.slice(0..1);
    }

    #[test]
    fn test_empty_equality() {
        let a = Buffer::<u16>::empty();
        let b = Buffer::<u16>::empty();

        assert_eq!(a, b);
    }

    #[rstest]
    #[case::none(Alignment::none())]
    #[case::half(Alignment::new(4))]
    #[should_panic(expected = "must align to the scalar type's alignment")]
    fn test_aligned_rejects_alignment_smaller_than_type(#[case] alignment: Alignment) {
        let buffer = Buffer::<u64>::from_iter([1, 2, 3]);
        drop(buffer.aligned(alignment));
    }

    #[rstest]
    #[case::none(Alignment::none())]
    #[case::half(Alignment::new(4))]
    #[should_panic(expected = "must align to the scalar type's alignment")]
    fn test_ensure_aligned_rejects_alignment_smaller_than_type(#[case] alignment: Alignment) {
        let buffer = Buffer::<u64>::from_iter([1, 2, 3]);
        drop(buffer.ensure_aligned(alignment));
    }

    #[test]
    fn slice_ref_valid_and_empty_subsets() {
        let buf = buffer![10u32, 20, 30, 40, 50];
        let sub = &buf.as_slice()[1..4];
        let sub_ptr = sub.as_ptr();
        let sliced = buf.slice_ref(sub);
        drop(buf);

        assert_eq!(sliced.as_ptr(), sub_ptr);
        assert_eq!(sliced.as_slice(), &[20, 30, 40]);
        assert_eq!(sliced.alignment(), Alignment::of::<u32>());

        let mut mutable = sliced.try_into_mut().unwrap();
        mutable[0] = 99;
        assert_eq!(mutable.as_slice(), &[99, 30, 40]);

        let buf = ByteBuffer::copy_from_aligned([0u8; 64], Alignment::new(64));
        let sub = &buf.as_slice()[16..48];
        let aligned = buf.slice_ref_with_alignment(sub, Alignment::new(16));
        assert_eq!(aligned.as_ptr(), sub.as_ptr());
        assert_eq!(aligned.len(), 32);
        assert_eq!(aligned.alignment(), Alignment::new(16));

        let empty = buf.slice_ref_with_alignment(&buf.as_slice()[16..16], Alignment::new(16));
        assert!(empty.is_empty());
        assert_eq!(empty.alignment(), Alignment::new(16));
    }

    #[test]
    fn slice_ref_invalid_inputs_panic() {
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2, 3, 4];
                drop(buf.slice_ref_with_alignment(&buf[..2], Alignment::new(2)));
            },
            "slice_ref alignment must at least align to type T",
        );
        assert_panics_with(
            || {
                let buf = ByteBuffer::copy_from_aligned([1u8, 2, 3, 4], Alignment::new(1));
                drop(buf.slice_ref_with_alignment(&buf[..4], Alignment::new(4)));
            },
            "slice_ref subset alignment must at least align to the buffer alignment",
        );
        assert_panics_with(
            || {
                let buf = ByteBuffer::copy_from_aligned([0u8; 16], Alignment::new(8));
                drop(buf.slice_ref_with_alignment(&buf[1..5], Alignment::new(4)));
            },
            "slice_ref subset must be aligned to",
        );
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2, 3, 4];
                let unrelated = [1u32, 2];
                drop(buf.slice_ref(&unrelated));
            },
            "slice_ref subset must be contained in the buffer",
        );
        assert_panics_with(
            || {
                let parent = buffer![1u32, 2, 3, 4, 5];
                let view = parent.slice(2..4);
                drop(view.slice_ref(&parent[1..3]));
            },
            "slice_ref subset must be contained in the buffer",
        );
    }

    #[test]
    #[expect(clippy::reversed_empty_ranges)]
    fn slice_invalid_inputs_panic() {
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2, 3, 4];
                drop(buf.slice(3..1));
            },
            "range start must not be greater than end",
        );
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2, 3];
                drop(buf.slice(0..4));
            },
            "range end out of bounds",
        );
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2, 3, 4];
                drop(buf.slice_with_alignment(0..2, Alignment::new(2)));
            },
            "Slice alignment must at least align to type T",
        );
        assert_panics_with(
            || {
                let buf = ByteBuffer::copy_from_aligned([0u8; 16], Alignment::new(8))
                    .slice_unaligned(1..9);
                drop(buf.slice_with_alignment(0..8, Alignment::new(8)));
            },
            "must be aligned to",
        );
    }

    #[test]
    fn slice_excluded_start_and_empty_releases_backing() {
        let buf = buffer![10u32, 20, 30, 40];
        let sliced = buf.slice((Bound::Excluded(0), Bound::Included(2)));
        assert_eq!(sliced.as_slice(), &[20, 30]);
        drop(sliced);

        // An empty slice does not retain a reference to the backing, so `buf` stays uniquely owned.
        let empty = buf.slice(2..2);
        assert!(empty.is_empty());
        assert!(buf.try_into_mut().is_ok());
    }

    #[test]
    fn from_byte_buffer_and_aligned_zero_copy() {
        let original = buffer![1u32, 2, 3, 4];
        let ptr = original.as_ptr();
        let bytes = original.into_byte_buffer();

        let typed = Buffer::<u32>::from_byte_buffer(bytes);
        assert_eq!(typed.as_ptr(), ptr);
        assert_eq!(typed.as_slice(), &[1, 2, 3, 4]);
        assert_eq!(typed.alignment(), Alignment::of::<u32>());

        // Non-zero aligned byte offset preserves zero-copy and requested alignment.
        let overaligned = ByteBuffer::copy_from_aligned([0u8; 64], Alignment::new(64));
        let sliced = overaligned.slice_with_alignment(16..32, Alignment::new(16));
        let sliced_ptr = sliced.as_ptr();
        let typed_aligned = Buffer::<u32>::from_byte_buffer_aligned(sliced, Alignment::new(16));
        assert_eq!(typed_aligned.as_ptr().cast::<u8>(), sliced_ptr);
        assert_eq!(typed_aligned.len(), 4);
        assert_eq!(typed_aligned.alignment(), Alignment::new(16));

        let empty = Buffer::<u64>::from_byte_buffer(ByteBuffer::empty());
        assert!(empty.is_empty());
        assert_eq!(empty.alignment(), Alignment::of::<u64>());
    }

    #[test]
    fn from_byte_buffer_invalid_inputs_panic() {
        assert_panics_with(
            || {
                let bytes = ByteBuffer::copy_from_aligned([0u8; 8], Alignment::new(4));
                drop(Buffer::<u32>::from_byte_buffer_aligned(
                    bytes,
                    Alignment::new(2),
                ));
            },
            "must be compatible with the scalar type's alignment",
        );
        assert_panics_with(
            || {
                let bytes = ByteBuffer::copy_from_aligned([0u8; 8], Alignment::new(4))
                    .slice_unaligned(1..5);
                drop(Buffer::<u32>::from_byte_buffer(bytes));
            },
            "Buffer must align to the requested alignment",
        );
        assert_panics_with(
            || {
                let bytes = ByteBuffer::copy_from_aligned([0u8; 5], Alignment::new(4));
                drop(Buffer::<u32>::from_byte_buffer(bytes));
            },
            "Buffer length 5 must be a multiple of the scalar type's size 4",
        );
    }

    #[test]
    fn from_bytes_aligned_zero_copy_and_empty() {
        let raw =
            Buffer::<u32>::copy_from_aligned([10u32, 20, 30], Alignment::new(16)).into_bytes();
        let ptr = raw.as_ptr();
        let empty_aligned = raw.slice(0..0);
        let buf = Buffer::<u32>::from_bytes_aligned(raw, Alignment::of::<u32>());
        assert_eq!(buf.as_ptr().cast::<u8>(), ptr);
        assert_eq!(buf.as_slice(), &[10, 20, 30]);

        let empty = Buffer::<u32>::from_bytes_aligned(empty_aligned, Alignment::new(16));
        assert!(empty.is_empty());
        assert_eq!(empty.alignment(), Alignment::new(16));

        let empty_u8 = ByteBuffer::from_bytes_aligned(Bytes::new(), Alignment::none());
        assert!(empty_u8.is_empty());
    }

    #[test]
    fn from_bytes_aligned_invalid_inputs_panic() {
        assert_panics_with(
            || {
                let raw = buffer![1u32, 2].into_bytes();
                drop(Buffer::<u32>::from_bytes_aligned(raw, Alignment::new(2)));
            },
            "must be compatible with the scalar type's alignment",
        );
        assert_panics_with(
            || {
                let raw = buffer![1u32, 2].into_bytes().slice(1..5);
                drop(Buffer::<u32>::from_bytes_aligned(
                    raw,
                    Alignment::of::<u32>(),
                ));
            },
            "Bytes alignment must align to the requested alignment",
        );
        assert_panics_with(
            || {
                let raw = ByteBuffer::copy_from_aligned([0u8; 5], Alignment::new(4)).into_bytes();
                drop(Buffer::<u32>::from_bytes_aligned(
                    raw,
                    Alignment::of::<u32>(),
                ));
            },
            "Bytes length 5 must be a multiple of the scalar type's size 4",
        );
    }

    #[test]
    fn into_bytes_covers_empty_owned_sliced_and_shared_bytes_paths() {
        // Unbacked empty buffer.
        assert!(Buffer::<u32>::empty().into_bytes().is_empty());

        // Owned typed buffer sliced at non-zero offset preserves pointer and byte representation.
        let owned = buffer![0x0102_0304u32, 0x0506_0708, 0x090a_0b0c];
        let sliced = owned.slice(1..3);
        let sliced_ptr = sliced.as_ptr().cast::<u8>();
        let expected_bytes = sliced.as_bytes().to_vec();
        drop(owned);
        let bytes = sliced.into_bytes();
        assert_eq!(bytes.as_ptr(), sliced_ptr);
        assert_eq!(bytes.as_ref(), expected_bytes.as_slice());

        // Bytes-backed buffer sliced at non-zero offset takes the Bytes::slice path.
        let source = Bytes::from_static(&[10, 20, 30, 40, 50]);
        let buf = ByteBuffer::from(source).slice(1..4);
        let slice_ptr = buf.as_ptr();
        let sliced_bytes = buf.into_bytes();
        assert_eq!(sliced_bytes.as_ptr(), slice_ptr);
        assert_eq!(sliced_bytes.as_ref(), &[20, 30, 40]);

        // Shared Bytes-backed buffer (Arc strong_count > 1) keeps both views valid zero-copy.
        let shared = ByteBuffer::from(Bytes::from_static(&[1, 2, 3, 4]));
        let cloned = shared.clone();
        let shared_ptr = shared.as_ptr();
        let shared_bytes = shared.into_bytes();
        assert_eq!(shared_bytes.as_ptr(), shared_ptr);
        assert_eq!(shared_bytes.as_ref(), &[1, 2, 3, 4]);
        assert_eq!(cloned.as_slice(), &[1, 2, 3, 4]);
    }

    #[test]
    fn transmute_zero_copy_preserves_offset_alignment_and_sharing() {
        let base = Buffer::<u32>::copy_from_aligned([0u32, 1, u32::MAX, 42], Alignment::new(16));
        let sliced = base.slice_with_alignment(1..4, Alignment::of::<u32>());
        let ptr = sliced.as_ptr();

        // SAFETY: all bit patterns of u32 are valid i32 values.
        let transmuted: Buffer<i32> = unsafe { sliced.transmute() };
        assert_eq!(transmuted.as_ptr().cast::<u32>(), ptr);
        assert_eq!(transmuted.alignment(), Alignment::of::<u32>());
        assert_eq!(transmuted.as_slice(), &[1, -1, 42]);
        assert_eq!(base.as_slice(), &[0, 1, u32::MAX, 42]);
    }

    #[test]
    fn transmute_invalid_type_panics() {
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2];
                // SAFETY: panics on size check before reinterpreting memory.
                drop(unsafe { buf.transmute::<u16>() });
            },
            "Buffer type size mismatch",
        );
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2];
                // SAFETY: same size (4) but different alignment (4 vs 1); panics before reinterpreting.
                drop(unsafe { buf.transmute::<[u8; 4]>() });
            },
            "Buffer type alignment mismatch",
        );
    }

    #[test]
    fn aligned_zero_copy_vs_realign_copy_and_ensure_aligned() {
        let buf = ByteBuffer::copy_from_aligned([1u8, 2, 3, 4, 5, 6, 7, 8], Alignment::new(8));
        let ptr = buf.as_ptr();
        let ensured = buf.clone().ensure_aligned(Alignment::new(8));
        assert_eq!(ensured.as_ptr(), ptr);
        assert_eq!(ensured.alignment(), Alignment::new(8));

        let unaligned = buf.slice_unaligned(1..5);
        let unaligned_ptr = unaligned.as_ptr();
        let realigned = unaligned.aligned(Alignment::new(4));
        assert_ne!(realigned.as_ptr(), unaligned_ptr);
        assert!(realigned.is_aligned(Alignment::new(4)));
        assert_eq!(realigned.alignment(), Alignment::new(4));
        assert_eq!(realigned.as_slice(), &[2, 3, 4, 5]);
    }

    #[test]
    fn shared_owned_try_into_mut_returns_err_preserving_backing() {
        let buf = buffer![1u32, 2, 3];
        let clone = buf.clone();
        let ptr = buf.as_ptr();

        let Err(returned) = buf.try_into_mut() else {
            panic!("shared buffer must not become mutable")
        };
        assert_eq!(returned.as_ptr(), ptr);
        assert_eq!(returned.as_slice(), clone.as_slice());
    }

    #[test]
    fn ensure_aligned_and_advance_invalid_inputs_panic() {
        assert_panics_with(
            || {
                let unaligned = ByteBuffer::copy_from_aligned([0u8; 8], Alignment::new(8))
                    .slice_unaligned(1..5);
                drop(unaligned.ensure_aligned(Alignment::new(4)));
            },
            "Buffer is not aligned to requested alignment 4",
        );
        assert_panics_with(
            || {
                let mut buf = ByteBuffer::copy_from_aligned([0u8; 8], Alignment::new(4));
                buf.advance(1);
            },
            "Cannot advance buffer by 1 items, resulting alignment is not 4",
        );
        assert_panics_with(
            || {
                let mut buf = ByteBuffer::copy_from([1u8, 2, 3]);
                buf.advance(4);
            },
            "cannot advance past the buffer length",
        );
    }

    #[rstest]
    #[case::u32_align(Alignment::of::<u32>())]
    #[case::align_8(Alignment::new(8))]
    #[case::align_64(Alignment::new(64))]
    fn test_from_bytes_aligned_empty_accepts_unaligned_and_drops_backing(
        #[case] alignment: Alignment,
    ) {
        struct DropOwner {
            data: Vec<u8>,
            drops: Arc<AtomicUsize>,
        }

        impl AsRef<[u8]> for DropOwner {
            fn as_ref(&self) -> &[u8] {
                &self.data[1..1]
            }
        }

        impl Drop for DropOwner {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let from_new_u32 = Buffer::<u32>::from_bytes_aligned(Bytes::new(), alignment);
        assert!(from_new_u32.is_empty());
        assert_eq!(from_new_u32.alignment(), alignment);
        assert!(from_new_u32.is_aligned(alignment));
        assert!(from_new_u32.backing.is_none());

        let from_new_u8 = ByteBuffer::from_bytes_aligned(Bytes::new(), alignment);
        assert!(from_new_u8.is_empty());
        assert_eq!(from_new_u8.alignment(), alignment);
        assert!(from_new_u8.is_aligned(alignment));
        assert!(from_new_u8.backing.is_none());

        let drops = Arc::new(AtomicUsize::new(0));
        let empty_unaligned = Bytes::from_owner(DropOwner {
            data: vec![1, 2, 3, 4],
            drops: Arc::clone(&drops),
        });
        assert!(empty_unaligned.is_empty());
        assert_eq!(drops.load(Ordering::Relaxed), 0);

        let from_slice = Buffer::<u32>::from_bytes_aligned(empty_unaligned, alignment);
        assert!(from_slice.is_empty());
        assert_eq!(from_slice.alignment(), alignment);
        assert!(from_slice.is_aligned(alignment));
        assert!(from_slice.backing.is_none());
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[rstest]
    #[case::u32_align(Alignment::of::<u32>())]
    #[case::align_64(Alignment::new(64))]
    fn test_from_byte_buffer_aligned_empty_unaligned_drops_backing(#[case] alignment: Alignment) {
        let base = ByteBuffer::copy_from_aligned([0u8; 8], Alignment::new(8));
        let mut empty_unaligned = base.slice_unaligned(1..5);
        empty_unaligned.clear();
        assert_eq!(Arc::strong_count(base.backing.as_ref().unwrap()), 2);

        let typed = Buffer::<u32>::from_byte_buffer_aligned(empty_unaligned, alignment);
        assert!(typed.is_empty());
        assert_eq!(typed.alignment(), alignment);
        assert!(typed.is_aligned(alignment));
        assert!(typed.backing.is_none());
        assert_eq!(Arc::strong_count(base.backing.as_ref().unwrap()), 1);
    }

    #[rstest]
    #[case::unaligned_len(Alignment::none(), 3)]
    #[case::misaligned_tail(Alignment::new(4), 5)]
    #[case::aligned_len(Alignment::new(8), 8)]
    fn test_buf_advance_to_exhaustion_releases_backing_and_stays_aligned(
        #[case] alignment: Alignment,
        #[case] len: usize,
    ) {
        let base = ByteBuffer::copy_from_aligned(vec![1u8; len], alignment);
        let mut cursor = base.clone();
        assert_eq!(Arc::strong_count(base.backing.as_ref().unwrap()), 2);

        cursor.advance(len);
        assert!(cursor.is_empty());
        assert_eq!(cursor.alignment(), alignment);
        assert!(cursor.is_aligned(alignment));
        assert!(cursor.backing.is_none());
        assert_eq!(Arc::strong_count(base.backing.as_ref().unwrap()), 1);

        let typed = Buffer::<u32>::from_byte_buffer(cursor);
        assert!(typed.is_empty());
        assert!(typed.is_aligned(Alignment::of::<u32>()));
    }

    #[rstest]
    #[case::start(0)]
    #[case::unaligned_mid(3)]
    #[case::end(16)]
    fn test_slice_ref_with_alignment_empty_releases_backing(#[case] offset: usize) {
        let buf = ByteBuffer::copy_from_aligned([0u8; 16], Alignment::new(8));
        let empty = buf.slice_ref_with_alignment(&buf[offset..offset], Alignment::new(64));

        assert!(empty.is_empty());
        assert_eq!(empty.alignment(), Alignment::new(64));
        assert!(empty.is_aligned(Alignment::new(64)));
        assert!(empty.backing.is_none());
        assert_eq!(Arc::strong_count(buf.backing.as_ref().unwrap()), 1);
        assert!(buf.try_into_mut().is_ok());
    }

    #[test]
    fn test_empty_invalid_scalar_alignment_and_oob_still_panic() {
        assert_panics_with(
            || {
                drop(Buffer::<u32>::from_bytes_aligned(
                    Bytes::new(),
                    Alignment::new(2),
                ));
            },
            "must be compatible with the scalar type's alignment",
        );
        assert_panics_with(
            || {
                drop(Buffer::<u32>::from_byte_buffer_aligned(
                    ByteBuffer::empty(),
                    Alignment::new(2),
                ));
            },
            "must be compatible with the scalar type's alignment",
        );
        assert_panics_with(
            || {
                let buf = buffer![1u32, 2];
                drop(buf.slice_ref_with_alignment(&buf[0..0], Alignment::new(2)));
            },
            "slice_ref alignment must at least align to type T",
        );
        assert_panics_with(
            || {
                let buf = ByteBuffer::copy_from([0u8; 16]);
                let other = [0u8; 4];
                drop(buf.slice_ref_with_alignment(&other[0..0], Alignment::new(8)));
            },
            "slice_ref subset must be contained in the buffer",
        );
        assert_panics_with(
            || {
                let buf = ByteBuffer::copy_from([0u8; 16]);
                drop(buf.slice_ref_with_alignment(&[], Alignment::new(8)));
            },
            "slice_ref subset must be contained in the buffer",
        );
    }

    #[test]
    fn test_buf_advance_zero_preserves_backing_after_clear() {
        let mut buf = ByteBuffer::copy_from([1u8, 2, 3, 4]);
        buf.clear();
        buf.advance(0);
        assert!(buf.backing.is_some());
        assert!(buf.try_into_mut().is_ok());
    }

    #[test]
    fn test_from_empty_vec_needs_drop_has_no_backing() {
        let empty = Buffer::from(Vec::<String>::new());
        assert!(empty.is_empty());
        assert!(empty.backing.is_none());
    }

    #[test]
    fn test_backing_capacity_and_detach() {
        let big = ByteBuffer::copy_from(vec![42u8; 4096]);
        let small = big.slice(16..48);
        assert_eq!(small.len(), 32);
        assert!(small.backing_capacity() >= 4096);

        let detached = small.detach();
        assert_eq!(detached.as_slice(), small.as_slice());
        assert_eq!(detached.alignment(), small.alignment());
        assert!(detached.backing_capacity() < 4096);
        assert!(detached.backing_capacity() >= 32);

        let empty_detached = big.slice(0..0).detach();
        assert!(empty_detached.is_empty());
        assert_eq!(empty_detached.backing_capacity(), 0);
    }

    #[derive(Debug)]
    struct DropCounter {
        id: u32,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn sliced_transfer_drops_all_elements_on_unwind() {
        struct Element {
            index: usize,
            panic_at: usize,
            drops: Arc<[AtomicUsize; 6]>,
        }

        impl Drop for Element {
            fn drop(&mut self) {
                let previous = self.drops[self.index].fetch_add(1, Ordering::Relaxed);
                assert!(
                    previous != 0 || self.index != self.panic_at,
                    "discarded element"
                );
            }
        }

        // Discard two elements on each side. Panic in the first element
        // of either range so that slice cleanup must also drop its sibling.
        for panic_at in [0, 4] {
            let drops = Arc::new(std::array::from_fn::<_, 6, _>(|_| AtomicUsize::new(0)));
            let result = std::panic::catch_unwind(|| {
                let buffer = Buffer::from_iter((0..6).map(|index| Element {
                    index,
                    panic_at,
                    drops: Arc::clone(&drops),
                }));
                let slice = buffer.slice(2..4);
                drop(buffer);
                let result = slice.try_into_mut();
                assert!(result.is_ok());
            });
            let panic = result.expect_err("discarded element should panic");
            assert_eq!(panic.downcast_ref::<&str>(), Some(&"discarded element"));
            for count in drops.iter() {
                assert_eq!(count.load(Ordering::Relaxed), 1);
            }
        }
    }

    #[test]
    fn drop_counter_tracks_from_iter_slice_clone_and_try_into_mut() {
        assert_eq!(size_of::<Buffer<u64>>(), size_of::<Buffer<DropCounter>>());

        let drops = Arc::new(AtomicUsize::new(0));
        let make = |id| DropCounter {
            id,
            drops: Arc::clone(&drops),
        };

        // `Buffer::from_iter` + `slice` + `Clone`: all `orig_len` elements stay alive while any
        // slice/clone lives, and all `orig_len` elements drop once when the last handle drops.
        let buf = Buffer::from_iter((0..4).map(&make));
        let slice = buf.slice(1..3);
        let clone = slice.clone();
        drop(buf);
        assert_eq!(drops.load(Ordering::Relaxed), 0);

        let Err(clone) = clone.try_into_mut() else {
            panic!("shared DropCounter buffer must not convert to BufferMut");
        };
        assert_eq!(drops.load(Ordering::Relaxed), 0);

        drop(slice);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        assert_eq!(clone.iter().map(|v| v.id).collect::<Vec<_>>(), vec![1, 2]);

        drop(clone);
        assert_eq!(drops.load(Ordering::Relaxed), 4);

        // Unsliced `try_into_mut` round-trip transfers ownership zero-copy with zero drops.
        drops.store(0, Ordering::Relaxed);
        let buf = Buffer::from_iter((10..13).map(&make));
        let ptr = buf.as_ptr();
        let mut buf_mut = buf.try_into_mut().expect("unique DropCounter buffer");
        assert_eq!(buf_mut.as_ptr(), ptr);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        buf_mut.push(make(13));
        let buf = buf_mut.freeze();
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        assert_eq!(
            buf.iter().map(|v| v.id).collect::<Vec<_>>(),
            vec![10, 11, 12, 13]
        );
        drop(buf);
        assert_eq!(drops.load(Ordering::Relaxed), 4);

        // Sliced `try_into_mut` drops prefix and suffix immediately and keeps slice elements live.
        drops.store(0, Ordering::Relaxed);
        let buf = Buffer::from_iter((20..24).map(&make));
        let sliced = buf.slice(1..3);
        drop(buf);
        assert_eq!(drops.load(Ordering::Relaxed), 0);

        let mut buf_mut = sliced
            .try_into_mut()
            .expect("unique sliced DropCounter buffer");
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        assert_eq!(
            buf_mut.iter().map(|v| v.id).collect::<Vec<_>>(),
            vec![21, 22]
        );
        buf_mut.push(make(25));
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        drop(buf_mut);
        assert_eq!(drops.load(Ordering::Relaxed), 5);

        // `From<Vec<DropCounter>>` + `Buffer::clear` + `try_into_mut` drops cleared suffix cleanly.
        drops.store(0, Ordering::Relaxed);
        let mut buf = Buffer::from(vec![make(30), make(31)]);
        buf.clear();
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        let buf_mut = buf
            .try_into_mut()
            .expect("unique cleared Vec-backed buffer");
        assert!(buf_mut.is_empty());
        assert_eq!(drops.load(Ordering::Relaxed), 2);
    }
}
