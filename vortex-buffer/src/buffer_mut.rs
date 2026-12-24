// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::mem::MaybeUninit;
use std::alloc::Layout;
use std::any::type_name;
use std::cmp::max;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ops::DerefMut;

use itertools::Itertools;
use vortex_error::VortexExpect;
use vortex_error::vortex_panic;

use crate::Alignment;
use crate::Allocation;
use crate::BitBuffer;
use crate::Buffer;
use crate::BufferAllocatorRef;
use crate::ByteBufferMut;
use crate::ByteRepr;
use crate::debug::TruncatedDebug;
use crate::trusted_len::TrustedLen;

/// A mutable buffer that maintains a runtime-defined alignment through resizing operations.
///
/// Zero-sized element types are rejected at compile time when constructing a buffer.
///
/// ```compile_fail
/// use vortex_buffer::BufferMut;
/// let _ = BufferMut::<()>::empty();
/// ```
///
/// ```compile_fail
/// use vortex_buffer::BufferMut;
/// let _ = BufferMut::<()>::zeroed(3);
/// ```
pub struct BufferMut<T> {
    /// The owned allocation, including any bytes before `ptr` used for alignment.
    pub(crate) allocation: Allocation,
    /// The first element, aligned to `alignment`; it may dangle for an empty buffer.
    pub(crate) ptr: std::ptr::NonNull<T>,
    /// The number of initialized `T` values starting at `ptr`.
    pub(crate) length: usize,
    /// The number of `T` values that fit from `ptr`.
    pub(crate) capacity: usize,
    /// The minimum alignment maintained for `ptr` across reallocations.
    pub(crate) alignment: Alignment,
    /// Marks the buffer as logically owning values of `T` despite storing an erased allocation.
    pub(crate) _marker: std::marker::PhantomData<T>,
}

// SAFETY: BufferMut uniquely owns its allocation and only exposes T across threads.
unsafe impl<T: Send> Send for BufferMut<T> {}
// SAFETY: shared access to BufferMut only exposes shared access to T.
unsafe impl<T: Sync> Sync for BufferMut<T> {}

impl<T> Drop for BufferMut<T> {
    #[inline]
    fn drop(&mut self) {
        if const { std::mem::needs_drop::<T>() } {
            let len = std::mem::replace(&mut self.length, 0);
            if len > 0 {
                // SAFETY: `ptr` addresses `len` initialized `T` values in the uniquely owned
                // `self.allocation`, which drops after this `drop` body returns or unwinds.
                unsafe {
                    std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                        self.ptr.as_ptr(),
                        len,
                    ));
                }
            }
        }
    }
}

impl<T> BufferMut<T> {
    /// Create a new `BufferMut` with the requested alignment and capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_in(capacity, BufferAllocatorRef::statically_allocated())
    }

    /// Create a new `BufferMut` with the requested capacity and allocator.
    pub fn with_capacity_in(capacity: usize, allocator: BufferAllocatorRef) -> Self {
        Self::with_capacity_aligned_in(capacity, Alignment::of::<T>(), allocator)
    }

    /// Create a new `BufferMut` with the requested alignment and capacity.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`with_capacity_preferred_aligned`] to control the over-alignment.
    ///
    /// [`with_capacity_preferred_aligned`]: Self::with_capacity_preferred_aligned
    pub fn with_capacity_aligned(capacity: usize, alignment: Alignment) -> Self {
        Self::with_capacity_aligned_in(
            capacity,
            alignment,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Create a new `BufferMut` with the requested alignment, capacity, and allocator.
    pub fn with_capacity_aligned_in(
        capacity: usize,
        alignment: Alignment,
        allocator: BufferAllocatorRef,
    ) -> Self {
        Self::with_capacity_preferred_aligned_in(
            capacity,
            alignment,
            Some(Alignment::DEFAULT_ALIGNMENT),
            allocator,
        )
    }

    /// Create a new `BufferMut` with the requested alignment and capacity.
    ///
    /// The buffer reports `alignment`, but the underlying allocation is over-aligned to the larger
    /// of `alignment` and `preferred_alignment`.
    pub fn with_capacity_preferred_aligned(
        capacity: usize,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
    ) -> Self {
        Self::with_capacity_preferred_aligned_in(
            capacity,
            alignment,
            preferred_alignment,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Create a new allocator-backed `BufferMut` with a requested and preferred alignment.
    pub fn with_capacity_preferred_aligned_in(
        capacity: usize,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
        allocator: BufferAllocatorRef,
    ) -> Self {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        let actual = max(
            alignment,
            preferred_alignment.unwrap_or(Alignment::of::<u8>()),
        );

        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }

        let size = capacity
            .checked_mul(size_of::<T>())
            .vortex_expect("buffer capacity overflow");
        let layout = if size == 0 {
            Layout::from_size_align(0, actual.as_usize())
                .unwrap_or_else(|_| vortex_panic!("invalid empty buffer alignment"))
        } else {
            let allocation_size = size
                .checked_add(actual.as_usize())
                .vortex_expect("buffer capacity overflow");
            Layout::from_size_align(allocation_size, 1).unwrap_or_else(|_| {
                vortex_panic!("buffer capacity exceeds maximum allocation size")
            })
        };
        let allocation = Allocation::allocate(layout, allocator);
        let offset = allocation.ptr().as_ptr().align_offset(actual.as_usize());
        // SAFETY: the allocation includes enough padding to reach this aligned pointer.
        let ptr = unsafe { allocation.ptr().add(offset).cast() };
        let capacity = (allocation.size() - offset) / size_of::<T>();
        Self {
            allocation,
            ptr,
            length: 0,
            capacity,
            alignment,
            _marker: Default::default(),
        }
    }

    /// Create a new zeroed `BufferMut`.
    ///
    /// ```compile_fail,E0277
    /// use std::num::NonZeroU8;
    /// use vortex_buffer::BufferMut;
    ///
    /// let _ = BufferMut::<NonZeroU8>::zeroed(1);
    /// ```
    pub fn zeroed(len: usize) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_in(len, BufferAllocatorRef::statically_allocated())
    }

    /// Create a new zeroed `BufferMut` with the requested allocator.
    pub fn zeroed_in(len: usize, allocator: BufferAllocatorRef) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_aligned_in(len, Alignment::of::<T>(), allocator)
    }

    /// Create a new zeroed `BufferMut` with the requested alignment.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`zeroed_preferred_aligned`] to control the over-alignment.
    ///
    /// [`zeroed_preferred_aligned`]: Self::zeroed_preferred_aligned
    pub fn zeroed_aligned(len: usize, alignment: Alignment) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_aligned_in(len, alignment, BufferAllocatorRef::statically_allocated())
    }

    /// Create a zeroed `BufferMut` with an alignment and allocator.
    pub fn zeroed_aligned_in(
        len: usize,
        alignment: Alignment,
        allocator: BufferAllocatorRef,
    ) -> Self
    where
        T: ByteRepr,
    {
        Self::zeroed_preferred_aligned_in(
            len,
            alignment,
            Some(Alignment::DEFAULT_ALIGNMENT),
            allocator,
        )
    }

    /// Create a new zeroed `BufferMut` with the requested alignment.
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
        Self::zeroed_preferred_aligned_in(
            len,
            alignment,
            preferred_alignment,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Create a zeroed allocator-backed buffer with a requested and preferred alignment.
    pub fn zeroed_preferred_aligned_in(
        len: usize,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
        allocator: BufferAllocatorRef,
    ) -> Self
    where
        T: ByteRepr,
    {
        const { assert!(size_of::<T>() != 0, "ZSTs are not supported") };
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }
        let preferred_alignment = preferred_alignment.unwrap_or(Alignment::of::<u8>());
        let actual_alignment = max(preferred_alignment, alignment);
        let size = len
            .checked_mul(size_of::<T>())
            .vortex_expect("buffer length overflow");
        let layout = if size == 0 {
            Layout::from_size_align(0, actual_alignment.as_usize())
                .unwrap_or_else(|_| vortex_panic!("invalid empty buffer alignment"))
        } else {
            let allocation_size = size
                .checked_add(actual_alignment.as_usize())
                .vortex_expect("buffer length overflow");
            Layout::from_size_align(allocation_size, 1)
                .unwrap_or_else(|_| vortex_panic!("buffer length exceeds maximum allocation size"))
        };
        let allocation = Allocation::allocate_zeroed(layout, allocator);
        let offset = allocation
            .ptr()
            .as_ptr()
            .align_offset(actual_alignment.as_usize());
        // SAFETY: the allocation includes enough padding to reach this aligned pointer.
        let ptr = unsafe { allocation.ptr().add(offset).cast() };
        let capacity = (allocation.size() - offset) / size_of::<T>();
        Self {
            allocation,
            ptr,
            length: len,
            capacity,
            alignment,
            _marker: Default::default(),
        }
    }

    /// Create a new empty `BufferMut` with the provided alignment.
    pub fn empty() -> Self {
        Self::empty_aligned(Alignment::of::<T>())
    }

    /// Create a new empty `BufferMut` with the provided alignment.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`empty_preferred_aligned`] to control the over-alignment.
    ///
    /// [`empty_preferred_aligned`]: Self::empty_preferred_aligned
    pub fn empty_aligned(alignment: Alignment) -> Self {
        Self::empty_aligned_in(alignment, BufferAllocatorRef::statically_allocated())
    }

    /// Create an empty `BufferMut` with an alignment and allocator.
    pub fn empty_aligned_in(alignment: Alignment, allocator: BufferAllocatorRef) -> Self {
        Self::with_capacity_aligned_in(0, alignment, allocator)
    }

    /// Create a new empty `BufferMut` with the provided alignment.
    ///
    /// The buffer reports `alignment`, but the underlying allocation is over-aligned to the larger
    /// of `alignment` and `preferred_alignment`.
    pub fn empty_preferred_aligned(
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
    ) -> Self {
        BufferMut::with_capacity_preferred_aligned_in(
            0,
            alignment,
            preferred_alignment,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Create a new full `BufferMut` with the given value.
    pub fn full(item: T, len: usize) -> Self
    where
        T: Copy,
    {
        Self::full_in(item, len, BufferAllocatorRef::statically_allocated())
    }

    /// Create a full `BufferMut` with the given value and allocator.
    pub fn full_in(item: T, len: usize, allocator: BufferAllocatorRef) -> Self
    where
        T: Copy,
    {
        let mut buffer = BufferMut::<T>::with_capacity_in(len, allocator);
        buffer.push_n(item, len);
        buffer
    }

    /// Create a mutable scalar buffer by copying the contents of the slice.
    pub fn copy_from(other: impl AsRef<[T]>) -> Self
    where
        T: Copy,
    {
        Self::copy_from_in(other, BufferAllocatorRef::statically_allocated())
    }

    /// Create a mutable scalar buffer by copying with the given allocator.
    pub fn copy_from_in(other: impl AsRef<[T]>, allocator: BufferAllocatorRef) -> Self
    where
        T: Copy,
    {
        Self::copy_from_aligned_in(other, Alignment::of::<T>(), allocator)
    }

    /// Create a mutable scalar buffer with the alignment by copying the contents of the slice.
    ///
    /// The allocation is over-aligned to [`Alignment::DEFAULT_ALIGNMENT`] when that is larger than
    /// `alignment`. Use [`copy_from_preferred_aligned`] to control the over-alignment.
    ///
    /// [`copy_from_preferred_aligned`]: Self::copy_from_preferred_aligned
    ///
    /// ## Panics
    ///
    /// Panics when the requested alignment isn't itself aligned to type T.
    pub fn copy_from_aligned(other: impl AsRef<[T]>, alignment: Alignment) -> Self
    where
        T: Copy,
    {
        Self::copy_from_aligned_in(other, alignment, BufferAllocatorRef::statically_allocated())
    }

    /// Copy values into a mutable buffer with the given alignment and allocator.
    pub fn copy_from_aligned_in(
        other: impl AsRef<[T]>,
        alignment: Alignment,
        allocator: BufferAllocatorRef,
    ) -> Self
    where
        T: Copy,
    {
        Self::copy_from_preferred_aligned_in(
            other,
            alignment,
            Some(Alignment::DEFAULT_ALIGNMENT),
            allocator,
        )
    }

    /// Create a mutable scalar buffer with the alignment by copying the contents of the slice.
    ///
    /// The buffer reports `alignment`, but the underlying allocation is over-aligned to the larger
    /// of `alignment` and `preferred_alignment`.
    ///
    /// ## Panics
    ///
    /// Panics when the requested alignment isn't itself aligned to type T.
    pub fn copy_from_preferred_aligned(
        other: impl AsRef<[T]>,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
    ) -> Self
    where
        T: Copy,
    {
        Self::copy_from_preferred_aligned_in(
            other,
            alignment,
            preferred_alignment,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Copy values with the given allocator, requested alignment, and preferred alignment.
    pub fn copy_from_preferred_aligned_in(
        other: impl AsRef<[T]>,
        alignment: Alignment,
        preferred_alignment: Option<Alignment>,
        allocator: BufferAllocatorRef,
    ) -> Self
    where
        T: Copy,
    {
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            vortex_panic!("Given alignment is not aligned to type T")
        }
        let other = other.as_ref();
        let mut buffer = Self::with_capacity_preferred_aligned_in(
            other.len(),
            alignment,
            preferred_alignment,
            allocator,
        );
        buffer.extend_from_slice(other);
        debug_assert_eq!(buffer.alignment(), alignment);
        buffer
    }

    /// Get the alignment of the buffer.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn alignment(&self) -> Alignment {
        self.alignment
    }

    /// Takes the buffer, leaving an empty buffer with the same alignment and allocator.
    pub fn take(&mut self) -> Self {
        let replacement =
            Self::empty_aligned_in(self.alignment, self.allocation.allocator().clone());
        std::mem::replace(self, replacement)
    }

    /// Returns the length of the buffer.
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

    /// Returns the capacity of the buffer.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns a raw pointer to the buffer's data.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a mutable raw pointer to the buffer's data.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Returns a slice over the buffer of elements of type T.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: ptr is in the live allocation and construction checks its alignment.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.length) }
    }

    /// Returns a slice over the buffer of elements of type T.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: BufferMut uniquely owns the allocation and the initialized range is in bounds.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.length) }
    }

    /// Clear the buffer, retaining any existing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Shortens the buffer, keeping the first `len` elements and dropping the
    /// rest.
    ///
    /// If `len` is greater than or equal to the buffer's current length, this
    /// has no effect.
    ///
    /// Existing underlying capacity is preserved.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len < self.length {
            let old_len = self.length;
            self.length = len;
            if const { std::mem::needs_drop::<T>() } {
                // SAFETY: `self.length` has already been reduced to `len`, and `len..old_len`
                // holds initialized `T` values within the uniquely owned allocation.
                unsafe {
                    std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                        self.ptr.as_ptr().add(len),
                        old_len - len,
                    ));
                }
            }
        }
    }

    /// Shrinks the capacity of the buffer as much as possible while keeping its alignment.
    ///
    /// Has the same intent as [`Vec::shrink_to_fit`]: the allocator is asked to shrink the
    /// allocation in place (a `realloc`), which usually avoids copying the data. If the
    /// allocation does not guarantee the buffer's alignment, up to `alignment - 1` bytes of
    /// padding are kept so the data can be realigned when the allocator moves the block. The data
    /// also keeps its offset within the allocation, so the capacity may remain slightly larger
    /// than the length, and a buffer with no slack after that padding is left unchanged. A buffer
    /// whose data starts after a prefix, such as a slice turned back into a `BufferMut`, is copied
    /// once into a new allocation instead.
    ///
    /// ```
    /// use vortex_buffer::BufferMut;
    ///
    /// let mut buffer = BufferMut::<u32>::with_capacity(1024);
    /// buffer.extend_from_slice(&[1, 2, 3]);
    /// buffer.shrink_to_fit();
    /// assert_eq!(buffer.as_slice(), &[1, 2, 3]);
    /// assert!(buffer.capacity() < 1024);
    /// ```
    pub fn shrink_to_fit(&mut self) {
        if self.allocation.size() == 0 {
            return;
        }

        let alignment = self.alignment.as_usize();
        if self.length == 0 {
            *self = Self::empty_aligned_in(self.alignment, self.allocation.allocator().clone());
            return;
        }

        let data_bytes = self.length * size_of::<T>();
        // A block aligned to the buffer's alignment keeps the data aligned at the same offset
        // wherever the allocator moves it. A less aligned block needs padding to realign the data
        // afterwards.
        let padding = if self.allocation.alignment() >= alignment {
            0
        } else {
            alignment - 1
        };
        let offset = self.ptr.cast::<u8>().addr().get() - self.allocation.ptr().addr().get();

        // Constructors place the data at an offset of up to the over-alignment, and a realignment
        // below moves it by at most the padding. A larger offset is a prefix left by slicing,
        // which a shrink would keep, so copy the data once into a new allocation instead.
        let max_offset = alignment.max(Alignment::DEFAULT_ALIGNMENT.as_usize()) + padding;
        if offset > max_offset {
            let offset = self.reallocate_exact(data_bytes + padding, data_bytes);
            self.set_data_offset(offset);
            return;
        }

        // Keep the data where it is, so a shrink in place copies nothing.
        let new_size = offset + data_bytes + padding;
        if self.allocation.size() <= new_size {
            return;
        }

        if !self.allocation.shrink(new_size) {
            return;
        }

        // `align_offset` rather than the address, so Miri's symbolic alignment check agrees.
        let shift = self
            .allocation
            .ptr()
            .as_ptr()
            .wrapping_add(offset)
            .align_offset(alignment);

        if shift != 0 {
            // The block moved to an address that misaligns the data. Move the data forward to the
            // next aligned offset, so that the slack after it stays within the padding and a
            // second call does nothing.
            //
            // SAFETY: the shrink preserved the first new_size bytes, which hold the data at
            // offset. shift < alignment, so offset + shift + data_bytes <= new_size; copy permits
            // overlap.
            unsafe {
                std::ptr::copy(
                    self.allocation.ptr().as_ptr().add(offset),
                    self.allocation.ptr().as_ptr().add(offset + shift),
                    data_bytes,
                );
            }
        }

        self.set_data_offset(offset + shift);
    }

    /// Points the buffer at its data, which starts `offset` bytes into the allocation.
    fn set_data_offset(&mut self, offset: usize) {
        // SAFETY: callers pass an offset aligned to the buffer's alignment from which the data
        // lies within the allocation.
        self.ptr = unsafe { self.allocation.ptr().add(offset).cast() };
        self.capacity = (self.allocation.size() - offset) / size_of::<T>();
    }

    /// Copies the data into a new allocation of `size` bytes with the same layout alignment and
    /// allocator, and returns the aligned offset of the data in it.
    fn reallocate_exact(&mut self, size: usize, data_bytes: usize) -> usize {
        let layout = Layout::from_size_align(size, self.allocation.alignment())
            .unwrap_or_else(|_| vortex_panic!("buffer capacity exceeds maximum allocation size"));
        let allocation = Allocation::allocate(layout, self.allocation.allocator().clone());

        let offset = allocation
            .ptr()
            .as_ptr()
            .align_offset(self.alignment.as_usize());

        // SAFETY: self.ptr addresses data_bytes of live data. The new allocation is disjoint and
        // its padding leaves room for those bytes after offset.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.cast::<u8>().as_ptr(),
                allocation.ptr().as_ptr().add(offset),
                data_bytes,
            );
        }

        self.allocation = allocation;
        offset
    }

    /// Reserves capacity for at least `additional` more elements to be inserted in the buffer.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if additional <= self.capacity() - self.length {
            // We can fit the additional bytes in the remaining capacity. Nothing to do.
            return;
        }

        // Otherwise, reserve additional + alignment bytes in case we need to realign the buffer.
        self.reserve_allocate(additional);
    }

    /// Keeps allocation work out of the inline fast path in [`Self::reserve`].
    ///
    /// Buffer capacity measures the space available from the data pointer. The allocation also
    /// includes any bytes before that pointer, which can come from alignment padding or slicing.
    /// The new layout follows the buffer growth policy without retaining that old prefix.
    ///
    /// For a byte buffer:
    ///
    /// ```text
    /// Before reserve(100): allocation = 1,000 bytes, capacity = 100 bytes.
    /// | 900 bytes before slice | 100 data |
    ///                          ^ data pointer
    ///
    /// After reserve(100): allocation = 257 bytes, capacity = 256 bytes.
    /// | 100 data | 156 spare | 1 unused |
    /// ^ data pointer
    /// ```
    ///
    /// [`Allocator::grow`] requires the new allocation to be at least as large as the entire old
    /// allocation. If the new layout is smaller, allocate a separate block and copy the initialized
    /// data instead of violating that safety contract.
    ///
    /// [`Allocator::grow`]: allocator_api2::alloc::Allocator::grow
    fn reserve_allocate(&mut self, additional: usize) {
        let required_capacity = self
            .length
            .checked_add(additional)
            .vortex_expect("buffer capacity overflow");
        let required_bytes = required_capacity
            .checked_mul(size_of::<T>())
            .vortex_expect("buffer capacity overflow");
        let capacity_bytes = self
            .capacity
            .checked_mul(size_of::<T>())
            .vortex_expect("buffer capacity overflow");
        let new_capacity_bytes = required_bytes
            .max(capacity_bytes.saturating_mul(2))
            .max(Alignment::DEFAULT_ALIGNMENT.as_usize());

        // Reserve space before the data so its pointer can satisfy the buffer's alignment.
        let data_alignment = self.alignment.as_usize();
        let new_allocation_bytes = new_capacity_bytes
            .checked_add(data_alignment)
            .vortex_expect("buffer capacity overflow");
        let allocation_alignment = if self.allocation.size() == 0 {
            1
        } else {
            self.allocation.alignment()
        };
        let new_layout = Layout::from_size_align(new_allocation_bytes, allocation_alignment)
            .unwrap_or_else(|_| vortex_panic!("buffer capacity exceeds maximum allocation size"));
        let initialized_bytes = self.length * size_of::<T>();

        // The default global allocator (`is_statically_allocated`) uses allocate-and-copy. Custom
        // allocators must also allocate and copy when the new layout is smaller, because
        // `Allocator::grow` forbids shrinking.
        let needs_new_allocation = self.allocation.allocator().is_statically_allocated()
            || new_layout.size() < self.allocation.size();

        let data_offset = if needs_new_allocation {
            let new_allocation =
                Allocation::allocate(new_layout, self.allocation.allocator().clone());
            let new_data_offset = new_allocation.ptr().as_ptr().align_offset(data_alignment);

            // SAFETY: self.ptr addresses initialized_bytes of live data. The new allocation has
            // room for those bytes after alignment padding and is disjoint from the old allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr.cast::<u8>().as_ptr(),
                    new_allocation.ptr().as_ptr().add(new_data_offset),
                    initialized_bytes,
                );
            }

            self.allocation = new_allocation;

            new_data_offset
        } else {
            let old_data_offset =
                self.ptr.cast::<u8>().addr().get() - self.allocation.ptr().addr().get();
            self.allocation.grow(new_layout);

            let new_data_offset = self.allocation.ptr().as_ptr().align_offset(data_alignment);

            if new_data_offset != old_data_offset {
                // SAFETY: grow preserved initialized_bytes at old_data_offset. The reserved padding
                // leaves room for the data at new_data_offset, and copy permits overlap.
                unsafe {
                    std::ptr::copy(
                        self.allocation.ptr().as_ptr().add(old_data_offset),
                        self.allocation.ptr().as_ptr().add(new_data_offset),
                        initialized_bytes,
                    );
                }
            }

            new_data_offset
        };

        // SAFETY: data_offset satisfies the required alignment and leaves new_capacity_bytes
        // available within the allocation.
        self.ptr = unsafe { self.allocation.ptr().add(data_offset).cast() };
        self.capacity = new_capacity_bytes / size_of::<T>();
    }

    /// Returns the spare capacity of the buffer as a slice of `MaybeUninit<T>`.
    /// Has identical semantics to [`Vec::spare_capacity_mut`].
    ///
    /// The returned slice can be used to fill the buffer with data (e.g. by
    /// reading from a file) before marking the data as initialized using the
    /// [`set_len`] method.
    ///
    /// Note that the returned slice may be larger than the capacity requested at
    /// construction, since the underlying allocation can be rounded up (e.g. to
    /// satisfy alignment requirements).
    ///
    /// [`set_len`]: BufferMut::set_len
    /// [`Vec::spare_capacity_mut`]: Vec::spare_capacity_mut
    ///
    /// # Examples
    ///
    /// ```
    /// use vortex_buffer::BufferMut;
    ///
    /// // Allocate vector big enough for 10 elements.
    /// let mut b = BufferMut::<u64>::with_capacity(10);
    ///
    /// // Fill in the first 3 elements.
    /// let uninit = b.spare_capacity_mut();
    /// uninit[0].write(0);
    /// uninit[1].write(1);
    /// uninit[2].write(2);
    ///
    /// // Mark the first 3 elements of the vector as being initialized.
    /// unsafe {
    ///     b.set_len(3);
    /// }
    ///
    /// assert_eq!(b.as_slice(), &[0u64, 1, 2]);
    /// ```
    #[inline]
    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
        // SAFETY: offset + length is within the allocation and points at spare capacity.
        let dst = unsafe { self.as_mut_ptr().add(self.length) }.cast::<MaybeUninit<T>>();
        unsafe { std::slice::from_raw_parts_mut(dst, self.capacity() - self.length) }
    }

    /// Sets the length of the buffer.
    ///
    /// # Safety
    ///
    /// - `new_len` must be less than or equal to [`capacity()`].
    /// - The elements at `old_len..new_len` must be initialized.
    ///
    /// [`capacity()`]: Self::capacity
    #[inline]
    pub unsafe fn set_len(&mut self, len: usize) {
        debug_assert!(len <= self.capacity());
        self.length = len;
    }

    /// Appends a scalar to the buffer.
    #[inline]
    pub fn push(&mut self, value: T) {
        self.reserve(1);
        unsafe { self.push_unchecked(value) }
    }

    /// Appends a scalar to the buffer without checking for sufficient capacity.
    ///
    /// ## Safety
    ///
    /// The caller must ensure there is sufficient capacity in the array.
    #[inline]
    pub unsafe fn push_unchecked(&mut self, item: T) {
        // SAFETY: the caller ensures we have sufficient capacity
        unsafe {
            let dst = self.as_mut_ptr().add(self.length);
            dst.write(item);
        }
        self.length += 1;
    }

    /// Appends n scalars to the buffer.
    ///
    /// This function is slightly more optimized than `extend(iter::repeat_n(item, b))`.
    #[inline]
    pub fn push_n(&mut self, item: T, n: usize)
    where
        T: Copy,
    {
        self.reserve(n);
        unsafe { self.push_n_unchecked(item, n) }
    }

    /// Appends n scalars to the buffer.
    ///
    /// ## Safety
    ///
    /// The caller must ensure there is sufficient capacity in the array.
    #[inline]
    pub unsafe fn push_n_unchecked(&mut self, item: T, n: usize)
    where
        T: Copy,
    {
        // SAFETY: the caller guarantees enough spare capacity.
        let mut dst = unsafe { self.as_mut_ptr().add(self.length) };
        // SAFETY: we checked the capacity in the reserve call
        unsafe {
            let end = dst.add(n);
            while dst < end {
                dst.write(item);
                dst = dst.add(1);
            }
        }
        self.length += n;
    }

    /// Appends a slice by copying its elements, growing the internal buffer as needed.
    ///
    /// This does not call [`Clone::clone`].
    ///
    /// # Example
    ///
    /// ```
    /// use vortex_buffer::BufferMut;
    ///
    /// let mut buffer = BufferMut::from_iter([1, 2]);
    /// buffer.extend_from_slice(&[3, 4]);
    /// assert_eq!(buffer.as_slice(), &[1, 2, 3, 4]);
    /// ```
    ///
    /// Elements must implement `Copy`, even when they implement `Clone`.
    ///
    /// ```compile_fail,E0277
    /// use vortex_buffer::BufferMut;
    ///
    /// #[derive(Clone)]
    /// struct NotCopy(u32);
    ///
    /// let mut buffer = BufferMut::with_capacity(1);
    /// buffer.extend_from_slice(&[NotCopy(1)]);
    /// ```
    #[inline]
    pub fn extend_from_slice(&mut self, slice: &[T])
    where
        T: Copy,
    {
        self.reserve(slice.len());
        let dst = self
            .spare_capacity_mut()
            .get_mut(..slice.len())
            .vortex_expect("reserve guarantees sufficient spare capacity");
        dst.write_copy_of_slice(slice);
        self.length += slice.len();
    }

    /// Overwrites each element whose bit is set in `positions` with `value`.
    ///
    /// Elements whose bit is unset keep their values. When `USE_RUNS` is true, this fills each
    /// contiguous run of set bits as a slice. When false, this writes one element per set bit.
    ///
    /// # Panics
    ///
    /// Panics if `positions` and the buffer have different lengths.
    ///
    /// # Example
    ///
    /// ```
    /// use vortex_buffer::BitBuffer;
    /// use vortex_buffer::BufferMut;
    ///
    /// let mut buffer = BufferMut::from_iter([1, 2, 3, 4]);
    /// buffer.fill_where::<false>(&BitBuffer::from_iter([true, false, false, true]), 0);
    /// assert_eq!(buffer.as_slice(), &[0, 2, 3, 0]);
    /// ```
    #[inline]
    pub fn fill_where<const USE_RUNS: bool>(&mut self, positions: &BitBuffer, value: T)
    where
        T: Copy,
    {
        assert_eq!(
            positions.len(),
            self.len(),
            "fill_where requires one position bit per buffer element",
        );

        if USE_RUNS {
            let values = self.as_mut_slice();
            for (start, end) in positions.set_slices() {
                values[start..end].fill(value);
            }
        } else {
            for index in positions.set_indices() {
                self[index] = value;
            }
        }
    }

    /// Return the [`ByteBufferMut`] for this [`BufferMut`].
    pub fn into_byte_buffer(self) -> ByteBufferMut
    where
        T: ByteRepr,
    {
        let capacity = self
            .capacity
            .checked_mul(size_of::<T>())
            .vortex_expect("buffer capacity overflow");
        let this = ManuallyDrop::new(self);
        // SAFETY: `this` is wrapped in `ManuallyDrop` and `T: ByteRepr` implies `T: Copy`.
        let allocation = unsafe { std::ptr::read(&raw const this.allocation) };
        ByteBufferMut {
            allocation,
            ptr: this.ptr.cast(),
            length: this.length * size_of::<T>(),
            capacity,
            alignment: this.alignment,
            _marker: Default::default(),
        }
    }

    /// Freeze the `BufferMut` into a `Buffer`.
    pub fn freeze(self) -> Buffer<T> {
        let this = ManuallyDrop::new(self);
        let offset = this.ptr.cast::<u8>().addr().get() - this.allocation.ptr().addr().get();
        // SAFETY: `this` is wrapped in `ManuallyDrop`, transferring ownership of `allocation`
        // and any initialized `T` elements to the returned `Buffer`.
        let allocation = unsafe { std::ptr::read(&raw const this.allocation) };
        if const { std::mem::needs_drop::<T>() } {
            // SAFETY: The live slice starts at this aligned offset and contains
            // `length` initialized elements. ManuallyDrop relinquishes their sole owner.
            unsafe {
                Buffer::from_dropped_allocation(allocation, offset, this.length, this.alignment)
            }
        } else {
            Buffer::from_allocation(allocation, offset, this.length, this.alignment)
        }
    }

    /// Return a `BufferMut<T>` with the same data as this one with the given alignment.
    ///
    /// If the data is already properly aligned, this is a metadata-only operation.
    ///
    /// If the data is not aligned, we copy it into a new allocation.
    pub fn aligned(mut self, alignment: Alignment) -> Self
    where
        T: Copy,
    {
        if !alignment.is_aligned_to(Alignment::of::<T>()) {
            misaligned_scalar_type(alignment, Alignment::of::<T>());
        }
        if self.as_ptr().align_offset(alignment.as_usize()) == 0 {
            self.alignment = alignment;
            self
        } else {
            let capacity = self.capacity();
            let allocator = self.allocation.allocator().clone();
            let mut aligned = Self::with_capacity_aligned_in(capacity, alignment, allocator);
            aligned.extend_from_slice(&self);
            aligned.capacity = capacity;
            aligned
        }
    }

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
    pub unsafe fn transmute<U>(self) -> BufferMut<U> {
        assert_eq!(size_of::<T>(), size_of::<U>(), "Buffer type size mismatch");
        assert_eq!(
            align_of::<T>(),
            align_of::<U>(),
            "Buffer type alignment mismatch"
        );

        let this = ManuallyDrop::new(self);
        // SAFETY: `this` is wrapped in `ManuallyDrop`, transferring ownership of `allocation`
        // and the initialized elements to `BufferMut<U>`.
        let allocation = unsafe { std::ptr::read(&raw const this.allocation) };
        BufferMut {
            allocation,
            ptr: this.ptr.cast(),
            length: this.length,
            capacity: this.capacity,
            alignment: this.alignment,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<T: Copy> Clone for BufferMut<T> {
    fn clone(&self) -> Self {
        let mut buffer = BufferMut::<T>::with_capacity_aligned_in(
            self.capacity(),
            self.alignment,
            self.allocation.allocator().clone(),
        );
        buffer.extend_from_slice(self.as_slice());
        buffer
    }
}

impl<T: PartialEq> PartialEq for BufferMut<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for BufferMut<T> {}

impl<T: Debug> Debug for BufferMut<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(&format!("BufferMut<{}>", type_name::<T>()))
            .field("length", &self.length)
            .field("alignment", &self.alignment)
            .field("as_slice", &TruncatedDebug(self.as_slice()))
            .finish()
    }
}

impl<T> Default for BufferMut<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> Deref for BufferMut<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T> DerefMut for BufferMut<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for BufferMut<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsMut<[T]> for BufferMut<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> BufferMut<T> {
    /// A helper method for the two [`Extend`] implementations.
    ///
    /// We use the lower bound hint on the iterator to manually write data, and then we continue to
    /// push items normally past the lower bound.
    fn extend_iter(&mut self, mut iter: impl Iterator<Item = T>) {
        // Since we do not know the length of the iterator, we can only guess how much memory we
        // need to reserve. Note that these hints may be inaccurate.
        let (lower_bound, _) = iter.size_hint();

        // We choose not to use the optional upper bound size hint to match the standard library.

        self.reserve(lower_bound);

        let unwritten = self.capacity() - self.len();

        // We store `begin` in the case that the lower bound hint is incorrect.
        let begin: *const T = self.spare_capacity_mut().as_mut_ptr().cast();
        let mut guard = ExtendGuard {
            begin,
            dst: begin.cast_mut(),
            length: &mut self.length,
        };

        // As a first step, we manually iterate the iterator up to the known capacity.
        for _ in 0..unwritten {
            let Some(item) = iter.next() else {
                // The lower bound hint may be incorrect.
                break;
            };

            // SAFETY: We have reserved enough capacity to hold this item, and `dst` is a pointer
            // derived from a valid reference to byte data.
            unsafe { guard.dst.write(item) };

            // Note: We used to have `dst.add(iteration).write(item)`, here. However this was much
            // slower than just incrementing `dst`.
            // SAFETY: The offsets fits in `isize`, and because we were able to reserve the memory
            // we know that `add` will not overflow.
            unsafe { guard.dst = guard.dst.add(1) };
        }

        drop(guard);

        // Finally, since the iterator will have arbitrarily more items to yield, we push the
        // remaining items normally.
        iter.for_each(|item| self.push(item));
    }

    /// Extends the `BufferMut` with an iterator with `TrustedLen`.
    ///
    /// The caller guarantees that the iterator will have a trusted upper bound, which allows the
    /// implementation to reserve all of the memory needed up front.
    pub fn extend_trusted<I: TrustedLen<Item = T>>(&mut self, iter: I) {
        let (_, upper_bound) = iter.size_hint();
        self.reserve(
            upper_bound
                .vortex_expect("`TrustedLen` iterator somehow didn't have valid upper bound"),
        );

        let begin: *const T = self.spare_capacity_mut().as_mut_ptr().cast();
        let mut guard = ExtendGuard {
            begin,
            dst: begin.cast_mut(),
            length: &mut self.length,
        };

        iter.for_each(|item| {
            // SAFETY: We have reserved enough capacity to hold this item, and `dst` is a pointer
            // derived from a valid reference to byte data.
            unsafe { guard.dst.write(item) };

            // Note: We used to have `dst.add(iteration).write(item)`, here. However this was much
            // slower than just incrementing `dst`.
            // SAFETY: The offset fits in `isize`, and because we were able to reserve the memory
            // we know that `add` will not overflow.
            unsafe { guard.dst = guard.dst.add(1) };
        });

        drop(guard);
    }

    /// Creates a `BufferMut` from an iterator with a trusted length.
    ///
    /// Internally, this calls [`extend_trusted()`](Self::extend_trusted).
    pub fn from_trusted_len_iter<I>(iter: I) -> Self
    where
        I: TrustedLen<Item = T>,
    {
        let (_, upper_bound) = iter.size_hint();
        let mut buffer = Self::with_capacity(
            upper_bound
                .vortex_expect("`TrustedLen` iterator somehow didn't have valid upper bound"),
        );

        buffer.extend_trusted(iter);
        buffer
    }

    /// Like [`extend_trusted()`](Self::extend_trusted), but the iterator yields `Result<T, E>`
    /// and the extension short-circuits on the first `Err`.
    ///
    /// On error, items written before the failure remain in the buffer.
    pub fn try_extend_trusted<E, I>(&mut self, iter: I) -> Result<(), E>
    where
        I: TrustedLen<Item = Result<T, E>>,
    {
        iter.process_results(|values| self.extend_trusted(values))
    }

    /// Like [`from_trusted_len_iter()`](Self::from_trusted_len_iter), but the iterator yields
    /// `Result<T, E>` and construction short-circuits on the first `Err`.
    pub fn try_from_trusted_len_iter<E, I>(iter: I) -> Result<Self, E>
    where
        I: TrustedLen<Item = Result<T, E>>,
    {
        iter.process_results(|values| Self::from_trusted_len_iter(values))
    }
}

impl<T> Extend<T> for BufferMut<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.extend_iter(iter.into_iter())
    }
}

impl<'a, T> Extend<&'a T> for BufferMut<T>
where
    T: Copy + 'a,
{
    #[inline]
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        self.extend_iter(iter.into_iter().copied())
    }
}

impl<T> FromIterator<T> for BufferMut<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut buffer = Self::with_capacity(iter.size_hint().0);
        buffer.extend(iter);
        buffer
    }
}

struct ExtendGuard<'a, T> {
    begin: *const T,
    dst: *mut T,
    length: &'a mut usize,
}

impl<T> Drop for ExtendGuard<'_, T> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: `dst` starts at `begin` and advances by one for each written item in the
        // reserved allocation, so `dst >= begin` within the same allocated object.
        let items_written = unsafe { self.dst.offset_from_unsigned(self.begin) };
        *self.length += items_written;
    }
}

#[cold]
#[inline(never)]
fn misaligned_scalar_type(alignment: Alignment, scalar_align: Alignment) -> ! {
    vortex_panic!("Alignment {alignment} must align to the scalar type's alignment {scalar_align}")
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use allocator_api2::alloc::Global;
    use rstest::rstest;

    use crate::Alignment;
    use crate::BitBuffer;
    use crate::BufferAllocatorRef;
    use crate::BufferMut;
    use crate::assert_panics_with;
    use crate::buffer_mut;

    #[track_caller]
    fn assert_fill_where(values: &[u32], positions: &BitBuffer, expected: &[u32]) {
        let mut by_index = BufferMut::copy_from(values);
        by_index.fill_where::<false>(positions, 0);
        assert_eq!(by_index.as_slice(), expected);

        let mut by_run = BufferMut::copy_from(values);
        by_run.fill_where::<true>(positions, 0);
        assert_eq!(by_run.as_slice(), expected);
    }

    #[derive(Copy, Debug, PartialEq)]
    struct CopyWithCloneCounter<'a> {
        value: u32,
        clones: &'a Cell<usize>,
    }

    #[allow(clippy::non_canonical_clone_impl)]
    impl Clone for CopyWithCloneCounter<'_> {
        fn clone(&self) -> Self {
            self.clones.set(self.clones.get() + 1);
            *self
        }
    }

    #[test]
    fn extend_from_slice_skips_clone() {
        let clones = Cell::new(0);
        let source = [CopyWithCloneCounter {
            value: 42,
            clones: &clones,
        }];
        let mut buffer = BufferMut::empty();
        buffer.extend_from_slice(&source);
        buffer.extend_from_slice(&source);
        buffer.extend_from_slice(&[]);
        assert_eq!(clones.get(), 0);
        assert_eq!(buffer.as_slice(), &[source[0], source[0]]);
        assert_eq!(buffer.clone().as_slice(), buffer.as_slice());
        assert_eq!(clones.get(), 0);
    }

    #[test]
    fn capacity() {
        let mut n = 57;
        let mut buf = BufferMut::<i32>::with_capacity_aligned(n, Alignment::new(1024));
        assert!(buf.capacity() >= 57);

        while n > 0 {
            buf.push(0);
            assert!(buf.capacity() >= n);
            n -= 1
        }

        assert_eq!(buf.alignment(), Alignment::new(1024));
    }

    #[test]
    fn take_preserves_alignment_and_allocator() {
        let alignment = Alignment::new(1024);
        let allocator = BufferAllocatorRef::new(Global);
        let mut buffer = BufferMut::with_capacity_aligned_in(4, alignment, allocator.clone());
        buffer.extend([1u32, 2, 3]);

        let taken = buffer.take();

        assert_eq!(taken.as_slice(), [1, 2, 3]);
        assert!(taken.allocation.allocator().ptr_eq(&allocator));
        assert!(buffer.is_empty());
        assert_eq!(buffer.alignment(), alignment);
        assert!(buffer.allocation.allocator().ptr_eq(&allocator));
    }

    #[test]
    fn growth_preserves_alignment_and_values() {
        let alignment = Alignment::new(4096);
        let mut buffer = BufferMut::<u64>::with_capacity_aligned(1, alignment);

        for value in 0..10_000 {
            buffer.push(value);
            assert!(alignment.is_offset_aligned(buffer.as_ptr().addr()));
        }

        assert_eq!(buffer.as_slice(), (0..10_000).collect::<Vec<_>>());
    }

    #[test]
    fn growth_seeds_and_doubles_logical_capacity() {
        let alignment = Alignment::new(64);
        let mut buffer = BufferMut::<u8>::empty_aligned(alignment);

        buffer.push(0);
        let capacity = buffer.capacity();
        assert_eq!(capacity, Alignment::DEFAULT_ALIGNMENT.as_usize());

        buffer.reserve(capacity);
        assert_eq!(buffer.capacity(), capacity * 2);
    }

    #[test]
    fn static_growth_copies_live_data() {
        let mut buffer = BufferMut::<u32>::with_capacity(1);
        let capacity = buffer.capacity();
        buffer.extend(std::iter::repeat_n(7, capacity));
        let old_ptr = buffer.as_ptr();

        buffer.push(u32::MAX);

        assert_ne!(buffer.as_ptr(), old_ptr);
        assert_eq!(&buffer[..capacity], vec![7; capacity]);
        assert_eq!(buffer[capacity], u32::MAX);
    }

    #[test]
    fn growth_of_sliced_buffer_preserves_allocator_and_values() {
        let allocator = BufferAllocatorRef::new(Global);
        let mut buffer = BufferMut::<u32>::with_capacity_preferred_aligned_in(
            1024,
            Alignment::of::<u32>(),
            None,
            allocator.clone(),
        );
        buffer.extend_from_slice(&[7; 1024]);
        let sliced_ptr = buffer.as_ptr().wrapping_add(1016);
        let sliced = buffer.freeze().slice(1016..);
        let mut buffer = sliced.try_into_mut().unwrap();
        assert_eq!(buffer.as_ptr(), sliced_ptr);

        // The slice retains a large backing allocation, but needs only a small capacity increase.
        buffer.extend_from_slice(&[8; 16]);

        assert!(buffer.allocation.allocator().ptr_eq(&allocator));
        assert_eq!(&buffer[..8], &[7; 8]);
        assert_eq!(&buffer[8..], &[8; 16]);
    }

    #[test]
    fn raising_logical_alignment_preserves_capacity() {
        let buffer =
            BufferMut::<u8>::with_capacity_preferred_aligned(1, Alignment::of::<u8>(), None);
        let capacity = buffer.capacity();

        let mut buffer = buffer.aligned(Alignment::new(2));

        assert_eq!(buffer.capacity(), capacity);
        buffer.extend(0..100);
        assert!(Alignment::new(2).is_ptr_aligned(buffer.as_ptr()));
        assert_eq!(buffer.as_slice(), (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn from_iter() {
        let buf = BufferMut::from_iter([0, 10, 20, 30]);
        assert_eq!(buf.as_slice(), &[0, 10, 20, 30]);
    }

    #[test]
    fn try_from_trusted_len_iter_ok() {
        let buf = BufferMut::<i32>::try_from_trusted_len_iter(
            [0, 10, 20, 30].iter().map(|&v| Ok::<_, ()>(v)),
        )
        .unwrap();
        assert_eq!(buf.as_slice(), &[0, 10, 20, 30]);
    }

    #[test]
    fn try_from_trusted_len_iter_err() {
        let result: Result<BufferMut<i32>, &'static str> = BufferMut::try_from_trusted_len_iter(
            [0, 10, 20, 30]
                .iter()
                .map(|&v| if v == 20 { Err("bad") } else { Ok(v) }),
        );
        assert_eq!(result.err(), Some("bad"));
    }

    #[test]
    fn try_extend_trusted_retains_values_before_error() {
        let mut buf = BufferMut::from_iter([0, 10]);
        let result = buf.try_extend_trusted([Ok(20), Err("bad"), Ok(30)].into_iter());

        assert_eq!(result, Err("bad"));
        assert_eq!(buf.as_slice(), &[0, 10, 20]);
    }

    #[test]
    fn extend() {
        let mut buf = BufferMut::empty();
        buf.extend([0i32, 10, 20, 30]);
        buf.extend([40, 50, 60]);
        assert_eq!(buf.as_slice(), &[0, 10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn push() {
        let mut buf = BufferMut::empty();
        buf.push(1);
        buf.push(2);
        buf.push(3);
        assert_eq!(buf.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn push_n() {
        let mut buf = BufferMut::empty();
        buf.push_n(0, 100);
        assert_eq!(buf.as_slice(), &[0; 100]);
    }

    #[test]
    fn as_mut() {
        let mut buf = buffer_mut![0, 1, 2];
        // Uses DerefMut
        buf[1] = 0;
        // Uses as_mut
        buf.as_mut()[2] = 0;
        assert_eq!(buf.as_slice(), &[0, 0, 0]);
    }

    #[test]
    fn buffer_mut_zeroed() {
        const LEN: usize = 17;

        let mut buf = BufferMut::<u32>::zeroed(LEN);

        assert_eq!(
            buf.as_ptr().align_offset(Alignment::of::<u32>().as_usize()),
            0
        );
        assert_eq!(buf.as_slice(), &[0; LEN]);

        buf[3] = 7;
        assert_eq!(buf.as_slice()[3], 7);
    }

    #[test]
    fn buffer_mut_zeroed_aligned() {
        const LEN: usize = 17;
        let alignment = Alignment::new(64);

        let mut buf = BufferMut::<u32>::zeroed_aligned(LEN, alignment);

        assert_eq!(buf.as_ptr().align_offset(alignment.as_usize()), 0);
        assert_eq!(buf.as_slice(), &[0; LEN]);

        buf[3] = 7;
        assert_eq!(buf.as_slice()[3], 7);
    }

    #[rstest]
    #[case::no_position([false, false, false, false], [1, 2, 3, 4])]
    #[case::some_positions([true, false, false, true], [0, 2, 3, 0])]
    #[case::every_position([true, true, true, true], [0, 0, 0, 0])]
    fn fill_where_overwrites_only_set_positions(
        #[case] positions: [bool; 4],
        #[case] expected: [u32; 4],
    ) {
        assert_fill_where(&[1, 2, 3, 4], &BitBuffer::from_iter(positions), &expected);
    }

    #[test]
    fn fill_where_reads_positions_from_their_offset() {
        let positions = BitBuffer::from_iter([false, true, false, false, true]).slice(1..);
        assert_fill_where(&[1, 2, 3, 4], &positions, &[0, 2, 3, 0]);
    }

    #[test]
    fn fill_where_accepts_an_empty_buffer() {
        assert_fill_where(&[], &BitBuffer::empty(), &[]);
    }

    #[test]
    #[should_panic(expected = "fill_where requires one position bit per buffer element")]
    fn fill_where_rejects_positions_of_another_length() {
        let mut buffer = BufferMut::from_iter([1u32, 2, 3]);
        buffer.fill_where::<false>(&BitBuffer::from_iter([true, false]), 0);
    }

    #[rstest]
    #[case::none(Alignment::none())]
    #[case::half(Alignment::new(4))]
    #[should_panic(expected = "must align to the scalar type's alignment")]
    fn test_aligned_rejects_alignment_smaller_than_type(#[case] alignment: Alignment) {
        let buffer = BufferMut::<u64>::from_iter([1, 2, 3]);
        drop(buffer.aligned(alignment));
    }

    #[rstest]
    #[case::none(Alignment::none())]
    #[case::half(Alignment::new(4))]
    #[should_panic(expected = "must align to the scalar type's alignment")]
    fn test_zeroed_preferred_aligned_rejects_alignment_smaller_than_type(
        #[case] alignment: Alignment,
    ) {
        drop(BufferMut::<u64>::zeroed_preferred_aligned(
            4, alignment, None,
        ));
    }

    #[test]
    fn transmute_preserves_ptr_capacity_alignment_and_mutability() {
        let mut buf = BufferMut::<u32>::with_capacity_aligned(16, Alignment::new(64));
        buf.extend_from_slice(&[1, u32::MAX, 42]);
        let ptr = buf.as_ptr();
        let cap = buf.capacity();

        // SAFETY: all bit patterns of u32 are valid i32 values.
        let mut transmuted: BufferMut<i32> = unsafe { buf.transmute() };
        assert_eq!(transmuted.as_ptr().cast::<u32>(), ptr);
        assert_eq!(transmuted.capacity(), cap);
        assert_eq!(transmuted.alignment(), Alignment::new(64));
        assert_eq!(transmuted.as_slice(), &[1, -1, 42]);

        transmuted.push(-7);
        assert_eq!(transmuted.as_slice(), &[1, -1, 42, -7]);
    }

    #[test]
    fn transmute_invalid_type_panics() {
        assert_panics_with(
            || {
                let buf = buffer_mut![1u32, 2];
                // SAFETY: panics on size check before reinterpreting memory.
                drop(unsafe { buf.transmute::<u16>() });
            },
            "Buffer type size mismatch",
        );

        assert_panics_with(
            || {
                let buf = buffer_mut![1u32, 2];
                // SAFETY: same size (4) but different alignment (4 vs 1); panics before reinterpreting.
                drop(unsafe { buf.transmute::<[u8; 4]>() });
            },
            "Buffer type alignment mismatch",
        );
    }

    #[derive(Debug)]
    struct DropCounter<'a> {
        id: u32,
        drops: &'a Cell<usize>,
    }

    impl Drop for DropCounter<'_> {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn drop_counter_tracks_push_truncate_clear_drop_and_panics() {
        let drops = Cell::new(0);
        let make = |id| DropCounter { id, drops: &drops };

        let mut buf = BufferMut::with_capacity_preferred_aligned(1, Alignment::of::<u64>(), None);
        for id in 0..8 {
            buf.push(make(id));
        }
        buf.shrink_to_fit();
        assert_eq!(drops.get(), 0);
        assert_eq!(
            buf.iter().map(|v| v.id).collect::<Vec<_>>(),
            (0..8).collect::<Vec<_>>()
        );

        buf.truncate(10);
        assert_eq!(drops.get(), 0);

        buf.truncate(5);
        assert_eq!(drops.get(), 3);
        assert_eq!(buf.len(), 5);

        buf.clear();
        assert_eq!(drops.get(), 8);
        assert!(buf.is_empty());

        buf.push(make(8));
        buf.push(make(9));
        let frozen = buf.freeze();
        assert_eq!(drops.get(), 8);
        assert_eq!(frozen.iter().map(|v| v.id).collect::<Vec<_>>(), vec![8, 9]);
        drop(frozen);
        assert_eq!(drops.get(), 10);

        // Mid-iteration panic in `from_iter` (`extend_iter`) drops already-written items.
        drops.set(0);
        assert_panics_with(
            || {
                // The exact lower bound reserves the direct-write path guarded by ExtendGuard.
                let iter = (0..5).map(|i| {
                    assert!(i < 3, "extend_iter boom");
                    make(i)
                });
                drop(BufferMut::from_iter(iter));
            },
            "extend_iter boom",
        );
        assert_eq!(drops.get(), 3);

        // Mid-iteration panic in `from_trusted_len_iter` (`extend_trusted`) drops written items.
        drops.set(0);
        assert_panics_with(
            || {
                let iter = (0..5).map(|i| {
                    assert!(i < 4, "extend_trusted boom");
                    make(i)
                });
                drop(BufferMut::from_trusted_len_iter(iter));
            },
            "extend_trusted boom",
        );
        assert_eq!(drops.get(), 4);
    }
}
