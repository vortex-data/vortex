// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;

use smallvec::smallvec;
use vortex_buffer::Alignment;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::TypedArrayRef;
use crate::array::child_to_validity;
use crate::array::validity_to_child;
use crate::array_slots;
use crate::arrays::FixedSizeBinary;
use crate::arrays::fixed_width;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::patches::Patches;
use crate::validity::Validity;

#[array_slots(FixedSizeBinary)]
pub struct FixedSizeBinarySlots {
    /// The validity bitmap indicating which elements are non-null.
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// The values buffer of a [`FixedSizeBinaryArray`](crate::arrays::FixedSizeBinaryArray).
///
/// Values are stored back to back: row `i` occupies bytes `i * byte_width..(i + 1) * byte_width`
/// of the buffer, where `byte_width` comes from [`DType::FixedSizeBinary`]. Null rows still
/// occupy `byte_width` bytes, whose contents are unspecified. This mirrors the Apache Arrow
/// `FixedSizeBinary` layout.
///
/// Any `byte_width` is valid, including zero and widths that are not a power of two. Power-of-two
/// byte widths require buffer alignment of `byte_width` capped at [`Alignment::DEFAULT_ALIGNMENT`];
/// zero and non-power-of-two byte widths require only byte alignment ([`Alignment::none`]),
/// because slicing on row boundaries cannot preserve a larger alignment.
///
/// # Examples
///
/// ```
/// use vortex_array::arrays::FixedSizeBinaryArray;
/// use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
/// use vortex_array::validity::Validity;
/// use vortex_buffer::ByteBuffer;
///
/// let array = FixedSizeBinaryArray::new(
///     ByteBuffer::copy_from(b"abcdef"),
///     2,
///     Validity::NonNullable,
///     3,
/// );
///
/// assert_eq!(array.len(), 3);
/// assert_eq!(array.byte_width(), 2);
/// assert_eq!(array.value(1), b"cd");
/// ```
#[derive(Clone, Debug)]
pub struct FixedSizeBinaryData {
    pub(super) values: BufferHandle,
}

impl FixedSizeBinaryData {
    /// Returns the host or device buffer that stores the values.
    pub fn buffer_handle(&self) -> &BufferHandle {
        &self.values
    }
}

impl Display for FixedSizeBinaryData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "values: {} bytes", self.values.len())
    }
}

/// Fixed-size binary storage and validity, as returned by
/// [`FixedSizeBinaryArray::into_data_parts`](crate::arrays::FixedSizeBinaryArray::into_data_parts).
pub struct FixedSizeBinaryDataParts {
    /// The number of bytes in each value.
    pub byte_width: u32,
    /// The values, `byte_width` bytes per row, in host or device memory.
    pub values: BufferHandle,
    /// The validity of the values, which also gives the nullability of the array.
    pub validity: Validity,
}

/// Accessors for a [`FixedSizeBinaryArray`](crate::arrays::FixedSizeBinaryArray) or a view of one.
pub trait FixedSizeBinaryArrayExt: TypedArrayRef<FixedSizeBinary> {
    /// Returns the number of bytes in each value.
    fn byte_width(&self) -> u32 {
        match self.dtype() {
            DType::FixedSizeBinary(byte_width, _) => *byte_width,
            _ => unreachable!("FixedSizeBinaryArrayExt requires a fixed-size binary dtype"),
        }
    }

    /// Returns the nullability of the dtype.
    fn nullability(&self) -> Nullability {
        self.dtype().nullability()
    }

    /// Returns the validity of the values.
    fn validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.nullability())
    }

    /// Returns the host or device buffer that stores the values.
    fn buffer_handle(&self) -> &BufferHandle {
        &self.values
    }

    /// Returns the values as a single host-resident buffer, copying it from the device if needed.
    fn values(&self) -> ByteBuffer {
        self.values.to_host_sync()
    }

    /// Returns the bytes of the value at `index`, ignoring validity.
    ///
    /// # Panics
    ///
    /// Panics if the values are not on the host or `index` is out of bounds.
    fn value(&self, index: usize) -> &[u8] {
        assert!(
            index < self.len(),
            "index {index} out of bounds for length {}",
            self.len()
        );
        let byte_width = self.byte_width() as usize;
        let start = index * byte_width;
        &self.values.as_host()[start..start + byte_width]
    }
}

impl<T: TypedArrayRef<FixedSizeBinary>> FixedSizeBinaryArrayExt for T {}

impl Array<FixedSizeBinary> {
    /// Returns the required buffer alignment for values of `byte_width` bytes.
    ///
    /// Power-of-two widths require `byte_width`-byte alignment, capped at
    /// [`Alignment::DEFAULT_ALIGNMENT`]. Zero and non-power-of-two widths require only 1-byte
    /// alignment ([`Alignment::none`]).
    #[inline]
    pub const fn required_alignment(byte_width: u32) -> Alignment {
        if byte_width.is_power_of_two() {
            let width = byte_width as usize;
            let cap = Alignment::DEFAULT_ALIGNMENT.as_usize();
            if width < cap {
                Alignment::new(width)
            } else {
                Alignment::DEFAULT_ALIGNMENT
            }
        } else {
            Alignment::none()
        }
    }

    /// Allocates a growable values buffer with [`Self::required_alignment`] declared so
    /// reallocation and `take` preserve power-of-two alignment.
    pub(crate) fn allocate_values(
        byte_capacity: usize,
        byte_width: u32,
        allocator: BufferAllocatorRef,
    ) -> ByteBufferMut {
        ByteBufferMut::with_capacity_aligned_in(
            byte_capacity,
            Self::required_alignment(byte_width),
            allocator,
        )
    }

    /// Creates a fixed-size binary array of `len` rows from `values`, which hold `byte_width`
    /// bytes per row.
    ///
    /// # Panics
    ///
    /// Panics on any error from [`Self::try_new`].
    pub fn new(values: ByteBuffer, byte_width: u32, validity: Validity, len: usize) -> Self {
        Self::try_new(values, byte_width, validity, len)
            .vortex_expect("FixedSizeBinaryArray construction failed")
    }

    /// Creates a fixed-size binary array of `len` rows from `values`, which hold `byte_width`
    /// bytes per row.
    ///
    /// If `values` is not already aligned to [`Self::required_alignment`], it is copied into an
    /// aligned buffer; when its pointer already satisfies the alignment, no copy is made. Use
    /// [`Self::try_new_handle`] to reject misaligned buffers without copying.
    ///
    /// The length is explicit because a zero `byte_width` has no bytes to count rows by, as with
    /// a [`FixedSizeListArray`](crate::arrays::FixedSizeListArray) whose list size is zero.
    ///
    /// # Errors
    ///
    /// Returns an error if `values` does not hold `len * byte_width` bytes, or the validity has
    /// the wrong length.
    pub fn try_new(
        values: ByteBuffer,
        byte_width: u32,
        validity: Validity,
        len: usize,
    ) -> VortexResult<Self> {
        let required = Self::required_alignment(byte_width);
        let values = if values.alignment() >= required {
            values
        } else {
            values.aligned(required)
        };
        Self::try_new_handle(BufferHandle::new_host(values), byte_width, validity, len)
    }

    /// Creates a fixed-size binary array of `len` rows from a host or device buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer does not hold `len * byte_width` bytes, is not aligned to
    /// [`Self::required_alignment`], or the validity has the wrong length or dtype.
    pub fn try_new_handle(
        values: BufferHandle,
        byte_width: u32,
        validity: Validity,
        len: usize,
    ) -> VortexResult<Self> {
        // Record `required` zero-copy on already-aligned buffers so serialization matches
        // `ArrayPlugin::deserialize` without forcing callers to specify alignment.
        let required = Self::required_alignment(byte_width);
        let values = if values.is_ptr_aligned(required) && !values.is_aligned_to(required) {
            values.ensure_aligned(required)?
        } else {
            values
        };

        Array::try_from_parts(Self::parts(values, byte_width, validity, len))
    }

    /// Creates a fixed-size binary array without checking its layout or validity.
    ///
    /// # Safety
    ///
    /// The buffer must hold exactly `len * byte_width` bytes and be aligned to
    /// [`Self::required_alignment`], and an array-backed validity must contain one non-nullable
    /// boolean per row.
    pub unsafe fn new_unchecked_handle(
        values: BufferHandle,
        byte_width: u32,
        validity: Validity,
        len: usize,
    ) -> Self {
        let parts = Self::parts(values, byte_width, validity, len);
        // SAFETY: The caller guarantees the buffer length, alignment, and validity.
        unsafe { Array::from_parts_unchecked(parts) }
    }

    /// Collects values of `byte_width` bytes each into a non-nullable array.
    ///
    /// # Panics
    ///
    /// Panics if any value does not have exactly `byte_width` bytes or the iterator's minimum
    /// byte count overflows.
    #[expect(
        clippy::same_name_method,
        reason = "intentionally named from_iter like Iterator::from_iter"
    )]
    pub fn from_iter<V: AsRef<[u8]>, I: IntoIterator<Item = V>>(iter: I, byte_width: u32) -> Self {
        let nullable = Self::from_option_iter(iter.into_iter().map(Some), byte_width);
        let len = nullable.len();
        let FixedSizeBinaryDataParts { values, .. } = nullable.into_data_parts();

        Self::try_new_handle(values, byte_width, Validity::NonNullable, len)
            .vortex_expect("from_option_iter returns `byte_width` bytes per row")
    }

    /// Collects optional values of `byte_width` bytes each into a nullable array. Null rows
    /// contain zero bytes.
    ///
    /// # Panics
    ///
    /// Panics if any present value does not have exactly `byte_width` bytes or the iterator's
    /// minimum byte count overflows.
    pub fn from_option_iter<V: AsRef<[u8]>, I: IntoIterator<Item = Option<V>>>(
        iter: I,
        byte_width: u32,
    ) -> Self {
        let width = byte_width as usize;
        let iter = iter.into_iter();
        let (min_rows, _) = iter.size_hint();
        let min_bytes = min_rows
            .checked_mul(width)
            .vortex_expect("fixed-size binary iterator byte count overflows usize");

        let mut values = Self::allocate_values(
            min_bytes,
            byte_width,
            BufferAllocatorRef::statically_allocated(),
        );
        let mut validity = BitBufferMut::with_capacity(min_rows);

        for value in iter {
            validity.append(value.is_some());
            match value {
                Some(value) => {
                    let value = value.as_ref();
                    assert_eq!(
                        value.len(),
                        width,
                        "fixed-size binary values must have {width} bytes, got {}",
                        value.len()
                    );
                    values.extend_from_slice(value);
                }
                None => values.push_n(0, width),
            }
        }

        let len = validity.len();
        Self::try_new(
            values.freeze(),
            byte_width,
            Validity::from(validity.freeze()),
            len,
        )
        .vortex_expect("each row appends `byte_width` bytes and one validity bit")
    }

    /// Replaces the values and validity at the patch indices.
    ///
    /// # Errors
    ///
    /// Returns an error if the patch values have another dtype, ignoring nullability, or if
    /// a patch index is out of bounds.
    pub fn patch(self, patches: &Patches, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        fixed_width::patch(self, patches, ctx)
    }

    /// Returns the byte width, values buffer and validity of the array.
    pub fn into_data_parts(self) -> FixedSizeBinaryDataParts {
        let byte_width = FixedSizeBinaryArrayExt::byte_width(&self);
        let validity = FixedSizeBinaryArrayExt::validity(&self);

        FixedSizeBinaryDataParts {
            byte_width,
            values: self.into_data().values,
            validity,
        }
    }

    /// Assembles the parts of an array without checking them. [`Array::try_from_parts`] checks
    /// them, and a caller that skips it must uphold the contract of [`Self::new_unchecked_handle`].
    fn parts(
        values: BufferHandle,
        byte_width: u32,
        validity: Validity,
        len: usize,
    ) -> ArrayParts<FixedSizeBinary> {
        let dtype = DType::FixedSizeBinary(byte_width, validity.nullability());
        let slots = smallvec![validity_to_child(&validity, len)];
        let data = FixedSizeBinaryData { values };
        ArrayParts::new(FixedSizeBinary, dtype, len, data, slots)
    }
}
