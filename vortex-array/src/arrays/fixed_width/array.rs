// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::array::Array;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::validity::Validity;

/// Type-specific access needed by shared fixed-width structural compute.
///
/// The shared structural kernels view an implementing array as `array.len()` records of
/// [`byte_width`] bytes each, which lets them move whole records without knowing the logical
/// type.
///
/// [`byte_width`]: FixedWidthArray::byte_width
pub(crate) trait FixedWidthArray: VTable {
    /// Returns the number of bytes each record occupies.
    fn byte_width(array: ArrayView<'_, Self>) -> usize;

    /// Returns the buffer alignment required for this array's records.
    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment;

    /// Returns the handle backing the records of `array`.
    ///
    /// The buffer contains exactly `array.len() * byte_width` bytes and satisfies
    /// [`required_alignment`].
    ///
    /// [`required_alignment`]: FixedWidthArray::required_alignment
    fn buffer_handle(array: ArrayView<'_, Self>) -> BufferHandle;

    /// Returns the records of `array` as a single host-resident byte buffer.
    ///
    /// The returned buffer contains exactly `array.len() * byte_width` bytes.
    fn values(array: ArrayView<'_, Self>) -> ByteBuffer {
        Self::buffer_handle(array).to_host_sync()
    }

    /// Consumes an array to reuse its records buffer when it is uniquely owned.
    fn into_values(array: Array<Self>) -> ByteBuffer;

    /// Rebuilds an array of this encoding from a host records buffer and the original `dtype`.
    ///
    /// Callers must provide a `values` buffer of exactly `len * byte_width` bytes and a `validity`
    /// with logical length `len`.
    fn with_values(
        dtype: &DType,
        values: ByteBuffer,
        len: usize,
        validity: Validity,
    ) -> VortexResult<Array<Self>>;

    /// Rebuilds an array of this encoding from a host or device buffer handle and the original
    /// `dtype`.
    ///
    /// Callers must provide a `values` buffer of exactly `len * byte_width` bytes aligned to
    /// [`required_alignment`], and a `validity` with logical length `len`.
    ///
    /// [`required_alignment`]: FixedWidthArray::required_alignment
    fn with_buffer_handle(
        dtype: &DType,
        values: BufferHandle,
        len: usize,
        validity: Validity,
    ) -> VortexResult<Array<Self>>;
}

/// Rebuilds a fixed-width array from `len` records in `values`, validating the buffer length
/// before dispatching to [`FixedWidthArray::with_values`].
pub(crate) fn with_values<V: FixedWidthArray>(
    array: ArrayView<'_, V>,
    values: ByteBuffer,
    len: usize,
    validity: Validity,
) -> VortexResult<Array<V>> {
    let expected_len = len
        .checked_mul(V::byte_width(array))
        .ok_or_else(|| vortex_err!("Fixed-width values buffer length overflows usize"))?;
    vortex_ensure_eq!(
        values.len(),
        expected_len,
        "Fixed-width values buffer length does not match expected length",
    );

    V::with_values(array.dtype(), values, len, validity)
}
