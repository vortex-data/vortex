// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::validity::Validity;

// SAFETY: The buffer contains exactly `byte_width` bytes per row and satisfies the required
// alignment, which is 1 or a power-of-two divisor of `byte_width`.
unsafe impl FixedWidthArray for FixedSizeBinary {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.byte_width() as usize
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        FixedSizeBinaryArray::required_alignment(array.byte_width())
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> &BufferHandle {
        array.data().buffer_handle()
    }

    fn into_values(array: FixedSizeBinaryArray) -> ByteBuffer {
        array.into_data().values.into_host_sync()
    }

    fn with_values(
        dtype: &DType,
        values: ByteBuffer,
        len: usize,
        validity: Validity,
    ) -> VortexResult<FixedSizeBinaryArray> {
        let byte_width = dtype
            .as_fixed_size_binary_opt()
            .vortex_expect("FixedWidthArray::with_values receives a FixedSizeBinary dtype");

        FixedSizeBinaryArray::try_new(values, byte_width, validity, len)
    }

    unsafe fn with_buffer_handle_unchecked(
        array: ArrayView<'_, Self>,
        values: BufferHandle,
        len: usize,
        validity: Validity,
    ) -> VortexResult<FixedSizeBinaryArray> {
        let byte_width = array.byte_width();
        let required = FixedSizeBinaryArray::required_alignment(byte_width);

        // The wire format requires declared alignment even when the pointer is already aligned.
        let values = if values.is_aligned_to(required) {
            values
        } else {
            values.ensure_aligned(required)?
        };

        // SAFETY: The caller guarantees the buffer layout and validity for the source byte width.
        let rebuilt = unsafe {
            FixedSizeBinaryArray::new_unchecked_handle(values, byte_width, validity, len)
        };

        Ok(rebuilt)
    }
}
