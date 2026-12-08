// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use crate::array::ArrayView;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::validity::Validity;

// SAFETY: The buffer contains one aligned PType value per row, and its width equals its
// required alignment.
unsafe impl FixedWidthArray for Primitive {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.ptype().byte_width()
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        Alignment::new(array.ptype().byte_width())
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> &BufferHandle {
        array.data().buffer_handle()
    }

    fn into_values(array: PrimitiveArray) -> ByteBuffer {
        array.into_data().buffer.into_host_sync()
    }

    fn with_values(
        dtype: &DType,
        values: ByteBuffer,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<PrimitiveArray> {
        Ok(PrimitiveArray::from_byte_buffer(
            values,
            dtype.as_ptype(),
            validity,
        ))
    }

    unsafe fn with_buffer_handle_unchecked(
        array: ArrayView<'_, Self>,
        values: BufferHandle,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<PrimitiveArray> {
        // SAFETY: The caller guarantees the buffer layout and validity for the source PType.
        Ok(unsafe { PrimitiveArray::new_unchecked_from_handle(values, array.ptype(), validity) })
    }
}
