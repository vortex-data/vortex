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

impl FixedWidthArray for Primitive {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.ptype().byte_width()
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        Alignment::new(array.ptype().byte_width())
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> BufferHandle {
        array.buffer_handle().clone()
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

    fn with_buffer_handle(
        dtype: &DType,
        values: BufferHandle,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<PrimitiveArray> {
        PrimitiveArray::try_from_buffer_handle(values, dtype.as_ptype(), validity)
    }
}
