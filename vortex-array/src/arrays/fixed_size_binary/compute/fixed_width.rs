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

impl FixedWidthArray for FixedSizeBinary {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.byte_width() as usize
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        FixedSizeBinaryArray::required_alignment(array.byte_width())
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> BufferHandle {
        array.buffer_handle().clone()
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

    fn with_buffer_handle(
        dtype: &DType,
        values: BufferHandle,
        len: usize,
        validity: Validity,
    ) -> VortexResult<FixedSizeBinaryArray> {
        let byte_width = dtype
            .as_fixed_size_binary_opt()
            .vortex_expect("FixedWidthArray::with_buffer_handle receives a FixedSizeBinary dtype");

        FixedSizeBinaryArray::try_new_handle(values, byte_width, validity, len)
    }
}
