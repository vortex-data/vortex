// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::array::ArrayView;
use crate::arrays::Decimal;
use crate::arrays::DecimalArray;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::match_each_decimal_value_type;
use crate::validity::Validity;

impl FixedWidthArray for Decimal {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.values_type().byte_width()
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        match_each_decimal_value_type!(array.values_type(), |D| { Alignment::of::<D>() })
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> BufferHandle {
        array.buffer_handle().clone()
    }

    fn into_values(array: DecimalArray) -> ByteBuffer {
        array.into_data().values.into_host_sync()
    }

    fn with_values(
        dtype: &DType,
        values: ByteBuffer,
        len: usize,
        validity: Validity,
    ) -> VortexResult<DecimalArray> {
        Self::with_buffer_handle(dtype, BufferHandle::new_host(values), len, validity)
    }

    fn with_buffer_handle(
        dtype: &DType,
        values: BufferHandle,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<DecimalArray> {
        let dtype = *dtype
            .as_decimal_opt()
            .vortex_expect("FixedWidthArray::with_buffer_handle receives a Decimal dtype");

        // Fixed-width kernels copy values and validity together. Check the new byte layout.
        DecimalArray::try_new_handle_from_trusted_values(
            values,
            dtype.canonical_values_type(),
            dtype,
            validity,
        )
    }
}
