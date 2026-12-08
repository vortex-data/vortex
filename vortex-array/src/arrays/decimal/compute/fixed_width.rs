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

// SAFETY: The buffer contains one aligned canonical integer per row, and each canonical
// integer's width is a multiple of its alignment.
unsafe impl FixedWidthArray for Decimal {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.values_type().byte_width()
    }

    fn required_alignment(array: ArrayView<'_, Self>) -> Alignment {
        match_each_decimal_value_type!(array.values_type(), |D| { Alignment::of::<D>() })
    }

    fn buffer_handle(array: ArrayView<'_, Self>) -> &BufferHandle {
        array.data().buffer_handle()
    }

    fn into_values(array: DecimalArray) -> ByteBuffer {
        array.into_data().values.into_host_sync()
    }

    fn with_values(
        dtype: &DType,
        values: ByteBuffer,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<DecimalArray> {
        let dtype = *dtype
            .as_decimal_opt()
            .vortex_expect("FixedWidthArray::with_values receives a Decimal dtype");

        // Fixed-width kernels copy values and validity together. Check the new byte layout.
        DecimalArray::try_new_handle_from_trusted_values(
            BufferHandle::new_host(values),
            dtype.canonical_values_type(),
            dtype,
            validity,
        )
    }

    unsafe fn with_buffer_handle_unchecked(
        array: ArrayView<'_, Self>,
        values: BufferHandle,
        _len: usize,
        validity: Validity,
    ) -> VortexResult<DecimalArray> {
        // SAFETY: The source values type matches the decimal dtype, and the caller guarantees
        // the buffer layout and validity.
        Ok(unsafe {
            DecimalArray::new_unchecked_handle(
                values,
                array.values_type(),
                array.decimal_dtype(),
                validity,
            )
        })
    }
}
