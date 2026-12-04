// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::array::ArrayView;
use crate::arrays::Decimal;
use crate::arrays::DecimalArray;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::validity::Validity;

impl FixedWidthArray for Decimal {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.values_type().byte_width()
    }

    fn values(array: ArrayView<'_, Self>) -> ByteBuffer {
        array.buffer_handle().to_host_sync()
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
            .vortex_expect("expected decimal dtype");
        // Fixed-width kernels copy values and validity together. Check the new byte layout.
        DecimalArray::try_new_handle_from_trusted_values(
            BufferHandle::new_host(values),
            dtype.canonical_values_type(),
            dtype,
            validity,
        )
    }
}
