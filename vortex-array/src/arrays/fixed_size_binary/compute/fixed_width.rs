// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::arrays::fixed_width::FixedWidthArray;
use crate::dtype::DType;
use crate::validity::Validity;

impl FixedWidthArray for FixedSizeBinary {
    fn byte_width(array: ArrayView<'_, Self>) -> usize {
        array.byte_width() as usize
    }

    fn values(array: ArrayView<'_, Self>) -> ByteBuffer {
        FixedSizeBinaryArrayExt::values(&array)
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
            .vortex_expect("expected fixed-size binary dtype");
        FixedSizeBinaryArray::try_new(values, byte_width, validity, len)
    }
}
