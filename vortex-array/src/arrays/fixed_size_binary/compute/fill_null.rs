// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Null replacement for fixed-size binary arrays.
//!
//! Filling nulls at width zero changes validity without touching the empty payload.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::FixedSizeBinary;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::builtin::fill_null::FillNullKernel;
use crate::validity::Validity;

impl FillNullKernel for FixedSizeBinary {
    fn fill_null(
        array: ArrayView<'_, Self>,
        fill_value: &Scalar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let byte_width = array.byte_width();
        let validity = Validity::from(fill_value.dtype().nullability());
        let values = if byte_width == 0 {
            array.buffer_handle().clone()
        } else {
            let fill_bytes = fill_value
                .as_binary()
                .value()
                .vortex_expect("fill_null dispatch validates that the fill value is non-null");
            let input_validity = array.validity()?.execute_mask(array.len(), ctx)?;
            let mut values = array.values().into_mut();
            overwrite_null_rows(
                &mut values,
                byte_width as usize,
                fill_bytes,
                input_validity.iter(),
            );
            BufferHandle::new_host(values.freeze())
        };

        Ok(Some(
            FixedSizeBinaryArray::try_new_handle(values, byte_width, validity, array.len())?
                .into_array(),
        ))
    }

    fn supports(_supports: SupportsFn<'_>, input: &DType, _fill: &DType) -> bool {
        input.is_fixed_size_binary()
    }
}

fn overwrite_null_rows(
    values: &mut [u8],
    byte_width: usize,
    fill_bytes: &[u8],
    validity: impl Iterator<Item = bool>,
) {
    for (row, is_valid) in values.chunks_exact_mut(byte_width).zip(validity) {
        if !is_valid {
            row.copy_from_slice(fill_bytes);
        }
    }
}
