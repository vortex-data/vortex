// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::FixedSizeBinaryArray as ArrowFixedSizeBinaryArray;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::dtype::from_arrow_fixed_size_binary_width;
use crate::executor::validity::to_arrow_null_buffer;

pub(super) fn to_arrow_fixed_binary(
    array: ArrayRef,
    width: i32,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let byte_width = array.dtype().as_fixed_size_binary_opt().ok_or_else(|| {
        vortex_err!(
            "Cannot convert Vortex array with dtype {} to an Arrow FixedSizeBinary array",
            array.dtype()
        )
    })?;
    vortex_ensure_eq!(
        byte_width,
        from_arrow_fixed_size_binary_width(width)?,
        "Vortex and Arrow FixedSizeBinary byte widths must match"
    );

    let array = array.execute::<FixedSizeBinaryArray>(ctx)?;
    let nulls = to_arrow_null_buffer(array.validity()?, array.len(), ctx)?;
    Ok(Arc::new(ArrowFixedSizeBinaryArray::try_new_with_len(
        width,
        array.values().into_arrow_buffer(),
        nulls,
        array.len(),
    )?))
}
