// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Export fixed-size binary arrays to Arrow.
//!
//! An explicit row count preserves zero-width arrays, whose values buffer is empty.

use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::FixedSizeBinaryArray as ArrowFixedSizeBinaryArray;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::dtype::from_arrow_fixed_size_binary_width;
use crate::executor::validity::to_arrow_null_buffer;

pub(super) fn to_arrow_fixed_size_binary(
    array: ArrayRef,
    arrow_width: i32,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    let byte_width = array.dtype().as_fixed_size_binary_opt().ok_or_else(|| {
        vortex_err!(
            "Exporting to Arrow FixedSizeBinary requires a FixedSizeBinary dtype, got {}",
            array.dtype()
        )
    })?;
    let target_byte_width = from_arrow_fixed_size_binary_width(arrow_width)?;
    vortex_ensure_eq!(
        byte_width,
        target_byte_width,
        "Vortex and Arrow FixedSizeBinary byte widths must match"
    );

    let array = array.execute::<FixedSizeBinaryArray>(ctx)?;
    let row_count = array.len();
    let parts = array.into_data_parts();
    let nulls = to_arrow_null_buffer(parts.validity, row_count, ctx)?;
    let values = parts.values.try_into_host_sync()?.into_arrow_buffer();

    Ok(Arc::new(ArrowFixedSizeBinaryArray::try_new_with_len(
        arrow_width,
        values,
        nulls,
        row_count,
    )?))
}
