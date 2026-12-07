// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::Null;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_btrblocks::compress_constant_row;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use crate::layouts::compressed::CompressorPlugin;

/// Encode the one-row slice for a run of `len` equal rows.
pub(super) fn repeat_row(
    row: ArrayRef,
    len: usize,
    compressor: Option<&dyn CompressorPlugin>,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<ArrayRef> {
    debug_assert_eq!(row.len(), 1);
    let dtype = row.dtype();
    if !dtype.is_nested() || !row.is_valid(0, ctx)? {
        return repeat_scalar(&row, len, ctx);
    }

    // The data type gives the number of elements and their value (`null`).
    if let DType::FixedSizeList(element, width, nullability) = dtype
        && matches!(element.as_ref(), DType::Null)
        && let Some(elements) = len.checked_mul(*width as usize)
        && array_ctx.permits(&FixedSizeList.id())
        && array_ctx.permits(&Null.id())
    {
        return Ok(FixedSizeListArray::try_new(
            NullArray::new(elements).into_array(),
            *width,
            nullability.into(),
            len,
        )?
        .into_array());
    }
    if !array_ctx.permits(&Dict.id()) || !array_ctx.permits(&Constant.id()) {
        return repeat_scalar(&row, len, ctx);
    }
    let Ok(canonical) = row.clone().execute::<Canonical>(ctx) else {
        // Sparse maps support scalar access.
        return repeat_scalar(&row, len, ctx);
    };
    let canonical = canonical.into_array();
    let row = match compressor {
        Some(compressor) => compressor.compress_constant_row(&canonical, ctx, array_ctx)?,
        None => compress_constant_row(&canonical, None, ctx, array_ctx)?,
    };
    vortex_ensure_eq!(row.dtype(), dtype, "Compression changed the row data type.");
    vortex_ensure_eq!(row.len(), 1, "Compression changed the number of rows.");
    if len == 1 {
        return Ok(row);
    }
    if let Some(scalar) = row.as_constant() {
        return Ok(ConstantArray::new(scalar.clone(), len).into_array());
    }
    if let Some(list) = row.as_opt::<FixedSizeList>()
        && let DType::FixedSizeList(_, width, nullability) = row.dtype()
        && let Some(slots) = len.checked_mul(*width as usize)
    {
        let elements = list.elements();
        let repeated = if elements.is::<Null>() {
            Some(NullArray::new(slots).into_array())
        } else {
            elements
                .as_constant()
                .filter(|s| !s.dtype().is_nested())
                .map(|s| ConstantArray::new(s.clone(), slots).into_array())
        };
        if let Some(elements) = repeated {
            return Ok(
                FixedSizeListArray::try_new(elements, *width, nullability.into(), len)?
                    .into_array(),
            );
        }
    }
    let codes = ConstantArray::new(0u8, len).into_array();
    Ok(DictArray::try_new(codes, row)?.into_array())
}

fn repeat_scalar(row: &ArrayRef, len: usize, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    Ok(ConstantArray::new(row.execute_scalar(0, ctx)?, len).into_array())
}
