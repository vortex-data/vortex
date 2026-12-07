// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::Null;
use vortex_array::arrays::NullArray;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;

/// Encode the one-row slice for a run of `len` equal rows.
pub(super) fn repeat_row(
    row: ArrayRef,
    len: usize,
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
        && array_ctx.intern(&FixedSizeList.id()).is_some()
        && array_ctx.intern(&Null.id()).is_some()
    {
        return Ok(FixedSizeListArray::try_new(
            NullArray::new(elements).into_array(),
            *width,
            nullability.into(),
            len,
        )?
        .into_array());
    }
    if len > 1
        && (array_ctx.intern(&Dict.id()).is_none() || array_ctx.intern(&Constant.id()).is_none())
    {
        return repeat_scalar(&row, len, ctx);
    }
    let Ok(canonical) = row.clone().execute::<Canonical>(ctx) else {
        // Sparse maps support scalar access.
        return repeat_scalar(&row, len, ctx);
    };
    let row = canonical
        .compact(ctx)?
        .into_array()
        .execute::<RecursiveCanonical>(ctx)?
        .0
        .into_array();
    // Earlier editions store nested values in a constant scalar.
    if row
        .depth_first_traversal()
        .any(|node| node.dtype().is_nested() && array_ctx.intern(&node.encoding_id()).is_none())
    {
        return repeat_scalar(&row, len, ctx);
    }
    if len == 1 {
        return Ok(row);
    }
    let codes = ConstantArray::new(0u8, len).into_array();
    Ok(DictArray::try_new(codes, row)?.into_array())
}

fn repeat_scalar(row: &ArrayRef, len: usize, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    Ok(ConstantArray::new(row.execute_scalar(0, ctx)?, len).into_array())
}
