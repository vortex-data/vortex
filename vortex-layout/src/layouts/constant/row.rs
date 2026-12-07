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
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_btrblocks::compress_constant_row;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use crate::layouts::compressed::CompressorPlugin;

/// The input chunk must contain one or more rows.
/// The writer can keep the first row after it releases the chunk.
pub(super) fn first_row(
    chunk: &ArrayRef,
    compressor: Option<&dyn CompressorPlugin>,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<ArrayRef> {
    debug_assert!(!chunk.is_empty());
    let dtype = chunk.dtype();
    if !chunk.is_valid(0, ctx)? {
        return Ok(ConstantArray::new(Scalar::null(dtype.clone()), 1).into_array());
    }
    if !dtype.is_nested() {
        return scalar_row(chunk, ctx);
    }

    // The data type gives the number of elements and their value (`null`).
    if let DType::FixedSizeList(element, width, nullability) = dtype
        && matches!(element.as_ref(), DType::Null)
        && array_ctx.permits(&FixedSizeList.id())
        && array_ctx.permits(&Null.id())
    {
        return Ok(FixedSizeListArray::try_new(
            NullArray::new(*width as usize).into_array(),
            *width,
            nullability.into(),
            1,
        )?
        .into_array());
    }
    if !array_ctx.permits(&Dict.id()) || !array_ctx.permits(&Constant.id()) {
        return scalar_row(chunk, ctx);
    }

    let first = chunk
        .slice(0..1)?
        .execute::<Canonical>(ctx)?
        .compact(ctx)?
        .into_array();
    if let Some(compressor) = compressor {
        let row = compressor.compress_constant_row(&first, ctx, array_ctx)?;
        vortex_ensure_eq!(row.dtype(), dtype, "Compression changed the row data type.");
        vortex_ensure_eq!(row.len(), 1, "Compression changed the number of rows.");
        if let Some(owned) = copy_row(&row, ctx, array_ctx)? {
            return Ok(owned);
        }
    }

    let row = compress_constant_row(&first, None, ctx, array_ctx)?;
    match copy_row(&row, ctx, array_ctx)? {
        Some(owned) => Ok(owned),
        None => scalar_row(chunk, ctx),
    }
}

fn copy_row(
    row: &ArrayRef,
    ctx: &ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<Option<ArrayRef>> {
    let Some((ids, buffers)) =
        row.serialize_if_supported(array_ctx, ctx.session(), &SerializeOptions::default())?
    else {
        return Ok(None);
    };
    // A slice can keep all the input buffers in memory.
    // Make a copy of the row to let the writer release those buffers.
    let row_size = buffers.iter().map(ByteBuffer::len).sum();
    let mut bytes = ByteBufferMut::with_capacity_in(row_size, ctx.allocator().clone());
    for buffer in buffers {
        bytes.extend_from_slice(&buffer);
    }
    SerializedArray::try_from(bytes.freeze())?
        .decode(row.dtype(), 1, &ids, ctx.session())
        .map(Some)
}

fn scalar_row(chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let (dtype, value) = chunk.execute_scalar(0, ctx)?.into_parts();
    let scalar = Scalar::try_new(dtype, value.map(own_value))?;
    Ok(ConstantArray::new(scalar, 1).into_array())
}

fn own_value(value: ScalarValue) -> ScalarValue {
    match value {
        ScalarValue::Binary(bytes) => ScalarValue::Binary(ByteBuffer::copy_from(bytes)),
        ScalarValue::Utf8(string) => ScalarValue::Utf8(string.as_str().into()),
        ScalarValue::Tuple(values) => {
            ScalarValue::Tuple(values.into_iter().map(|v| v.map(own_value)).collect())
        }
        value => value,
    }
}

pub(super) fn repeat_row(row: ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    debug_assert_eq!(row.len(), 1);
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
