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
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::Null;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::map::MapArrayExt;
use vortex_array::arrays::map::MapArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::session::ArraySessionExt;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_sequence::Sequence;
use vortex_session::registry::ReadContext;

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
    let row = compress_components(first.clone(), compressor, ctx, array_ctx)?;
    let (ids, buffers) = if let Some(wire) = permitted_buffers(&row, ctx, array_ctx)? {
        wire
    } else {
        // If the writer cannot use the compressed row, use the canonical form of its children.
        let row = compress_components(
            first.execute::<RecursiveCanonical>(ctx)?.0.into_array(),
            None,
            ctx,
            array_ctx,
        )?;
        let Some(wire) = permitted_buffers(&row, ctx, array_ctx)? else {
            return scalar_row(chunk, ctx);
        };
        wire
    };

    // A slice can keep all the input buffers in memory.
    // Make a copy of the row to let the writer release those buffers.
    let row_size = buffers.iter().map(ByteBuffer::len).sum();
    let mut bytes = ByteBufferMut::with_capacity_in(row_size, ctx.allocator().clone());
    for buffer in buffers {
        bytes.extend_from_slice(&buffer);
    }
    SerializedArray::try_from(bytes.freeze())?.decode(dtype, 1, &ids, ctx.session())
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

/// The writer sends only leaf arrays to the compressor.
fn compress_components(
    array: ArrayRef,
    compressor: Option<&dyn CompressorPlugin>,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<ArrayRef> {
    let array = array.optimize_ctx(ctx)?;
    if already_compact(&array, ctx, array_ctx) {
        return Ok(array);
    }

    if !array.dtype().is_nested() {
        return match compressor {
            Some(compressor) => {
                let compressed = compressor.compress_chunk(&array, ctx)?;
                vortex_ensure_eq!(
                    compressed.dtype(),
                    array.dtype(),
                    "The input and output of the compressor have different data types."
                );
                vortex_ensure_eq!(
                    compressed.len(),
                    array.len(),
                    "The input and output of the compressor contain different numbers of elements."
                );
                Ok(compressed)
            }
            None => Ok(array.execute::<Canonical>(ctx)?.compact(ctx)?.into_array()),
        };
    }

    let parent = array.execute::<Canonical>(ctx)?.compact(ctx)?;
    let mut child =
        |array: &ArrayRef| compress_components(array.clone(), compressor, ctx, array_ctx);
    Ok(match parent {
        Canonical::FixedSizeList(list) => FixedSizeListArray::try_new(
            child(list.elements())?,
            list.list_size(),
            compress_validity(list.fixed_size_list_validity(), &mut child)?,
            list.len(),
        )?
        .into_array(),
        Canonical::List(list) => ListViewArray::try_new(
            child(list.elements())?,
            child(list.offsets())?,
            child(list.sizes())?,
            compress_validity(list.listview_validity(), &mut child)?,
            ctx,
        )?
        .into_array(),
        Canonical::Struct(fields) => StructArray::try_new(
            fields.names().clone(),
            fields
                .iter_unmasked_fields()
                .map(&mut child)
                .collect::<VortexResult<Vec<_>>>()?,
            fields.len(),
            compress_validity(fields.struct_validity(), &mut child)?,
        )?
        .into_array(),
        Canonical::Map(map) => MapArray::try_new(
            map.map_dtype().clone(),
            child(map.entries())?.execute::<ListViewArray>(ctx)?,
        )?
        .into_array(),
        Canonical::Extension(ext) => {
            ExtensionArray::try_new(ext.ext_dtype().clone(), child(ext.storage_array())?)?
                .into_array()
        }
        other => vortex_bail!(
            "The writer cannot compress a nested array of type {}.",
            other.dtype()
        ),
    })
}

fn compress_validity(
    validity: Validity,
    child: &mut impl FnMut(&ArrayRef) -> VortexResult<ArrayRef>,
) -> VortexResult<Validity> {
    match validity {
        Validity::Array(bits) => Ok(Validity::Array(child(&bits)?)),
        validity => Ok(validity),
    }
}

// A long sequence or a sparse array can use much more memory in its canonical form.
fn already_compact(array: &ArrayRef, ctx: &ExecutionCtx, array_ctx: &ArrayContext) -> bool {
    if !array_ctx.permits(&array.encoding_id()) {
        return false;
    }
    if array.is::<Null>()
        || array.is::<Sequence>() && ctx.session().arrays().has_serializer(&array.encoding_id())
    {
        return true;
    }
    if let Some(scalar) = array.as_constant() {
        return !scalar.dtype().is_nested();
    }
    if array.is_canonical() || array.dtype().is_nested() {
        return false;
    }
    let Some(dense_bytes) = array
        .dtype()
        .element_size()
        .and_then(|w| array.len().checked_mul(w))
    else {
        return false;
    };
    let arrays = ctx.session().arrays();
    array.depth_first_traversal().all(|node| {
        array_ctx.permits(&node.encoding_id())
            && arrays.registry().get(&node.encoding_id()).is_some()
            && node.as_constant().is_none_or(|s| !s.dtype().is_nested())
    }) && array.nbytes() < dense_bytes as u64
}

fn permitted_buffers(
    row: &ArrayRef,
    ctx: &ExecutionCtx,
    array_ctx: &ArrayContext,
) -> VortexResult<Option<(ReadContext, Vec<ByteBuffer>)>> {
    let ids = ArrayContext::empty();
    let buffers = match row.serialize(&ids, ctx.session(), &SerializeOptions::default()) {
        Ok(buffers) => buffers,
        Err(error) => {
            // If a child array has no serializer, the caller can use a different encoding.
            for node in row.depth_first_traversal() {
                if !ctx.session().arrays().has_serializer(&node.encoding_id())
                    || ctx.session().array_serialize(&node)?.is_none()
                {
                    return Ok(None);
                }
            }
            return Err(error);
        }
    };
    let ids = ids.to_ids();
    Ok(ids
        .iter()
        .all(|id| array_ctx.permits(id) && ctx.session().arrays().registry().get(id).is_some())
        .then(|| (ReadContext::new(ids), buffers)))
}
