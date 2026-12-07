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

/// A single row, retained independently of the input batch for the lifetime of a constant run.
pub(super) struct Representative {
    row: ArrayRef,
    // A tiny literal can beat a dictionary for a run but lose to the bare row for a singleton.
    repeated_literal: Option<Scalar>,
}

impl Representative {
    fn new(row: ArrayRef) -> Self {
        Self {
            row,
            repeated_literal: None,
        }
    }

    pub(super) fn from_chunk(
        chunk: &ArrayRef,
        compressor: Option<&dyn CompressorPlugin>,
        ctx: &mut ExecutionCtx,
        array_ctx: &ArrayContext,
    ) -> VortexResult<Self> {
        debug_assert!(!chunk.is_empty());
        let dtype = chunk.dtype();
        if !chunk.is_valid(0, ctx)? {
            return Ok(Self::new(constant(Scalar::null(dtype.clone()))));
        }
        if !dtype.is_nested() {
            return Ok(Self::new(constant(owned_scalar(
                chunk.execute_scalar(0, ctx)?,
            )?)));
        }

        // A present list of Null has no element values. Its dtype determines the entire row.
        if let DType::FixedSizeList(element, width, nullability) = dtype
            && matches!(element.as_ref(), DType::Null)
            && array_ctx.permits(&FixedSizeList.id())
            && array_ctx.permits(&Null.id())
        {
            return Ok(Self::new(
                FixedSizeListArray::try_new(
                    NullArray::new(*width as usize).into_array(),
                    *width,
                    nullability.into(),
                    1,
                )?
                .into_array(),
            ));
        }

        // Old editions or custom writers can restrict the nested encodings they accept.
        if !array_ctx.permits(&Dict.id()) || !array_ctx.permits(&Constant.id()) {
            return Ok(Self::new(constant(owned_scalar(
                chunk.execute_scalar(0, ctx)?,
            )?)));
        }

        let first = chunk.slice(0..1)?.execute::<Canonical>(ctx)?.compact(ctx)?;
        let scalar_budget = match &first {
            Canonical::List(list) => scalar_bound(list.elements().dtype())
                .and_then(|bytes| bytes.checked_mul(list.size_at(0, ctx)))
                .and_then(|bytes| bytes.checked_add(12)),
            _ => scalar_bound(dtype),
        };
        let first = first.into_array();
        let mut row = compress_components(first.clone(), compressor, ctx, array_ctx)?;
        let (ids, buffers) = if let Some(wire) = permitted_buffers(&row, ctx, array_ctx)? {
            wire
        } else {
            // A custom compressor can emit an in-memory or disabled encoding. Try the same row
            // with canonical children before resorting to the historical scalar wire form.
            row = compress_components(
                first.execute::<RecursiveCanonical>(ctx)?.0.into_array(),
                None,
                ctx,
                array_ctx,
            )?;
            let Some(wire) = permitted_buffers(&row, ctx, array_ctx)? else {
                return Ok(Self::new(constant(owned_scalar(
                    chunk.execute_scalar(0, ctx)?,
                )?)));
            };
            wire
        };
        let row_size = buffers.iter().map(ByteBuffer::len).sum();
        let mut repeated_literal = None;
        // Only build a literal when its size is bounded before extraction. A singleton writes the
        // row directly; a longer run also needs dictionary metadata and a codes child.
        if scalar_budget.is_some_and(|bound| bound <= MAX_LITERAL_BYTES) {
            let scalar = owned_scalar(row.execute_scalar(0, ctx)?)?;
            let literal = constant(scalar.clone());
            let size = wire_size(&literal, ctx)?;
            if size <= wire_size(&repeat_row(&row, 2)?, ctx)? {
                if chunk.len() > 1 || size <= row_size {
                    return Ok(Self::new(literal));
                }
                repeated_literal = Some(scalar);
            }
        }

        // A zero-copy slice can keep a whole incoming batch alive. Detach only the selected
        // representation, once per run, and retain its compressed child encodings.
        let mut bytes = ByteBufferMut::with_capacity_in(row_size, ctx.allocator().clone());
        for buffer in buffers {
            bytes.extend_from_slice(&buffer);
        }
        let detached =
            SerializedArray::try_from(bytes.freeze())?.decode(dtype, 1, &ids, ctx.session())?;
        Ok(Self {
            row: detached,
            repeated_literal,
        })
    }

    pub(super) fn row(&self) -> &ArrayRef {
        &self.row
    }

    pub(super) fn repeat(self, len: usize) -> VortexResult<ArrayRef> {
        if len > 1
            && let Some(scalar) = self.repeated_literal
        {
            return Ok(ConstantArray::new(scalar, len).into_array());
        }
        repeat_row(&self.row, len)
    }
}

fn constant(scalar: Scalar) -> ArrayRef {
    ConstantArray::new(scalar, 1).into_array()
}

/// Copy variable-width values out of the input batch, including byte-valued fields of small tuples.
fn owned_scalar(scalar: Scalar) -> VortexResult<Scalar> {
    let (dtype, value) = scalar.into_parts();
    Scalar::try_new(dtype, value.map(own_value))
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

fn repeat_row(row: &ArrayRef, len: usize) -> VortexResult<ArrayRef> {
    if len == 1 {
        return Ok(row.clone());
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
    Ok(DictArray::try_new(codes, row.clone())?.into_array())
}

/// Structural arrays keep encoded child arrays. Only their leaf components compete for ordinary
/// compression schemes: treating the singleton parent as a candidate would scalarize it again.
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
                    "component compressor changed dtype"
                );
                vortex_ensure_eq!(
                    compressed.len(),
                    array.len(),
                    "component compressor changed length"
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
        other => vortex_bail!("unsupported constant component dtype {}", other.dtype()),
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

// Keep an eligible compressed leaf when its buffers are smaller than its dense representation.
// This also avoids decompressing a long sequence or a sparse column to rediscover its encoding.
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
            // A compressor can return an execution-only child. Other serialization errors carry
            // real diagnostics and must reach the caller.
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

fn wire_size(array: &ArrayRef, ctx: &ExecutionCtx) -> VortexResult<usize> {
    Ok(array
        .serialize(
            &ArrayContext::empty(),
            ctx.session(),
            &SerializeOptions::default(),
        )?
        .iter()
        .map(ByteBuffer::len)
        .sum())
}

const MAX_LITERAL_BYTES: usize = 256;

/// Conservative bound including the protobuf tag and length at every level. An unknown width is
/// sufficient reason to keep the array representation.
fn scalar_bound(dtype: &DType) -> Option<usize> {
    let payload = match dtype {
        DType::FixedSizeList(child, width, _) => {
            scalar_bound(child)?.checked_mul(*width as usize)?
        }
        DType::Struct(fields, _) => fields
            .field_dtypes()
            .try_fold(0usize, |sum, child| sum.checked_add(scalar_bound(child)?))?,
        DType::Extension(ext) => return scalar_bound(ext.storage_dtype()),
        _ => dtype.element_size()?.max(10),
    };
    payload.checked_add(12)
}
