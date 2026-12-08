// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_io::session::RuntimeSessionExt;

use crate::layouts::compressed::CompressorPlugin;

/// Encode the one-row slice for a nonempty run of `len` equal rows.
pub(super) async fn repeat_row(
    row: ArrayRef,
    len: usize,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
    compressor: Option<Arc<dyn CompressorPlugin>>,
) -> VortexResult<ArrayRef> {
    debug_assert_eq!(row.len(), 1);
    debug_assert!(len > 0);
    if !row.dtype().is_nested() || !row.is_valid(0, ctx)? {
        return repeat_scalar(&row, len, ctx);
    }
    if len == 1 {
        return encode_nested_row(row, ctx, array_ctx, compressor).await;
    }
    if array_ctx.intern(&RunEnd.id()).is_none() || array_ctx.intern(&Primitive.id()).is_none() {
        return repeat_scalar(&row, len, ctx);
    }
    let row = encode_nested_row(row, ctx, array_ctx, compressor).await?;
    match row.try_downcast::<Constant>() {
        Ok(constant) => Ok(ConstantArray::new(constant.into_data().into_parts(), len).into_array()),
        Err(row) => Ok(RunEnd::try_new(buffer![len as u64].into_array(), row, ctx)?.into_array()),
    }
}

async fn encode_nested_row(
    row: ArrayRef,
    ctx: &mut ExecutionCtx,
    array_ctx: &ArrayContext,
    compressor: Option<Arc<dyn CompressorPlugin>>,
) -> VortexResult<ArrayRef> {
    let Ok(canonical) = row.clone().execute::<Canonical>(ctx) else {
        // Sparse maps support scalar access.
        return repeat_scalar(&row, 1, ctx);
    };
    let row = canonical
        .compact(ctx)?
        .into_array()
        .execute::<RecursiveCanonical>(ctx)?
        .0
        .into_array();
    // A writer can restrict which encodings the file contains.
    if row
        .depth_first_traversal()
        .any(|node| node.dtype().is_nested() && array_ctx.intern(&node.encoding_id()).is_none())
    {
        return repeat_scalar(&row, 1, ctx);
    }
    if let Some(compressor) = compressor {
        let mut exec = ctx.session().create_execution_ctx();
        ctx.session()
            .handle()
            .spawn_cpu(move || compress_children(&row, compressor.as_ref(), &mut exec))
            .await
    } else {
        Ok(row)
    }
}

fn repeat_scalar(row: &ArrayRef, len: usize, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    Ok(ConstantArray::new(row.execute_scalar(0, ctx)?, len).into_array())
}

fn compress_children(
    array: &ArrayRef,
    compressor: &dyn CompressorPlugin,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    match array.dtype() {
        DType::FixedSizeList(..) => {
            let list = array.clone().execute::<FixedSizeListArray>(ctx)?;
            let elements = compress_children(list.elements(), compressor, ctx)?;
            Ok(FixedSizeListArray::try_new(
                elements,
                list.list_size(),
                list.validity()?,
                list.len(),
            )?
            .into_array())
        }
        DType::List(..) => {
            let list = array.clone().execute::<ListViewArray>(ctx)?;
            Ok(compress_list(list, compressor, ctx)?.into_array())
        }
        DType::Struct(..) => {
            let fields = array.clone().execute::<StructArray>(ctx)?;
            let children = fields
                .iter_unmasked_fields()
                .map(|child| compress_children(child, compressor, ctx))
                .collect::<VortexResult<Vec<_>>>()?;
            Ok(StructArray::try_new(
                fields.names().clone(),
                children,
                fields.len(),
                fields.validity()?,
            )?
            .into_array())
        }
        DType::Map(..) => {
            let map = array.clone().execute::<MapArray>(ctx)?.into_data_parts();
            let entries = compress_list(map.entries, compressor, ctx)?;
            Ok(MapArray::try_new(map.map_dtype, entries)?.into_array())
        }
        DType::Extension(ext) if ext.storage_dtype().is_nested() && !array.all_invalid(ctx)? => {
            let array = array.clone().execute::<ExtensionArray>(ctx)?;
            let storage = compress_children(array.storage_array(), compressor, ctx)?;
            Ok(ExtensionArray::try_new(ext.clone(), storage)?.into_array())
        }
        _ => {
            let result = compressor.compress_chunk(array, ctx)?;
            vortex_ensure_eq!(
                result.dtype(),
                array.dtype(),
                "Compression changed the data type."
            );
            vortex_ensure_eq!(
                result.len(),
                array.len(),
                "Compression changed the number of values."
            );
            Ok(result)
        }
    }
}

fn compress_list(
    list: ListViewArray,
    compressor: &dyn CompressorPlugin,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ListViewArray> {
    let list = list.rebuild(ListViewRebuildMode::TrimElements, ctx)?;
    let elements = compress_children(list.elements(), compressor, ctx)?;
    ListViewArray::try_new(
        elements,
        list.offsets()
            .clone()
            .execute::<PrimitiveArray>(ctx)?
            .into_array(),
        list.sizes()
            .clone()
            .execute::<PrimitiveArray>(ctx)?
            .into_array(),
        list.validity()?,
        ctx,
    )
}
