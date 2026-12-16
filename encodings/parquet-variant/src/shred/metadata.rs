// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Complete object dictionaries before passing them to Arrow's read-only unshredder.

use parquet_variant::MetadataBuilder;
use parquet_variant::VariantMetadata;
use parquet_variant::WritableMetadataBuilder;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::ParquetVariant;
use crate::ParquetVariantArray;
use crate::ParquetVariantArraySlotsExt;
use crate::array::shredded_list;

/// Arrow looks up each field name in a read-only dictionary and panics if a
/// name is missing. Complete the dictionary before projecting the fields to
/// fold back into bytes so retained fields also have IDs on the next read.
pub(crate) fn prepare_unshredding(
    array: ArrayView<'_, ParquetVariant>,
    projection: Option<&[FieldName]>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ParquetVariantArray> {
    let Some(typed) = array.typed_value() else {
        return Ok(array.into_owned());
    };
    let valid = array.validity()?.execute_mask(array.len(), ctx)?;
    let mut fields = Vec::new();
    collect_fields(typed, &valid, &mut fields, ctx)?;
    if fields.is_empty() && projection.is_none() {
        return Ok(array.into_owned());
    }
    let metadata = extend_metadata(array.metadata(), &valid, &fields, ctx)?;
    let typed = match projection {
        Some(names) => typed
            .clone()
            .execute::<StructArray>(ctx)?
            .project(names)?
            .into_array(),
        None => typed.clone(),
    };
    ParquetVariant::try_new(
        array.validity()?,
        metadata,
        array.value().cloned(),
        Some(typed),
    )
}

fn extend_metadata(
    original: &ArrayRef,
    valid: &Mask,
    fields: &[(FieldName, Mask)],
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let metadata = original.clone().execute::<VarBinViewArray>(ctx)?;
    let views = metadata.resolved_views();
    let mut updates = Vec::new();
    for (row, valid) in valid.iter().enumerate() {
        if !valid {
            continue;
        }
        let dict = VariantMetadata::try_new(views.bytes(row))?;
        let mut missing = fields
            .iter()
            .filter(|(_, present)| present.value(row))
            .map(|(name, _)| name.as_ref())
            .filter(|name| dict.get_entry(name).is_none())
            .peekable();
        if missing.peek().is_none() {
            continue;
        }

        // Residual objects refer to existing entries by position. Append new
        // names only, and never let the builder silently deduplicate old IDs.
        let mut builder = WritableMetadataBuilder::from_iter(dict.iter());
        vortex_ensure!(
            builder.num_field_names() == dict.len(),
            "cannot extend Variant metadata with duplicate field names"
        );
        builder.extend(missing);
        builder.finish();
        updates.push((row, builder.into_inner()));
    }
    if updates.is_empty() {
        return Ok(original.clone());
    }
    let mut updates = updates.iter().peekable();
    Ok(
        VarBinViewArray::from_iter_bin((0..original.len()).map(|row| {
            if let Some((_, bytes)) = updates.next_if(|(idx, _)| *idx == row) {
                bytes.as_slice()
            } else {
                views.bytes(row)
            }
        }))
        .into_array(),
    )
}

/// A missing field has two null children. Do not add every schema name to
/// every row of a sparse object.
fn collect_fields(
    typed: &ArrayRef,
    parent: &Mask,
    fields: &mut Vec<(FieldName, Mask)>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if typed.dtype().is_list() {
        return collect_list_fields(typed, parent, fields, ctx);
    }
    if !typed.dtype().is_struct() {
        return Ok(());
    }
    let object = typed.clone().execute::<StructArray>(ctx)?;
    let valid = parent & &object.validity()?.execute_mask(object.len(), ctx)?;
    for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
        let wrapper = field.clone().execute::<StructArray>(ctx)?;
        let mut present = Mask::new_false(object.len());
        for child in wrapper.iter_unmasked_fields() {
            present = present | &child.validity()?.execute_mask(object.len(), ctx)?;
        }
        fields.push((name.clone(), present & &valid));
        if let Some(child) = wrapper.unmasked_field_by_name_opt("typed_value") {
            collect_fields(child, &valid, fields, ctx)?;
        }
    }
    Ok(())
}

/// Collect names at element granularity, then reduce each presence mask to
/// the owning rows. Repeating this at each list boundary handles nested lists.
fn collect_list_fields(
    typed: &ArrayRef,
    parent: &Mask,
    fields: &mut Vec<(FieldName, Mask)>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let list = shredded_list(typed.clone(), ctx)?;
    let elements = list.elements().clone().execute::<StructArray>(ctx)?;
    let Some(child) = elements.unmasked_field_by_name_opt("typed_value") else {
        return Ok(());
    };
    let start = fields.len();
    let active = elements.validity()?.execute_mask(elements.len(), ctx)?;
    collect_fields(child, &active, fields, ctx)?;
    if fields.len() == start {
        return Ok(());
    }

    let valid = parent & &list.validity()?.execute_mask(list.len(), ctx)?;
    let offsets = list
        .offsets()
        .cast(DType::Primitive(PType::U64, Nullability::NonNullable))?
        .execute::<PrimitiveArray>(ctx)?;
    let offsets = offsets
        .as_slice::<u64>()
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    for (_, present) in &mut fields[start..] {
        let counts = present.valid_counts_for_indices(&offsets);
        *present = Mask::from_iter(counts.windows(2).map(|pair| pair[0] != pair[1])) & &valid;
    }
    Ok(())
}
