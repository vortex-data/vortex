// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reuse complete columns when changing the shredding of an object.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use parquet_variant::Variant as PqVariant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::builtins::ArrayFunctions;
use vortex_mask::Mask;

use super::metadata::prepare_unshredding;
use super::rewrite;
use super::shredding_type;
use crate::ParquetVariant;
use crate::ParquetVariantArraySlotsExt;

/// Shred only overlapping residual fields. Return the updated residual and typed
/// columns plus the mask of rows promoted without losing any field.
pub(crate) fn try_promote_shadowed_fields(
    typed: &ArrayRef,
    metadata: &VarBinViewArray,
    residual: &VarBinViewArray,
    conflicts: &Mask,
    rows: &[usize],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(ArrayRef, ArrayRef, Mask)>> {
    let object = typed.clone().execute::<StructArray>(ctx)?;
    let dictionaries = metadata.resolved_views();
    let values = residual.resolved_views();
    // Keep positions relative to the compact conflict batch. An unsupported
    // overlap disqualifies only the rows containing that field.
    let mut touched = vec![Vec::new(); object.names().len()];
    let mut eligible = vec![true; rows.len()];
    for (position, &row) in rows.iter().enumerate() {
        let PqVariant::Object(rest) =
            PqVariant::try_new(dictionaries.bytes(row), values.bytes(row))?
        else {
            eligible[position] = false;
            continue;
        };
        for entry in rest.iter_try() {
            let (name, _) = entry?;
            if let Some(i) = object.struct_fields().find(name) {
                touched[i].push(position);
            }
        }
    }

    let mut fields = Vec::new();
    for (i, positions) in touched.into_iter().enumerate() {
        if positions.is_empty() {
            continue;
        }
        let column = object.unmasked_field(i);
        if let Some(wrapper) = column.as_opt::<Struct>()
            && let Some(leaf) = wrapper.unmasked_field_by_name_opt("typed_value")
            && !leaf.dtype().is_nested()
            && let Ok(dtype) = shredding_type(leaf.dtype())
        {
            // Existing residuals in other rows are independent of this patch.
            let valid = column.validity()?.execute_mask(column.len(), ctx)?;
            let occupied = match wrapper.unmasked_field_by_name_opt("value") {
                Some(value) => value.validity()?.execute_mask(column.len(), ctx)?,
                None => Mask::new_false(column.len()),
            };
            for position in positions {
                let row = rows[position];
                eligible[position] &= valid.value(row) && !occupied.value(row);
            }
            fields.push(Field::new(object.names()[i].as_ref(), dtype, true));
        } else {
            for position in positions {
                eligible[position] = false;
            }
        }
    }
    let eligible = Mask::from_iter(eligible);
    if fields.is_empty() || eligible.all_false() {
        return Ok(None);
    }
    // Compact the eligible rows before shredding. Patch offsets below are
    // relative to this smaller input, including when a middle row falls back.
    let candidates = conflicts.intersect_by_rank(&eligible);
    let mut compatible = Mask::new_true(candidates.true_count());
    let input = ParquetVariant::try_new(
        Validity::NonNullable,
        metadata.as_array().filter(candidates.clone())?,
        Some(residual.as_array().filter(candidates.clone())?),
        None,
    )?;
    let target = DataType::Struct(fields.into());
    let result = rewrite(input.as_view(), Some(&target), ctx)?;
    let result = result.as_::<ParquetVariant>();
    let (Some(rest), Some(promoted)) = (result.value(), result.typed_value()) else {
        return Ok(None);
    };
    let promoted = promoted.clone().execute::<StructArray>(ctx)?;

    // A row can stay typed only if all its overlapping values fit the target.
    // Keep the original compact positions even when skipping a row in the middle.
    let mut patches = Vec::with_capacity(promoted.names().len());
    for (name, field) in promoted.names().iter().zip(promoted.iter_unmasked_fields()) {
        let Some(wrapper) = field.as_opt::<Struct>() else {
            return Ok(None);
        };
        let Some(patch) = wrapper.unmasked_field_by_name_opt("typed_value") else {
            return Ok(None);
        };
        if let Some(value) = wrapper.unmasked_field_by_name_opt("value") {
            compatible = &compatible
                & &!value
                    .validity()?
                    .execute_mask(candidates.true_count(), ctx)?;
            if compatible.all_false() {
                return Ok(None);
            }
        }
        patches.push((name, patch.clone()));
    }
    let promoted_rows = candidates.intersect_by_rank(&compatible);
    let mut positions = compatible
        .iter()
        .enumerate()
        .filter_map(|(i, ok)| ok.then_some(i as u64));
    let indices = PrimitiveArray::from_option_iter(
        promoted_rows
            .iter()
            .map(|hit| if hit { positions.next() } else { None }),
    )
    .into_array();
    let mut columns = object.iter_unmasked_fields().cloned().collect::<Vec<_>>();
    for (name, patch) in patches {
        let i = object
            .struct_fields()
            .find(name)
            .ok_or_else(|| vortex_err!("missing field {name}"))?;
        let wrapper = object.unmasked_field(i).as_::<Struct>();
        let index = wrapper
            .struct_fields()
            .find("typed_value")
            .ok_or_else(|| vortex_err!("missing typed_value"))?;
        let original = wrapper.unmasked_field(index);
        let mut children = wrapper.iter_unmasked_fields().cloned().collect::<Vec<_>>();
        children[index] = original
            .is_null()?
            .zip(patch.take(indices.clone())?, original.clone())?;
        columns[i] = StructArray::try_new(
            wrapper.names().clone(),
            children,
            wrapper.len(),
            wrapper.validity()?,
        )?
        .into_array();
    }
    let object = StructArray::try_new(
        object.names().clone(),
        columns,
        object.len(),
        object.validity()?,
    )?;
    let value = promoted_rows
        .clone()
        .into_array()
        .zip(rest.take(indices)?, residual.as_array().clone())?;
    Ok(Some((value, object.into_array(), promoted_rows)))
}

/// Unification can mask rows when it moves conflicts into the residual.
/// Only reuse columns if every valid row is still a typed object.
pub(super) fn try_reshred_object(
    array: ArrayView<'_, ParquetVariant>,
    target: &Fields,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(object) = array.typed_value().and_then(|t| t.as_opt::<Struct>()) else {
        return Ok(None);
    };
    let validity = array.validity()?;
    if !object.validity()?.mask_eq(&validity, array.len(), ctx)? {
        return Ok(None);
    }

    let mut kept = BTreeMap::new();
    let mut added = Vec::new();
    for field in target {
        let name = field.name().as_str();
        if let Some(column) = object.unmasked_field_by_name_opt(name)
            && let Some(leaf) = complete_leaf(column, ctx)?
            && shredding_type(leaf.dtype()).is_ok_and(|t| &t == field.data_type())
        {
            kept.insert(name, column.clone());
        } else {
            added.push(Arc::clone(field));
        }
    }
    if kept.is_empty() {
        return Ok(None);
    }

    let names = target.iter().map(|field| field.name().as_str());
    if added.is_empty() && object.names().iter().eq(names) {
        return Ok(Some(array.array().clone()));
    }

    // Fold only the removed fields into the residual, then shred only the additions.
    let removed = object
        .names()
        .iter()
        .filter(|name| !kept.contains_key::<str>(name.as_ref()))
        .cloned()
        .collect::<Vec<_>>();
    let rest = if removed.is_empty() {
        // Hide missing residuals from Arrow so it doesn't synthesize a Variant
        // null alongside an object whose fields were already fully shredded.
        let Some(value) = array.value() else {
            return Ok(None);
        };
        ParquetVariant::try_new(
            validity.clone().and(value.validity()?)?,
            array.metadata().clone(),
            Some(value.clone()),
            None,
        )?
    } else {
        prepare_unshredding(array, Some(&removed), ctx)?
    };
    let additions = (!added.is_empty()).then(|| DataType::Struct(added.into()));
    let result = rewrite(rest.as_view(), additions.as_ref(), ctx)?;
    let result = result.as_::<ParquetVariant>();
    let new = result.typed_value().and_then(|t| t.as_opt::<Struct>());
    let fields = target
        .iter()
        .map(|field| {
            let name = field.name().as_str();
            let column = kept
                .remove(name)
                .or_else(|| new.as_ref()?.unmasked_field_by_name_opt(name).cloned())
                .ok_or_else(|| vortex_err!("missing shredded field {name}"))?;
            Ok((name, column))
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let typed = StructArray::try_from_iter_with_validity(fields, object.validity()?)?;
    let output = ParquetVariant::try_new(
        validity,
        result.metadata().clone(),
        result.value().cloned(),
        Some(typed.into_array()),
    )?;
    Ok(Some(output.into_array()))
}

/// A matching leaf may still have values in its own residual. Nested columns
/// require the same check at every level, so leave them to the general path.
fn complete_leaf(column: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<ArrayRef>> {
    let Some(wrapper) = column.as_opt::<Struct>() else {
        return Ok(None);
    };
    let Some(typed) = wrapper.unmasked_field_by_name_opt("typed_value") else {
        return Ok(None);
    };
    if typed.dtype().is_nested() {
        return Ok(None);
    }
    if let Some(value) = wrapper.unmasked_field_by_name_opt("value")
        && !value.all_invalid(ctx)?
    {
        return Ok(None);
    }
    Ok(Some(typed.clone()))
}
