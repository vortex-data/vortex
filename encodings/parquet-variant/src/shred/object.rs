// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reuse complete columns when changing the shredding of an object.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Fields;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::rewrite;
use super::shredding_type;
use crate::ParquetVariant;
use crate::ParquetVariantArraySlotsExt;

/// Unification moves shadowed fields into the residual and masks the object on
/// those rows. Only reuse columns if every valid row is still a typed object.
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
            && reusable(column, field.data_type(), ctx)?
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
    let (mask, dropped) = if removed.is_empty() {
        // Hide missing residuals from Arrow so it doesn't synthesize a Variant
        // null alongside an object whose fields were already fully shredded.
        let Some(value) = array.value() else {
            return Ok(None);
        };
        (validity.clone().and(value.validity()?)?, None)
    } else {
        let dropped = object.into_owned().project(&removed)?;
        (validity.clone(), Some(dropped.into_array()))
    };
    let rest = ParquetVariant::try_new(
        mask,
        array.metadata().clone(),
        array.value().cloned(),
        dropped,
    )?;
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
        array.metadata().clone(),
        result.value().cloned(),
        Some(typed.into_array()),
    )?;
    Ok(Some(output.into_array()))
}

/// A matching leaf may still have values in its own residual. Nested columns
/// require the same check at every level, so leave them to the general path.
fn reusable(column: &ArrayRef, target: &DataType, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    let Some(wrapper) = column.as_opt::<Struct>() else {
        return Ok(false);
    };
    let Some(typed) = wrapper.unmasked_field_by_name_opt("typed_value") else {
        return Ok(false);
    };
    if typed.dtype().is_nested() || !shredding_type(typed.dtype()).is_ok_and(|t| &t == target) {
        return Ok(false);
    }
    match wrapper.unmasked_field_by_name_opt("value") {
        Some(value) => value.all_invalid(ctx),
        None => Ok(true),
    }
}
