// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validity of scalar functions over their logical rows.
//!
//! A null check must preserve errors from visible values. [`Definedness`] determines which stored
//! fields belong to valid structs. Lists can also have unreferenced elements. Filtering these
//! children before evaluation prevents errors from values that the parent hides.

use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::aggregate_fn::definedness::Definedness;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListViewArray;
use crate::arrays::StructArray;
use crate::arrays::extension::ExtensionArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use crate::arrays::listview::ListViewArrayExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::map::MapArraySlotsExt;
use crate::arrays::struct_::StructArrayExt;
use crate::scalar_fn::ArrayReduceNode;
use crate::scalar_fn::ReduceNode;
use crate::validity::Validity;

/// Returns the validity used by `IS NULL` and `IS NOT NULL`.
///
/// Infallible inputs can supply their validity lazily. Fallible inputs must first succeed on
/// every logical row, even when their result type excludes nulls.
pub fn validity_for_null_check(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
    if ArrayReduceNode::new(&array).is_infallible()? {
        return array.validity();
    }

    execute_fallible_validity(array, ctx)
}

/// Let each operator select its inputs before checking the lazy children of its canonical result.
/// Evaluating the children first could force an untaken branch of a `CASE` expression.
pub(crate) fn execute_fallible_validity(
    array: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Validity> {
    match array.execute::<Canonical>(ctx)? {
        Canonical::Struct(array) => struct_validity(array, ctx),
        Canonical::List(array) => list_validity(array, ctx),
        Canonical::FixedSizeList(array) => fixed_size_list_validity(array, ctx),
        Canonical::Map(map) => execute_fallible_validity(map.entries().clone(), ctx),
        Canonical::Extension(ext) => execute_fallible_validity(ext.storage_array().clone(), ctx),
        array @ (Canonical::Union(_) | Canonical::Variant(_)) => {
            active_child_validity(array.into_array(), ctx)
        }
        array => array.into_array().validity()?.execute(ctx),
    }
}

fn struct_validity(array: StructArray, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
    let fields = Definedness::new_true(array.len()).struct_fields(&array, ctx)?;

    for field in array.iter_unmasked_fields() {
        validate_selected(field, fields.defined(), ctx)?;
    }

    Ok(Validity::from_mask(
        fields.defined().clone(),
        array.dtype().nullability(),
    ))
}

fn list_validity(array: ListViewArray, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
    let validity = array.validity()?.execute(ctx)?;
    let valid = validity.execute_mask(array.len(), ctx)?;

    if valid.all_false() || array.elements().is_empty() {
        return Ok(validity);
    }

    // Views can overlap or have gaps. Only valid views contribute referenced elements.
    let views = array.filter(valid)?.execute::<ListViewArray>(ctx)?;
    let present = views.compute_referenced_elements_mask(ctx)?;
    validate_selected(views.elements(), &present, ctx)?;

    Ok(validity)
}

fn fixed_size_list_validity(
    array: FixedSizeListArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Validity> {
    let validity = array.validity()?.execute(ctx)?;
    let valid = validity.execute_mask(array.len(), ctx)?;

    if valid.all_false() || ArrayReduceNode::new(array.elements()).is_infallible()? {
        return Ok(validity);
    }

    // The fixed-size list filter expands each selected row to its element range.
    let selected = array.filter(valid)?.execute::<FixedSizeListArray>(ctx)?;
    execute_fallible_validity(selected.elements().clone(), ctx)?;

    Ok(validity)
}

fn active_child_validity(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
    // Probing delegates the choice of active child to the encoding. A bulk traversal of every
    // child could raise an error from an inactive value.
    let mut probe = array.repeated_probe();

    for index in 0..array.len() {
        probe.execute_scalar(index, ctx)?;
    }

    array.validity()?.execute(ctx)
}

fn validate_selected(
    array: &ArrayRef,
    selected: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if selected.all_false() || ArrayReduceNode::new(array).is_infallible()? {
        return Ok(());
    }

    execute_fallible_validity(array.filter(selected.clone())?, ctx)?;

    Ok(())
}
