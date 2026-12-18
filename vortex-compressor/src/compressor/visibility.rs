// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Restricts fallible expressions to rows their ancestors expose.
//!
//! Even measuring the uncompressed size can execute a nested expression. Prepare the input
//! before that first read so sizing, sampling, and compression see the same rows.

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListView;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::Union;
use vortex_array::arrays::UnionArray;
use vortex_array::arrays::dict::has_fallible_scalar_fn;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::union::UnionArrayExt;
use vortex_array::arrays::union::UnionArraySlotsExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

/// Restricts nested expressions before the compressor first reads the array.
pub(super) fn prepare_nested(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    if !array.dtype().is_nested() {
        return Ok(array.clone());
    }

    prepare_rows(array, &Mask::new_true(array.len()), ctx)
}

/// Checks whether a subtree needs row selection without executing its validity or type IDs.
fn has_fallible_leaf(array: &ArrayRef) -> bool {
    if !array.dtype().is_nested() {
        return has_fallible_scalar_fn(array);
    }
    array.children_iter().any(has_fallible_leaf)
}

/// Propagates ancestor visibility in each child's row coordinates, preserving its declared dtype.
fn prepare_rows(
    array: &ArrayRef,
    visible: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if array.is_empty() || !has_fallible_leaf(array) {
        return Ok(array.clone());
    }

    if let Some(extension) = array.as_opt::<Extension>() {
        // Even a primitive-backed extension may reject the default storage value as a scalar.
        let storage = prepare_rows(extension.storage_array(), visible, ctx)?;
        return Ok(ExtensionArray::try_new(extension.ext_dtype().clone(), storage)?.into_array());
    }

    if !array.dtype().is_nested() {
        return select_leaf(array, visible);
    }

    if let Some(structure) = array.as_opt::<Struct>() {
        let validity = structure.struct_validity();
        let rows = visible & &validity.execute_mask(array.len(), ctx)?;
        let fields = structure
            .iter_unmasked_fields()
            .map(|field| prepare_rows(field, &rows, ctx))
            .collect::<VortexResult<Vec<_>>>()?;
        return Ok(StructArray::try_new_with_dtype(
            fields,
            structure.struct_fields().clone(),
            array.len(),
            validity,
        )?
        .into_array());
    }

    if let Some(lists) = array.as_opt::<FixedSizeList>() {
        let validity = lists.fixed_size_list_validity();
        let rows = visible & &validity.execute_mask(array.len(), ctx)?;
        let element_rows = fixed_size_element_mask(&rows, lists.list_size() as usize);
        let elements = prepare_rows(lists.elements(), &element_rows, ctx)?;
        return Ok(FixedSizeListArray::try_new(
            elements,
            lists.list_size(),
            validity,
            array.len(),
        )?
        .into_array());
    }

    if let Some(union) = array.as_opt::<Union>() {
        return prepare_union(union, visible, ctx);
    }

    if let Some(lists) = array.as_opt::<List>() {
        let rows = Definedness::try_new(visible.clone(), Mask::new_true(array.len()))?;
        let element_rows = rows.list_elements(&lists.into_owned(), ctx)?;
        let elements = prepare_rows(lists.elements(), element_rows.present(), ctx)?;
        return Ok(
            ListArray::try_new(elements, lists.offsets().clone(), array.validity()?, ctx)?
                .into_array(),
        );
    }

    if let Some(views) = array.as_opt::<ListView>() {
        return prepare_list_view(views, visible, ctx);
    }

    Ok(array.clone())
}

/// Keeps the leaf's length while excluding hidden inputs from the fallible expression.
fn select_leaf(array: &ArrayRef, visible: &Mask) -> VortexResult<ArrayRef> {
    if visible.all_true() {
        return Ok(array.clone());
    }

    // A null index would widen a non-nullable field. Redirect hidden rows to a visible row
    // instead. Take pushes the selection through fallible functions before evaluating them.
    let Some(first) = visible.first() else {
        return Ok(
            ConstantArray::new(Scalar::default_value(array.dtype()), array.len()).into_array(),
        );
    };
    let indices = PrimitiveArray::from_iter(
        visible
            .iter()
            .enumerate()
            .map(|(i, valid)| if valid { i as u64 } else { first as u64 }),
    );
    array.take(indices.into_array())
}

/// Expands each visible run of fixed-size lists into the corresponding run of elements.
fn fixed_size_element_mask(rows: &Mask, width: usize) -> Mask {
    if width == 0 {
        return Mask::new_true(0);
    }
    match rows {
        Mask::AllTrue(len) => Mask::new_true(len * width),
        Mask::AllFalse(len) => Mask::new_false(len * width),
        Mask::Values(bits) => Mask::from_slices(
            rows.len() * width,
            bits.bit_buffer()
                .set_slices()
                .map(|(start, end)| (start * width, end * width))
                .collect(),
        ),
    }
}

/// An element is visible if any visible, valid list view references it.
fn prepare_list_view(
    views: ArrayView<'_, ListView>,
    visible: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = views.listview_validity();
    let rows = visible & &validity.execute_mask(views.len(), ctx)?;
    let elements = views.elements();
    let referenced = if rows.all_false() || elements.is_empty() {
        Mask::new_false(elements.len())
    } else {
        views
            .array()
            .filter(rows)?
            .execute::<ListViewArray>(ctx)?
            .compute_referenced_elements_mask(ctx)?
    };
    let elements = prepare_rows(elements, &referenced, ctx)?;
    Ok(ListViewArray::try_new(
        elements,
        views.offsets().clone(),
        views.sizes().clone(),
        validity,
        ctx,
    )?
    .into_array())
}

/// Restricts each child to visible rows whose non-null type ID selects that child.
fn prepare_union(
    union: ArrayView<'_, Union>,
    visible: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let variants = union.variants();
    let ids = union.type_ids();
    let ids = if visible.all_false() && !ids.dtype().is_nullable() {
        // Zero need not be a declared type ID.
        let tag = Scalar::primitive(variants.child_index_to_tag(0), ids.dtype().nullability());
        ConstantArray::new(tag, union.len()).into_array()
    } else {
        prepare_rows(ids, visible, ctx)?
    };
    let ids = ids.execute::<PrimitiveArray>(ctx)?;
    let rows = visible & &ids.validity()?.execute_mask(union.len(), ctx)?;
    let mut children = Vec::with_capacity(union.children().len());
    for (&tag, child) in variants.type_ids().iter().zip(union.iter_children()) {
        if !has_fallible_leaf(child) {
            children.push(child.clone());
            continue;
        }
        let selected = Mask::from_iter(ids.as_slice::<u8>().iter().map(|&id| id == tag));
        let child_rows = &rows & &selected;
        children.push(prepare_rows(child, &child_rows, ctx)?);
    }
    Ok(UnionArray::try_new(ids.into_array(), variants.clone(), children)?.into_array())
}
