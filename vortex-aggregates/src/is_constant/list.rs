// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Detects constant lists and fixed-size lists.
//!
//! Packed lists of equal length are identical if shifting the elements by one list leaves
//! every overlapping pair equal. List views with gaps or overlaps require separate comparisons.

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_error::VortexResult;

use super::is_constant;

pub(super) fn check_listview_constant(
    array: &ListViewArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if array.len() <= 1 {
        return Ok(true);
    }

    if !is_constant(array.sizes(), ctx)? {
        return Ok(false);
    }

    let size = array.size_at(0, ctx);
    if size == 0 || is_constant(array.offsets(), ctx)? {
        return Ok(true);
    }

    if array.is_zero_copy_to_list() {
        let start = array.offset_at(0, ctx);
        let end = start + array.len() * size;
        return packed_lists_equal(&array.elements().slice(start..end)?, size, ctx);
    }

    let first = array.list_elements_at(0, ctx)?;

    for i in 1..array.len() {
        if !all_non_distinct(&first, &array.list_elements_at(i, ctx)?, ctx)? {
            return Ok(false);
        }
    }

    Ok(true)
}

/// Compares adjacent lists in a packed array of elements.
///
/// `elements` must contain only complete, consecutive lists of `size` elements each.
pub(super) fn packed_lists_equal(
    elements: &ArrayRef,
    size: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if elements.len() <= size {
        return Ok(true);
    }

    // If the first two lists differ, the remaining elements can stay encoded.
    let first = elements.slice(0..size)?;
    let second = elements.slice(size..2 * size)?;
    let equal = all_non_distinct(&first, &second, ctx)?;
    if !equal || elements.len() == 2 * size {
        return Ok(equal);
    }

    // Decode the shared range once, but leave its children lazy. Recursive decoding could run
    // casts on fields that `all_non_distinct` skips because their parent struct is null.
    let rest = elements
        .slice(size..elements.len())?
        .execute::<Canonical>(ctx)?
        .into_array();
    let previous = rest.slice(0..rest.len() - size)?;
    let current = rest.slice(size..rest.len())?;

    all_non_distinct(&previous, &current, ctx)
}
