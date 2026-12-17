// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Constant detection for lists and fixed-size lists.
//!
//! Lists of equal size can share one comparison across all adjacent pairs when their elements
//! are packed together. Other views need a separate comparison for each list.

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

    // Views can overlap or leave gaps, so only the elements in each view participate.
    let first = array.list_elements_at(0, ctx)?;
    for i in 1..array.len() {
        if !all_non_distinct(&first, &array.list_elements_at(i, ctx)?, ctx)? {
            return Ok(false);
        }
    }

    Ok(true)
}

/// `elements` must contain only complete, consecutive lists of `size` elements each.
pub(super) fn packed_lists_equal(
    elements: &ArrayRef,
    size: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if elements.len() <= size {
        return Ok(true);
    }

    // A mismatch here saves decoding the rest of the batch.
    let first = elements.slice(0..size)?;
    let second = elements.slice(size..2 * size)?;
    let equal = all_non_distinct(&first, &second, ctx)?;
    if !equal || elements.len() == 2 * size {
        return Ok(equal);
    }

    // Decode the overlapping slices once. A recursive decode would run casts on values that
    // `all_non_distinct` skips because their parent is null.
    let rest = elements
        .slice(size..elements.len())?
        .execute::<Canonical>(ctx)?
        .into_array();
    let previous = rest.slice(0..rest.len() - size)?;
    let current = rest.slice(size..rest.len())?;

    all_non_distinct(&previous, &current, ctx)
}
