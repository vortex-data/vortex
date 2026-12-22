// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_error::VortexResult;

/// Check if a fixed-size list array is constant by comparing each list's elements.
///
/// Elements are compared with [`all_non_distinct`], which treats two nulls as equal and compares
/// extension values by their storage, like the rest of `is_constant`.
pub(super) fn check_fixed_size_list_constant(
    f: &FixedSizeListArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let list_size = f.list_size() as usize;
    if f.len() <= 1 || list_size == 0 {
        return Ok(true);
    }

    // Lists that differ usually differ in the first two.
    let first_elements = f.fixed_size_list_elements_at(0)?;
    if !all_non_distinct(&first_elements, &f.fixed_size_list_elements_at(1)?, ctx)? {
        return Ok(false);
    }

    // The lists are packed, so they are equal iff the elements repeat every `list_size` values.
    // Canonicalize once so the two overlapping slices do not decode the same elements twice.
    let elements = f
        .elements()
        .clone()
        .execute::<RecursiveCanonical>(ctx)?
        .0
        .into_array();

    let current = elements.slice(list_size..elements.len())?;
    let previous = elements.slice(0..elements.len() - list_size)?;

    all_non_distinct(&previous, &current, ctx)
}
