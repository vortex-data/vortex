// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_error::VortexResult;

use super::arrays_value_equal;

/// Check if a fixed-size list array is constant by comparing each list's elements.
pub(super) fn check_fixed_size_list_constant(
    f: &FixedSizeListArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let list_size = f.list_size() as usize;
    if f.len() <= 1 || list_size == 0 {
        return Ok(true);
    }

    // Comparing nested values must filter null parents before executing their children.
    let equal = if f.elements().dtype().is_nested() {
        all_non_distinct
    } else {
        arrays_value_equal
    };

    // Lists that differ usually differ in the first two.
    let first_elements = f.fixed_size_list_elements_at(0)?;
    let first_two_equal = equal(&first_elements, &f.fixed_size_list_elements_at(1)?, ctx)?;
    if !first_two_equal || f.len() == 2 {
        return Ok(first_two_equal);
    }

    // The lists are packed, so they are equal iff the elements repeat every `list_size` values.
    // Decode the top level once, leaving hidden children lazy.
    let elements = f.elements().clone().execute::<Canonical>(ctx)?.into_array();

    let current = elements.slice(list_size..elements.len())?;
    let previous = elements.slice(0..elements.len() - list_size)?;

    equal(&previous, &current, ctx)
}
