// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Estimating how much a plan reads for each of its rows, from the plan's shape alone.

use vortex_error::VortexResult;

use super::Concat;
use super::ListPack;
use super::PlanRef;

/// The leaf values `plan` reads for one of its rows, on average, and whether any of them are
/// in lists.
///
/// A struct reads one value per leaf field, and a list reads its offset and the values of the
/// elements it holds on average, known from the row counts of the list and of its elements. So
/// a scan can size its chunks by the values they hold and not by their rows: a row of a column
/// of 3,000-element lists weighs what 3,000 rows of an integer column do.
///
/// Reads no segment, and looks at one chunk of a chunked plan.
pub fn values_per_row(plan: &PlanRef) -> VortexResult<(f64, bool)> {
    if let Some(list) = plan.as_opt::<ListPack>() {
        let elements = list.elements()?;
        let per_list = elements.row_count() as f64 / list.row_count().max(1) as f64;
        return Ok((1.0 + per_list * values_per_row(&elements)?.0, true));
    }
    if plan.is::<Concat>() {
        // Chunks of one column have one shape.
        return match plan.children().next() {
            Some(chunk) => values_per_row(chunk?),
            None => Ok((1.0, false)),
        };
    }
    let (mut values, mut lists) = (0.0, false);
    for child in plan.children() {
        let child = child?;
        // A child over other rows, such as dictionary values, is not read per row.
        if child.row_count() == plan.row_count() {
            let (child_values, child_lists) = values_per_row(child)?;
            values += child_values;
            lists |= child_lists;
        }
    }
    Ok((values.max(1.0), lists))
}
