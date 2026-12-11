// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic sortedness for fixed-size lists of non-nullable bytes.

use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeListArray;
use vortex_error::VortexResult;

use super::byte_rows_sorted;
use crate::fixed_size_bytes::FixedSizeBytes;
use crate::is_sorted::IsSortedOptions;

/// Check whether a fixed-size list of bytes is sorted by byte.
pub(super) fn check_fixed_size_list_sorted(
    array: &FixedSizeListArray,
    options: &IsSortedOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let mask = array.as_ref().validity()?.execute_mask(array.len(), ctx)?;
    let bytes = FixedSizeBytes::try_new(array, ctx)?;
    Ok(byte_rows_sorted(
        |range| bytes.values(range),
        &mask,
        options,
    ))
}
