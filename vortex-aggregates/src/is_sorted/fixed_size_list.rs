// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic sortedness for fixed-size lists of non-nullable bytes.

use std::ops::Range;

use vortex_array::ExecutionCtx;
use vortex_array::arrays::FixedSizeListArray;
use vortex_error::VortexResult;

use crate::fixed_size_bytes::FixedSizeBytes;
use crate::is_sorted::IsSortedOptions;

/// Check whether a fixed-size list of bytes is sorted by byte.
pub(super) fn check_fixed_size_list_sorted(
    array: &FixedSizeListArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let bytes = FixedSizeBytes::try_new(array, ctx)?;
    Ok(options.is_sorted(bytes.values(valid_rows)))
}
