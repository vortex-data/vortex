// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic sortedness for fixed-size binary arrays.
//!
//! At width zero the validity mask determines order because all non-null rows are equal.

use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::byte_rows_sorted;
use crate::ExecutionCtx;
use crate::aggregate_fn::fns::fixed_size_bytes::byte_rows;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;

/// Check whether fixed-size binary values are sorted by byte, with nulls first.
pub(super) fn check_fixed_size_binary_sorted(
    array: &FixedSizeBinaryArray,
    strict: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    if validity.all_false() {
        return Ok(!strict || validity.len() < 2);
    }

    let byte_width = array.byte_width() as usize;
    if byte_width == 0 {
        return Ok(zero_width_rows_are_sorted(&validity, strict));
    }

    let bytes = array.buffer_handle().try_to_host_sync()?;
    Ok(byte_rows_sorted(
        |range| byte_rows(&bytes, byte_width, range),
        &validity,
        strict,
    ))
}

fn zero_width_rows_are_sorted(validity: &Mask, strict: bool) -> bool {
    // Strict order can contain at most one null followed by one empty value.
    if strict {
        return validity.len() < 2 || (validity.len() == 2 && validity.first() == Some(1));
    }

    // The empty values are all equal, so valid rows must form a suffix.
    validity
        .first()
        .is_none_or(|first_valid| first_valid == validity.false_count())
}
