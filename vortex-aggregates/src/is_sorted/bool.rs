// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::arrays::BoolArray;
use vortex_array::arrays::bool::BoolArrayExt;

use crate::is_sorted::IsSortedOptions;

pub(super) fn check_bool_sorted(
    array: &BoolArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    let values = array.bit_buffer_view();
    options.is_sorted(values.slice(valid_rows).iter())
}
