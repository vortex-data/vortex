// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::arrays::DecimalArray;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::match_each_decimal_value_type;

use crate::is_sorted::IsSortedOptions;

pub(super) fn check_decimal_sorted(
    array: &DecimalArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    match_each_decimal_value_type!(array.values_type(), |S| {
        compute_is_sorted::<S>(array, valid_rows, options)
    })
}

fn compute_is_sorted<T: NativeDecimalType>(
    array: &DecimalArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    let buf = array.buffer::<T>();
    options.is_sorted(buf[valid_rows].iter().copied())
}
