// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_native_ptype;

use crate::is_sorted::IsSortedOptions;

pub(super) fn check_primitive_sorted(
    array: &PrimitiveArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    match_each_native_ptype!(array.ptype(), |P| {
        compute_is_sorted::<P>(array, valid_rows, options)
    })
}

fn compute_is_sorted<T: NativePType>(
    array: &PrimitiveArray,
    valid_rows: Range<usize>,
    options: &IsSortedOptions,
) -> bool {
    let slice = array.as_slice::<T>();
    options.is_sorted(slice[valid_rows].iter().copied().map(NativeValue))
}
