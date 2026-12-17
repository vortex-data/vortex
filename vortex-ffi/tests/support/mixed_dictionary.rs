// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex::array::ArrayRef;
use vortex::array::IntoArray;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::error::VortexResult;

/// The dictionary and plain chunks used to generate and verify the checked-in fixture.
pub(super) fn fixture_arrays() -> VortexResult<[ArrayRef; 2]> {
    let dictionary = DictArray::try_new(
        PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
        PrimitiveArray::from_iter([10i32, 20]).into_array(),
    )?
    .into_array();
    let plain = PrimitiveArray::from_iter([30i32, 10, 40]).into_array();
    Ok([dictionary, plain])
}

/// String chunks include out-of-line UTF-8 values and an empty string.
pub(super) fn string_fixture_arrays() -> VortexResult<[ArrayRef; 2]> {
    let dictionary = DictArray::try_new(
        PrimitiveArray::from_iter([1u8, 0, 1]).into_array(),
        VarBinViewArray::from_iter_str(["dictionary-value-α", "dictionary-value-β"]).into_array(),
    )?
    .into_array();
    let plain =
        VarBinViewArray::from_iter_str(["plain-value-γ", "dictionary-value-α", ""]).into_array();
    Ok([dictionary, plain])
}
