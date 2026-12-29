// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArrayExt;

impl SliceReduce for BitSplit {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        array
            .map_parts(|part| part.slice(range.clone()))
            .map(|sliced| Some(sliced.into_array()))
    }
}
