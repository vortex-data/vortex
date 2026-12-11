// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Metadata-only `SliceReduce` for [`Pivco`].

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;

use crate::array::Pivco;

impl SliceReduce for Pivco {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let validity = Self::validity(array)?.slice(range.clone())?;
        let data = array.data().slice(array.len(), range.clone())?;
        Ok(Some(
            Self::try_new(array.dtype().clone(), range.len(), data, validity)?.into_array(),
        ))
    }
}
