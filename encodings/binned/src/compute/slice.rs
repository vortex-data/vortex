// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;

use crate::Binned;
use crate::BinnedArraySlotsExt;

impl SliceReduce for Binned {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let len = range.len();
        let (data, blocks) = array.data().sliced(range.clone(), array.bin_ids().len());
        let ids = array.bin_ids().slice(blocks)?;
        let bits = if len == 0 {
            array.raw_bits().slice(0..0)?
        } else {
            array.raw_bits().clone()
        };
        let validity = Binned::validity(array)?.slice(range)?;
        Ok(Some(
            Binned::try_new(array.dtype().clone(), len, data, ids, bits, validity)?.into_array(),
        ))
    }
}
