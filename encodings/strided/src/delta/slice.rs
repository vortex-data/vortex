// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy [`SliceReduce`] implementation for [`StridedDelta`].

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;

use super::StridedDelta;
use super::StridedDeltaArrayExt;
use super::StridedDeltaArraySlotsExt;
use super::codec::block_len_opt;

impl SliceReduce for StridedDelta {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let stride = array.stride();
        let reset_rows = array.reset_rows();
        let validity = child_to_validity(array.validity_child(), array.dtype().nullability())
            .slice(range.clone())?;

        if range.is_empty() {
            return Ok(Some(
                StridedDelta::try_new(
                    array.deltas().slice(0..0)?,
                    stride,
                    reset_rows,
                    0,
                    0,
                    validity,
                )?
                .into_array(),
            ));
        }

        let new_offset = array.offset() + range.start;
        let new_end = array.offset() + range.end;
        let trim_start = match block_len_opt(stride, reset_rows)? {
            Some(block_len) => (new_offset / block_len) * block_len,
            None => 0,
        };

        let sliced_deltas = array.deltas().slice(trim_start..new_end)?;
        Ok(Some(
            StridedDelta::try_new(
                sliced_deltas,
                stride,
                reset_rows,
                new_offset - trim_start,
                range.len(),
                validity,
            )?
            .into_array(),
        ))
    }
}
