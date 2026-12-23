// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::min;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_error::VortexResult;

use crate::array::DeltaArrayExt;
use crate::array::DeltaArraySlotsExt;
use crate::vtable::Delta;

impl SliceReduce for Delta {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let bases = array.bases();
        let deltas = array.deltas();
        let order = array.order();
        let lanes = array.lanes();
        let strip_len = array.strip_len();

        if range.is_empty() {
            return Ok(Some(
                Delta::try_new(
                    bases.slice(0..0)?,
                    deltas.slice(0..0)?,
                    array.validity()?.slice(range)?,
                    0,
                    0,
                    order,
                    u32::try_from(lanes)?,
                    u32::try_from(strip_len)?,
                )?
                .into_array(),
            ));
        }

        let block_size = array.block_size();
        let physical_start = range.start + array.offset();
        let physical_stop = range.end + array.offset();

        let start_blk = physical_start / block_size;
        let stop_blk = physical_stop.div_ceil(block_size);
        let bases_per_blk = order as usize * lanes;

        let new_bases = bases.slice(
            min(start_blk * bases_per_blk, bases.len())..min(stop_blk * bases_per_blk, bases.len()),
        )?;
        let new_deltas = deltas.slice(
            min(start_blk * block_size, deltas.len())..min(stop_blk * block_size, deltas.len()),
        )?;

        Ok(Some(
            Delta::try_new(
                new_bases,
                new_deltas,
                array.validity()?.slice(range.clone())?,
                physical_start % block_size,
                range.len(),
                order,
                u32::try_from(lanes)?,
                u32::try_from(strip_len)?,
            )?
            .into_array(),
        ))
    }
}
