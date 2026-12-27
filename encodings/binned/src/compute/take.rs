// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::match_each_integer_ptype;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::gather::FULL_ARRAY_DECODE_RATIO;
use super::gather::gather;
use crate::Binned;

impl TakeExecute for Binned {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() || indices.len() > array.len() / FULL_ARRAY_DECODE_RATIO {
            return Ok(None);
        }
        let prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let mask = prim.validity()?.execute_mask(indices.len(), ctx)?;
        let mut pairs = Vec::with_capacity(mask.true_count());
        match_each_integer_ptype!(prim.ptype(), |I| {
            for (dst, &idx) in prim.as_slice::<I>().iter().enumerate() {
                if mask.value(dst) {
                    let row = checked_index(idx, array.len())?;
                    pairs.push((row, dst));
                }
            }
        });
        if !pairs.is_sorted_by_key(|&(row, _)| row) {
            pairs.sort_unstable_by_key(|&(row, _)| row);
        }
        gather(
            array,
            pairs.into_iter(),
            indices.len(),
            Binned::validity(array)?.take(indices)?,
            ctx,
        )
    }
}

fn checked_index(
    idx: impl TryInto<usize> + std::fmt::Display + Copy,
    len: usize,
) -> VortexResult<usize> {
    idx.try_into()
        .ok()
        .filter(|&row| row < len)
        .ok_or_else(|| vortex_err!("Take index {idx} out of bounds for length {len}"))
}
