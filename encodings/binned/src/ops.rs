// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::ProbeState;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Decoder;
use crate::decompress::ordered_to_scalar;

impl OperationsVTable<Binned> for Binned {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if !state.is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        let data = array.data();
        let q = if data.max_ebits() == 0 {
            // No residuals: the bin's lower bound is the value.
            let sym = array
                .bin_ids()
                .execute_scalar(index, ctx)?
                .as_primitive()
                .typed_value::<u8>()
                .ok_or_else(|| vortex_err!("Binned bin_ids scalar unexpectedly null"))?;
            *data.lowers()[..data.bin_count()]
                .get(usize::from(sym))
                .ok_or_else(|| vortex_err!("Undefined bin ID {sym}"))?
        } else {
            // Read only the block that holds the row.
            let pos = data.offset() + index;
            let block = pos / data.block_size();
            let decoder = Decoder::new(data)?;
            let read = |ids: &[u8]| decoder.block(block, ids)?.value(pos % data.block_size());
            if let Some(pb) = array.bin_ids().as_opt::<Pivco>() {
                pb.data().with_decoded_block(block, read)?
            } else {
                let start = block * data.block_size();
                let end = (start + data.block_size()).min(array.len());
                let ids = array
                    .bin_ids()
                    .slice(start..end)?
                    .execute::<PrimitiveArray>(ctx)?;
                read(ids.as_slice::<u8>())?
            }
        };
        Ok(ordered_to_scalar(
            q,
            array.dtype().as_ptype(),
            data.tz(),
            data.is_pow2_table(),
            array.dtype().nullability(),
        ))
    }

    fn scalar_at(
        array: ArrayView<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

#[cfg(test)]
mod tests;
