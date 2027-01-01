// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::Cell;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Decoder;
use crate::decompress::ordered_to_primitive;

/// Above `1/8` selectivity, full-array decode + gather beats per-block scratch decode.
pub(super) const FULL_ARRAY_DECODE_RATIO: usize = 8;

/// Gather sorted (logical row, destination) pairs. The predicate and the consumer
/// share a cursor so gaps cost no allocations and each touched block decodes once.
pub(super) fn gather(
    array: ArrayView<'_, Binned>,
    rows: impl Iterator<Item = (usize, usize)>,
    len: usize,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let child = array.bin_ids().optimize_ctx(ctx)?;
    let Some(ids) = array.data().aligned_pivco(&child) else {
        return Ok(None);
    };
    let data = array.data();
    let decoder = Decoder::new(array, ctx)?;
    let mut out = vec![0; len];
    let mut scratch = Vec::new();
    let mut rows = rows.peekable();
    let next = Cell::new(rows.next());
    ids.data().try_for_each_selected_block(
        ids.len(),
        |_, start, n| {
            next.get()
                .is_some_and(|(row, _)| row + data.offset() < start + n)
        },
        |b, start, syms| {
            let block = decoder.block(b, syms)?;
            // For one hit, walk only its residual lane. With multiple hits,
            // amortize the four-lane unpack across all rows in the block.
            if let Some((row, dst)) = next.get()
                && rows
                    .peek()
                    .is_none_or(|&(r, _)| r + data.offset() >= start + syms.len())
            {
                out[dst] = block.value(row + data.offset() - start)?;
                next.set(rows.next());
                return Ok(());
            }

            scratch.resize(syms.len(), 0);
            block.unpack(&mut scratch);
            while let Some((row, dst)) = next.get() {
                let pos = row + data.offset() - start;
                if pos >= syms.len() {
                    break;
                }
                out[dst] = scratch[pos];
                next.set(rows.next());
            }
            Ok(())
        },
    )?;
    Ok(Some(
        ordered_to_primitive(out, array.dtype().as_ptype(), data, validity).into_array(),
    ))
}

#[cfg(test)]
mod tests;
