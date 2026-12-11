// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy `SliceReduce` and block-skipping `FilterKernel`/`TakeExecute` for [`Binned`].

use std::cell::Cell;
use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::match_each_integer_ptype;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use super::Binned;
use super::BinnedArraySlotsExt;
use super::decode::Decoder;
use super::ordered_to_typed_primitive;
use crate::Pivco;

/// Above `1/8` selectivity, full-array decode + gather beats per-block scratch decode.
const FULL_ARRAY_DECODE_RATIO: usize = 8;

impl SliceReduce for Binned {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let mut data = array.data().clone();
        let ids = if let Some(child) = array.bin_ids().as_opt::<Pivco>() {
            let Some(ids) = Pivco::slice(child, range.clone())? else {
                return Ok(None);
            };
            ids
        } else if range.is_empty() || data.max_ebits() == 0 {
            array.bin_ids().slice(range.clone())?
        } else {
            return Ok(None);
        };
        let len = range.len();
        if len == 0 {
            data.offset = 0;
            data.raw_lane_offsets = data.raw_lane_offsets.slice(0..0);
            data.raw_bits = data.raw_bits.slice(0..0);
        } else {
            let start = data.offset + range.start;
            if data.max_ebits() > 0 {
                // Residuals are relative to the original, physically complete blocks.
                let first = start / data.block_size;
                let end = (data.offset + range.end).div_ceil(data.block_size);
                data.raw_lane_offsets = data.raw_lane_offsets.slice(first * 16..end * 16 + 4);
            }
            data.offset = start % data.block_size;
        }
        let validity = Binned::validity(array)?.slice(range)?;
        Ok(Some(
            Binned::try_new(array.dtype().clone(), len, data, ids, validity)?.into_array(),
        ))
    }
}

/// Gather sorted (logical row, destination) pairs. The predicate and the consumer
/// share a cursor so gaps cost no allocations and each touched block decodes once.
fn gather(
    array: ArrayView<'_, Binned>,
    mut rows: impl Iterator<Item = (usize, usize)>,
    len: usize,
    validity: Validity,
) -> VortexResult<Option<ArrayRef>> {
    let Some(ids) = array.bin_ids().as_opt::<Pivco>() else {
        return Ok(None);
    };
    let data = array.data();
    let decoder = Decoder::new(data)?;
    let mut out = vec![0; len];
    let mut scratch = Vec::new();
    let next = Cell::new(rows.next());
    ids.data().try_for_each_selected_block(
        array.len(),
        |_, start, n| {
            next.get()
                .is_some_and(|(row, _)| row + data.offset() < start + n)
        },
        |b, start, syms| {
            scratch.resize(syms.len(), 0);
            decoder.block(b, syms)?.unpack(&mut scratch);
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
    Ok(Some(ordered_to_typed_primitive(
        out,
        array.dtype().as_ptype(),
        data.tz(),
        data.is_pow2_table(),
        validity,
    )?))
}

impl FilterKernel for Binned {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !array.data().is_on_host() || mask.true_count() > array.len() / FULL_ARRAY_DECODE_RATIO {
            return Ok(None);
        }
        let indices = mask.values().map_or(&[][..], |values| values.indices());
        gather(
            array,
            indices.iter().copied().zip(0..),
            indices.len(),
            Binned::validity(array)?.filter(mask)?,
        )
    }
}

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
