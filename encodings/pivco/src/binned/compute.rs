// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy `SliceReduce` and block-skipping `FilterKernel`/`TakeExecute` for [`Binned`].

#![expect(clippy::cast_possible_truncation)]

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
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::Binned;
use super::BinnedArraySlotsExt;
use super::BinnedData;
use super::codec;
use super::ordered_to_typed_primitive;
use crate::Pivco;

/// Above `1/8` selectivity, full-array decode + gather beats per-block scratch decode.
const FULL_ARRAY_DECODE_RATIO: usize = 8;

impl SliceReduce for Binned {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let new_len = range.len();
        if new_len == 0 {
            let empty_ids = array.bin_ids().slice(0..0)?;
            let empty_validity = Binned::validity(array)?.slice(0..0)?;
            let empty_data = if data.is_pow2_table() {
                BinnedData::try_new_pow2(
                    0,
                    data.block_size(),
                    0,
                    data.raw_lane_offsets().slice(0..0),
                    data.raw_bits().slice(0..0),
                )?
            } else {
                BinnedData::try_new(
                    0,
                    data.block_size(),
                    data.tz(),
                    data.lowers().into(),
                    data.ebits().into(),
                    data.raw_lane_offsets().slice(0..0),
                    data.raw_bits().slice(0..0),
                )?
            };
            return Ok(Some(
                Binned::try_new(
                    array.dtype().clone(),
                    0,
                    empty_data,
                    empty_ids,
                    empty_validity,
                )?
                .into_array(),
            ));
        }

        // If `max_ebits > 0` and `bin_ids` is not `Pivco`, fall back to decode+slice so
        // non-zero offsets cannot desync from `raw_lane_offsets`.
        if data.max_ebits() > 0 && !array.bin_ids().is::<Pivco>() {
            return Ok(None);
        }

        let start = data.offset() + range.start;
        let end = data.offset() + range.end;
        let first_block = start / data.block_size();
        let end_block = end.div_ceil(data.block_size());
        let new_offset = start % data.block_size();

        let sliced_ids = array.bin_ids().slice(range.clone())?;
        let sliced_validity = Binned::validity(array)?.slice(range)?;
        let sliced_offs = if data.max_ebits() == 0 {
            data.raw_lane_offsets().slice(0..0)
        } else {
            data.raw_lane_offsets()
                .slice((first_block * 4) * 4..(end_block * 4 + 1) * 4)
        };
        let new_data = if data.is_pow2_table() {
            BinnedData::try_new_pow2(
                new_offset,
                data.block_size(),
                data.max_ebits(),
                sliced_offs,
                data.raw_bits().clone(),
            )?
        } else {
            BinnedData::try_new(
                new_offset,
                data.block_size(),
                data.tz(),
                data.lowers().into(),
                data.ebits().into(),
                sliced_offs,
                data.raw_bits().clone(),
            )?
        };
        Ok(Some(
            Binned::try_new(
                array.dtype().clone(),
                new_len,
                new_data,
                sliced_ids,
                sliced_validity,
            )?
            .into_array(),
        ))
    }
}

impl FilterKernel for Binned {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let len = array.len();
        if !data.is_on_host() || data.offset() != 0 {
            return Ok(None);
        }
        let Some(pb) = array.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        let true_count = mask.true_count();
        if true_count == 0 {
            let validity = Binned::validity(array)?.filter(mask)?;
            return Ok(Some(ordered_to_typed_primitive(
                Vec::new(),
                array.dtype().as_ptype(),
                data.tz(),
                data.is_pow2_table(),
                validity,
            )?));
        }
        if true_count * FULL_ARRAY_DECODE_RATIO > len {
            return Ok(None);
        }
        let Some(values) = mask.values() else {
            return Ok(None);
        };
        let indices = values.indices();
        let block_size = data.block_size();
        let (lo_lut, eb_lut, mask_lut) = data.build_luts();
        let max_ebits = data.max_ebits();
        let lane_offs_host = data.raw_lane_offsets().try_to_host_sync()?;
        let raw_bits_host = data.raw_bits().try_to_host_sync()?;
        let lane_offs = lane_offs_host.as_slice();
        let raw_bits = raw_bits_host.as_slice();

        let mut out = Vec::with_capacity(true_count);
        let mut scratch = Vec::new();
        let num_blocks = len.div_ceil(block_size);
        let mut touched = vec![false; num_blocks];
        for &idx in indices {
            if idx < len {
                touched[idx / block_size] = true;
            }
        }
        let mut cursor = 0usize;

        pb.data().for_each_selected_block(
            len,
            |b, _start, _blen| b < touched.len() && touched[b],
            |b, start, syms| {
                let blen = syms.len();
                let end = start + blen;
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                scratch.resize(blen, 0u64);
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..blen],
                );
                while cursor < indices.len() && indices[cursor] < start {
                    cursor += 1;
                }
                while cursor < indices.len() && indices[cursor] < end {
                    out.push(scratch[indices[cursor] - start]);
                    cursor += 1;
                }
            },
        )?;

        let validity = Binned::validity(array)?.filter(mask)?;
        let _ = block_size;
        Ok(Some(ordered_to_typed_primitive(
            out,
            array.dtype().as_ptype(),
            data.tz(),
            data.is_pow2_table(),
            validity,
        )?))
    }
}

impl TakeExecute for Binned {
    #[expect(clippy::cognitive_complexity)]
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let len = array.len();
        if !data.is_on_host() || data.offset() != 0 || len == 0 {
            return Ok(None);
        }
        let Some(pb) = array.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        let take_len = indices.len();
        if take_len == 0 {
            let validity = Binned::validity(array)?.take(indices)?;
            return Ok(Some(ordered_to_typed_primitive(
                Vec::new(),
                array.dtype().as_ptype(),
                data.tz(),
                data.is_pow2_table(),
                validity,
            )?));
        }
        if take_len * FULL_ARRAY_DECODE_RATIO > len {
            return Ok(None);
        }
        let idx_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let idx_mask = idx_prim.validity()?.execute_mask(take_len, ctx)?;
        let block_size = data.block_size();
        let num_blocks = len.div_ceil(block_size);

        // Group valid (row_index, output_pos) pairs by block so each touched block decodes once.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(take_len);
        match_each_integer_ptype!(idx_prim.ptype(), |I| {
            let slice = idx_prim.as_slice::<I>();
            if idx_mask.all_true() {
                for (out_pos, &raw_i) in slice.iter().enumerate() {
                    let row = raw_i as usize;
                    pairs.push((row, out_pos));
                }
            } else {
                for (out_pos, &raw_i) in slice.iter().enumerate() {
                    if idx_mask.value(out_pos) {
                        let row = raw_i as usize;
                        pairs.push((row, out_pos));
                    }
                }
            }
        });
        pairs.sort_unstable_by_key(|&(row, _)| row);

        let mut touched = vec![false; num_blocks];
        for &(row, _) in &pairs {
            if row < len {
                touched[row / block_size] = true;
            }
        }

        let (lo_lut, eb_lut, mask_lut) = data.build_luts();
        let max_ebits = data.max_ebits();
        let lane_offs_host = data.raw_lane_offsets().try_to_host_sync()?;
        let raw_bits_host = data.raw_bits().try_to_host_sync()?;
        let lane_offs = lane_offs_host.as_slice();
        let raw_bits = raw_bits_host.as_slice();

        let mut out = vec![0u64; take_len];
        let mut scratch = Vec::new();
        let mut p_cursor = 0usize;

        pb.data().for_each_selected_block(
            len,
            |b, _start, _blen| b < touched.len() && touched[b],
            |b, start, syms| {
                let blen = syms.len();
                let end = start + blen;
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                scratch.resize(blen, 0u64);
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..blen],
                );
                while p_cursor < pairs.len() && pairs[p_cursor].0 < start {
                    p_cursor += 1;
                }
                while p_cursor < pairs.len() && pairs[p_cursor].0 < end {
                    let (row, out_pos) = pairs[p_cursor];
                    out[out_pos] = scratch[row - start];
                    p_cursor += 1;
                }
            },
        )?;

        let validity = Binned::validity(array)?.take(indices)?;
        Ok(Some(ordered_to_typed_primitive(
            out,
            array.dtype().as_ptype(),
            data.tz(),
            data.is_pow2_table(),
            validity,
        )?))
    }
}
