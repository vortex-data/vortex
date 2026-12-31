// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::atomic::Ordering;

use num_traits::ToPrimitive;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::arrays::BitmapIndices;
use crate::arrays::BoolArray;
use crate::arrays::Patched;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::bitmap_indices::BitmapIndicesArrayExt;
use crate::arrays::bitmap_indices::BitmapIndicesArraySlotsExt;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::match_each_unsigned_integer_ptype;
use crate::patches::PATCH_CHUNK_SIZE;

/// Decoded bitmap view for a [`Patched`] array whose `patch_indices` child is a chunk-relative
/// [`BitmapIndices`] aligned with the array's physical row range.
pub(super) struct BitmapPatchView {
    pub(super) bits: BitBuffer,
    pub(super) start_pos: usize,
}

/// Returns a validated [`BitmapPatchView`] when `array.patch_indices()` is a chunk-relative
/// [`BitmapIndices`] (`modulus == PATCH_CHUNK_SIZE`) contained within `array`'s physical row
/// range, avoiding materialization of `u16` patch positions.
pub(super) fn try_bitmap_patch_view(
    array: ArrayView<'_, Patched>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<BitmapPatchView>> {
    let Some(bm) = array.patch_indices().as_opt::<BitmapIndices>() else {
        return Ok(None);
    };
    if usize::try_from(bm.modulus()).ok() != Some(PATCH_CHUNK_SIZE) {
        return Ok(None);
    }
    let Ok(start_pos) = usize::try_from(bm.start_pos()) else {
        return Ok(None);
    };
    let end_pos = match start_pos.checked_add(bm.bitmap().len()) {
        Some(end) => end,
        None => return Ok(None),
    };
    let array_end = array.offset + array.len();
    if start_pos < array.offset || end_pos > array_end {
        return Ok(None);
    }

    let bool_arr = bm.bitmap().clone().execute::<BoolArray>(ctx)?;
    let bits = bool_arr.to_bit_buffer();

    if !array.checked_positions() {
        let offsets = array
            .patch_chunk_offsets()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        match_each_unsigned_integer_ptype!(offsets.ptype(), |I| {
            validate_bitmap_chunk_offsets(array, &bits, start_pos, offsets.as_slice::<I>())?;
        });
        array.share_position_check().store(true, Ordering::Relaxed);
    }

    Ok(Some(BitmapPatchView { bits, start_pos }))
}

fn validate_bitmap_chunk_offsets(
    array: ArrayView<'_, Patched>,
    bits: &BitBuffer,
    start_pos: usize,
    starts: &[impl ToPrimitive],
) -> VortexResult<()> {
    let offset = array.offset;
    let end = offset + array.len();
    let first_chunk = offset / PATCH_CHUNK_SIZE;
    let num_chunks = end.div_ceil(PATCH_CHUNK_SIZE) - first_chunk;
    vortex_ensure_eq!(starts.len(), num_chunks);
    vortex_ensure!(starts.first().and_then(ToPrimitive::to_usize) == Some(0));

    let bit_end = start_pos + bits.len();
    let mut running = 0usize;
    for (chunk, start) in starts.iter().enumerate() {
        let expected = start
            .to_usize()
            .ok_or_else(|| vortex_err!("Chunk offset exceeds usize"))?;
        vortex_ensure_eq!(
            running,
            expected,
            "BitmapIndices chunk offset disagrees with bitmap popcount"
        );
        let chunk_begin = (first_chunk + chunk) * PATCH_CHUNK_SIZE;
        let chunk_end = chunk_begin + PATCH_CHUNK_SIZE;
        let ov_begin = chunk_begin.max(start_pos);
        let ov_end = chunk_end.min(bit_end);
        if ov_begin < ov_end {
            running += bits.count_range(ov_begin - start_pos, ov_end - start_pos);
        }
    }
    vortex_ensure_eq!(
        running,
        array.patch_indices().len(),
        "BitmapIndices true count disagrees with Patched patch count"
    );
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a position within a 1024-row chunk fits u16"
)]
pub(super) fn local_position(row: u64) -> u16 {
    (row % PATCH_CHUNK_SIZE as u64) as u16
}

pub(super) fn chunk_start(
    offsets: &ArrayRef,
    chunk: usize,
    count: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    if chunk == offsets.len() {
        return Ok(count);
    }
    if let Some(p) = offsets.as_opt::<Primitive>()
        && p.buffer_handle().is_on_host()
    {
        return match_each_unsigned_integer_ptype!(p.ptype(), |I| {
            p.as_slice::<I>()[chunk]
                .to_usize()
                .ok_or_else(|| vortex_err!("Chunk offset exceeds usize"))
        });
    }
    usize::try_from(&offsets.execute_scalar(chunk, ctx)?)
}

/// Wire metadata describes the children but cannot prove that their contents are sorted.
/// Defer executing the position children until an operation first uses them. This also
/// lets inspection and copying retain unknown encodings without trying to execute them.
pub(super) fn ensure_positions(
    array: ArrayView<'_, Patched>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if !array.checked_positions() {
        if try_bitmap_patch_view(array, ctx)?.is_some() {
            return Ok(());
        }
        visit_array_chunks(array, ctx, |_, _| {})?;
    }
    Ok(())
}

pub(super) fn visit_array_chunks(
    array: ArrayView<'_, Patched>,
    ctx: &mut ExecutionCtx,
    visit: impl FnMut(usize, &[u16]),
) -> VortexResult<()> {
    let indices = array
        .patch_indices()
        .clone()
        .execute::<PrimitiveArray>(ctx)?;
    let offsets = array
        .patch_chunk_offsets()
        .clone()
        .execute::<PrimitiveArray>(ctx)?;
    match_each_unsigned_integer_ptype!(offsets.ptype(), |I| {
        visit_positions(
            array,
            indices.as_slice::<u16>(),
            offsets.as_slice::<I>(),
            visit,
        )
    })
}

pub(super) fn lower_bound(
    array: ArrayView<'_, Patched>,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    let indices = array.patch_indices();
    if index == array.len() {
        return Ok(indices.len());
    }
    let row = array.offset + index;
    let chunk = row / PATCH_CHUNK_SIZE - array.offset / PATCH_CHUNK_SIZE;
    let offsets = array.patch_chunk_offsets();
    if let Some(bm) = try_bitmap_patch_view(array, ctx)? {
        if row <= bm.start_pos {
            return Ok(0);
        }
        if row >= bm.start_pos + bm.bits.len() {
            return Ok(indices.len());
        }
        let lo = chunk_start(offsets, chunk, indices.len(), ctx)?;
        let chunk_origin = (array.offset / PATCH_CHUNK_SIZE + chunk) * PATCH_CHUNK_SIZE;
        let prefix_begin = chunk_origin.max(bm.start_pos) - bm.start_pos;
        let prefix_end = row - bm.start_pos;
        return Ok(lo + bm.bits.count_range(prefix_begin, prefix_end));
    }
    let mut lo = chunk_start(offsets, chunk, indices.len(), ctx)?;
    let mut hi = chunk_start(offsets, chunk + 1, indices.len(), ctx)?;
    let needle = local_position(row as u64);
    if let Some(p) = indices.as_opt::<Primitive>()
        && p.buffer_handle().is_on_host()
    {
        return Ok(lo + p.as_slice::<u16>()[lo..hi].partition_point(|&x| x < needle));
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u16::try_from(&indices.execute_scalar(mid, ctx)?)? < needle {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

/// Visit each chunk with its physical row origin and local positions.
pub(super) fn visit_positions(
    array: ArrayView<'_, Patched>,
    local: &[u16],
    starts: &[impl ToPrimitive],
    mut visit: impl FnMut(usize, &[u16]),
) -> VortexResult<()> {
    let validate = !array.checked_positions();
    let offset = array.offset;
    let end = offset + array.len(); // Checked when validating the array shape.
    let first_chunk = offset / PATCH_CHUNK_SIZE;
    vortex_ensure_eq!(starts.len(), end.div_ceil(PATCH_CHUNK_SIZE) - first_chunk);
    vortex_ensure!(starts.first().and_then(ToPrimitive::to_usize) == Some(0));
    let mut start = 0;
    let ends = starts
        .iter()
        .skip(1)
        .map(|n| n.to_usize())
        .chain(std::iter::once(Some(local.len())));
    for (chunk, stop) in ends.enumerate() {
        let stop = stop.ok_or_else(|| vortex_err!("Chunk offset exceeds usize"))?;
        let entries = local
            .get(start..stop)
            .ok_or_else(|| vortex_err!("Invalid patch chunk range"))?;
        let base = (first_chunk + chunk) * PATCH_CHUNK_SIZE;
        if validate {
            // Valid chunks dominate reads. Check adjacent positions without short-circuiting
            // so the compiler can vectorize the comparisons.
            let sorted = entries
                .array_windows::<2>()
                .fold(true, |sorted, [a, b]| sorted & (a < b));
            vortex_ensure!(sorted);
            if let (Some(&first), Some(&last)) = (entries.first(), entries.last()) {
                vortex_ensure!(usize::from(last) < PATCH_CHUNK_SIZE);
                vortex_ensure!(
                    base + usize::from(first) >= offset && base + usize::from(last) < end
                );
            }
        }
        visit(base, entries);
        start = stop;
    }
    if validate {
        array.share_position_check().store(true, Ordering::Relaxed);
    }
    Ok(())
}
