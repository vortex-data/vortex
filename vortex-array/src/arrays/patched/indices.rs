// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::atomic::Ordering;

use num_traits::ToPrimitive;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::arrays::Patched;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::match_each_unsigned_integer_ptype;
use crate::patches::PATCH_CHUNK_SIZE;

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
    if index == 0 {
        return Ok(0);
    }
    if index == array.len() {
        return Ok(indices.len());
    }
    let row = array.offset + index;
    let chunk = row / PATCH_CHUNK_SIZE - array.offset / PATCH_CHUNK_SIZE;
    let offsets = array.patch_chunk_offsets();
    let mut lo = chunk_start(offsets, chunk, indices.len(), ctx)?;
    let needle = local_position(row as u64);
    if needle == 0 {
        return Ok(lo);
    }
    let mut hi = chunk_start(offsets, chunk + 1, indices.len(), ctx)?;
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
            // Check a whole chunk in parallel lanes on the common valid-input path.
            let ordered = entries
                .array_windows::<2>()
                .fold(true, |ok, &[a, b]| ok & (a < b));
            vortex_ensure!(
                ordered,
                "Patch positions must be strictly increasing within a chunk"
            );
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
