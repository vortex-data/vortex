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
    if index == array.len() {
        return Ok(indices.len());
    }
    let row = array.offset + index;
    let chunk = row / PATCH_CHUNK_SIZE - array.offset / PATCH_CHUNK_SIZE;
    let offsets = array.patch_chunk_offsets();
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

/// Whether each position is greater than the one before it.
///
/// Valid chunks dominate reads, so each block of 64 adjacent pairs is compared without
/// short-circuiting, which lets the compiler vectorize and unroll it. Only whole blocks
/// short-circuit. `is_sorted_by` can exit after any pair, so it stays scalar and is several
/// times slower on a full chunk.
fn strictly_increasing(positions: &[u16]) -> bool {
    fn all_less(lhs: &[u16], rhs: &[u16]) -> bool {
        lhs.iter()
            .zip(rhs)
            .fold(true, |less, (a, b)| less & (a < b))
    }
    let Some(pairs) = positions.len().checked_sub(1) else {
        return true;
    };
    let (lhs, lhs_rest) = positions[..pairs].as_chunks::<64>();
    let (rhs, rhs_rest) = positions[1..].as_chunks::<64>();
    lhs.iter().zip(rhs).all(|(a, b)| all_less(a, b)) && all_less(lhs_rest, rhs_rest)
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
            vortex_ensure!(strictly_increasing(entries));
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

#[cfg(test)]
mod tests {
    use super::strictly_increasing;

    #[test]
    fn strictly_increasing_rejects_any_unordered_pair() {
        // Lengths around the 64-pair block, with a repeat or a descent in each block.
        for len in [0u16, 1, 2, 64, 65, 66, 129, 1024] {
            let sorted: Vec<u16> = (0..len).map(|i| i * 2).collect();
            assert!(strictly_increasing(&sorted), "len {len}");
            for at in [1, 63, 64, 65, 128, 1023]
                .into_iter()
                .filter(|&at| at < sorted.len())
            {
                for value in [sorted[at - 1], 0] {
                    let mut positions = sorted.clone();
                    positions[at] = value;
                    assert!(!strictly_increasing(&positions), "len {len}, at {at}");
                }
            }
        }
    }
}
