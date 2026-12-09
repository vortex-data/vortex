// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;

use fastlanes::BitPacking;
use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::unpack_iter::BitPacked as BitPackedUnpack;

/// BitPacked-specific `Sum`, `Max`, and `Min` kernel.
///
/// Unpacks each 1,024-element FastLanes chunk into a stack-allocated `[T; 1024]` scratch buffer
/// and accumulates directly in registers without allocating a full decoded `PrimitiveArray`.
#[derive(Debug)]
pub(crate) struct BitPackedAggregateKernel;

impl DynAggregateKernel for BitPackedAggregateKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(array) = batch.as_opt::<BitPacked>() else {
            return Ok(None);
        };

        // Fast path for both global and per-chunk BitPacked.v2 (including patches on Sum).
        if let BitWidthsView::Blocked(offsets_arr) = array.bit_widths() {
            if !aggregate_fn.is::<Sum>() || array.patches().is_some() {
                return Ok(None);
            }
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(zero_sum_scalar(batch.dtype().as_ptype())));
            }
            let offsets_prim = offsets_arr.clone().execute::<PrimitiveArray>(ctx)?;
            let offsets: Vec<usize> = match_each_unsigned_integer_ptype!(offsets_prim.ptype(), |O| {
                offsets_prim
                    .as_slice::<O>()
                    .iter()
                    .map(|&v| AsPrimitive::<usize>::as_(v))
                    .collect()
            });
            let ptype = batch.dtype().as_ptype();
            let result = match ptype {
                PType::U8 => sum_blocked_unsigned::<u8>(array, &offsets, &validity),
                PType::U16 => sum_blocked_unsigned::<u16>(array, &offsets, &validity),
                PType::U32 => sum_blocked_unsigned::<u32>(array, &offsets, &validity),
                PType::U64 => sum_blocked_unsigned::<u64>(array, &offsets, &validity),
                PType::I8 => sum_blocked_signed::<i8, u8>(array, &offsets, &validity),
                PType::I16 => sum_blocked_signed::<i16, u16>(array, &offsets, &validity),
                PType::I32 => sum_blocked_signed::<i32, u32>(array, &offsets, &validity),
                PType::I64 => sum_blocked_signed::<i64, u64>(array, &offsets, &validity),
                _ => return Ok(None),
            };
            return Ok(Some(result));
        }

        if aggregate_fn.is::<Sum>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(zero_sum_scalar(batch.dtype().as_ptype())));
            }
            let ptype = batch.dtype().as_ptype();
            let result = match ptype {
                PType::U8 => sum_unsigned::<u8>(array, &validity, ctx)?,
                PType::U16 => sum_unsigned::<u16>(array, &validity, ctx)?,
                PType::U32 => sum_unsigned::<u32>(array, &validity, ctx)?,
                PType::U64 => sum_unsigned::<u64>(array, &validity, ctx)?,
                PType::I8 => sum_signed::<i8>(array, &validity, ctx)?,
                PType::I16 => sum_signed::<i16>(array, &validity, ctx)?,
                PType::I32 => sum_signed::<i32>(array, &validity, ctx)?,
                PType::I64 => sum_signed::<i64>(array, &validity, ctx)?,
                _ => return Ok(None),
            };
            return Ok(Some(result));
        }

        if array.patches().is_some() {
            return Ok(None);
        }

        if aggregate_fn.is::<Max>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let result = match_each_integer_ptype!(batch.dtype().as_ptype(), |T| {
                max_int::<T>(array, &validity)?
            });
            return Ok(Some(result));
        }

        if aggregate_fn.is::<Min>() {
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let result = match_each_integer_ptype!(batch.dtype().as_ptype(), |T| {
                min_int::<T>(array, &validity)?
            });
            return Ok(Some(result));
        }

        Ok(None)
    }
}

fn zero_sum_scalar(ptype: PType) -> Scalar {
    if ptype.is_unsigned_int() {
        Scalar::primitive(0u64, Nullability::Nullable)
    } else {
        Scalar::primitive(0i64, Nullability::Nullable)
    }
}

fn sum_blocked_unsigned<T>(
    array: ArrayView<'_, BitPacked>,
    offsets: &[usize],
    validity: &Mask,
) -> Scalar
where
    T: BitPacking + Copy + Into<u64>,
{
    let packed_bytes = array.packed().as_host().as_slice();
    let offset = usize::from(array.offset());
    let len = array.len();
    let num_blocks = offsets.len().saturating_sub(1);
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; FL_CHUNK_SIZE];
    let mut acc: u64 = 0;
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    for b in 0..num_blocks {
        let start_in_block = if b == 0 { offset } else { 0 };
        let remaining = len - out_idx;
        if remaining == 0 {
            break;
        }
        let end_in_block = (start_in_block + remaining).min(FL_CHUNK_SIZE);
        let count = end_in_block - start_in_block;

        let byte_start = offsets[b];
        let byte_end = offsets[b + 1];
        let bw = (byte_end - byte_start) / 128;
        if bw == 0 {
            out_idx += count;
            continue;
        }

        let block_bytes = &packed_bytes[byte_start..byte_end];
        // SAFETY: `packed` buffer is aligned to `T` and holds exact FastLanes packed words.
        let packed_words = unsafe {
            std::slice::from_raw_parts(
                block_bytes.as_ptr().cast::<T>(),
                block_bytes.len() / size_of::<T>(),
            )
        };
        // SAFETY: `unchecked_unpack_uninit` initializes all 1,024 elements of `scratch`.
        let unpacked: &[T] = unsafe {
            BitPacking::unchecked_unpack_uninit(bw, packed_words, &mut scratch);
            std::slice::from_raw_parts(scratch.as_ptr().cast::<T>(), FL_CHUNK_SIZE)
        };

        if let Some(bb) = bits {
            for &v in &unpacked[start_in_block..end_in_block] {
                if bb.value(out_idx) {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Scalar::null(PType::U64.into()),
                    }
                }
                out_idx += 1;
            }
        } else if bw <= 52 {
            // For bw <= 52, 1,024 elements cannot overflow u64; auto-vectorizable SIMD reduction.
            let mut block_sum: u64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                block_sum = block_sum.wrapping_add(v.into());
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(PType::U64.into()),
            }
            out_idx += count;
        } else {
            let mut block_sum: u64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                match block_sum.checked_add(v.into()) {
                    Some(s) => block_sum = s,
                    None => return Scalar::null(PType::U64.into()),
                }
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(PType::U64.into()),
            }
            out_idx += count;
        }
    }

    Scalar::primitive(acc, Nullability::Nullable)
}

fn sum_blocked_signed<S, U>(
    array: ArrayView<'_, BitPacked>,
    offsets: &[usize],
    validity: &Mask,
) -> Scalar
where
    U: BitPacking + Copy,
    S: Copy + Into<i64>,
{
    let packed_bytes = array.packed().as_host().as_slice();
    let offset = usize::from(array.offset());
    let len = array.len();
    let num_blocks = offsets.len().saturating_sub(1);
    let mut scratch = [const { MaybeUninit::<U>::uninit() }; FL_CHUNK_SIZE];
    let mut acc: i64 = 0;
    let mut out_idx = 0usize;
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    for b in 0..num_blocks {
        let start_in_block = if b == 0 { offset } else { 0 };
        let remaining = len - out_idx;
        if remaining == 0 {
            break;
        }
        let end_in_block = (start_in_block + remaining).min(FL_CHUNK_SIZE);
        let count = end_in_block - start_in_block;

        let byte_start = offsets[b];
        let byte_end = offsets[b + 1];
        let bw = (byte_end - byte_start) / 128;
        if bw == 0 {
            out_idx += count;
            continue;
        }

        let block_bytes = &packed_bytes[byte_start..byte_end];
        let packed_words = unsafe {
            std::slice::from_raw_parts(
                block_bytes.as_ptr().cast::<U>(),
                block_bytes.len() / size_of::<U>(),
            )
        };
        let unpacked: &[S] = unsafe {
            BitPacking::unchecked_unpack_uninit(bw, packed_words, &mut scratch);
            std::slice::from_raw_parts(scratch.as_ptr().cast::<S>(), FL_CHUNK_SIZE)
        };

        if let Some(bb) = bits {
            for &v in &unpacked[start_in_block..end_in_block] {
                if bb.value(out_idx) {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Scalar::null(PType::I64.into()),
                    }
                }
                out_idx += 1;
            }
        } else if bw <= 52 {
            // For bw <= 52, 1,024 elements cannot overflow i64; auto-vectorizable SIMD reduction.
            let mut block_sum: i64 = 0;
            for &v in &unpacked[start_in_block..end_in_block] {
                block_sum = block_sum.wrapping_add(v.into());
            }
            match acc.checked_add(block_sum) {
                Some(s) => acc = s,
                None => return Scalar::null(PType::I64.into()),
            }
            out_idx += count;
        } else {
            for &v in &unpacked[start_in_block..end_in_block] {
                match acc.checked_add(v.into()) {
                    Some(s) => acc = s,
                    None => return Scalar::null(PType::I64.into()),
                }
            }
            out_idx += count;
        }
    }

    Scalar::primitive(acc, Nullability::Nullable)
}

fn apply_chunk_patches<T: Copy>(
    chunk: &mut [T],
    range_start: usize,
    indices: &[usize],
    values: &[T],
    cursor: &mut usize,
) {
    let range_end = range_start + chunk.len();
    while *cursor < indices.len() && indices[*cursor] < range_start {
        *cursor += 1;
    }
    while *cursor < indices.len() && indices[*cursor] < range_end {
        chunk[indices[*cursor] - range_start] = values[*cursor];
        *cursor += 1;
    }
}

fn load_patches_typed<T: vortex_array::dtype::NativePType>(
    array: ArrayView<'_, BitPacked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(Vec<usize>, PrimitiveArray)>> {
    let Some(p) = array.patches() else {
        return Ok(None);
    };
    let p_offset = p.offset();
    let indices_prim = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
    let indices: Vec<usize> = match_each_unsigned_integer_ptype!(indices_prim.ptype(), |I| {
        indices_prim
            .as_slice::<I>()
            .iter()
            .map(|&v| AsPrimitive::<usize>::as_(v) - p_offset)
            .collect()
    });
    let values = p.values().clone().execute::<PrimitiveArray>(ctx)?;
    Ok(Some((indices, values)))
}

fn sum_unsigned<T>(
    array: ArrayView<'_, BitPacked>,
    validity: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Into<u64>,
{
    let patches = load_patches_typed::<T>(array, ctx)?;
    let mut patch_cursor = 0usize;
    let bw = match array.bit_widths() {
        BitWidthsView::Global(w) => usize::from(w),
        BitWidthsView::Blocked(_) => 64,
    };
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut acc: u64 = 0;
    let mut cur_idx = 0usize;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::U64.into())),
                    }
                }
                cur_idx += header.len();
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut had_patch = false;
                if let Some((ref idxs, ref vals)) = patches {
                    let before = patch_cursor;
                    apply_chunk_patches(chunk, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                    had_patch = patch_cursor != before;
                }
                if !had_patch && bw <= 52 {
                    let mut chunk_acc: u64 = 0;
                    for &v in chunk.iter() {
                        chunk_acc = chunk_acc.wrapping_add(v.into());
                    }
                    match acc.checked_add(chunk_acc) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::U64.into())),
                    }
                } else {
                    for &v in chunk.iter() {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::U64.into())),
                        }
                    }
                }
                cur_idx += chunk.len();
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::U64.into())),
                    }
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals_mask) => {
            let bits = vals_mask.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::U64.into())),
                        }
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(chunk, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::U64.into())),
                        }
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::U64.into())),
                        }
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(Scalar::primitive(acc, Nullability::Nullable))
}

fn sum_signed<T>(
    array: ArrayView<'_, BitPacked>,
    validity: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Into<i64>,
{
    let patches = load_patches_typed::<T>(array, ctx)?;
    let mut patch_cursor = 0usize;
    let bw = match array.bit_widths() {
        BitWidthsView::Global(w) => usize::from(w),
        BitWidthsView::Blocked(_) => 64,
    };
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut acc: i64 = 0;
    let mut cur_idx = 0usize;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::I64.into())),
                    }
                }
                cur_idx += header.len();
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut had_patch = false;
                if let Some((ref idxs, ref vals)) = patches {
                    let before = patch_cursor;
                    apply_chunk_patches(chunk, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                    had_patch = patch_cursor != before;
                }
                if !had_patch && bw <= 52 {
                    let mut chunk_acc: i64 = 0;
                    for &v in chunk.iter() {
                        chunk_acc = chunk_acc.wrapping_add(v.into());
                    }
                    match acc.checked_add(chunk_acc) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::I64.into())),
                    }
                } else {
                    for &v in chunk.iter() {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::I64.into())),
                        }
                    }
                }
                cur_idx += chunk.len();
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, cur_idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    match acc.checked_add(v.into()) {
                        Some(s) => acc = s,
                        None => return Ok(Scalar::null(PType::I64.into())),
                    }
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals_mask) => {
            let bits = vals_mask.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(header, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in header.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::I64.into())),
                        }
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(chunk, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::I64.into())),
                        }
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                if let Some((ref idxs, ref vals)) = patches {
                    apply_chunk_patches(trailer, idx, idxs, vals.as_slice::<T>(), &mut patch_cursor);
                }
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        match acc.checked_add(v.into()) {
                            Some(s) => acc = s,
                            None => return Ok(Scalar::null(PType::I64.into())),
                        }
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(Scalar::primitive(acc, Nullability::Nullable))
}

fn max_int<T>(array: ArrayView<'_, BitPacked>, validity: &Mask) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Ord + Into<Scalar>,
{
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut best: Option<T> = None;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    best = Some(match best {
                        Some(b) => b.max(v),
                        None => v,
                    });
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut local = chunk[0];
                for &v in &chunk[1..] {
                    if v > local {
                        local = v;
                    }
                }
                best = Some(match best {
                    Some(b) => b.max(local),
                    None => local,
                });
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    best = Some(match best {
                        Some(b) => b.max(v),
                        None => v,
                    });
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            let bits = vals.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.max(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(match best {
        Some(v) => v.into().into_nullable(),
        None => Scalar::null(array.dtype().as_nullable()),
    })
}

fn min_int<T>(array: ArrayView<'_, BitPacked>, validity: &Mask) -> VortexResult<Scalar>
where
    T: BitPackedUnpack + Ord + Into<Scalar>,
{
    let mut scratch = [const { MaybeUninit::<T>::uninit() }; 1024];
    let mut iter = array.unpacked_chunks::<T>(&mut scratch)?;
    let mut best: Option<T> = None;

    match validity {
        Mask::AllTrue(_) => {
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    best = Some(match best {
                        Some(b) => b.min(v),
                        None => v,
                    });
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                let mut local = chunk[0];
                for &v in &chunk[1..] {
                    if v < local {
                        local = v;
                    }
                }
                best = Some(match best {
                    Some(b) => b.min(local),
                    None => local,
                });
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    best = Some(match best {
                        Some(b) => b.min(v),
                        None => v,
                    });
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            let bits = vals.bit_buffer();
            let mut idx = 0usize;
            if let Some(header) = iter.initial() {
                for &v in header.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            let mut full = iter.full_chunks();
            while let Some(chunk) = full.next_chunk() {
                for &v in chunk.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
            if let Some(trailer) = iter.trailer() {
                for &v in trailer.iter() {
                    if bits.value(idx) {
                        best = Some(match best {
                            Some(b) => b.min(v),
                            None => v,
                        });
                    }
                    idx += 1;
                }
            }
        }
    }

    Ok(match best {
        Some(v) => v.into().into_nullable(),
        None => Scalar::null(array.dtype().as_nullable()),
    })
}
