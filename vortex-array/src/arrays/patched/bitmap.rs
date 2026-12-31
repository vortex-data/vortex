// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Specialized decoding for [`Patched`] arrays whose `patch_indices` child is a chunk-relative
//! [`BitmapIndices`](crate::arrays::BitmapIndices), avoiding `u16` index materialization.

use num_traits::AsPrimitive;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;

use crate::ArrayRef;
use crate::IntoArray;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::Constant;
use crate::arrays::PatchedArray;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::indices::BitmapPatchView;
use crate::block::BlockValidity;
use crate::dtype::NativePType;
use crate::match_each_native_ptype;
use crate::patches::PATCH_CHUNK_SIZE;
use crate::validity::Validity;

/// Single-pass fill + scatter decode for `Patched(Constant, BitmapIndices)` on primitive types.
pub(super) fn execute_constant_bitmap_primitive(
    array: PatchedArray,
    bm: BitmapPatchView,
) -> VortexResult<ArrayRef> {
    let len = array.len();
    let rel_start = bm.start_pos - array.offset;
    let rel_end = rel_start + bm.bits.len();
    let fill_scalar = array.inner().as_::<Constant>().scalar().clone();
    let base_validity = array.inner().validity()?;
    let patch_values = array.patch_values().as_::<Primitive>();
    let patch_validity = patch_values.validity()?;

    let validity = match (base_validity, patch_validity) {
        (Validity::NonNullable, Validity::NonNullable) => Validity::NonNullable,
        (Validity::AllValid, Validity::AllValid) => Validity::AllValid,
        (Validity::AllInvalid, Validity::AllInvalid) => Validity::AllInvalid,
        (Validity::AllInvalid, Validity::NonNullable | Validity::AllValid) => {
            if rel_start == 0 && rel_end == len {
                Validity::Array(BoolArray::new(bm.bits.clone(), Validity::NonNullable).into_array())
            } else {
                let mut valid_bits = BitBufferMut::new_unset(len);
                bm.bits
                    .for_each_set_index(|b| valid_bits.set(rel_start + b));
                Validity::Array(
                    BoolArray::new(valid_bits.freeze(), Validity::NonNullable).into_array(),
                )
            }
        }
        _ => array.validity()?,
    };

    let prim = match_each_native_ptype!(array.dtype().as_ptype(), |T| {
        let fill_val = fill_scalar
            .as_primitive()
            .typed_value::<T>()
            .unwrap_or_default();
        let vals = patch_values.as_slice::<T>();
        let buf = scatter_constant_bitmap::<T>(fill_val, vals, &bm.bits, rel_start, len)?;
        PrimitiveArray::new(buf, validity)
    });
    Ok(prim.into_array())
}

fn scatter_constant_bitmap<T: NativePType>(
    fill_val: T,
    patch_vals: &[T],
    bits: &BitBuffer,
    rel_start: usize,
    len: usize,
) -> VortexResult<Buffer<T>> {
    let mut out = BufferMut::<T>::with_capacity(len);
    out.push_n(fill_val, rel_start);

    let chunks = bits.chunks();
    let mut p = 0usize;

    for word in chunks.iter() {
        if word == 0 {
            out.push_n(fill_val, 64);
        } else if word == u64::MAX {
            vortex_ensure!(
                p + 64 <= patch_vals.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            out.extend_from_slice(&patch_vals[p..p + 64]);
            p += 64;
        } else {
            let base = out.len();
            out.push_n(fill_val, 64);
            let dst = &mut out.as_mut_slice()[base..base + 64];
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                vortex_ensure!(
                    p < patch_vals.len(),
                    "BitmapIndices patch count exceeds patch_values length"
                );
                dst[tz] = patch_vals[p];
                p += 1;
                w &= w - 1;
            }
        }
    }

    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let base = out.len();
        out.push_n(fill_val, rem_len);
        let dst = &mut out.as_mut_slice()[base..base + rem_len];
        let mut w = chunks.remainder_bits() & ((1u64 << rem_len) - 1);
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            vortex_ensure!(
                p < patch_vals.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            dst[tz] = patch_vals[p];
            p += 1;
            w &= w - 1;
        }
    }

    let trailing = len - (rel_start + bits.len());
    out.push_n(fill_val, trailing);
    vortex_ensure_eq!(
        p,
        patch_vals.len(),
        "BitmapIndices set-bit count disagrees with patch_values length"
    );
    Ok(out.freeze())
}

/// Direct bitmap-guided in-place patch over an already-canonical primitive inner array.
pub(super) fn execute_primitive_bitmap_replace(
    array: PatchedArray,
    bm: BitmapPatchView,
) -> VortexResult<ArrayRef> {
    let rel_start = bm.start_pos - array.offset;
    let validity = array.validity()?;
    let ptype = array.dtype().as_ptype();
    let patch_values = array.patch_values().clone().downcast::<Primitive>();
    let inner = array.inner().clone().downcast::<Primitive>();
    drop(array);

    let prim = match_each_native_ptype!(ptype, |T| {
        let out = patch_primitive_bitmap::<T>(
            inner.to_buffer::<T>(),
            patch_values.as_slice::<T>(),
            &bm.bits,
            rel_start,
        )?;
        PrimitiveArray::new(out, validity)
    });
    Ok(prim.into_array())
}

fn patch_primitive_bitmap<T: NativePType>(
    base: Buffer<T>,
    vals: &[T],
    bits: &BitBuffer,
    rel_start: usize,
) -> VortexResult<Buffer<T>> {
    let mut out = base
        .try_into_mut()
        .unwrap_or_else(|b| BufferMut::copy_from(b.as_slice()));
    let slice = out.as_mut_slice();
    let chunks = bits.chunks();
    let mut row = rel_start;
    let mut p = 0usize;

    for word in chunks.iter() {
        if word == u64::MAX {
            vortex_ensure!(
                p + 64 <= vals.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            slice[row..row + 64].copy_from_slice(&vals[p..p + 64]);
            p += 64;
        } else {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                vortex_ensure!(
                    p < vals.len(),
                    "BitmapIndices patch count exceeds patch_values length"
                );
                slice[row + tz] = vals[p];
                p += 1;
                w &= w - 1;
            }
        }
        row += 64;
    }

    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mut w = chunks.remainder_bits() & ((1u64 << rem_len) - 1);
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            vortex_ensure!(
                p < vals.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            slice[row + tz] = vals[p];
            p += 1;
            w &= w - 1;
        }
    }
    vortex_ensure_eq!(
        p,
        vals.len(),
        "BitmapIndices set-bit count disagrees with patch_values length"
    );
    Ok(out.freeze())
}

/// Direct bitmap-guided patch over an already-canonical boolean inner array.
pub(super) fn execute_bool_bitmap_replace(
    array: PatchedArray,
    bm: BitmapPatchView,
) -> VortexResult<ArrayRef> {
    let rel_start = bm.start_pos - array.offset;
    let validity = array.validity()?;
    let values = array.patch_values().as_::<Bool>();
    let replacement_bits = values.bit_buffer_view();
    let base = array.inner().clone().downcast::<Bool>().into_bit_buffer();
    let mut output = base
        .try_into_mut()
        .unwrap_or_else(|bits| BitBufferMut::copy_from(&bits));

    let bit_offset = output.offset();
    let bytes = output.as_mut_slice();
    let chunks = bm.bits.chunks();
    let mut row = rel_start;
    let mut p = 0usize;

    for word in chunks.iter() {
        let mut w = word;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            vortex_ensure!(
                p < replacement_bits.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            let value = replacement_bits.value(p);
            let bit = row + tz + bit_offset;
            let shift = bit % 8;
            let byte = &mut bytes[bit / 8];
            *byte = (*byte & !(1 << shift)) | (u8::from(value) << shift);
            p += 1;
            w &= w - 1;
        }
        row += 64;
    }

    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mut w = chunks.remainder_bits() & ((1u64 << rem_len) - 1);
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            vortex_ensure!(
                p < replacement_bits.len(),
                "BitmapIndices patch count exceeds patch_values length"
            );
            let value = replacement_bits.value(p);
            let bit = row + tz + bit_offset;
            let shift = bit % 8;
            let byte = &mut bytes[bit / 8];
            *byte = (*byte & !(1 << shift)) | (u8::from(value) << shift);
            p += 1;
            w &= w - 1;
        }
    }
    vortex_ensure_eq!(
        p,
        replacement_bits.len(),
        "BitmapIndices set-bit count disagrees with patch_values length"
    );

    Ok(BoolArray::new(output.freeze(), validity).into_array())
}

/// Applies bitmap-encoded patches for a single fused decoding block without `u16` index buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper threading PatchReplace fields without cloning"
)]
pub(super) fn apply_bitmap_patch_block<T: NativePType>(
    bits: &BitBuffer,
    start_pos: usize,
    offsets: &Buffer<u64>,
    patch_values: &Buffer<T>,
    patch_valid: &Mask,
    array_offset: usize,
    block_start: usize,
    values: &mut [T],
    validity: &mut BlockValidity<'_>,
) {
    let begin = array_offset + block_start;
    let end = begin + values.len();
    let bit_end = start_pos + bits.len();
    let ov_begin = begin.max(start_pos);
    let ov_end = end.min(bit_end);
    if ov_begin >= ov_end {
        return;
    }

    let keep_validity = validity.known_all_valid() && patch_valid.all_true();
    let chunk = ov_begin / PATCH_CHUNK_SIZE - array_offset / PATCH_CHUNK_SIZE;
    let chunk_origin = (array_offset / PATCH_CHUNK_SIZE + chunk) * PATCH_CHUNK_SIZE;
    let chunk_bit_start = chunk_origin.max(start_pos) - start_pos;
    let ov_bit_start = ov_begin - start_pos;
    let ov_bit_end = ov_end - start_pos;
    let first: usize = offsets[chunk].as_();
    let mut p = first + bits.count_range(chunk_bit_start, ov_bit_start);

    let sub = bits.slice(ov_bit_start..ov_bit_end);
    let chunks = sub.chunks();
    let mut row = ov_begin - begin;

    for word in chunks.iter() {
        if word == u64::MAX && keep_validity {
            values[row..row + 64].copy_from_slice(&patch_values[p..p + 64]);
            p += 64;
        } else {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                values[row + tz] = patch_values[p];
                if !keep_validity {
                    validity.set(row + tz, patch_valid.value(p));
                }
                p += 1;
                w &= w - 1;
            }
        }
        row += 64;
    }

    let rem_len = chunks.remainder_len();
    if rem_len > 0 {
        let mut w = chunks.remainder_bits() & ((1u64 << rem_len) - 1);
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            values[row + tz] = patch_values[p];
            if !keep_validity {
                validity.set(row + tz, patch_valid.value(p));
            }
            p += 1;
            w &= w - 1;
        }
    }
}
