// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scalar access (`probe_scalar` and `scalar_at`) for `vortex.delta`.
//!
//! Decodes only the single lane of the single block containing the requested element, from row 0
//! up to the target row. Repeated probes that revisit a block cache the decoded block.

use fastlanes::BitPacking;
use fastlanes::FastLanes;
use fastlanes::delta_index;
use num_traits::AsPrimitive;
use num_traits::WrappingAdd;
use num_traits::WrappingSub;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::ProbeState;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_integer_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_fastlanes::BitPacked;
use vortex_fastlanes::BitPackedArrayExt;
use vortex_fastlanes::BitWidthsView;

use crate::Delta;
use crate::DeltaArrayExt;
use crate::DeltaArraySlotsExt;
use crate::STRIP_SIZE;
use crate::array::decompress::DeltaBlocks;
use crate::array::decompress::PackedDeltas;
use crate::array::decompress::unzigzag;

/// State retained across repeated probes on a [`DeltaArray`](crate::DeltaArray).
#[derive(Default)]
pub struct DeltaProbeState {
    /// Cached decoded block `(block_index, values_in_logical_order)`.
    block: Option<(usize, PrimitiveArray)>,
    /// Last block read via single-lane decode; a second hit in the same block caches the block.
    lane_read: Option<usize>,
}

pub(crate) fn scalar_at(
    state: &mut ProbeState<'_, Delta>,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let array = state.array();
    if !state.is_valid(index, ctx)? {
        return Ok(Scalar::null(array.dtype().clone()));
    }
    let block_size = array.block_size();
    let position = array.offset() + index;
    let blk = position / block_size;
    let within = position % block_size;

    match state.retained() {
        Some(retained) => {
            if let Some((cached, decoded)) = &retained.block
                && *cached == blk
            {
                return Ok(value_at(array, decoded, within));
            }
            if retained.lane_read != Some(blk)
                && let Some(value) = lane_value(array, blk, within, ctx)?
            {
                retained.lane_read = Some(blk);
                return Ok(value);
            }
            let decoded = &retained
                .block
                .insert((blk, decode_single_block(array, blk, ctx)?))
                .1;
            Ok(value_at(array, decoded, within))
        }
        None => match lane_value(array, blk, within, ctx)? {
            Some(value) => Ok(value),
            None => Ok(value_at(
                array,
                &decode_single_block(array, blk, ctx)?,
                within,
            )),
        },
    }
}

fn value_at(array: ArrayView<'_, Delta>, decoded: &PrimitiveArray, within: usize) -> Scalar {
    let nullability = array.dtype().nullability();
    match_each_integer_ptype!(decoded.ptype(), |P| {
        Scalar::primitive::<P>(decoded.as_slice::<P>()[within], nullability)
    })
}

fn decode_single_block(
    array: ArrayView<'_, Delta>,
    blk: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let order = array.order() as usize;
    let lanes = array.lanes();
    let block_size = array.block_size();
    let original_ptype = array.dtype().as_ptype();

    let bases_per_blk = order * lanes;
    let block_bases = array
        .bases()
        .slice(blk * bases_per_blk..(blk + 1) * bases_per_blk)?
        .execute::<PrimitiveArray>(ctx)?
        .reinterpret_cast(original_ptype.to_unsigned());
    let block_deltas = array
        .deltas()
        .slice(blk * block_size..(blk + 1) * block_size)?;

    let block_array = Delta::try_new(
        block_bases.reinterpret_cast(original_ptype).into(),
        block_deltas,
        Validity::NonNullable,
        0,
        block_size,
        array.order(),
        u32::try_from(lanes)?,
        u32::try_from(array.strip_len())?,
    )?;

    let decoded = match_each_unsigned_integer_ptype!(original_ptype.to_unsigned(), |T| {
        let blocks = DeltaBlocks::<T, { T::LANES }, { T::T }>::for_array(
            block_array.as_view(),
            block_bases.to_buffer::<T>(),
            ctx,
        )?;
        PrimitiveArray::new(blocks.decode_all(), Validity::NonNullable)
    });
    Ok(decoded.reinterpret_cast(original_ptype))
}

/// Decode a single element by walking only its lane in `blk` from row 0 through `target_row`.
/// Returns `Ok(None)` when `deltas` is not a host-resident `Primitive`, `BitPacked`, or
/// `ZigZag(BitPacked)` array (so the caller falls back to decoding the block).
fn lane_value(
    array: ArrayView<'_, Delta>,
    blk: usize,
    within: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    let ptype = array.dtype().as_ptype();
    let nullability = array.dtype().nullability();
    let Some(bits) = match_each_unsigned_integer_ptype!(ptype.to_unsigned(), |T| {
        lane_value_bits::<T>(array, blk, within, ctx)?.map(|v| v.as_())
    }) else {
        return Ok(None);
    };
    let bits: u64 = bits;
    #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    Ok(Some(match_each_integer_ptype!(ptype, |P| {
        Scalar::primitive::<P>(bits as P, nullability)
    })))
}

fn lane_value_bits<T>(
    array: ArrayView<'_, Delta>,
    blk: usize,
    within: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<T>>
where
    T: NativePType + FastLanes + BitPacking + WrappingAdd + WrappingSub + AsPrimitive<u64>,
{
    let strip_len = array.strip_len();
    let rows_per_strip = T::T;
    let strips_per_block = array.strips_per_block();
    let order = array.order();
    let (lane, target_row) = if order == 1 && strips_per_block == 1 {
        fastlanes::delta_lane_row::<T>(fastlanes::untranspose(within))
    } else {
        (within / strip_len, within % strip_len)
    };
    let lanes = T::LANES;

    // Inspect deltas source before reading bases so unsupported encodings bail out cheaply.
    let deltas_arr = array.deltas();
    let plain_deltas = deltas_arr.as_opt::<Primitive>();
    let packed_deltas = if plain_deltas.is_none() {
        PackedDeltas::try_new(deltas_arr)
    } else {
        None
    };

    if let Some(plain) = plain_deltas {
        if !plain.buffer_handle().is_on_host() {
            return Ok(None);
        }
    } else if let Some(packed) = packed_deltas {
        if !packed.packed().packed().is_on_host() {
            return Ok(None);
        }
    } else {
        return Ok(None);
    }

    let b0 = base_bits::<T>(array.bases(), blk * order as usize * lanes + lane, ctx)?;
    let (mut val, mut slope) = if order == 1 {
        (b0, T::zero())
    } else {
        let b1 = base_bits::<T>(array.bases(), blk * 2 * lanes + lanes + lane, ctx)?;
        let s = b1.wrapping_sub(&b0);
        (b0.wrapping_sub(&s), s)
    };

    let target_strip = target_row / rows_per_strip;

    if let Some(plain) = plain_deltas {
        let Some(values) = host_values::<T>(plain) else {
            return Ok(None);
        };
        for s in 0..=target_strip {
            let strip_idx = blk * strips_per_block + s;
            let Some(strip) = values.get(strip_idx * STRIP_SIZE..(strip_idx + 1) * STRIP_SIZE)
            else {
                return Ok(None);
            };
            let end_r = if s == target_strip {
                target_row % rows_per_strip
            } else {
                rows_per_strip - 1
            };
            for r_local in 0..=end_r {
                let d = strip[delta_index::<T>(lane, r_local)];
                step_state::<T>(order, d, &mut val, &mut slope);
            }
        }
        return Ok(Some(val));
    }

    let packed = packed_deltas.ok_or_else(|| vortex_err!("unreachable"))?;
    let bp = packed.packed();
    let zigzag = packed.is_zigzag();
    let first_strip = packed.first_strip();

    for s in 0..=target_strip {
        let bp_strip = first_strip + blk * strips_per_block + s;
        let Some((block, width)) = host_packed_strip::<T>(bp, bp_strip) else {
            return Ok(None);
        };
        let end_r = if s == target_strip {
            target_row % rows_per_strip
        } else {
            rows_per_strip - 1
        };
        for r_local in 0..=end_r {
            let pos = delta_index::<T>(lane, r_local);
            let mut raw = match lookup_host_patch::<T>(bp, bp_strip, pos) {
                PatchLookup::Found(v) => v,
                PatchLookup::NotPatched => {
                    // SAFETY: `host_packed_strip` verified `block` holds 1,024 values at `width` bits.
                    unsafe { BitPacking::unchecked_unpack_single(width, block, pos) }
                }
                PatchLookup::Unavailable => return Ok(None),
            };
            if zigzag {
                raw = unzigzag(raw);
            }
            step_state::<T>(order, raw, &mut val, &mut slope);
        }
    }

    Ok(Some(val))
}

#[inline]
fn step_state<T: WrappingAdd>(order: u32, delta: T, val: &mut T, slope: &mut T) {
    if order == 1 {
        *val = val.wrapping_add(&delta);
    } else {
        *slope = slope.wrapping_add(&delta);
        *val = val.wrapping_add(slope);
    }
}

fn base_bits<T: NativePType>(
    bases: &vortex_array::ArrayRef,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<T> {
    if let Some(plain) = bases.as_opt::<Primitive>()
        && let Some(values) = host_values::<T>(plain)
        && let Some(&v) = values.get(index)
    {
        return Ok(v);
    }
    let scalar = bases.execute_scalar(index, ctx)?;
    let bits: u64 = match_each_integer_ptype!(scalar.dtype().as_ptype(), |P| {
        AsPrimitive::<u64>::as_(
            scalar
                .as_primitive()
                .typed_value::<P>()
                .ok_or_else(|| vortex_err!("Delta base at {index} is null"))?,
        )
    });
    // Reinterpret the low bits into `T`.
    Ok(match_each_unsigned_integer_ptype!(T::PTYPE, |U| {
        #[allow(clippy::cast_possible_truncation)]
        let u = bits as U;
        // SAFETY: `U` is `T` in this match arm.
        unsafe { std::mem::transmute_copy::<U, T>(&u) }
    }))
}

fn host_values<'a, T: NativePType>(array: ArrayView<'a, Primitive>) -> Option<&'a [T]> {
    if !array.buffer_handle().is_on_host() {
        return None;
    }
    let bytes = array.buffer_handle().as_host();
    if bytes.len() < array.len() * size_of::<T>() {
        return None;
    }
    let ptr = bytes.as_ptr();
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    // SAFETY: checked alignment and length above.
    Some(unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), array.len()) })
}

fn host_packed_strip<'a, T: NativePType + BitPacking>(
    bp: ArrayView<'a, BitPacked>,
    strip: usize,
) -> Option<(&'a [T], usize)> {
    if !bp.packed().is_on_host() {
        return None;
    }
    let bytes = bp.packed().as_host();
    if !(bytes.as_ptr() as usize).is_multiple_of(align_of::<T>()) {
        return None;
    }
    let words_of = |width: usize| STRIP_SIZE * width / (8 * size_of::<T>());
    let all = bp.data().packed_slice::<T>();
    match bp.bit_widths() {
        BitWidthsView::Global(width) => {
            let width = usize::from(width);
            let words = words_of(width);
            Some((all.get(strip * words..(strip + 1) * words)?, width))
        }
        BitWidthsView::Blocked(offsets) => {
            let offsets = offsets.as_opt::<Primitive>()?;
            if !offsets.buffer_handle().is_on_host() {
                return None;
            }
            let (base, start, end): (u64, u64, u64) =
                match_each_unsigned_integer_ptype!(offsets.ptype(), |I| {
                    let s = offsets.as_slice::<I>();
                    (
                        AsPrimitive::<u64>::as_(*s.first()?),
                        AsPrimitive::<u64>::as_(*s.get(strip)?),
                        AsPrimitive::<u64>::as_(*s.get(strip + 1)?),
                    )
                });
            let start = usize::try_from(start.checked_sub(base)?).ok()?;
            let end = usize::try_from(end.checked_sub(base)?).ok()?;
            let width = (end - start) / 128;
            let block = all.get(start / size_of::<T>()..end / size_of::<T>())?;
            (block.len() == words_of(width)).then_some((block, width))
        }
    }
}

enum PatchLookup<T> {
    Found(T),
    NotPatched,
    Unavailable,
}

fn lookup_host_patch<T: NativePType>(
    bp: ArrayView<'_, BitPacked>,
    bp_strip: usize,
    pos_in_strip: usize,
) -> PatchLookup<T> {
    let Some(patches) = bp.patches() else {
        return PatchLookup::NotPatched;
    };
    let Some(indices_prim) = patches.indices().as_opt::<Primitive>() else {
        return PatchLookup::Unavailable;
    };
    let Some(values_prim) = patches.values().as_opt::<Primitive>() else {
        return PatchLookup::Unavailable;
    };
    if !indices_prim.buffer_handle().is_on_host() {
        return PatchLookup::Unavailable;
    }
    let Some(values) = host_values::<T>(values_prim) else {
        return PatchLookup::Unavailable;
    };
    let shift = usize::from(bp.offset());
    let target_bp_pos = bp_strip * STRIP_SIZE + pos_in_strip;
    let Some(target_idx) = target_bp_pos
        .checked_sub(shift)
        .and_then(|v| v.checked_add(patches.offset()))
    else {
        return PatchLookup::NotPatched;
    };

    let found = match_each_unsigned_integer_ptype!(indices_prim.ptype(), |P| {
        let slice = indices_prim.as_slice::<P>();
        slice
            .binary_search_by_key(&target_idx, |&i| AsPrimitive::<usize>::as_(i))
            .ok()
    });
    match found {
        Some(idx) => PatchLookup::Found(values[idx]),
        None => PatchLookup::NotPatched,
    }
}
