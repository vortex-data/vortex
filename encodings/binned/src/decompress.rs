// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::match_each_integer_ptype;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;
use crate::block::Block;
use crate::block::Decoder;

/// Matches `$ptype`, binding `$T` to its native type and `$convert` to a closure that maps a
/// decoded order-preserving `u64` back to a `$T`.
macro_rules! match_each_ordered_ptype {
    ($ptype:expr, $data:expr, | $T:ident, $convert:ident | $body:block) => {{
        let tz = $data.tz();
        match $ptype {
            PType::F64 => {
                type $T = f64;
                let width_mask = u64::MAX >> tz;
                let top_bit = 1u64 << (63 - tz);
                let $convert = move |q: u64| {
                    if tz == 0 {
                        binned::ordered_to_f64_tz0(q)
                    } else {
                        binned::ordered_quant_to_f64(q, tz, width_mask, top_bit)
                    }
                };
                $body
            }
            PType::F32 => {
                type $T = f32;
                let width_mask = u32::MAX >> tz;
                let top_bit = 1u32 << (31 - tz);
                let $convert =
                    move |q: u64| binned::ordered_quant_to_f32(q, tz, width_mask, top_bit);
                $body
            }
            PType::F16 => {
                type $T = f16;
                let width_mask = u16::MAX >> tz;
                let top_bit = 1u16 << (15 - tz);
                let $convert = move |q: u64| {
                    f16::from_bits(binned::ordered_quant_to_f16_bits(
                        q, tz, width_mask, top_bit,
                    ))
                };
                $body
            }
            ptype => match_each_integer_ptype!(ptype, |$T| {
                // Learned signed bins are ordered by flipping the sign bit.
                let flip = if !$data.is_pow2_table() && ptype.is_signed_int() {
                    1u64 << ($T::BITS - 1)
                } else {
                    0
                };
                let $convert = move |q: u64| (q ^ flip) as $T;
                $body
            }),
        }
    }};
}

/// Decodes a [`crate::BinnedArray`] into a canonical [`PrimitiveArray`].
pub(crate) fn decode_binned(
    array: ArrayView<'_, Binned>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    if array.is_empty() {
        return Ok(Canonical::empty(array.dtype()).into_primitive());
    }
    let data = array.data();
    match array.dtype().as_ptype() {
        PType::F64 => decode_direct(array, ctx, |block, dst| block.unpack_f64(dst)),
        PType::U64 => decode_direct(array, ctx, |block, dst| block.unpack(dst)),
        PType::I64 if !data.is_pow2_table() => {
            decode_direct(array, ctx, |block, dst| block.unpack_i64(dst))
        }
        ptype => match_each_ordered_ptype!(ptype, data, |T, convert| {
            let mut scratch = Vec::new();
            decode_blocks(array, ctx, |block, skip, dst: &mut [T]| {
                scratch.resize(block.len(), 0);
                block.unpack(&mut scratch);
                for (value, &q) in dst.iter_mut().zip(&scratch[skip..]) {
                    *value = convert(q);
                }
            })
        }),
    }
}

/// Unpack complete blocks into the final buffer. Only sliced edges need scratch space.
fn decode_direct<T: NativePType>(
    array: ArrayView<'_, Binned>,
    ctx: &mut ExecutionCtx,
    unpack: impl Fn(&Block<'_>, &mut [T]),
) -> VortexResult<PrimitiveArray> {
    let mut scratch = Vec::new();
    decode_blocks(array, ctx, |block, skip, dst| {
        if dst.len() == block.len() {
            unpack(block, dst);
        } else {
            scratch.resize(block.len(), T::default());
            unpack(block, &mut scratch);
            dst.copy_from_slice(&scratch[skip..skip + dst.len()]);
        }
    })
}

/// Both ID sources feed the same validated block into the typed output.
fn decode_blocks<T: NativePType>(
    array: ArrayView<'_, Binned>,
    ctx: &mut ExecutionCtx,
    mut unpack: impl FnMut(&Block<'_>, usize, &mut [T]),
) -> VortexResult<PrimitiveArray> {
    let data = array.data();
    let decoder = Decoder::new(array, ctx)?;
    let mut out = BufferMut::<T>::zeroed_in(array.len(), ctx.allocator().clone());
    let ids = array.bin_ids().optimize_ctx(ctx)?;
    let mut visit = |b: usize, start: usize, syms: &[u8]| -> VortexResult<()> {
        let block = decoder.block(b, syms)?;
        let skip = data.offset().saturating_sub(start);
        let first = start.saturating_sub(data.offset());
        let count = (syms.len() - skip).min(array.len() - first);
        unpack(&block, skip, &mut out.as_mut_slice()[first..first + count]);
        Ok(())
    };
    if let Some(pivco) = data.aligned_pivco(&ids) {
        pivco
            .data()
            .try_for_each_selected_block(ids.len(), |_, _, _| true, visit)?;
    } else {
        let ids = ids.execute::<PrimitiveArray>(ctx)?;
        for (b, syms) in ids.as_slice::<u8>().chunks(data.block_size()).enumerate() {
            visit(b, b * data.block_size(), syms)?;
        }
    }
    Ok(PrimitiveArray::new(out.freeze(), Binned::validity(array)?))
}

pub(crate) fn ordered_to_primitive(
    ordered: Vec<u64>,
    ptype: PType,
    data: &BinnedData,
    validity: Validity,
) -> PrimitiveArray {
    if ptype == PType::U64 {
        return PrimitiveArray::new(Buffer::from(ordered), validity);
    }
    match_each_ordered_ptype!(ptype, data, |T, convert| {
        let values: Buffer<T> = ordered.into_iter().map(convert).collect();
        PrimitiveArray::new(values, validity)
    })
}

/// Convert a single ordered value with the same rules as bulk decode.
pub(crate) fn ordered_to_scalar(array: ArrayView<'_, Binned>, q: u64) -> Scalar {
    let dtype = array.dtype();
    match_each_ordered_ptype!(dtype.as_ptype(), array.data(), |_T, convert| {
        Scalar::primitive(convert(q), dtype.nullability())
    })
}
