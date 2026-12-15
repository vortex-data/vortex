// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Block;
use crate::block::Decoder;

/// Matches `$ptype`, binding `$T` to its native type and `$convert` to a closure that maps a
/// decoded order-preserving `u64` back to a `$T`.
macro_rules! match_each_ordered_ptype {
    ($ptype:expr, $tz:expr, $pow2_table:expr, | $T:ident, $convert:ident | $body:block) => {{
        let tz: u8 = $tz;
        let pow2_table: bool = $pow2_table;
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
                let $convert = move |q: u64| ordered_quant_to_f16(q, tz, width_mask, top_bit);
                $body
            }
            PType::U8 => {
                type $T = u8;
                let $convert = |q: u64| q as u8;
                $body
            }
            PType::U16 => {
                type $T = u16;
                let $convert = |q: u64| q as u16;
                $body
            }
            PType::U32 => {
                type $T = u32;
                let $convert = |q: u64| q as u32;
                $body
            }
            PType::U64 => {
                type $T = u64;
                let $convert = |q: u64| q;
                $body
            }
            PType::I8 => {
                type $T = i8;
                let flip = if pow2_table { 0 } else { 0x80u8 };
                let $convert = move |q: u64| ((q as u8) ^ flip) as i8;
                $body
            }
            PType::I16 => {
                type $T = i16;
                let flip = if pow2_table { 0 } else { 0x8000u16 };
                let $convert = move |q: u64| ((q as u16) ^ flip) as i16;
                $body
            }
            PType::I32 => {
                type $T = i32;
                let flip = if pow2_table { 0 } else { 0x8000_0000u32 };
                let $convert = move |q: u64| ((q as u32) ^ flip) as i32;
                $body
            }
            PType::I64 => {
                type $T = i64;
                let flip = if pow2_table { 0 } else { 1u64 << 63 };
                let $convert = move |q: u64| (q ^ flip) as i64;
                $body
            }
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
    let validity = Binned::validity(array)?;
    let decoder = Decoder::new(array.data())?;
    if let Some(pb) = array.bin_ids().as_opt::<Pivco>() {
        return decode_pivco(array, pb.data(), &decoder, validity, ctx);
    }
    decode_generic(array, &decoder, validity, ctx)
}

/// Streams the blocks of a [`Pivco`] bin ID child straight into the output.
fn decode_pivco(
    array: ArrayView<'_, Binned>,
    pivco: &vortex_pivco::PivcoData,
    decoder: &Decoder,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let data = array.data();
    let len = array.len();
    let offset = data.offset();

    // Visits each block with the rows of the output it covers, skipping sliced-off edges.
    macro_rules! decode_blocks {
        ($ty:ty, $unpack:expr) => {{
            let mut out = BufferMut::<$ty>::zeroed_in(len, ctx.allocator().clone());
            let mut unpack = $unpack;
            pivco.try_for_each_selected_block(
                len,
                |_, _, _| true,
                |b, start, syms| {
                    let block = decoder.block(b, syms)?;
                    let skip = offset.saturating_sub(start);
                    let first = start.saturating_sub(offset);
                    let count = (syms.len() - skip).min(len - first);
                    unpack(&block, skip, &mut out.as_mut_slice()[first..first + count]);
                    Ok(())
                },
            )?;
            Ok(PrimitiveArray::new(out.freeze(), validity))
        }};
    }
    // Native 64-bit types unpack complete blocks directly into the output.
    macro_rules! decode_direct {
        ($ty:ty, $method:ident) => {{
            let mut scratch = Vec::new();
            decode_blocks!($ty, |block: &Block<'_>, skip: usize, dst: &mut [$ty]| {
                if dst.len() == block.len() {
                    block.$method(dst);
                } else {
                    scratch.resize(block.len(), <$ty>::default());
                    block.$method(&mut scratch);
                    dst.copy_from_slice(&scratch[skip..skip + dst.len()]);
                }
            })
        }};
    }

    match array.dtype().as_ptype() {
        PType::F64 => decode_direct!(f64, unpack_f64),
        PType::U64 => decode_direct!(u64, unpack),
        PType::I64 if !data.is_pow2_table() => decode_direct!(i64, unpack_i64),
        ptype => match_each_ordered_ptype!(ptype, data.tz(), data.is_pow2_table(), |T, convert| {
            let mut scratch = Vec::new();
            decode_blocks!(T, |block: &Block<'_>, skip: usize, dst: &mut [T]| {
                scratch.resize(block.len(), 0);
                block.unpack(&mut scratch);
                for (value, &q) in dst.iter_mut().zip(&scratch[skip..]) {
                    *value = convert(q);
                }
            })
        }),
    }
}

fn decode_generic(
    array: ArrayView<'_, Binned>,
    decoder: &Decoder,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let data = array.data();
    let sym_prim = array.bin_ids().clone().execute::<PrimitiveArray>(ctx)?;
    let mut ordered = vec![0u64; array.len()];
    for (b, (syms, dst)) in sym_prim
        .as_slice::<u8>()
        .chunks(data.block_size())
        .zip(ordered.chunks_mut(data.block_size()))
        .enumerate()
    {
        decoder.block(b, syms)?.unpack(dst);
    }
    let ptype = array.dtype().as_ptype();
    if ptype == PType::U64 {
        return Ok(PrimitiveArray::new(Buffer::from(ordered), validity));
    }
    Ok(match_each_ordered_ptype!(
        ptype,
        data.tz(),
        data.is_pow2_table(),
        |T, convert| {
            let values: Buffer<T> = ordered.into_iter().map(convert).collect();
            PrimitiveArray::new(values, validity)
        }
    ))
}

/// Converts one decoded order-preserving `u64` to a scalar of `ptype`.
pub(crate) fn ordered_to_scalar(
    q: u64,
    ptype: PType,
    tz: u8,
    pow2_table: bool,
    nullability: Nullability,
) -> Scalar {
    match_each_ordered_ptype!(ptype, tz, pow2_table, |_T, convert| {
        Scalar::primitive(convert(q), nullability)
    })
}

#[inline]
pub(crate) fn ordered_quant_to_f16(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> f16 {
    f16::from_bits(binned::ordered_quant_to_f16_bits(
        q, tz, width_mask, top_bit,
    ))
}
