// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Decoder;

fn empty_primitive(ptype: PType, validity: Validity) -> PrimitiveArray {
    match ptype {
        PType::F64 => PrimitiveArray::new(Buffer::<f64>::empty(), validity),
        PType::F32 => PrimitiveArray::new(Buffer::<f32>::empty(), validity),
        PType::F16 => PrimitiveArray::new(Buffer::<f16>::empty(), validity),
        PType::U8 => PrimitiveArray::new(Buffer::<u8>::empty(), validity),
        PType::U16 => PrimitiveArray::new(Buffer::<u16>::empty(), validity),
        PType::U32 => PrimitiveArray::new(Buffer::<u32>::empty(), validity),
        PType::U64 => PrimitiveArray::new(Buffer::<u64>::empty(), validity),
        PType::I8 => PrimitiveArray::new(Buffer::<i8>::empty(), validity),
        PType::I16 => PrimitiveArray::new(Buffer::<i16>::empty(), validity),
        PType::I32 => PrimitiveArray::new(Buffer::<i32>::empty(), validity),
        PType::I64 => PrimitiveArray::new(Buffer::<i64>::empty(), validity),
    }
}

/// Decodes a [`crate::BinnedArray`] into a canonical [`PrimitiveArray`].
pub(crate) fn decode_binned(
    array: ArrayView<'_, Binned>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let len = array.len();
    let ptype = array.dtype().as_ptype();
    let validity = Binned::validity(array)?;
    if len == 0 {
        return Ok(empty_primitive(ptype, validity));
    }

    let data = array.data();
    let decoder = Decoder::new(data)?;
    decode_generic(array, &decoder, validity, ctx)
}

fn decode_generic(
    array: ArrayView<'_, Binned>,
    decoder: &Decoder,
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<PrimitiveArray> {
    let data = array.data();
    let len = array.len();
    let ptype = array.dtype().as_ptype();
    let tz = data.tz();
    let pow2_table = data.is_pow2_table();
    // Generic fallback when `bin_ids` is any other `u8` Vortex array (requires offset == 0).
    vortex_ensure!(
        data.offset() == 0 || data.max_ebits() == 0,
        "Binned with non-Pivco bin_ids and non-zero offset is unsupported"
    );
    let sym_prim = array.bin_ids().clone().execute::<PrimitiveArray>(ctx)?;
    let syms_all = sym_prim.as_slice::<u8>();
    let block_size = data.block_size();

    let mut ordered = vec![0u64; len];
    for (b, (syms, dst)) in syms_all
        .chunks(block_size)
        .zip(ordered.chunks_mut(block_size))
        .enumerate()
    {
        decoder.block(b, syms)?.unpack(dst);
    }
    Ok(
        ordered_to_typed_primitive(ordered, ptype, tz, pow2_table, validity)?
            .as_::<Primitive>()
            .into_owned(),
    )
}

pub(crate) fn ordered_to_typed_primitive(
    ordered: Vec<u64>,
    ptype: PType,
    tz: u8,
    pow2_table: bool,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    Ok(match ptype {
        PType::F64 => {
            let wm = u64::MAX >> tz;
            let tb = 1u64 << (63 - tz);
            let vals: Vec<f64> = if tz == 0 {
                ordered
                    .into_iter()
                    .map(binned::ordered_to_f64_tz0)
                    .collect()
            } else {
                ordered
                    .into_iter()
                    .map(|q| binned::ordered_quant_to_f64(q, tz, wm, tb))
                    .collect()
            };
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::F32 => {
            let wm = u32::MAX >> tz;
            let tb = 1u32 << (31 - tz);
            let vals: Vec<f32> = ordered
                .into_iter()
                .map(|q| binned::ordered_quant_to_f32(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::F16 => {
            let wm = u16::MAX >> tz;
            let tb = 1u16 << (15 - tz);
            let vals: Vec<f16> = ordered
                .into_iter()
                .map(|q| ordered_quant_to_f16(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U8 => {
            let vals: Vec<u8> = ordered.into_iter().map(|q| q as u8).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U16 => {
            let vals: Vec<u16> = ordered.into_iter().map(|q| q as u16).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U32 => {
            let vals: Vec<u32> = ordered.into_iter().map(|q| q as u32).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U64 => PrimitiveArray::new(Buffer::from(ordered), validity).into_array(),
        PType::I8 => {
            let flip = if pow2_table { 0u8 } else { 0x80u8 };
            let vals: Vec<i8> = ordered
                .into_iter()
                .map(|q| ((q as u8) ^ flip) as i8)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I16 => {
            let flip = if pow2_table { 0u16 } else { 0x8000u16 };
            let vals: Vec<i16> = ordered
                .into_iter()
                .map(|q| ((q as u16) ^ flip) as i16)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I32 => {
            let flip = if pow2_table { 0u32 } else { 0x8000_0000u32 };
            let vals: Vec<i32> = ordered
                .into_iter()
                .map(|q| ((q as u32) ^ flip) as i32)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I64 => {
            let flip = if pow2_table { 0u64 } else { 1u64 << 63 };
            let vals: Vec<i64> = ordered.into_iter().map(|q| (q ^ flip) as i64).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
    })
}

#[inline]
pub(crate) fn ordered_quant_to_f16(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> f16 {
    f16::from_bits(binned::ordered_quant_to_f16_bits(
        q, tz, width_mask, top_bit,
    ))
}
