// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Decoder;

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
    Ok(ordered_to_typed_primitive(
        ordered, ptype, tz, pow2_table, validity,
    ))
}

/// Decodes the single row at `index` by unpacking only the block that holds it.
pub(crate) fn decode_scalar(
    array: ArrayView<'_, Binned>,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let data = array.data();
    vortex_ensure!(
        data.offset() == 0 || data.max_ebits() == 0,
        "Binned with non-Pivco bin_ids and non-zero offset is unsupported"
    );
    let block_size = data.block_size();
    let block = index / block_size;
    let start = block * block_size;
    let end = (start + block_size).min(array.len());
    let ids = array
        .bin_ids()
        .slice(start..end)?
        .execute::<PrimitiveArray>(ctx)?;
    let mut ordered = vec![0u64; end - start];
    Decoder::new(data)?
        .block(block, ids.as_slice::<u8>())?
        .unpack(&mut ordered);
    ordered_to_typed_primitive(
        vec![ordered[index - start]],
        array.dtype().as_ptype(),
        data.tz(),
        data.is_pow2_table(),
        array.dtype().nullability().into(),
    )
    .into_array()
    .execute_scalar(0, ctx)
}

pub(crate) fn ordered_to_typed_primitive(
    ordered: Vec<u64>,
    ptype: PType,
    tz: u8,
    pow2_table: bool,
    validity: Validity,
) -> PrimitiveArray {
    match ptype {
        PType::F64 => {
            let wm = u64::MAX >> tz;
            let tb = 1u64 << (63 - tz);
            let vals: Buffer<f64> = if tz == 0 {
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
            PrimitiveArray::new(vals, validity)
        }
        PType::F32 => {
            let wm = u32::MAX >> tz;
            let tb = 1u32 << (31 - tz);
            let vals: Buffer<f32> = ordered
                .into_iter()
                .map(|q| binned::ordered_quant_to_f32(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::F16 => {
            let wm = u16::MAX >> tz;
            let tb = 1u16 << (15 - tz);
            let vals: Buffer<f16> = ordered
                .into_iter()
                .map(|q| ordered_quant_to_f16(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::U8 => {
            let vals: Buffer<u8> = ordered.into_iter().map(|q| q as u8).collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::U16 => {
            let vals: Buffer<u16> = ordered.into_iter().map(|q| q as u16).collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::U32 => {
            let vals: Buffer<u32> = ordered.into_iter().map(|q| q as u32).collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::U64 => PrimitiveArray::new(Buffer::from(ordered), validity),
        PType::I8 => {
            let flip = if pow2_table { 0u8 } else { 0x80u8 };
            let vals: Buffer<i8> = ordered
                .into_iter()
                .map(|q| ((q as u8) ^ flip) as i8)
                .collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::I16 => {
            let flip = if pow2_table { 0u16 } else { 0x8000u16 };
            let vals: Buffer<i16> = ordered
                .into_iter()
                .map(|q| ((q as u16) ^ flip) as i16)
                .collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::I32 => {
            let flip = if pow2_table { 0u32 } else { 0x8000_0000u32 };
            let vals: Buffer<i32> = ordered
                .into_iter()
                .map(|q| ((q as u32) ^ flip) as i32)
                .collect();
            PrimitiveArray::new(vals, validity)
        }
        PType::I64 => {
            let flip = if pow2_table { 0u64 } else { 1u64 << 63 };
            let vals: Buffer<i64> = ordered.into_iter().map(|q| (q ^ flip) as i64).collect();
            PrimitiveArray::new(vals, validity)
        }
    }
}

#[inline]
pub(crate) fn ordered_quant_to_f16(q: u64, tz: u8, width_mask: u16, top_bit: u16) -> f16 {
    f16::from_bits(binned::ordered_quant_to_f16_bits(
        q, tz, width_mask, top_bit,
    ))
}
