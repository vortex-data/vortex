// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![expect(clippy::cast_possible_truncation)]

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::ValidityVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::block::Decoder;
use crate::decompress::ordered_quant_to_f16;

impl OperationsVTable<Binned> for Binned {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let len = array.len();
        vortex_ensure!(index < len, "Binned index {index} out of bounds for {len}");
        let dtype = array.dtype();
        let validity = Binned::validity(array)?;
        if !validity.execute_is_valid(index, ctx)? {
            return Ok(Scalar::null(dtype.clone()));
        }
        let data = array.data();
        let ptype = dtype.as_ptype();
        let nullability = dtype.nullability();

        if data.max_ebits() == 0 {
            let sym_scalar = array.bin_ids().execute_scalar(index, ctx)?;
            let sym = sym_scalar
                .as_primitive()
                .typed_value::<u8>()
                .ok_or_else(|| vortex_err!("Binned bin_ids scalar unexpectedly null"))?;
            let q = *data.lowers()[..data.bin_count()]
                .get(usize::from(sym))
                .ok_or_else(|| vortex_err!("Undefined bin ID {sym}"))?;
            return Ok(ordered_to_scalar(
                q,
                ptype,
                data.tz(),
                data.is_pow2_table(),
                nullability,
            ));
        }

        // Decode only the single block containing `offset + index`.
        let abs_pos = data.offset() + index;
        let target_block = abs_pos / data.block_size();
        let in_block_pos = abs_pos % data.block_size();

        let decoder = Decoder::new(data)?;
        let read = |ids: &[u8]| decoder.block(target_block, ids)?.value(in_block_pos);
        let q = if let Some(pb) = array.bin_ids().as_opt::<Pivco>() {
            pb.data().with_decoded_block(target_block, read)?
        } else {
            let start = target_block * data.block_size();
            let end = start.saturating_add(data.block_size()).min(len);
            let ids = array
                .bin_ids()
                .slice(start..end)?
                .execute::<PrimitiveArray>(ctx)?;
            read(ids.as_slice::<u8>())?
        };
        Ok(ordered_to_scalar(
            q,
            ptype,
            data.tz(),
            data.is_pow2_table(),
            nullability,
        ))
    }
}

fn ordered_to_scalar(
    q: u64,
    ptype: PType,
    tz: u8,
    pow2_table: bool,
    nullability: Nullability,
) -> Scalar {
    match ptype {
        PType::F64 => {
            let width_mask = u64::MAX >> tz;
            let top_bit = 1u64 << (63 - tz);
            let v = if tz == 0 {
                binned::ordered_to_f64_tz0(q)
            } else {
                binned::ordered_quant_to_f64(q, tz, width_mask, top_bit)
            };
            Scalar::primitive(v, nullability)
        }
        PType::F32 => {
            let width_mask = u32::MAX >> tz;
            let top_bit = 1u32 << (31 - tz);
            let v = binned::ordered_quant_to_f32(q, tz, width_mask, top_bit);
            Scalar::primitive(v, nullability)
        }
        PType::F16 => {
            let width_mask = u16::MAX >> tz;
            let top_bit = 1u16 << (15 - tz);
            let v = ordered_quant_to_f16(q, tz, width_mask, top_bit);
            Scalar::primitive(v, nullability)
        }
        PType::U8 => Scalar::primitive(q as u8, nullability),
        PType::U16 => Scalar::primitive(q as u16, nullability),
        PType::U32 => Scalar::primitive(q as u32, nullability),
        PType::U64 => Scalar::primitive(q, nullability),
        PType::I8 => {
            let v = if pow2_table {
                q as i8
            } else {
                ((q as u8) ^ 0x80) as i8
            };
            Scalar::primitive(v, nullability)
        }
        PType::I16 => {
            let v = if pow2_table {
                q as i16
            } else {
                ((q as u16) ^ 0x8000) as i16
            };
            Scalar::primitive(v, nullability)
        }
        PType::I32 => {
            let v = if pow2_table {
                q as i32
            } else {
                ((q as u32) ^ 0x8000_0000) as i32
            };
            Scalar::primitive(v, nullability)
        }
        PType::I64 => {
            let v = if pow2_table {
                q as i64
            } else {
                (q ^ (1u64 << 63)) as i64
            };
            Scalar::primitive(v, nullability)
        }
    }
}

#[cfg(test)]
mod tests;
