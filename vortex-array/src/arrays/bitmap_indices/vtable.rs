// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_buffer::BitBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use super::array::BitmapIndices;
use super::array::BitmapIndicesArrayExt;
use super::array::BitmapIndicesArraySlotsExt;
use super::array::BitmapIndicesData;
use super::array::BitmapIndicesSlots;
use super::array::extract_positions;
use super::array::position_value_u64;
use super::array::validate_shape;
use crate::Array;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::IntoArray;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::array::VTable;
use crate::array::ValidityVTable;
use crate::array::with_empty_buffers;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::slice::SliceKernel;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::match_each_unsigned_integer_ptype;
use crate::optimizer::ArrayOptimizer;
use crate::require_child;
use crate::scalar::Scalar;
use crate::validity::Validity;

/// Cached bitmap kept by one repeated probe over a [`BitmapIndices`](super::BitmapIndices) array.
#[derive(Default)]
pub struct BitmapIndicesProbeState {
    bits: Option<BitBuffer>,
}

impl VTable for BitmapIndices {
    type TypedArrayData = BitmapIndicesData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.bitmap_indices");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), BitmapIndicesSlots::COUNT);
        let bitmap = slots[BitmapIndicesSlots::BITMAP]
            .as_ref()
            .ok_or_else(|| vortex_err!("BitmapIndices bitmap slot must be present"))?;
        vortex_ensure_eq!(bitmap.dtype(), &DType::Bool(Nullability::NonNullable));
        validate_shape(dtype, len, bitmap.len(), data.start_pos, data.modulus)?;
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("Invalid BitmapIndices buffer index {idx}")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        BitmapIndicesSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(array, array.bitmap(), BitmapIndicesSlots::BITMAP => Bool);
        let bits = array.bitmap().as_::<Bool>().to_bit_buffer();
        let len = array.len();
        let start_pos = array.start_pos();
        let modulus = array.modulus();
        let ptype = array.dtype().as_ptype();
        let prim = match_each_unsigned_integer_ptype!(ptype, |T| {
            let buf = extract_positions::<T>(&bits, len, start_pos, modulus)?;
            PrimitiveArray::new(buf, Validity::NonNullable)
        });
        Ok(ExecutionResult::done(prim.into_array()))
    }
}

impl ValidityVTable<BitmapIndices> for BitmapIndices {
    fn validity(_array: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(Validity::NonNullable)
    }
}

impl OperationsVTable<BitmapIndices> for BitmapIndices {
    type ProbeState = BitmapIndicesProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let len = array.len();
        let start_pos = array.start_pos();
        let modulus = array.modulus();
        let ptype = array.dtype().as_ptype();
        vortex_ensure!(index < len, "BitmapIndices index {index} out of bounds");

        let (mut retained, mut children) = state.split();
        let bitmap_arr = children
            .slot(BitmapIndicesSlots::BITMAP)?
            .vortex_expect("required bitmap slot")
            .array()
            .clone();

        let bit = if let Some(retained) = retained.as_mut() {
            if retained.bits.is_none() {
                let decoded = bitmap_arr.execute::<BoolArray>(ctx)?;
                let bits = decoded.to_bit_buffer();
                vortex_ensure_eq!(
                    bits.true_count(),
                    len,
                    "BitmapIndices bitmap true count does not match declared length"
                );
                retained.bits = Some(bits);
            }
            let bits = retained
                .bits
                .as_ref()
                .vortex_expect("bitmap was just prepared");
            bits.select(index)
                .ok_or_else(|| vortex_err!("BitmapIndices index {index} out of bounds"))?
        } else {
            let decoded = bitmap_arr.execute::<BoolArray>(ctx)?;
            let bits = decoded.to_bit_buffer();
            vortex_ensure_eq!(
                bits.true_count(),
                len,
                "BitmapIndices bitmap true count does not match declared length"
            );
            bits.select(index)
                .ok_or_else(|| vortex_err!("BitmapIndices index {index} out of bounds"))?
        };

        let val = position_value_u64(start_pos, modulus, bit);
        scalar_for_ptype(ptype, val)
    }

    fn scalar_at(
        array: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl SliceKernel for BitmapIndices {
    fn slice(
        array: ArrayView<'_, Self>,
        range: Range<usize>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if range.is_empty() {
            let empty_bool = BoolArray::new(BitBuffer::empty(), Validity::NonNullable).into_array();
            return Ok(Some(
                BitmapIndices::try_new(
                    empty_bool,
                    array.dtype().clone(),
                    0,
                    array.start_pos(),
                    array.modulus(),
                )?
                .into_array(),
            ));
        }

        let bool_arr = array.bitmap().clone().execute::<BoolArray>(ctx)?;
        let bits = bool_arr.to_bit_buffer();
        vortex_ensure_eq!(
            bits.true_count(),
            array.len(),
            "BitmapIndices bitmap true count does not match declared length"
        );
        let first_bit = bits
            .select(range.start)
            .ok_or_else(|| vortex_err!("BitmapIndices slice start out of bounds"))?;
        let last_bit = bits
            .select(range.end - 1)
            .ok_or_else(|| vortex_err!("BitmapIndices slice end out of bounds"))?;

        let sliced_bitmap = array
            .bitmap()
            .slice(first_bit..last_bit + 1)?
            .optimize_ctx(ctx)?;
        let new_start = array
            .start_pos()
            .checked_add(first_bit as u64)
            .ok_or_else(|| vortex_err!("BitmapIndices sliced start_pos overflows u64"))?;
        Ok(Some(
            BitmapIndices::try_new(
                sliced_bitmap,
                array.dtype().clone(),
                range.len(),
                new_start,
                array.modulus(),
            )?
            .into_array(),
        ))
    }
}

fn scalar_for_ptype(ptype: PType, value: u64) -> VortexResult<Scalar> {
    match ptype {
        PType::U8 => Ok(Scalar::from(u8::try_from(value)?)),
        PType::U16 => Ok(Scalar::from(u16::try_from(value)?)),
        PType::U32 => Ok(Scalar::from(u32::try_from(value)?)),
        PType::U64 => Ok(Scalar::from(value)),
        other => vortex_bail!("Unsupported BitmapIndices ptype {other}"),
    }
}
