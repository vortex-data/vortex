// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ArrayParts;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::IntoArray;
use crate::array::Array;
use crate::array::ArrayId;
use crate::array::ArrayView;
use crate::array::EmptyArrayData;
use crate::array::OperationsVTable;
use crate::array::ProbeState;
use crate::array::VTable;
use crate::array::ValidityVTable;
use crate::array::with_empty_buffers;
use crate::arrays::Primitive;
use crate::arrays::PrimitiveArray;
use crate::arrays::piecewise_sequence::array::PiecewiseSequenceArraySlotsExt;
use crate::arrays::piecewise_sequence::array::PiecewiseSequenceSlots;
use crate::arrays::piecewise_sequence::check_index_arrays;
use crate::arrays::piecewise_sequence::materialize_ranges;
use crate::arrays::piecewise_sequence::probe;
use crate::arrays::piecewise_sequence::probe::PiecewiseProbeState;
use crate::arrays::primitive::PrimitiveArrayExt;
use crate::block::BlockSource;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::dtype::PType;
use crate::match_each_unsigned_integer_ptype;
use crate::require_child;
use crate::scalar::Scalar;
use crate::validity::Validity;

/// A [`PiecewiseSequence`]-encoded integer array.
pub type PiecewiseSequenceArray = Array<PiecewiseSequence>;

#[derive(Clone, Debug)]
pub struct PiecewiseSequence;

impl VTable for PiecewiseSequence {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.piecewise-sequence");
        *ID
    }

    fn validate(
        &self,
        _data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), PiecewiseSequenceSlots::NAMES.len());
        let starts = slots[PiecewiseSequenceSlots::STARTS]
            .as_ref()
            .ok_or_else(|| vortex_err!("PiecewiseSequenceArray starts slot must be present"))?;
        let lengths = slots[PiecewiseSequenceSlots::LENGTHS]
            .as_ref()
            .ok_or_else(|| vortex_err!("PiecewiseSequenceArray lengths slot must be present"))?;
        let multipliers = slots[PiecewiseSequenceSlots::MULTIPLIERS]
            .as_ref()
            .ok_or_else(|| {
                vortex_err!("PiecewiseSequenceArray multipliers slot must be present")
            })?;
        if dtype == &DType::from(PType::I64) {
            vortex_ensure_eq!(starts.dtype(), dtype);
            vortex_ensure_eq!(multipliers.dtype(), dtype);
            vortex_ensure_eq!(lengths.dtype(), &DType::from(PType::U64));
            vortex_ensure_eq!(starts.len(), lengths.len());
            vortex_ensure_eq!(starts.len(), multipliers.len());
            return validate_count(starts.len(), len);
        }
        vortex_ensure_eq!(dtype, &DType::from(PType::U64));
        check_index_arrays(starts, lengths, multipliers)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, _idx: usize) -> BufferHandle {
        vortex_panic!("PiecewiseSequenceArray has no buffers")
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
        PiecewiseSequenceSlots::NAMES[idx].to_string()
    }

    fn block_source(
        array: ArrayView<'_, Self>,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        Ok(super::block::is_repeated(array).then(|| super::block::repeated_source(array, Ok)))
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(
            array,
            array.starts(),
            PiecewiseSequenceSlots::STARTS => Primitive
        );
        let array = require_child!(
            array,
            array.lengths(),
            PiecewiseSequenceSlots::LENGTHS => Primitive
        );
        let array = require_child!(
            array,
            array.multipliers(),
            PiecewiseSequenceSlots::MULTIPLIERS => Primitive
        );

        let starts = array.starts().as_::<Primitive>();
        let lengths = array.lengths().as_::<Primitive>();
        let multipliers = array.multipliers().as_::<Primitive>();

        if starts.ptype() == PType::I64 {
            let starts = starts.as_slice::<i64>();
            let lengths = lengths.as_slice::<u64>();
            let steps = multipliers.as_slice::<i64>();
            let mut remaining = array.len();
            for &length in lengths {
                let length = usize::try_from(length)?;
                vortex_ensure!(length > 0 && length <= remaining, "Invalid piece length");
                remaining -= length;
            }
            vortex_ensure_eq!(remaining, 0, "Pieces shorter than declared length");
            let mut values = BufferMut::with_capacity(array.len());
            for ((&start, &length), &step) in starts.iter().zip(lengths).zip(steps) {
                values.extend((0..length).map(|j| signed_value(start, step, j)));
            }
            return Ok(ExecutionResult::done(
                PrimitiveArray::new(values.freeze(), Validity::NonNullable).into_array(),
            ));
        }

        let values = match_each_unsigned_integer_ptype!(starts.ptype(), |S| {
            match_each_unsigned_integer_ptype!(lengths.ptype(), |L| {
                match_each_unsigned_integer_ptype!(multipliers.ptype(), |M| {
                    materialize_ranges::<S, L, M>(starts, lengths, multipliers, array.len())?
                })
            })
        });
        Ok(ExecutionResult::done(
            PrimitiveArray::new(values.freeze(), Validity::NonNullable).into_array(),
        ))
    }
}

pub(super) fn validate_count(count: usize, len: usize) -> VortexResult<()> {
    vortex_ensure!(
        count <= len && (count != 0 || len == 0),
        "Invalid piece count"
    );
    Ok(())
}

pub(super) fn signed_value(start: i64, step: i64, offset: u64) -> i64 {
    start.wrapping_add(step.wrapping_mul(offset.cast_signed()))
}

impl OperationsVTable<PiecewiseSequence> for PiecewiseSequence {
    type ProbeState = PiecewiseProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, PiecewiseSequence>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        probe::scalar_at(state, index, ctx)
    }

    fn scalar_at(
        array: ArrayView<'_, PiecewiseSequence>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

impl ValidityVTable<PiecewiseSequence> for PiecewiseSequence {
    fn validity(_array: ArrayView<'_, PiecewiseSequence>) -> VortexResult<Validity> {
        Ok(Validity::NonNullable)
    }
}
