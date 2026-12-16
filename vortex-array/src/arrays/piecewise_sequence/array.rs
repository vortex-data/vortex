// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use smallvec::smallvec;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array::EmptyArrayData;
use crate::array::TypedArrayRef;
use crate::array_slots;
use crate::arrays::PiecewiseSequence;
use crate::dtype::PType;

#[array_slots(PiecewiseSequence)]
pub struct PiecewiseSequenceSlots {
    /// The first value of each piece.
    #[slot(0)]
    pub starts: ArrayRef,
    /// The length of each sequential piece.
    #[slot(1)]
    pub lengths: ArrayRef,
    /// The step between consecutive values in each piece.
    #[slot(2)]
    pub multipliers: ArrayRef,
}

/// Extension methods for [`Array`] values using the [`PiecewiseSequence`] encoding.
pub trait PiecewiseSequenceArrayExt: TypedArrayRef<PiecewiseSequence> {}
impl<T: TypedArrayRef<PiecewiseSequence>> PiecewiseSequenceArrayExt for T {}

impl Array<PiecewiseSequence> {
    /// Constructs a new `PiecewiseSequenceArray` from start, length, and multiplier arrays.
    ///
    /// This validates only structural invariants: all children must be non-nullable unsigned
    /// integer arrays with matching lengths, and the outer array length is the declared expanded
    /// index length. Individual ranges are checked when the index array is executed or consumed by
    /// a take implementation.
    pub fn try_new(
        starts: ArrayRef,
        lengths: ArrayRef,
        multipliers: ArrayRef,
        len: usize,
    ) -> VortexResult<Self> {
        Array::try_from_parts(ArrayParts::new(
            PiecewiseSequence,
            PType::U64.into(),
            len,
            EmptyArrayData,
            smallvec![Some(starts), Some(lengths), Some(multipliers)],
        ))
    }

    /// Constructs non-nullable i64 sequences with signed starts and steps and u64 lengths.
    ///
    /// Each piece expands to `start + j * step` modulo 2^64. Lengths must be positive and
    /// sum to `len`, which is checked on execution.
    pub fn try_new_i64(
        starts: ArrayRef,
        lengths: ArrayRef,
        multipliers: ArrayRef,
        len: usize,
    ) -> VortexResult<Self> {
        Array::try_from_parts(ArrayParts::new(
            PiecewiseSequence,
            PType::I64.into(),
            len,
            EmptyArrayData,
            smallvec![Some(starts), Some(lengths), Some(multipliers)],
        ))
    }

    /// Constructs a new `PiecewiseSequenceArray` without validation.
    ///
    /// # Safety
    ///
    /// The caller must guarantee the same structural invariants as [`Self::try_new`].
    pub unsafe fn new_unchecked(
        starts: ArrayRef,
        lengths: ArrayRef,
        multipliers: ArrayRef,
        len: usize,
    ) -> Self {
        unsafe {
            Array::from_parts_unchecked(ArrayParts::new(
                PiecewiseSequence,
                PType::U64.into(),
                len,
                EmptyArrayData,
                smallvec![Some(starts), Some(lengths), Some(multipliers)],
            ))
        }
    }
}
