// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`StridedXor`] array definition and VTable implementation.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::IntoArray;
use vortex_array::ProbeState;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::Bool;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::require_child;
use vortex_array::scalar::Scalar;
use vortex_array::smallvec::smallvec;
use vortex_array::validity::Validity;
use vortex_array::vtable::OperationsVTable;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::delta::codec::block_len_opt;

pub mod codec;
mod plugin;
mod slice;
#[cfg(test)]
mod tests;

pub use codec::strided_xor_decode;
pub use codec::strided_xor_encode;

/// A [`StridedXor`]-encoded Vortex array.
pub type StridedXorArray = Array<StridedXor>;

/// Serialized metadata for `vortex.strided_xor`.
#[derive(Clone, prost::Message)]
pub struct StridedXorMetadata {
    /// Distance in bits between vertically adjacent values (`>= 1`).
    #[prost(uint64, tag = "1")]
    pub stride: u64,
    /// Optional periodic reset interval in rows of width `stride` (`0` = no periodic reset).
    #[prost(uint32, tag = "2")]
    pub reset_rows: u32,
    /// Logical start offset within `xors`.
    #[prost(uint64, tag = "3")]
    pub offset: u64,
    /// Physical length of the `xors` child array.
    #[prost(uint64, tag = "4")]
    pub xors_len: u64,
    /// Whether a validity child follows `xors`.
    #[prost(bool, tag = "5")]
    pub has_validity: bool,
}

/// Physical child slots of a [`StridedXorArray`].
#[array_slots(StridedXor)]
pub struct StridedXorSlots {
    /// Non-nullable boolean XOR residuals of length `>= offset + len`.
    #[slot(0)]
    pub xors: ArrayRef,
    /// Optional validity bitmap of length `len`.
    #[slot(1)]
    pub validity_child: Option<ArrayRef>,
}

/// Typed metadata held in memory by a [`StridedXorArray`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedXorData {
    /// Distance in bits between vertically adjacent values (`>= 1`).
    pub(crate) stride: usize,
    /// Periodic reset interval in rows of width `stride` (`0` = no periodic reset).
    pub(crate) reset_rows: u32,
    /// Logical start offset within `xors`.
    pub(crate) offset: usize,
}

impl Display for StridedXorData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stride: {}, reset_rows: {}, offset: {}",
            self.stride, self.reset_rows, self.offset
        )
    }
}

impl ArrayHash for StridedXorData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.stride.hash(state);
        self.reset_rows.hash(state);
        self.offset.hash(state);
    }
}

impl ArrayEq for StridedXorData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.stride == other.stride
            && self.reset_rows == other.reset_rows
            && self.offset == other.offset
    }
}

/// Extension methods for [`StridedXorArray`] views and owned handles.
pub trait StridedXorArrayExt: TypedArrayRef<StridedXor> {
    /// Returns the bit stride (`>= 1`).
    fn stride(&self) -> usize {
        self.stride
    }

    /// Returns the periodic reset interval in rows (`0` means no periodic reset).
    fn reset_rows(&self) -> u32 {
        self.reset_rows
    }

    /// Returns the logical start offset within the `xors` child.
    fn offset(&self) -> usize {
        self.offset
    }
}

impl<T: TypedArrayRef<StridedXor>> StridedXorArrayExt for T {}

/// VTable marker for `vortex.strided_xor`.
#[derive(Clone, Debug)]
pub struct StridedXor;

impl StridedXor {
    /// Constructs a new [`StridedXorArray`] from its parts.
    ///
    /// # Errors
    ///
    /// Returns an error if `xors` is not a non-nullable boolean array, if `stride == 0`,
    /// if `offset + len > xors.len()`, or if `validity` does not match `len`.
    pub fn try_new(
        xors: ArrayRef,
        stride: usize,
        reset_rows: u32,
        offset: usize,
        len: usize,
        validity: Validity,
    ) -> VortexResult<StridedXorArray> {
        let dtype = DType::Bool(validity.nullability());
        let validity_child = validity_to_child(&validity, len);
        validate_parts(
            &xors,
            validity_child.as_ref(),
            stride,
            reset_rows,
            offset,
            &dtype,
            len,
        )?;
        let slots = smallvec![Some(xors), validity_child];
        let data = StridedXorData {
            stride,
            reset_rows,
            offset,
        };
        Array::try_from_parts(ArrayParts::new(StridedXor, dtype, len, data, slots))
    }
}

pub(crate) fn validate_parts(
    xors: &ArrayRef,
    validity_child: Option<&ArrayRef>,
    stride: usize,
    reset_rows: u32,
    offset: usize,
    dtype: &DType,
    len: usize,
) -> VortexResult<()> {
    vortex_ensure!(stride >= 1, "StridedXor stride must be >= 1");
    block_len_opt(stride, reset_rows)?;
    vortex_ensure!(
        matches!(dtype, DType::Bool(_)),
        "StridedXor dtype must be Bool, got {dtype}"
    );
    vortex_ensure!(
        xors.dtype() == &DType::Bool(Nullability::NonNullable),
        "StridedXor xors child must be non-nullable Bool, got {}",
        xors.dtype()
    );
    let end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_err!("StridedXor offset + len overflow"))?;
    vortex_ensure!(
        end <= xors.len(),
        "StridedXor offset + len ({end}) exceeds xors length ({})",
        xors.len()
    );
    if let Some(validity) = validity_child {
        vortex_ensure!(
            dtype.is_nullable(),
            "StridedXor validity child requires a nullable dtype, got {dtype}"
        );
        vortex_ensure!(
            validity.dtype() == &DType::Bool(Nullability::NonNullable),
            "StridedXor validity child must be non-nullable Bool, got {}",
            validity.dtype()
        );
        vortex_ensure!(
            validity.len() == len,
            "StridedXor validity length ({}) must match array length ({len})",
            validity.len()
        );
    }
    Ok(())
}

impl VTable for StridedXor {
    type TypedArrayData = StridedXorData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.strided_xor");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let slots_view = StridedXorSlotsView::from_slots(slots);
        validate_parts(
            slots_view.xors,
            slots_view.validity_child,
            data.stride,
            data.reset_rows,
            data.offset,
            dtype,
            len,
        )
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("StridedXorArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_array::vtable::with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        StridedXorSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(array, array.xors(), StridedXorSlots::XORS => Bool);

        let stride = array.stride();
        let reset_rows = array.reset_rows();
        let offset = array.offset();
        let len = array.len();
        let validity = child_to_validity(array.validity_child(), array.dtype().nullability());
        let xors = array.xors().as_::<Bool>().into_owned();

        let decoded = strided_xor_decode(&xors, stride, reset_rows, offset, len, validity)?;
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

impl ValidityVTable<StridedXor> for StridedXor {
    fn validity(array: ArrayView<'_, StridedXor>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<StridedXor> for StridedXor {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, StridedXor>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if let Some(mut validity) = state.slot(StridedXorSlots::VALIDITY_CHILD)? {
            let is_valid = validity
                .execute_scalar(index, ctx)?
                .as_bool()
                .value()
                .unwrap_or(false);
            if !is_valid {
                return Ok(Scalar::null(array.dtype().clone()));
            }
        }

        let stride = array.stride();
        let reset_rows = array.reset_rows();
        let offset = array.offset();
        let nullability = array.dtype().nullability();
        let block_len = block_len_opt(stride, reset_rows)?;

        let pos = offset + index;
        let block_start = match block_len {
            Some(block) => (pos / block) * block,
            None => 0,
        };

        let mut xors = state
            .slot(StridedXorSlots::XORS)?
            .ok_or_else(|| vortex_err!("StridedXor xors slot is missing"))?;

        let mut cursor = pos;
        let mut parity = false;
        loop {
            let bit = xors
                .execute_scalar(cursor, ctx)?
                .as_bool()
                .value()
                .vortex_expect("StridedXor xors must be non-null");
            parity ^= bit;
            if cursor < block_start + stride {
                break;
            }
            cursor -= stride;
        }
        Ok(Scalar::bool(parity, nullability))
    }

    fn scalar_at(
        array: ArrayView<'_, StridedXor>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}
