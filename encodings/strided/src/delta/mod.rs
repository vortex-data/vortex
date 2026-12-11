// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`StridedDelta`] array definition and VTable implementation.

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;

use num_traits::Zero;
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
use vortex_array::arrays::Primitive;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::match_each_integer_ptype;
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

pub mod codec;
mod plugin;
mod slice;
#[cfg(test)]
mod tests;

pub use codec::strided_delta_decode;
pub use codec::strided_delta_encode;

/// A [`StridedDelta`]-encoded Vortex array.
pub type StridedDeltaArray = Array<StridedDelta>;

/// Serialized metadata for `vortex.strided_delta`.
#[derive(Clone, prost::Message)]
pub struct StridedDeltaMetadata {
    /// Distance in elements between vertically adjacent values (`>= 1`).
    #[prost(uint64, tag = "1")]
    pub stride: u64,
    /// Optional periodic reset interval in rows of width `stride` (`0` = no periodic reset).
    #[prost(uint32, tag = "2")]
    pub reset_rows: u32,
    /// Logical start offset within `deltas`.
    #[prost(uint64, tag = "3")]
    pub offset: u64,
    /// Physical length of the `deltas` child array.
    #[prost(uint64, tag = "4")]
    pub deltas_len: u64,
    /// Whether a validity child follows `deltas`.
    #[prost(bool, tag = "5")]
    pub has_validity: bool,
}

/// Physical child slots of a [`StridedDeltaArray`].
#[array_slots(StridedDelta)]
pub struct StridedDeltaSlots {
    /// Non-nullable integer deltas of length `>= offset + len`.
    #[slot(0)]
    pub deltas: ArrayRef,
    /// Optional validity bitmap of length `len`.
    #[slot(1)]
    pub validity_child: Option<ArrayRef>,
}

/// Typed metadata held in memory by a [`StridedDeltaArray`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedDeltaData {
    /// Distance in elements between vertically adjacent values (`>= 1`).
    pub(crate) stride: usize,
    /// Periodic reset interval in rows of width `stride` (`0` = no periodic reset).
    pub(crate) reset_rows: u32,
    /// Logical start offset within `deltas`.
    pub(crate) offset: usize,
}

impl Display for StridedDeltaData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stride: {}, reset_rows: {}, offset: {}",
            self.stride, self.reset_rows, self.offset
        )
    }
}

impl ArrayHash for StridedDeltaData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.stride.hash(state);
        self.reset_rows.hash(state);
        self.offset.hash(state);
    }
}

impl ArrayEq for StridedDeltaData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.stride == other.stride
            && self.reset_rows == other.reset_rows
            && self.offset == other.offset
    }
}

/// Extension methods for [`StridedDeltaArray`] views and owned handles.
pub trait StridedDeltaArrayExt: TypedArrayRef<StridedDelta> {
    /// Returns the element stride (`>= 1`).
    fn stride(&self) -> usize {
        self.stride
    }

    /// Returns the periodic reset interval in rows (`0` means no periodic reset).
    fn reset_rows(&self) -> u32 {
        self.reset_rows
    }

    /// Returns the logical start offset within the `deltas` child.
    fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the integer primitive type of this array.
    fn ptype(&self) -> PType {
        PType::try_from(self.dtype()).vortex_expect("StridedDelta dtype must be int")
    }
}

impl<T: TypedArrayRef<StridedDelta>> StridedDeltaArrayExt for T {}

/// VTable marker for `vortex.strided_delta`.
#[derive(Clone, Debug)]
pub struct StridedDelta;

impl StridedDelta {
    /// Constructs a new [`StridedDeltaArray`] from its parts.
    ///
    /// # Errors
    ///
    /// Returns an error if `deltas` is not a non-nullable integer array, if `stride == 0`,
    /// if `offset + len > deltas.len()`, or if `validity` does not match `len`.
    pub fn try_new(
        deltas: ArrayRef,
        stride: usize,
        reset_rows: u32,
        offset: usize,
        len: usize,
        validity: Validity,
    ) -> VortexResult<StridedDeltaArray> {
        let ptype = PType::try_from(deltas.dtype())?;
        let dtype = DType::Primitive(ptype, validity.nullability());
        let validity_child = validity_to_child(&validity, len);
        validate_parts(
            &deltas,
            validity_child.as_ref(),
            stride,
            reset_rows,
            offset,
            &dtype,
            len,
        )?;
        let slots = smallvec![Some(deltas), validity_child];
        let data = StridedDeltaData {
            stride,
            reset_rows,
            offset,
        };
        Array::try_from_parts(ArrayParts::new(StridedDelta, dtype, len, data, slots))
    }
}

pub(crate) fn validate_parts(
    deltas: &ArrayRef,
    validity_child: Option<&ArrayRef>,
    stride: usize,
    reset_rows: u32,
    offset: usize,
    dtype: &DType,
    len: usize,
) -> VortexResult<()> {
    vortex_ensure!(stride >= 1, "StridedDelta stride must be >= 1");
    codec::block_len_opt(stride, reset_rows)?;
    vortex_ensure!(
        dtype.is_int(),
        "StridedDelta dtype must be an integer, got {dtype}"
    );
    vortex_ensure!(
        deltas.dtype() == &dtype.as_nonnullable(),
        "StridedDelta deltas dtype {} must match non-nullable {}",
        deltas.dtype(),
        dtype.as_nonnullable()
    );
    let end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_err!("StridedDelta offset + len overflow"))?;
    vortex_ensure!(
        end <= deltas.len(),
        "StridedDelta offset + len ({end}) exceeds deltas length ({})",
        deltas.len()
    );
    if let Some(validity) = validity_child {
        vortex_ensure!(
            dtype.is_nullable(),
            "StridedDelta validity child requires a nullable dtype, got {dtype}"
        );
        vortex_ensure!(
            validity.dtype() == &DType::Bool(vortex_array::dtype::Nullability::NonNullable),
            "StridedDelta validity child must be non-nullable Bool, got {}",
            validity.dtype()
        );
        vortex_ensure!(
            validity.len() == len,
            "StridedDelta validity length ({}) must match array length ({len})",
            validity.len()
        );
    }
    Ok(())
}

impl VTable for StridedDelta {
    type TypedArrayData = StridedDeltaData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.strided_delta");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let slots_view = StridedDeltaSlotsView::from_slots(slots);
        validate_parts(
            slots_view.deltas,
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
        vortex_panic!("StridedDeltaArray buffer index {idx} out of bounds")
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
        StridedDeltaSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, _ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(array, array.deltas(), StridedDeltaSlots::DELTAS => Primitive);

        let stride = array.stride();
        let reset_rows = array.reset_rows();
        let offset = array.offset();
        let len = array.len();
        let validity = child_to_validity(array.validity_child(), array.dtype().nullability());
        let deltas = array.deltas().as_::<Primitive>().into_owned();

        let decoded = strided_delta_decode(&deltas, stride, reset_rows, offset, len, validity)?;
        Ok(ExecutionResult::done(decoded.into_array()))
    }
}

impl ValidityVTable<StridedDelta> for StridedDelta {
    fn validity(array: ArrayView<'_, StridedDelta>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

impl OperationsVTable<StridedDelta> for StridedDelta {
    type ProbeState = ();

    fn probe_scalar(
        state: &mut ProbeState<'_, StridedDelta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if let Some(mut validity) = state.slot(StridedDeltaSlots::VALIDITY_CHILD)? {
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
        let ptype = array.ptype();
        let nullability = array.dtype().nullability();
        let block_len = codec::block_len_opt(stride, reset_rows)?;

        let pos = offset + index;
        let block_start = match block_len {
            Some(block) => (pos / block) * block,
            None => 0,
        };

        let mut deltas = state
            .slot(StridedDeltaSlots::DELTAS)?
            .ok_or_else(|| vortex_err!("StridedDelta deltas slot is missing"))?;

        // Walk backwards along the column `pos, pos - stride, ...` to the seed row of the block.
        let mut cursor = pos;
        Ok(match_each_integer_ptype!(ptype, |T| {
            let mut acc = T::zero();
            loop {
                let d = deltas
                    .execute_scalar(cursor, ctx)?
                    .as_primitive()
                    .typed_value::<T>()
                    .vortex_expect("StridedDelta deltas must be non-null");
                acc = acc.wrapping_add(d);
                if cursor < block_start + stride {
                    break;
                }
                cursor -= stride;
            }
            Scalar::primitive(acc, nullability)
        }))
    }

    fn scalar_at(
        array: ArrayView<'_, StridedDelta>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}
