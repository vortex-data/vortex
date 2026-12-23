// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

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
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::block::BlockSource;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::require_child;
use vortex_array::validity::Validity;
use vortex_array::vtable::VTable;
use vortex_array::vtable::validity_to_child;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::DeltaData;
use crate::STRIP_SIZE;
use crate::array::DeltaArraySlotsExt;
use crate::array::DeltaSlots;
use crate::array::DeltaSlotsView;
use crate::array::compress::delta_compress;
use crate::array::decompress::PackedDeltas;
use crate::array::decompress::delta_decompress;
use crate::array::decompress::delta_source;
use crate::array::lane_count;

mod operations;
mod plugin;
mod rules;
mod slice;
mod validity;

pub(crate) fn initialize(session: &VortexSession) {
    rules::register_parent_rules(session);
}

/// A [`Delta`]-encoded Vortex array (`vortex.delta`).
pub type DeltaArray = Array<Delta>;

/// Serialized metadata for `vortex.delta`.
///
/// The children are `[bases, deltas]`, followed by the validity child when `has_validity` is set.
/// A nullable array without a validity child is all valid.
///
/// Readers require at least that many children and ignore any that follow.
#[derive(Clone, prost::Message)]
pub struct DeltaMetadata {
    /// Physical length of `deltas`: `(offset + len).next_multiple_of(block_size)`.
    #[prost(uint64, tag = "1")]
    pub deltas_len: u64,
    /// Offset of the first logical value in the first block, strictly less than `block_size`.
    #[prost(uint32, tag = "2")]
    pub offset: u32,
    /// Whether the children include a validity child after `bases` and `deltas`.
    #[prost(bool, tag = "3")]
    pub has_validity: bool,
    /// Delta order: `1` or `2`.
    #[prost(uint32, tag = "4")]
    pub order: u32,
    /// Number of lanes per block (`T::LANES`: 16 for 64b, 32 for 32b, 64 for 16b, 128 for 8b).
    #[prost(uint32, tag = "5")]
    pub lanes: u32,
    /// Elements per lane per block; `lanes * strip_len` must be between 1 and 64 strips of 1,024 rows.
    #[prost(uint32, tag = "6")]
    pub strip_len: u32,
}

impl ArrayHash for DeltaData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.offset.hash(state);
        self.order.hash(state);
        self.lanes.hash(state);
        self.strip_len.hash(state);
    }
}

impl ArrayEq for DeltaData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.offset == other.offset
            && self.order == other.order
            && self.lanes == other.lanes
            && self.strip_len == other.strip_len
    }
}

#[derive(Clone, Debug)]
pub struct Delta;

impl VTable for Delta {
    type TypedArrayData = DeltaData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.delta");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let delta_slots = DeltaSlotsView::from_slots(slots);
        validate_parts(
            delta_slots.bases,
            delta_slots.deltas,
            delta_slots.validity_child,
            data,
            dtype,
            len,
        )
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("DeltaArray buffer index {idx} out of bounds")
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
        DeltaSlots::NAMES[idx].to_string()
    }

    fn block_source(
        array: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Box<dyn BlockSource>>> {
        delta_source(array, ctx)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let array = require_child!(array, array.bases(), DeltaSlots::BASES => Primitive);
        let fused = PackedDeltas::try_new(array.deltas()).is_some();
        let array = if fused {
            array
        } else {
            require_child!(array, array.deltas(), DeltaSlots::DELTAS => Primitive)
        };
        Ok(ExecutionResult::done(
            delta_decompress(&array, ctx)?.into_array(),
        ))
    }
}

impl Delta {
    /// Construct a [`DeltaArray`] from non-nullable integer children, logical validity, and layout
    /// parameters.
    #[expect(clippy::too_many_arguments)]
    pub fn try_new(
        bases: ArrayRef,
        deltas: ArrayRef,
        validity: Validity,
        offset: usize,
        len: usize,
        order: u32,
        lanes: u32,
        strip_len: u32,
    ) -> VortexResult<DeltaArray> {
        let dtype = bases.dtype().with_nullability(validity.nullability());
        let data = DeltaData::try_new(offset, order, lanes, strip_len)?;
        let slots = DeltaSlots {
            bases,
            deltas,
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(Delta, dtype, len, data, slots))
    }

    /// Compress a [`PrimitiveArray`] using `vortex.delta` with the given `order` (`1` or `2`) and
    /// `strips_per_block` (`1..=64`).
    pub fn try_from_primitive_array(
        array: &PrimitiveArray,
        order: u32,
        strips_per_block: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<DeltaArray> {
        let logical_len = array.len();
        let (bases, deltas) = delta_compress(array, order, strips_per_block, ctx)?;
        let lanes = lane_count(array.ptype());
        let block_size = strips_per_block
            .checked_mul(STRIP_SIZE)
            .ok_or_else(|| vortex_err!("Delta block_size overflowed usize"))?;
        let strip_len = block_size / lanes;
        Self::try_new(
            bases.into_array(),
            deltas.into_array(),
            array.validity()?,
            0,
            logical_len,
            order,
            u32::try_from(lanes)?,
            u32::try_from(strip_len)?,
        )
    }
}

fn validate_parts(
    bases: &ArrayRef,
    deltas: &ArrayRef,
    validity_child: Option<&ArrayRef>,
    data: &DeltaData,
    dtype: &DType,
    len: usize,
) -> VortexResult<()> {
    vortex_ensure!(
        !bases.dtype().is_nullable() && !deltas.dtype().is_nullable(),
        "DeltaArray: bases and deltas must be non-nullable"
    );
    vortex_ensure!(
        bases.dtype() == deltas.dtype(),
        "DeltaArray: bases and deltas must have the same dtype, got {} and {}",
        bases.dtype(),
        deltas.dtype()
    );
    vortex_ensure!(
        bases.dtype().is_int(),
        "DeltaArray: dtype must be an integer, got {}",
        bases.dtype()
    );
    let expected_dtype = bases.dtype().with_nullability(dtype.nullability());
    vortex_ensure_eq!(dtype, &expected_dtype, "DeltaArray dtype mismatch");

    if let Some(validity) = validity_child {
        vortex_ensure!(
            dtype.is_nullable(),
            "DeltaArray: validity requires a nullable dtype"
        );
        vortex_ensure_eq!(
            validity.dtype(),
            &Validity::DTYPE,
            "DeltaArray: validity must be non-nullable bool"
        );
        vortex_ensure_eq!(
            validity.len(),
            len,
            "DeltaArray: validity length must equal logical length"
        );
    }

    let expected_lanes = lane_count(bases.dtype().as_ptype());
    vortex_ensure_eq!(
        data.lanes(),
        expected_lanes,
        "DeltaArray lanes ({}) must equal T::LANES ({expected_lanes}) for {}",
        data.lanes(),
        bases.dtype()
    );

    let block_size = data.block_size();
    let offset = data.offset();
    vortex_ensure!(
        offset < block_size,
        "DeltaArray offset ({offset}) must be less than block_size ({block_size})"
    );
    vortex_ensure!(
        offset <= deltas.len() && len <= deltas.len() - offset,
        "offset + len ({offset} + {len}) exceeds deltas length ({})",
        deltas.len()
    );
    vortex_ensure!(
        deltas.len().is_multiple_of(block_size),
        "deltas length ({}) must be a multiple of block_size ({block_size})",
        deltas.len()
    );

    // The wire length is determined by the logical window. Reject extra whole blocks
    // here so every valid array can be serialized without trimming its children.
    let num_blocks = deltas.len() / block_size;
    vortex_ensure_eq!(
        num_blocks,
        (offset + len).div_ceil(block_size),
        "DeltaArray has surplus physical blocks"
    );
    let expected_bases = num_blocks
        .checked_mul(data.order() as usize)
        .and_then(|v| v.checked_mul(expected_lanes))
        .ok_or_else(|| vortex_err!("DeltaArray bases length overflowed usize"))?;
    vortex_ensure_eq!(
        bases.len(),
        expected_bases,
        "DeltaArray bases length mismatch"
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use vortex_array::test_harness::check_metadata;

    use super::DeltaMetadata;

    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_delta_metadata() {
        check_metadata(
            "delta.metadata",
            &DeltaMetadata {
                deltas_len: u64::MAX,
                offset: u32::MAX,
                has_validity: true,
                order: 2,
                lanes: 16,
                strip_len: 256,
            }
            .encode_to_vec(),
        );
    }
}
