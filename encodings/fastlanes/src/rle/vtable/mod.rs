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
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::require_child;
use vortex_array::vtable::VTable;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::RLEData;
use crate::rle::RLEArraySlotsExt;
use crate::rle::array::RLESlots;
use crate::rle::array::RLESlotsView;
use crate::rle::array::rle_decompress::rle_decompress;

mod operations;
mod plugin;
mod rules;

pub(crate) fn initialize(session: &VortexSession) {
    rules::register_parent_rules(session);
}
mod validity;

/// A [`RLE`]-encoded Vortex array.
pub type RLEArray = Array<RLE>;

#[derive(Clone, prost::Message)]
pub struct RLEMetadata {
    #[prost(uint64, tag = "1")]
    pub(crate) values_len: u64,
    #[prost(uint64, tag = "2")]
    pub(crate) indices_len: u64,
    #[prost(int32, tag = "3")]
    pub(crate) indices_ptype: i32,
    #[prost(uint64, tag = "4")]
    pub(crate) values_idx_offsets_len: u64,
    #[prost(int32, tag = "5")]
    pub(crate) values_idx_offsets_ptype: i32,
    #[prost(uint64, tag = "6", default = "0")]
    pub(crate) offset: u64,
}

impl RLEMetadata {
    fn get_indices_ptype(&self) -> VortexResult<PType> {
        PType::try_from(self.indices_ptype).map_err(|_| {
            vortex_err!(
                "RLEMetadata indices_ptype must be a known PType, got {}",
                self.indices_ptype
            )
        })
    }

    fn get_values_idx_offsets_ptype(&self) -> VortexResult<PType> {
        PType::try_from(self.values_idx_offsets_ptype).map_err(|_| {
            vortex_err!(
                "RLEMetadata values_idx_offsets_ptype must be a known PType, got {}",
                self.values_idx_offsets_ptype
            )
        })
    }
}

impl ArrayHash for RLEData {
    fn array_hash<H: Hasher>(&self, state: &mut H, _accuracy: EqMode) {
        self.offset.hash(state);
    }
}

impl ArrayEq for RLEData {
    fn array_eq(&self, other: &Self, _accuracy: EqMode) -> bool {
        self.offset == other.offset
    }
}

impl VTable for RLE {
    type TypedArrayData = RLEData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("fastlanes.rle");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let rle_slots = RLESlotsView::from_slots(slots);
        validate_parts(
            rle_slots.values,
            rle_slots.indices,
            rle_slots.values_idx_offsets,
            data.offset,
            dtype,
            len,
        )
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("RLEArray buffer index {idx} out of bounds")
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
        RLESlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        // The indices stay encoded: `rle_decompress` decodes BitPacked and Delta indices one chunk
        // at a time, which is faster than executing them to a primitive array first.
        let array = require_child!(array, array.values(), RLESlots::VALUES => Primitive);
        let array = require_child!(
            array,
            array.values_idx_offsets(),
            RLESlots::VALUES_IDX_OFFSETS => Primitive
        );

        Ok(ExecutionResult::done(
            rle_decompress(array, ctx)?.into_array(),
        ))
    }
}

#[derive(Clone, Debug)]
pub struct RLE;

impl RLE {
    pub fn try_new(
        values: ArrayRef,
        indices: ArrayRef,
        values_idx_offsets: ArrayRef,
        offset: usize,
        length: usize,
    ) -> VortexResult<RLEArray> {
        let dtype = DType::Primitive(values.dtype().as_ptype(), indices.dtype().nullability());
        let slots = RLESlots {
            values,
            indices,
            values_idx_offsets,
        }
        .into_slots();
        let data = RLEData::try_new(offset)?;
        Array::try_from_parts(ArrayParts::new(RLE, dtype, length, data, slots))
    }

    /// Create a new RLE array without validation.
    ///
    /// # Safety
    /// See [`RLE::validate`] for preconditions.
    pub unsafe fn new_unchecked(
        values: ArrayRef,
        indices: ArrayRef,
        values_idx_offsets: ArrayRef,
        offset: usize,
        length: usize,
    ) -> RLEArray {
        let dtype = DType::Primitive(values.dtype().as_ptype(), indices.dtype().nullability());
        let slots = RLESlots {
            values,
            indices,
            values_idx_offsets,
        }
        .into_slots();
        let data = unsafe { RLEData::new_unchecked(offset) };
        unsafe { Array::from_parts_unchecked(ArrayParts::new(RLE, dtype, length, data, slots)) }
    }

    /// Encode a primitive array using FastLanes RLE.
    pub fn encode(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<RLEArray> {
        RLEData::encode(array, ctx)
    }
}

fn validate_parts(
    values: &ArrayRef,
    indices: &ArrayRef,
    values_idx_offsets: &ArrayRef,
    offset: usize,
    dtype: &DType,
    length: usize,
) -> VortexResult<()> {
    vortex_ensure!(
        matches!(
            values.dtype(),
            DType::Primitive(_, Nullability::NonNullable)
        ),
        "RLE values must be a non-nullable primitive type, got {}",
        values.dtype()
    );

    vortex_ensure!(
        matches!(indices.dtype().as_ptype(), PType::U8 | PType::U16),
        "RLE indices must be u8 or u16, got {}",
        indices.dtype()
    );

    vortex_ensure!(
        values_idx_offsets.dtype().is_unsigned_int() && !values_idx_offsets.dtype().is_nullable(),
        "RLE value idx offsets must be non-nullable unsigned integer, got {}",
        values_idx_offsets.dtype()
    );

    vortex_ensure!(
        indices.len().is_multiple_of(crate::FL_CHUNK_SIZE),
        "RLE indices length must be a multiple of {}, got {}",
        crate::FL_CHUNK_SIZE,
        indices.len()
    );

    vortex_ensure!(
        offset
            .checked_add(length)
            .is_some_and(|end| end <= indices.len()),
        "RLE offset + length, {offset} + {length}, must not exceed the indices length {}",
        indices.len()
    );

    vortex_ensure_eq!(
        indices.len().div_ceil(crate::FL_CHUNK_SIZE),
        values_idx_offsets.len(),
        "RLE must have one value idx offset per chunk"
    );

    vortex_ensure!(
        indices.len() >= values.len(),
        "RLE must have at least as many indices as values, got {} indices and {} values",
        indices.len(),
        values.len()
    );

    let expected_dtype = DType::Primitive(values.dtype().as_ptype(), indices.dtype().nullability());
    vortex_ensure_eq!(dtype, &expected_dtype, "RLE dtype mismatch");

    Ok(())
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use rstest::rstest;
    use vortex_array::ArrayDeserialization;
    use vortex_array::ArrayPlugin;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::test_harness::check_metadata;
    use vortex_array::vtable::VTable;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;

    use super::RLE;
    use super::RLEMetadata;
    use crate::test::SESSION;

    #[cfg_attr(miri, ignore)]
    #[test]
    fn test_rle_metadata() {
        check_metadata(
            "rle.metadata",
            &RLEMetadata {
                values_len: u64::MAX,
                indices_len: u64::MAX,
                indices_ptype: i32::MAX,
                values_idx_offsets_len: u64::MAX,
                values_idx_offsets_ptype: i32::MAX,
                offset: u64::MAX,
            }
            .encode_to_vec(),
        );
    }

    #[rstest]
    #[case::indices_ptype(
        |raw| RLEMetadata { indices_ptype: raw, ..Default::default() },
        RLEMetadata::get_indices_ptype,
        "RLEMetadata indices_ptype must be a known PType, got 11",
    )]
    #[case::values_idx_offsets_ptype(
        |raw| RLEMetadata { values_idx_offsets_ptype: raw, ..Default::default() },
        RLEMetadata::get_values_idx_offsets_ptype,
        "RLEMetadata values_idx_offsets_ptype must be a known PType, got 11",
    )]
    fn test_deserialize_rejects_unknown_ptype(
        #[case] with_ptype: fn(i32) -> RLEMetadata,
        #[case] get_ptype: fn(&RLEMetadata) -> VortexResult<PType>,
        #[case] expected: &str,
    ) -> VortexResult<()> {
        let metadata = with_ptype(11).encode_to_vec();
        let children: Vec<ArrayRef> = Vec::new();
        let result = ArrayPlugin::deserialize(
            &RLE,
            ArrayDeserialization::new(
                VTable::id(&RLE),
                &DType::Primitive(PType::U32, Nullability::NonNullable),
                0,
                &metadata,
                &[],
                &children,
            ),
            &SESSION,
        );
        assert!(result.is_err_and(|err| err.to_string().contains(expected)));

        assert_eq!(get_ptype(&with_ptype(PType::U32 as i32))?, PType::U32);

        Ok(())
    }

    #[test]
    fn test_deserialize_rejects_non_primitive_dtype() -> VortexResult<()> {
        let metadata = RLEMetadata {
            values_len: 0,
            indices_len: 0,
            indices_ptype: PType::U16 as i32,
            values_idx_offsets_len: 0,
            values_idx_offsets_ptype: PType::U64 as i32,
            offset: 0,
        }
        .encode_to_vec();
        let children: Vec<ArrayRef> = Vec::new();
        let result = ArrayPlugin::deserialize(
            &RLE,
            ArrayDeserialization::new(
                VTable::id(&RLE),
                &DType::Utf8(Nullability::NonNullable),
                0,
                &metadata,
                &[],
                &children,
            ),
            &SESSION,
        );
        assert!(result.is_err_and(|err| {
            err.to_string()
                .contains("Cannot convert DType utf8 into PType")
        }));
        Ok(())
    }

    #[test]
    fn test_try_new_rejects_overflowing_offset_and_length() {
        let values = PrimitiveArray::from_iter([1u32]).into_array();
        let indices = PrimitiveArray::from_iter(Buffer::from(vec![0u8; 1024])).into_array();
        let offsets = PrimitiveArray::from_iter([0u64]).into_array();

        let err = RLE::try_new(values, indices, offsets, 1, usize::MAX).unwrap_err();
        assert!(
            err.to_string()
                .contains("must not exceed the indices length"),
            "unexpected error: {err}"
        );
    }
}
