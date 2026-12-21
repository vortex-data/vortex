// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::arrays::patched::BoolPatchStrategy;
use crate::arrays::patched::FloatPatchStrategy;
use crate::arrays::patched::IntegerPatchStrategy;
use crate::arrays::patched::PatchStrategy;
use crate::arrays::patched::Patched;
use crate::arrays::patched::PatchedArrayExt;
use crate::arrays::patched::PatchedArraySlotsExt;
use crate::arrays::patched::PatchedSlots;
use crate::arrays::patched::bool_patches_id;
use crate::arrays::patched::float_patches_id;
use crate::arrays::patched::integer_patches_id;
use crate::dtype::PType;
use crate::patches::PATCH_CHUNK_SIZE;
use crate::patches::PatchesMetadata;

impl PatchStrategy {
    fn to_wire(self) -> (ArrayId, i32) {
        match self {
            Self::Bool(BoolPatchStrategy::Replace) => (bool_patches_id(), 0),
            Self::Integer(IntegerPatchStrategy::Replace) => (integer_patches_id(), 0),
            Self::Float(FloatPatchStrategy::Replace) => (float_patches_id(), 0),
        }
    }

    fn from_wire(id: ArrayId, operation: i32) -> VortexResult<Self> {
        match (id, operation) {
            (id, 0) if id == bool_patches_id() => Ok(Self::Bool(BoolPatchStrategy::Replace)),
            (id, 0) if id == integer_patches_id() => {
                Ok(Self::Integer(IntegerPatchStrategy::Replace))
            }
            (id, 0) if id == float_patches_id() => Ok(Self::Float(FloatPatchStrategy::Replace)),
            _ => vortex_bail!("Unsupported patch operation {operation} for {id}"),
        }
    }
}

/// The first four children are base, indices, patch values and chunk offsets. Replacement
/// reads patch values using the full outer dtype, including any dtype parameters. A future
/// UTF-8 or decimal replacement can therefore reuse the same slots.
///
/// The wire ID scopes operation numbers. A new index layout gets a new oneof tag.
#[derive(Clone, prost::Message)]
struct PatchedMetadata {
    #[prost(oneof = "IndexLayout", tags = "1")]
    indices: Option<IndexLayout>,
    // Presence is required since zero is a valid operation.
    #[prost(int32, optional, tag = "2")]
    operation: Option<i32>,
}

#[derive(Clone, prost::Oneof)]
enum IndexLayout {
    /// Local u16 positions and a prefix index, starting at zero, over physical chunks.
    #[prost(message, tag = "1")]
    ChunkRelative(PatchesMetadata),
}

impl ArrayPlugin for Patched {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn read_ids(&self) -> Vec<ArrayId> {
        self.write_ids()
    }

    fn write_ids(&self) -> Vec<ArrayId> {
        vec![bool_patches_id(), integer_patches_id(), float_patches_id()]
    }

    fn serialized_id(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        let view = array
            .as_opt::<Self>()
            .ok_or_else(|| vortex_err!("Expected Patched array, got {}", array.encoding_id()))?;
        let (wire_id, _) = view.strategy().to_wire();

        Ok(Some(wire_id))
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array
            .as_opt::<Self>()
            .ok_or_else(|| vortex_err!("Expected Patched array"))?;
        let (wire_id, operation) = view.strategy().to_wire();
        let metadata = PatchedMetadata {
            indices: Some(IndexLayout::ChunkRelative(PatchesMetadata::new(
                view.patch_indices().len(),
                view.offset,
                PType::U16,
                Some(view.patch_chunk_offsets().len()),
                Some(view.patch_chunk_offsets().dtype().as_ptype()),
                None,
            ))),
            operation: Some(operation),
        };
        Ok(Some(ArraySerialization::from_array(
            wire_id,
            array,
            metadata.encode_to_vec(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure!(parts.buffers.is_empty());
        vortex_ensure!(parts.children.len() >= PatchedSlots::COUNT);
        let metadata = PatchedMetadata::decode(parts.metadata)?;
        let operation = metadata
            .operation
            .ok_or_else(|| vortex_err!("Missing patch operation"))?;
        let strategy = PatchStrategy::from_wire(parts.serialized_id, operation)?;
        strategy.validate(parts.dtype)?;
        let IndexLayout::ChunkRelative(metadata) = metadata
            .indices
            .ok_or_else(|| vortex_err!("Missing or unsupported patch index layout"))?;
        let count = metadata.len()?;
        vortex_ensure!((1..=parts.len).contains(&count));
        let offsets_dtype = metadata
            .chunk_offsets_dtype()?
            .ok_or_else(|| vortex_err!("Missing patch chunk offsets dtype"))?;
        vortex_ensure!(offsets_dtype.is_unsigned_int());
        let offset = metadata.offset()?;
        let end = offset
            .checked_add(parts.len)
            .ok_or_else(|| vortex_err!("Patch range overflow"))?;
        let chunks = end.div_ceil(PATCH_CHUNK_SIZE) - offset / PATCH_CHUNK_SIZE;
        vortex_ensure_eq!(usize::try_from(metadata.chunk_offsets_len())?, chunks);
        let indices_dtype = metadata.indices_dtype()?;
        vortex_ensure_eq!(indices_dtype.as_ptype(), PType::U16);
        vortex_ensure_eq!(metadata.offset_within_chunk(), 0);
        let children = parts.children;
        let inner = children.get(PatchedSlots::INNER, parts.dtype, parts.len)?;
        let indices = children.get(PatchedSlots::PATCH_INDICES, &indices_dtype, count)?;
        let values = children.get(PatchedSlots::PATCH_VALUES, parts.dtype, count)?;
        let offsets = children.get(PatchedSlots::LANE_OFFSETS, &offsets_dtype, chunks)?;
        // Shape and dtype are cheap to check here. Reading sortedness and bounds here would
        // decompress the position children even for a metadata-only read with allow_unknown.
        // The first operation that uses positions validates their contents before indexing.
        Ok(
            Self::from_relative(inner, indices, values, offsets, offset, strategy, false)?
                .into_array(),
        )
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use vortex_buffer::buffer;
    use vortex_session::VortexSession;

    use super::BoolPatchStrategy;
    use super::FloatPatchStrategy;
    use super::IndexLayout;
    use super::IntegerPatchStrategy;
    use super::PatchStrategy;
    use super::PatchedMetadata;
    use crate::ArrayDeserialization;
    use crate::ArrayPlugin;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::array::new_foreign_array;
    use crate::arrays::Patched;
    use crate::dtype::PType;
    use crate::patches::PatchesMetadata;
    use crate::test_harness::check_metadata;

    #[test]
    fn operation_numbers_are_scoped_to_the_wire_id() {
        for (strategy, name) in [
            (
                PatchStrategy::Bool(BoolPatchStrategy::Replace),
                "vortex.patched.bool",
            ),
            (
                PatchStrategy::Integer(IntegerPatchStrategy::Replace),
                "vortex.patched.integer",
            ),
            (
                PatchStrategy::Float(FloatPatchStrategy::Replace),
                "vortex.patched.float",
            ),
        ] {
            let id = name.into();
            assert_eq!(strategy.to_wire(), (id, 0));
            assert_eq!(PatchStrategy::from_wire(id, 0).unwrap(), strategy);
            assert!(PatchStrategy::from_wire(id, 1).is_err());
        }
    }

    #[test]
    fn chunk_relative_metadata_golden() {
        let metadata = PatchedMetadata {
            indices: Some(IndexLayout::ChunkRelative(PatchesMetadata::new(
                3,
                1025,
                PType::U16,
                Some(2),
                Some(PType::U16),
                None,
            ))),
            operation: Some(0),
        };
        check_metadata("patched.metadata", &metadata.encode_to_vec());
    }

    #[test]
    fn reject_invalid_wire_metadata() {
        let session = VortexSession::empty();
        let children = [
            buffer![0u8; 2050].into_array(),
            buffer![1u16, 0].into_array(),
            buffer![2u8, 3].into_array(),
            buffer![0u8, 1, 2].into_array(),
        ];
        let patches = |count, chunks, dtype| {
            PatchesMetadata::new(count, 0, PType::U16, Some(chunks), dtype, Some(0))
        };
        let valid = patches(2, 3, Some(PType::U8));
        let decode = |bytes: Vec<u8>, children: &[crate::ArrayRef]| {
            let parts = ArrayDeserialization::new(
                super::integer_patches_id(),
                children[0].dtype(),
                2050,
                &bytes,
                &[],
                &children,
            );
            ArrayPlugin::deserialize(&Patched, parts, &session)
        };
        let integer = |patches: Option<PatchesMetadata>| {
            PatchedMetadata {
                indices: patches.map(IndexLayout::ChunkRelative),
                operation: Some(0),
            }
            .encode_to_vec()
        };
        assert!(decode(integer(Some(valid)), &children).is_ok());
        let reject_positions = |children: &[crate::ArrayRef]| {
            let array = decode(integer(Some(valid)), children).unwrap();
            assert!(
                array
                    .execute_scalar(0, &mut session.create_execution_ctx())
                    .is_err()
            );
        };
        let reject = |bytes| assert!(decode(bytes, &children).is_err());
        for metadata in [
            None,
            Some(PatchesMetadata::new(
                2,
                0,
                PType::U32,
                Some(3),
                Some(PType::U8),
                None,
            )),
            Some(patches(0, 3, Some(PType::U8))),
            Some(patches(2051, 3, Some(PType::U8))),
            Some(patches(2, 3, None)),
            Some(patches(2, 2, Some(PType::U8))),
        ] {
            reject(integer(metadata));
        }
        for operation in [None, Some(1)] {
            reject(
                PatchedMetadata {
                    indices: Some(IndexLayout::ChunkRelative(valid)),
                    operation,
                }
                .encode_to_vec(),
            );
        }
        for indices in [[1024u16, 1], [1, 1024], [1, 2050]] {
            let mut malformed = children.clone();
            malformed[1] = buffer![indices[0], indices[1]].into_array();
            reject_positions(&malformed);
        }
        let mut duplicate = children.clone();
        duplicate[1] = buffer![3u16, 3].into_array();
        duplicate[3] = buffer![0u8, 2, 2].into_array();
        reject_positions(&duplicate);
        let mut absolute = Vec::new();
        absolute.push(0x1a); // field 3: an unsupported future index layout
        let payload = valid.encode_to_vec();
        absolute.push(u8::try_from(payload.len()).unwrap());
        absolute.extend(payload);
        absolute.extend([0x10, 0]);
        reject(absolute);
        session.allow_unknown();
        let mut opaque = children.clone();
        opaque[1] = new_foreign_array(
            "test.unknown_indices".into(),
            children[1].dtype().clone(),
            children[1].len(),
            vec![],
            vec![],
            Default::default(),
        )
        .unwrap();
        let array = decode(integer(Some(valid)), &opaque).unwrap();
        assert!(
            ArrayPlugin::serialize(&Patched, &array, &session)
                .unwrap()
                .is_some()
        );
        assert!(
            array
                .execute_scalar(0, &mut session.create_execution_ctx())
                .is_err()
        );
        let mut inconsistent = children;
        inconsistent[3] = buffer![0u8, 2, 1].into_array();
        reject_positions(&inconsistent);
    }
}
