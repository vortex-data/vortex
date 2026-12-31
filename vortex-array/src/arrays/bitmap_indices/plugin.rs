// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::array::BitmapIndices;
use super::array::BitmapIndicesArrayExt;
use super::array::BitmapIndicesArraySlotsExt;
use super::array::BitmapIndicesSlots;
use super::array::validate_shape;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::dtype::DType;
use crate::dtype::Nullability;

#[derive(Clone, Message)]
struct BitmapIndicesMetadata {
    /// Length in bits of the non-nullable `Bool` child bitmap.
    #[prost(uint64, tag = "1")]
    bitmap_len: u64,
    /// Logical position represented by bit 0 of the bitmap child.
    #[prost(uint64, tag = "2")]
    start_pos: u64,
    /// Optional wrap-around modulus (`0` for global strictly-increasing positions).
    #[prost(uint32, tag = "3")]
    modulus: u32,
}

impl ArrayPlugin for BitmapIndices {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialized_id(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        vortex_ensure!(array.is::<Self>(), "Expected BitmapIndices array");
        Ok(Some(VTable::id(self)))
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure!(array.is::<Self>(), "Expected BitmapIndices array");
        let view = array.as_::<Self>();
        let metadata = BitmapIndicesMetadata {
            bitmap_len: u64::try_from(view.bitmap().len())?,
            start_pos: view.start_pos(),
            modulus: view.modulus(),
        };
        Ok(Some(ArraySerialization::from_array(
            VTable::id(self),
            array,
            metadata.encode_to_vec(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(parts.serialized_id, VTable::id(self));
        vortex_ensure!(parts.buffers.is_empty());
        vortex_ensure!(parts.children.len() >= BitmapIndicesSlots::COUNT);
        let metadata = BitmapIndicesMetadata::decode(parts.metadata)?;
        let bitmap_len = usize::try_from(metadata.bitmap_len)?;
        validate_shape(
            parts.dtype,
            parts.len,
            bitmap_len,
            metadata.start_pos,
            metadata.modulus,
        )?;
        let bitmap = parts.children.get(
            BitmapIndicesSlots::BITMAP,
            &DType::Bool(Nullability::NonNullable),
            bitmap_len,
        )?;
        Ok(BitmapIndices::try_new(
            bitmap,
            parts.dtype.clone(),
            parts.len,
            metadata.start_pos,
            metadata.modulus,
        )?
        .into_array())
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::BitmapIndicesMetadata;
    use crate::ArrayContext;
    use crate::ArrayDeserialization;
    use crate::ArrayPlugin;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BitmapIndices;
    use crate::arrays::BoolArray;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::serde::SerializeOptions;
    use crate::serde::SerializedArray;
    use crate::session::ArraySessionExt;
    use crate::test_harness::check_metadata;
    use crate::validity::Validity;

    #[test]
    fn round_trip_global_and_chunk_relative() -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrays().register(BitmapIndices);
        let mut ctx = session.create_execution_ctx();

        for (positions, start_pos, domain_len, ptype, modulus, expected) in [
            (
                vec![0u64, 5, 63, 64, 130],
                0u64,
                200usize,
                PType::U32,
                0u32,
                buffer![0u32, 5, 63, 64, 130].into_array(),
            ),
            (
                vec![1029u64, 1044, 2048, 2051],
                1024u64,
                1050usize,
                PType::U16,
                1024u32,
                buffer![5u16, 20, 0, 3].into_array(),
            ),
        ] {
            let array =
                BitmapIndices::from_positions(&positions, start_pos, domain_len, ptype, modulus)?
                    .into_array();
            let wire = ArrayContext::empty();
            let mut bytes = ByteBufferMut::empty();
            for buf in array.serialize(&wire, &session, &SerializeOptions::default())? {
                bytes.extend_from_slice(&buf);
            }
            let decoded = SerializedArray::try_from(bytes.freeze())?.decode(
                array.dtype(),
                array.len(),
                &ReadContext::new(wire.to_ids()),
                &session,
            )?;
            assert!(decoded.is::<BitmapIndices>());
            assert_arrays_eq!(decoded, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn wire_contract() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let metadata = BitmapIndicesMetadata {
            bitmap_len: 10,
            start_pos: 1024,
            modulus: 1024,
        }
        .encode_to_vec();
        check_metadata("bitmap_indices.metadata", &metadata);

        let bitmap =
            BoolArray::new(BitBuffer::from_indices(10, [1, 7]), Validity::NonNullable).into_array();
        let trailing = buffer![0u8].into_array();
        let children = [bitmap.clone(), trailing];
        let read =
            |id, dtype, len, bytes: &[u8], children: &[ArrayRef], buffers: &[BufferHandle]| {
                let parts = ArrayDeserialization::new(id, &dtype, len, bytes, buffers, &children);
                BitmapIndices.deserialize(parts, &session)
            };
        let id = BitmapIndices.id();
        let dtype = DType::Primitive(PType::U16, Nullability::NonNullable);

        // Trailing extra child must be ignored.
        let decoded = read(id, dtype.clone(), 2, &metadata, &children, &[])?;
        assert_arrays_eq!(decoded, buffer![1u16, 7].into_array(), &mut ctx);

        // Validation checks.
        assert!(read("bad.id".into(), dtype.clone(), 2, &metadata, &children, &[]).is_err());
        assert!(
            read(
                id,
                DType::Primitive(PType::I16, Nullability::NonNullable),
                2,
                &metadata,
                &children,
                &[]
            )
            .is_err()
        );
        assert!(
            read(
                id,
                DType::Primitive(PType::U16, Nullability::Nullable),
                2,
                &metadata,
                &children,
                &[]
            )
            .is_err()
        );
        assert!(read(id, dtype.clone(), 2, &metadata, &[], &[]).is_err());
        let buffers = bitmap.buffer_handles();
        assert!(read(id, dtype.clone(), 2, &metadata, &children, &buffers).is_err());
        // len > bitmap_len must fail.
        assert!(read(id, dtype.clone(), 11, &metadata, &children, &[]).is_err());
        // Position overflow for dtype (u8 max 255 < start_pos 300 with modulus 0).
        let overflow_meta = BitmapIndicesMetadata {
            bitmap_len: 10,
            start_pos: 300,
            modulus: 0,
        }
        .encode_to_vec();
        assert!(
            read(
                id,
                DType::Primitive(PType::U8, Nullability::NonNullable),
                2,
                &overflow_meta,
                &children,
                &[]
            )
            .is_err()
        );
        // Wrong child dtype.
        let wrong_child = [buffer![1u16, 7].into_array()];
        assert!(read(id, dtype, 2, &metadata, &wrong_child, &[]).is_err());
        Ok(())
    }
}
