// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Only the signed value representation has a wire format. The heterogeneous unsigned
//! children used for take indices remain internal to execution.

use prost::Message;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::PiecewiseSequence;
use super::PiecewiseSequenceArray;
use super::array::PiecewiseSequenceArraySlotsExt;
use super::array::PiecewiseSequenceSlots;
use super::vtable::validate_count;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::dtype::DType;
use crate::dtype::PType;

#[derive(Clone, Message)]
struct PiecewiseMetadata {
    #[prost(uint64, tag = "1")]
    count: u64,
}

impl ArrayPlugin for PiecewiseSequence {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialized_id(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        vortex_ensure!(array.is::<Self>(), "Expected PiecewiseSequence array");
        Ok((array.dtype() == &DType::from(PType::I64)).then(|| VTable::id(self)))
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let Some(id) = self.serialized_id(array, session)? else {
            return Ok(None);
        };
        let view = array
            .as_opt::<Self>()
            .ok_or_else(|| vortex_err!("Expected PiecewiseSequence array"))?;
        let metadata = PiecewiseMetadata {
            count: u64::try_from(view.starts().len())?,
        };
        Ok(Some(ArraySerialization::from_array(
            id,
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
        vortex_ensure_eq!(parts.dtype, &DType::from(PType::I64));
        vortex_ensure!(parts.buffers.is_empty());
        vortex_ensure!(parts.children.len() >= PiecewiseSequenceSlots::COUNT);
        let count = usize::try_from(PiecewiseMetadata::decode(parts.metadata)?.count)?;
        validate_count(count, parts.len)?;
        let children = parts.children;
        let starts = children.get(PiecewiseSequenceSlots::STARTS, parts.dtype, count)?;
        let lengths = children.get(PiecewiseSequenceSlots::LENGTHS, &PType::U64.into(), count)?;
        let steps = children.get(PiecewiseSequenceSlots::MULTIPLIERS, parts.dtype, count)?;
        Ok(PiecewiseSequenceArray::try_new_i64(starts, lengths, steps, parts.len)?.into_array())
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::PiecewiseMetadata;
    use crate::ArrayContext;
    use crate::ArrayDeserialization;
    use crate::ArrayPlugin;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::PiecewiseSequence;
    use crate::arrays::PiecewiseSequenceArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::buffer::BufferHandle;
    use crate::dtype::DType;
    use crate::dtype::PType;
    use crate::serde::SerializeOptions;
    use crate::serde::SerializedArray;
    use crate::session::ArraySessionExt;
    use crate::test_harness::check_metadata;

    #[test]
    fn signed_round_trip() -> VortexResult<()> {
        let session = VortexSession::empty();
        session.arrays().register(PiecewiseSequence);
        let mut ctx = session.create_execution_ctx();
        let array = PiecewiseSequenceArray::try_new_i64(
            buffer![i64::MAX, -3, 42].into_array(),
            buffer![2u64, 3, 1].into_array(),
            buffer![1i64, -2, 0].into_array(),
            6,
        )?
        .into_array();
        let wire = ArrayContext::empty().with_allowed_ids(
            session
                .arrays()
                .registry()
                .read(|map| map.keys().copied().collect()),
        );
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
        let expected = buffer![i64::MAX, i64::MIN, -3, -5, -7, 42].into_array();
        let mut probe = decoded.repeated_probe();
        for row in [4, 1, 5, 0] {
            assert_eq!(
                probe.execute_scalar(row, &mut ctx)?,
                expected.execute_scalar(row, &mut ctx)?
            );
        }
        assert_arrays_eq!(decoded, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn wire_contract() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let metadata = PiecewiseMetadata { count: 1 }.encode_to_vec();
        check_metadata("piecewise_sequence.metadata", &metadata);
        let children = [
            buffer![-2i64].into_array(),
            buffer![2u64].into_array(),
            buffer![3i64].into_array(),
            buffer![0u8].into_array(),
        ];
        let read = |id, dtype, bytes: &[u8], children: &[ArrayRef], buffers: &[BufferHandle]| {
            let parts = ArrayDeserialization::new(id, &dtype, 2, bytes, buffers, &children);
            PiecewiseSequence.deserialize(parts, &session)
        };
        let id = PiecewiseSequence.id();
        let dtype = DType::from(PType::I64);
        let decoded = read(id, dtype.clone(), &metadata, &children, &[])?;
        assert_arrays_eq!(decoded, buffer![-2i64, 1].into_array(), &mut ctx);
        assert!(read("bad.id".into(), dtype.clone(), &metadata, &children, &[]).is_err());
        assert!(read(id, PType::U64.into(), &metadata, &children, &[]).is_err());
        assert!(read(id, dtype.clone(), &metadata, &children[..2], &[]).is_err());
        let buffers = children[0].buffer_handles();
        assert!(read(id, dtype.clone(), &metadata, &children, &buffers).is_err());
        for count in [0, 2, 3] {
            let bytes = PiecewiseMetadata { count }.encode_to_vec();
            assert!(read(id, dtype.clone(), &bytes, &children, &[]).is_err());
        }
        let mut wrong = children.clone();
        wrong.swap(0, 1);
        assert!(read(id, dtype, &metadata, &wrong, &[]).is_err());
        Ok(())
    }

    #[test]
    fn malformed_lengths_fail_before_expansion() -> VortexResult<()> {
        for length in [0u64, 1, u64::MAX] {
            let array = PiecewiseSequenceArray::try_new_i64(
                buffer![1i64].into_array(),
                buffer![length].into_array(),
                buffer![1i64].into_array(),
                2,
            )?;
            let mut ctx = VortexSession::empty().create_execution_ctx();
            assert!(array.into_array().execute::<PrimitiveArray>(&mut ctx).is_err());
        }
        Ok(())
    }
}
