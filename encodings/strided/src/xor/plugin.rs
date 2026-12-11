// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`StridedXor`].

use prost::Message;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::smallvec::smallvec;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::StridedXor;
use super::StridedXorArrayExt;
use super::StridedXorArraySlotsExt;
use super::StridedXorData;
use super::StridedXorMetadata;
use super::validate_parts;

impl ArrayPlugin for StridedXor {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "StridedXor plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<StridedXor>();
        let metadata = StridedXorMetadata {
            stride: array.stride() as u64,
            reset_rows: array.reset_rows(),
            offset: array.offset() as u64,
            xors_len: array.xors().len() as u64,
            has_validity: array.validity_child().is_some(),
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array.array(),
            metadata,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "StridedXor plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        vortex_ensure!(
            buffers.is_empty(),
            "StridedXor expects 0 buffers, got {}",
            buffers.len()
        );

        let metadata = StridedXorMetadata::decode(metadata)?;
        let required_children = 1 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required_children,
            "StridedXor expects at least {required_children} children, got {}",
            children.len()
        );

        let stride = usize::try_from(metadata.stride)
            .map_err(|_| vortex_err!("StridedXor stride {} overflowed usize", metadata.stride))?;
        let offset = usize::try_from(metadata.offset)
            .map_err(|_| vortex_err!("StridedXor offset {} overflowed usize", metadata.offset))?;
        let xors_len = usize::try_from(metadata.xors_len).map_err(|_| {
            vortex_err!("StridedXor xors_len {} overflowed usize", metadata.xors_len)
        })?;

        let xors = children.get(0, &DType::Bool(Nullability::NonNullable), xors_len)?;
        let validity_child = if metadata.has_validity {
            Some(children.get(1, &DType::Bool(Nullability::NonNullable), len)?)
        } else {
            None
        };

        validate_parts(
            &xors,
            validity_child.as_ref(),
            stride,
            metadata.reset_rows,
            offset,
            dtype,
            len,
        )?;

        let slots = smallvec![Some(xors), validity_child];
        let data = StridedXorData {
            stride,
            reset_rows: metadata.reset_rows,
            offset,
        };
        Ok(
            Array::try_from_parts(ArrayParts::new(StridedXor, dtype.clone(), len, data, slots))?
                .into_array(),
        )
    }
}
