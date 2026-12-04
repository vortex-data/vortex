// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`PivcoString`].

use prost::Message;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::PivcoString;
use super::PivcoStringArraySlotsExt;
use super::PivcoStringMetadata;
use super::pivco_string_id;

impl ArrayPlugin for PivcoString {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<PivcoString>().ok_or_else(|| {
            vortex_err!(
                "PivcoString plugin cannot serialize {}",
                array.encoding_id()
            )
        })?;
        let metadata = PivcoStringMetadata {
            bytes_len: view.bytes().len() as u64,
            offsets_ptype: view.offsets().dtype().as_ptype().into(),
            has_validity: view.validity_child().is_some(),
        };
        Ok(Some(ArraySerialization::from_array(
            pivco_string_id(),
            view.array(),
            metadata.encode_to_vec(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            pivco_string_id(),
            "PivcoString plugin does not recognize serialized ID {}",
            parts.serialized_id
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
            matches!(dtype, DType::Utf8(_) | DType::Binary(_)),
            "PivcoStringArray requires a Utf8 or Binary dtype, got {dtype}"
        );
        vortex_ensure!(buffers.is_empty(), "PivcoStringArray has no buffers");
        let metadata = PivcoStringMetadata::decode(metadata)?;
        let offsets_ptype = PType::try_from(metadata.offsets_ptype).map_err(|_| {
            vortex_err!(
                "PivcoString invalid offsets_ptype {}",
                metadata.offsets_ptype
            )
        })?;
        vortex_ensure!(
            offsets_ptype.is_int(),
            "PivcoString offsets must be integers, got {offsets_ptype}"
        );
        vortex_ensure!(
            !metadata.has_validity || dtype.is_nullable(),
            "Non-nullable PivcoStringArray cannot have a validity child"
        );
        let required = 2 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required,
            "PivcoStringArray expects {required} children, got {}",
            children.len()
        );
        let bytes_len = usize::try_from(metadata.bytes_len)
            .map_err(|_| vortex_err!("PivcoString bytes_len {} overflows", metadata.bytes_len))?;
        let offsets_len = len
            .checked_add(1)
            .ok_or_else(|| vortex_err!("PivcoString len overflows"))?;

        let bytes = children.get(
            0,
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            bytes_len,
        )?;
        let offsets = children.get(
            1,
            &DType::Primitive(offsets_ptype, Nullability::NonNullable),
            offsets_len,
        )?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(2, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        Ok(PivcoString::try_new(dtype.clone(), bytes, offsets, validity)?.into_array())
    }
}
