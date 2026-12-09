// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`PivcoTokens`].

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

use super::PivcoTokens;
use super::PivcoTokensArrayExt;
use super::PivcoTokensMetadata;
use super::pivco_tokens_id;

impl ArrayPlugin for PivcoTokens {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<PivcoTokens>().ok_or_else(|| {
            vortex_err!(
                "PivcoTokens plugin cannot serialize {}",
                array.encoding_id()
            )
        })?;
        let metadata = PivcoTokensMetadata {
            has_validity: view.validity_child().is_some(),
        };
        Ok(Some(ArraySerialization::from_array(
            pivco_tokens_id(),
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
            pivco_tokens_id(),
            "PivcoTokens plugin does not recognize serialized ID {}",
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
            matches!(dtype, DType::Primitive(PType::U16, _)),
            "PivcoTokensArray requires a u16 dtype, got {dtype}"
        );
        vortex_ensure!(buffers.is_empty(), "PivcoTokensArray has no buffers");
        let metadata = PivcoTokensMetadata::decode(metadata)?;
        vortex_ensure!(
            !metadata.has_validity || dtype.is_nullable(),
            "Non-nullable PivcoTokensArray cannot have a validity child"
        );
        let required = 2 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required,
            "PivcoTokensArray expects {required} children, got {}",
            children.len()
        );
        let u8_dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let hi = children.get(0, &u8_dtype, len)?;
        let lo = children.get(1, &u8_dtype, len)?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(2, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        Ok(PivcoTokens::try_new(dtype.nullability(), hi, lo, validity)?.into_array())
    }
}
