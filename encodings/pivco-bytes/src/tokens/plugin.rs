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
            group_his: view.data().group_his().to_vec(),
            group_lens: view.groups().map(|g| g.len() as u64).collect(),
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
        vortex_ensure_eq!(
            metadata.group_his.len(),
            metadata.group_lens.len(),
            "PivcoTokens group_his and group_lens lengths"
        );
        let first_group = 1 + usize::from(metadata.has_validity);
        let required = first_group + metadata.group_his.len();
        vortex_ensure!(
            children.len() >= required,
            "PivcoTokensArray expects {required} children, got {}",
            children.len()
        );
        let u8_dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let hi = children.get(0, &u8_dtype, len)?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(1, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        let groups = metadata
            .group_lens
            .iter()
            .enumerate()
            .map(|(i, &group_len)| {
                let group_len = usize::try_from(group_len)
                    .map_err(|_| vortex_err!("PivcoTokens group length {group_len} overflows"))?;
                children.get(first_group + i, &u8_dtype, group_len)
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(PivcoTokens::try_new(
            dtype.nullability(),
            hi,
            validity,
            metadata.group_his,
            groups,
        )?
        .into_array())
    }
}
