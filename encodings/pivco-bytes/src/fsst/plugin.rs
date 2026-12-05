// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`PivcoFsst`].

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
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::PivcoFsst;
use super::PivcoFsstArrayExt;
use super::PivcoFsstData;
use super::PivcoFsstMetadata;
use super::pivco_fsst_id;

impl ArrayPlugin for PivcoFsst {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<PivcoFsst>().ok_or_else(|| {
            vortex_err!("PivcoFsst plugin cannot serialize {}", array.encoding_id())
        })?;
        let metadata = PivcoFsstMetadata {
            codes_len: view.codes_bytes().len() as u64,
            codes_offsets_ptype: view.codes_offsets().dtype().as_ptype().into(),
            uncompressed_lengths_ptype: view.uncompressed_lengths().dtype().as_ptype().into(),
            has_validity: view.validity_child().is_some(),
        };
        Ok(Some(ArraySerialization::from_array(
            pivco_fsst_id(),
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
            pivco_fsst_id(),
            "PivcoFsst plugin does not recognize serialized ID {}",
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
            "PivcoFsstArray requires a Utf8 or Binary dtype, got {dtype}"
        );
        let [symbols, symbol_lengths] = buffers else {
            vortex_bail!("PivcoFsstArray expects 2 buffers, got {}", buffers.len());
        };
        let metadata = PivcoFsstMetadata::decode(metadata)?;
        let ptype = |value: i32, what: &str| -> VortexResult<PType> {
            let ptype = PType::try_from(value)
                .map_err(|_| vortex_err!("PivcoFsst invalid {what} ptype {value}"))?;
            vortex_ensure!(
                ptype.is_int(),
                "PivcoFsst {what} must be integers, got {ptype}"
            );
            Ok(ptype)
        };
        let offsets_ptype = ptype(metadata.codes_offsets_ptype, "code offsets")?;
        let lengths_ptype = ptype(metadata.uncompressed_lengths_ptype, "uncompressed lengths")?;
        vortex_ensure!(
            !metadata.has_validity || dtype.is_nullable(),
            "Non-nullable PivcoFsstArray cannot have a validity child"
        );
        let required = 3 + usize::from(metadata.has_validity);
        vortex_ensure!(
            children.len() >= required,
            "PivcoFsstArray expects {required} children, got {}",
            children.len()
        );
        let codes_len = usize::try_from(metadata.codes_len)
            .map_err(|_| vortex_err!("PivcoFsst codes_len {} overflows", metadata.codes_len))?;
        let offsets_len = len
            .checked_add(1)
            .ok_or_else(|| vortex_err!("PivcoFsst len overflows"))?;
        let codes_bytes = children.get(
            0,
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            codes_len,
        )?;
        let codes_offsets = children.get(
            1,
            &DType::Primitive(offsets_ptype, Nullability::NonNullable),
            offsets_len,
        )?;
        let uncompressed_lengths = children.get(
            2,
            &DType::Primitive(lengths_ptype, Nullability::NonNullable),
            len,
        )?;
        let validity = if metadata.has_validity {
            Validity::Array(children.get(3, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        let data = PivcoFsstData::try_new(
            Buffer::from_byte_buffer(symbols.clone().try_to_host_sync()?),
            Buffer::from_byte_buffer(symbol_lengths.clone().try_to_host_sync()?),
        )?;
        Ok(PivcoFsst::try_new(
            dtype.clone(),
            data,
            codes_bytes,
            codes_offsets,
            uncompressed_lengths,
            validity,
        )?
        .into_array())
    }
}
