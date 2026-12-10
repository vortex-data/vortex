// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] serialization and deserialization for `vortex.elem_lz`.

use prost::Message as _;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::array::ElemLZ;
use crate::array::ElemLZArraySlotsExt;
use crate::array::ElemLZData;
use crate::array::ElemLZMetadata;
use crate::array::ElemLZSlots;
use crate::array::elem_lz_id;

/// [`ArrayPlugin`] implementation for [`ElemLZ`].
#[derive(Clone, Debug)]
pub struct ElemLZPlugin;

impl ArrayPlugin for ElemLZPlugin {
    fn id(&self) -> ArrayId {
        VTable::id(&ElemLZ)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array
            .as_opt::<ElemLZ>()
            .ok_or_else(|| vortex_err!("ElemLZPlugin cannot serialize {}", array.encoding_id()))?;

        let literals = view.literals().clone();
        let validity_child = view.slots()[ElemLZSlots::VALIDITY_CHILD].clone();
        let metadata = view
            .data()
            .to_metadata(literals.len(), validity_child.is_some());

        let buffers = vec![
            view.data().tokens().to_host_sync(),
            view.data().extra_ll().to_host_sync(),
            view.data().extra_ml().to_host_sync(),
            view.data().off_kinds().to_host_sync(),
            view.data().off_bytes().to_host_sync(),
        ];

        let mut children = Vec::with_capacity(1 + usize::from(validity_child.is_some()));
        children.push(literals);
        if let Some(validity) = validity_child {
            children.push(validity);
        }

        Ok(Some(ArraySerialization::new(
            elem_lz_id(),
            metadata.encode_to_vec(),
            buffers,
            children,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            elem_lz_id(),
            "ElemLZPlugin does not recognize serialized ID {}",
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
            dtype.is_primitive(),
            "ElemLZArray requires a primitive dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            buffers.len(),
            5,
            "ElemLZArray expects 5 buffers (tokens, extra_ll, extra_ml, off_kinds, off_bytes), got {}",
            buffers.len()
        );

        let metadata = ElemLZMetadata::decode(metadata)?;
        let encoded_len = usize::try_from(metadata.encoded_len)?;
        let offset = usize::try_from(metadata.offset)?;
        let num_literals = usize::try_from(metadata.num_literals)?;
        let compressed_buffers_mask = u8::try_from(metadata.compressed_buffers_mask)?;

        let expected_children = 1 + usize::from(metadata.has_validity);
        vortex_ensure_eq!(
            children.len(),
            expected_children,
            "ElemLZArray expects {expected_children} children, got {}",
            children.len()
        );

        let lit_dtype = DType::Primitive(dtype.as_ptype(), Nullability::NonNullable);
        let literals = children.get(0, &lit_dtype, num_literals)?;

        let validity = if metadata.has_validity {
            vortex_ensure!(
                dtype.is_nullable(),
                "Non-nullable ElemLZArray cannot have a validity child"
            );
            let validity_arr = children.get(1, &Validity::DTYPE, len)?;
            child_to_validity(Some(&validity_arr), Nullability::Nullable)
        } else {
            Validity::from(dtype.nullability())
        };

        let data = ElemLZData::try_new(
            encoded_len,
            offset,
            compressed_buffers_mask,
            buffers[0].clone(),
            buffers[1].clone(),
            buffers[2].clone(),
            buffers[3].clone(),
            buffers[4].clone(),
        )?;
        let array = ElemLZ::try_new(dtype.clone(), len, data, literals, validity)?;
        Ok(array.into_array())
    }
}
