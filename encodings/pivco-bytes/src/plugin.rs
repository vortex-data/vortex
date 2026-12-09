// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] serialization and deserialization for `vortex.pivco_bytes`.

use std::sync::Arc;

use pivco::FormatFeatures;
use pivco::MAX_BYTE_BLOCK_SIZE;
use pivco::PivcoTree;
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
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::array::PivcoBytes;
use crate::array::PivcoBytesData;
use crate::array::PivcoBytesMetadata;
use crate::array::PivcoBytesSlots;
use crate::array::map_pivco_err;
use crate::array::pivco_bytes_id;

impl ArrayPlugin for PivcoBytes {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<PivcoBytes>().ok_or_else(|| {
            vortex_err!("PivcoBytes plugin cannot serialize {}", array.encoding_id())
        })?;
        // A sliced array keeps the whole payload; write only the blocks it spans.
        let trimmed = view.data().host_trim()?;
        let validity_child = view.slots()[PivcoBytesSlots::VALIDITY_CHILD].clone();
        let metadata = trimmed.to_metadata(validity_child.is_some())?;
        let buffers = vec![
            trimmed.block_offsets().try_to_host_sync()?,
            trimmed.payload().try_to_host_sync()?,
        ];
        Ok(Some(ArraySerialization::new(
            pivco_bytes_id(),
            metadata.encode_to_vec(),
            buffers,
            validity_child.into_iter().collect(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            pivco_bytes_id(),
            "PivcoBytes plugin does not recognize serialized ID {}",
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
            matches!(dtype, DType::Primitive(PType::U8, _)),
            "PivcoBytesArray requires a u8 dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            buffers.len(),
            2,
            "PivcoBytesArray expects 2 buffers (block_offsets, payload), got {}",
            buffers.len()
        );

        let metadata = PivcoBytesMetadata::decode(metadata)?;
        // Check the format features first: an unsupported bit can change how every other field
        // and buffer is laid out.
        let features = FormatFeatures::from_bits(metadata.features).map_err(map_pivco_err)?;
        vortex_ensure!(
            features.is_empty(),
            "PivcoBytesArray does not support pivco format features {features:?}"
        );
        let block_size = usize::try_from(metadata.block_size)?;
        vortex_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "PivcoBytesMetadata block_size {block_size} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        let offset = usize::try_from(metadata.offset)?;
        let last_block_len = usize::try_from(metadata.last_block_len)?;
        let tree = PivcoTree::from_bytes(&metadata.tree_bytes).map_err(map_pivco_err)?;

        let validity = if metadata.has_validity {
            vortex_ensure!(
                dtype.is_nullable(),
                "Non-nullable PivcoBytesArray cannot have a validity child"
            );
            vortex_ensure_eq!(
                children.len(),
                1,
                "PivcoBytesArray metadata declares a validity child, got {} children",
                children.len()
            );
            let validity = children.get(0, &Validity::DTYPE, len)?;
            child_to_validity(Some(&validity), Nullability::Nullable)
        } else {
            if !children.is_empty() {
                vortex_bail!(
                    "PivcoBytesArray without validity expects no children, got {}",
                    children.len()
                );
            }
            Validity::from(dtype.nullability())
        };

        // `PivcoBytes::try_new` validates the geometry against `len` and, for host buffers, every
        // block offset.
        let data = PivcoBytesData::try_new_with_tree_bytes(
            block_size,
            offset,
            last_block_len,
            Arc::new(tree),
            Arc::from(metadata.tree_bytes),
            buffers[0].clone(),
            buffers[1].clone(),
        )?;
        Ok(PivcoBytes::try_new(dtype.clone(), len, data, validity)?.into_array())
    }
}
