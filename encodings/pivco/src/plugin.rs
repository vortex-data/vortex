// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] serialization and deserialization for `vortex.pivco`.

use std::sync::Arc;

use pivco::DEFAULT_BLOCK_SHIFT;
use pivco::EMPTY_TREE_BYTES;
use pivco::FormatFeatures;
use pivco::MAX_BLOCK_SHIFT;
use pivco::MAX_SYMS;
use pivco::MIN_BLOCK_SHIFT;
use pivco::PivcoBlockOffset;
use pivco::PivcoTree;
use prost::Message as _;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_array::vtable::child_to_validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::array::Pivco;
use crate::array::PivcoData;
use crate::array::PivcoMetadata;
use crate::array::PivcoSlots;
use crate::array::checked_num_blocks_for;
use crate::array::pivco_id;

/// [`ArrayPlugin`] implementation for [`Pivco`].
#[derive(Clone, Debug)]
pub struct PivcoPlugin;

impl ArrayPlugin for PivcoPlugin {
    fn id(&self) -> ArrayId {
        VTable::id(&Pivco)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array
            .as_opt::<Pivco>()
            .ok_or_else(|| vortex_err!("PivcoPlugin cannot serialize {}", array.encoding_id()))?;

        let trimmed = view.data().host_trim(view.len())?;
        let validity_child = view.slots()[PivcoSlots::VALIDITY_CHILD].clone();
        let metadata = trimmed.to_metadata(validity_child.is_some());
        let buffers = vec![
            trimmed.block_headers().to_host_sync(),
            trimmed.tree_payload().to_host_sync(),
            trimmed.raw_bits().to_host_sync(),
        ];
        let children: Vec<ArrayRef> = validity_child.into_iter().collect();

        Ok(Some(ArraySerialization::new(
            pivco_id(),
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
            pivco_id(),
            "PivcoPlugin does not recognize serialized ID {}",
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
            dtype.is_int(),
            "PivcoArray requires an integer dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            buffers.len(),
            3,
            "PivcoArray expects 3 buffers (block_headers, tree_payload, raw_bits), got {}",
            buffers.len()
        );

        let metadata = PivcoMetadata::decode(metadata)?;
        // Check the format features first: an unsupported bit can change how every other field
        // and buffer is laid out.
        let features =
            FormatFeatures::from_bits(metadata.features).map_err(|e| vortex_err!("{e}"))?;
        let block_shift = u8::try_from(metadata.block_shift)?;
        vortex_ensure!(
            (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
            "PivcoMetadata block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
        );
        let block_values = 1usize << block_shift;
        vortex_ensure!(
            usize::try_from(metadata.offset).is_ok_and(|off| off < block_values),
            "PivcoMetadata offset {} must be < {block_values}",
            metadata.offset
        );
        let offset = u16::try_from(metadata.offset)?;
        let expected_blocks = checked_num_blocks_for(block_shift, offset, len)?;
        vortex_ensure!(
            usize::try_from(metadata.last_block_len).is_ok_and(|n| n <= block_values),
            "PivcoMetadata last_block_len {} must be <= {block_values}",
            metadata.last_block_len
        );
        let last_block_len = u16::try_from(metadata.last_block_len)?;
        if len == 0 {
            vortex_ensure_eq!(
                block_shift,
                DEFAULT_BLOCK_SHIFT,
                "Empty PivcoArray must have canonical block_shift {DEFAULT_BLOCK_SHIFT}"
            );
            vortex_ensure_eq!(offset, 0, "Empty PivcoArray must have offset 0");
            vortex_ensure_eq!(
                last_block_len,
                0,
                "Empty PivcoArray must have last_block_len 0"
            );
            vortex_ensure!(
                metadata.tree_bytes.as_slice() == EMPTY_TREE_BYTES,
                "Empty PivcoArray must have canonical single-symbol tree [TAG_LEAF, 0], got {:?}",
                metadata.tree_bytes
            );
        }

        let tree = PivcoTree::from_bytes_bounded(&metadata.tree_bytes, MAX_SYMS)
            .map_err(|e| vortex_error::vortex_err!("{e}"))?;

        let validity = if metadata.has_validity {
            vortex_ensure!(
                dtype.is_nullable(),
                "Non-nullable PivcoArray cannot have a validity child"
            );
            vortex_ensure!(
                !children.is_empty(),
                "PivcoArray metadata declares a validity child, but none was provided"
            );
            let validity_arr = children.get(0, &Validity::DTYPE, len)?;
            child_to_validity(Some(&validity_arr), Nullability::Nullable)
        } else {
            Validity::from(dtype.nullability())
        };

        let data = PivcoData::try_new(
            block_shift,
            offset,
            last_block_len,
            0,
            0,
            Arc::new(tree),
            features,
            buffers[0].clone(),
            buffers[1].clone(),
            buffers[2].clone(),
        )?;
        let array = Pivco::try_new(dtype.clone(), len, data, validity)?;
        if len > 0 && buffers[0].is_on_host() {
            let headers_bytes = buffers[0].as_host();
            let has_extra_bits = array.data().has_extra_bits();
            let first = PivcoBlockOffset::read_at(headers_bytes.as_ref(), 0, has_extra_bits);
            vortex_ensure_eq!(
                first.tree_byte_offset,
                0,
                "Serialized PivcoArray hdr[0].tree_byte_offset must be 0"
            );
            if has_extra_bits {
                vortex_ensure_eq!(
                    first.raw_word_offset,
                    0,
                    "Serialized PivcoArray hdr[0].raw_word_offset must be 0"
                );
            }
            let last =
                PivcoBlockOffset::read_at(headers_bytes.as_ref(), expected_blocks, has_extra_bits);
            vortex_ensure_eq!(
                last.tree_byte_offset as usize,
                buffers[1].len(),
                "Serialized PivcoArray hdr[B].tree_byte_offset must equal tree_payload length"
            );
            if has_extra_bits {
                vortex_ensure_eq!(
                    last.raw_word_offset as usize,
                    buffers[2].len() / 8,
                    "Serialized PivcoArray hdr[B].raw_word_offset must equal raw_bits word length"
                );
            }
        }
        Ok(array.into_array())
    }
}
