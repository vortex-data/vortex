// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Chunked`].

use std::sync::Arc;

use itertools::Itertools;
use smallvec::SmallVec;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::validate_chunk_offsets;
use crate::Array;
use crate::ArrayDeserialization;
use crate::ArrayId;
use crate::ArrayParts;
use crate::ArrayPlugin;
use crate::ArrayRef;
use crate::ArraySerialization;
use crate::IntoArray;
use crate::VTable;
use crate::VortexSessionExecute;
use crate::arrays::Chunked;
use crate::arrays::PrimitiveArray;
use crate::arrays::chunked::ChunkedArraySlotsExt;
use crate::arrays::chunked::ChunkedData;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;

/// Child index of the serialized `u64` cumulative chunk offsets on the wire.
pub(in crate::arrays::chunked) const WIRE_CHUNK_OFFSETS_CHILD: usize = 0;
/// First child index of the serialized chunk arrays on the wire.
const WIRE_CHUNKS_CHILD_OFFSET: usize = 1;

impl ArrayPlugin for Chunked {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let Some(chunked) = array.as_opt::<Chunked>() else {
            vortex_bail!("Chunked plugin cannot serialize an array of another encoding");
        };
        let chunks = ChunkedArraySlotsExt::chunks(chunked);
        let chunk_offsets = chunked.make_chunk_offsets_array_from_chunks(chunks);
        let mut children = Vec::with_capacity(chunks.len() + WIRE_CHUNKS_CHILD_OFFSET);
        children.push(chunk_offsets);
        children.extend(chunks.iter().cloned());
        Ok(Some(ArraySerialization::new(
            ArrayPlugin::id(self),
            vec![],
            vec![],
            children,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "Chunked plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            children,
            ..
        } = parts;
        if !metadata.is_empty() {
            vortex_bail!(
                "ChunkedArray expects empty metadata, got {} bytes",
                metadata.len()
            );
        }
        if children.is_empty() {
            vortex_bail!("Chunked array needs at least one child");
        }

        let child_count = children.len();
        let chunk_offsets = children.get(
            WIRE_CHUNK_OFFSETS_CHILD,
            &DType::Primitive(PType::U64, Nullability::NonNullable),
            child_count,
        )?;
        let mut ctx = session.create_execution_ctx();
        let chunk_offsets_buf = chunk_offsets
            .execute::<PrimitiveArray>(&mut ctx)?
            .to_buffer::<u64>();
        for offset in chunk_offsets_buf.iter().copied() {
            usize::try_from(offset)
                .map_err(|_| vortex_err!("chunk offset {offset} exceeds usize range"))?;
        }
        let chunk_offsets_usize: Arc<[usize]> = chunk_offsets_buf
            .iter()
            .copied()
            .map(|offset| {
                usize::try_from(offset).vortex_expect("validated chunk offset fits in usize")
            })
            .collect();

        // A bad offset can follow valid spans, so check the whole array before decoding any chunk.
        validate_chunk_offsets(&chunk_offsets_usize, child_count, len)?;

        let mut slots = SmallVec::with_capacity(child_count - WIRE_CHUNKS_CHILD_OFFSET);
        for (idx, (start, end)) in chunk_offsets_usize
            .iter()
            .copied()
            .tuple_windows()
            .enumerate()
        {
            let chunk_len = end - start;
            slots.push(Some(children.get(
                idx + WIRE_CHUNKS_CHILD_OFFSET,
                dtype,
                chunk_len,
            )?));
        }

        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            ChunkedData::with_offsets(chunk_offsets_usize),
            slots,
        ))?
        .into_array())
    }
}
