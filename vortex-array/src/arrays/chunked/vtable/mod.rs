// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::hash::Hasher;

use itertools::Itertools;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ArrayEq;
use crate::ArrayHash;
use crate::ArrayRef;
use crate::Canonical;
use crate::EqMode;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::IntoArray;
use crate::array::Array;
use crate::array::ArrayId;
use crate::array::ArrayParts;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::array::with_empty_buffers;
use crate::arrays::FixedSizeList;
use crate::arrays::Struct;
use crate::arrays::Variant;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::chunked::ChunkedData;
use crate::arrays::chunked::array::ChunkedSlots;
use crate::arrays::chunked::compute::rules::RULES;
use crate::arrays::chunked::vtable::canonical::ListChunks;
use crate::arrays::chunked::vtable::canonical::swizzle;
use crate::arrays::chunked::vtable::canonical::swizzle_fixed_size_list;
use crate::arrays::chunked::vtable::canonical::swizzle_list;
use crate::arrays::chunked::vtable::canonical::swizzle_struct;
use crate::arrays::chunked::vtable::canonical::swizzle_variant;
use crate::buffer::BufferHandle;
use crate::builders::ArrayBuilder;
use crate::dtype::DType;
mod canonical;
mod operations;
mod plugin;
mod validity;

#[cfg(test)]
pub(super) use plugin::WIRE_CHUNK_OFFSETS_CHILD;

/// A [`Chunked`]-encoded Vortex array.
pub type ChunkedArray = Array<Chunked>;

#[derive(Clone, Debug)]
pub struct Chunked;

fn validate_chunk_offsets(
    offsets: &[usize],
    expected_offset_count: usize,
    array_len: usize,
) -> VortexResult<()> {
    let Some((&first, &last)) = offsets.first().zip(offsets.last()) else {
        vortex_bail!("ChunkedArray must have at least one chunk offset, got 0");
    };

    vortex_ensure_eq!(
        offsets.len(),
        expected_offset_count,
        "ChunkedArray must have one more chunk offset than chunks",
    );
    vortex_ensure_eq!(first, 0, "ChunkedArray offsets must start at zero");
    vortex_ensure_eq!(
        last,
        array_len,
        "ChunkedArray offsets must end at the array length",
    );

    for (idx, (start, end)) in offsets.iter().copied().tuple_windows().enumerate() {
        vortex_ensure!(
            start <= end,
            "ChunkedArray offsets must be nondecreasing, got {start} > {end} for chunk {idx}",
        );
    }

    Ok(())
}

impl ArrayHash for ChunkedData {
    fn array_hash<H: Hasher>(&self, _state: &mut H, _accuracy: EqMode) {
        // Chunk offsets are cached derived data. The chunk slots are authoritative,
        // and ArrayData hashing includes every slot before TypedArrayData.
    }
}

impl ArrayEq for ChunkedData {
    fn array_eq(&self, _other: &Self, _accuracy: EqMode) -> bool {
        // Chunk offsets are cached derived data. The chunk slots are authoritative,
        // and ArrayData equality compares every slot before TypedArrayData.
        true
    }
}

impl VTable for Chunked {
    type TypedArrayData = ChunkedData;

    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.chunked");
        *ID
    }

    fn validate(
        &self,
        data: &ChunkedData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        let cached_offsets = data.chunk_offsets.get();
        if let Some(offsets) = cached_offsets {
            validate_chunk_offsets(offsets, slots.len() + 1, len)?;
        }
        vortex_ensure_eq!(
            data.nchunks,
            slots.len(),
            "ChunkedArray chunk count does not match the number of slots",
        );

        let mut total_len = 0usize;
        for (idx, slot) in slots.iter().enumerate() {
            let Some(chunk) = slot else {
                vortex_bail!("ChunkedArray chunk slot {idx} is missing");
            };
            vortex_ensure_eq!(
                chunk.dtype(),
                dtype,
                "ChunkedArray chunk dtype does not match outer dtype",
            );
            total_len = total_len
                .checked_add(chunk.len())
                .ok_or_else(|| vortex_err!("ChunkedArray total length overflow"))?;
            if let Some(offsets) = cached_offsets {
                vortex_ensure_eq!(
                    offsets[idx + 1],
                    total_len,
                    "ChunkedArray chunk {idx} len does not match cached offsets",
                );
            }
        }

        vortex_ensure_eq!(
            total_len,
            len,
            "ChunkedArray length {len} does not match sum of chunk lengths {total_len}",
        );

        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("ChunkedArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        vortex_panic!("ChunkedArray buffer_name index {idx} out of bounds")
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        // The builder is about to receive one array per chunk, so let any chunk lists it keeps
        // grow once rather than on the way through.
        builder.reserve_chunks(array.nchunks());
        for chunk in array.iter_chunks() {
            chunk.append_to_builder(builder, ctx)?;
        }
        Ok(())
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        ChunkedSlots::slot_name(idx)
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        match array.dtype() {
            DType::Union(..) => {
                vortex_bail!(
                    "TODO(connor)[Union]: canonicalize chunked Union arrays by packing type IDs \
                     and every sparse child along identical chunk boundaries"
                )
            }
            DType::FixedSizeList(..) => swizzle::<FixedSizeList>(array, swizzle_fixed_size_list),
            DType::Struct(..) => swizzle::<Struct>(array, swizzle_struct),
            DType::List(..) => swizzle::<ListChunks>(array, |array| swizzle_list(array, ctx)),
            DType::Variant(..) => swizzle::<Variant>(array, |array| swizzle_variant(array, ctx)),
            // For all other types, use the builder path via AppendChild.
            _ => {
                let slot_idx = array.next_child_slot;
                if slot_idx < array.slots().len() {
                    Ok(ExecutionResult::append_child(
                        array.with_next_child_slot(slot_idx + 1),
                        slot_idx,
                    ))
                } else if slot_idx == ChunkedSlots::CHUNKS_OFFSET {
                    // No chunks at all, so nothing was ever appended and the executor holds no
                    // builder to finish. This array really is empty.
                    Ok(ExecutionResult::done(
                        Canonical::empty(array.dtype()).into_array(),
                    ))
                } else {
                    // Every chunk has gone to the builder, which is what the executor will finish.
                    Ok(ExecutionResult::done_into_builder(array))
                }
            }
        }
    }

    fn reduce(array: ArrayView<'_, Self>) -> VortexResult<Option<ArrayRef>> {
        Ok(match array.nchunks() {
            // Variant has no empty canonical form; canonicalization handles empty variant chunks.
            0 if matches!(array.dtype(), DType::Variant(_)) => None,
            0 => Some(Canonical::empty(array.dtype()).into_array()),
            1 => Some(array.chunk(0).clone()),
            _ => return RULES.evaluate(array),
        })
    }
}
