// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Wire format and [`ArrayPlugin`] implementation for `vortex.bit_split`.
//!
//! A `vortex.bit_split` node carries no buffers. Its parent supplies the primitive [`DType`] and
//! logical length. The protobuf metadata stores `rotate_left` and the ordered list of positive
//! `part_bit_widths` summing to `dtype.ptype().bit_width()`.
//!
//! Child 0 holds the most significant part (after rotating left by `rotate_left`) and carries the
//! array's nullability. Subsequent children hold the remaining parts in most-significant-first
//! order as non-nullable unsigned primitive arrays. Each child's `PType` is the narrowest unsigned
//! integer type fitting its bit width (`part_ptype`).
//!
//! Readers require at least `part_bit_widths.len()` children and ignore trailing children as well
//! as any node buffers, so future additive extensions remain readable under this contract.

use prost::Message as _;
use smallvec::SmallVec;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitLayout;
use crate::layout::INLINE_PARTS;
use crate::layout::part_ptype;
use crate::layout::ptype_bit_width;

/// Wire and in-memory ID for the `vortex.bit_split` encoding.
pub fn bit_split_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.bit_split");
    *ID
}

/// Protobuf wire metadata for `vortex.bit_split`.
#[derive(Clone, prost::Message)]
pub struct BitSplitMetadata {
    /// Number of bits the raw unsigned bit pattern was rotated left before splitting.
    #[prost(uint32, tag = "1")]
    pub rotate_left: u32,
    /// Bit widths of the child parts, ordered most significant first.
    #[prost(uint32, repeated, tag = "2")]
    pub part_bit_widths: Vec<u32>,
}

impl ArrayPlugin for BitSplit {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array.as_opt::<BitSplit>().ok_or_else(|| {
            vortex_err!("BitSplit plugin cannot serialize {}", array.encoding_id())
        })?;
        let metadata = BitSplitMetadata {
            rotate_left: u32::from(view.rotate_left()),
            part_bit_widths: view
                .part_bit_widths()
                .iter()
                .copied()
                .map(u32::from)
                .collect(),
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            bit_split_id(),
            array,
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
            bit_split_id(),
            "BitSplit plugin does not recognize serialized ID"
        );
        let DType::Primitive(ptype, nullability) = parts.dtype else {
            vortex_bail!("bit_split requires a primitive dtype, got {}", parts.dtype);
        };

        // Node buffers and trailing children beyond `part_bit_widths.len()` are ignored as
        // forward-compatible additive extensions.
        let metadata = BitSplitMetadata::decode(parts.metadata)?;
        let total_bits = ptype_bit_width(*ptype);
        vortex_ensure!(
            metadata.rotate_left < u32::from(total_bits),
            "bit_split rotate_left ({}) must be less than {} bit width ({total_bits})",
            metadata.rotate_left,
            ptype
        );
        let rotate_left = u8::try_from(metadata.rotate_left)?;

        let mut widths = SmallVec::<[u8; INLINE_PARTS]>::with_capacity(
            metadata.part_bit_widths.len().min(usize::from(total_bits)),
        );
        vortex_ensure!(
            metadata.part_bit_widths.len() <= usize::from(total_bits),
            "bit_split allows at most {total_bits} parts for {ptype}, got {}",
            metadata.part_bit_widths.len()
        );
        for (idx, &raw_width) in metadata.part_bit_widths.iter().enumerate() {
            let width = u8::try_from(raw_width).map_err(|_| {
                vortex_err!("bit_split part {idx} width ({raw_width}) does not fit in u8")
            })?;
            widths.push(width);
        }

        let layout = BitSplitLayout::try_new(*ptype, rotate_left, widths)?;
        let declared_count = layout.part_count();
        vortex_ensure!(
            parts.children.len() >= declared_count,
            "bit_split expects at least {declared_count} children, got {}",
            parts.children.len()
        );

        let mut children = Vec::with_capacity(declared_count);
        for (idx, &width) in layout.part_bit_widths().iter().enumerate() {
            let child_nullability = if idx == 0 {
                *nullability
            } else {
                Nullability::NonNullable
            };
            let child_dtype = DType::Primitive(part_ptype(width)?, child_nullability);
            children.push(parts.children.get(idx, &child_dtype, parts.len)?);
        }

        Ok(BitSplit::try_new_with_layout(parts.dtype.clone(), layout, children)?.into_array())
    }
}

#[cfg(test)]
mod tests;
