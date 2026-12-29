// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Wire format and [`ArrayPlugin`] implementation for `vortex.bit_split`.
//!
//! A `vortex.bit_split` node carries no buffers. Its parent supplies the logical [`DType`]
//! (primitive or wide `i128`/`i256` decimal) and logical length. The protobuf metadata stores
//! `rotate_left`, the ordered list of `part_bit_widths`, and an optional `first_part_ptype` for
//! narrowed decimal MSPs.
//!
//! Child 0 holds the most significant part and carries the array's nullability. Subsequent
//! children hold the remaining parts in most-significant-first order as non-nullable unsigned
//! primitive arrays.
//!
//! - For primitive dtypes, `first_part_ptype` must be omitted, and each child's `PType` is
//!   `part_ptype(part_bit_widths[i])`.
//! - For wide decimal dtypes, `rotate_left` must be `0`, every width is `64`, remaining children
//!   are `u64`, and child 0 stores the signed MSP (default `i64`, or a narrower signed integer
//!   named by `first_part_ptype` that the reader wraps back in [`WidenArray`]).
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
use vortex_array::arrays::WidenArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::BitSplit;
use crate::BitSplitArrayExt;
use crate::BitSplitArraySlotsExt;
use crate::BitSplitLayout;
use crate::layout::INLINE_PARTS;
use crate::layout::MAX_DECIMAL_LOWER_PARTS;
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
    /// Optional stored signed integer [`PType`] for child 0 when a wide decimal's MSP is stored
    /// narrowed via [`WidenArray`]. Must be omitted for primitive dtypes.
    #[prost(enumeration = "PType", optional, tag = "3")]
    pub first_part_ptype: Option<i32>,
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
        let part_bit_widths = view
            .part_bit_widths()
            .iter()
            .copied()
            .map(u32::from)
            .collect();

        if view.dtype().is_decimal() {
            let stored_first = WidenArray::to_stored_integer(view.first_part());
            let stored_ptype = stored_first.dtype().as_ptype();
            let first_part_ptype = (stored_ptype != PType::I64).then_some(stored_ptype as i32);
            let metadata = BitSplitMetadata {
                rotate_left: u32::from(view.rotate_left()),
                part_bit_widths,
                first_part_ptype,
            }
            .encode_to_vec();
            let mut children = Vec::with_capacity(view.part_count());
            children.push(stored_first);
            children.extend(view.remaining_parts().iter().cloned());
            return Ok(Some(ArraySerialization::new(
                bit_split_id(),
                metadata,
                vec![],
                children,
            )));
        }

        let metadata = BitSplitMetadata {
            rotate_left: u32::from(view.rotate_left()),
            part_bit_widths,
            first_part_ptype: None,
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

        // Node buffers and trailing children beyond `part_bit_widths.len()` are ignored as
        // forward-compatible additive extensions.
        let metadata = BitSplitMetadata::decode(parts.metadata)?;

        match parts.dtype {
            DType::Primitive(ptype, nullability) => {
                vortex_ensure!(
                    metadata.first_part_ptype.is_none(),
                    "bit_split first_part_ptype is only valid for decimal dtypes"
                );
                let total_bits = ptype_bit_width(*ptype);
                vortex_ensure!(
                    metadata.rotate_left < u32::from(total_bits),
                    "bit_split rotate_left ({}) must be less than {} bit width ({total_bits})",
                    metadata.rotate_left,
                    ptype
                );
                let rotate_left = u8::try_from(metadata.rotate_left)?;
                vortex_ensure!(
                    metadata.part_bit_widths.len() <= usize::from(total_bits),
                    "bit_split allows at most {total_bits} parts for {ptype}, got {}",
                    metadata.part_bit_widths.len()
                );

                let widths = parse_widths(&metadata.part_bit_widths)?;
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

                Ok(
                    BitSplit::try_new_with_layout(parts.dtype.clone(), layout, children)?
                        .into_array(),
                )
            }
            DType::Decimal(_, nullability) => {
                vortex_ensure!(
                    metadata.rotate_left == 0,
                    "bit_split over decimal requires rotate_left == 0, got {}",
                    metadata.rotate_left
                );
                let max_parts = 1 + MAX_DECIMAL_LOWER_PARTS;
                vortex_ensure!(
                    metadata.part_bit_widths.len() <= max_parts,
                    "bit_split over decimal allows at most {max_parts} parts, got {}",
                    metadata.part_bit_widths.len()
                );

                let widths = parse_widths(&metadata.part_bit_widths)?;
                let layout = BitSplitLayout::try_new_for_dtype(parts.dtype, 0, widths)?;
                let declared_count = layout.part_count();
                vortex_ensure!(
                    parts.children.len() >= declared_count,
                    "bit_split expects at least {declared_count} children, got {}",
                    parts.children.len()
                );

                let stored_first_ptype = match metadata.first_part_ptype {
                    None => PType::I64,
                    Some(raw) => {
                        let ptype = PType::try_from(raw).map_err(|_| {
                            vortex_err!(
                                "bit_split first_part_ptype must be a valid PType, got {raw}"
                            )
                        })?;
                        vortex_ensure!(
                            ptype.is_signed_int(),
                            "decimal bit_split first_part_ptype must be a signed integer, got {ptype}"
                        );
                        ptype
                    }
                };

                let mut children = Vec::with_capacity(declared_count);
                let stored_first = parts.children.get(
                    0,
                    &DType::Primitive(stored_first_ptype, *nullability),
                    parts.len,
                )?;
                let logical_first = WidenArray::from_stored_integer(
                    stored_first,
                    DType::Primitive(PType::I64, *nullability),
                )?;
                children.push(logical_first);

                let lower_dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
                for idx in 1..declared_count {
                    children.push(parts.children.get(idx, &lower_dtype, parts.len)?);
                }

                Ok(
                    BitSplit::try_new_with_layout(parts.dtype.clone(), layout, children)?
                        .into_array(),
                )
            }
            other => {
                vortex_bail!("bit_split requires a primitive or wide decimal dtype, got {other}")
            }
        }
    }
}

fn parse_widths(raw_widths: &[u32]) -> VortexResult<SmallVec<[u8; INLINE_PARTS]>> {
    let mut widths = SmallVec::with_capacity(raw_widths.len());
    for (idx, &raw_width) in raw_widths.iter().enumerate() {
        let width = u8::try_from(raw_width).map_err(|_| {
            vortex_err!("bit_split part {idx} width ({raw_width}) does not fit in u8")
        })?;
        widths.push(width);
    }
    Ok(widths)
}

#[cfg(test)]
mod tests;
