// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] serialization and deserialization for [`Binned`].

use std::sync::Arc;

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
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use super::BinTable;
use super::Binned;
use super::BinnedArraySlotsExt;
use super::BinnedData;
use super::binned_id;

/// Serialized protobuf metadata for a [`crate::BinnedArray`].
#[derive(Clone, PartialEq, Eq, prost::Message)]
pub struct BinnedMetadata {
    /// Element offset within the first block (`0..block_size`, `0` when empty).
    #[prost(uint32, tag = "1")]
    pub offset: u32,
    /// Rows per independently decodable block (`DEFAULT_BINNED_BLOCK_SIZE` = 8192).
    #[prost(uint32, tag = "2")]
    pub block_size: u32,
    /// `FloatQuant` trailing-zero shift (`0..=52` for f64, `0..=23` for f32, `0..=10` for f16).
    #[prost(uint32, tag = "3")]
    pub tz: u32,
    /// Sorted bin lower bounds in quantized ordered-uint space (`1..=256` entries when
    /// `pow2_table == false`, empty when `pow2_table == true`).
    #[prost(fixed64, repeated, tag = "4")]
    pub lowers: Vec<u64>,
    /// Per-bin extra bit widths (`0..=64`, same length as `lowers`; empty when `pow2_table == true`).
    #[prost(bytes = "vec", tag = "5")]
    pub ebits: Vec<u8>,
    /// Whether child 1 is a serialized validity bitmap array.
    #[prost(bool, tag = "6")]
    pub has_validity: bool,
    /// Forward-compatibility feature bitmask (unknown bits are rejected on read).
    #[prost(uint64, tag = "7")]
    pub features: u64,
    /// When `true`, bins use the implicit power-of-2 table (`0, 1, 2..3, 4..7, ...`) anchored at
    /// `0` instead of explicit `lowers`/`ebits` (valid only for integer dtypes with `tz == 0`).
    #[prost(bool, tag = "8")]
    pub pow2_table: bool,
    /// IDs retained after the logical end to complete the last residual block.
    #[prost(uint32, tag = "9")]
    pub trailing_ids: u32,
}

// The ID child includes rows outside the logical slice to complete the edge blocks.
const PHYSICAL_IDS: u64 = 1;

fn id_features(offset: u32, trailing_ids: u32) -> u64 {
    if offset == 0 && trailing_ids == 0 {
        0
    } else {
        PHYSICAL_IDS
    }
}

impl BinnedData {
    fn to_metadata(&self, has_validity: bool, trailing_ids: u32) -> BinnedMetadata {
        let (lowers, ebits) = match &self.bin_table {
            BinTable::Pow2 { .. } => (Vec::new(), Vec::new()),
            BinTable::Explicit { lowers, ebits, .. } => (lowers.to_vec(), ebits.to_vec()),
        };
        BinnedMetadata {
            offset: self.offset as u32,
            block_size: self.block_size as u32,
            tz: u32::from(self.tz),
            lowers,
            ebits,
            has_validity,
            features: id_features(self.offset as u32, trailing_ids),
            trailing_ids,
            pow2_table: self.is_pow2_table(),
        }
    }
}

impl ArrayPlugin for Binned {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        let view = array
            .as_opt::<Binned>()
            .ok_or_else(|| vortex_err!("Binned plugin cannot serialize {}", array.encoding_id()))?;
        let data = view.data();
        let trailing = view.bin_ids().len() - data.offset() - view.len();
        let meta = data.to_metadata(view.validity_child().is_some(), u32::try_from(trailing)?);
        Ok(Some(ArraySerialization::new(
            binned_id(),
            meta.encode_to_vec(),
            wire_buffers(data)?,
            array.children(),
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            binned_id(),
            "Binned plugin does not recognize serialized ID {}",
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
            matches!(dtype, DType::Primitive(..)),
            "BinnedArray requires a primitive dtype, got {dtype}"
        );
        vortex_ensure_eq!(
            buffers.len(),
            2,
            "BinnedArray expects 2 buffers, got {}",
            buffers.len()
        );

        let meta = BinnedMetadata::decode(metadata)?;
        vortex_ensure_eq!(
            meta.features,
            id_features(meta.offset, meta.trailing_ids),
            "BinnedArray has unsupported or inconsistent feature bits {:#x}",
            meta.features
        );
        vortex_ensure!(
            !meta.has_validity || dtype.is_nullable(),
            "Non-nullable BinnedArray cannot have a validity child"
        );
        let required_children = 1 + usize::from(meta.has_validity);
        vortex_ensure!(
            children.len() >= required_children,
            "BinnedArray expects at least {required_children} children, got {}",
            children.len()
        );

        let tz =
            u8::try_from(meta.tz).map_err(|_| vortex_err!("Binned tz {} overflows u8", meta.tz))?;
        let data = if meta.pow2_table {
            vortex_ensure!(
                dtype.as_ptype().is_int(),
                "BinnedArray with pow2_table requires an integer dtype, got {dtype}"
            );
            vortex_ensure!(
                meta.lowers.is_empty() && meta.ebits.is_empty(),
                "BinnedArray with pow2_table must not carry explicit lowers/ebits"
            );
            vortex_ensure_eq!(tz, 0, "BinnedArray with pow2_table must have tz == 0");
            let max_ebits = if buffers[1].is_empty() {
                0
            } else {
                // The leading one is implicit and signed inputs are nonnegative.
                dtype.as_ptype().bit_width() as u8 - 1 - u8::from(dtype.is_signed_int())
            };
            BinnedData::try_new_pow2(
                meta.offset as usize,
                meta.block_size as usize,
                max_ebits,
                buffers[0].clone(),
                buffers[1].clone(),
            )?
        } else {
            BinnedData::try_new(
                meta.offset as usize,
                meta.block_size as usize,
                tz,
                Arc::from(meta.lowers),
                Arc::from(meta.ebits),
                buffers[0].clone(),
                buffers[1].clone(),
            )?
        };
        data.validate_buffers(len)?;
        let end = data
            .offset()
            .checked_add(len)
            .ok_or_else(|| vortex_err!("Binned row range overflow"))?;
        let ids_len = end
            .checked_add(meta.trailing_ids as usize)
            .ok_or_else(|| vortex_err!("Binned ID count overflow"))?;
        vortex_ensure!(
            ids_len.div_ceil(data.block_size()) == end.div_ceil(data.block_size())
                && (len != 0 || ids_len == 0),
            "Binned IDs must cover the logical rows without extra blocks"
        );

        let bin_ids = children.get(
            0,
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            ids_len,
        )?;
        let validity = if meta.has_validity {
            Validity::Array(children.get(1, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };
        Ok(Binned::try_new(dtype.clone(), len, data, bin_ids, validity)?.into_array())
    }
}

/// A sliced view retains the full residual payload. Only write the blocks between the
/// first lane offset and the end sentinel, with offsets relative to the first byte.
fn wire_buffers(data: &BinnedData) -> VortexResult<Vec<ByteBuffer>> {
    const PADDING: usize = 16;
    let offsets = data.raw_lane_offsets().try_to_host_sync()?;
    let bits = data.raw_bits().try_to_host_sync()?;
    let (entries, _) = offsets.as_slice().as_chunks::<4>();
    let (Some(&first), Some(&last)) = (entries.first(), entries.last()) else {
        // Empty arrays and tables without residuals have no offsets or payload.
        return Ok(vec![offsets, bits]);
    };
    let first = u32::from_le_bytes(first);
    let start = first as usize;
    let end = u32::from_le_bytes(last) as usize;
    vortex_ensure!(
        start <= end && end <= bits.len().saturating_sub(PADDING),
        "Invalid Binned residual range {start}..{end} for {} bytes",
        bits.len()
    );
    let offsets = if start == 0 {
        offsets
    } else {
        let mut rebased =
            ByteBufferMut::with_capacity_aligned(offsets.len(), Alignment::of::<u32>());
        for &entry in entries {
            let offset = u32::from_le_bytes(entry)
                .checked_sub(first)
                .ok_or_else(|| vortex_err!("Binned lane offset precedes the first block"))?;
            rebased.extend_from_slice(&offset.to_le_bytes());
        }
        rebased.freeze()
    };
    let bits = if end + PADDING < bits.len() {
        // Bytes from the next block must never become padding on the wire.
        let mut trimmed = ByteBufferMut::with_capacity(end - start + PADDING);
        trimmed.extend_from_slice(&bits[start..end]);
        trimmed.extend_from_slice(&[0; PADDING]);
        trimmed.freeze()
    } else if start != 0 {
        // Residual streams start at arbitrary byte offsets, even in an aligned buffer.
        bits.slice_unaligned(start..)
    } else {
        bits
    };
    Ok(vec![offsets, bits])
}

#[cfg(test)]
mod tests;
