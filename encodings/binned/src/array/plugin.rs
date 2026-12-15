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
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::Alignment;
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
}

impl BinnedData {
    fn to_metadata(&self, has_validity: bool) -> BinnedMetadata {
        match &self.bin_table {
            BinTable::Pow2 { .. } => BinnedMetadata {
                offset: self.offset as u32,
                block_size: self.block_size as u32,
                tz: 0,
                lowers: Vec::new(),
                ebits: Vec::new(),
                has_validity,
                features: 0,
                pow2_table: true,
            },
            BinTable::Explicit { lowers, ebits, .. } => BinnedMetadata {
                offset: self.offset as u32,
                block_size: self.block_size as u32,
                tz: u32::from(self.tz),
                lowers: lowers.to_vec(),
                ebits: ebits.to_vec(),
                has_validity,
                features: 0,
                pow2_table: false,
            },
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
        let trimmed = trim_for_wire(view)?;
        let target = trimmed.as_ref().unwrap_or(array);
        let has_validity = view.validity_child().is_some();
        let meta = view.data().to_metadata(has_validity);
        Ok(Some(ArraySerialization::from_array(
            binned_id(),
            target,
            meta.encode_to_vec(),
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
            0,
            "BinnedArray has unsupported feature bits {:#x}",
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
        let bin_ids = children.get(
            0,
            &DType::Primitive(PType::U8, Nullability::NonNullable),
            len,
        )?;
        let validity = if meta.has_validity {
            Validity::Array(children.get(1, &Validity::DTYPE, len)?)
        } else {
            Validity::from(dtype.nullability())
        };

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
                (dtype.as_ptype().bit_width() as u8).saturating_sub(1)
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
        Ok(Binned::try_new(dtype.clone(), len, data, bin_ids, validity)?.into_array())
    }
}

/// Trims both prefix AND suffix of `raw_bits` and rebases `raw_lane_offsets` to start at `0`
/// using the trailing end sentinel. Returns `None` (zero copy) when already tightly trimmed.
fn trim_for_wire(view: vortex_array::ArrayView<'_, Binned>) -> VortexResult<Option<ArrayRef>> {
    let data = view.data();
    if view.is_empty() || data.max_ebits() == 0 {
        return Ok(None);
    }
    let offs_host = data.raw_lane_offsets().try_to_host_sync()?;
    let offs_bytes = offs_host.as_slice();
    let num_entries = offs_bytes.len() / 4;
    if num_entries < 5 {
        return Ok(None);
    }
    let read_u32 = |idx: usize| -> usize {
        u32::from_le_bytes([
            offs_bytes[idx * 4],
            offs_bytes[idx * 4 + 1],
            offs_bytes[idx * 4 + 2],
            offs_bytes[idx * 4 + 3],
        ]) as usize
    };
    let first_off = read_u32(0);
    let end_off = read_u32(num_entries - 1);
    let raw_host = data.raw_bits().try_to_host_sync()?;
    let raw_slice = raw_host.as_slice();
    if first_off == 0 && end_off + 16 == raw_slice.len() {
        return Ok(None);
    }
    vortex_ensure!(
        first_off <= end_off && end_off <= raw_slice.len().saturating_sub(16),
        "BinnedArray invalid raw_lane_offsets range {first_off}..{end_off} for {} raw bytes",
        raw_slice.len()
    );

    let mut new_data = data.clone();
    if first_off != 0 {
        let mut rebased =
            ByteBufferMut::with_capacity_aligned(offs_bytes.len(), Alignment::of::<u32>());
        for idx in 0..num_entries {
            let o = read_u32(idx);
            let rel = o
                .checked_sub(first_off)
                .ok_or_else(|| vortex_err!("BinnedArray non-monotonic offset {o} < {first_off}"))?;
            rebased.extend_from_slice(&u32::try_from(rel)?.to_le_bytes());
        }
        new_data.raw_lane_offsets = BufferHandle::new_host(rebased.freeze());
    }
    new_data.raw_bits = if end_off + 16 == raw_slice.len() {
        data.raw_bits().slice(first_off..raw_slice.len())
    } else {
        // A middle slice must not serialize bytes from the following block as padding.
        let mut trimmed = ByteBufferMut::with_capacity(end_off - first_off + 16);
        trimmed.extend_from_slice(&raw_slice[first_off..end_off]);
        trimmed.extend_from_slice(&[0u8; 16]);
        BufferHandle::new_host(trimmed.freeze())
    };
    Ok(Some(
        Binned::try_new(
            view.dtype().clone(),
            view.len(),
            new_data,
            view.bin_ids().clone(),
            Binned::validity(view)?,
        )?
        .into_array(),
    ))
}

#[cfg(test)]
mod tests;
