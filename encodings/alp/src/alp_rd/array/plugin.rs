// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementations for the `vortex.alprd` wire format.
//!
//! [`ALPRD`] reads and writes the `vortex.alprd` wire format directly. [`ALPRDToBitSplitPlugin`]
//! writes in-memory [`ALPRD`] arrays under `vortex.alprd` and deserializes `vortex.alprd` wire
//! payloads into the unified [`BitSplit`] representation (`Dict` + optional `Patched` left part
//! and bit-split right part), while enforcing the exact `vortex.alprd` wire contract. Callers
//! that require in-memory [`ALPRD`] (such as CUDA) opt out by registering [`ALPRD`] for the same
//! wire ID.

use itertools::Itertools;
use prost::Message;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches::Patches;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_bit_split::BitSplit;
use vortex_bit_split::bit_split_id;
use vortex_bit_split::part_ptype;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::ALPRD;
use super::ALPRDArrayExt;
use super::ALPRDArrayOwnedExt;
use super::ALPRDArraySlotsExt;
use super::ALPRDData;
use super::ALPRDDataParts;
use super::ALPRDMetadata;

impl ArrayPlugin for ALPRD {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "ALPRD plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<ALPRD>();
        let dict = array
            .left_parts_dictionary()
            .iter()
            .map(|&i| i as u32)
            .collect::<Vec<_>>();

        let metadata = ALPRDMetadata {
            right_bit_width: array.right_bit_width() as u32,
            dict_len: array.left_parts_dictionary().len() as u32,
            dict,
            left_parts_ptype: array.left_parts().dtype().as_ptype() as i32,
            patches: array
                .left_parts_patches()
                .map(|p| p.to_metadata(array.len(), p.dtype()))
                .transpose()?,
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array.array(),
            metadata,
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
            "ALPRD plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            children,
            ..
        } = parts;
        let metadata = ALPRDMetadata::decode(metadata)?;
        let left_parts_ptype = metadata.get_left_parts_ptype()?;
        if children.len() < 2 {
            vortex_bail!(
                "Expected at least 2 children for ALPRD encoding, found {}",
                children.len()
            );
        }

        // Stored metadata is untrusted: dict_len must stay within the stored entries.
        if metadata.dict_len as usize > metadata.dict.len() {
            vortex_bail!(
                "ALP-RD dictionary length {} exceeds the {} stored entries",
                metadata.dict_len,
                metadata.dict.len()
            );
        }

        let left_parts_dtype = DType::Primitive(left_parts_ptype, dtype.nullability());
        let left_parts = children.get(0, &left_parts_dtype, len)?;
        let left_parts_dictionary: Buffer<u16> = metadata.dict.as_slice()
            [0..metadata.dict_len as usize]
            .iter()
            .map(|&i| {
                u16::try_from(i)
                    .map_err(|_| vortex_err!("left_parts_dictionary code {i} does not fit in u16"))
            })
            .try_collect()?;

        let right_parts_dtype = match &dtype {
            DType::Primitive(PType::F32, _) => {
                DType::Primitive(PType::U32, Nullability::NonNullable)
            }
            DType::Primitive(PType::F64, _) => {
                DType::Primitive(PType::U64, Nullability::NonNullable)
            }
            _ => vortex_bail!("Expected f32 or f64 dtype, got {:?}", dtype),
        };
        let right_parts = children.get(1, &right_parts_dtype, len)?;

        let left_parts_patches = metadata
            .patches
            .map(|p| {
                let patch_len = p.len()?;
                vortex_ensure!(
                    (1..=len).contains(&patch_len),
                    "ALPRD patch count {patch_len} must be in 1..={len}"
                );
                let offset = p.offset()?;
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| vortex_err!("ALPRD patch range overflow"))?;
                let chunk_offsets_dtype = p.chunk_offsets_dtype()?;
                let expected_children = if chunk_offsets_dtype.is_some() { 5 } else { 4 };
                vortex_ensure!(
                    children.len() >= expected_children,
                    "Expected at least {expected_children} children for patched ALPRD encoding, found {}",
                    children.len()
                );
                let indices = children.get(2, &p.indices_dtype()?, patch_len)?;
                let values = children.get(3, &left_parts_dtype.as_nonnullable(), patch_len)?;
                // Files written before ALP-RD stored chunk offsets have no fifth child.
                let chunk_offsets = chunk_offsets_dtype
                    .map(|dtype| {
                        vortex_ensure!(
                            dtype.is_unsigned_int() && !dtype.is_nullable(),
                            "ALPRD patch chunk_offsets dtype must be unsigned non-nullable, got {dtype}"
                        );
                        let expected_chunks =
                            end.div_ceil(PATCH_CHUNK_SIZE) - offset / PATCH_CHUNK_SIZE;
                        let stored_chunks = usize::try_from(p.chunk_offsets_len())?;
                        vortex_ensure_eq!(
                            stored_chunks,
                            expected_chunks,
                            "ALPRD patch chunk_offsets length {stored_chunks} does not match expected chunk count {expected_chunks}"
                        );
                        children.get(4, &dtype, expected_chunks)
                    })
                    .transpose()?;

                Patches::from_metadata(
                    len,
                    &p,
                    indices,
                    values,
                    chunk_offsets,
                    &mut session.create_execution_ctx(),
                )
            })
            .transpose()?;
        let slots = ALPRDData::make_slots(&left_parts, &right_parts, left_parts_patches.as_ref());
        let data = ALPRDData::new(
            left_parts_dictionary,
            u8::try_from(metadata.right_bit_width).map_err(|_| {
                vortex_err!(
                    "right_bit_width {} out of u8 range",
                    metadata.right_bit_width
                )
            })?,
            left_parts_patches,
        );
        Ok(Array::try_from_parts(ArrayParts::new(
            self.clone(),
            dtype.clone(),
            len,
            data,
            slots,
        ))?
        .into_array())
    }
}

/// Plugin for `vortex.alprd` that preserves `vortex.alprd` serialization and deserializes stored
/// `vortex.alprd` arrays into [`BitSplit`].
#[derive(Clone, Debug)]
pub struct ALPRDToBitSplitPlugin;

impl ArrayPlugin for ALPRDToBitSplitPlugin {
    fn id(&self) -> ArrayId {
        VTable::id(&ALPRD)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        ArrayPlugin::serialize(&ALPRD, array, session)
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        let alprd = ArrayPlugin::deserialize(&ALPRD, parts, session)?.downcast::<ALPRD>();
        alprd_to_bit_split(alprd, session)
    }

    fn is_supported_encoding(&self, id: &ArrayId) -> bool {
        *id == bit_split_id()
    }
}

/// Converts a validated [`ALPRD`] array into a serialization-ready [`BitSplit`] tree:
///
/// - slot 0: `Dict(left_parts, dict_values)` narrowed to `part_ptype(left_bit_width)`, wrapped in
///   `Patched` when valid-row exceptions exist. Patches targeting null rows are filtered out so
///   legacy null semantics (including overflowing garbage payloads on null rows) are preserved
///   without introducing lazy `Cast` or `Mask` scalar-function nodes.
/// - slot 1: `right_parts` (materialized as `u16` with null rows zeroed when `f32` has
///   `right_bit_width == 16`).
fn alprd_to_bit_split(alprd: Array<ALPRD>, session: &VortexSession) -> VortexResult<ArrayRef> {
    let dtype = alprd.dtype().clone();
    let len = alprd.len();
    let right_bit_width = alprd.right_bit_width();
    let ALPRDDataParts {
        left_parts,
        left_parts_patches,
        left_parts_dictionary,
        right_parts,
    } = ALPRDArrayOwnedExt::into_data_parts(alprd);

    let float_bits = match dtype.as_ptype() {
        PType::F32 => 32u8,
        PType::F64 => 64u8,
        other => vortex_bail!("Expected f32 or f64 dtype, got {other}"),
    };
    let left_bit_width = float_bits - right_bit_width;
    let left_ptype = part_ptype(left_bit_width)?;
    let right_ptype = part_ptype(right_bit_width)?;

    let dict_values = match left_ptype {
        PType::U8 => {
            let narrowed: Buffer<u8> = left_parts_dictionary
                .iter()
                .map(|&entry| {
                    u8::try_from(entry)
                        .vortex_expect("validated ALP-RD dictionary entry fits in u8")
                })
                .collect();
            PrimitiveArray::new(narrowed, Validity::NonNullable).into_array()
        }
        PType::U16 => {
            PrimitiveArray::new(left_parts_dictionary, Validity::NonNullable).into_array()
        }
        other => {
            vortex_bail!("ALP-RD left part width {left_bit_width} mapped to unexpected {other}")
        }
    };

    let left_validity = left_parts.validity()?;
    let left_dict = DictArray::try_new(left_parts, dict_values)?.into_array();
    let mut ctx = session.create_execution_ctx();
    let mut valid_mask: Option<Mask> = None;

    let left_part = match left_parts_patches {
        None => left_dict,
        Some(patches) => {
            let rows = validate_patch_positions(&patches, len, &mut ctx)?;
            match &left_validity {
                Validity::AllInvalid => left_dict,
                Validity::NonNullable | Validity::AllValid => {
                    let target_validity = if dtype.is_nullable() {
                        Validity::AllValid
                    } else {
                        Validity::NonNullable
                    };
                    let patches = if left_ptype == PType::U16 && !dtype.is_nullable() {
                        patches
                    } else {
                        let values = patches
                            .values()
                            .clone()
                            .execute::<PrimitiveArray>(&mut ctx)?;
                        let array = narrow_patch_values(
                            values.as_slice::<u16>(),
                            left_ptype,
                            target_validity,
                        )?;
                        patches.map_values(|_| Ok(array))?
                    };
                    Patched::from_array_and_patches(left_dict, &patches, &mut ctx)?.into_array()
                }
                Validity::Array(_) => {
                    let mask = left_validity.execute_mask(len, &mut ctx)?;
                    let values = patches
                        .values()
                        .clone()
                        .execute::<PrimitiveArray>(&mut ctx)?;
                    let offset = patches.offset();
                    let mut kept_rows = Vec::new();
                    let mut kept_vals = Vec::new();
                    for (&pos, &val) in rows.iter().zip(values.as_slice::<u16>().iter()) {
                        let row = usize::try_from(pos - offset as u64)?;
                        if mask.value(row) {
                            kept_rows.push(pos);
                            kept_vals.push(val);
                        }
                    }
                    valid_mask = Some(mask);
                    if kept_rows.is_empty() {
                        left_dict
                    } else {
                        let kept_indices =
                            PrimitiveArray::new(Buffer::from(kept_rows), Validity::NonNullable)
                                .into_array();
                        let kept_values =
                            narrow_patch_values(&kept_vals, left_ptype, Validity::AllValid)?;
                        let filtered =
                            Patches::new(len, offset, kept_indices, kept_values, None, &mut ctx)?;
                        Patched::from_array_and_patches(left_dict, &filtered, &mut ctx)?
                            .into_array()
                    }
                }
            }
        }
    };

    let right_part = if right_parts.dtype().as_ptype() == right_ptype {
        right_parts
    } else {
        vortex_ensure!(
            right_parts.dtype().as_ptype() == PType::U32 && right_ptype == PType::U16,
            "Unexpected ALP-RD right-part narrowing from {} to {right_ptype}",
            right_parts.dtype().as_ptype()
        );
        match &left_validity {
            Validity::AllInvalid => ConstantArray::new(Scalar::from(0u16), len).into_array(),
            Validity::NonNullable | Validity::AllValid => {
                let right_prim = right_parts.execute::<PrimitiveArray>(&mut ctx)?;
                let narrowed: Buffer<u16> = right_prim
                    .as_slice::<u32>()
                    .iter()
                    .map(|&word| {
                        u16::try_from(word).map_err(|_| {
                            vortex_err!("ALP-RD right part {word} does not fit in u16")
                        })
                    })
                    .try_collect()?;
                PrimitiveArray::new(narrowed, Validity::NonNullable).into_array()
            }
            Validity::Array(_) => {
                let mask = match valid_mask {
                    Some(mask) => mask,
                    None => left_validity.execute_mask(len, &mut ctx)?,
                };
                let right_prim = right_parts.execute::<PrimitiveArray>(&mut ctx)?;
                let narrowed: Buffer<u16> = right_prim
                    .as_slice::<u32>()
                    .iter()
                    .enumerate()
                    .map(|(row, &word)| {
                        if mask.value(row) {
                            u16::try_from(word).map_err(|_| {
                                vortex_err!("ALP-RD right part {word} does not fit in u16")
                            })
                        } else {
                            Ok(0u16)
                        }
                    })
                    .try_collect()?;
                PrimitiveArray::new(narrowed, Validity::NonNullable).into_array()
            }
        }
    };

    Ok(BitSplit::try_new(
        dtype,
        0,
        [left_bit_width, right_bit_width],
        vec![left_part, right_part],
    )?
    .into_array())
}

fn narrow_patch_values(
    values: &[u16],
    left_ptype: PType,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    match left_ptype {
        PType::U8 => {
            let narrowed: Buffer<u8> = values
                .iter()
                .map(|&val| {
                    u8::try_from(val).map_err(|_| {
                        vortex_err!("ALP-RD left patch value {val} does not fit in u8")
                    })
                })
                .try_collect()?;
            Ok(PrimitiveArray::new(narrowed, validity).into_array())
        }
        PType::U16 => Ok(PrimitiveArray::new(Buffer::copy_from(values), validity).into_array()),
        other => vortex_bail!("ALP-RD left part ptype must be u8 or u16, got {other}"),
    }
}

fn decode_unsigned_u64(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Vec<u64>> {
    let prim = array.clone().execute::<PrimitiveArray>(ctx)?;
    Ok(match prim.ptype() {
        PType::U8 => prim
            .as_slice::<u8>()
            .iter()
            .map(|&v| u64::from(v))
            .collect(),
        PType::U16 => prim
            .as_slice::<u16>()
            .iter()
            .map(|&v| u64::from(v))
            .collect(),
        PType::U32 => prim
            .as_slice::<u32>()
            .iter()
            .map(|&v| u64::from(v))
            .collect(),
        PType::U64 => prim.as_slice::<u64>().to_vec(),
        other => vortex_bail!("Expected unsigned integer ptype, got {other}"),
    })
}

fn validate_patch_positions(
    patches: &Patches,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<u64>> {
    let rows = decode_unsigned_u64(patches.indices(), ctx)?;
    let offset = patches.offset();
    let end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_err!("ALPRD patch range overflow"))?;
    vortex_ensure!(
        rows.is_sorted_by(|a, b| a < b),
        "ALPRD patch indices must be strictly sorted"
    );
    vortex_ensure!(
        rows.first().is_some_and(|&r| r >= offset as u64)
            && rows.last().is_some_and(|&r| r < end as u64),
        "ALPRD patch indices out of bounds for offset {offset} and length {len}"
    );
    if let Some(supplied) = patches.chunk_offsets() {
        vortex_ensure!(
            supplied.dtype().is_unsigned_int() && !supplied.dtype().is_nullable(),
            "ALPRD patch chunk offsets must be unsigned non-nullable"
        );
        let supplied = decode_unsigned_u64(supplied, ctx)?;
        let expected_chunks = end.div_ceil(PATCH_CHUNK_SIZE) - offset / PATCH_CHUNK_SIZE;
        vortex_ensure_eq!(
            supplied.len(),
            expected_chunks,
            "ALPRD patch chunk offsets length {} does not match expected chunk count {}",
            supplied.len(),
            expected_chunks
        );
        let mut position = 0usize;
        let relative_offsets: Vec<u64> = (offset / PATCH_CHUNK_SIZE
            ..end.div_ceil(PATCH_CHUNK_SIZE))
            .map(|chunk| {
                let start = position;
                while position < rows.len()
                    && rows[position] / PATCH_CHUNK_SIZE as u64 == chunk as u64
                {
                    position += 1;
                }
                start as u64
            })
            .collect();
        let skipped = patches.offset_within_chunk().unwrap_or(0) as u64;
        for (&actual, &relative) in supplied.iter().zip(relative_offsets.iter()).skip(1) {
            vortex_ensure!(
                actual
                    .checked_sub(supplied[0])
                    .and_then(|n| n.checked_sub(skipped))
                    == Some(relative),
                "ALPRD patch chunk offset disagrees with patch indices"
            );
        }
    }
    Ok(rows)
}
