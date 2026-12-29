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
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Patched;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::patches::Patches;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::validity::Validity;
use vortex_bit_split::BitSplit;
use vortex_bit_split::bit_split_id;
use vortex_bit_split::part_ptype;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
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
                let indices = children.get(2, &p.indices_dtype()?, p.len()?)?;
                let values = children.get(3, &left_parts_dtype.as_nonnullable(), p.len()?)?;
                // Files written before ALP-RD stored chunk offsets have no fifth child.
                let chunk_offsets = p
                    .chunk_offsets_dtype()?
                    .map(|dtype| children.get(4, &dtype, usize::try_from(p.chunk_offsets_len())?))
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

/// Converts a validated [`ALPRD`] array into the equivalent [`BitSplit`] tree:
///
/// - slot 0: `Dict(left_parts, dict_values)` narrowed to `part_ptype(left_bit_width)`, wrapped in
///   `Patched` when exceptions exist (with outer validity masking on nullable inputs so legacy
///   patches at null rows remain null, matching [`ALPRD`]).
/// - slot 1: `right_parts` (lazily cast from `u32` to `u16` only when `f32` has
///   `right_bit_width == 16`).
fn alprd_to_bit_split(alprd: Array<ALPRD>, session: &VortexSession) -> VortexResult<ArrayRef> {
    let dtype = alprd.dtype().clone();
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

    let left_part = match left_parts_patches {
        None => left_dict,
        Some(_) if matches!(left_validity, Validity::AllInvalid) => left_dict,
        Some(patches) => {
            let patches = if left_ptype == PType::U16 {
                patches
            } else {
                patches.map_values(|values| {
                    values.cast(DType::Primitive(left_ptype, Nullability::NonNullable))
                })?
            };
            let mut ctx = session.create_execution_ctx();
            let patched =
                Patched::from_array_and_patches(left_dict, &patches, &mut ctx)?.into_array();
            // `Patched` replaces both value and validity, whereas `ALPRD` keeps `left_parts`'s
            // validity unchanged even if an untrusted wire file patches a null row. Re-masking
            // preserves exact `ALPRD` null semantics without eagerly executing `left_parts`.
            if let Validity::Array(valid_mask) = left_validity {
                MaskFn::try_new(patched, valid_mask)?.into_array()
            } else {
                patched
            }
        }
    };

    let right_part = if right_parts.dtype().as_ptype() == right_ptype {
        right_parts
    } else {
        right_parts.cast(DType::Primitive(right_ptype, Nullability::NonNullable))?
    };

    Ok(BitSplit::try_new(
        dtype,
        0,
        [left_bit_width, right_bit_width],
        vec![left_part, right_part],
    )?
    .into_array())
}
