// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`ALP`], which reads and writes both the frozen `vortex.alp`
//! form (classic power-of-10 exponents) and the `vortex.float_mult` form (arbitrary float
//! multiplier).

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
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::patches::Patches;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use super::ALP;
use super::ALPArrayExt;
use super::ALPData;
use super::ALPMetadata;
use super::ALPScale;
use super::FloatMultMetadata;
use crate::alp::Exponents;

/// The serialized ID for arbitrary-multiplier ALP arrays (`vortex.float_mult`).
pub fn float_mult_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.float_mult");
    *ID
}

impl ArrayPlugin for ALP {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn read_ids(&self) -> Vec<ArrayId> {
        vec![VTable::id(self), float_mult_id()]
    }

    fn write_ids(&self) -> Vec<ArrayId> {
        vec![VTable::id(self), float_mult_id()]
    }

    fn serialized_id(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArrayId>> {
        let view = array.as_opt::<ALP>().ok_or_else(|| {
            vortex_err!(
                "ALP plugin cannot serialize an array of another encoding: {}",
                array.encoding_id()
            )
        })?;
        let id = match view.scale() {
            ALPScale::Exponents(_) => VTable::id(self),
            ALPScale::Multiplier(_) => float_mult_id(),
        };
        Ok(Some(id))
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "ALP plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<ALP>();
        let patches = array
            .patches()
            .map(|p| p.to_metadata(array.len(), array.dtype()))
            .transpose()?;

        match array.scale() {
            ALPScale::Exponents(exponents) => {
                let metadata = ALPMetadata {
                    exp_e: exponents.e as u32,
                    exp_f: exponents.f as u32,
                    patches,
                }
                .encode_to_vec();
                Ok(Some(ArraySerialization::from_array(
                    VTable::id(self),
                    array.array(),
                    metadata,
                )))
            }
            ALPScale::Multiplier(multiplier_bits) => {
                let metadata = FloatMultMetadata {
                    multiplier_bits,
                    patches,
                }
                .encode_to_vec();
                Ok(Some(ArraySerialization::from_array(
                    float_mult_id(),
                    array.array(),
                    metadata,
                )))
            }
        }
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        if parts.serialized_id == VTable::id(self) {
            deserialize_v1(self, parts, session)
        } else if parts.serialized_id == float_mult_id() {
            deserialize_float_mult(self, parts, session)
        } else {
            vortex_bail!(
                "ALP plugin does not recognize the serialized ID {}",
                parts.serialized_id
            )
        }
    }
}

fn deserialize_v1(
    plugin: &ALP,
    parts: ArrayDeserialization<'_>,
    session: &VortexSession,
) -> VortexResult<ArrayRef> {
    let ArrayDeserialization {
        dtype,
        len,
        metadata,
        children,
        ..
    } = parts;
    let metadata = ALPMetadata::decode(metadata)?;
    let encoded_ptype = match &dtype {
        DType::Primitive(PType::F32, n) => DType::Primitive(PType::I32, *n),
        DType::Primitive(PType::F64, n) => DType::Primitive(PType::I64, *n),
        d => vortex_bail!("expected type: f32 or f64 but instead got {}", d),
    };
    let encoded = children.get(0, &encoded_ptype, len)?;

    let patches = metadata
        .patches
        .map(|p| {
            let indices = children.get(1, &p.indices_dtype()?, p.len()?)?;
            let values = children.get(2, dtype, p.len()?)?;
            let chunk_offsets = p
                .chunk_offsets_dtype()?
                .map(|dtype| children.get(3, &dtype, usize::try_from(p.chunk_offsets_len())?))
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

    let slots = ALPData::make_slots(&encoded, patches.as_ref());
    let data = ALPData::new(
        Exponents {
            e: u8::try_from(metadata.exp_e)?,
            f: u8::try_from(metadata.exp_f)?,
        },
        patches,
    );
    Ok(Array::try_from_parts(ArrayParts::new(
        plugin.clone(),
        dtype.clone(),
        len,
        data,
        slots,
    ))?
    .into_array())
}

fn deserialize_float_mult(
    plugin: &ALP,
    parts: ArrayDeserialization<'_>,
    session: &VortexSession,
) -> VortexResult<ArrayRef> {
    let ArrayDeserialization {
        dtype,
        len,
        metadata,
        buffers,
        children,
        ..
    } = parts;

    vortex_ensure!(
        buffers.is_empty(),
        "vortex.float_mult expects 0 buffers, got {}",
        buffers.len()
    );

    let metadata = FloatMultMetadata::decode(metadata)?;

    let encoded_dtype = match &dtype {
        DType::Primitive(PType::F32, n) => {
            let bits32 = u32::try_from(metadata.multiplier_bits).map_err(|_| {
                vortex_err!(
                    "vortex.float_mult f32 multiplier_bits out of u32 range: {}",
                    metadata.multiplier_bits
                )
            })?;
            let multiplier = f32::from_bits(bits32);
            vortex_ensure!(
                multiplier.is_finite() && multiplier != 0.0,
                "vortex.float_mult f32 multiplier must be finite and nonzero, got {multiplier}"
            );
            DType::Primitive(PType::I32, *n)
        }
        DType::Primitive(PType::F64, n) => {
            let multiplier = f64::from_bits(metadata.multiplier_bits);
            vortex_ensure!(
                multiplier.is_finite() && multiplier != 0.0,
                "vortex.float_mult f64 multiplier must be finite and nonzero, got {multiplier}"
            );
            DType::Primitive(PType::I64, *n)
        }
        d => vortex_bail!("vortex.float_mult expected type f32 or f64, got {}", d),
    };

    let patch_children = match &metadata.patches {
        None => 0,
        Some(p) => {
            let patches_len = p.len()?;
            vortex_ensure!(
                patches_len > 0 && patches_len <= len,
                "vortex.float_mult patch count must be in 1..={len}, got {patches_len}"
            );
            p.indices_dtype()?;
            match p.chunk_offsets_dtype()? {
                None => 2,
                Some(chunk_offsets_dtype) => {
                    vortex_ensure!(
                        chunk_offsets_dtype.is_unsigned_int(),
                        "vortex.float_mult patch chunk offsets must be unsigned integers, got \
                         {chunk_offsets_dtype}"
                    );
                    let chunk_offsets_len = usize::try_from(p.chunk_offsets_len())?;
                    let max_chunks = len.div_ceil(PATCH_CHUNK_SIZE) + 1;
                    vortex_ensure!(
                        chunk_offsets_len > 0 && chunk_offsets_len <= max_chunks,
                        "vortex.float_mult patch chunk offsets length must be in 1..={max_chunks}, \
                         got {chunk_offsets_len}"
                    );
                    3
                }
            }
        }
    };

    let required_children = 1 + patch_children;
    vortex_ensure!(
        children.len() >= required_children,
        "vortex.float_mult expects at least {required_children} children, got {}",
        children.len()
    );

    let encoded = children.get(0, &encoded_dtype, len)?;

    let patches = metadata
        .patches
        .map(|p| {
            let indices = children.get(1, &p.indices_dtype()?, p.len()?)?;
            let values = children.get(2, dtype, p.len()?)?;
            let chunk_offsets = p
                .chunk_offsets_dtype()?
                .map(|dtype| children.get(3, &dtype, usize::try_from(p.chunk_offsets_len())?))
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

    let slots = ALPData::make_slots(&encoded, patches.as_ref());
    let data = ALPData::new_with_scale(ALPScale::Multiplier(metadata.multiplier_bits), patches);
    Ok(Array::try_from_parts(ArrayParts::new(
        plugin.clone(),
        dtype.clone(),
        len,
        data,
        slots,
    ))?
    .into_array())
}
