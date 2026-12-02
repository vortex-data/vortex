// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`ALP`], which reads and writes the `vortex.alp` form.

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
use vortex_array::patches::Patches;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::ALP;
use super::ALPArrayExt;
use super::ALPData;
use super::ALPMetadata;
use crate::alp::Exponents;

impl ArrayPlugin for ALP {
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
            "ALP plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<ALP>();
        let exponents = array.exponents();
        let metadata = ALPMetadata {
            exp_e: exponents.e as u32,
            exp_f: exponents.f as u32,
            patches: array
                .patches()
                .map(|p| p.to_metadata(array.len(), array.dtype()))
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
            "ALP plugin does not recognize the serialized ID",
        );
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
            self.clone(),
            dtype.clone(),
            len,
            data,
            slots,
        ))?
        .into_array())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::patches::Patches;
    use vortex_array::serde::SerializeOptions;
    use vortex_array::serde::SerializedArray;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::ALP;
    use crate::alp::Exponents;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    /// Regression test for #12596: a corrupted file gave an ALP array unsorted patch indices,
    /// which panicked in a debug assertion instead of failing to decode.
    #[test]
    fn test_deserialize_rejects_unsorted_patch_indices() -> VortexResult<()> {
        // SAFETY: deliberately violates the sorted-indices invariant to model corrupted input.
        let patches = unsafe {
            Patches::new_unchecked(
                4,
                0,
                buffer![2u32, 1].into_array(),
                buffer![0.5f64, 0.25].into_array(),
                None,
                None,
            )
        };
        let array = ALP::new(
            buffer![1i64, 2, 3, 4].into_array(),
            Exponents { e: 0, f: 0 },
            Some(patches),
        )
        .into_array();

        let context = ArrayContext::empty();
        let mut bytes = ByteBufferMut::empty();
        for buffer in array.serialize(&context, &SESSION, &SerializeOptions::default())? {
            bytes.extend_from_slice(buffer.as_ref());
        }
        let error = SerializedArray::try_from(bytes.freeze())?
            .decode(
                array.dtype(),
                array.len(),
                &ReadContext::new(context.to_ids()),
                &SESSION,
            )
            .expect_err("unsorted patch indices must be rejected");
        assert!(
            error
                .to_string()
                .contains("Patch indices must be strictly increasing"),
            "{error}"
        );
        Ok(())
    }
}
