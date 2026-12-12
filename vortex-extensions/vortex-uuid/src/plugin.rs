// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Wire plugin for `vortex.uuid` with backward-compatible reads and edition-gated legacy writes
//! for `FixedSizeList(u8)[16]` storage.

use std::sync::Arc;

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::VTable;
use vortex_array::arrays::FixedSizeBinary;
use vortex_array::arrays::FixedSizeList;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Claims;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtPlugin;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::proto::scalar as pb;
use vortex_array::proto::scalar::scalar_value::Kind;
use vortex_array::scalar::PValue;
use vortex_array::scalar::ScalarValue;
use vortex_array::serde::ArrayChildren;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use crate::Uuid;
use crate::UuidMetadata;
use crate::vtable::UUID_BYTE_LEN;
use crate::vtable::UUID_BYTE_LEN_U32;
use crate::vtable::check_version;

/// The [`ExtPlugin`] registered for `vortex.uuid`.
///
/// Accepts both canonical `FixedSizeBinary(16)` and legacy `FixedSizeList(u8)[16]` wire formats
/// on read (upgrading legacy storage to `FixedSizeBinary(16)`), and downgrades writes to
/// `FixedSizeList(u8)[16]` under editions that do not yet permit `vortex.fixed_size_binary`.
#[derive(Clone, Debug, Default)]
pub struct UuidPlugin;

/// Internal `ExtVTable` for writing `vortex.uuid` with legacy `FixedSizeList(u8)[16]` storage.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct LegacyUuid;

impl ExtVTable for LegacyUuid {
    type Metadata = UuidMetadata;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = uuid::Uuid;

    fn id(&self) -> ExtId {
        ExtVTable::id(&Uuid)
    }

    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Uuid.serialize_metadata(metadata)
    }

    fn deserialize_metadata(&self, bytes: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Uuid.deserialize_metadata(bytes)
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        legacy_storage_dtype(Nullability::NonNullable)
    }

    fn claims(metadata: &Self::Metadata) -> Claims {
        Uuid::claims(metadata)
    }

    fn unpack_native<'a>(
        ext_dtype: &ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let parsed = uuid::Uuid::from_bytes(extract_legacy_bytes(storage_value)?);
        check_version(parsed, ext_dtype.metadata())?;
        Ok(parsed)
    }
}

/// Returns the legacy `FixedSizeList(u8)[16]` storage dtype with `nullability`.
fn legacy_storage_dtype(nullability: Nullability) -> DType {
    DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        UUID_BYTE_LEN_U32,
        nullability,
    )
}

/// Returns whether `dtype` is the legacy `FixedSizeList(u8)[16]` storage layout.
fn is_legacy_storage_dtype(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::FixedSizeList(element_dtype, size, _)
            if *size == UUID_BYTE_LEN_U32
                && matches!(
                    element_dtype.as_ref(),
                    DType::Primitive(PType::U8, Nullability::NonNullable)
                )
    )
}

/// Extracts 16 non-null `u8` bytes from a legacy `FixedSizeList(u8)[16]` scalar value.
fn extract_legacy_bytes(storage_value: &ScalarValue) -> VortexResult<[u8; UUID_BYTE_LEN]> {
    let elements = storage_value.as_list();
    vortex_ensure_eq!(
        elements.len(),
        UUID_BYTE_LEN,
        "UUID scalar byte length mismatch"
    );

    let mut bytes = [0u8; UUID_BYTE_LEN];
    for (i, elem) in elements.iter().enumerate() {
        let Some(scalar_value) = elem else {
            vortex_bail!("UUID byte at index {i} must not be null");
        };
        let PValue::U8(b) = scalar_value.as_primitive() else {
            vortex_bail!("UUID byte at index {i} must be U8");
        };
        bytes[i] = *b;
    }
    Ok(bytes)
}

impl ExtPlugin for UuidPlugin {
    fn id(&self) -> ExtId {
        ExtVTable::id(&Uuid)
    }

    fn deserialize(&self, data: &[u8], storage_dtype: DType) -> VortexResult<ExtDTypeRef> {
        let metadata = Uuid.deserialize_metadata(data)?;
        let nullability = storage_dtype.nullability();

        let is_current = matches!(
            storage_dtype,
            DType::FixedSizeBinary(width, _) if width == UUID_BYTE_LEN_U32
        );
        if !is_current && !is_legacy_storage_dtype(&storage_dtype) {
            let expected = Uuid::storage_dtype(&metadata).with_nullability(nullability);
            vortex_bail!(
                "{} storage must be {expected}, got {storage_dtype}",
                self.id()
            );
        }

        Ok(ExtDType::try_with_vtable(Uuid, metadata, nullability)?.erased())
    }

    fn deserialize_storage(
        &self,
        ext_dtype: &ExtDTypeRef,
        children: &dyn ArrayChildren,
        len: usize,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        match children.get(0, ext_dtype.storage_dtype(), len) {
            Ok(storage) => Ok(storage),
            Err(fsb_err) => {
                let legacy_dtype = legacy_storage_dtype(ext_dtype.nullability());
                match children.get(0, &legacy_dtype, len) {
                    Ok(legacy_storage) => legacy_storage
                        .cast(ext_dtype.storage_dtype().clone())?
                        .optimize_ctx(session),
                    Err(_) => Err(fsb_err),
                }
            }
        }
    }

    fn deserialize_scalar(
        &self,
        ext_dtype: &ExtDTypeRef,
        value: &pb::ScalarValue,
        session: &VortexSession,
    ) -> VortexResult<Option<ScalarValue>> {
        if let Some(Kind::ListValue(list)) = &value.kind {
            vortex_ensure_eq!(
                list.values.len(),
                UUID_BYTE_LEN,
                "Legacy UUID scalar byte length mismatch"
            );
            let element_dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
            let mut bytes = [0u8; UUID_BYTE_LEN];
            for (i, elem) in list.values.iter().enumerate() {
                let Some(ScalarValue::Primitive(PValue::U8(b))) =
                    ScalarValue::from_proto(elem, &element_dtype, session)?
                else {
                    vortex_bail!("Legacy UUID byte at index {i} must be a non-null U8");
                };
                bytes[i] = b;
            }
            return Ok(Some(ScalarValue::Binary(ByteBuffer::copy_from(bytes))));
        }

        ScalarValue::from_proto(value, ext_dtype.storage_dtype(), session)
    }

    fn downgrade_dtype(
        &self,
        ext_dtype: &ExtDTypeRef,
        permits_array: &dyn Fn(&ArrayId) -> bool,
    ) -> VortexResult<Option<ExtDTypeRef>> {
        if permits_array(&FixedSizeBinary.id()) || !permits_array(&FixedSizeList.id()) {
            return Ok(None);
        }
        let Some(metadata) = ext_dtype.metadata_opt::<Uuid>() else {
            return Ok(None);
        };
        Ok(Some(
            ExtDType::<LegacyUuid>::try_new(metadata.clone(), ext_dtype.nullability())?.erased(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use uuid::Version;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::MaskedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::session::DTypeSessionExt;
    use vortex_array::proto::dtype::DType as PbDType;
    use vortex_array::scalar::Scalar;
    use vortex_array::serde::SerializeOptions;
    use vortex_array::serde::SerializedArray;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::stats::StatsProvider;
    use vortex_array::validity::Validity;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::vortex_err;
    use vortex_session::registry::ReadContext;

    use super::*;

    const UUID_A: [u8; 16] = [
        0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44, 0x00,
        0x00,
    ];
    const UUID_B: [u8; 16] = [
        0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x41, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30,
        0xc8,
    ];

    fn reader_session() -> VortexSession {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    }

    fn legacy_fsl_storage(rows: &[Option<[u8; 16]>], nullable: bool) -> VortexResult<ArrayRef> {
        let flat_bytes: Vec<u8> = rows
            .iter()
            .flat_map(|row| row.unwrap_or([0u8; 16]))
            .collect();
        let validity = if nullable {
            Validity::from_iter(rows.iter().map(Option::is_some))
        } else {
            Validity::NonNullable
        };
        Ok(FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(flat_bytes).into_array(),
            UUID_BYTE_LEN_U32,
            validity,
            rows.len(),
        )?
        .into_array())
    }

    fn legacy_fsl_scalar(bytes: [u8; 16]) -> Scalar {
        Scalar::fixed_size_list(
            DType::Primitive(PType::U8, Nullability::NonNullable),
            bytes
                .into_iter()
                .map(|b| Scalar::primitive(b, Nullability::NonNullable))
                .collect(),
            Nullability::NonNullable,
        )
    }

    fn expected_fsb_uuid(
        rows: &[Option<[u8; 16]>],
        metadata: UuidMetadata,
        nullable: bool,
    ) -> VortexResult<ArrayRef> {
        let storage = if nullable {
            FixedSizeBinaryArray::from_option_iter(
                rows.iter().map(Option::as_ref),
                UUID_BYTE_LEN_U32,
            )
            .into_array()
        } else {
            FixedSizeBinaryArray::from_iter(
                rows.iter().map(|row| row.unwrap_or([0u8; 16])),
                UUID_BYTE_LEN_U32,
            )
            .into_array()
        };
        let ext_dtype = ExtDType::<Uuid>::try_new(metadata, nullable.into())?.erased();
        Ok(ExtensionArray::try_new(ext_dtype, storage)?.into_array())
    }

    fn roundtrip_legacy_array(legacy_array: &ArrayRef) -> VortexResult<ArrayRef> {
        let writer = VortexSession::empty();
        writer.dtypes().register(LegacyUuid);
        let reader = reader_session();

        let pb_dtype = PbDType::try_from(legacy_array.dtype())?;
        let upgraded_dtype = DType::from_proto(&pb_dtype, &reader)?;

        let array_ctx = ArrayContext::empty();
        let buffers = legacy_array.serialize(&array_ctx, &writer, &SerializeOptions::default())?;
        let mut concat = ByteBufferMut::empty();
        for buf in buffers {
            concat.extend_from_slice(buf.as_ref());
        }
        SerializedArray::try_from(concat.freeze())?.decode(
            &upgraded_dtype,
            legacy_array.len(),
            &ReadContext::new(array_ctx.to_ids()),
            &reader,
        )
    }

    #[rstest]
    #[case::current_non_nullable(DType::FixedSizeBinary(16, Nullability::NonNullable), false)]
    #[case::current_nullable(DType::FixedSizeBinary(16, Nullability::Nullable), true)]
    #[case::legacy_non_nullable(legacy_storage_dtype(Nullability::NonNullable), false)]
    #[case::legacy_nullable(legacy_storage_dtype(Nullability::Nullable), true)]
    fn deserialize_accepts_current_and_legacy_storage(
        #[case] wire_storage: DType,
        #[case] expected_nullable: bool,
    ) -> VortexResult<()> {
        let metadata = UuidMetadata {
            version: Some(Version::Random),
        };
        let deserialized =
            UuidPlugin.deserialize(&Uuid.serialize_metadata(&metadata)?, wire_storage)?;
        let expected = ExtDType::<Uuid>::try_new(metadata, expected_nullable.into())?.erased();
        assert_eq!(deserialized, expected);
        assert_eq!(
            deserialized.storage_dtype(),
            &DType::FixedSizeBinary(16, expected_nullable.into())
        );
        Ok(())
    }

    #[rstest]
    #[case::wrong_fsb_width(DType::FixedSizeBinary(8, Nullability::NonNullable))]
    #[case::wrong_fsl_size(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        8,
        Nullability::NonNullable,
    ))]
    #[case::wrong_fsl_element(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U64, Nullability::NonNullable)),
        16,
        Nullability::NonNullable,
    ))]
    #[case::nullable_fsl_element(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::Nullable)),
        16,
        Nullability::NonNullable,
    ))]
    #[case::plain_binary(DType::Binary(Nullability::Nullable))]
    fn deserialize_rejects_invalid_storage(#[case] wire_storage: DType) {
        let err = UuidPlugin
            .deserialize(&[], wire_storage)
            .expect_err("invalid storage must be rejected");
        assert!(
            err.to_string()
                .contains("vortex.uuid storage must be fixed_size_binary[16]"),
            "unexpected error: {err}"
        );
    }

    #[rstest]
    #[case::non_nullable(false, None)]
    #[case::nullable(true, None)]
    #[case::versioned(true, Some(Version::Random))]
    fn upgrade_legacy_fsl_storage(
        #[case] nullable: bool,
        #[case] version: Option<Version>,
    ) -> VortexResult<()> {
        let rows = if nullable {
            vec![Some(UUID_A), None, Some(UUID_B)]
        } else {
            vec![Some(UUID_A), Some(UUID_B)]
        };
        let metadata = UuidMetadata { version };
        let legacy_dtype =
            ExtDType::<LegacyUuid>::try_new(metadata.clone(), nullable.into())?.erased();
        let legacy_array =
            ExtensionArray::try_new(legacy_dtype, legacy_fsl_storage(&rows, nullable)?)?
                .into_array();

        let decoded = roundtrip_legacy_array(&legacy_array)?;
        let expected = expected_fsb_uuid(&rows, metadata, nullable)?;
        assert_eq!(decoded.dtype(), expected.dtype());
        assert_arrays_eq!(
            decoded,
            expected,
            &mut reader_session().create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn upgrade_legacy_wrapper_encodings() -> VortexResult<()> {
        let mut ctx = reader_session().create_execution_ctx();
        let legacy_nullable =
            ExtDType::<LegacyUuid>::try_new(UuidMetadata::default(), Nullability::Nullable)?
                .erased();
        let legacy_non_nullable =
            ExtDType::<LegacyUuid>::try_new(UuidMetadata::default(), Nullability::NonNullable)?
                .erased();

        let legacy_scalar = legacy_fsl_scalar(UUID_A);
        let expected_const = expected_fsb_uuid(
            &[Some(UUID_A), Some(UUID_A)],
            UuidMetadata::default(),
            false,
        )?;
        let expected_null = expected_fsb_uuid(&[None, None], UuidMetadata::default(), true)?;

        let cases: Vec<(ArrayRef, ArrayRef)> = vec![
            (
                ExtensionArray::try_new(
                    legacy_non_nullable.clone(),
                    ConstantArray::new(legacy_scalar.clone(), 2).into_array(),
                )?
                .into_array(),
                expected_const.clone(),
            ),
            (
                ConstantArray::new(
                    Scalar::extension_ref(legacy_non_nullable.clone(), legacy_scalar),
                    2,
                )
                .into_array(),
                expected_const,
            ),
            (
                ExtensionArray::try_new(
                    legacy_nullable.clone(),
                    ConstantArray::new(
                        Scalar::null(legacy_storage_dtype(Nullability::Nullable)),
                        2,
                    )
                    .into_array(),
                )?
                .into_array(),
                expected_null.clone(),
            ),
            (
                ConstantArray::new(Scalar::null(DType::Extension(legacy_nullable.clone())), 2)
                    .into_array(),
                expected_null,
            ),
            (
                ExtensionArray::try_new(
                    legacy_non_nullable.clone(),
                    DictArray::try_new(
                        buffer![1u32, 0, 1].into_array(),
                        legacy_fsl_storage(&[Some(UUID_A), Some(UUID_B)], false)?,
                    )?
                    .into_array(),
                )?
                .into_array(),
                expected_fsb_uuid(
                    &[Some(UUID_B), Some(UUID_A), Some(UUID_B)],
                    UuidMetadata::default(),
                    false,
                )?,
            ),
            (
                ExtensionArray::try_new(
                    legacy_nullable,
                    MaskedArray::try_new(
                        legacy_fsl_storage(&[Some(UUID_A), Some(UUID_B)], false)?,
                        Validity::from_iter([true, false]),
                        &mut ctx,
                    )?
                    .into_array(),
                )?
                .into_array(),
                expected_fsb_uuid(&[Some(UUID_A), None], UuidMetadata::default(), true)?,
            ),
            (
                ExtensionArray::try_new(
                    legacy_non_nullable,
                    RunEnd::try_new(
                        buffer![2u32, 3].into_array(),
                        legacy_fsl_storage(&[Some(UUID_A), Some(UUID_B)], false)?,
                        &mut ctx,
                    )?
                    .into_array(),
                )?
                .into_array(),
                expected_fsb_uuid(
                    &[Some(UUID_A), Some(UUID_A), Some(UUID_B)],
                    UuidMetadata::default(),
                    false,
                )?,
            ),
        ];

        for (legacy_array, expected) in cases {
            assert_arrays_eq!(roundtrip_legacy_array(&legacy_array)?, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn upgrade_legacy_array_stats_and_proto_scalar() -> VortexResult<()> {
        let reader = reader_session();
        let legacy_dtype =
            ExtDType::<LegacyUuid>::try_new(UuidMetadata::default(), Nullability::NonNullable)?
                .erased();
        let expected_dtype =
            ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::NonNullable)?.erased();
        let legacy_min = legacy_fsl_scalar(UUID_A);
        let legacy_max = legacy_fsl_scalar(UUID_B);
        let expected_min = Scalar::extension_ref(
            expected_dtype.clone(),
            Scalar::fixed_size_binary(ByteBuffer::copy_from(UUID_A), Nullability::NonNullable),
        );
        let expected_max = Scalar::extension_ref(
            expected_dtype,
            Scalar::fixed_size_binary(ByteBuffer::copy_from(UUID_B), Nullability::NonNullable),
        );

        let pb_scalar =
            Scalar::extension_ref(legacy_dtype.clone(), legacy_min.clone()).to_proto()?;
        assert_eq!(Scalar::from_proto(&pb_scalar, &reader)?, expected_min);

        let legacy_array = ExtensionArray::try_new(
            legacy_dtype,
            legacy_fsl_storage(&[Some(UUID_A), Some(UUID_B)], false)?,
        )?
        .into_array();
        legacy_array.statistics().set(
            Stat::Min,
            Precision::Exact(legacy_min.into_value().ok_or_else(|| vortex_err!("min"))?),
        );
        legacy_array.statistics().set(
            Stat::Max,
            Precision::Exact(legacy_max.into_value().ok_or_else(|| vortex_err!("max"))?),
        );

        let decoded = roundtrip_legacy_array(&legacy_array)?;
        assert_eq!(
            decoded.statistics().get(Stat::Min).as_exact(),
            Some(expected_min)
        );
        assert_eq!(
            decoded.statistics().get(Stat::Max).as_exact(),
            Some(expected_max)
        );
        Ok(())
    }

    #[rstest]
    #[case::short_list(vec![pb::ScalarValue { kind: Some(Kind::Uint64Value(1)) }; 8])]
    #[case::out_of_range(vec![pb::ScalarValue { kind: Some(Kind::Uint64Value(300)) }; 16])]
    #[case::null_elem(vec![pb::ScalarValue { kind: Some(Kind::NullValue(0)) }; 16])]
    fn deserialize_scalar_rejects_invalid_legacy_list(
        #[case] values: Vec<pb::ScalarValue>,
    ) -> VortexResult<()> {
        let reader = reader_session();
        let ext_dtype =
            ExtDType::<Uuid>::try_new(UuidMetadata::default(), Nullability::Nullable)?.erased();
        let invalid = pb::ScalarValue {
            kind: Some(Kind::ListValue(pb::ListValue { values })),
        };
        assert!(
            UuidPlugin
                .deserialize_scalar(&ext_dtype, &invalid, &reader)
                .is_err()
        );
        Ok(())
    }
}
