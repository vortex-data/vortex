// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Verifies that files written with list-backed UUIDs can be read and rewritten.

#![cfg(feature = "files")]

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::ExtensionArray;
    use vortex::array::arrays::FixedSizeBinaryArray;
    use vortex::array::arrays::extension::ExtensionArrayExt;
    use vortex::array::assert_arrays_eq;
    use vortex::array::dtype::session::DTypeSession;
    use vortex::array::proto::scalar as pb_scalar;
    use vortex::array::scalar::Scalar;
    use vortex::array::scalar::ScalarValue;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::dtype::extension::ExtDType;
    use vortex::editions::EditionSessionExt;
    use vortex::editions::UNSTABLE;
    use vortex::encodings::uuid::Uuid;
    use vortex::encodings::uuid::UuidMetadata;
    use vortex::error::VortexResult;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::session::VortexSession;

    // The develop writer at 4649816fc73f79c4b11bc62eda28e6c89f9e190a wrote this file.
    const LEGACY_UUID: &[u8] = include_bytes!("fixtures/legacy-fsl-uuid.vortex");

    #[tokio::test]
    async fn legacy_uuid_reads_and_rewrites_as_fixed_size_binary() -> VortexResult<()> {
        let session = VortexSession::default();
        let file = session
            .open_options()
            .open_buffer(ByteBuffer::copy_from(LEGACY_UUID))?;
        let storage_dtype = DType::FixedSizeBinary(16, Nullability::Nullable);
        assert_eq!(file.dtype().as_extension().storage_dtype(), &storage_dtype);

        let expected_storage = FixedSizeBinaryArray::from_option_iter(
            [
                Some(*b"0123456789abcdef"), // First row in the legacy file.
                None,                       // The legacy null row.
                Some(*b"fedcba9876543210"), // Last row in the legacy file.
            ],
            16,
        );
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;
        let expected = ExtensionArray::try_new(dtype.erased(), expected_storage.into_array())?;
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        assert_arrays_eq!(rows, expected, &mut session.create_execution_ctx());

        session.enable_edition(UNSTABLE)?;
        let mut rewritten = ByteBufferMut::empty();
        session
            .write_options()
            .write(&mut rewritten, rows.to_array_stream())
            .await?;

        // Without the UUID plugin, the reader sees the storage dtype exactly as written.
        let reader = VortexSession::default();
        reader.register(DTypeSession::default());
        reader.allow_unknown();
        let file = reader.open_options().open_buffer(rewritten)?;
        assert_eq!(file.dtype().as_extension().storage_dtype(), &storage_dtype);
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        let expected = ExtensionArray::try_new(
            file.dtype().as_extension().clone(),
            expected.storage_array().clone(),
        )?;
        assert_arrays_eq!(rows, expected, &mut reader.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn corrupt_legacy_uuid_scalar_reports_both_decode_errors() -> VortexResult<()> {
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::NonNullable)?;
        let value = pb_scalar::ScalarValue {
            kind: Some(pb_scalar::scalar_value::Kind::ListValue(
                pb_scalar::ListValue {
                    values: vec![
                        pb_scalar::ScalarValue {
                            kind: Some(pb_scalar::scalar_value::Kind::Int64Value(256)),
                        };
                        16
                    ],
                },
            )),
        };

        let error = ScalarValue::from_proto(
            &value,
            &DType::Extension(dtype.erased()),
            &VortexSession::default(),
        )
        .expect_err("256 does not fit in a legacy UUID byte")
        .to_string();
        assert!(
            error.contains("expected a tuple-backed dtype for ListValue"),
            "{error}"
        );
        assert!(error.contains("Int64 value 256 out of range"), "{error}");

        Ok(())
    }

    #[tokio::test]
    async fn default_core_writes_uuid_as_legacy_fixed_size_list() -> VortexResult<()> {
        let session = VortexSession::default();
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;
        session
            .write_options()
            .validate_dtype(&DType::Extension(dtype.clone().erased()))?;

        let storage = FixedSizeBinaryArray::from_option_iter(
            [
                Some(*b"0123456789abcdef"),
                None,
                Some(*b"fedcba9876543210"),
            ],
            16,
        );
        let array = ExtensionArray::try_new(dtype.clone().erased(), storage.into_array())?;

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .write(&mut bytes, array.clone().into_array().to_array_stream())
            .await?;

        // Without the UUID plugin, an older core reader sees FixedSizeList(u8, 16) on disk.
        let bytes = bytes.freeze();
        let legacy_reader = VortexSession::default();
        legacy_reader.register(DTypeSession::default());
        legacy_reader.allow_unknown();
        let legacy_file = legacy_reader.open_options().open_buffer(bytes.clone())?;
        let expected_legacy_storage = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
            16,
            Nullability::Nullable,
        );
        assert_eq!(
            legacy_file.dtype().as_extension().storage_dtype(),
            &expected_legacy_storage
        );

        // With the UUID plugin, the default reader upgrades it back to FixedSizeBinary(16).
        let file = session.open_options().open_buffer(bytes)?;
        assert_eq!(
            file.dtype().as_extension().storage_dtype(),
            &DType::FixedSizeBinary(16, Nullability::Nullable)
        );
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        assert_arrays_eq!(rows, array, &mut session.create_execution_ctx());

        // Plain FixedSizeBinary is still rejected by the frozen core edition.
        let error = session
            .write_options()
            .validate_dtype(&DType::FixedSizeBinary(16, Nullability::Nullable))
            .expect_err("the frozen core edition cannot represent a FixedSizeBinary dtype");
        assert!(
            error
                .to_string()
                .contains("FixedSizeBinary DType not permitted by enabled editions"),
            "{error}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn default_core_round_trips_constant_uuid() -> VortexResult<()> {
        let session = VortexSession::default();
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::NonNullable)?;
        let value = Scalar::extension(
            dtype.erased(),
            Scalar::fixed_size_binary(
                ByteBuffer::copy_from(b"0123456789abcdef"),
                Nullability::NonNullable,
            ),
        );
        let constant = ConstantArray::new(value, 5).into_array();

        let mut bytes = ByteBufferMut::empty();
        session
            .write_options()
            .write(&mut bytes, constant.clone().to_array_stream())
            .await?;

        let file = session.open_options().open_buffer(bytes.freeze())?;
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        assert_arrays_eq!(rows, constant, &mut session.create_execution_ctx());

        Ok(())
    }
}

#[cfg(all(test, feature = "zstd"))]
mod zstd_tests {
    use std::sync::Arc;

    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ExtensionArray;
    use vortex::array::arrays::FixedSizeBinaryArray;
    use vortex::array::arrays::FixedSizeListArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::assert_arrays_eq;
    use vortex::array::dtype::session::DTypeSession;
    use vortex::array::proto::dtype as pb_dtype;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::extension::ExtDType;
    use vortex::editions::EditionSessionExt;
    use vortex::encodings::uuid::Uuid;
    use vortex::encodings::uuid::UuidMetadata;
    use vortex::encodings::zstd::ZstdBuffers;
    use vortex::encodings::zstd::editions::ZSTD_2026_02;
    use vortex::error::VortexResult;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
    use vortex::session::VortexSession;

    #[rstest]
    #[case::non_nullable(false)]
    #[case::nullable(true)]
    #[tokio::test]
    async fn legacy_zstd_buffers_uuid_reads_as_fixed_size_binary(
        #[case] nullable: bool,
    ) -> VortexResult<()> {
        const FIRST_ROW: [u8; 16] = *b"0123456789abcdef";
        const LAST_ROW: [u8; 16] = *b"fedcba9876543210";
        let writer = VortexSession::default();
        writer.register(DTypeSession::default());
        writer.allow_unknown();
        writer.enable_edition(ZSTD_2026_02)?;

        let validity = if nullable {
            Validity::from_iter([true, false])
        } else {
            Validity::NonNullable
        };
        let elements = PrimitiveArray::from_iter([FIRST_ROW, LAST_ROW].into_iter().flatten());
        let list =
            FixedSizeListArray::try_new(elements.into_array(), 16, validity, 2)?.into_array();
        let storage = ZstdBuffers::compress(&list, 3, &writer)?.into_array();
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), list.dtype().nullability())?
                .erased();
        let legacy_dtype = DType::from_proto(
            &pb_dtype::DType {
                dtype_type: Some(pb_dtype::d_type::DtypeType::Extension(Box::new(
                    pb_dtype::Extension {
                        id: dtype.id().to_string(),
                        storage_dtype: Some(Box::new(list.dtype().try_into()?)),
                        metadata: Some(dtype.serialize_metadata()?),
                    },
                ))),
            },
            &writer,
        )?;
        let legacy = ExtensionArray::try_new(legacy_dtype.as_extension().clone(), storage)?;

        // Keep the Zstd wrapper intact and omit statistics that could already reject the dtype.
        let mut bytes = ByteBufferMut::empty();
        writer
            .write_options()
            .with_strategy(Arc::new(FlatLayoutStrategy::default()))
            .with_file_statistics(vec![])
            .write(&mut bytes, legacy.into_array().to_array_stream())
            .await?;

        let reader = VortexSession::default();
        let file = reader.open_options().open_buffer(bytes)?;
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        let expected_storage = if nullable {
            FixedSizeBinaryArray::from_option_iter([Some(FIRST_ROW), None], 16)
        } else {
            FixedSizeBinaryArray::from_iter([FIRST_ROW, LAST_ROW], 16)
        };
        let expected = ExtensionArray::try_new(dtype, expected_storage.into_array())?;
        assert_arrays_eq!(rows, expected, &mut reader.create_execution_ctx());

        Ok(())
    }
}
