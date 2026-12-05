// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![cfg(feature = "files")]

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ExtensionArray;
    use vortex::array::arrays::FixedSizeBinaryArray;
    use vortex::array::arrays::extension::ExtensionArrayExt;
    use vortex::array::assert_arrays_eq;
    use vortex::array::dtype::session::DTypeSession;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::ByteBuffer;
    use vortex::buffer::ByteBufferMut;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::extension::ExtDType;
    use vortex::editions::CORE_2026_08_3;
    use vortex::editions::EditionSessionExt;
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
            [Some(*b"0123456789abcdef"), None, Some(*b"fedcba9876543210")],
            16,
        );
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;
        let expected = ExtensionArray::try_new(dtype.erased(), expected_storage.into_array())?;
        let rows = file.scan()?.into_array_stream()?.read_all().await?;
        assert_arrays_eq!(rows, expected, &mut session.create_execution_ctx());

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
    fn frozen_core_rejects_the_new_uuid_storage_dtype() -> VortexResult<()> {
        let session = VortexSession::default();
        session.enable_edition(CORE_2026_08_3)?;
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;

        let error = session
            .write_options()
            .validate_dtype(&DType::Extension(dtype.erased()))
            .expect_err("the frozen core edition cannot represent a FixedSizeBinary dtype");
        assert!(
            error
                .to_string()
                .contains("FixedSizeBinary DType not permitted by enabled editions"),
            "{error}"
        );

        Ok(())
    }
}
