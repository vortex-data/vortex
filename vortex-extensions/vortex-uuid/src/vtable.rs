// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The extension dtype vtable for UUIDs.

use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::ScalarValue;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::registry::CachedId;

use crate::Uuid;
use crate::UuidMetadata;
use crate::metadata::u8_to_version;

/// The number of bytes in a UUID.
pub(crate) const UUID_WIDTH: u32 = 16;

/// The number of bytes in a UUID, for indexing and allocation.
pub(crate) const UUID_BYTE_LEN: usize = UUID_WIDTH as usize;

impl ExtVTable for Uuid {
    type Metadata = UuidMetadata;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = uuid::Uuid;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("vortex.uuid");
        *ID
    }

    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        match metadata.version {
            None => Ok(Vec::new()),
            Some(v) => Ok(vec![v as u8]),
        }
    }

    fn deserialize_metadata(&self, metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        let version = match metadata.len() {
            0 => None,
            1 => Some(u8_to_version(metadata[0])?),
            other => {
                vortex_bail!("UUID metadata must be 0 or 1 bytes, got {other}")
            }
        };

        Ok(UuidMetadata { version })
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::FixedSizeBinary(UUID_WIDTH, Nullability::NonNullable)
    }

    fn unpack_native<'a>(
        ext_dtype: &ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let ScalarValue::Binary(bytes) = storage_value else {
            vortex_bail!("UUID storage requires a binary scalar, got {storage_value:?}");
        };

        let bytes = bytes.as_slice().try_into().map_err(|_| {
            vortex_err!(
                "UUID scalar requires {UUID_BYTE_LEN} bytes, got {}",
                bytes.len()
            )
        })?;
        let parsed = uuid::Uuid::from_bytes(bytes);
        check_version(parsed, ext_dtype.metadata())?;

        Ok(parsed)
    }
}

/// Validate the optional version constraint shared by scalar and batch operations.
pub(crate) fn check_version(parsed: uuid::Uuid, metadata: &UuidMetadata) -> VortexResult<()> {
    if let Some(expected) = metadata.version {
        let actual = parsed
            .get_version()
            .ok_or_else(|| vortex_err!("UUID has unrecognized version nibble"))?;
        vortex_ensure_eq!(expected as u8, actual as u8, "UUID version mismatch");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use uuid::Version;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::dtype::extension::ExtVTable;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;

    use crate::Uuid;
    use crate::UuidMetadata;

    #[rstest]
    #[case::no_version(None, &[])]
    #[case::v4_random(Some(Version::Random), &[4])]
    #[case::v7_sort_rand(Some(Version::SortRand), &[7])]
    #[case::nil(Some(Version::Nil), &[0])]
    #[case::max(Some(Version::Max), &[15])]
    fn roundtrip_metadata(
        #[case] version: Option<Version>,
        #[case] expected: &[u8],
    ) -> VortexResult<()> {
        let metadata = UuidMetadata { version };
        let bytes = Uuid.serialize_metadata(&metadata)?;
        assert_eq!(bytes, expected);
        let deserialized = Uuid.deserialize_metadata(&bytes)?;
        assert_eq!(deserialized, metadata);
        Ok(())
    }

    #[test]
    fn metadata_display_no_version() {
        let metadata = UuidMetadata { version: None };
        assert_eq!(metadata.to_string(), "");
    }

    #[test]
    fn metadata_display_with_version() {
        let metadata = UuidMetadata {
            version: Some(Version::Random),
        };
        assert_eq!(metadata.to_string(), "v4");

        let metadata = UuidMetadata {
            version: Some(Version::SortRand),
        };
        assert_eq!(metadata.to_string(), "v7");
    }

    #[test]
    fn unpack_native_rejects_version_mismatch() -> VortexResult<()> {
        // This is a v4 UUID.
        let v4_uuid = uuid::Uuid::parse_str("550e8400-e29b-41d4-a716-446655440000")
            .map_err(|e| vortex_error::vortex_err!("{e}"))?;
        assert_eq!(v4_uuid.get_version(), Some(Version::Random));

        // Metadata says v7, but the UUID is v4.
        let ext_dtype = ExtDType::try_with_vtable(
            Uuid,
            UuidMetadata {
                version: Some(Version::SortRand),
            },
            Nullability::NonNullable,
        )?;
        let storage_scalar = Scalar::fixed_size_binary(
            ByteBuffer::copy_from(v4_uuid.as_bytes()),
            Nullability::NonNullable,
        );

        let storage_value = storage_scalar
            .value()
            .ok_or_else(|| vortex_error::vortex_err!("expected non-null scalar"))?;
        assert!(Uuid::unpack_native(&ext_dtype, storage_value).is_err());
        Ok(())
    }
}
