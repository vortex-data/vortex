// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The extension dtype vtable for UUIDs.

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::dtype::extension::LegacyExtStorage;
use vortex_array::scalar::PValue;
use vortex_array::scalar::ScalarValue;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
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

    fn legacy_storage(nullability: Nullability) -> Option<LegacyExtStorage> {
        Some(LegacyExtStorage {
            dtype: DType::FixedSizeList(
                Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
                UUID_WIDTH,
                nullability,
            ),
            upgrade_array: upgrade_legacy_array,
            upgrade_scalar: upgrade_legacy_scalar,
        })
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

/// Decodes legacy byte children and preserves the validity of the UUID rows.
fn upgrade_legacy_array(array: ArrayRef, session: &VortexSession) -> VortexResult<ArrayRef> {
    let mut ctx = session.create_execution_ctx();
    let list = array.execute::<FixedSizeListArray>(&mut ctx)?;
    let elements = list
        .elements()
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?;
    let bytes = elements.buffer_handle().try_to_host_sync()?;

    Ok(
        FixedSizeBinaryArray::try_new(bytes, UUID_WIDTH, list.validity()?, list.len())?
            .into_array(),
    )
}

/// Converts list-valued UUIDs embedded in constants and statistics.
fn upgrade_legacy_scalar(value: ScalarValue) -> VortexResult<ScalarValue> {
    let ScalarValue::Tuple(elements) = value else {
        vortex_bail!("Legacy UUID storage requires a list scalar, got {value:?}");
    };
    vortex_ensure_eq!(
        elements.len(),
        UUID_BYTE_LEN,
        "Legacy UUID scalar requires {UUID_BYTE_LEN} bytes"
    );

    let mut bytes = [0; UUID_BYTE_LEN];
    for (i, (byte, element)) in bytes.iter_mut().zip(elements).enumerate() {
        let Some(ScalarValue::Primitive(PValue::U8(value))) = element else {
            vortex_bail!("Legacy UUID byte {i} must be non-null u8, got {element:?}");
        };
        *byte = value;
    }

    Ok(ScalarValue::Binary(ByteBuffer::copy_from(&bytes)))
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
    use std::sync::Arc;

    use rstest::rstest;
    use uuid::Version;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::dtype::extension::ExtDTypePlugin;
    use vortex_array::dtype::extension::ExtVTable;
    use vortex_array::proto::scalar as pb;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Uuid;
    use crate::UuidMetadata;
    use crate::vtable::UUID_WIDTH;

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

    /// Neither the current nor the legacy storage accepts a different element type or width.
    #[rstest]
    #[case::wrong_binary_size(DType::FixedSizeBinary(8, Nullability::NonNullable))]
    #[case::wrong_list_size(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::NonNullable)),
        8,
        Nullability::NonNullable,
    ))]
    #[case::wrong_element_type(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U64, Nullability::NonNullable)),
        UUID_WIDTH,
        Nullability::NonNullable,
    ))]
    #[case::nullable_elements(DType::FixedSizeList(
        Arc::new(DType::Primitive(PType::U8, Nullability::Nullable)),
        UUID_WIDTH,
        Nullability::NonNullable,
    ))]
    #[case::primitive(DType::Primitive(PType::U8, Nullability::NonNullable))]
    fn read_rejects_other_storage_dtype(#[case] storage_dtype: DType) {
        let expected = format!(
            "vortex.uuid storage must be {}, got {storage_dtype}",
            Uuid::storage_dtype(&UuidMetadata::default())
        );
        let result = Uuid.deserialize(&[], storage_dtype);
        assert!(result.is_err_and(|error| error.to_string().contains(&expected)));
    }

    #[test]
    fn legacy_list_scalar_decodes_as_binary() -> VortexResult<()> {
        let bytes = b"0123456789abcdef";
        let old_value = ScalarValue::Tuple(
            bytes
                .iter()
                .map(|&byte| Some(ScalarValue::Primitive(byte.into())))
                .collect(),
        );
        let dtype =
            ExtDType::try_with_vtable(Uuid, UuidMetadata::default(), Nullability::Nullable)?;

        let decoded = ScalarValue::from_proto(
            &pb::ScalarValue::from(&old_value),
            &DType::Extension(dtype.erased()),
            &VortexSession::empty(),
        )?;

        assert_eq!(
            decoded,
            Some(ScalarValue::Binary(ByteBuffer::copy_from(bytes)))
        );
        Ok(())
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
