// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::hash::DefaultHasher;
use std::hash::Hash;
use std::hash::Hasher;

use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use crate::EmptyMetadata;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::extension::ExtDType;
use crate::dtype::extension::ExtId;
use crate::dtype::extension::ExtVTable;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct TestI32Ext;

impl ExtVTable for TestI32Ext {
    type Metadata = EmptyMetadata;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = &'a str;

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    fn id(&self) -> ExtId {
        ExtId::new("test_ext")
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![])
    }

    fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(EmptyMetadata)
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        _storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok("")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct TestExtMetadata;

impl ExtVTable for TestExtMetadata {
    type Metadata = usize;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = &'a str;

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    fn id(&self) -> ExtId {
        ExtId::new("test_ext_metadata")
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        vortex_bail!("not implemented")
    }

    fn deserialize_metadata(&self, _data: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(0)
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        _storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok("")
    }
}

#[test]
fn test_ext_scalar_accessors_and_different_types_ord() -> VortexResult<()> {
    let storage = Scalar::primitive(42i32, Nullability::NonNullable);
    let ext_scalar = Scalar::extension::<TestI32Ext>(EmptyMetadata, storage.clone());
    let ext = ext_scalar.as_extension();

    let expected_dtype = ExtDType::<TestI32Ext>::try_new(EmptyMetadata, Nullability::NonNullable)?;
    assert_eq!(ext.ext_dtype(), &expected_dtype.erased());
    assert_eq!(ext.to_storage_scalar(), storage);

    let meta_scalar = Scalar::extension::<TestExtMetadata>(
        1234,
        Scalar::primitive(42i32, Nullability::NonNullable),
    );
    assert_eq!(
        meta_scalar
            .as_extension()
            .ext_dtype()
            .metadata::<TestExtMetadata>(),
        &1234
    );
    assert_eq!(ext.partial_cmp(&meta_scalar.as_extension()), None);
    Ok(())
}

#[test]
fn test_ext_scalar_cast_errors() {
    let scalar = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::primitive(42i32, Nullability::NonNullable),
    );
    assert!(
        scalar
            .cast(&DType::Primitive(PType::I32, Nullability::NonNullable))
            .is_err()
    );
    assert!(
        scalar
            .cast(&DType::Primitive(PType::I32, Nullability::Nullable))
            .is_err()
    );
    assert!(scalar.cast(&DType::Utf8(Nullability::NonNullable)).is_err());

    let null_ext = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
    );
    assert!(
        null_ext
            .cast(&DType::Primitive(PType::I32, Nullability::NonNullable))
            .is_err()
    );
}

#[test]
fn test_ext_scalar_hash_ignores_storage_nullability() {
    let nullable = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::primitive(42_i32, Nullability::Nullable),
    );
    let non_nullable = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::primitive(42_i32, Nullability::NonNullable),
    );
    let nullable = nullable.as_extension();
    let non_nullable = non_nullable.as_extension();

    assert_eq!(nullable, non_nullable);

    let mut nullable_hasher = DefaultHasher::new();
    nullable.hash(&mut nullable_hasher);
    let mut non_nullable_hasher = DefaultHasher::new();
    non_nullable.hash(&mut non_nullable_hasher);
    assert_eq!(nullable_hasher.finish(), non_nullable_hasher.finish());
}

#[test]
fn test_ext_scalar_ordering_direction() {
    let smaller = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::primitive(10_i32, Nullability::NonNullable),
    );
    let larger = Scalar::extension::<TestI32Ext>(
        EmptyMetadata,
        Scalar::primitive(20_i32, Nullability::NonNullable),
    );

    assert_ne!(smaller.as_extension(), larger.as_extension());
    assert_eq!(
        smaller.as_extension().partial_cmp(&larger.as_extension()),
        Some(Ordering::Less)
    );
    assert_eq!(
        larger.as_extension().partial_cmp(&smaller.as_extension()),
        Some(Ordering::Greater)
    );
}
