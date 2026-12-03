// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The extension dtype vtable for enums.

use vortex_array::dtype::Claim;
use vortex_array::dtype::Claims;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::ScalarValue;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::registry::CachedId;

use crate::Enum;
use crate::EnumMetadata;
use crate::metadata;

impl ExtVTable for Enum {
    type Metadata = EnumMetadata;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = &'a str;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("vortex.enum");
        *ID
    }

    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(metadata.as_bytes().to_vec())
    }

    fn deserialize_metadata(&self, bytes: &[u8]) -> VortexResult<Self::StoredMetadata> {
        EnumMetadata::try_from_bytes(bytes.to_vec())
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::Primitive(PType::U32, Nullability::NonNullable)
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Ord)
    }

    fn validate_metadata(metadata: &Self::Metadata) -> VortexResult<()> {
        metadata::validate(metadata.as_bytes())
    }

    fn unpack_native<'a>(
        ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let code = usize::try_from(storage_value.as_primitive().cast::<u32>()?)?;
        let mut variants = ext_dtype.metadata().variants();
        let count = variants.len();

        // A linear scan, since the metadata keeps only its serialized bytes. Scalar unpacking is
        // not a per-element batch path.
        variants.nth(code).ok_or_else(|| {
            vortex_err!("enum code must be less than the variant count {count}, got {code}")
        })
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::Claim;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_error::VortexResult;

    use crate::Enum;
    use crate::EnumMetadata;

    fn enum_dtype(variants: &[&str]) -> VortexResult<DType> {
        let metadata = EnumMetadata::try_new(variants)?;
        Ok(DType::Extension(
            ExtDType::<Enum>::try_new(metadata, Nullability::Nullable)?.erased(),
        ))
    }

    #[test]
    fn test_unpack_native_maps_codes_to_variants() -> VortexResult<()> {
        let dtype = enum_dtype(&["low", "mid", "high"])?;

        let scalar = Scalar::try_new(dtype.clone(), Some(ScalarValue::from(2u32)))?;
        assert_eq!(scalar.to_string(), "high");

        let result = Scalar::try_new(dtype, Some(ScalarValue::from(3u32)));
        assert!(result.is_err_and(|error| {
            error
                .to_string()
                .contains("enum code must be less than the variant count 3, got 3")
        }));
        Ok(())
    }

    #[test]
    fn test_display_quotes_variants() -> VortexResult<()> {
        let dtype = enum_dtype(&["a, b", "\"c\""])?;
        assert_eq!(dtype.to_string(), r#"vortex.enum["a, b", "\"c\""](u32?)"#);
        Ok(())
    }

    #[test]
    fn test_enum_holds_ord() -> VortexResult<()> {
        assert!(enum_dtype(&["b", "a"])?.holds(Claim::Ord));
        Ok(())
    }
}
