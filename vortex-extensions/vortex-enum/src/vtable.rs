// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The extension dtype vtable for enums.
//!
//! Binds [`Enum`] to the `vortex.enum` extension ID, `u32` storage codes, the
//! [`Claim::Ord`] ordering claim, and `O(1)` scalar unpacking through [`EnumMetadata`].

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

impl ExtVTable for Enum {
    type Metadata = EnumMetadata;
    type StoredMetadata = Self::Metadata;
    type NativeValue<'a> = &'a str;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("vortex.enum");
        *ID
    }

    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(metadata.encode())
    }

    fn deserialize_metadata(&self, bytes: &[u8]) -> VortexResult<Self::StoredMetadata> {
        EnumMetadata::decode(bytes)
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
        metadata.validate()
    }

    fn allows_non_nullable(metadata: &Self::Metadata) -> bool {
        !metadata.is_empty()
    }

    fn unpack_native<'a>(
        ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let code = usize::try_from(storage_value.as_primitive().cast::<u32>()?)?;
        let metadata = ext_dtype.metadata();

        metadata.get(code).ok_or_else(|| {
            vortex_err!(
                "enum code must be less than the variant count {}, got {code}",
                metadata.len(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::builder_with_capacity_in;
    use vortex_array::dtype::Claim;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_buffer::BufferAllocatorRef;
    use vortex_error::VortexResult;

    use crate::Enum;
    use crate::EnumMetadata;
    use crate::SESSION;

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

    #[test]
    fn test_empty_enum_requires_nullability() -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(&[] as &[&str])?;
        let dtype = ExtDType::<Enum>::try_new(metadata.clone(), Nullability::Nullable)?.erased();
        let result = ExtDType::<Enum>::try_new(metadata, Nullability::NonNullable);

        assert!(result.is_err_and(|error| error.to_string().contains("must be nullable")));
        assert!(DType::Extension(dtype).try_as_nonnullable().is_none());

        Ok(())
    }

    #[rstest]
    #[case::fixed_size_list(|enum_dtype| DType::FixedSizeList(
        Arc::new(DType::FixedSizeList(Arc::new(enum_dtype), 2, Nullability::NonNullable)),
        2,
        Nullability::Nullable,
    ))]
    #[case::struct_(|enum_dtype| DType::struct_(
        [(
            "inner",
            DType::struct_([("value", enum_dtype)], Nullability::NonNullable),
        )],
        Nullability::Nullable,
    ))]
    fn test_builder_null_placeholders_hold_valid_empty_enum_values(
        #[case] wrap: fn(DType) -> DType,
    ) -> VortexResult<()> {
        let enum_dtype = enum_dtype(&[])?;
        let dtype = wrap(enum_dtype.clone());
        let mut builder = builder_with_capacity_in(&dtype, 1, BufferAllocatorRef::static_ref());
        builder.append_null();
        let array = builder.finish();

        let mut ctx = SESSION.create_execution_ctx();
        let enums = array
            .depth_first_traversal()
            .filter(|child| child.dtype() == &enum_dtype)
            .collect::<Vec<_>>();
        assert_eq!(enums.len(), 1);
        for idx in 0..enums[0].len() {
            assert!(enums[0].execute_scalar(idx, &mut ctx)?.is_null());
        }

        Ok(())
    }

    #[test]
    fn test_empty_enum_with_dict_storage() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = enum_dtype(&[])?.as_extension().clone();
        let codes = PrimitiveArray::from_option_iter([None::<u32>; 2]).into_array();
        let values = PrimitiveArray::from_iter([] as [u32; 0]).into_array();
        let dict = DictArray::try_new(codes.clone(), values, &mut ctx)?.into_array();
        let encoded = ExtensionArray::try_new(dtype.clone(), dict)?.into_array();
        let expected = ExtensionArray::try_new(dtype, codes)?;

        let optimized = encoded.optimize_ctx(&SESSION)?;
        assert_arrays_eq!(optimized, expected, &mut SESSION.create_execution_ctx());

        Ok(())
    }
}
