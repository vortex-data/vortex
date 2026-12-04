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
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::min_max::MinMax;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Claim;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::optimizer::ArrayOptimizer;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::scalar_fn::builtin::compare::Compare;
    use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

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

    #[test]
    fn test_empty_enum_requires_nullable_storage() -> VortexResult<()> {
        let metadata = EnumMetadata::try_new(&[] as &[&str])?;
        let non_nullable_storage = DType::Primitive(PType::U32, Nullability::NonNullable);

        for result in [
            ExtDType::<Enum>::try_new(metadata.clone(), Nullability::NonNullable),
            ExtDType::<Enum>::try_from_storage(metadata.clone(), non_nullable_storage.clone()),
        ] {
            assert!(result.is_err_and(|error| error.to_string().contains("must be nullable")));
        }

        let nullable_storage = non_nullable_storage.as_nullable();
        let dtype = ExtDType::<Enum>::try_from_storage(metadata, nullable_storage.clone())?;
        assert_eq!(dtype.storage_dtype(), &nullable_storage);

        Ok(())
    }

    #[test]
    #[should_panic(expected = "must be nullable")]
    fn test_empty_enum_cannot_be_made_non_nullable() {
        enum_dtype(&[]).unwrap().as_nonnullable();
    }

    #[test]
    fn test_empty_enum_with_dict_storage() -> VortexResult<()> {
        let DType::Extension(dtype) = enum_dtype(&[])? else {
            unreachable!("enum is an extension dtype");
        };
        let codes = PrimitiveArray::from_option_iter([None::<u32>; 3]).into_array();
        let dict = DictArray::try_new(
            codes.clone(),
            PrimitiveArray::from_iter([] as [u32; 0]).into_array(),
        )?
        .into_array();
        let expected = ExtensionArray::try_new(dtype.clone(), codes)?.into_array();
        let array = ExtensionArray::try_new(dtype, dict)?.into_array();
        let session = VortexSession::empty();

        let optimized = array.optimize_ctx(&session)?;
        assert_arrays_eq!(optimized, expected, &mut session.create_execution_ctx());

        Ok(())
    }

    #[test]
    fn test_empty_enum_min_max_returns_null() -> VortexResult<()> {
        let DType::Extension(dtype) = enum_dtype(&[])? else {
            unreachable!("enum is an extension dtype");
        };
        let array = ExtensionArray::try_new(
            dtype,
            PrimitiveArray::from_option_iter([None::<u32>; 3]).into_array(),
        )?
        .into_array();
        let mut ctx = VortexSession::empty().create_execution_ctx();

        let mut acc = Accumulator::try_new(
            MinMax,
            NumericalAggregateOpts::default(),
            array.dtype().clone(),
        )?;
        acc.accumulate(&array, &mut ctx)?;
        assert!(acc.finish()?.is_null());

        Ok(())
    }

    #[test]
    fn test_empty_enum_comparison_is_null() -> VortexResult<()> {
        let DType::Extension(dtype) = enum_dtype(&[])? else {
            unreachable!("enum is an extension dtype");
        };
        let array = ExtensionArray::try_new(
            dtype,
            PrimitiveArray::from_option_iter([None::<u32>; 3]).into_array(),
        )?
        .into_array();
        let comparison = Compare::try_new(
            array.clone(),
            array,
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )?
        .into_array();
        let validity = IsNotNull::new(comparison).into_array();
        let session = VortexSession::empty();

        let optimized = validity.optimize_ctx(&session)?;
        assert_arrays_eq!(
            optimized,
            BoolArray::from_iter([false; 3]),
            &mut session.create_execution_ctx()
        );

        Ok(())
    }
}
