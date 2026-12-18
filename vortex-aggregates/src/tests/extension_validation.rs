// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregates over an extension type whose storage values can fail validation.

use std::fmt::Debug;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFn;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::dtype::Claim;
use vortex_array::dtype::Claims;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::is_constant::IsConstant;
use crate::max::Max;
use crate::min::Min;
use crate::min_max::MinMax;
use crate::min_max::MinMaxResult;
use crate::min_max::min_max;
use crate::min_max::nan_scalar;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

#[track_caller]
fn assert_non_zero_error(result: VortexResult<impl Debug>, value: &str) {
    let error = result.unwrap_err().to_string();
    let expected = format!("NonZero requires a finite nonzero value, got {value}");
    assert!(error.contains(&expected), "{error}");
}

/// A test extension that rejects zero and non-finite storage values.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct NonZero;

impl NonZero {
    fn dtype(ptype: PType, nullability: Nullability) -> VortexResult<ExtDTypeRef> {
        Ok(ExtDType::<Self>::try_new(ptype, nullability)?.erased())
    }

    fn array(storage: ArrayRef) -> VortexResult<ArrayRef> {
        let dtype = Self::dtype(storage.dtype().as_ptype(), storage.dtype().nullability())?;

        Ok(ExtensionArray::try_new(dtype, storage)?.into_array())
    }
}

impl ExtVTable for NonZero {
    type Metadata = PType;
    type StoredMetadata = ();
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("test.non_zero");
        *ID
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![])
    }

    fn deserialize_metadata(&self, _metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(())
    }

    fn metadata_from_storage(
        &self,
        _stored_metadata: Self::StoredMetadata,
        storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        PType::try_from(storage_dtype)
    }

    fn storage_dtype(metadata: &Self::Metadata) -> DType {
        DType::Primitive(*metadata, Nullability::NonNullable)
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Ord)
    }

    fn validate_metadata(metadata: &Self::Metadata) -> VortexResult<()> {
        vortex_ensure!(
            matches!(metadata, PType::I64 | PType::F64),
            "NonZero requires i64 or f64 storage, got {metadata}"
        );

        Ok(())
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let value = storage_value.as_primitive().cast::<f64>()?;
        vortex_ensure!(
            value.is_finite() && value != 0.0,
            "NonZero requires a finite nonzero value, got {value}"
        );

        Ok(storage_value)
    }
}

#[test]
fn is_constant_only_reads_nested_scalars_for_partial_export() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Reading the second list as a scalar fails validation on the zero.
    let elements = NonZero::array(buffer![1i64, 2, 0, 3].into_array())?;
    let lists = FixedSizeListArray::try_new(elements, 2, Validity::NonNullable, 2)?.into_array();
    let codes = ConstantArray::new(Scalar::from(1u64), 4096).into_array();
    let dict = DictArray::try_new(codes, lists.clone())?.into_array();
    let run = RunEnd::try_new(buffer![4u64].into_array(), lists.slice(1..2)?, &mut ctx)?;

    let aggregate = AggregateFn::new(IsConstant, EmptyOptions).erased();
    let mut lhs = aggregate.accumulator(lists.dtype())?;
    let mut rhs = aggregate.accumulator(lists.dtype())?;
    lhs.accumulate(&dict, &mut ctx)?;
    rhs.accumulate(&run.into_array(), &mut ctx)?;
    lhs.merge_from(rhs.as_mut())?;
    assert_eq!(lhs.final_scalar()?, Scalar::from(true));
    assert_non_zero_error(lhs.partial_scalar(), "0");

    lhs.accumulate(&lists.slice(0..1)?, &mut ctx)?;
    assert_eq!(lhs.finish()?, Scalar::from(false));
    Ok(())
}

#[rstest]
#[case::min(AggregateFn::new(Min, NumericalAggregateOpts::default()).erased())]
#[case::max(AggregateFn::new(Max, NumericalAggregateOpts::default()).erased())]
#[case::min_max(AggregateFn::new(MinMax, NumericalAggregateOpts::default()).erased())]
fn test_aggregates_return_extension_validation_errors(
    #[case] aggregate: AggregateFnRef,
) -> VortexResult<()> {
    let array = NonZero::array(buffer![0i64, 1].into_array())?;
    let mut ctx = SESSION.create_execution_ctx();
    let mut accumulator = aggregate.accumulator(array.dtype())?;

    assert_non_zero_error(accumulator.accumulate(&array, &mut ctx), "0");

    Ok(())
}

#[test]
fn test_nan_extrema_return_extension_validation_errors() -> VortexResult<()> {
    let array = NonZero::array(buffer![f64::NAN, 1.0].into_array())?;
    let mut ctx = SESSION.create_execution_ctx();

    assert_non_zero_error(
        min_max(&array, &mut ctx, NumericalAggregateOpts::include_nans()),
        "NaN",
    );

    Ok(())
}

#[rstest]
fn test_nan_scalar_returns_extension_validation_errors(
    #[values(Nullability::NonNullable, Nullability::Nullable)] nullability: Nullability,
) -> VortexResult<()> {
    let dtype = DType::Extension(NonZero::dtype(PType::F64, nullability)?);

    assert_non_zero_error(nan_scalar(&dtype), "NaN");

    Ok(())
}

/// An extension type over nullable `i32` storage that does not allow a non-nullable form.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct NullableOnlyI32;

impl ExtVTable for NullableOnlyI32 {
    type Metadata = u8;
    type StoredMetadata = ();
    type NativeValue<'a> = &'a ScalarValue;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("test.nullable_only_i32");
        *ID
    }

    fn serialize_metadata(&self, _metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        Ok(vec![])
    }

    fn deserialize_metadata(&self, _metadata: &[u8]) -> VortexResult<Self::StoredMetadata> {
        Ok(())
    }

    fn metadata_from_storage(
        &self,
        _stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(0)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::Primitive(PType::I32, Nullability::Nullable)
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Ord)
    }

    fn allows_non_nullable(_metadata: &Self::Metadata) -> bool {
        false
    }

    fn unpack_native<'a>(
        _ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        Ok(storage_value)
    }
}

#[test]
fn test_nullable_only_extension_min_max_preserves_dtype() -> VortexResult<()> {
    let dtype = ExtDType::<NullableOnlyI32>::try_new(0, Nullability::Nullable)?.erased();
    let storage = PrimitiveArray::from_option_iter([Some(2i32), None, Some(1)]).into_array();
    let array = ExtensionArray::try_new(dtype.clone(), storage)?.into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let expected = MinMaxResult {
        min: Scalar::try_extension_ref(
            dtype.clone(),
            Scalar::primitive(1i32, Nullability::Nullable),
        )?,
        max: Scalar::try_extension_ref(dtype, Scalar::primitive(2i32, Nullability::Nullable))?,
    };
    // The second call reads the cached extrema.
    for _ in 0..2 {
        let actual = min_max(&array, &mut ctx, NumericalAggregateOpts::default())?
            .vortex_expect("array has valid values");
        assert_eq!(actual.min.dtype(), expected.min.dtype());
        assert_eq!(actual.max.dtype(), expected.max.dtype());
        assert_eq!(actual, expected);
    }
    Ok(())
}
