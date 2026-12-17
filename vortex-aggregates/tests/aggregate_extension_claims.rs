// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregate binding for extension dtypes defined across workspace crates.

use std::num::NonZeroUsize;

use rstest::rstest;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::BoundedMaxOptions;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::bounded_min::BoundedMinOptions;
use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::is_sorted::IsSorted;
use vortex_aggregates::is_sorted::IsSortedOptions;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::min_max::MinMax;
use vortex_array::EmptyMetadata;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtDTypeRef;
use vortex_error::VortexResult;
use vortex_json::Json;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_tensor::vector::Vector;
use vortex_tensor::vector::VectorMetadata;
use vortex_uuid::Uuid;

#[rstest]
#[case::timestamp(
    Timestamp::new(TimeUnit::Milliseconds, NonNullable).erased(),
    Some(Claim::Ord)
)]
#[case::uuid(
    ExtDType::<Uuid>::try_new(Default::default(), NonNullable)?.erased(),
    Some(Claim::Ord)
)]
#[case::vector(
    ExtDType::<Vector>::try_new(VectorMetadata::try_new(PType::F32, 3)?, NonNullable)?.erased(),
    Some(Claim::Eq)
)]
#[case::json(ExtDType::<Json>::try_new(EmptyMetadata, NonNullable)?.erased(), None)]
fn aggregates_check_claims(
    #[case] extension: ExtDTypeRef,
    #[case] strongest_claim: Option<Claim>,
) -> VortexResult<()> {
    let dtype = DType::Extension(extension);
    let ordered = strongest_claim == Some(Claim::Ord);
    let equatable = strongest_claim.is_some();
    let numerical = NumericalAggregateOpts::default();
    let max_bytes = NonZeroUsize::MIN;

    assert_binding(MinMax, numerical, &dtype, ordered);
    assert_binding(Min, numerical, &dtype, ordered);
    assert_binding(Max, numerical, &dtype, ordered);
    assert_binding(BoundedMin, BoundedMinOptions { max_bytes }, &dtype, ordered);
    assert_binding(BoundedMax, BoundedMaxOptions { max_bytes }, &dtype, ordered);
    assert_binding(IsSorted, IsSortedOptions { strict: false }, &dtype, ordered);

    assert_binding(IsConstant, EmptyOptions, &dtype, equatable);
    let pair = DType::struct_([("lhs", dtype.clone()), ("rhs", dtype)], NonNullable);
    assert_binding(AllNonDistinct, EmptyOptions, &pair, equatable);

    Ok(())
}

#[track_caller]
fn assert_binding<A: AggregateFnVTable>(
    aggregate: A,
    options: A::Options,
    dtype: &DType,
    accepted: bool,
) {
    let id = aggregate.id();
    let result = Accumulator::try_new(aggregate, options, dtype.clone());

    assert_eq!(result.is_ok(), accepted, "{id} on {dtype}");
}
