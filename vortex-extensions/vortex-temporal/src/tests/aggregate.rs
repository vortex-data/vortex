// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Storage-ordered aggregate tests for temporal extension types.
//!
//! These checks verify `IsSorted` and `MinMax` pushdown registration for temporal dtypes.

use rstest::rstest;
use vortex_aggregates::is_sorted::IsSorted;
use vortex_aggregates::is_sorted::IsSortedOptions;
use vortex_aggregates::is_sorted::is_sorted;
use vortex_aggregates::min_max::MinMax;
use vortex_aggregates::min_max::min_max;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::ExtensionStoragePushdown;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::arrays::TemporalArray;
use crate::datetime::Date;
use crate::datetime::Duration;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::tests::common::SESSION;

#[test]
fn pushes_down_into_storage() -> VortexResult<()> {
    let session = VortexSession::empty();
    let aggregate = ExtensionStoragePushdown::new(MinMax, Timestamp);
    session.aggregate_fns().register(aggregate.clone());
    assert!(
        session
            .aggregate_fns()
            .find_plugin(&aggregate.id())
            .is_some()
    );

    let ext_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
    let storage =
        PrimitiveArray::from_option_iter([Some(3_000i64), None, Some(1_000)]).into_array();
    let array = ExtensionArray::new(ext_dtype.clone(), storage.clone()).into_array();

    let mut ctx = session.create_execution_ctx();
    let mut acc = Accumulator::try_new(
        aggregate,
        NumericalAggregateOpts::default(),
        DType::Extension(ext_dtype),
    )?;
    acc.accumulate(&array, &mut ctx)?;

    let mut expected = Accumulator::try_new(
        MinMax,
        NumericalAggregateOpts::default(),
        storage.dtype().clone(),
    )?;
    expected.accumulate(&storage, &mut ctx)?;

    assert_eq!(acc.finish()?, expected.finish()?);
    Ok(())
}

#[test]
fn combines_flushed_partials() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
    let batch = |values: [Option<i64>; 2]| {
        ExtensionArray::new(
            ext_dtype.clone(),
            PrimitiveArray::from_option_iter(values).into_array(),
        )
        .into_array()
    };
    let accumulator = || {
        Accumulator::try_new(
            ExtensionStoragePushdown::new(MinMax, Timestamp),
            NumericalAggregateOpts::default(),
            DType::Extension(ext_dtype.clone()),
        )
    };

    let mut first = accumulator()?;
    first.accumulate(&batch([Some(3_000), None]), &mut ctx)?;
    let mut second = accumulator()?;
    second.accumulate(&batch([Some(1_000), Some(500)]), &mut ctx)?;
    first.combine_partials(&second.flush()?)?;

    let mut expected = accumulator()?;
    expected.accumulate(&batch([Some(3_000), None]), &mut ctx)?;
    expected.accumulate(&batch([Some(1_000), Some(500)]), &mut ctx)?;

    assert_eq!(first.finish()?, expected.finish()?);
    Ok(())
}

#[test]
fn accumulates_constant_batches() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
    let constant = |value: i64| {
        ConstantArray::new(
            Scalar::extension_ref(
                ext_dtype.clone(),
                Scalar::primitive(value, Nullability::Nullable),
            ),
            3,
        )
        .into_array()
    };

    let mut acc = Accumulator::try_new(
        ExtensionStoragePushdown::new(MinMax, Timestamp),
        NumericalAggregateOpts::default(),
        DType::Extension(ext_dtype.clone()),
    )?;
    acc.accumulate(&constant(2_000), &mut ctx)?;
    acc.accumulate(&constant(1_000), &mut ctx)?;

    let mut expected = Accumulator::try_new(
        MinMax,
        NumericalAggregateOpts::default(),
        ext_dtype.storage_dtype().clone(),
    )?;
    expected.accumulate(
        &PrimitiveArray::from_option_iter([Some(2_000i64), Some(1_000)]).into_array(),
        &mut ctx,
    )?;

    assert_eq!(acc.finish()?, expected.finish()?);
    Ok(())
}

#[test]
fn rejects_other_extension_types() {
    let date = DType::Extension(Date::new(TimeUnit::Days, Nullability::Nullable).erased());
    assert!(
        ExtensionStoragePushdown::new(MinMax, Timestamp)
            .return_dtype(&NumericalAggregateOpts::default(), &date)
            .is_none()
    );
}

#[test]
fn default_session_registers_temporal_order_aggregates() {
    let session = VortexSession::empty();
    crate::initialize(&session);
    let aggregate_fns = session.aggregate_fns();
    for id in [
        ExtensionStoragePushdown::new(IsSorted, Date).id(),
        ExtensionStoragePushdown::new(IsSorted, Duration).id(),
        ExtensionStoragePushdown::new(IsSorted, Time).id(),
        ExtensionStoragePushdown::new(IsSorted, Timestamp).id(),
        ExtensionStoragePushdown::new(MinMax, Date).id(),
        ExtensionStoragePushdown::new(MinMax, Duration).id(),
        ExtensionStoragePushdown::new(MinMax, Time).id(),
        ExtensionStoragePushdown::new(MinMax, Timestamp).id(),
    ] {
        assert!(
            aggregate_fns.find_plugin(&id).is_some(),
            "{id} is not registered"
        );
    }
}

#[rstest]
#[case::sorted([None, Some(1_000), Some(2_000), Some(2_000)], false, true)]
#[case::unsorted([Some(2_000), Some(1_000), None, Some(3_000)], false, false)]
#[case::strict_with_duplicates([None, Some(1_000), Some(2_000), Some(2_000)], true, false)]
fn is_sorted_over_timestamps(
    #[case] values: [Option<i64>; 4],
    #[case] strict: bool,
    #[case] expected: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased();
    let array = ExtensionArray::new(
        ext_dtype.clone(),
        PrimitiveArray::from_option_iter(values).into_array(),
    )
    .into_array();

    let mut acc = Accumulator::try_new(
        ExtensionStoragePushdown::new(IsSorted, Timestamp),
        IsSortedOptions { strict },
        DType::Extension(ext_dtype),
    )?;
    acc.accumulate(&array, &mut ctx)?;

    assert_eq!(bool::try_from(&acc.finish()?)?, expected);
    Ok(())
}

/// A constant-encoded timestamp array must report the same sortedness as its canonical form.
#[test]
fn constant_timestamps_sortedness_matches_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Timestamp::new(TimeUnit::Microseconds, Nullability::Nullable).erased();
    let constant = ConstantArray::new(
        Scalar::extension_ref(
            ext_dtype.clone(),
            Scalar::primitive(0i64, Nullability::Nullable),
        ),
        5,
    )
    .into_array();
    let canonical = ExtensionArray::new(
        ext_dtype,
        PrimitiveArray::from_option_iter([Some(0i64); 5]).into_array(),
    )
    .into_array();

    assert_eq!(
        is_sorted(&constant, &mut ctx)?,
        is_sorted(&canonical, &mut ctx)?
    );
    Ok(())
}

#[test]
fn min_max_over_dates_matches_storage() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let ext_dtype = Date::new(TimeUnit::Days, Nullability::Nullable).erased();
    let storage =
        PrimitiveArray::from_option_iter([Some(20i32), None, Some(-3), Some(7)]).into_array();
    let array = ExtensionArray::new(ext_dtype.clone(), storage.clone()).into_array();

    let mut acc = Accumulator::try_new(
        ExtensionStoragePushdown::new(MinMax, Date),
        NumericalAggregateOpts::default(),
        DType::Extension(ext_dtype),
    )?;
    acc.accumulate(&array, &mut ctx)?;

    let mut expected = Accumulator::try_new(
        MinMax,
        NumericalAggregateOpts::default(),
        storage.dtype().clone(),
    )?;
    expected.accumulate(&storage, &mut ctx)?;

    assert_eq!(acc.finish()?, expected.finish()?);
    Ok(())
}

#[test]
fn timestamp_min_max_beyond_jiff_range() -> VortexResult<()> {
    const END_OF_9999_US: i64 = 253_402_214_400_000_000;
    let timestamps = TemporalArray::new_timestamp(
        PrimitiveArray::from_iter([0i64, END_OF_9999_US]).into_array(),
        TimeUnit::Microseconds,
        None,
    )
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let result = min_max(&timestamps, &mut ctx, NumericalAggregateOpts::default())?
        .expect("two non-null timestamps have min and max");

    assert_eq!(result.min.as_extension().to_storage_scalar(), 0i64.into());
    assert_eq!(
        result.max.as_extension().to_storage_scalar(),
        END_OF_9999_US.into()
    );
    Ok(())
}
