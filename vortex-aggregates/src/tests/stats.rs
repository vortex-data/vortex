// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Computing array statistics through the registered aggregate functions.

use std::sync::LazyLock;

use enum_iterator::all;
use itertools::Itertools;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_array::stats::StatsProviderExt;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

#[test]
fn test_uncompressed_size_in_bytes() -> VortexResult<()> {
    let struct_array = StructArray::new(
        FieldNames::from(["integers"]),
        vec![ConstantArray::new(5, 1000).into_array()],
        1000,
        Validity::NonNullable,
    );

    let canonical_size = struct_array
        .clone()
        .into_array()
        .execute::<Canonical>(&mut SESSION.create_execution_ctx())?
        .into_array()
        .nbytes();
    let uncompressed_size = struct_array
        .statistics()
        .compute_uncompressed_size_in_bytes(&mut SESSION.create_execution_ctx())?;

    assert_eq!(canonical_size, 2);
    assert_eq!(uncompressed_size, Some(4000));
    Ok(())
}

#[test]
fn merge_unordered() {
    let array =
        PrimitiveArray::from_option_iter([Some(1), None, Some(2), Some(42), Some(10000), None]);
    let all_stats = all::<Stat>()
        .filter(|s| !matches!(s, Stat::Sum))
        .filter(|s| !matches!(s, Stat::NaNCount))
        .collect_vec();
    array
        .statistics()
        .compute_all(&all_stats, &mut SESSION.create_execution_ctx())
        .unwrap();

    let stats = array.statistics().to_owned();
    for stat in &all_stats {
        assert!(!stats.get(*stat).is_absent(), "Stat {stat} is missing");
    }

    let merged = stats.clone().merge_unordered(
        &stats,
        &DType::Primitive(PType::I32, Nullability::NonNullable),
    );
    for (stat, expected) in [
        (Stat::Min, Precision::exact(ScalarValue::from(1i32))),
        (Stat::Max, Precision::exact(ScalarValue::from(10000i32))),
        (Stat::NullCount, Precision::exact(ScalarValue::from(4u64))),
        (
            Stat::UncompressedSizeInBytes,
            Precision::exact(ScalarValue::from(50u64)),
        ),
        (Stat::IsConstant, Precision::exact(ScalarValue::from(false))),
        (Stat::IsSorted, Precision::Absent),
        (Stat::IsStrictSorted, Precision::Absent),
    ] {
        assert_eq!(merged.get(stat), expected, "{stat}");
    }
}

#[rstest]
#[case::leading_null_in_right(
    PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array(),
    PrimitiveArray::from_option_iter([None, Some(3i32)]).into_array(),
    Precision::Absent
)]
#[case::nullable_right_proven_non_null(
    PrimitiveArray::from_option_iter([None, Some(1i32), Some(2)]).into_array(),
    PrimitiveArray::from_option_iter([Some(3i32), Some(4)]).into_array(),
    Precision::exact(ScalarValue::from(true))
)]
#[case::trailing_pos_nan_in_left(
    PrimitiveArray::from_iter([1.0f64, f64::NAN]).into_array(),
    PrimitiveArray::from_iter([2.0f64]).into_array(),
    Precision::Absent
)]
#[case::leading_neg_nan_in_right(
    PrimitiveArray::from_iter([1.0f64]).into_array(),
    PrimitiveArray::from_iter([-f64::NAN, 2.0f64]).into_array(),
    Precision::Absent
)]
fn merge_sortedness_computed_chunks(
    #[case] left: ArrayRef,
    #[case] right: ArrayRef,
    #[case] expected: Precision<ScalarValue>,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let requested = if left.dtype().is_float() {
        [Stat::Min, Stat::Max, Stat::NaNCount, Stat::IsSorted]
    } else {
        [Stat::Min, Stat::Max, Stat::NullCount, Stat::IsSorted]
    };
    let left_stats = left.statistics().compute_all(&requested, &mut ctx)?;
    let right_stats = right.statistics().compute_all(&requested, &mut ctx)?;
    let merged = left_stats.merge_ordered(&right_stats, left.dtype());
    assert_eq!(merged.get(Stat::IsSorted), expected);
    Ok(())
}

#[test]
fn valid_count_caches_sum_on_bool_validity() -> VortexResult<()> {
    let array = PrimitiveArray::from_option_iter([Some(10i32), None, Some(20), Some(30), None])
        .into_array();
    let mut ctx = VortexSession::empty().create_execution_ctx();
    assert_eq!(array.valid_count(&mut ctx)?, 3);
    assert_eq!(array.invalid_count(&mut ctx)?, 2);

    let Validity::Array(validity) = array.validity()? else {
        vortex_bail!("expected array-backed validity");
    };
    assert_eq!(
        validity.statistics().get_as::<u64>(Stat::Sum),
        Precision::exact(3u64)
    );
    Ok(())
}

#[test]
fn test_canonicalize_propagates_stats() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let scalar = Scalar::bool(true, Nullability::NonNullable);
    let const_array = ConstantArray::new(scalar, 4).into_array();
    let stats = const_array
        .statistics()
        .compute_all(&all::<Stat>().collect_vec(), &mut ctx)?;
    let canonical = const_array.execute::<Canonical>(&mut ctx)?.into_array();
    let canonical_stats = canonical.statistics();

    let stats_ref = stats.as_typed_ref(canonical.dtype());

    for stat in all::<Stat>() {
        if stat.dtype(canonical.dtype()).is_none() {
            continue;
        }
        assert!(
            !stats_ref.get(stat).is_absent(),
            "stat {stat} should be computed"
        );
        assert_eq!(
            canonical_stats.get(stat),
            stats_ref.get(stat),
            "stat mismatch {stat}"
        );
    }
    Ok(())
}

#[test]
fn min_of_nulls_is_not_panic() -> VortexResult<()> {
    let min = PrimitiveArray::from_option_iter::<i32, _>([None, None, None, None])
        .statistics()
        .compute_as::<i64>(Stat::Min, &mut SESSION.create_execution_ctx())?;

    assert_eq!(min, None);
    Ok(())
}

#[test]
fn compute_stat_without_registered_aggregates() -> VortexResult<()> {
    let session = VortexSession::empty();
    let mut ctx = session.create_execution_ctx();
    let array = PrimitiveArray::from_iter([3i32, 1, 2]).into_array();

    // A session without the built-in aggregates computes only the null count.
    assert_eq!(array.statistics().compute_stat(Stat::Min, &mut ctx)?, None);
    assert_eq!(
        array.statistics().compute_stat(Stat::NullCount, &mut ctx)?,
        Some(Scalar::from(0u64))
    );

    assert_eq!(
        crate::compute_stat(&array, Stat::Min, &mut ctx)?,
        Some(Scalar::from(1i32))
    );
    Ok(())
}

#[test]
fn resolve_aggregate_fn_without_registered_aggregates() -> VortexResult<()> {
    let session = VortexSession::empty();
    let options = NumericalAggregateOpts::skip_nans().serialize();

    let aggregate_fn =
        crate::resolve_aggregate_fn(Stat::Min.aggregate_fn_id(), &options, &session)?;
    assert_eq!(aggregate_fn, crate::stat_aggregate_fn(Stat::Min));
    Ok(())
}

#[test]
fn compute_as_returns_conversion_error() {
    let array = buffer![-1i32, 2, 3].into_array();
    let mut ctx = SESSION.create_execution_ctx();

    assert!(array.statistics().compute_min::<u32>(&mut ctx).is_err());
    assert!(
        array
            .statistics()
            .compute_as::<bool>(Stat::Max, &mut ctx)
            .is_err()
    );
}

#[test]
fn compute_cached_wrong_type_returns_error() {
    let array = buffer![1i32, 2, 3].into_array();
    let mut ctx = SESSION.create_execution_ctx();

    array
        .statistics()
        .set(Stat::IsSorted, Precision::exact(ScalarValue::from(1i32)));
    assert!(array.statistics().compute_is_sorted(&mut ctx).is_err());

    array
        .statistics()
        .set(Stat::NullCount, Precision::exact(ScalarValue::from(true)));
    assert!(array.statistics().compute_null_count(&mut ctx).is_err());
}

#[test]
fn compute_propagates_computation_errors() -> VortexResult<()> {
    let failing = BoolArray::from_iter([Some(true), None])
        .into_array()
        .cast(DType::Bool(Nullability::NonNullable))?;
    let mut ctx = SESSION.create_execution_ctx();

    assert!(failing.statistics().compute_min::<bool>(&mut ctx).is_err());
    assert!(failing.statistics().compute_is_sorted(&mut ctx).is_err());
    assert!(failing.statistics().compute_is_constant(&mut ctx).is_err());

    let failing_validity = buffer![1i32, 2].into_array().mask(failing)?;
    assert!(
        failing_validity
            .statistics()
            .compute_null_count(&mut ctx)
            .is_err()
    );
    Ok(())
}
