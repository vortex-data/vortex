// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;

use rstest::rstest;
use vortex_aggregates::all_non_null::AllNonNull;
use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::bounded_max::BOUNDED_MAX_BOUND;
use vortex_aggregates::bounded_max::BOUNDED_MAX_UNKNOWN;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::BoundedMaxOptions;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::bounded_min::BoundedMinOptions;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_aggregates::stat_aggregate_fn;
use vortex_aggregates::sum::Sum;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_array::memory::BufferAllocatorRef;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::Expression;
use vortex_expr::cast;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::gt_eq;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::not_eq;
use vortex_expr::root;
use vortex_expr::stats::all_nan;
use vortex_expr::stats::all_non_nan;
use vortex_expr::stats::all_non_null;
use vortex_expr::stats::all_null;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_expr::stats::stat;
use vortex_functions::expr::dynamic;
use vortex_functions::expr::in_list;
use vortex_functions::expr::in_list_of_with_mode;
use vortex_functions::expr::is_null;
use vortex_functions::expr::list_contains;
use vortex_mask::Mask;

use super::ROW_COUNT_FIELD;
use super::ZoneMap;
use super::aggregate_stats_table_dtype;
use super::row_count_field_name;
use crate::test::SESSION;

fn falsify(expr: &Expression, dtype: DType) -> BoundExpression {
    expr.bind(&dtype)
        .unwrap()
        .falsify(&SESSION)
        .unwrap()
        .unwrap()
}

fn prune(zone_map: &ZoneMap, predicate: &Expression) -> VortexResult<Mask> {
    zone_map.prune(&predicate.bind(&zone_map.column_dtype)?, &SESSION)
}

fn default_bounded_stat_max_bytes() -> NonZeroUsize {
    // SAFETY: 64 is non-zero.
    unsafe { NonZeroUsize::new_unchecked(64) }
}

#[test]
fn test_zone_map_prunes() {
    // Construct a zone map with 3 zones:
    //
    // +----------+----------+
    // |  a_min   |  a_max   |
    // +----------+----------+
    // |  1       |  5       |
    // +----------+----------+
    // |  2       |  6       |
    // +----------+----------+
    // |  3       |  7       |
    // +----------+----------+
    let max = Max.bind(NumericalAggregateOpts::skip_nans());
    let min = Min.bind(NumericalAggregateOpts::skip_nans());
    let zone_map = ZoneMap::try_new(
        PType::I32.into(),
        StructArray::from_fields(&[
            (
                max.to_string(),
                PrimitiveArray::new(buffer![5i32, 6i32, 7i32], Validity::AllValid).into_array(),
            ),
            (
                min.to_string(),
                PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::AllValid).into_array(),
            ),
        ])
        .unwrap(),
        Arc::new([max, min]),
        3,
        10,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    // A >= 6
    // => A.max < 6
    let expr = gt_eq(root(), lit(6i32));
    let pruning_expr = falsify(&expr, PType::I32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        ctx
    );

    // A > 5
    // => A.max <= 5
    let expr = gt(root(), lit(5i32));
    let pruning_expr = falsify(&expr, PType::I32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        ctx
    );

    // A < 2
    // => A.min >= 2
    let expr = lt(root(), lit(2i32));
    let pruning_expr = falsify(&expr, PType::I32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, true]),
        ctx
    );
}

#[test]
fn bounded_display_names_satisfy_min_max_rewrites() {
    let bounded_max = BoundedMax.bind(BoundedMaxOptions {
        max_bytes: default_bounded_stat_max_bytes(),
    });
    let bounded_min = BoundedMin.bind(BoundedMinOptions {
        max_bytes: default_bounded_stat_max_bytes(),
    });
    let zone_map = ZoneMap::try_new(
        PType::I32.into(),
        StructArray::from_fields(&[
            (
                bounded_max.to_string(),
                StructArray::try_new(
                    [BOUNDED_MAX_BOUND, BOUNDED_MAX_UNKNOWN].into(),
                    vec![
                        PrimitiveArray::new(buffer![5i32, 6i32, 7i32], Validity::AllValid)
                            .into_array(),
                        BoolArray::from_iter([false, false, false]).into_array(),
                    ],
                    3,
                    Validity::AllValid,
                )
                .unwrap()
                .into_array(),
            ),
            (
                bounded_min.to_string(),
                PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::AllValid).into_array(),
            ),
        ])
        .unwrap(),
        Arc::new([bounded_max, bounded_min]),
        3,
        10,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    let expr = gt(root(), lit(5i32));
    let pruning_expr = falsify(&expr, PType::I32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        ctx
    );

    let expr = lt(root(), lit(2i32));
    let pruning_expr = falsify(&expr, PType::I32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, true]),
        ctx
    );
}

#[test]
fn all_null_stat_fn_lowers_to_null_count_field() {
    let null_count = NullCount.bind(EmptyOptions);
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::from_fields(&[(
            null_count.to_string(),
            PrimitiveArray::new(buffer![4u64, 0, 2], Validity::AllValid).into_array(),
        )])
        .unwrap(),
        Arc::new([null_count]),
        4,
        10,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    let mask = prune(&zone_map, &all_null(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, true]),
        ctx
    );

    let mask = prune(&zone_map, &all_non_null(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, false]),
        ctx
    );
}

#[test]
fn all_nan_stat_fn_lowers_to_nan_count_field() {
    let nan_count = NanCount.bind(EmptyOptions);
    let zone_map = ZoneMap::try_new(
        PType::F32.into(),
        StructArray::from_fields(&[(
            nan_count.to_string(),
            PrimitiveArray::new(buffer![4u64, 0, 2], Validity::AllValid).into_array(),
        )])
        .unwrap(),
        Arc::new([nan_count]),
        4,
        10,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    let mask = prune(&zone_map, &all_nan(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, true]),
        ctx
    );

    let mask = prune(&zone_map, &all_non_nan(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, false]),
        ctx
    );
}

#[test]
fn non_float_nan_stat_fns_fail_to_bind() {
    let dtype = DType::from(PType::I32);
    for expr in [all_nan(root()), all_non_nan(root())] {
        let error = expr.bind(&dtype).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not support input dtype i32"),
            "{error}"
        );
    }
}

#[test]
fn unavailable_stat_fn_lowers_to_unknown_mask() {
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::try_new(FieldNames::empty(), vec![], 3, Validity::NonNullable).unwrap(),
        Arc::new([]),
        4,
        10,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    let mask = prune(&zone_map, &all_non_null(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, false, false]),
        ctx
    );

    let expr = gt(root(), lit(5u64));
    let pruning_expr = falsify(&expr, PType::U64.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, false, false]),
        ctx
    );
}

#[test]
fn float_min_max_stat_fn_requires_nan_count() {
    let max = Max.bind(NumericalAggregateOpts::skip_nans());
    let zone_map = ZoneMap::try_new(
        PType::F32.into(),
        StructArray::from_fields(&[(
            max.to_string(),
            PrimitiveArray::new(buffer![5.0f32, 6.0, 7.0], Validity::AllValid).into_array(),
        )])
        .unwrap(),
        Arc::new([max.clone()]),
        4,
        12,
    )
    .unwrap();
    let ctx = &mut SESSION.create_execution_ctx();

    let expr = gt(root(), lit(5.0f32));
    let pruning_expr = falsify(&expr, PType::F32.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, false, false]),
        ctx
    );

    let nan_count = NanCount.bind(EmptyOptions);
    let zone_map = ZoneMap::try_new(
        PType::F32.into(),
        StructArray::from_fields(&[
            (
                max.to_string(),
                PrimitiveArray::new(buffer![5.0f32, 6.0, 7.0], Validity::AllValid).into_array(),
            ),
            (
                nan_count.to_string(),
                PrimitiveArray::new(buffer![0u64, 0, 0], Validity::AllValid).into_array(),
            ),
        ])
        .unwrap(),
        Arc::new([max, nan_count]),
        4,
        12,
    )
    .unwrap();

    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        ctx
    );
}

#[test]
fn fixed_size_list_min_max_stat_fn_lowers_to_unknown_mask() {
    // Regression test for issue #8189: Min/Max is defined for FixedSizeList<T>
    // when T is orderable. If the zone map does not carry the requested stat,
    // lowering should produce an unknown typed null rather than rejecting the dtype.
    let elem_dtype = Arc::new(DType::Decimal(
        DecimalDType::new(10, 2),
        Nullability::Nullable,
    ));
    let column_dtype = DType::FixedSizeList(elem_dtype, 1, Nullability::Nullable);

    let zone_map = ZoneMap::try_new(
        column_dtype,
        StructArray::try_new(FieldNames::empty(), vec![], 3, Validity::NonNullable).unwrap(),
        Arc::new([]),
        4,
        10,
    )
    .unwrap();

    let max_fn = stat_aggregate_fn(Stat::Max).expect("max should have an aggregate function");
    let predicate = is_null(stat(root(), max_fn));

    // Missing StatFn lowers to a nullable null literal, so `is_null(...)` is true for every zone.
    let mask = prune(&zone_map, &predicate).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, true, true]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn unsupported_aggregate_input_dtype_errors() {
    let zone_map = ZoneMap::try_new(
        DType::Null,
        StructArray::try_new(FieldNames::empty(), vec![], 3, Validity::NonNullable).unwrap(),
        Arc::new([]),
        4,
        10,
    )
    .unwrap();

    let max_fn = stat_aggregate_fn(Stat::Max).expect("max should have an aggregate function");
    let predicate = is_null(stat(root(), max_fn));
    let error = prune(&zone_map, &predicate).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("Aggregate function vortex.max() does not support input dtype null"),
        "{error}"
    );
}

#[test]
fn all_null_stat_fn_lowers_to_aggregate_field() {
    let all_null_agg = AllNull.bind(EmptyOptions);
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::from_fields(&[(
            all_null_agg.to_string(),
            BoolArray::from_iter([Some(false), Some(true), Some(true)]).into_array(),
        )])
        .unwrap(),
        Arc::new([all_null_agg]),
        4,
        10,
    )
    .unwrap();

    let mask = prune(&zone_map, &all_null(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, true]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn all_non_null_stat_fn_lowers_to_aggregate_field() {
    let all_non_null_agg = AllNonNull.bind(EmptyOptions);
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::from_fields(&[(
            all_non_null_agg.to_string(),
            BoolArray::from_iter([Some(true), Some(false), Some(false)]).into_array(),
        )])
        .unwrap(),
        Arc::new([all_non_null_agg]),
        4,
        10,
    )
    .unwrap();

    let mask = prune(&zone_map, &all_non_null(root())).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn lowered_dynamic_predicate_tracks_rhs_updates() -> VortexResult<()> {
    let max = Max.bind(NumericalAggregateOpts::skip_nans());
    let min = Min.bind(NumericalAggregateOpts::skip_nans());
    let zone_map = ZoneMap::try_new(
        PType::I32.into(),
        StructArray::from_fields(&[
            (
                max.to_string(),
                PrimitiveArray::new(buffer![5i32, 6i32, 7i32], Validity::AllValid).into_array(),
            ),
            (
                min.to_string(),
                PrimitiveArray::new(buffer![1i32, 2i32, 3i32], Validity::AllValid).into_array(),
            ),
        ])?,
        Arc::new([max, min]),
        3,
        10,
    )?;
    let ctx = &mut SESSION.create_execution_ctx();

    let threshold = Arc::new(AtomicI32::new(5));
    let rhs = Arc::clone(&threshold);
    let expr = dynamic(
        CompareOperator::Gt,
        move || Some(ScalarValue::from(rhs.load(Ordering::Relaxed))),
        PType::I32.into(),
        true,
        root(),
    );

    // Lower once, as the zoned reader does, and evaluate the lowered predicate after each
    // update of the dynamic value.
    let lowered = zone_map.lower_stats(falsify(&expr, PType::I32.into()))?;

    // A > 5 => A.max <= 5
    let mask = zone_map.prune_lowered(&lowered, &SESSION)?;
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        ctx
    );

    // A > 6 => A.max <= 6
    threshold.store(6, Ordering::Relaxed);
    let mask = zone_map.prune_lowered(&lowered, &SESSION)?;
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, true, false]),
        ctx
    );

    Ok(())
}

/// Returns the zone map of a `column_dtype` column that holds `stats`, each as an array of one
/// aggregate state for each zone.
fn zone_map_of(
    column_dtype: DType,
    stats: &[(Stat, ArrayRef)],
    zone_len: u64,
    row_count: u64,
) -> VortexResult<ZoneMap> {
    let aggregate_fns: Arc<[AggregateFnRef]> = stats
        .iter()
        .map(|(stat, _)| stat_aggregate_fn(*stat).vortex_expect("stat with an aggregate"))
        .collect();
    let fields: Vec<_> = aggregate_fns
        .iter()
        .zip(stats)
        .map(|(aggregate_fn, (_, states))| (aggregate_fn.to_string(), states.clone()))
        .collect();
    let array = StructArray::from_fields(&fields)?;
    ZoneMap::try_new(column_dtype, array, aggregate_fns, zone_len, row_count)
}

/// The falsifier of `root() IN list`, optionally after optimization prepares the list as a
/// set.
fn in_list_falsifier(
    dtype: &DType,
    list: Scalar,
    optimized: bool,
) -> VortexResult<BoundExpression> {
    let mut expr = in_list(root(), lit(list)).bind(dtype)?;
    if optimized {
        expr = expr.optimize_recursive()?;
    }
    Ok(expr
        .falsify(&SESSION)?
        .vortex_expect("constant IN list has a falsifier"))
}

/// `value` as a scalar of `dtype`, so that each dtype orders values as integers.
fn ordered_scalar(dtype: &DType, value: i64) -> Scalar {
    match dtype {
        DType::Utf8(_) => Scalar::utf8(format!("{value:04}"), Nullability::Nullable),
        _ => Scalar::from(Some(i32::try_from(value).vortex_expect("value fits i32"))),
    }
}

fn ordered_array(
    dtype: &DType,
    values: impl IntoIterator<Item = Option<i64>>,
) -> VortexResult<ArrayRef> {
    let mut builder = builder_with_capacity_in(dtype, 0, BufferAllocatorRef::static_ref());
    for value in values {
        builder.append_scalar(&value.map_or_else(
            || Scalar::null(dtype.clone()),
            |value| ordered_scalar(dtype, value),
        ))?;
    }
    Ok(builder.finish())
}

/// Above 16 members, a zone between two members is pruned. The list also holds a duplicate
/// and a null.
#[rstest]
fn large_in_list_prunes_gaps_between_members(
    #[values(
        DType::Primitive(PType::I32, Nullability::Nullable),
        DType::Utf8(Nullability::Nullable)
    )]
    dtype: DType,
    #[values(false, true)] optimized: bool,
) -> VortexResult<()> {
    let list = Scalar::list(
        Arc::new(dtype.clone()),
        (1..=20)
            .rev()
            .chain([10])
            .map(|value| ordered_scalar(&dtype, value * 10))
            .chain([Scalar::null(dtype.clone())])
            .collect(),
        Nullability::NonNullable,
    );
    // Zones below the members, on the first, in a gap, around a middle member, on the last,
    // above the members, and without stats.
    let mins = ordered_array(
        &dtype,
        [
            Some(0),
            Some(10),
            Some(11),
            Some(95),
            Some(200),
            Some(201),
            None,
        ],
    )?;
    let maxs = ordered_array(
        &dtype,
        [
            Some(5),
            Some(10),
            Some(19),
            Some(105),
            Some(200),
            Some(300),
            None,
        ],
    )?;
    let zone_map = zone_map_of(
        dtype.clone(),
        &[(Stat::Min, mins), (Stat::Max, maxs)],
        4,
        28,
    )?;
    let proof = in_list_falsifier(&dtype, list, optimized)?;
    assert_arrays_eq!(
        zone_map.prune(&proof, &SESSION)?.into_array(),
        BoolArray::from_iter([true, false, true, false, false, true, false]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

/// Above 16 members, a float order other than the total order prunes only by the list's
/// bounds.
#[test]
fn large_float_in_list_without_total_order_prunes_by_bounds() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
    let members = (0..20)
        .map(|value| Scalar::from(Some(f64::from(value * 10))))
        .collect();
    let expr = in_list_of_with_mode(
        root(),
        dtype.clone(),
        members,
        CompareMode::new(FloatOrder::Canonical),
    )?;
    let proof = falsify(&expr, dtype.clone());
    let zone_map = zone_map_of(
        dtype,
        &[
            (
                Stat::Min,
                PrimitiveArray::from_option_iter([Some(11.0f64), Some(200.0), Some(-5.0)])
                    .into_array(),
            ),
            (
                Stat::Max,
                PrimitiveArray::from_option_iter([Some(19.0f64), Some(300.0), Some(-1.0)])
                    .into_array(),
            ),
            (
                Stat::NaNCount,
                PrimitiveArray::new(buffer![0u64, 0, 0], Validity::AllValid).into_array(),
            ),
        ],
        4,
        12,
    )?;
    assert_arrays_eq!(
        zone_map.prune(&proof, &SESSION)?.into_array(),
        BoolArray::from_iter([false, true, true]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[rstest]
fn large_float_in_list_preserves_nan_and_signed_zero(
    #[values(false, true)] optimized: bool,
    #[values(false, true)] nan_stats: bool,
) -> VortexResult<()> {
    let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
    let list = Scalar::list(
        Arc::new(dtype.clone()),
        (10..30)
            .map(|value| Scalar::from(Some(f64::from(value))))
            .chain([Some(-0.0f64).into(), Some(f64::NAN).into()])
            .collect(),
        Nullability::NonNullable,
    );
    let bounds =
        PrimitiveArray::from_option_iter([Some(5.0f64), Some(5.0), Some(-0.0), Some(0.0), None])
            .into_array();
    let mut stats = vec![(Stat::Min, bounds.clone()), (Stat::Max, bounds)];
    if nan_stats {
        stats.push((
            Stat::NaNCount,
            PrimitiveArray::new(buffer![1u64, 0, 0, 0, 0], Validity::AllValid).into_array(),
        ));
    }
    let zone_map = zone_map_of(dtype.clone(), &stats, 4, 20)?;
    let proof = in_list_falsifier(&dtype, list, optimized)?;
    // Zone zero holds a matching NaN outside its finite extrema, so it must never be
    // pruned.
    let expected = if nan_stats {
        [false, true, false, true, false]
    } else {
        [false; 5]
    };
    assert_arrays_eq!(
        zone_map.prune(&proof, &SESSION)?.into_array(),
        BoolArray::from_iter(expected),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn row_count_prunes_short_trailing_zone() {
    let zone_map = zone_map_of(
        PType::U64.into(),
        &[(
            Stat::NullCount,
            PrimitiveArray::new(buffer![0u64, 0, 2], Validity::AllValid).into_array(),
        )],
        4,
        10,
    )
    .unwrap();

    let expr = is_not_null(root());
    let pruning_expr = falsify(&expr, PType::U64.into());

    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, false, true]),
        &mut SESSION.create_execution_ctx()
    );
}

/// `zone_len`, `row_count` and the zone-map length all come from the file and nothing ties them
/// together, so a file can claim more zone coverage than the layout has rows. Pruning must
/// report that rather than underflowing the per-zone row-count arithmetic.
#[rstest]
// 4 zones of 4 rows claims 12 rows of leading coverage for a 10-row layout. (3 zones of 4 is
// legal — 4 + 4 + 2 — and is what `row_count_prunes_short_trailing_zone` covers.)
#[case::zones_overrun_row_count(4, 4, 10)]
// The leading zones alone already exceed the row count.
#[case::leading_zones_overrun(8, 3, 10)]
// A zero row count with a non-empty zone map.
#[case::no_rows_but_zones_present(4, 2, 0)]
fn row_count_rejects_zones_overrunning_the_layout(
    #[case] zone_len: u64,
    #[case] num_zones: usize,
    #[case] row_count: u64,
) {
    let null_counts = PrimitiveArray::new(
        Buffer::<u64>::from_iter(std::iter::repeat_n(0u64, num_zones)),
        Validity::AllValid,
    )
    .into_array();
    let zone_map = zone_map_of(
        PType::U64.into(),
        &[(Stat::NullCount, null_counts)],
        zone_len,
        row_count,
    )
    .unwrap();

    let pruning_expr = falsify(&is_not_null(root()), PType::U64.into());
    let message = zone_map
        .prune(&pruning_expr, &SESSION)
        .err()
        .map(|err| err.to_string())
        .unwrap_or_default();
    assert!(
        message.contains("more than the"),
        "zone_len {zone_len} x {num_zones} zones over {row_count} rows should have been \
         rejected, got: {message}"
    );
}

#[test]
fn row_count_substitution_handles_empty_zone_map() {
    let zone_map = zone_map_of(
        PType::U64.into(),
        &[(
            Stat::NullCount,
            PrimitiveArray::new::<u64>(buffer![], Validity::AllValid).into_array(),
        )],
        4,
        0,
    )
    .unwrap();

    let expr = is_not_null(root());
    let pruning_expr = falsify(&expr, PType::U64.into());

    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_eq!(mask.len(), 0);
}

#[test]
fn is_null_falsification_uses_null_count() {
    let zone_map = zone_map_of(
        PType::U64.into(),
        &[(
            Stat::NullCount,
            PrimitiveArray::new(buffer![0u64, 4, 2], Validity::AllValid).into_array(),
        )],
        4,
        10,
    )
    .unwrap();

    let expr = is_null(root());
    let pruning_expr = falsify(&expr, PType::U64.into());

    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, false, false]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn float_cast_min_max_stat_fn_uses_source_nan_count() {
    let zone_map = zone_map_of(
        PType::F32.into(),
        &[
            (
                Stat::Max,
                PrimitiveArray::from_option_iter([Some(5.0f32), Some(5.0), None]).into_array(),
            ),
            (
                Stat::Min,
                PrimitiveArray::from_option_iter([Some(5.0f32), Some(5.0), None]).into_array(),
            ),
            (
                Stat::NaNCount,
                PrimitiveArray::new(buffer![1u64, 0, 0], Validity::AllValid).into_array(),
            ),
        ],
        4,
        12,
    )
    .unwrap();

    let cast_dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let expr = not_eq(cast(root(), cast_dtype), lit(5.0f64));
    let pruning_expr = falsify(&expr, PType::F32.into());

    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, false]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn row_count_prunes_all_null_uniform_zones() {
    let zone_map = zone_map_of(
        PType::U64.into(),
        &[(
            Stat::NullCount,
            PrimitiveArray::new(buffer![0u64, 4, 0], Validity::AllValid).into_array(),
        )],
        4,
        12,
    )
    .unwrap();

    let expr = is_not_null(root());
    let pruning_expr = falsify(&expr, PType::U64.into());

    // All three zones have length 4 (total rows = 12).
    let mask = zone_map.prune(&pruning_expr, &SESSION).unwrap();
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, false]),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn try_new_rejects_wrong_schema() -> VortexResult<()> {
    let null_counts = PrimitiveArray::new(buffer![0u32], Validity::AllValid).into_array();
    let error = zone_map_of(PType::U64.into(), &[(Stat::NullCount, null_counts)], 4, 4)
        .err()
        .expect("null counts must be nullable u64");
    assert!(
        error
            .to_string()
            .contains("Array dtype does not match expected zone map dtype")
    );
    Ok(())
}

#[test]
fn aggregate_stats_table_dtype_uses_display_names() {
    let dtype = aggregate_stats_table_dtype(
        &DType::Primitive(PType::I32, Nullability::NonNullable),
        &[
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Min.bind(NumericalAggregateOpts::skip_nans()),
            Sum.bind(NumericalAggregateOpts::skip_nans()),
        ],
    );

    assert_eq!(
        dtype.as_struct_fields().names().as_ref(),
        &[
            Max.bind(NumericalAggregateOpts::skip_nans()).to_string(),
            Min.bind(NumericalAggregateOpts::skip_nans()).to_string(),
            Sum.bind(NumericalAggregateOpts::skip_nans()).to_string(),
        ]
    );
}

#[test]
fn stat_column_cannot_shadow_the_row_count_field() -> VortexResult<()> {
    let null_count = NullCount.bind(EmptyOptions);
    // SAFETY: The null count field holds the counts for each zone. The extra field is unused.
    let zone_map = unsafe {
        ZoneMap::new_unchecked(
            PType::U64.into(),
            StructArray::from_fields(&[
                (
                    null_count.to_string(),
                    PrimitiveArray::new(buffer![0u64, 4, 2], Validity::AllValid).into_array(),
                ),
                (
                    ROW_COUNT_FIELD.to_string(),
                    PrimitiveArray::new(buffer![999u64, 999, 999], Validity::AllValid).into_array(),
                ),
            ])?,
            Arc::new([null_count]),
            4,
            10,
        )?
    };

    assert_ne!(zone_map.row_count_field.as_ref(), ROW_COUNT_FIELD);

    let expr = is_not_null(root());
    let pruning_expr = falsify(&expr, PType::U64.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION)?;
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([false, true, true]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn row_count_field_name_keeps_looking_until_it_is_free() {
    let taken = StructFields::new(
        FieldNames::from(["row_count", "row_count_"]),
        vec![PType::U64.into(), PType::U64.into()],
    );
    assert_eq!(row_count_field_name(&taken).as_ref(), "row_count__");

    let free = StructFields::new(FieldNames::from(["max"]), vec![PType::U64.into()]);
    assert_eq!(row_count_field_name(&free).as_ref(), ROW_COUNT_FIELD);
}

#[test]
fn constant_predicate_skips_per_zone_evaluation() -> VortexResult<()> {
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::try_new(FieldNames::empty(), vec![], 3, Validity::NonNullable)?,
        Arc::new([]),
        4,
        10,
    )?;

    let empty_list = Scalar::list(
        Arc::new(DType::Primitive(PType::U64, Nullability::NonNullable)),
        vec![],
        Nullability::NonNullable,
    );
    let expr = list_contains(lit(empty_list), root());
    let pruning_expr = falsify(&expr, PType::U64.into());
    let mask = zone_map.prune(&pruning_expr, &SESSION)?;
    assert_arrays_eq!(
        mask.into_array(),
        BoolArray::from_iter([true, true, true]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn duplicate_proofs_collapse_during_lowering() -> VortexResult<()> {
    let null_count = NullCount.bind(EmptyOptions);
    let null_count_name = null_count.to_string();
    let zone_map = ZoneMap::try_new(
        PType::U64.into(),
        StructArray::from_fields(&[(
            null_count_name.clone(),
            PrimitiveArray::new(buffer![0u64, 4, 2], Validity::AllValid).into_array(),
        )])?,
        Arc::new([null_count]),
        4,
        10,
    )?;
    let scope_dtype = zone_map.scope.dtype();

    let pruning_expr = falsify(&is_not_null(root()), PType::U64.into());
    let lowered = zone_map.lower_stats(pruning_expr)?;

    let expected = eq(
        get_item(null_count_name, root()),
        get_item(ROW_COUNT_FIELD, root()),
    )
    .bind(scope_dtype)?;
    assert_eq!(lowered, expected);
    Ok(())
}
