// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use prost::Message;
use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateDTypes;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::DynGroupedAccumulator;
use vortex_array::aggregate_fn::GroupedAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::dtype::PType;
use vortex_array::proto::expr as pb;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::SumV2;
use super::sum_v2;
use crate::sum::Sum;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn sum_with_options(array: &ArrayRef, options: NumericalAggregateOpts) -> VortexResult<Scalar> {
    let mut accumulator = Accumulator::try_new(SumV2, options, array.dtype().clone())?;
    accumulator.accumulate(array, &mut SESSION.create_execution_ctx())?;
    accumulator.finish()
}

#[test]
fn distinct_id_and_struct_partial() -> VortexResult<()> {
    let options = NumericalAggregateOpts::default();
    let aggregate = SumV2.bind(options);
    assert_eq!(aggregate.id().as_ref(), "vortex.sum_v2");

    let input_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let partial_dtype = SumV2
        .partial_dtype(&options, &input_dtype)
        .expect("supported sum_v2 dtype");
    assert_eq!(partial_dtype.nullability(), Nullable);
    let fields = partial_dtype.as_struct_fields();
    assert_eq!(fields.names().as_ref(), &["sum", "is_overflow", "is_empty"]);
    assert_eq!(
        fields.field("sum"),
        Some(DType::Primitive(PType::I64, Nullability::NonNullable))
    );

    let proto = aggregate.serialize_proto()?;
    let decoded = pb::AggregateFn::decode(proto.encode_to_vec().as_slice())?;
    let round_tripped = AggregateFnRef::from_proto(&decoded, &SESSION)?;
    assert_eq!(round_tripped, aggregate);
    Ok(())
}

#[test]
fn legacy_sum_is_unchanged() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let options = NumericalAggregateOpts::default();
    assert_eq!(Sum.bind(options).id().as_ref(), "vortex.sum");
    assert!(matches!(
        Sum.partial_dtype(&options, &dtype),
        Some(DType::Primitive(..))
    ));

    let mut legacy = Accumulator::try_new(Sum, NumericalAggregateOpts::default(), dtype.clone())?;
    let mut v2 = Accumulator::try_new(SumV2, NumericalAggregateOpts::default(), dtype)?;

    assert_eq!(
        legacy.finish()?.as_primitive().typed_value::<i64>(),
        Some(0)
    );
    assert!(v2.finish()?.is_null());
    Ok(())
}

#[rstest]
#[case::primitive(PrimitiveArray::from_option_iter([None::<i32>, None]).into_array())]
#[case::float(PrimitiveArray::from_option_iter::<f64, _>([None, None]).into_array())]
#[case::bool(BoolArray::from_iter([None::<bool>, None]).into_array())]
#[case::constant(
    ConstantArray::new(Scalar::null(DType::Primitive(PType::U32, Nullable)), 4).into_array()
)]
#[case::decimal(
    DecimalArray::new(
        buffer![0i64, 0],
        DecimalDType::new(10, 2),
        Validity::AllInvalid,
        &mut SESSION.create_execution_ctx(),
    )
    .into_array()
)]
fn all_null_is_null(#[case] array: ArrayRef) -> VortexResult<()> {
    assert!(sum_v2(&array, &mut SESSION.create_execution_ctx())?.is_null());
    Ok(())
}

#[test]
fn valid_zero_is_not_empty() -> VortexResult<()> {
    let zeros = PrimitiveArray::from_iter([0i32, 0]).into_array();
    assert_eq!(
        sum_v2(&zeros, &mut SESSION.create_execution_ctx())?
            .as_primitive()
            .typed_value::<i64>(),
        Some(0)
    );

    let false_values = BoolArray::from_iter([false, false]).into_array();
    assert_eq!(
        sum_v2(&false_values, &mut SESSION.create_execution_ctx())?
            .as_primitive()
            .typed_value::<u64>(),
        Some(0)
    );
    Ok(())
}

#[test]
fn all_nan_is_nonempty_zero_when_skipped() -> VortexResult<()> {
    let array =
        PrimitiveArray::new(buffer![f64::NAN, f64::NAN], Validity::NonNullable).into_array();
    assert_eq!(
        sum_v2(&array, &mut SESSION.create_execution_ctx())?
            .as_primitive()
            .typed_value::<f64>(),
        Some(0.0)
    );

    let included = sum_with_options(&array, NumericalAggregateOpts::include_nans())?;
    assert!(
        included
            .as_primitive()
            .typed_value::<f64>()
            .expect("non-null sum")
            .is_nan()
    );
    Ok(())
}

#[test]
fn ignores_ambiguous_legacy_sum_stat() -> VortexResult<()> {
    let array = PrimitiveArray::from_option_iter([None::<i32>, None]).into_array();
    array
        .statistics()
        .set(Stat::Sum, Precision::Exact(ScalarValue::from(0i64)));

    assert!(sum_v2(&array, &mut SESSION.create_execution_ctx())?.is_null());
    Ok(())
}

#[test]
fn nulls_and_chunk_boundaries_preserve_prefix_overflow() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values =
        PrimitiveArray::from_option_iter([Some(i64::MAX), Some(1), None, Some(-1)]).into_array();
    let split = ChunkedArray::try_new(
        [values.slice(0..2)?, values.slice(2..4)?],
        values.dtype().clone(),
    )?
    .into_array();
    assert!(sum_v2(&values, &mut ctx)?.is_null());
    assert!(sum_v2(&split, &mut ctx)?.is_null());

    let mut acc = Accumulator::try_new(
        SumV2,
        NumericalAggregateOpts::default(),
        values.dtype().clone(),
    )?;
    acc.accumulate(&values.slice(0..1)?, &mut ctx)?;
    acc.accumulate(&values.slice(1..4)?, &mut ctx)?;
    assert!(acc.finish()?.is_null());

    let mut grouped = GroupedAccumulator::try_new(
        SumV2,
        NumericalAggregateOpts::default(),
        values.dtype().clone(),
    )?;
    let group = ListViewArray::try_new(
        values,
        buffer![0i32].into_array(),
        buffer![4i32].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?;
    grouped.accumulate_list(&group.into_array(), &mut ctx)?;
    assert_arrays_eq!(
        grouped.finish()?,
        PrimitiveArray::from_option_iter([None::<i64>]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn overflow_is_explicit_and_absorbing() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let mut accumulator = Accumulator::try_new(SumV2, NumericalAggregateOpts::default(), dtype)?;
    let batch = PrimitiveArray::new(buffer![i64::MAX, 1, 7], Validity::NonNullable).into_array();
    accumulator.accumulate(&batch, &mut SESSION.create_execution_ctx())?;
    assert!(accumulator.is_saturated());

    let partial = accumulator.partial_scalar()?;
    let fields = partial.as_struct();
    assert_eq!(
        fields
            .field("sum")
            .and_then(|sum| sum.as_primitive().typed_value::<i64>()),
        Some(i64::MAX)
    );
    assert_eq!(
        fields
            .field("is_overflow")
            .and_then(|flag| flag.as_bool().value()),
        Some(true)
    );
    assert_eq!(
        fields
            .field("is_empty")
            .and_then(|flag| flag.as_bool().value()),
        Some(false)
    );
    assert!(accumulator.finish()?.is_null());
    Ok(())
}

#[test]
fn empty_chunk_is_a_merge_identity() -> VortexResult<()> {
    let value = PrimitiveArray::from_option_iter([Some(7i32)]).into_array();
    let empty = PrimitiveArray::from_option_iter([None::<i32>]).into_array();
    let chunked =
        ChunkedArray::try_new(vec![value, empty], DType::Primitive(PType::I32, Nullable))?
            .into_array();

    assert_eq!(
        sum_v2(&chunked, &mut SESSION.create_execution_ctx())?
            .as_primitive()
            .typed_value::<i64>(),
        Some(7)
    );
    Ok(())
}

/// An accumulator over the single `i64` value `value`.
fn accumulated(value: i64, ctx: &mut ExecutionCtx) -> VortexResult<Accumulator<SumV2>> {
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let mut acc = Accumulator::try_new(SumV2, NumericalAggregateOpts::default(), dtype)?;
    acc.accumulate(&PrimitiveArray::from_iter([value]).into_array(), ctx)?;
    Ok(acc)
}

#[test]
fn merge_from_empty_is_identity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let new_accumulator =
        || Accumulator::try_new(SumV2, NumericalAggregateOpts::default(), dtype.clone());

    let mut empty = new_accumulator()?;
    empty.merge_from(&mut new_accumulator()?)?;
    assert!(empty.final_scalar()?.is_null());

    empty.merge_from(&mut accumulated(7, &mut ctx)?)?;
    assert_eq!(
        empty.final_scalar()?.as_primitive().typed_value::<i64>(),
        Some(7)
    );

    let mut value_then_empty = accumulated(7, &mut ctx)?;
    value_then_empty.merge_from(&mut new_accumulator()?)?;
    assert_eq!(
        value_then_empty
            .final_scalar()?
            .as_primitive()
            .typed_value::<i64>(),
        Some(7)
    );
    Ok(())
}

#[test]
fn merge_from_overflow_is_absorbing() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let options = NumericalAggregateOpts::default();

    let mut combined = Accumulator::try_new(SumV2, options, dtype.clone())?;
    combined.merge_from(&mut accumulated(i64::MAX, &mut ctx)?)?;
    combined.merge_from(&mut accumulated(1, &mut ctx)?)?;
    assert!(combined.is_saturated());
    assert!(combined.final_scalar()?.is_null());

    // Further input cannot revive an overflowed sum, and the state keeps the last valid sum.
    combined.merge_from(&mut accumulated(i64::MAX, &mut ctx)?)?;
    let overflow_partial = combined.partial_scalar()?;
    let fields = overflow_partial.as_struct();
    assert_eq!(
        fields
            .field("sum")
            .and_then(|sum| sum.as_primitive().typed_value::<i64>()),
        Some(i64::MAX)
    );
    assert_eq!(
        fields
            .field("is_overflow")
            .and_then(|flag| flag.as_bool().value()),
        Some(true)
    );
    assert_eq!(
        fields
            .field("is_empty")
            .and_then(|flag| flag.as_bool().value()),
        Some(false)
    );

    // The overflow flag survives the scalar round trip.
    let dtypes = AggregateDTypes::try_new(&SumV2, &options, dtype)?;
    let propagated = SumV2.partial_from_scalar(dtypes.args(&options), &overflow_partial)?;
    assert!(SumV2.is_saturated(dtypes.args(&options), &propagated));
    assert!(
        SumV2
            .finalize_scalar(dtypes.args(&options), &propagated)?
            .is_null()
    );
    Ok(())
}

#[test]
fn grouped_primitive_tracks_empty_overflow_and_null_groups() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements =
        PrimitiveArray::from_option_iter([Some(5i64), None, Some(i64::MAX), Some(1)]).into_array();
    let groups = ListViewArray::try_new(
        elements,
        buffer![0i32, 0, 1, 2, 0].into_array(),
        buffer![1i32, 0, 1, 2, 1].into_array(),
        Validity::from_iter([true, true, true, true, false]),
        &mut ctx,
    )?
    .into_array();
    let mut accumulator = GroupedAccumulator::try_new(
        SumV2,
        NumericalAggregateOpts::default(),
        DType::Primitive(PType::I64, Nullable),
    )?;
    let mut ctx = SESSION.create_execution_ctx();
    accumulator.accumulate_list(&groups, &mut ctx)?;

    let result = accumulator.finish()?;
    let expected =
        PrimitiveArray::from_option_iter([Some(5i64), None, None, None, None]).into_array();
    assert_arrays_eq!(&result, &expected, &mut ctx);
    Ok(())
}

#[test]
fn grouped_bool_fallback_tracks_empty_groups() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = BoolArray::from_iter([Some(true), Some(true), None, None]).into_array();
    let groups = ListViewArray::try_new(
        elements,
        buffer![0i32, 2, 2].into_array(),
        buffer![2i32, 0, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let mut accumulator = GroupedAccumulator::try_new(
        SumV2,
        NumericalAggregateOpts::default(),
        DType::Bool(Nullable),
    )?;
    let mut ctx = SESSION.create_execution_ctx();
    accumulator.accumulate_list(&groups, &mut ctx)?;

    let result = accumulator.finish()?;
    let expected = PrimitiveArray::from_option_iter([Some(2u64), None, None]).into_array();
    assert_arrays_eq!(&result, &expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::all_valid(
    Validity::AllValid,
    [Some(10i64), None, None, Some(40)]
)]
#[case::all_invalid(Validity::AllInvalid, [None, None, None, None])]
#[case::some_invalid(
    Validity::from_iter([true, true, true, false]),
    [Some(10i64), None, None, None]
)]
fn finalize_struct_applies_partial_and_struct_validity(
    #[case] validity: Validity,
    #[case] expected: [Option<i64>; 4],
) -> VortexResult<()> {
    let partials = StructArray::try_new(
        FieldNames::from(["sum", "is_overflow", "is_empty"]),
        vec![
            PrimitiveArray::from_iter([10i64, 20, 30, 40]).into_array(),
            BoolArray::from_iter([false, true, false, false]).into_array(),
            BoolArray::from_iter([false, false, true, false]).into_array(),
        ],
        4,
        validity,
    )?
    .into_array();

    let options = NumericalAggregateOpts::default();
    let dtypes =
        AggregateDTypes::try_new(&SumV2, &options, DType::Primitive(PType::I64, Nullable))?;
    let result = SumV2.finalize(dtypes.args(&options), partials)?;
    let expected = PrimitiveArray::from_option_iter(expected).into_array();
    assert_arrays_eq!(&result, &expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

/// Grouped `sum_v2` of `elements` over list-view `groups` of `(offset, size)`.
fn grouped_sum_v2(
    elements: &ArrayRef,
    groups: &[(u32, u32)],
    validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let groups = ListViewArray::try_new(
        elements.clone(),
        PrimitiveArray::from_iter(groups.iter().map(|&(offset, _)| offset)).into_array(),
        PrimitiveArray::from_iter(groups.iter().map(|&(_, size)| size)).into_array(),
        validity,
        ctx,
    )?
    .into_array();
    let mut accumulator = GroupedAccumulator::try_new(
        SumV2,
        NumericalAggregateOpts::default(),
        elements.dtype().clone(),
    )?;
    accumulator.accumulate_list(&groups, ctx)?;
    accumulator.finish()
}

/// Scalar `sum_v2` of each group's slice, null for null groups: what the grouped kernels must
/// match.
fn reference_sums(
    elements: &ArrayRef,
    groups: &[(u32, u32)],
    validity: &Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let dtype = SumV2
        .return_dtype(&NumericalAggregateOpts::default(), elements.dtype())
        .ok_or_else(|| vortex_error::vortex_err!("no sum dtype"))?;
    let valid = validity.execute_mask(groups.len(), ctx)?;
    let mut builder =
        vortex_array::builders::builder_with_capacity_in(&dtype, groups.len(), ctx.allocator());
    for (group, &(offset, size)) in groups.iter().enumerate() {
        let sum = if valid.value(group) {
            let slice = elements.slice(offset as usize..(offset + size) as usize)?;
            sum_v2(&slice, ctx)?
        } else {
            Scalar::null(dtype.clone())
        };
        builder.append_scalar(&sum)?;
    }
    Ok(builder.finish())
}

/// Grouped `sum_v2` over bool elements matches summing each group on its own: groups that come
/// out of order, overlap, are null or empty, or hold only null elements.
#[rstest]
#[case::bool(
    BoolArray::from_iter([Some(true), None, Some(false), Some(true), None, None, Some(true)]).into_array(),
    vec![(0, 4), (4, 2), (2, 0), (1, 6), (3, 1)],
    Validity::from_iter([true, true, true, true, false]),
)]
#[case::bool_non_nullable(
    BoolArray::from_iter([true, false, true, true, false]).into_array(),
    vec![(0, 5), (1, 1), (5, 0), (2, 2)],
    Validity::NonNullable,
)]
#[case::bool_all_null(
    BoolArray::from_iter([None::<bool>, None, None]).into_array(),
    vec![(0, 3), (1, 0), (2, 1)],
    Validity::NonNullable,
)]
fn grouped_kernels_match_per_group_sums(
    #[case] elements: ArrayRef,
    #[case] groups: Vec<(u32, u32)>,
    #[case] validity: Validity,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let result = grouped_sum_v2(&elements, &groups, validity.clone(), &mut ctx)?;
    let expected = reference_sums(&elements, &groups, &validity, &mut ctx)?;
    assert_arrays_eq!(&result, &expected, &mut ctx);
    Ok(())
}
