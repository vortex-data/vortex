// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::test_harness::ExpectedOutcome;
use vortex_array::test_harness::assert_execution_paths;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::cast;
use vortex_expr::checked_add;
use vortex_expr::col;
use vortex_expr::get_item;
use vortex_expr::gt;
use vortex_expr::is_not_null;
use vortex_expr::lit;
use vortex_expr::not;
use vortex_expr::or;
use vortex_expr::pack;
use vortex_expr::root;
use vortex_expr::test_harness;
use vortex_session::VortexSession;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;
use vortex_temporal::expr::timestamp_to_date;

use crate::builtins::ArrayFunctions;
use crate::expr::case_when;
use crate::expr::is_null;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    vortex_temporal::initialize(&session);
    session
});

#[derive(Clone, Copy)]
enum ExpectedValidity {
    Mask([bool; 2]),
    Error,
}

#[track_caller]
fn assert_validity_result(
    array: ArrayRef,
    expected: ExpectedValidity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    match expected {
        ExpectedValidity::Mask(bits) => assert_arrays_eq!(array, BoolArray::from_iter(bits), ctx),
        ExpectedValidity::Error => assert!(array.execute::<BoolArray>(ctx).is_err()),
    }

    Ok(())
}

/// Compares direct validity with both null checks before and after optimization.
#[track_caller]
fn assert_nested_validity(
    input: ArrayRef,
    expr: Expression,
    expected: ExpectedValidity,
) -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let array = input.clone().apply(&expr)?;

    if array.dtype().is_nullable() {
        let validity = array.validity()?.to_array(array.len());
        assert_validity_result(validity, expected, ctx)?;
    }

    let nulls = match expected {
        ExpectedValidity::Mask(bits) => ExpectedValidity::Mask(bits.map(|valid| !valid)),
        ExpectedValidity::Error => ExpectedValidity::Error,
    };
    let dtype = input.dtype();
    let checks = [
        (expr.bind(dtype)?.validity()?, expected),
        (is_not_null(expr.clone()).bind(dtype)?, expected),
        (is_null(expr).bind(dtype)?, nulls),
    ];

    for (check, expected) in checks {
        let optimized = check.optimize()?;
        assert_validity_result(input.clone().apply_bound(&check)?, expected, ctx)?;
        assert_validity_result(input.clone().apply_bound(&optimized)?, expected, ctx)?;
    }

    Ok(())
}

#[rstest]
#[case::hidden(false, ExpectedValidity::Mask([true, false]))]
#[case::visible(true, ExpectedValidity::Error)]
fn nested_validity_struct_cast(
    #[case] valid: bool,
    #[case] expected: ExpectedValidity,
) -> VortexResult<()> {
    let input = StructArray::try_new(
        ["a"].into(),
        [buffer![1_i64, 1000].into_array()],
        2,
        Validity::from_iter([true, valid]),
    )?
    .into_array();
    let target = DType::Struct(
        StructFields::new(
            ["a"].into(),
            vec![DType::Primitive(PType::I8, Nullability::NonNullable)],
        ),
        Nullability::Nullable,
    );

    assert_nested_validity(input, cast(root(), target), expected)
}

#[test]
fn nested_validity_projected_null() -> VortexResult<()> {
    let input = StructArray::try_new(
        ["a"].into(),
        [buffer![1_i64, 2].into_array()],
        2,
        Validity::from_iter([true, false]),
    )?
    .into_array();
    let target = DType::Primitive(PType::I64, Nullability::NonNullable);

    assert_nested_validity(input, cast(col("a"), target), ExpectedValidity::Error)
}

#[rstest]
#[case::gap(2, [true, true])]
#[case::null_list(1, [true, false])]
fn nested_validity_list_view(#[case] offset: u32, #[case] valid: [bool; 2]) -> VortexResult<()> {
    let input = ListViewArray::try_new(
        buffer![1_i64, 1000, 2].into_array(),
        buffer![0_u32, offset].into_array(),
        buffer![1_u32, 1].into_array(),
        Validity::from_iter(valid),
        &mut SESSION.create_execution_ctx(),
    )?
    .into_array();
    let element = DType::Primitive(PType::I8, Nullability::NonNullable);
    let target = DType::List(element.into(), Nullability::Nullable);

    assert_nested_validity(input, cast(root(), target), ExpectedValidity::Mask(valid))
}

#[test]
fn nested_validity_fixed_size_list() -> VortexResult<()> {
    let input = FixedSizeListArray::try_new(
        buffer![1_i64, 2, 1000, 4].into_array(),
        2,
        Validity::from_iter([true, false]),
        2,
    )?
    .into_array();
    let element = DType::Primitive(PType::I8, Nullability::NonNullable);
    let target = DType::FixedSizeList(element.into(), 2, Nullability::Nullable);

    assert_nested_validity(
        input,
        cast(root(), target),
        ExpectedValidity::Mask([true, false]),
    )
}

#[test]
fn nested_validity_skips_untaken_branch() -> VortexResult<()> {
    let input = PrimitiveArray::from_option_iter([Some(1_i8), Some(i8::MAX)]).into_array();
    let expr = case_when(
        gt(root(), lit(1_i8)),
        lit(0_i8),
        checked_add(root(), lit(1_i8)),
    );

    assert_nested_validity(input, expr, ExpectedValidity::Mask([true, true]))
}

#[test]
fn nested_validity_probes_only_the_requested_row() -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let input = PrimitiveArray::from_option_iter([Some(1_i8), Some(i8::MAX), None]).into_array();
    let sum = input.apply(&checked_add(root(), lit(1_i8)))?;
    let mut repeated = sum.repeated_probe();

    assert!(sum.probe().execute_is_valid(0, ctx)?);
    assert!(repeated.execute_is_valid(0, ctx)?);
    assert!(sum.probe().execute_is_valid(1, ctx).is_err());
    assert!(repeated.execute_is_valid(1, ctx).is_err());
    assert!(!sum.probe().execute_is_valid(2, ctx)?);
    assert!(!repeated.execute_is_valid(2, ctx)?);

    Ok(())
}

#[test]
fn dtype() {
    let dtype = test_harness::struct_dtype();
    assert_eq!(
        is_null(root()).return_dtype(&dtype).unwrap(),
        DType::Bool(Nullability::NonNullable)
    );
}

#[test]
fn evaluate_mask() {
    let test_array =
        PrimitiveArray::from_option_iter(vec![Some(1), None, Some(2), None, Some(3)]).into_array();
    let expected = [false, true, false, true, false];

    let result = test_array.clone().apply(&is_null(root())).unwrap();

    assert_eq!(result.len(), test_array.len());
    assert_eq!(result.dtype(), &DType::Bool(Nullability::NonNullable));

    for (i, expected_value) in expected.iter().enumerate() {
        assert_eq!(
            result
                .execute_scalar(i, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::bool(*expected_value, Nullability::NonNullable)
        );
    }
}

#[test]
fn evaluate_all_false() {
    let test_array = buffer![1, 2, 3, 4, 5].into_array();

    let result = test_array.clone().apply(&is_null(root())).unwrap();

    assert_eq!(result.len(), test_array.len());
    // All values should be false (non-nullable input)
    for i in 0..result.len() {
        assert_eq!(
            result
                .execute_scalar(i, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::bool(false, Nullability::NonNullable)
        );
    }
}

#[test]
fn evaluate_all_true() {
    let test_array =
        PrimitiveArray::from_option_iter(vec![None::<i32>, None, None, None, None]).into_array();

    let result = test_array.clone().apply(&is_null(root())).unwrap();

    assert_eq!(result.len(), test_array.len());
    // All values should be true (all nulls)
    for i in 0..result.len() {
        assert_eq!(
            result
                .execute_scalar(i, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::bool(true, Nullability::NonNullable)
        );
    }
}

#[test]
fn evaluate_struct() {
    let test_array = StructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_option_iter(vec![Some(1), None, Some(2), None, Some(3)]).into_array(),
    )])
    .unwrap()
    .into_array();
    let expected = [false, true, false, true, false];

    let result = test_array
        .clone()
        .apply(&is_null(get_item("a", root())))
        .unwrap();

    assert_eq!(result.len(), test_array.len());
    assert_eq!(result.dtype(), &DType::Bool(Nullability::NonNullable));

    for (i, expected_value) in expected.iter().enumerate() {
        assert_eq!(
            result
                .execute_scalar(i, &mut SESSION.create_execution_ctx())
                .unwrap(),
            Scalar::bool(*expected_value, Nullability::NonNullable)
        );
    }
}

#[test]
fn test_display() {
    let expr = is_null(get_item("name", root()));
    assert_eq!(expr.to_string(), "vortex.is_null($.name)");

    let expr2 = is_null(root());
    assert_eq!(expr2.to_string(), "vortex.is_null($)");
}

#[test]
fn test_is_null_is_not_strict() {
    assert!(
        !is_null(col("a"))
            .as_scalar()
            .is_some_and(|f| f.signature().is_strict())
    );
}

fn bool_dtype() -> DType {
    let names = ["a", "b"].into();
    let fields = vec![
        DType::Bool(Nullability::Nullable),
        DType::Bool(Nullability::NonNullable),
    ];
    DType::Struct(StructFields::new(names, fields), Nullability::NonNullable)
}

fn optimized(expr: Expression, scope: &DType) -> VortexResult<BoundExpression> {
    expr.bind(scope)?.optimize()
}

#[test]
fn is_null_preserves_nested_cast_overflow() -> VortexResult<()> {
    let input = buffer![i64::MAX].into_array();
    let narrowed = cast(root(), DType::Primitive(PType::I32, Nullability::Nullable));
    let check = is_null(is_not_null(narrowed)).bind(input.dtype())?;

    assert_eq!(check.optimize()?, check);
    assert_execution_paths(
        &[input],
        |inputs| inputs[0].clone().apply_bound(&check),
        ExpectedOutcome::Error,
        &mut SESSION.create_execution_ctx(),
    );

    Ok(())
}

#[rstest]
#[case::is_null_non_nullable(is_null, Nullability::NonNullable)]
#[case::is_null_nullable(is_null, Nullability::Nullable)]
#[case::is_not_null_non_nullable(is_not_null, Nullability::NonNullable)]
#[case::is_not_null_nullable(is_not_null, Nullability::Nullable)]
fn null_check_preserves_date_overflow(
    #[case] null_check: fn(Expression) -> Expression,
    #[case] nullability: Nullability,
) -> VortexResult<()> {
    let input = ExtensionArray::try_new(
        Timestamp::new(TimeUnit::Seconds, nullability).erased(),
        PrimitiveArray::new(buffer![i64::MAX], nullability.into()).into_array(),
    )?
    .into_array();

    let check = null_check(timestamp_to_date(root())).bind(input.dtype())?;

    assert_eq!(check.optimize()?, check);
    assert_execution_paths(
        &[input],
        |inputs| inputs[0].clone().apply_bound(&check),
        ExpectedOutcome::Error,
        &mut SESSION.create_execution_ctx(),
    );

    Ok(())
}

#[rstest]
#[case::is_null(is_null)]
#[case::is_not_null(is_not_null)]
fn null_check_preserves_date_overflow_after_chunk_pushdown(
    #[case] null_check: fn(Expression) -> Expression,
) -> VortexResult<()> {
    let dtype = Timestamp::new(TimeUnit::Seconds, Nullability::NonNullable).erased();
    let first = ExtensionArray::try_new(dtype.clone(), buffer![0i64].into_array())?;
    let second = ExtensionArray::try_new(dtype.clone(), buffer![i64::MAX].into_array())?;
    let input = ChunkedArray::try_new(
        [first.into_array(), second.into_array()],
        DType::Extension(dtype),
    )?
    .into_array();

    let check = null_check(timestamp_to_date(root())).bind(input.dtype())?;

    assert_eq!(check.optimize()?, check);

    let result = input.apply_bound(&check)?;
    let ctx = &mut SESSION.create_execution_ctx();
    assert!(result.clone().execute::<BoolArray>(ctx).is_err());
    assert!(result.execute_scalar(1, ctx).is_err());

    Ok(())
}

#[test]
fn reduce_to_constant() -> VortexResult<()> {
    let dtype = bool_dtype();
    assert_eq!(
        optimized(is_null(col("b")), &dtype)?,
        lit(false).bind(&dtype)?
    );
    Ok(())
}

/// Rules 1 and 2 of `reduce_null_check`: a null check of `and`/`or` with one non-nullable side.
#[test]
fn reduce_kleene() -> VortexResult<()> {
    let dtype = bool_dtype();
    assert_eq!(
        optimized(is_null(and(col("a"), col("b"))), &dtype)?,
        and(is_null(col("a")), col("b")).bind(&dtype)?
    );
    assert_eq!(
        optimized(is_null(or(col("a"), col("b"))), &dtype)?,
        and(is_null(col("a")), not(col("b"))).bind(&dtype)?
    );
    Ok(())
}

/// A nullable `pack` is never null, so its null check folds to `false`, which then decides an
/// enclosing `and`.
#[test]
fn reduce_null_check_of_valid_nullable_pack() -> VortexResult<()> {
    let dtype = bool_dtype();
    let packed = is_null(pack([("x", col("a"))], Nullability::Nullable));
    assert_eq!(
        packed.bind(&dtype)?.optimize_recursive()?,
        lit(false).bind(&dtype)?
    );
    assert_eq!(
        and(col("b"), packed).bind(&dtype)?.optimize_recursive()?,
        lit(false).bind(&dtype)?
    );
    Ok(())
}

#[test]
fn test_isnull_and_reduce() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let left = BoolArray::from_iter([Some(true), Some(true), None]).into_array();
    let right = BoolArray::from_iter([true, false, true]).into_array();

    // IsNull(and(x, y)) -> and(IsNull(x), y) -> and(not(x.validity), y)
    //            ^ nullable
    for (lhs, rhs) in [(left.clone(), right.clone()), (right.clone(), left)] {
        let array = lhs
            .boolean(rhs, BooleanOperator::And)?
            .is_null()?
            .optimize_ctx(&SESSION)?;
        assert_eq!(
            *array.as_::<ExactScalarFn<Boolean>>().options,
            BooleanOperator::And
        );
        assert_arrays_eq!(
            array.as_::<ScalarFn>().get_child(0), // not(left.validity())
            BoolArray::from_iter([false, false, true]),
            &mut ctx
        );
        assert_arrays_eq!(array.as_::<ScalarFn>().get_child(1), right, &mut ctx);
        assert_arrays_eq!(array, BoolArray::from_iter([false, false, true]), &mut ctx);
    }
    Ok(())
}

/// A non-nullable input is never null, and a nullable input is null where its validity is false.
#[test]
fn reduces_through_validity() -> VortexResult<()> {
    let ctx = &mut SESSION.create_execution_ctx();
    let validity = BoolArray::from_iter([true, false, true]).into_array();
    assert_arrays_eq!(validity.is_null()?, ConstantArray::new(false, 3), ctx);

    let nullable =
        PrimitiveArray::new(buffer![1, 2, 3], Validity::Array(validity.clone())).into_array();
    assert_arrays_eq!(nullable.is_null()?, validity.not()?, ctx);
    Ok(())
}

#[test]
fn empty_constant_chunk_is_null() -> VortexResult<()> {
    let array = ChunkedArray::try_new(
        vec![
            ConstantArray::new(Some(1u64), 0).into_array(),
            PrimitiveArray::from_iter(vec![2u64])
                .into_array()
                .cast(DType::Primitive(PType::U64, Nullability::Nullable))?,
        ],
        DType::Primitive(PType::U64, Nullability::Nullable),
    )?
    .into_array();

    let result = array.apply(&is_null(root()))?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([false]),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}
