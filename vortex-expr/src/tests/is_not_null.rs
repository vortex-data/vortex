// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::dict::has_fallible_scalar_fn;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ArrayReduceNode;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayExprExt;
use crate::BoundExpression;
use crate::Expression;
use crate::and;
use crate::cast;
use crate::checked_add;
use crate::col;
use crate::eq;
use crate::fill_null;
use crate::get_item;
use crate::is_not_null;
use crate::lit;
use crate::not;
use crate::or;
use crate::pack;
use crate::root;
use crate::test_harness;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

#[test]
fn dtype() {
    let dtype = test_harness::struct_dtype();
    assert_eq!(
        is_not_null(root()).return_dtype(&dtype).unwrap(),
        DType::Bool(Nullability::NonNullable)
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
fn reduce_to_constant() -> VortexResult<()> {
    let dtype = bool_dtype();
    assert_eq!(
        optimized(is_not_null(col("b")), &dtype)?,
        lit(true).bind(&dtype)?
    );
    Ok(())
}

#[test]
fn reduce_kleene() -> VortexResult<()> {
    let dtype = bool_dtype();
    let and_opt = optimized(is_not_null(and(col("a"), col("b"))), &dtype)?;
    assert_eq!(
        and_opt,
        or(is_not_null(col("a")), not(col("b"))).bind(&dtype)?
    );
    let or_opt = optimized(is_not_null(or(col("a"), col("b"))), &dtype)?;
    assert_eq!(or_opt, or(is_not_null(col("a")), col("b")).bind(&dtype)?);

    let mut ctx = SESSION.create_execution_ctx();
    let input = StructArray::from_fields(&[
        (
            "a",
            BoolArray::from_iter([Some(true), Some(false), None, Some(true), Some(false), None])
                .into_array(),
        ),
        (
            "b",
            BoolArray::from_iter([true, true, true, false, false, false]).into_array(),
        ),
    ])?
    .into_array();

    assert_arrays_eq!(
        input.clone().apply(&is_not_null(and(col("a"), col("b"))))?,
        BoolArray::from_iter([true, true, false, true, true, true]),
        &mut ctx
    );
    assert_arrays_eq!(
        input.apply(&is_not_null(or(col("a"), col("b"))))?,
        BoolArray::from_iter([true, true, true, true, true, false]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn evaluate_mask() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let test_array =
        PrimitiveArray::from_option_iter(vec![Some(1), None, Some(2), None, Some(3)]).into_array();

    let result = test_array.apply(&is_not_null(root()))?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, false, true, false, true]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn evaluate_all_true() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let test_array = buffer![1, 2, 3, 4, 5].into_array();

    let result = test_array.apply(&is_not_null(root()))?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, true, true, true, true]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn evaluate_all_false() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let test_array =
        PrimitiveArray::from_option_iter(vec![None::<i32>, None, None, None, None]).into_array();
    assert_arrays_eq!(
        test_array.apply(&is_not_null(root()))?,
        BoolArray::from_iter([false, false, false, false, false]),
        &mut ctx
    );

    assert_arrays_eq!(
        NullArray::new(4).into_array().apply(&is_not_null(root()))?,
        BoolArray::from_iter([false, false, false, false]),
        &mut ctx
    );

    let empty = PrimitiveArray::empty::<i32>(Nullability::Nullable).into_array();
    assert_arrays_eq!(
        empty.apply(&is_not_null(root()))?,
        BoolArray::from_iter(std::iter::empty::<bool>()),
        &mut ctx
    );
    Ok(())
}

#[test]
fn evaluate_struct() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let test_array = StructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_option_iter(vec![Some(1), None, Some(2), None, Some(3)]).into_array(),
    )])?
    .into_array();

    let result = test_array.apply(&is_not_null(get_item("a", root())))?;
    assert_arrays_eq!(
        result,
        BoolArray::from_iter([true, false, true, false, true]),
        &mut ctx
    );
    Ok(())
}

#[test]
fn test_display() {
    let expr = is_not_null(get_item("name", root()));
    assert_eq!(expr.to_string(), "is_not_null($.name)");

    let expr2 = is_not_null(root());
    assert_eq!(expr2.to_string(), "is_not_null($)");
}

#[rstest]
#[case::null_assert_cast(
    is_not_null(cast(root(), DType::Primitive(PType::I32, Nullability::NonNullable))),
    PrimitiveArray::from_option_iter([Some(1i32), None]).into_array()
)]
#[case::narrowing_cast(
    is_not_null(cast(root(), DType::Primitive(PType::I8, Nullability::Nullable))),
    PrimitiveArray::from_option_iter([Some(1000i64), None]).into_array()
)]
#[case::strict_parent(
    is_not_null(eq(checked_add(col("a"), lit(1i8)), col("b"))),
    StructArray::try_new(
        ["a", "b"].into(),
        vec![
            buffer![i8::MAX].into_array(),
            PrimitiveArray::from_option_iter([Some(0i8)]).into_array(),
        ],
        1,
        Validity::NonNullable,
    )?
    .into_array()
)]
#[case::kleene_and(
    is_not_null(and(
        cast(col("x"), DType::Bool(Nullability::Nullable)),
        cast(col("y"), DType::Bool(Nullability::NonNullable)),
    )),
    StructArray::try_new(
        ["x", "y"].into(),
        vec![
            BoolArray::from_iter([true]).into_array(),
            BoolArray::from_iter([None::<bool>]).into_array(),
        ],
        1,
        Validity::NonNullable,
    )?
    .into_array()
)]
#[case::fill_null(
    is_not_null(fill_null(
        cast(root(), DType::Primitive(PType::I8, Nullability::Nullable)),
        lit(Scalar::primitive(0i8, Nullability::Nullable)),
    )),
    buffer![1000i64].into_array()
)]
#[case::pack(
    is_not_null(pack(
        [("a", cast(root(), DType::Primitive(PType::I8, Nullability::NonNullable)))],
        Nullability::NonNullable,
    )),
    buffer![1000i64].into_array()
)]
fn preserves_fallible_errors_under_is_not_null(
    #[case] expr: Expression,
    #[case] input: ArrayRef,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let bound = expr.bind(input.dtype())?;

    assert_eq!(bound.optimize()?, bound);

    let result = input.apply_bound(&bound)?;

    assert!(result.execute::<Canonical>(&mut ctx).is_err());

    Ok(())
}

#[test]
fn infallible_widening_cast_reduces_under_is_not_null() -> VortexResult<()> {
    let i32_nullable = DType::Primitive(PType::I32, Nullability::Nullable);
    let i32_non_null = DType::Primitive(PType::I32, Nullability::NonNullable);
    let i64_nullable = DType::Primitive(PType::I64, Nullability::Nullable);
    let i64_non_null = DType::Primitive(PType::I64, Nullability::NonNullable);

    assert_eq!(
        optimized(is_not_null(cast(root(), i64_nullable)), &i32_nullable)?,
        is_not_null(root()).bind(&i32_nullable)?
    );
    assert_eq!(
        optimized(is_not_null(cast(root(), i64_non_null)), &i32_non_null)?,
        lit(true).bind(&i32_non_null)?
    );

    Ok(())
}

#[test]
fn shared_dag_infallibility_is_linear() -> VortexResult<()> {
    let mut expr_dag = root();
    for _ in 0..30 {
        expr_dag = and(expr_dag.clone(), expr_dag);
    }
    assert!(expr_dag.is_infallible());

    let mut bound_dag = root().bind(&DType::Bool(Nullability::NonNullable))?;
    let and_fn = Boolean.bind(BooleanOperator::And);
    for _ in 0..30 {
        bound_dag = BoundExpression::try_new(and_fn.clone(), [bound_dag.clone(), bound_dag])?;
    }
    assert!(bound_dag.is_infallible());

    let mut array_dag = BoolArray::from_iter([true, false]).into_array();
    for _ in 0..30 {
        array_dag = array_dag.boolean(array_dag.clone(), BooleanOperator::And)?;
    }
    assert!(ArrayReduceNode::new(&array_dag).is_infallible()?);
    assert!(!has_fallible_scalar_fn(&array_dag));

    Ok(())
}

#[test]
fn test_is_not_null_is_not_strict() {
    assert!(
        !is_not_null(col("a"))
            .as_scalar()
            .is_some_and(|f| f.signature().is_strict())
    );
}
