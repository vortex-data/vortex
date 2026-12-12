// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::NullArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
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
use crate::get_item;
use crate::is_not_null;
use crate::lit;
use crate::not;
use crate::or;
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

#[test]
fn preserves_fallible_cast_and_numeric_under_null_check() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Nullable-to-non-nullable cast must not fold away the null assertion.
    let i32_nullable = DType::Primitive(PType::I32, Nullability::Nullable);
    let i32_non_null = DType::Primitive(PType::I32, Nullability::NonNullable);
    let null_assert = is_not_null(cast(root(), i32_non_null));
    assert_eq!(
        optimized(null_assert.clone(), &i32_nullable)?,
        null_assert.bind(&i32_nullable)?
    );
    let null_input = PrimitiveArray::from_option_iter([Some(1i32), None]).into_array();
    assert!(
        null_input
            .apply(&null_assert)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    // Narrowing cast to nullable or non-nullable target must not drop overflow errors.
    let i64_nullable = DType::Primitive(PType::I64, Nullability::Nullable);
    let i64_non_null = DType::Primitive(PType::I64, Nullability::NonNullable);
    let i8_nullable = DType::Primitive(PType::I8, Nullability::Nullable);
    let i8_non_null = DType::Primitive(PType::I8, Nullability::NonNullable);

    let narrow_nullable = is_not_null(cast(root(), i8_nullable));
    assert_eq!(
        optimized(narrow_nullable.clone(), &i64_nullable)?,
        narrow_nullable.bind(&i64_nullable)?
    );
    assert!(
        PrimitiveArray::from_option_iter([Some(1000i64), None])
            .into_array()
            .apply(&narrow_nullable)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    let narrow_non_null = is_not_null(cast(root(), i8_non_null));
    assert_eq!(
        optimized(narrow_non_null.clone(), &i64_non_null)?,
        narrow_non_null.bind(&i64_non_null)?
    );
    assert!(
        buffer![1000i64]
            .into_array()
            .apply(&narrow_non_null)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    // Fallible strict scalar functions (checked arithmetic) must not be eliminated either.
    let i8_add = is_not_null(checked_add(root(), lit(1i8)));
    assert_eq!(
        optimized(
            i8_add.clone(),
            &DType::Primitive(PType::I8, Nullability::Nullable)
        )?,
        i8_add.bind(&DType::Primitive(PType::I8, Nullability::Nullable))?
    );
    assert!(
        PrimitiveArray::from_option_iter([Some(i8::MAX)])
            .into_array()
            .apply(&i8_add)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );

    // Controls: infallible widening casts still reduce.
    assert_eq!(
        optimized(is_not_null(cast(root(), i64_nullable)), &i32_nullable)?,
        is_not_null(root()).bind(&i32_nullable)?
    );
    assert_eq!(
        optimized(
            is_not_null(cast(root(), i64_non_null)),
            &DType::Primitive(PType::I32, Nullability::NonNullable)
        )?,
        lit(true).bind(&DType::Primitive(PType::I32, Nullability::NonNullable))?
    );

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
