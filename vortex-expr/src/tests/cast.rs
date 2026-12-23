// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::ArrayExprExt;
use crate::Expression;
use crate::assert_not_null;
use crate::bound;
use crate::cast;
use crate::get_item;
use crate::lit;
use crate::root;
use crate::test_harness;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

#[test]
fn dtype() {
    let dtype = test_harness::struct_dtype();
    assert_eq!(
        cast(root(), DType::Bool(Nullability::NonNullable))
            .return_dtype(&dtype)
            .unwrap(),
        DType::Bool(Nullability::NonNullable)
    );
}

#[test]
fn assert_not_null_infers_the_result_from_each_binding() -> VortexResult<()> {
    let expr = assert_not_null(root());

    for dtype in [
        DType::Bool(Nullability::Nullable),
        DType::Utf8(Nullability::Nullable),
    ] {
        let bound = bound::assert_not_null(bound::root(dtype.clone()))?;

        assert_eq!(bound.dtype(), &dtype.as_nonnullable());
        assert_eq!(expr.bind(&dtype)?, bound);
    }

    assert!(expr.bind(&DType::Null).is_err());

    Ok(())
}

#[test]
fn replace_children() -> VortexResult<()> {
    let dtype = DType::Bool(Nullability::Nullable);
    let expr = cast(root(), dtype.clone());
    let replaced = expr.with_children(vec![get_item("a", root())])?;
    assert_eq!(replaced, cast(get_item("a", root()), dtype));
    Ok(())
}

#[test]
fn evaluate() {
    let test_array = StructArray::from_fields(&[
        ("a", buffer![0i32, 1, 2].into_array()),
        ("b", buffer![4i64, 5, 6].into_array()),
    ])
    .unwrap()
    .into_array();

    let expr: Expression = cast(
        get_item("a", root()),
        DType::Primitive(PType::I64, Nullability::NonNullable),
    );
    let result = test_array.apply(&expr).unwrap();

    assert_eq!(
        result.dtype(),
        &DType::Primitive(PType::I64, Nullability::NonNullable)
    );
    assert_arrays_eq!(
        result,
        buffer![0i64, 1, 2].into_array(),
        &mut SESSION.create_execution_ctx()
    );
}

#[test]
fn simplify_folds_cast_of_literal() -> VortexResult<()> {
    let expr = cast(
        lit(3i32),
        DType::Primitive(PType::F64, Nullability::NonNullable),
    );
    let optimized = expr.bind(&test_harness::struct_dtype())?.optimize()?;

    let scalar = optimized
        .as_opt::<Literal>()
        .ok_or_else(|| vortex_err!("expected a bare literal, got {optimized}"))?;
    assert_eq!(scalar, &Scalar::primitive(3.0f64, Nullability::NonNullable));
    Ok(())
}

#[test]
fn folded_struct_cast_matches_by_name() -> VortexResult<()> {
    let required = Nullability::NonNullable;
    let int = DType::from(PType::I32);
    let source = DType::struct_([("a", int.clone()), ("b", int.clone())], required);
    let target = DType::struct_([("b", int.clone()), ("a", int)], required);
    let value = Scalar::struct_(source, [Scalar::from(1i32), Scalar::from(2i32)]);
    let optimized = cast(lit(value), target.clone())
        .bind(&test_harness::struct_dtype())?
        .optimize()?;

    let expected = Scalar::struct_(target, [Scalar::from(2i32), Scalar::from(1i32)]);
    assert_eq!(optimized.as_opt::<Literal>(), Some(&expected));
    Ok(())
}

#[test]
fn simplify_folds_cast_of_decimal_literal() -> VortexResult<()> {
    let decimal = Scalar::decimal(
        DecimalValue::I128(319),
        DecimalDType::new(3, 2),
        Nullability::NonNullable,
    );
    let expr = cast(
        lit(decimal),
        DType::Primitive(PType::F64, Nullability::NonNullable),
    );
    let optimized = expr.bind(&test_harness::struct_dtype())?.optimize()?;

    let scalar = optimized
        .as_opt::<Literal>()
        .ok_or_else(|| vortex_err!("expected a bare literal, got {optimized}"))?;
    assert_eq!(
        scalar,
        &Scalar::primitive(3.19f64, Nullability::NonNullable)
    );
    Ok(())
}

#[test]
fn optimized_exact_cast_still_rejects_nulls() -> VortexResult<()> {
    let target = DType::Primitive(PType::F64, Nullability::NonNullable);
    let expr = assert_not_null(cast(
        lit(Scalar::null(DType::Primitive(
            PType::I32,
            Nullability::Nullable,
        ))),
        target,
    ));
    let bound = expr.bind(&DType::from(PType::I32))?;
    let optimized = bound.optimize()?;

    let mut ctx = SESSION.create_execution_ctx();
    let input = Canonical::try_empty(&DType::from(PType::I32))?.into_array();
    for expr in [bound, optimized] {
        assert_eq!(expr.dtype(), &DType::from(PType::F64));
        let empty = input
            .clone()
            .apply_bound(&expr)?
            .execute::<Canonical>(&mut ctx)?;
        assert!(empty.is_empty());
        let rows = buffer![1i32].into_array();
        let result = rows.apply_bound(&expr)?.execute::<Canonical>(&mut ctx);
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn cast_rebinds_and_folds_with_outer_nullability() -> VortexResult<()> {
    let target = DType::from(PType::I64);
    let expr = cast(root(), target.clone());
    assert_eq!(expr.return_dtype(&DType::from(PType::I32))?, target);
    let mut ctx = SESSION.create_execution_ctx();
    let input = PrimitiveArray::from_option_iter([Some(3i32), None]).into_array();
    let bound = expr.bind(input.dtype())?;
    let expected = PrimitiveArray::from_option_iter([Some(3i64), None]).into_array();
    for expr in [bound.clone(), bound.optimize()?] {
        assert_eq!(expr.dtype(), expected.dtype());
        assert_arrays_eq!(
            input.clone().apply_bound(&expr)?,
            expected.clone(),
            &mut ctx
        );
    }
    for value in [
        Scalar::from(3i32).into_nullable(),
        Scalar::null_native::<i32>(),
    ] {
        let converted = value.cast(&target)?;
        assert_eq!(converted.dtype(), expected.dtype());
        let folded = cast(lit(value), target.clone())
            .bind(input.dtype())?
            .optimize()?;
        assert_eq!(folded.as_opt::<Literal>(), Some(&converted));
    }
    Ok(())
}

#[test]
fn test_display() {
    let expr = cast(
        get_item("value", root()),
        DType::Primitive(PType::I64, Nullability::NonNullable),
    );
    assert_eq!(expr.to_string(), "cast($.value as i64)");

    let expr2 = cast(root(), DType::Bool(Nullability::Nullable));
    assert_eq!(expr2.to_string(), "cast($ as bool?)");
}
