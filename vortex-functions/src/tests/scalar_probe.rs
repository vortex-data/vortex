// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scalar probes must propagate errors from the same inputs as batch execution.

use std::sync::Arc;

use rstest::rstest;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ScalarFnRef;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::builtins::ArrayFunctions;
use crate::like::Like;
use crate::like::LikeOptions;
use crate::list_contains::InList;
use crate::strpos::Strpos;

fn failing_utf8() -> VortexResult<ArrayRef> {
    let zero = buffer![0i32].into_array();
    let division = zero.numeric(zero.clone(), NumericOperator::Div)?;
    let condition = division.compare(zero, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    condition.zip(
        VarBinViewArray::from_iter_str(["x"]).into_array(),
        VarBinViewArray::from_iter_str(["y"]).into_array(),
    )
}

fn assert_division_error(array: ArrayRef) {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let mut probe = array.repeated_probe();
    for err in [
        array
            .clone()
            .execute::<Canonical>(&mut ctx)
            .expect_err("batch"),
        array
            .execute_scalar(0, &mut ctx)
            .expect_err("one-off probe"),
        probe.execute_scalar(0, &mut ctx).expect_err("first probe"),
        probe
            .execute_scalar(0, &mut ctx)
            .expect_err("repeated probe"),
    ] {
        assert!(err.to_string().contains("division by zero"), "{err}");
    }
}

#[rstest]
#[case::strpos(Strpos.bind(EmptyOptions))]
#[case::like(Like.bind(LikeOptions::default()))]
fn null_operand_preserves_sibling_error(#[case] function: ScalarFnRef) -> VortexResult<()> {
    let bad = failing_utf8()?;
    for null in [
        VarBinViewArray::from_iter_nullable_str([None::<&str>]).into_array(),
        ConstantArray::new(Scalar::null(DType::Utf8(Nullable)), 1).into_array(),
    ] {
        for inputs in [[bad.clone(), null.clone()], [null, bad.clone()]] {
            assert_division_error(ScalarFnArray::try_new(function.clone(), inputs)?.into_array());
        }
    }
    Ok(())
}

#[test]
fn null_list_preserves_needle_error() -> VortexResult<()> {
    let bad = failing_utf8()?;
    let list_dtype = DType::List(Arc::new(bad.dtype().clone()), Nullable);
    let list = ConstantArray::new(Scalar::null(list_dtype), 1).into_array();
    assert_division_error(InList::try_new(bad, list)?.into_array());
    Ok(())
}

#[test]
fn in_list_preserves_error_on_null_needle_row() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let lists = ListArray::try_new(
        buffer![1i32, 2].into_array(),
        buffer![0u32, 1, 2].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let ones = buffer![1i32, 1].into_array();
    let division = ones.numeric(buffer![0i32, 1].into_array(), NumericOperator::Div)?;
    let mixed = PrimitiveArray::from_option_iter([None, Some(1i32)]).into_array();
    let offset = mixed.numeric(ones, NumericOperator::Add)?;
    let needle = division.numeric(offset, NumericOperator::Add)?;
    let result = InList::try_new(needle, lists)?.into_array();
    assert_eq!(
        result.execute_scalar(1, &mut ctx)?,
        Scalar::from(Some(false))
    );
    assert_division_error(result);
    Ok(())
}

#[test]
fn null_probe_does_not_read_a_later_row() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let ones = buffer![1i32, 1].into_array();
    let division = ones.numeric(buffer![1i32, 0].into_array(), NumericOperator::Div)?;
    let condition =
        division.compare(ones.clone(), CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
    let null = ConstantArray::new(Scalar::null_native::<i32>(), 2).into_array();
    let lhs = condition.zip(null, ones.clone())?;
    let sum = lhs.numeric(ones, NumericOperator::Add)?;
    let mut probe = sum.repeated_probe();
    assert!(sum.execute_scalar(0, &mut ctx)?.is_null());
    assert!(probe.execute_scalar(0, &mut ctx)?.is_null());
    let err = probe
        .execute_scalar(1, &mut ctx)
        .expect_err("division by zero");
    assert!(err.to_string().contains("division by zero"), "{err}");
    Ok(())
}
