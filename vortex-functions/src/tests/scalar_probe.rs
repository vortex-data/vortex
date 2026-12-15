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
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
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

#[rstest]
#[case::strpos(Strpos.bind(EmptyOptions))]
#[case::like(Like.bind(LikeOptions::default()))]
fn null_operand_preserves_sibling_error(#[case] function: ScalarFnRef) -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let null = VarBinViewArray::from_iter_nullable_str([None::<&str>]).into_array();
    let bad = failing_utf8()?;

    for inputs in [[bad.clone(), null.clone()], [null, bad]] {
        let array = ScalarFnArray::try_new(function.clone(), inputs)?.into_array();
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

    Ok(())
}

#[test]
fn null_pattern_and_null_list_skip_the_input() -> VortexResult<()> {
    let mut ctx = VortexSession::empty().create_execution_ctx();
    let bad = failing_utf8()?;
    let pattern = ConstantArray::new(Scalar::null(DType::Utf8(Nullable)), 1).into_array();
    let list_dtype = DType::List(Arc::new(bad.dtype().clone()), Nullable);
    let list = ConstantArray::new(Scalar::null(list_dtype), 1).into_array();

    for array in [
        Like::try_new(bad.clone(), pattern, LikeOptions::default())?.into_array(),
        InList::try_new(bad, list)?.into_array(),
    ] {
        let expected = Scalar::null(DType::Bool(Nullable));
        let mut probe = array.repeated_probe();
        assert_arrays_eq!(array, ConstantArray::new(expected.clone(), 1), &mut ctx);
        assert_eq!(array.execute_scalar(0, &mut ctx)?, expected);
        assert_eq!(probe.execute_scalar(0, &mut ctx)?, expected);
    }

    Ok(())
}
