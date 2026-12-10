// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ExecutionCtx;
use crate::IntoArray;
use crate::ProbeState;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::vtable::ScalarFn;
use crate::columnar::Columnar;
use crate::scalar::Scalar;
use crate::scalar_fn::ScalarFnExecutionStep;
use crate::scalar_fn::VecExecutionArgs;

impl OperationsVTable<ScalarFn> for ScalarFn {
    type ProbeState = ();

    /// The evaluated scalar carries the row's nullness, so no separate validity check is needed.
    ///
    /// Like executing the array, this evaluates an input only when the function requests it: the
    /// function starts with lazy one-row slices of its inputs, and a requested input is replaced
    /// by the probed scalar of that child. A function that needs only part of an input, such as
    /// `is_not_null` reading validity, so never evaluates the values, nor fails where they would.
    fn probe_scalar(
        state: &mut ProbeState<'_, ScalarFn>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let scalar_fn = array.scalar_fn();
        let mut inputs = array
            .iter_children()
            .map(|child| match child.as_opt::<Constant>() {
                Some(constant) => Ok(ConstantArray::new(constant.scalar().clone(), 1).into_array()),
                None => child.slice(index..index + 1),
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let mut probed = vec![false; inputs.len()];

        let result = loop {
            let args = VecExecutionArgs::new(inputs.clone(), 1);
            match scalar_fn.execute_step(&args, ctx)?.into_step() {
                ScalarFnExecutionStep::Done(result) => break result,
                ScalarFnExecutionStep::ExecuteInput(idx, _) if !probed[idx] => {
                    probed[idx] = true;
                    let scalar = state
                        .slot(idx)?
                        .vortex_expect("ScalarFnArray child slot is present")
                        .execute_scalar(index, ctx)?;
                    inputs[idx] = ConstantArray::new(scalar, 1).into_array();
                }
                // The input is already a constant, so the executor brings it to the requested form.
                ScalarFnExecutionStep::ExecuteInput(..) => {
                    break ScalarFnArray::try_new_with_len(scalar_fn.clone(), inputs, 1)?
                        .into_array();
                }
            }
        };

        // Inputs the function did not request stay lazy, so the result need not be constant.
        let scalar = match result.execute::<Columnar>(ctx)? {
            Columnar::Canonical(arr) => arr.into_array().execute_scalar(0, ctx)?,
            Columnar::Constant(constant) => constant.scalar().clone(),
        };

        debug_assert_eq!(
            scalar.dtype(),
            array.dtype(),
            "Scalar function {} returned dtype {:?} but expected {:?}",
            array.scalar_fn(),
            scalar.dtype(),
            array.dtype()
        );

        Ok(scalar)
    }

    fn scalar_at(
        array: ArrayView<'_, ScalarFn>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::ArraySlots;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::array::Array;
    use crate::array::ArrayParts;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::ScalarFnArray;
    use crate::arrays::scalar_fn::array::ScalarFnData;
    use crate::arrays::scalar_fn::vtable::ScalarFn;
    use crate::assert_arrays_eq;
    use crate::compute::conformance::consistency::test_scalar_probe_consistency;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::TypedScalarFnInstance;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::is_not_null::IsNotNull;
    use crate::scalar_fn::builtin::literal::Literal;
    use crate::scalar_fn::builtin::numeric::Numeric;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_scalar_fn_add() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = buffer![1i32, 2, 3].into_array();
        let rhs = buffer![10i32, 20, 30].into_array();

        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();
        let scalar_fn_array = ScalarFnArray::try_new(scalar_fn, vec![lhs, rhs])?;

        assert_eq!(scalar_fn_array.len(), 3);

        let expected = buffer![11i32, 22, 33].into_array();
        assert_arrays_eq!(scalar_fn_array, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_scalar_fn_inferred_len_rejects_mismatched_children() {
        let lhs = buffer![1i32, 2, 3].into_array();
        let rhs = buffer![10i32, 20].into_array();

        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();
        let err = ScalarFnArray::try_new(scalar_fn, vec![lhs, rhs])
            .expect_err("ScalarFnArray::try_new must reject mismatched child lengths");

        assert!(
            err.to_string()
                .contains("ScalarFnArray must have children equal to the array length")
        );
    }

    #[test]
    fn rejects_wrong_arity() {
        let child = buffer![1i32, 2, 3].into_array();
        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();

        let Err(err) = ScalarFnArray::try_new(scalar_fn.clone(), vec![child.clone()]) else {
            panic!("Numeric must reject one child");
        };
        assert!(
            err.to_string()
                .contains("ScalarFnArray requires 2 children, got 1")
        );

        let Err(err) = ScalarFnArray::try_new(scalar_fn, vec![child.clone(), child.clone(), child])
        else {
            panic!("Numeric must reject three children");
        };
        assert!(
            err.to_string()
                .contains("ScalarFnArray requires 2 children, got 3")
        );
    }

    #[test]
    fn rejects_missing_child_slot() {
        let lhs = buffer![1i32, 2, 3].into_array();
        let dtype = lhs.dtype().clone();
        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();
        let vtable = ScalarFn { id: scalar_fn.id() };
        let data = ScalarFnData { scalar_fn };
        let slots = [Some(lhs), None].into_iter().collect::<ArraySlots>();

        let Err(err) =
            Array::<ScalarFn>::try_from_parts(ArrayParts::new(vtable, dtype, 3, data, slots))
        else {
            panic!("ScalarFnArray must reject missing child slots");
        };

        assert!(
            err.to_string()
                .contains("ScalarFnArray requires every child slot to be present")
        );
    }

    #[test]
    fn rejects_literal() {
        let scalar_fn = TypedScalarFnInstance::new(Literal, Scalar::from(1i32)).erased();

        let Err(err) = ScalarFnArray::try_new_with_len(scalar_fn.clone(), vec![], 3) else {
            panic!("ScalarFnArray::try_new_with_len must reject a literal");
        };
        assert!(
            err.to_string()
                .contains("ScalarFnArray cannot wrap a literal")
        );

        let vtable = ScalarFn { id: scalar_fn.id() };
        let data = ScalarFnData { scalar_fn };
        let parts = ArrayParts::new(vtable, PType::I32.into(), 3, data, ArraySlots::new());

        let Err(err) = Array::<ScalarFn>::try_from_parts(parts) else {
            panic!("ScalarFnArray must reject a literal from parts");
        };
        assert!(
            err.to_string()
                .contains("ScalarFnArray cannot wrap a literal")
        );
    }

    #[test]
    fn test_scalar_fn_mul() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = buffer![2i32, 3, 4].into_array();
        let rhs = buffer![5i32, 6, 7].into_array();

        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Mul).erased();
        let scalar_fn_array = ScalarFnArray::try_new(scalar_fn, vec![lhs, rhs])?;

        let expected = buffer![10i32, 18, 28].into_array();
        assert_arrays_eq!(scalar_fn_array, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_scalar_fn_with_nullable() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::AllValid).into_array();
        let rhs = PrimitiveArray::new(
            buffer![10i32, 20, 30],
            Validity::from_iter([true, false, true]),
        )
        .into_array();

        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();
        let scalar_fn_array = ScalarFnArray::try_new(scalar_fn, vec![lhs, rhs])?;

        let expected = PrimitiveArray::new(
            buffer![11i32, 0, 33],
            Validity::from_iter([true, false, true]),
        )
        .into_array();
        assert_arrays_eq!(scalar_fn_array, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_scalar_fn_comparison() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lhs = buffer![1i32, 5, 3].into_array();
        let rhs = buffer![2i32, 5, 1].into_array();

        let scalar_fn = TypedScalarFnInstance::new(Compare, CompareOperator::Eq.into()).erased();
        let scalar_fn_array = ScalarFnArray::try_new(scalar_fn, vec![lhs, rhs])?;

        let expected = BoolArray::from_iter([false, true, false]).into_array();
        assert_arrays_eq!(scalar_fn_array, expected, &mut ctx);

        Ok(())
    }

    /// Mul(Add(a1, a2), a3)
    fn scalar_nested_add() -> VortexResult<ArrayRef> {
        let lhs_n = PrimitiveArray::from_option_iter((0..10i64).map(|i| (i % 4 != 0).then_some(i)));
        let rhs_r = PrimitiveArray::from_iter(0..10i64);

        let scalar_fn_n = TypedScalarFnInstance::new(Numeric, NumericOperator::Add).erased();
        let args_n = vec![lhs_n.into_array(), rhs_r.into_array()];

        let lhs = ScalarFnArray::try_new(scalar_fn_n, args_n)?.into_array();
        let rhs = PrimitiveArray::from_iter(0..10i64);

        let scalar_fn = TypedScalarFnInstance::new(Numeric, NumericOperator::Mul).erased();
        let args = vec![lhs, rhs.into_array()];

        Ok(ScalarFnArray::try_new(scalar_fn, args)?.into_array())
    }

    #[test]
    fn scalar_fn_probe() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = scalar_nested_add()?;
        let mut probe = array.probe();

        assert!(!probe.execute_is_valid(0, ctx)?);
        assert!(probe.execute_scalar(0, ctx)?.is_null());
        assert!(probe.execute_is_valid(9, ctx)?);
        assert_eq!(probe.execute_scalar(9, ctx)?, Scalar::from(Some(162i64)));

        Ok(())
    }

    #[test]
    fn scalar_fn_repeated_probe() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = scalar_nested_add()?;
        let mut probe = array.repeated_probe();

        assert!(!probe.execute_is_valid(0, ctx)?);
        assert!(probe.execute_scalar(0, ctx)?.is_null());
        assert!(probe.execute_is_valid(9, ctx)?);
        assert_eq!(probe.execute_scalar(9, ctx)?, Scalar::from(Some(162i64)));

        Ok(())
    }

    #[test]
    fn scalar_fn_probe_preserves_nested_nulls_and_slices() -> VortexResult<()> {
        let array = scalar_nested_add()?;
        test_scalar_probe_consistency(&array, &mut SESSION.create_execution_ctx());
        Ok(())
    }

    /// `is_not_null` reads only its input's validity, so a probe must not evaluate an input whose
    /// values overflow, just as executing the array does not.
    #[test]
    fn scalar_fn_probe_reads_only_needed_inputs() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let lhs = buffer![0u16, 1].into_array();
        let rhs = ConstantArray::new(42114u16, 2).into_array();
        let sub = TypedScalarFnInstance::new(Numeric, NumericOperator::Sub).erased();
        let sub = ScalarFnArray::try_new(sub, vec![lhs, rhs])?.into_array();
        let array = IsNotNull::new(sub).into_array();

        let expected = BoolArray::from_iter([true, true]).into_array();
        assert_arrays_eq!(array.clone(), expected, ctx);
        assert_eq!(array.execute_scalar(0, ctx)?, Scalar::from(true));
        assert_eq!(
            array.repeated_probe().execute_scalar(1, ctx)?,
            Scalar::from(true)
        );
        Ok(())
    }

    #[test]
    fn scalar_fn_all_valid() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = scalar_nested_add()?;
        assert!(!array.all_valid(ctx)?);
        assert!(!array.all_invalid(ctx)?);
        assert_eq!(array.valid_count(ctx)?, 7);
        assert_eq!(array.invalid_count(ctx)?, 3);
        Ok(())
    }
}
