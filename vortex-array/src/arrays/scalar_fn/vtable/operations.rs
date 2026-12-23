// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::AnyColumnar;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::ProbeState;
use crate::RepeatedArrayProbe;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::arrays::ConstantArray;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::vtable::ScalarFn;
use crate::columnar::Columnar;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::optimizer::ArrayOptimizer;
use crate::scalar::Scalar;
use crate::scalar_fn::VecExecutionArgs;
use crate::validity::is_definitely_all_null;

/// Access to one row of a scalar function. Each input is read through its own child probe.
pub struct ScalarFnProbe<'p, 'a> {
    state: &'p mut ProbeState<'a, ScalarFn>,
    index: usize,
    ctx: &'p mut ExecutionCtx,
}

impl ScalarFnProbe<'_, '_> {
    /// The result dtype, including the nullability inferred from all branches.
    pub fn dtype(&self) -> &DType {
        self.state.array().array().dtype()
    }

    /// Read the input at `slot` for this row, reusing its preparation across repeated reads.
    pub fn get(&mut self, slot: usize) -> VortexResult<Scalar> {
        self.state
            .slot(slot)?
            .vortex_expect("ScalarFnArray child slot is present")
            .execute_scalar(self.index, self.ctx)
    }

    /// Read a selected branch, widening its nullability to the result dtype if needed.
    pub fn branch(&mut self, slot: usize) -> VortexResult<Scalar> {
        let value = self.get(slot)?;
        if value.dtype() == self.dtype() {
            return Ok(value);
        }
        value.cast(self.dtype())
    }

    pub(crate) fn probe_all(&mut self) -> VortexResult<Scalar> {
        let array = self.state.array();
        let strict = array.dtype().is_nullable() && array.scalar_fn().signature().is_strict();
        let mut inputs = Vec::with_capacity(array.child_count());
        for slot in 0..array.child_count() {
            let value = match self.get(slot) {
                Ok(value) => value,
                Err(error) if strict => return self.null_after_error(slot + 1, error),
                Err(error) => return Err(error),
            };
            if value.is_null() && slot + 1 < array.child_count() && strict {
                return Ok(Scalar::null(array.dtype().clone()));
            }
            inputs.push(value);
        }
        self.execute_inputs(inputs)
    }

    /// Resolve a failed input read of a strict function. A null input at or after `first_slot`
    /// decides the result, so the failed input is not needed, and batch execution can skip it.
    pub(crate) fn null_after_error(
        &mut self,
        first_slot: usize,
        error: VortexError,
    ) -> VortexResult<Scalar> {
        if !self.dtype().is_nullable() {
            return Err(error);
        }
        for slot in first_slot..self.state.array().child_count() {
            if !self.state.array().child_at(slot).dtype().is_nullable() {
                continue;
            }
            let is_null = self
                .state
                .slot(slot)?
                .vortex_expect("ScalarFnArray child slot is present")
                .execute_is_invalid(self.index, self.ctx);
            if matches!(is_null, Ok(true)) {
                return Ok(Scalar::null(self.dtype().clone()));
            }
        }
        Err(error)
    }

    /// Execute function over inputs already read for this row, one per child slot.
    pub fn execute_inputs(&mut self, inputs: Vec<Scalar>) -> VortexResult<Scalar> {
        let array = self.state.array();
        let inputs = inputs
            .into_iter()
            .map(|value| ConstantArray::new(value, 1).into_array())
            .collect();
        let args = VecExecutionArgs::new(inputs, 1);
        let result = array.scalar_fn().execute(&args, self.ctx)?;
        match result.execute::<Columnar>(self.ctx)? {
            Columnar::Canonical(arr) => arr.into_array().execute_scalar(0, self.ctx),
            Columnar::Constant(constant) => Ok(constant.scalar().clone()),
        }
    }
}

/// The result of preparing a scalar function for repeated reads.
#[derive(Default)]
pub enum ScalarFnProbeState {
    /// The first read applies the same metadata-only reductions as batch execution.
    #[default]
    Unprepared,
    /// The function still uses its original child slots.
    Direct {
        /// Whether an operand of a strict function is statically null in every row without failing.
        all_null_operand: bool,
    },
    /// A rewrite can change the slots, so retain the rewritten tree's own probe.
    Rewritten(RepeatedArrayProbe),
}

/// Whether a null columnar operand can decide this function's result before a fallible sibling
/// runs.
fn null_operand_decides(array: ArrayView<'_, ScalarFn>) -> bool {
    array.dtype().is_nullable()
        && array.child_count() > 1
        && array.scalar_fn().signature().is_strict()
        && array.iter_children().any(|c| !AnyColumnar::matches(c))
}

/// Whether any operand of a strict function is statically null in every row without failing, which
/// decides the result for every row without probing sibling operands.
fn has_all_null_operand(array: ArrayView<'_, ScalarFn>) -> VortexResult<bool> {
    if !array.dtype().is_nullable() || !array.scalar_fn().signature().is_strict() {
        return Ok(false);
    }
    for child in array.iter_children() {
        if is_definitely_all_null(child)? {
            return Ok(true);
        }
    }
    Ok(false)
}

impl OperationsVTable<ScalarFn> for ScalarFn {
    type ProbeState = ScalarFnProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, ScalarFn>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let all_null_operand = match state.retained() {
            Some(ScalarFnProbeState::Rewritten(probe)) => return probe.execute_scalar(index, ctx),
            Some(ScalarFnProbeState::Direct { all_null_operand }) => *all_null_operand,
            retained => {
                let optimized = array.array().optimize_ctx(ctx)?;
                if !ArrayRef::ptr_eq(&optimized, array.array()) {
                    let Some(retained) = retained else {
                        return optimized.execute_scalar(index, ctx);
                    };
                    let mut probe = optimized.repeated_probe();
                    let result = probe.execute_scalar(index, ctx);
                    *retained = ScalarFnProbeState::Rewritten(probe);
                    return result;
                }
                let all_null_operand = has_all_null_operand(array)?;
                if let Some(retained) = retained {
                    *retained = ScalarFnProbeState::Direct { all_null_operand };
                }
                all_null_operand
            }
        };
        if all_null_operand {
            return Ok(Scalar::null(array.dtype().clone()));
        }

        // A null columnar operand, cheap to read at this row, can decide a strict result before a
        // fallible sibling runs.
        if null_operand_decides(array) {
            for (slot, child) in array.iter_children().enumerate() {
                if child.dtype().is_nullable()
                    && AnyColumnar::matches(child)
                    && matches!(
                        state
                            .slot(slot)?
                            .vortex_expect("ScalarFnArray child slot is present")
                            .execute_is_invalid(index, ctx),
                        Ok(true)
                    )
                {
                    return Ok(Scalar::null(array.dtype().clone()));
                }
            }
        }

        array
            .scalar_fn()
            .probe_scalar(&mut ScalarFnProbe { state, index, ctx })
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
    use crate::arrays::StructArray;
    use crate::arrays::scalar_fn::array::ScalarFnData;
    use crate::arrays::scalar_fn::vtable::ScalarFn;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::compute::conformance::consistency::test_scalar_probe_consistency;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::TypedScalarFnInstance;
    use crate::scalar_fn::builtin::compare::Compare;
    use crate::scalar_fn::builtin::fill_null::FillNull;
    use crate::scalar_fn::builtin::literal::Literal;
    use crate::scalar_fn::builtin::numeric::Numeric;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::scalar_fn::builtin::operators::CompareMode;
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

    #[test]
    fn scalar_fn_probe_short_circuits_fallible_children() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let div_zero = buffer![0u32, 0]
            .into_array()
            .numeric(buffer![0u32, 0].into_array(), NumericOperator::Div)?;
        let fallible_bool = div_zero.compare(
            ConstantArray::new(0u32, 2).into_array(),
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )?;

        // Boolean short-circuiting (both constant-on-right and lhs annihilator).
        let and_const_false = fallible_bool.boolean(
            ConstantArray::new(false, 2).into_array(),
            BooleanOperator::And,
        )?;
        assert_eq!(
            and_const_false.execute_scalar(0, &mut ctx)?,
            Scalar::from(false)
        );
        let or_lhs_true = BoolArray::from_iter([true, true])
            .into_array()
            .boolean(fallible_bool, BooleanOperator::Or)?;
        assert_eq!(or_lhs_true.execute_scalar(0, &mut ctx)?, Scalar::from(true));

        // Mask with false skips probing its input.
        let masked = div_zero
            .clone()
            .mask(BoolArray::from_iter([false, false]).into_array())?;
        assert!(masked.execute_scalar(0, &mut ctx)?.is_null());

        // FillNull on non-nullable input skips probing the fill value.
        let filled =
            FillNull::try_new(buffer![1u32, 2].into_array(), div_zero.clone())?.into_array();
        assert_eq!(filled.execute_scalar(0, &mut ctx)?, Scalar::from(1u32));

        // IsNotNull reads validity without evaluating values.
        let non_null = div_zero.is_not_null()?;
        assert_eq!(non_null.execute_scalar(0, &mut ctx)?, Scalar::from(true));

        // GetItem on a Struct skips sibling fallible fields.
        let struct_arr = StructArray::try_from_iter([
            ("ok", buffer![42u32, 43].into_array()),
            ("bad", div_zero.clone()),
        ])?
        .into_array();
        let field = struct_arr.get_item("ok")?;
        assert_eq!(field.execute_scalar(1, &mut ctx)?, Scalar::from(43u32));

        // Strict function with a null columnar child on the right skips fallible lhs.
        let all_null_rhs = PrimitiveArray::new(buffer![0u32, 0], Validity::AllInvalid).into_array();
        let cmp = div_zero.compare(all_null_rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?;
        assert_eq!(
            cmp.execute_scalar(0, &mut ctx)?,
            Scalar::null(DType::Bool(Nullability::Nullable))
        );
        Ok(())
    }
}
