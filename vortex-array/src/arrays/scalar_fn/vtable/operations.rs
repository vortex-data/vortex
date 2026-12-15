// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::RefCell;

use smallvec::SmallVec;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::AnyColumnar;
use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::ProbeState;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::ProbeChildren;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::SliceArray;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::vtable::ScalarFn;
use crate::builtins::ArrayBuiltins;
use crate::columnar::Columnar;
use crate::dtype::DType;
use crate::matcher::Matcher;
use crate::scalar::Scalar;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ScalarFnExecutionStep;
use crate::scalar_fn::builtin::cast::Cast;

/// Retained state for repeated probes over a [`ScalarFnArray`](crate::arrays::ScalarFnArray).
#[derive(Default)]
pub struct ScalarFnProbeState {
    /// Cached 1-row [`SliceArray`] proxies for non-constant columnar children, reused by
    /// [`ProbeExecutionArgs::input_matches`] so `AnyColumnar`/`AnyCanonical` predicates prompt
    /// `execute_step` to request `ExecuteInput` without allocating per read.
    unprobed_proxies: SmallVec<[Option<ArrayRef>; 4]>,
}

enum ProbeSlot {
    Unprobed,
    Sliced(ArrayRef),
    Probed(ArrayRef),
}

struct ProbeExecutionArgs<'a, 'p> {
    array: ArrayView<'a, ScalarFn>,
    row: usize,
    slots: RefCell<SmallVec<[ProbeSlot; 4]>>,
    proxies: RefCell<&'p mut SmallVec<[Option<ArrayRef>; 4]>>,
}

impl ExecutionArgs for ProbeExecutionArgs<'_, '_> {
    fn get(&self, index: usize) -> VortexResult<ArrayRef> {
        let mut slots = self.slots.borrow_mut();
        let num_inputs = slots.len();
        let slot = slots.get_mut(index).ok_or_else(|| {
            vortex_err!(
                "Input index {} out of bounds (num_inputs={})",
                index,
                num_inputs
            )
        })?;
        match slot {
            ProbeSlot::Probed(array) | ProbeSlot::Sliced(array) => Ok(array.clone()),
            ProbeSlot::Unprobed => {
                let sliced = self.array.get_child(index).slice(self.row..self.row + 1)?;
                *slot = ProbeSlot::Sliced(sliced.clone());
                Ok(sliced)
            }
        }
    }

    fn num_inputs(&self) -> usize {
        self.array.child_count()
    }

    fn row_count(&self) -> usize {
        1
    }

    fn input_matches(&self, index: usize, predicate: fn(&ArrayRef) -> bool) -> VortexResult<bool> {
        let slots = self.slots.borrow();
        let slot = slots.get(index).ok_or_else(|| {
            vortex_err!(
                "Input index {} out of bounds (num_inputs={})",
                index,
                slots.len()
            )
        })?;
        match slot {
            ProbeSlot::Probed(array) | ProbeSlot::Sliced(array) => Ok(predicate(array)),
            ProbeSlot::Unprobed => {
                let child = self.array.get_child(index);
                if !AnyColumnar::matches(child) {
                    return Ok(predicate(child));
                }
                let mut proxies = self.proxies.borrow_mut();
                let proxy = proxies[index]
                    .get_or_insert_with(|| SliceArray::new(child.clone(), 0..1).into_array());
                Ok(predicate(proxy))
            }
        }
    }
}

fn find_sliced_slot(target: &ArrayRef, slots: &[ProbeSlot]) -> Option<usize> {
    slots.iter().enumerate().find_map(|(idx, slot)| match slot {
        ProbeSlot::Sliced(sliced) if ArrayRef::ptr_eq(target, sliced) => Some(idx),
        _ => None,
    })
}

fn extract_probed_scalar(
    result: ArrayRef,
    slots: &[ProbeSlot],
    children: &mut ProbeChildren<'_, '_, ScalarFn>,
    index: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    if let Some(constant) = result.as_opt::<Constant>() {
        return Ok(constant.scalar().clone());
    }

    // If the function passed an unprobed child straight through (e.g. `Zip`, `CaseWhen`,
    // `FillNull`, or `Boolean` identity), read it through the retained child probe.
    if let Some(slot) = find_sliced_slot(&result, slots) {
        return children
            .slot(slot)?
            .vortex_expect("ScalarFnArray child slot is present")
            .execute_scalar(index, ctx);
    }

    // Same when the function wrapped a pass-through child in a `Cast` (e.g. nullability widening).
    if let Some(scalar_fn) = result.as_opt::<ScalarFn>()
        && let Some(target_dtype) = scalar_fn.scalar_fn().as_opt::<Cast>()
        && let Some(slot) = find_sliced_slot(scalar_fn.get_child(0), slots)
    {
        let scalar = children
            .slot(slot)?
            .vortex_expect("ScalarFnArray child slot is present")
            .execute_scalar(index, ctx)?;
        if scalar.dtype() == target_dtype {
            return Ok(scalar);
        }
        let casted = ConstantArray::new(scalar, 1)
            .into_array()
            .cast(target_dtype.clone())?;
        return match casted.execute::<Columnar>(ctx)? {
            Columnar::Canonical(arr) => arr.into_array().execute_scalar(0, ctx),
            Columnar::Constant(constant) => Ok(constant.scalar().clone()),
        };
    }

    match result.execute::<Columnar>(ctx)? {
        Columnar::Canonical(arr) => arr.into_array().execute_scalar(0, ctx),
        Columnar::Constant(constant) => Ok(constant.scalar().clone()),
    }
}

impl OperationsVTable<ScalarFn> for ScalarFn {
    type ProbeState = ScalarFnProbeState;

    /// The evaluated scalar carries the row's nullness, so no separate validity check is needed.
    ///
    /// Drives [`ScalarFnRef::execute_step`](crate::scalar_fn::ScalarFnRef::execute_step) over
    /// single-row lazy arguments so the function decides which children to evaluate, just as
    /// batch execution does:
    /// - `ExecuteInput(slot, done)` probes that child through [`ProbeState::slot`] (reusing
    ///   retained child probes across repeated reads) into a length-1 [`ConstantArray`], or into a
    ///   1-row [`Canonical`] array when `done` requires canonical form.
    /// - Children never requested by `execute_step` are never probed; unmigrated `execute`
    ///   implementations that read inputs directly via `args.get(slot)` receive a lazy 1-row slice
    ///   of that child.
    fn probe_scalar(
        state: &mut ProbeState<'_, ScalarFn>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        let child_count = array.child_count();
        let (mut retained, mut children) = state.split();

        // For strict functions with multiple children, short-circuit on a null constant or a null
        // row in a columnar child before probing a potentially fallible non-columnar sibling,
        // matching `execute_strict_step`.
        if array.scalar_fn().signature().is_strict() && child_count > 1 {
            let mut has_non_columnar = false;
            for child in array.iter_children() {
                if child.as_constant().is_some_and(Scalar::is_null)
                    || matches!(child.dtype(), DType::Null)
                {
                    return Ok(Scalar::null(array.dtype().clone()));
                }
                if !AnyColumnar::matches(child) {
                    has_non_columnar = true;
                }
            }
            if has_non_columnar {
                for slot in 0..child_count {
                    let child = array.get_child(slot);
                    if child.dtype().is_nullable() && AnyColumnar::matches(child) {
                        let valid = children
                            .slot(slot)?
                            .vortex_expect("ScalarFnArray child slot is present")
                            .execute_is_valid(index, ctx)?;
                        if !valid {
                            return Ok(Scalar::null(array.dtype().clone()));
                        }
                    }
                }
            }
        }

        let mut slots: SmallVec<[ProbeSlot; 4]> = (0..child_count)
            .map(|slot| {
                let child = array.get_child(slot);
                if let Some(constant) = child.as_constant() {
                    ProbeSlot::Probed(ConstantArray::new(constant.clone(), 1).into_array())
                } else if matches!(child.dtype(), DType::Null) {
                    ProbeSlot::Probed(ConstantArray::new(Scalar::null(DType::Null), 1).into_array())
                } else {
                    ProbeSlot::Unprobed
                }
            })
            .collect();

        if let Some(cached) = retained.as_deref_mut()
            && cached.unprobed_proxies.is_empty()
        {
            cached.unprobed_proxies.resize_with(child_count, || None);
        }
        let mut local_proxies: SmallVec<[Option<ArrayRef>; 4]> = SmallVec::new();

        let result = loop {
            let proxies = match retained.as_deref_mut() {
                Some(cached) => &mut cached.unprobed_proxies,
                None => {
                    if local_proxies.is_empty() {
                        local_proxies.resize_with(child_count, || None);
                    }
                    &mut local_proxies
                }
            };

            let step = {
                let args = ProbeExecutionArgs {
                    array,
                    row: index,
                    slots: RefCell::new(slots),
                    proxies: RefCell::new(proxies),
                };
                let step = array.scalar_fn().execute_step(&args, ctx)?.into_step();
                slots = args.slots.into_inner();
                step
            };

            match step {
                ScalarFnExecutionStep::ExecuteInput(slot, done) => {
                    let resolved = match std::mem::replace(&mut slots[slot], ProbeSlot::Unprobed) {
                        ProbeSlot::Probed(already) => {
                            already.execute::<Canonical>(ctx)?.into_array()
                        }
                        ProbeSlot::Unprobed | ProbeSlot::Sliced(_) => {
                            let scalar = children
                                .slot(slot)?
                                .vortex_expect("ScalarFnArray child slot is present")
                                .execute_scalar(index, ctx)?;
                            let constant = ConstantArray::new(scalar, 1).into_array();
                            if done(&constant) {
                                constant
                            } else {
                                constant.execute::<Canonical>(ctx)?.into_array()
                            }
                        }
                    };
                    slots[slot] = ProbeSlot::Probed(resolved);
                }
                ScalarFnExecutionStep::Done(result) => break result,
            }
        };

        let scalar = extract_probed_scalar(result, &slots, &mut children, index, ctx)?;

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
