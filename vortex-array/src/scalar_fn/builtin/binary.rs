// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Code that the two-operand functions [`Compare`], [`Boolean`], and [`Numeric`] share.
//!
//! [`Compare`]: crate::scalar_fn::builtin::compare::Compare
//! [`Boolean`]: crate::scalar_fn::builtin::boolean::Boolean
//! [`Numeric`]: crate::scalar_fn::builtin::numeric::Numeric

use std::fmt::Display;
use std::fmt::Formatter;

use vortex_error::VortexResult;

use crate::AnyColumnar;
use crate::ExecutionCtx;
use crate::arrays::dict::compute::select::contains_fallible_scalar_fn;
use crate::matcher::Matcher;
use crate::require_input;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::display::ExprDisplay;
use crate::validity::Validity;

/// Returns the name of an operand of a two-operand function.
pub(super) fn binary_child_name(child_idx: usize) -> ChildName {
    match child_idx {
        0 => ChildName::from("lhs"),
        1 => ChildName::from("rhs"),
        _ => unreachable!("a binary function has only two children"),
    }
}

/// Formats a two-operand function as `(lhs <operator> rhs)`.
pub(super) fn fmt_infix(
    operator: &dyn Display,
    expr: &dyn ExprDisplay,
    f: &mut Formatter<'_>,
) -> std::fmt::Result {
    write!(f, "(")?;
    Display::fmt(expr.display_child(0), f)?;
    write!(f, " {operator} ")?;
    Display::fmt(expr.display_child(1), f)?;
    write!(f, ")")
}

/// Executes a strict two-operand function when its operands are ready.
///
/// An all-null operand lets the kernel skip decoding an infallible sibling. Schedule a
/// fallible sibling as usual so the executor evaluates it before the kernel returns null.
pub(super) fn execute_strict_step<V: ScalarFnVTable>(
    vtable: &V,
    options: &V::Options,
    args: &dyn ExecutionArgs,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ScalarFnExecutionResult> {
    let columnar = |idx| args.input_matches(idx, AnyColumnar::matches);
    let null = |idx| {
        args.input_matches(idx, |array| {
            array.as_constant().is_some_and(|scalar| scalar.is_null())
                || (AnyColumnar::matches(array)
                    && matches!(array.validity(), Ok(Validity::AllInvalid)))
        })
    };

    let ready = (columnar(0)? && columnar(1)?)
        || (null(0)? && !args.input_matches(1, contains_fallible_scalar_fn)?)
        || (null(1)? && !args.input_matches(0, contains_fallible_scalar_fn)?);
    if !ready {
        require_input!(args, 0 => AnyColumnar);
        require_input!(args, 1 => AnyColumnar);
    }

    vtable
        .execute(options, args, ctx)
        .map(ScalarFnExecutionResult::done)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::operators::BooleanOperator;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Comparisons over arithmetic, joined by `AND`: every input is a scalar function, so each
    /// operator executes its inputs through the executor.
    #[test]
    fn executes_non_columnar_inputs_iteratively() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let a = PrimitiveArray::from_iter([1i32, 5, 9, 12]).into_array();
        let b = PrimitiveArray::from_iter([2i32, 2, 2, 2]).into_array();
        let sum = a.numeric(b.clone(), NumericOperator::Add)?;
        let difference = a.numeric(b, NumericOperator::Sub)?;
        let ten = ConstantArray::new(10i32, 4).into_array();
        let result = sum
            .compare(ten.clone(), CompareOperator::Gt, CompareMode::TOTAL_ORDER)?
            .boolean(
                difference.compare(ten, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?,
                BooleanOperator::And,
            )?;

        assert_arrays_eq!(
            result,
            BoolArray::from_iter([false, false, true, false]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn all_invalid_operand_preserves_overflow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let max = PrimitiveArray::from_iter([i8::MAX]).into_array();
        let overflow = max.numeric(max.clone(), NumericOperator::Add)?;
        let null = PrimitiveArray::new(buffer![0i8], Validity::AllInvalid).into_array();

        // The executor can discover an all-null lhs after executing it.
        let lazy_null = null.numeric(max, NumericOperator::Add)?;
        for result in [
            overflow.numeric(null, NumericOperator::Add)?,
            lazy_null.numeric(overflow, NumericOperator::Add)?,
        ] {
            let mut probe = result.repeated_probe();
            for err in [
                result
                    .clone()
                    .execute::<Canonical>(&mut ctx)
                    .expect_err("batch"),
                result
                    .execute_scalar(0, &mut ctx)
                    .expect_err("one-off probe"),
                probe
                    .execute_scalar(0, &mut ctx)
                    .expect_err("repeated probe"),
            ] {
                assert!(err.to_string().contains("overflow"), "{err}");
            }
        }

        Ok(())
    }

    #[test]
    fn one_null_row_does_not_skip_a_fallible_operand() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let division = buffer![1i32, 1]
            .into_array()
            .numeric(buffer![0i32, 1].into_array(), NumericOperator::Div)?;
        let mixed = PrimitiveArray::from_option_iter([None, Some(1i32)]).into_array();
        let lazy_mixed = mixed.numeric(buffer![1i32, 1].into_array(), NumericOperator::Add)?;
        for (result, expected) in [
            (division.numeric(mixed, NumericOperator::Add)?, 2i32),
            (lazy_mixed.numeric(division, NumericOperator::Add)?, 3i32),
        ] {
            let mut probe = result.repeated_probe();
            assert_eq!(
                probe.execute_scalar(1, &mut ctx)?,
                Scalar::from(Some(expected))
            );

            for err in [
                result
                    .clone()
                    .execute::<Canonical>(&mut ctx)
                    .expect_err("batch"),
                result
                    .execute_scalar(0, &mut ctx)
                    .expect_err("one-off probe"),
                probe
                    .execute_scalar(0, &mut ctx)
                    .expect_err("repeated probe"),
            ] {
                assert!(err.to_string().contains("division by zero"), "{err}");
            }
        }

        Ok(())
    }
}
