// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::ArrayView;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFnArray;
use crate::arrays::runend::RunEnd;
use crate::arrays::runend::array::RunEndArrayExt;
use crate::arrays::runend::array::RunEndArraySlotsExt;
use crate::arrays::scalar_fn::AnyScalarFn;
use crate::arrays::scalar_fn::ScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::cast::Cast;
use crate::scalar_fn::builtin::cast::CastReduceAdaptor;
use crate::scalar_fn::builtin::fill_null::FillNull;
use crate::scalar_fn::builtin::fill_null::FillNullReduceAdaptor;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Cast, RunEnd, const { &CastReduceAdaptor(RunEnd) });
    kernels.register_reduce_parent_rule(AnyScalarFn, RunEnd, const { &RunEndScalarFnRule });
    kernels.register_reduce_parent_rule(FillNull, RunEnd, const { &FillNullReduceAdaptor(RunEnd) });
}

/// A rule to push down scalar functions through run-end encoding into the values array.
///
/// This only works if all other children of the scalar function array are constants.
#[derive(Debug)]
pub(crate) struct RunEndScalarFnRule;

impl ArrayParentReduceRule<RunEnd> for RunEndScalarFnRule {
    type Parent = AnyScalarFn;

    fn reduce_parent(
        &self,
        run_end: ArrayView<'_, RunEnd>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // A later filter or slice can hide a run even when every run is visible now.
        let infallible = parent.scalar_fn().signature().is_infallible();
        if !infallible || !supports_run_values(parent, child_idx) {
            return Ok(None);
        }

        let values = apply_to_values(parent, child_idx, run_end.values())?;
        // SAFETY: The function produces one value for every original run.
        Ok(Some(
            unsafe {
                RunEnd::new_unchecked(
                    run_end.ends().clone(),
                    values,
                    run_end.offset(),
                    run_end.len(),
                )
            }
            .into_array(),
        ))
    }
}

impl ExecuteParentKernel<RunEnd> for RunEndScalarFnRule {
    type Parent = AnyScalarFn;

    fn execute_parent(
        &self,
        run_end: ArrayView<'_, RunEnd>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !supports_run_values(parent, child_idx) {
            return Ok(None);
        }
        if run_end.is_empty() {
            // Execute the function on an empty input so unsupported operations still report errors.
            return apply_to_values(parent, child_idx, &run_end.values().slice(0..0)?).map(Some);
        }

        let runs = run_end.find_physical_range(0..run_end.len(), ctx)?;
        let ends = run_end.ends().slice(runs.clone())?;
        let values = apply_to_values(parent, child_idx, &run_end.values().slice(runs)?)?
            .execute::<Canonical>(ctx)?
            .into_array();

        // SAFETY: Both children retain exactly the runs that cover the original logical range.
        Ok(Some(
            unsafe { RunEnd::new_unchecked(ends, values, run_end.offset(), run_end.len()) }
                .into_array(),
        ))
    }
}

fn supports_run_values(parent: ArrayView<'_, ScalarFn>, child_idx: usize) -> bool {
    // Casts also support nested and extension results through RunEnd's generic decoder.
    let supported_dtype = parent.scalar_fn().is::<Cast>()
        || matches!(
            parent.dtype(),
            DType::Bool(_) | DType::Primitive(..) | DType::Utf8(_)
        );
    // During execution the current child can be detached from its parent.
    supported_dtype
        && (0..parent.nchildren())
            .all(|idx| idx == child_idx || parent.get_child(idx).is::<Constant>())
}

fn apply_to_values(
    parent: ArrayView<'_, ScalarFn>,
    child_idx: usize,
    values: &ArrayRef,
) -> VortexResult<ArrayRef> {
    let children = (0..parent.nchildren()).map(|idx| {
        if idx == child_idx {
            values.clone()
        } else {
            let constant = parent.get_child(idx).as_::<Constant>();
            ConstantArray::new(constant.scalar().clone(), values.len()).into_array()
        }
    });
    Ok(ScalarFnArray::try_new(parent.scalar_fn().clone(), children)?.into_array())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::runend::RunEnd;
    use crate::arrays::runend::array::RunEndArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::optimizer::ArrayOptimizer;
    use crate::scalar::NumericOperator;
    use crate::stats::Precision;
    use crate::stats::Stat;
    use crate::test_harness::ExpectedOutcome;
    use crate::test_harness::assert_execution_paths;

    #[test]
    fn filter_after_optimizing_checked_add_ignores_dropped_run() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let ends = buffer![1u32, 2, 3].into_array();
        // The previous reduction used these bounds to push the addition into all three runs.
        ends.statistics().set(Stat::Min, Precision::exact(1u32));
        ends.statistics().set(Stat::Max, Precision::exact(3u32));
        let runs = RunEnd::try_new(ends, buffer![1i8, 127, 2].into_array(), &mut ctx)?;
        let sum = runs
            .into_array()
            .numeric(
                ConstantArray::new(1i8, 3).into_array(),
                NumericOperator::Add,
            )?
            .optimize_ctx(&ctx)?;
        let filtered = sum.filter(Mask::from_iter([true, false, true]))?;
        assert_arrays_eq!(filtered, buffer![2i8, 3].into_array(), &mut ctx);
        Ok(())
    }

    #[test]
    fn checked_subtract_executes_on_visible_run_values() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let runs = RunEnd::try_new_offset_length(
            buffer![2u32, 4, 9, 16].into_array(),
            buffer![i8::MIN, 7, 11, i8::MIN].into_array(),
            2,
            5,
            &mut ctx,
        )?;
        let difference = ConstantArray::new(20i8, 5)
            .into_array()
            .numeric(runs.into_array(), NumericOperator::Sub)?;
        let result = ctx
            .try_execute_parent(&difference)?
            .expect("run-wise subtraction");
        assert_eq!(result.as_::<RunEnd>().values().len(), 2);
        assert_arrays_eq!(result, buffer![13i8, 13, 9, 9, 9].into_array(), &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::hidden_overflow(0, ExpectedOutcome::Array(buffer![2i8].into_array()))]
    #[case::visible_overflow(1, ExpectedOutcome::Error)]
    fn test_runend_checked_add_checks_only_visible_runs(
        #[case] offset: usize,
        #[case] expected: ExpectedOutcome,
    ) -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let runs = RunEnd::try_new_offset_length(
            buffer![1u32, 2].into_array(),
            buffer![1i8, 127].into_array(),
            offset,
            1,
            &mut ctx,
        )?;
        assert_execution_paths(
            &[runs.into_array()],
            |inputs| {
                inputs[0].numeric(
                    ConstantArray::new(1i8, inputs[0].len()).into_array(),
                    NumericOperator::Add,
                )
            },
            expected,
            &mut ctx,
        );
        Ok(())
    }
}
