// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Adapts [`RowFn`] implementations to the scalar-function interface.
//!
//! The blanket [`ScalarFnVTable`] implementation supplies common arity, validity, fallibility, and
//! execution behavior. The visitor layer validates and executes the concrete signature selected by
//! dispatch. [`row_fn_return_dtype`] and [`execute_rows`] expose the same paths to public vtables
//! that delegate to a private row kernel.

use smallvec::SmallVec;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::MaskValuesRef;
use vortex_session::VortexSession;

use super::batch::ArrayInputs;
use super::batch::BatchProbe;
use super::batch::BorrowedRowFnArgs;
use super::batch::RowInputs;
use super::batch::finalize_kernel_output;
use super::row_fn::RowFn;
use super::visitor::BatchPlanner;
use super::visitor::ExecuteDenseWithRetry;
use super::visitor::ExecuteFilteredRows;
use super::visitor::ExecuteFused;
use super::visitor::ExecuteRows;
use super::visitor::ExecuteValidRows;
use super::visitor::Fused;
use crate::AnyColumnar;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::arrays::Constant;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::ScalarFnProbe;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ReduceNodeValidity;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::union_child_validities;
use crate::scalar_fn::unstable::row::execute::DenseAttempt;

impl<F: RowFn> ScalarFnVTable for F {
    type Options = F::Options;

    fn id(&self) -> ScalarFnId {
        RowFn::id(self)
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        RowFn::serialize(self, options)
    }

    fn deserialize(&self, metadata: &[u8], session: &VortexSession) -> VortexResult<Self::Options> {
        RowFn::deserialize(self, metadata, session)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(F::ARG_NAMES.len())
    }

    fn child_name(&self, _options: &Self::Options, child_index: usize) -> ChildName {
        ChildName::from(F::ARG_NAMES[child_index])
    }

    fn return_dtype(&self, options: &Self::Options, args: &[DType]) -> VortexResult<DType> {
        row_fn_return_dtype(self, options, args)
    }

    // Planning checks the arity and validates every argument dtype against the element types the
    // dispatch selects, which are the types execute decodes.
    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        row_fn_return_dtype(self, options, args).is_ok()
    }

    fn probe_scalar(
        &self,
        _options: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<Scalar> {
        args.probe_until_null(is_null_literal)
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        execute_rows(self, options, args, ctx)
    }

    // A lazy scalar-function input executes first, so one that evaluates to a constant takes the
    // all-constant path and the result stays constant. A null literal makes every row null, so then
    // no input executes. Other encoded inputs reach the row decoders as they are.
    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        let mut lazy = None;
        for index in 0..args.num_inputs() {
            if args.input_matches(index, is_null_literal)? {
                lazy = None;
                break;
            }
            if lazy.is_none() && args.input_matches(index, |input| input.is::<ScalarFn>())? {
                lazy = Some(index);
            }
        }
        if let Some(index) = lazy {
            return Ok(ScalarFnExecutionResult::execute_input::<AnyColumnar>(index));
        }
        execute_rows(self, options, args, ctx).map(ScalarFnExecutionResult::done)
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        Ok(ReduceNodeValidity::Reduced(union_child_validities(node)?))
    }

    // `RowFn` is stricter than `ScalarFnVTable::is_strict`: its kernel cannot produce null from
    // valid inputs, so batch execution derives output validity only from input validity.
    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        F::INFALLIBLE
    }
}

/// Compute the return dtype of a [`RowFn`] kernel without invoking its blanket vtable.
pub fn row_fn_return_dtype<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: &[DType],
) -> VortexResult<DType> {
    ensure_arity(function, args.len())?;

    let plan = function.dispatch(options, args, BatchPlanner::<F>::new(args))?;

    Ok(plan.result_dtype(args))
}

/// Execute a [`RowFn`] without using its blanket [`ScalarFnVTable`] implementation.
///
/// A type cannot implement both [`RowFn`] and [`ScalarFnVTable`] because every `RowFn` receives the
/// standard vtable automatically. Existing vtables can keep their custom hooks on one type and
/// delegate row execution to a private `RowFn` kernel through this function.
///
/// Nullary functions execute for `args.row_count()` rows without batch validity handling because
/// they have no input validity to propagate.
pub fn execute_rows<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: &dyn ExecutionArgs,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let arrays = (0..args.num_inputs())
        .map(|index| args.get(index))
        .collect::<VortexResult<SmallVec<[ArrayRef; 4]>>>()?;

    execute_row_inputs(
        function,
        options,
        &ArrayInputs::new(&arrays, args.row_count()),
        ctx,
    )
}

/// Execute a row function over borrowed input columns.
///
/// Callers that already hold their operands avoid collecting another owned argument list.
/// Batch inspection validates the lengths before planning or decoding the inputs.
pub(crate) fn execute_row_inputs<F: RowFn, I: RowInputs + ?Sized>(
    function: &F,
    options: &F::Options,
    inputs: &I,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    ensure_arity(function, inputs.num_inputs())?;

    if inputs.num_inputs() == 0 {
        return execute_nullary_rows(function, options, inputs.row_count(), ctx);
    }

    // Classify every input before decoding any, so a null literal in any position skips all
    // decoding, including an earlier input whose decode could fail or copy from a device.
    let probe = BatchProbe::new(|| RowFn::id(function), inputs)?;
    let collected: SmallVec<[DType; 4]>;
    let arg_dtypes = match inputs.dtypes() {
        Some(dtypes) => dtypes,
        None => {
            collected = (0..inputs.num_inputs())
                .map(|index| inputs.input(index).dtype().clone())
                .collect();
            &collected
        }
    };

    // Execute while the planning visit still holds the selected row closure. Returning only its
    // plan would require another dispatch to recover that closure. Batches that need a dense retry
    // or valid-row execution retain a plan for later visits to reproduce.
    let batch = match function.dispatch(
        options,
        arg_dtypes,
        ExecuteFused::<F, I>::new(function, inputs, probe, arg_dtypes, ctx),
    )? {
        Fused::Done(values) => return Ok(values),
        Fused::Partial(batch) => batch,
    };

    batch.execute(
        arg_dtypes,
        |args, ctx| execute_row_kernel(function, options, args, ctx),
        |args, ctx| execute_dense_attempt(function, options, args, ctx),
        |args, valid, ctx| try_execute_valid_rows(function, options, args, valid, ctx),
        |args, valid, ctx| execute_filtered_rows(function, options, args, valid, ctx),
        ctx,
    )
}

/// Execute a nullary kernel without batch validity or constant handling.
fn execute_nullary_rows<F: RowFn>(
    function: &F,
    options: &F::Options,
    row_count: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let plan = function.dispatch(options, &[], BatchPlanner::<F>::new(&[]))?;
    let result_dtype = plan.result_dtype(&[]);
    let args = BorrowedRowFnArgs::new(&[], row_count, &[], &plan);

    // A nullary function has no input validity to propagate, so its kernel output is the finished
    // column and this path labels it directly.
    let values = plan.relabel_output(execute_row_kernel(function, options, args, ctx)?)?;

    finalize_kernel_output(RowFn::id(function), &result_dtype, row_count, values, ctx)
}

fn is_null_literal(input: &ArrayRef) -> bool {
    input
        .as_opt::<Constant>()
        .is_some_and(|constant| constant.scalar().is_null())
}

fn ensure_arity<F: RowFn>(function: &F, actual: usize) -> VortexResult<()> {
    let expected = F::ARG_NAMES.len();
    vortex_ensure_eq!(
        actual,
        expected,
        "row function {} has the wrong arity",
        RowFn::id(function),
    );

    Ok(())
}

fn execute_row_kernel<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: BorrowedRowFnArgs<'_>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    function.dispatch(
        options,
        args.dtypes(),
        ExecuteRows::<F>::new(&args, args.dtypes(), args.plan(), ctx),
    )
}

fn execute_dense_attempt<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: BorrowedRowFnArgs<'_>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<DenseAttempt> {
    function.dispatch(
        options,
        args.dtypes(),
        ExecuteDenseWithRetry::<F>::new(&args, ctx),
    )
}

fn try_execute_valid_rows<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: BorrowedRowFnArgs<'_>,
    valid: MaskValuesRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    function.dispatch(
        options,
        args.dtypes(),
        ExecuteValidRows::<F>::new(&args, args.dtypes(), args.plan(), valid, ctx),
    )
}

/// Execute valid rows over `args` filtered to the valid row domain of `valid`.
fn execute_filtered_rows<F: RowFn>(
    function: &F,
    options: &F::Options,
    args: BorrowedRowFnArgs<'_>,
    valid: MaskValuesRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    function.dispatch(
        options,
        args.dtypes(),
        ExecuteFilteredRows::<F>::new(&args, args.dtypes(), args.plan(), valid, ctx),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use rstest::rstest;
    use vortex_error::VortexError;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::execute_rows;
    use super::row_fn_return_dtype;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::scalar_fn::EmptyOptions;
    use crate::scalar_fn::ScalarFnId;
    use crate::scalar_fn::VecExecutionArgs;
    use crate::scalar_fn::unstable::row::RowFn;
    use crate::scalar_fn::unstable::row::RowVisitor;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[derive(Clone)]
    struct IndexingRowFn;

    #[derive(Clone)]
    struct NullarySeven;

    #[derive(Clone)]
    struct ChangingDispatchRowFn {
        dispatches: Arc<AtomicUsize>,
        change: DispatchChange,
    }

    #[derive(Clone, Copy)]
    enum DispatchChange {
        Policy,
        Element,
    }

    impl RowFn for NullarySeven {
        type Options = EmptyOptions;

        const ARG_NAMES: &'static [&'static str] = &[];
        const INFALLIBLE: bool = true;

        fn id(&self) -> ScalarFnId {
            static ID: CachedId = CachedId::new("test.nullary_seven");
            *ID
        }

        fn dispatch<V: RowVisitor>(
            &self,
            _options: &Self::Options,
            _args: &[DType],
            visitor: V,
        ) -> VortexResult<V::VisitResult> {
            visitor.visit::<(), i64>(|()| 7)
        }
    }

    impl RowFn for IndexingRowFn {
        type Options = EmptyOptions;

        const ARG_NAMES: &'static [&'static str] = &["value"];

        const INFALLIBLE: bool = true;

        fn id(&self) -> ScalarFnId {
            static ID: CachedId = CachedId::new("test.indexing_row_fn");
            *ID
        }

        fn dispatch<V: RowVisitor>(
            &self,
            _options: &Self::Options,
            args: &[DType],
            visitor: V,
        ) -> VortexResult<V::VisitResult> {
            _ = &args[0];

            visitor.visit::<(i64,), i64>(|(value,)| value)
        }
    }

    impl RowFn for ChangingDispatchRowFn {
        type Options = EmptyOptions;

        const ARG_NAMES: &'static [&'static str] = &["value"];
        const INFALLIBLE: bool = false;

        fn id(&self) -> ScalarFnId {
            static ID: CachedId = CachedId::new("test.changing_dispatch_row_fn");
            *ID
        }

        fn dispatch<V: RowVisitor>(
            &self,
            _options: &Self::Options,
            _args: &[DType],
            visitor: V,
        ) -> VortexResult<V::VisitResult> {
            // Select `DenseWithRetry` first, so a partially valid batch dispatches again for its
            // dense attempt, and then change the policy or element type on that second dispatch.
            if self.dispatches.fetch_add(1, Ordering::Relaxed) == 0 {
                visitor.visit_deferred::<(i64,), i64, bool>(|(value,)| (value, false), |_| Ok(()))
            } else {
                match self.change {
                    DispatchChange::Policy => visitor.visit::<(i64,), i64>(|(value,)| value),
                    DispatchChange::Element => visitor
                        .visit_deferred::<(u64,), u64, bool>(|(value,)| (value, false), |_| Ok(())),
                }
            }
        }
    }

    #[test]
    fn test_return_dtype_rejects_wrong_arity_before_dispatch() {
        let error = row_fn_return_dtype(&IndexingRowFn, &EmptyOptions, &[])
            .expect_err("wrong arity must fail before dispatch");

        assert_arity_error(error);
    }

    #[test]
    fn test_execute_rejects_wrong_arity_before_dispatch() {
        let args = VecExecutionArgs::new(vec![], 0);
        let mut ctx = SESSION.create_execution_ctx();
        let error = execute_rows(&IndexingRowFn, &EmptyOptions, &args, &mut ctx)
            .expect_err("wrong arity must fail before dispatch");

        assert_arity_error(error);
    }

    #[rstest]
    #[case::empty(0)]
    #[case::nonempty(3)]
    fn test_execute_nullary_rows(#[case] row_count: usize) -> VortexResult<()> {
        let args = VecExecutionArgs::new(vec![], row_count);
        let mut ctx = SESSION.create_execution_ctx();

        let actual = execute_rows(&NullarySeven, &EmptyOptions, &args, &mut ctx)?;
        let expected = PrimitiveArray::from_iter(vec![7_i64; row_count]).into_array();

        assert_arrays_eq!(&actual, &expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_execute_dispatches_once_without_retry() -> VortexResult<()> {
        let dispatches = Arc::new(AtomicUsize::new(0));
        let function = ChangingDispatchRowFn {
            dispatches: Arc::clone(&dispatches),
            change: DispatchChange::Policy,
        };
        let input = PrimitiveArray::new(vec![1_i64, 2], Validity::NonNullable).into_array();
        let args = VecExecutionArgs::new(vec![input.clone()], 2);
        let mut ctx = SESSION.create_execution_ctx();

        let actual = execute_rows(&function, &EmptyOptions, &args, &mut ctx)?;

        assert_eq!(dispatches.load(Ordering::Relaxed), 1);
        assert_arrays_eq!(&actual, &input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_execute_rejects_dispatch_that_changes_after_planning() -> VortexResult<()> {
        let function = ChangingDispatchRowFn {
            dispatches: Arc::new(AtomicUsize::new(0)),
            change: DispatchChange::Policy,
        };
        let validity = Validity::from_iter([true, false]);
        let input = PrimitiveArray::new(vec![1_i64, 2], validity).into_array();
        let args = VecExecutionArgs::new(vec![input], 2);
        let mut ctx = SESSION.create_execution_ctx();

        let error = match execute_rows(&function, &EmptyOptions, &args, &mut ctx) {
            Err(error) => error,
            Ok(_) => {
                vortex_error::vortex_bail!("dispatch must not change after planning")
            }
        };
        let message = error.to_string();

        assert!(
            message.contains("row dispatch must select the planned nullable execution policy"),
            "unexpected error: {error}",
        );
        assert!(
            message.contains("planned DenseWithRetry, got Dense"),
            "unexpected error: {error}",
        );
        Ok(())
    }

    #[test]
    fn test_execute_revalidates_element_types_after_planning() -> VortexResult<()> {
        let function = ChangingDispatchRowFn {
            dispatches: Arc::new(AtomicUsize::new(0)),
            change: DispatchChange::Element,
        };
        let validity = Validity::from_iter([true, false]);
        let input = PrimitiveArray::new(vec![1_i64, 2], validity).into_array();
        let args = VecExecutionArgs::new(vec![input], 2);
        let mut ctx = SESSION.create_execution_ctx();

        let error = match execute_rows(&function, &EmptyOptions, &args, &mut ctx) {
            Err(error) => error,
            Ok(_) => {
                vortex_error::vortex_bail!("dispatch must preserve its planned element types")
            }
        };

        assert!(
            error
                .to_string()
                .contains("row input column has the wrong ptype"),
            "unexpected error: {error}",
        );
        Ok(())
    }

    #[track_caller]
    fn assert_arity_error(error: VortexError) {
        assert!(
            error.to_string().contains("has the wrong arity"),
            "unexpected error: {error}",
        );
    }
}
