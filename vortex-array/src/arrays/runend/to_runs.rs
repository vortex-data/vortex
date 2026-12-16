// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::ArrayView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Chunked;
use crate::arrays::Constant;
use crate::arrays::Dict;
use crate::arrays::Masked;
use crate::arrays::RunEnd;
use crate::arrays::ScalarFnArray;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::matcher::Matcher;
use crate::optimizer::ArrayOptimizer;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnRef;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::vtable::VTable;

/// Requests run-preserving execution through registered encoding kernels.
#[derive(Clone, Debug)]
pub struct ToRuns;

impl ScalarFnVTable for ToRuns {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.to_runs");
        *ID
    }
    fn arity(&self, _: &EmptyOptions) -> Arity {
        Arity::Exact(1)
    }
    fn child_name(&self, _: &EmptyOptions, _: usize) -> ChildName {
        "input".into()
    }
    fn return_dtype(&self, _: &EmptyOptions, args: &[DType]) -> VortexResult<DType> {
        Ok(args[0].clone())
    }
    fn supports(&self, _: SupportsFn<'_>, _: &EmptyOptions, _: &[DType]) -> bool {
        true
    }

    fn execute(
        &self,
        _: &EmptyOptions,
        args: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        args.get(0)
    }

    fn execute_step(
        &self,
        _: &EmptyOptions,
        args: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        if args.input_matches(0, crate::canonical::AnyCanonical::matches)? {
            Ok(ScalarFnExecutionResult::done(args.get(0)?))
        } else {
            Ok(ScalarFnExecutionResult::execute_input::<
                crate::canonical::AnyCanonical,
            >(0))
        }
    }
}

struct RunsOutput;

impl Matcher for RunsOutput {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<&ArrayRef> {
        (array.is::<RunEnd>() || array.is::<Constant>() || array.is::<Chunked>()).then_some(array)
    }
}

pub(super) fn execute_chunk(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    if RunsOutput::matches(&array) || crate::canonical::AnyCanonical::matches(&array) {
        return Ok(array);
    }
    static FUNCTION: LazyLock<ScalarFnRef> = LazyLock::new(|| ToRuns.bind(EmptyOptions));
    let array = ScalarFnArray::try_new(FUNCTION.clone(), [array])?
        .into_array()
        .optimize_ctx(ctx)?;
    let array = ctx.try_execute_parent(&array)?.unwrap_or(array);
    if RunsOutput::matches(&array) || crate::canonical::AnyCanonical::matches(&array) {
        Ok(array)
    } else {
        array.execute_until::<RunsOutput>(ctx)
    }
}

#[derive(Debug)]
struct BuiltinRuns;

impl<V: VTable> ExecuteParentKernel<V> for BuiltinRuns {
    type Parent = ExactScalarFn<ToRuns>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        _: ScalarFnArrayView<'_, ToRuns>,
        _: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        super::runs::execute_builtin(array.array().clone(), ctx).map(Some)
    }
}

pub(super) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_scalar_fn(ToRuns);
    kernels.register_execute_parent_kernel(ToRuns.id(), Dict, BuiltinRuns);
    kernels.register_execute_parent_kernel(ToRuns.id(), Masked, BuiltinRuns);
    kernels.register_execute_parent_kernel(ToRuns.id(), Chunked, BuiltinRuns);
    kernels.register_execute_parent_kernel(ToRuns.id(), Constant, BuiltinRuns);
    kernels.register_execute_parent_kernel(ToRuns.id(), RunEnd, BuiltinRuns);
}
