// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::Slice;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::runend::ToRuns;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::slice::SliceExecuteAdaptor;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::fill_null::FillNullExecuteAdaptor;
use vortex_error::VortexResult;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenExecuteAdaptor;
use vortex_functions::like::Like;
use vortex_functions::like::LikeExecuteAdaptor;
use vortex_session::VortexSession;

use crate::Sparse;
use crate::rules::SlicedSparseCodes;
use crate::rules::SparseCodes;

pub(crate) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Between.id(), Sparse, BetweenExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(Compare.id(), Sparse, CompareExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(FillNull.id(), Sparse, FillNullExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(Like.id(), Sparse, LikeExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(Filter.id(), Sparse, FilterExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(Slice.id(), Sparse, SliceExecuteAdaptor(Sparse));
    kernels.register_execute_parent_kernel(Dict.id(), Sparse, SparseCodes);
    kernels.register_execute_parent_kernel(Dict.id(), Slice, SlicedSparseCodes);
    kernels.register_execute_parent_kernel(ToRuns.id(), Sparse, SparseRuns);
}

#[derive(Debug)]
struct SparseRuns;

impl ExecuteParentKernel<Sparse> for SparseRuns {
    type Parent = ExactScalarFn<ToRuns>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Sparse>,
        _: ScalarFnArrayView<'_, ToRuns>,
        _: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        crate::runs::execute_runs(array, ctx).map(Some)
    }
}
