// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::Slice;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::scalar_fn::ExactScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::arrays::scalar_fn::ScalarFnArrayView;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::arrays::slice::SliceReduceAdaptor;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::mask::MaskExecuteAdaptor;
use vortex_array::scalar_fn::builtin::mask::MaskKernel;
use vortex_error::VortexResult;
use vortex_functions::like::Like;
use vortex_functions::like::LikeExecuteAdaptor;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;
use crate::arrays::shared::SharedArraySlotsExt;

/// Denominator for sparse filter/take bypass on uncached [`Shared`] arrays.
///
/// When fewer than `1 / SPARSE_DENOMINATOR` of the rows are selected and the shared array has not
/// yet been materialized, delegating directly to the encoded source avoids canonicalizing the
/// entire array (for example, point-taking 1–2 winning rows out of a 32K-row chunk).
const SPARSE_DENOMINATOR: usize = 4;

pub(crate) fn register_kernels(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Slice, Shared, const { &SliceReduceAdaptor(Shared) });
    kernels.register_execute_parent_kernel(Filter.id(), Shared, FilterExecuteAdaptor(Shared));
    kernels.register_execute_parent_kernel(Dict.id(), Shared, TakeExecuteAdaptor(Shared));
    kernels.register_execute_parent_kernel(MaskFn.id(), Shared, MaskExecuteAdaptor(Shared));
    kernels.register_execute_parent_kernel(Compare.id(), Shared, SharedCompareKernel);
    kernels.register_execute_parent_kernel(Like.id(), Shared, LikeExecuteAdaptor(Shared));
}

impl SliceReduce for Shared {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        if source.is::<Constant>() {
            return Ok(Some(source.slice(range)?));
        }
        Ok(None)
    }
}

impl FilterKernel for Shared {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        let tc = mask.true_count();
        if source.is::<Constant>()
            || tc.saturating_mul(SPARSE_DENOMINATOR) < array.len()
            || (tc.saturating_mul(4) < array.len().saturating_mul(3)
                && ctx
                    .session()
                    .kernels()
                    .has_execute_parent(Filter.id(), source.encoding_id()))
        {
            return Ok(Some(source.filter(mask.clone())?));
        }
        Ok(None)
    }
}

impl TakeExecute for Shared {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        if source.is::<Constant>()
            || indices.len().saturating_mul(SPARSE_DENOMINATOR) < array.len()
        {
            return Ok(Some(source.take(indices.clone())?));
        }
        Ok(None)
    }
}

impl MaskKernel for Shared {
    fn mask(
        array: ArrayView<'_, Self>,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        if source.is::<Constant>()
            || ctx
                .session()
                .kernels()
                .has_execute_parent(MaskFn.id(), source.encoding_id())
        {
            return Ok(Some(source.clone().mask(mask.clone())?));
        }
        Ok(None)
    }
}

#[derive(Debug)]
struct SharedCompareKernel;

impl ExecuteParentKernel<Shared> for SharedCompareKernel {
    type Parent = ExactScalarFn<Compare>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Shared>,
        parent: ScalarFnArrayView<'_, Compare>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        if !source.is::<Constant>()
            && !source.is::<Dict>()
            && !ctx
                .session()
                .kernels()
                .has_execute_parent(Compare.id(), source.encoding_id())
        {
            return Ok(None);
        }
        let Some(scalar_fn) = parent.as_opt::<ScalarFn>() else {
            return Ok(None);
        };
        let (lhs, rhs) = match child_idx {
            0 => (source.clone(), scalar_fn.get_child(1).clone()),
            1 => (scalar_fn.get_child(0).clone(), source.clone()),
            _ => return Ok(None),
        };
        Ok(Some(lhs.compare(
            rhs,
            parent.options.operator(),
            parent.options.compare_mode(),
        )?))
    }
}

impl LikeKernel for Shared {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if array.is_cached() {
            return Ok(None);
        }
        let source = array.source();
        if source.is::<Constant>()
            || source.is::<Dict>()
            || ctx
                .session()
                .kernels()
                .has_execute_parent(Like.id(), source.encoding_id())
        {
            let like_arr = Like::try_new(source.clone(), pattern.clone(), options)?.into_array();
            return Ok(Some(like_arr));
        }
        Ok(None)
    }
}
