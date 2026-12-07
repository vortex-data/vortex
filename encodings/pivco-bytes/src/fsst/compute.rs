// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Filter, compare and `LIKE` on [`PivcoFsst`], run by FSST's kernels on the decoded codes, so
//! that a predicate never decompresses the strings.

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexResult;
use vortex_fsst::FSST;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;
use vortex_mask::Mask;

use crate::PivcoFsst;

impl FilterKernel for PivcoFsst {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let fsst = Self::to_fsst(array, ctx)?;
        <FSST as FilterKernel>::filter(fsst.as_view(), mask, ctx)
    }
}

impl CompareKernel for PivcoFsst {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if rhs.as_constant().is_none() {
            return Ok(None);
        }
        let fsst = Self::to_fsst(lhs, ctx)?;
        <FSST as CompareKernel>::compare(fsst.as_view(), rhs, operator, ctx)
    }
}

impl LikeKernel for PivcoFsst {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if pattern.as_constant().is_none() || options.case_insensitive {
            return Ok(None);
        }
        let fsst = Self::to_fsst(array, ctx)?;
        <FSST as LikeKernel>::like(fsst.as_view(), pattern, options, ctx)
    }
}
