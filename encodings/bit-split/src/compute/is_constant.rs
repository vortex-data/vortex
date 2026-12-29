// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::is_constant::is_constant;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_error::VortexResult;

use crate::BitSplit;
use crate::BitSplitArraySlotsExt;

/// `BitSplit`-specific `is_constant` aggregate kernel.
///
/// Checks that slot 0 is constant; an all-null array is constant regardless of undefined bits in
/// remaining parts, otherwise every remaining part must also be constant.
#[derive(Debug)]
pub(crate) struct BitSplitIsConstantKernel;

impl DynAggregateKernel for BitSplitIsConstantKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<IsConstant>() else {
            return Ok(false);
        };
        let Some(array) = batch.as_opt::<BitSplit>() else {
            return Ok(false);
        };

        let result = is_constant_parts(array, ctx)?;
        acc.fold_partial(IsConstant::make_partial(batch, result, ctx)?)?;
        Ok(true)
    }
}

fn is_constant_parts(array: ArrayView<'_, BitSplit>, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
    if !is_constant(array.first_part(), ctx)? {
        return Ok(false);
    }
    if array.array().all_invalid(ctx)? {
        return Ok(true);
    }
    for part in array.remaining_parts().iter() {
        if !is_constant(part, ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}
