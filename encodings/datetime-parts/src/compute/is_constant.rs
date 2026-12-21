// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::is_constant::is_constant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_error::VortexResult;

use crate::DateTimeParts;
use crate::array::DateTimePartsArraySlotsExt;

/// DateTimeParts-specific is_constant kernel.
///
/// Checks each component (days, seconds, subseconds) individually.
#[derive(Debug)]
pub(crate) struct DateTimePartsIsConstantKernel;

impl DynAggregateKernel for DateTimePartsIsConstantKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<IsConstant>() else {
            return Ok(false);
        };

        let Some(array) = batch.as_opt::<DateTimeParts>() else {
            return Ok(false);
        };

        let result = is_constant(array.days(), ctx)?
            && is_constant(array.seconds(), ctx)?
            && is_constant(array.subseconds(), ctx)?;
        acc.fold_partial(IsConstant::make_partial(batch, result, ctx)?)?;
        Ok(true)
    }
}
