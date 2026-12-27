// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::is_constant::is_constant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_error::VortexResult;

use crate::FoR;
use crate::for_::array::FoRArrayExt;
use crate::for_::array::FoRArraySlotsExt;

/// FoR-specific is_constant kernel.
///
/// Delegates to checking if the encoded array is constant.
#[derive(Debug)]
pub(crate) struct FoRIsConstantKernel;

impl DynAggregateKernel for FoRIsConstantKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<IsConstant>() else {
            return Ok(false);
        };

        let Some(array) = batch.as_opt::<FoR>() else {
            return Ok(false);
        };
        // TODO(mk): support many references.
        if !array.references().is_global() {
            return Ok(false);
        }

        let result = is_constant(array.encoded(), ctx)?;
        acc.fold_partial(IsConstant::make_partial(batch, result, ctx)?)?;
        Ok(true)
    }
}
