// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::nan_count::nan_count;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;

/// ALP-specific NaN count kernel.
///
/// NaN values can only appear in the patches array of an ALP-encoded array, since the encoded
/// integer values cannot represent NaN. This avoids decoding the entire array.
#[derive(Debug)]
pub(crate) struct ALPNanCountKernel;

impl DynAggregateKernel for ALPNanCountKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<NanCount>() else {
            return Ok(false);
        };

        let Some(alp) = batch.as_opt::<ALP>() else {
            return Ok(false);
        };

        let count = if let Some(patches) = alp.patches() {
            nan_count(patches.values(), ctx)?
        } else {
            0
        };

        acc.fold_partial(count as u64)?;
        Ok(true)
    }
}
