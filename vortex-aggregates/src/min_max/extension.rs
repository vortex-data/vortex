// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use super::MinMaxPartial;
use super::MinMaxResult;
use super::min_max;
use super::minmax_value_dtype;

pub(super) fn accumulate_extension(
    args: AggregateArgs<'_, NumericalAggregateOpts>,
    partial: &mut MinMaxPartial,
    array: &ExtensionArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    // A NaN in float storage comes back as NaN extrema, which `merge` skips or poisons with.
    let Some(MinMaxResult { min, max }) = min_max(array.storage_array(), ctx, *args.options)?
    else {
        return Ok(());
    };

    let value_dtype = minmax_value_dtype(array.dtype());
    let local = MinMaxResult {
        min: Scalar::try_new(value_dtype.clone(), min.into_value())?,
        max: Scalar::try_new(value_dtype, max.into_value())?,
    };

    partial.merge(args, Some(local))
}
