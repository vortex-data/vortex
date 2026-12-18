// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Dict;
use vortex_array::arrays::dict::DictArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::dict::has_fallible_scalar_fn;
use vortex_error::VortexResult;

use crate::is_sorted::IsSorted;
use crate::is_sorted::is_sorted;
use crate::is_sorted::is_strict_sorted;

/// Dict-specific is_sorted kernel.
///
/// Sorted codes into sorted values produce sorted rows. Strict order also requires that null
/// codes and null values do not combine into duplicate decoded nulls.
#[derive(Debug)]
pub(crate) struct DictIsSortedKernel;

impl DynAggregateKernel for DictIsSortedKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<IsSorted>() else {
            return Ok(false);
        };

        let Some(dict) = batch.as_opt::<Dict>() else {
            return Ok(false);
        };

        if !dict.has_all_values_referenced() && has_fallible_scalar_fn(dict.values()) {
            return Ok(false);
        }

        let strict = acc.args().options.strict;

        // Both sequences can start with one null, yet decode to two leading nulls.
        if strict && dict.codes().dtype().is_nullable() && dict.values().dtype().is_nullable() {
            return Ok(false);
        }

        let result = if strict {
            is_strict_sorted(dict.values(), ctx)? && is_strict_sorted(dict.codes(), ctx)?
        } else {
            is_sorted(dict.values(), ctx)? && is_sorted(dict.codes(), ctx)?
        };

        if !result {
            // The decoded array may still be sorted even if its codes or values are not.
            return Ok(false);
        }

        acc.fold_partial(IsSorted::make_partial(batch, true, ctx)?)?;
        Ok(true)
    }
}
