// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregates over the narrow child of a [`Widen`] array.
//!
//! Results must match aggregation over the widened values. Widening preserves order and equality,
//! but sums also depend on the logical dtype's precision and overflow rules.

use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Widen;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::is_constant::IsConstant;
use crate::is_constant::is_constant;
use crate::is_sorted::IsSorted;
use crate::is_sorted::is_sorted;
use crate::is_sorted::is_strict_sorted;
use crate::max::Max;
use crate::min::Min;
use crate::min_max::MinMax;
use crate::min_max::MinMaxPartial;
use crate::min_max::MinMaxResult;
use crate::min_max::min_max;
use crate::sum::Sum;

/// Computes aggregate partials from a [`Widen`]'s child without materializing widened values.
#[derive(Debug)]
pub(crate) struct WidenArrayAggregate;

impl DynAggregateKernel for WidenArrayAggregate {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(widen) = batch.as_opt::<Widen>() else {
            return Ok(false);
        };

        let values = widen.values();
        let logical_dtype = batch.dtype();
        if !logical_dtype.is_int() && !logical_dtype.is_decimal() {
            return Ok(false);
        }

        if let Some(acc) = accumulator.downcast_mut::<Sum>() {
            if logical_dtype.is_decimal() {
                // Only the Stat::Sum path sums each batch from zero. Adding each value to the
                // running sum can overflow at different points.
                if Stat::from_aggregate_fn(acc.aggregate_fn()) != Some(Stat::Sum) {
                    return Ok(false);
                }

                // Sum converts stored values to the logical accumulator width before adding.
                let values = values.clone().execute::<Columnar>(ctx)?;
                let mut partial = acc.empty_partial()?;
                Sum.accumulate(acc.args(), &mut partial, &values, ctx)?;
                acc.fold_partial(partial)?;
                return Ok(true);
            }

            if !is_exact_sum(acc.aggregate_fn(), batch, values) {
                return Ok(false);
            }
        }

        if let Some(acc) = accumulator.downcast_mut::<IsConstant>() {
            let constant = is_constant(values, ctx)?;
            acc.fold_partial(IsConstant::make_partial(batch, constant, ctx)?)?;
            return Ok(true);
        }

        if let Some(acc) = accumulator.downcast_mut::<IsSorted>() {
            let sorted = if acc.args().options.strict {
                is_strict_sorted(values, ctx)?
            } else {
                is_sorted(values, ctx)?
            };
            acc.fold_partial(IsSorted::make_partial(batch, sorted, ctx)?)?;
            return Ok(true);
        }

        if let Some(acc) = accumulator.downcast_mut::<MinMax>() {
            let Some(MinMaxResult { min, max }) = min_max(values, ctx, *acc.args().options)? else {
                return Ok(true);
            };
            let element_dtype = logical_dtype.as_nonnullable();
            let result = MinMaxResult {
                min: min.cast(&element_dtype)?,
                max: max.cast(&element_dtype)?,
            };
            acc.fold_partial(MinMaxPartial::from_result(acc.args(), Some(result))?)?;
            return Ok(true);
        }

        let aggregate_fn = accumulator.aggregate_fn();
        if !(aggregate_fn.is::<Min>() || aggregate_fn.is::<Max>() || aggregate_fn.is::<Sum>()) {
            return Ok(false);
        }

        // Min, Max and integer Sum use the final scalar as their partial. Cast the child's
        // result to the logical state dtype before merging it into the destination.
        let partial_dtype = aggregate_fn.state_dtype(accumulator.input_dtype()).vortex_expect(
            "the served aggregate accepts the logical dtype when it accepts the narrower values",
        );
        let result = aggregate_fn.aggregate(values, ctx)?;
        accumulator.combine_partials(&result.cast(&partial_dtype)?)?;
        Ok(true)
    }
}

/// Returns whether the [`Sum`] of the values of `batch` equals the sum of the canonical batch.
///
/// - The accumulator **must** sum each batch from zero and then add the total to the running sum.
///   It does so for an aggregate with the legacy [`Stat::Sum`] slot. Otherwise it adds each value
///   to the running sum, which a batch total cannot match near the 64-bit bounds: from a running
///   sum of `i64::MAX - 5`, the values `[10, -10]` overflow, but their total of zero does not.
/// - The sum of the batch **must not** be able to overflow. `Sum` adds every integer type into a
///   64-bit sum, but checks for overflow at different points for different widths: once per block
///   for types narrower than 64 bits, and after every value for 64-bit types. A signed value of
///   `b` bits lies in `[-2^(b-1), 2^(b-1))` and an unsigned one in `[0, 2^b)`, so no sum of at
///   most `2^(64 - b)` of them leaves the range of `i64` or `u64`, and no check fires on either
///   path.
///
/// Only `Sum` with `skip_nans` has the slot. Integers have no NaNs, so `skip_nans` matters here
/// only because it selects the slot.
fn is_exact_sum(aggregate_fn: &AggregateFnRef, batch: &ArrayRef, values: &ArrayRef) -> bool {
    let DType::Primitive(values_ptype, _) = values.dtype() else {
        return false;
    };
    let max_len = 1u64 << (64 - values_ptype.bit_width());

    Stat::from_aggregate_fn(aggregate_fn) == Some(Stat::Sum) && batch.len() as u64 <= max_len
}

#[cfg(test)]
mod tests;
