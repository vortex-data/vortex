// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole-array sum dispatch and native partial construction.
//!
//! Run traversal and arithmetic are implemented in [`super::runs`].

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::runend::RunEnd;
use vortex_array::arrays::runend::RunEndArrayExt;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::runs::add_float_run;
use super::runs::add_signed_run;
use super::runs::add_unsigned_run;
use super::runs::sum_range;
use crate::sum::Sum;
use crate::sum::SumPartial;
use crate::sum::SumState;
use crate::sum_v2::SumV2;
use crate::sum_v2::SumV2Partial;

/// Whole-array primitive sum kernel for [`RunEnd`].
#[derive(Debug)]
pub(crate) struct RunEndSumKernel;

impl DynAggregateKernel for RunEndSumKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if !batch.dtype().is_primitive() {
            return Ok(false);
        }

        let aggregate_fn = accumulator.aggregate_fn();
        let Some(options) = aggregate_fn
            .as_opt::<Sum>()
            .or_else(|| aggregate_fn.as_opt::<SumV2>())
            .copied()
        else {
            return Ok(false);
        };

        let Some(array) = batch.as_opt::<RunEnd>() else {
            return Ok(false);
        };

        if array.is_empty() {
            return Ok(true);
        }

        let validity = array
            .values()
            .validity()?
            .execute_mask(array.values().len(), ctx)?;
        if validity.all_false() {
            return Ok(true);
        }

        let ends = array.ends().clone().execute::<PrimitiveArray>(ctx)?;
        let values = array.values().clone().execute::<PrimitiveArray>(ctx)?;
        let range = array.offset()..array.offset() + batch.len();
        let (sum, is_empty) = sum_primitive_runs(&ends, &values, &validity, range, options);

        if let Some(acc) = accumulator.downcast_mut::<SumV2>() {
            let partial = SumV2Partial::from_sum(sum, is_empty, &acc.dtypes().return_dtype);
            acc.fold_partial(partial)?;
        } else if let Some(acc) = accumulator.downcast_mut::<Sum>() {
            acc.fold_partial(SumPartial { current: sum })?;
        } else {
            return Ok(false);
        }

        Ok(true)
    }

    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !batch.dtype().is_primitive()
            || !(aggregate_fn.is::<Sum>() || aggregate_fn.is::<SumV2>())
        {
            return Ok(None);
        }

        let mut acc = aggregate_fn.accumulator(batch.dtype())?;
        if !self.try_accumulate(acc.as_mut(), batch, ctx)? {
            return Ok(None);
        }

        Ok(Some(acc.partial_scalar()?))
    }
}

/// Select run-end and value types, widening sums to `u64`, `i64`, or `f64`.
///
/// Returns `(sum, is_empty)` with overflow represented by `None`. Input requirements and
/// empty-input semantics are defined in [`super::runs`].
fn sum_primitive_runs(
    ends: &PrimitiveArray,
    values: &PrimitiveArray,
    validity: &Mask,
    range: Range<usize>,
    options: NumericalAggregateOpts,
) -> (Option<SumState>, bool) {
    match_each_unsigned_integer_ptype!(ends.ptype(), |E| {
        let ends = ends.as_slice::<E>();

        match_each_native_ptype!(values.ptype(),
            unsigned: |T| {
                let (sum, is_empty) = sum_range(
                    ends, values.as_slice::<T>(), validity, range, add_unsigned_run::<T>,
                );

                (sum.map(SumState::Unsigned), is_empty)
            },
            signed: |T| {
                let (sum, is_empty) = sum_range(
                    ends, values.as_slice::<T>(), validity, range, add_signed_run::<T>,
                );

                (sum.map(SumState::Signed), is_empty)
            },
            floating: |T| {
                let (sum, is_empty) = sum_range(
                    ends, values.as_slice::<T>(), validity, range,
                    |sum, value, len| add_float_run(sum, value, len, options.skip_nans),
                );

                (sum.map(SumState::Float), is_empty)
            }
        )
    })
}
