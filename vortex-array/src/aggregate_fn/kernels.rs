// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pluggable aggregate function kernels used to provide encoding-specific implementations of
//! aggregate functions.

use std::fmt::Debug;

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::GroupedArray;
use crate::scalar::Scalar;

/// A pluggable kernel for a single aggregate group.
pub trait DynAggregateKernel: 'static + Send + Sync + Debug {
    /// Accumulate the entire batch, or return `false` with the accumulator unchanged.
    ///
    /// Override this to merge native state directly. The default implementation parses the
    /// partial scalar returned by [`Self::aggregate`]. A nullable accumulator may receive a
    /// non-nullable batch.
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(partial) = self.aggregate(accumulator.aggregate_fn(), batch, ctx)? else {
            return Ok(false);
        };

        accumulator.combine_partials(&partial)?;
        Ok(true)
    }

    /// Return this batch's partial scalar, or `None` if the kernel declines.
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>>;
}

/// A pluggable kernel for batch aggregation of many groups.
///
/// A kernel can be registered either for an aggregate function regardless of the element encoding,
/// or for a specific aggregate function and element encoding. Element-encoding kernels are matched
/// on the inner array of the provided grouped array, not on the outer list encoding. This is more
/// pragmatic than having every kernel match on the outer list encoding and having to deal with the
/// possibility of multiple list encodings.
///
/// Each value in the grouped array represents a group and the result of the grouped aggregate
/// should be an array of the same length, where each element is the aggregate state of the
/// corresponding group.
///
/// Return `Ok(None)` if the kernel cannot be applied to the given aggregate function.
pub trait DynGroupedAggregateKernel: 'static + Send + Sync + Debug {
    /// Aggregate each group in the provided grouped array and return an array of the aggregate
    /// states.
    fn grouped_aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        groups: &GroupedArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;
}
