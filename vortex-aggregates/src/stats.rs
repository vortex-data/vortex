// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Array statistics computed with the built-in aggregate functions.

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use crate::is_constant::is_constant;
use crate::is_constant::supports_is_constant;
use crate::is_sorted::IsSorted;
use crate::is_sorted::IsSortedOptions;
use crate::is_sorted::is_sorted;
use crate::is_sorted::is_strict_sorted;
use crate::min_max::MinMaxResult;
use crate::min_max::min_max;
use crate::nan_count::nan_count;
use crate::sum::sum;
use crate::uncompressed_size_in_bytes::uncompressed_size_in_bytes;

/// A session that has only the built-in aggregate functions registered.
static BUILTINS: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

/// Returns the value of `stat` for `array`, computed with the built-in aggregate functions.
///
/// This gives the same result as
/// [`StatsSetRef::compute_stat`](vortex_array::stats::StatsSetRef::compute_stat) on a session
/// that has [`initialize`](crate::initialize) applied, but it does not need the session to have
/// the built-in aggregates registered. Encoding kernels are still found in the session.
///
/// Returns `None` when the logical dtype lacks a required claim, even for an exact cache hit.
/// For arrays with device-resident buffers, returns `None` unless the statistic is cached as exact.
pub fn compute_stat(
    array: &ArrayRef,
    stat: Stat,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    if !stat.has_required_claims(array.dtype()) {
        return Ok(None);
    }

    if let Precision::Exact(value) = array.statistics().get(stat) {
        return Ok(Some(value));
    }

    if !array.is_host() {
        return Ok(None);
    }

    compute_uncached(array, stat, ctx)
}

/// Computes `stat` for `array` without reading its exact cached value first.
///
/// [`initialize`](crate::initialize) registers this function in the session for
/// [`StatsSetRef::compute_stat`](vortex_array::stats::StatsSetRef::compute_stat).
pub(crate) fn compute_uncached(
    array: &ArrayRef,
    stat: Stat,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Scalar>> {
    Ok(match stat {
        Stat::Min => min_max(array, ctx, NumericalAggregateOpts::default())?
            .map(|MinMaxResult { min, max: _ }| min),
        Stat::Max => min_max(array, ctx, NumericalAggregateOpts::default())?
            .map(|MinMaxResult { min: _, max }| max),
        Stat::Sum => Stat::Sum
            .dtype(array.dtype())
            .is_some()
            .then(|| sum(array, ctx))
            .transpose()?,
        Stat::NullCount => array.invalid_count(ctx).ok().map(Into::into),
        Stat::IsConstant => {
            if array.is_empty() || !supports_is_constant(array.dtype()) {
                None
            } else {
                Some(is_constant(array, ctx)?.into())
            }
        }
        Stat::IsSorted | Stat::IsStrictSorted => {
            let options = IsSortedOptions {
                strict: stat == Stat::IsStrictSorted,
            };
            let dtype = array.dtype();

            // The boolean helpers return false for unsupported storage. Caching that result
            // would mark the extension as unsorted.
            if dtype.is_extension() && IsSorted.return_dtype(&options, dtype).is_none() {
                return Ok(None);
            }

            let sorted = if options.strict {
                is_strict_sorted(array, ctx)?
            } else {
                is_sorted(array, ctx)?
            };

            Some(sorted.into())
        }
        Stat::UncompressedSizeInBytes => Stat::UncompressedSizeInBytes
            .dtype(array.dtype())
            .is_some()
            .then(|| uncompressed_size_in_bytes(array, ctx))
            .transpose()?
            .map(Into::into),
        Stat::NaNCount => Stat::NaNCount
            .dtype(array.dtype())
            .is_some()
            .then(|| nan_count(array, ctx))
            .transpose()?
            .map(Into::into),
    })
}

/// Resolves the aggregate function `id` with the serialized `options`.
///
/// The session's registry is used first. If the session has no aggregate function with this ID,
/// the built-in aggregate functions are used, so that a session without
/// [`initialize`](crate::initialize) can still read the statistics that Vortex writes.
///
/// Returns `None` if neither the session nor the built-in aggregates know `id`.
pub fn resolve_aggregate_fn(
    id: AggregateFnId,
    options: &[u8],
    session: &VortexSession,
) -> VortexResult<Option<AggregateFnRef>> {
    if let Some(aggregate_fn) = AggregateFnRef::from_parts(id, options, session)? {
        return Ok(Some(aggregate_fn));
    }

    let Some(plugin) = BUILTINS.aggregate_fns().find_plugin(&id) else {
        return Ok(None);
    };

    let aggregate_fn = plugin.deserialize(options, session)?;
    vortex_ensure_eq!(aggregate_fn.id(), id, "Aggregate function ID mismatch");
    Ok(Some(aggregate_fn))
}
