// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Native aggregate proof effects, interpreted only by the outer array executor.
//!
//! The existing accumulator is synchronous and can execute children internally. This boundary
//! keeps that operation out of scalar/encoding vtables; it does not make aggregation fully
//! yielding, add Boolean saturation, or promise a weakest-work Max implementation.

use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::fns::max::Max;
use crate::aggregate_fn::fns::min_max::MinMax;
use crate::aggregate_fn::fns::min_max::min_max;
use crate::stats::Stat;
use crate::stats::StatsProvider;

fn required_stats(aggregate: &AggregateFnRef) -> VortexResult<&'static [Stat]> {
    let (options, stats): (_, &[Stat]) = if let Some(options) = aggregate.as_opt::<Max>() {
        (options, &[Stat::Max])
    } else if let Some(options) = aggregate.as_opt::<MinMax>() {
        (options, &[Stat::Min, Stat::Max])
    } else {
        vortex_bail!("Unsupported aggregate proof request {aggregate}; expected Max or MinMax");
    };
    vortex_ensure!(
        options.skip_nans,
        "Aggregate proof request {aggregate} requires NaN-skipping standard stats"
    );
    Ok(stats)
}

pub(crate) fn validate(input: &ArrayRef, aggregate: &AggregateFnRef) -> VortexResult<()> {
    required_stats(aggregate)?;
    vortex_ensure!(
        aggregate.state_dtype(input.dtype()).is_some(),
        "Unsupported aggregate proof request {aggregate} for {}",
        input.dtype()
    );
    Ok(())
}

/// Check only ordinary exact cache metadata; never compute or execute the input here.
pub(crate) fn is_fulfilled(input: &ArrayRef, aggregate: &AggregateFnRef) -> VortexResult<bool> {
    validate(input, aggregate)?;
    Ok(required_stats(aggregate)?
        .iter()
        .all(|&stat| input.statistics().get(stat).is_exact()))
}

pub(crate) fn fulfill_slot(
    parent: &ArrayRef,
    slot: usize,
    aggregate: &AggregateFnRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let input = parent
        .slots()
        .get(slot)
        .and_then(Option::as_ref)
        .ok_or_else(|| vortex_err!("Aggregate proof requested absent slot {slot}"))?;
    if is_fulfilled(input, aggregate)? {
        // Another consumer may have published the proof after the request was emitted.
        return Ok(());
    }
    if aggregate.is::<Max>() {
        // The native legacy-stat bridge owns result publication on this original input.
        let mut accumulator = aggregate.accumulator(input.dtype())?;
        accumulator.accumulate(input, ctx)?;
        drop(accumulator.finish()?);
    } else {
        // MinMax has no legacy Stat mapping. Reuse its existing native cache owner instead.
        drop(min_max(input, ctx, *aggregate.as_::<MinMax>())?);
    }
    vortex_ensure!(
        is_fulfilled(input, aggregate)?,
        "Aggregate proof request {aggregate} did not produce cacheable non-NULL extrema for {}; \
         empty/all-null or unsupported results cannot fulfill this request",
        input.dtype()
    );
    Ok(())
}

#[cfg(test)]
mod tests;
