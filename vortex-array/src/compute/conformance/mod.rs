// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::session::AggregateFnSessionExt;
use crate::scalar::Scalar;
use crate::stats::Stat;

pub mod binary_numeric;
pub mod cast;
pub mod consistency;
pub mod filter;
#[cfg(feature = "_test-harness-hegel")]
pub mod hegel;
pub mod mask;
pub mod search_sorted;
pub mod take;

/// Computes `stat` for `array` with the function the session registers for statistics.
///
/// # Panics
///
/// Panics if the session registers no function that computes statistics, so that a conformance
/// suite run with an incomplete session fails rather than silently skipping its statistics checks.
/// Register it with `vortex_aggregates::initialize`.
pub(crate) fn conformance_stat(
    array: &ArrayRef,
    stat: Stat,
    ctx: &mut ExecutionCtx,
) -> Option<Scalar> {
    assert!(
        ctx.session().aggregate_fns().compute_stat_fn().is_some(),
        "conformance tests require the session to register a function that computes statistics"
    );

    array
        .statistics()
        .compute_stat(stat, ctx)
        .vortex_expect("statistic should compute in conformance test")
}
