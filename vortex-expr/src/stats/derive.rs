// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session-registered derivations of a scalar function's result statistics from the statistics
//! of its inputs.
//!
//! Stats rewrite rules bound sub-expressions of a predicate, such as the min and max of
//! `cast(col)` in `cast(col) > 5`. Statistics are stored only for columns, so a statistic of
//! `cast(col)` must be expressed in terms of the statistics of `col`. A [`StatDerivation`]
//! registered for a scalar function says how.

use std::fmt::Debug;
use std::sync::Arc;

use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::Claim;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_session::VortexSession;

use crate::stats::bound;
use crate::stats::session::StatsSessionExt;

/// Shared reference to a statistic derivation.
pub type StatDerivationRef = Arc<dyn StatDerivation>;

/// Expresses the statistics of a scalar function's result in terms of the statistics of its
/// inputs.
///
/// At most one derivation is registered per scalar function. When one is registered, it decides
/// every statistic of expressions rooted at that function: stats rewrites never read a statistic
/// stored for such an expression itself.
pub trait StatDerivation: Debug + Send + Sync + 'static {
    /// Returns the scalar function id whose statistics this derivation describes.
    fn scalar_fn_id(&self) -> ScalarFnId;

    /// Expresses the statistic `aggregate_fn` of `expr`, whose root scalar function id is
    /// [`Self::scalar_fn_id`], as an expression over statistics of other expressions.
    ///
    /// Returns `None` when the statistic cannot be known from statistics.
    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression>;
}

/// Expresses the statistic `aggregate_fn` of `expr` as an expression over the statistics that
/// can be read for the current scope.
///
/// If a [`StatDerivation`] is registered for the root scalar function of `expr`, it decides the
/// statistic. Otherwise this is a reference to `aggregate_fn` of `expr` itself. Returns `None`
/// when the statistic cannot be known, for example when the aggregate does not support the dtype
/// of `expr`.
pub fn stat_expr(
    expr: &BoundExpression,
    aggregate_fn: &AggregateFnRef,
    session: &VortexSession,
) -> Option<BoundExpression> {
    // A derivation can return a literal without reading a materialized state, but it still
    // cannot support an aggregate whose result type is undefined for this expression.
    aggregate_fn.return_dtype(expr.dtype())?;

    // Even an equality predicate can turn into a range check during pruning. Check the
    // logical order before deriving bounds from a literal or reading them from a column.
    if (aggregate_fn.is::<Min>() || aggregate_fn.is::<Max>()) && !expr.dtype().holds(Claim::Ord) {
        return None;
    }

    if let Some(scalar_fn) = expr.as_scalar()
        && let Some(derivation) = session.stats().stat_derivation_for(scalar_fn.id())
    {
        return derivation.derive_stat(expr, aggregate_fn, session);
    }

    // A direct reference reads a materialized state, so the state dtype must exist as well.
    aggregate_fn.state_dtype(expr.dtype())?;

    Some(bound::stat(expr.clone(), aggregate_fn.clone()))
}
