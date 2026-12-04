// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Building blocks for [`StatsRewriteRule`](crate::stats::rewrite::StatsRewriteRule)
//! implementations: stat references over bound expressions and the NaN guards that keep
//! min/max comparisons sound for floating-point values.

use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions as AggregateEmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::all_nan::AllNan;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::BoundExpression;
use crate::ScalarFnExprExt;
use crate::bound::and;
use crate::bound::and_collect;
use crate::bound::eq;
use crate::bound::lit;
use crate::lambda::row_count::RowCount;
use crate::stats::derive::stat_expr;

pub fn row_count() -> BoundExpression {
    RowCount
        .try_new_bound_expr(EmptyOptions, [])
        .vortex_expect("row-count expressions are always well-typed")
}

// Statistics follow NaN-skipping semantics, so min and max request it explicitly.
pub fn min(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(
        expr,
        &Min.bind(NumericalAggregateOpts::skip_nans()),
        session,
    )
}

pub fn max(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(
        expr,
        &Max.bind(NumericalAggregateOpts::skip_nans()),
        session,
    )
}

pub fn null_count(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &NullCount.bind(AggregateEmptyOptions), session)
}

pub fn nan_count(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &NanCount.bind(AggregateEmptyOptions), session)
}

pub fn all_null(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &AllNull.bind(AggregateEmptyOptions), session)
}

pub fn all_non_null(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &AllNonNull.bind(AggregateEmptyOptions), session)
}

pub fn all_nan(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &AllNan.bind(AggregateEmptyOptions), session)
}

pub fn all_non_nan(expr: &BoundExpression, session: &VortexSession) -> Option<BoundExpression> {
    stat_expr(expr, &AllNonNan.bind(AggregateEmptyOptions), session)
}

pub enum NanCheck {
    NotNeeded,
    Check(BoundExpression),
    Unavailable,
}

pub trait NonNanProof {
    const EMIT_UNGUARDED_REWRITES: bool;

    fn check(expr: &BoundExpression, session: &VortexSession) -> VortexResult<NanCheck>;
}

pub struct NanCountProof;

impl NonNanProof for NanCountProof {
    const EMIT_UNGUARDED_REWRITES: bool = true;

    fn check(expr: &BoundExpression, session: &VortexSession) -> VortexResult<NanCheck> {
        non_nan_check(expr, |expr| match nan_count(expr, session) {
            Some(nan_count) => {
                NanCheck::Check(eq(nan_count, lit(0u64)).vortex_expect("NaN counts are u64"))
            }
            None => NanCheck::Unavailable,
        })
    }
}

pub struct AllNonNanProof;

impl NonNanProof for AllNonNanProof {
    const EMIT_UNGUARDED_REWRITES: bool = false;

    fn check(expr: &BoundExpression, session: &VortexSession) -> VortexResult<NanCheck> {
        non_nan_check(expr, |expr| match all_non_nan(expr, session) {
            Some(all_non_nan) => NanCheck::Check(all_non_nan),
            None => NanCheck::Unavailable,
        })
    }
}

/// Whether `dtype` can hold NaN values: floats, and extension types stored as floats.
pub(crate) fn has_nan_values(dtype: &DType) -> bool {
    match dtype {
        DType::Extension(ext_dtype) => has_nan_values(ext_dtype.storage_dtype()),
        _ => dtype.is_float(),
    }
}

/// Whether a scalar holds a float NaN value, directly or as the storage of an extension scalar.
pub(crate) fn scalar_is_nan(scalar: &Scalar) -> bool {
    if let Some(ext) = scalar.as_extension_opt() {
        return scalar_is_nan(&ext.to_storage_scalar());
    }
    if !scalar.dtype().is_float() {
        return false;
    }

    scalar.as_primitive_opt().is_some_and(|p| p.is_nan())
}

// Min/max do not order NaN values, so comparison rewrites are only sound when every
// candidate value is known to be non-NaN. Cast result dtypes are not enough: a cast
// from float (or a float-backed extension type) to non-float still needs a proof about
// the source values.
//
// Trade-off: `NanCount`, `AllNan`, and `AllNonNan` currently only accept primitive
// float dtypes, so float-backed `DType::Extension` columns yield `NanCheck::Unavailable`
// and decline min/max pruning rather than pruning unsoundly. Supporting NaN stats on
// extension storage in the future will re-enable guarded pruning for those columns.
pub fn non_nan_check(
    expr: &BoundExpression,
    proof: impl FnOnce(&BoundExpression) -> NanCheck,
) -> VortexResult<NanCheck> {
    if let Some(scalar) = expr.as_opt::<Literal>() {
        if !has_nan_values(scalar.dtype()) {
            return Ok(NanCheck::NotNeeded);
        }
        return Ok(if scalar_is_nan(scalar) {
            NanCheck::Check(lit(false))
        } else {
            NanCheck::NotNeeded
        });
    }

    if expr.is::<Cast>() {
        return non_nan_check(expr.child(0), proof);
    }

    if !has_nan_values(expr.dtype()) {
        return Ok(NanCheck::NotNeeded);
    }

    Ok(proof(expr))
}

pub fn with_non_nan_guards<'a, P: NonNanProof>(
    exprs: impl IntoIterator<Item = &'a BoundExpression>,
    value_predicate: BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let mut nan_checks = Vec::new();
    for expr in exprs {
        match P::check(expr, session)? {
            NanCheck::NotNeeded => {}
            NanCheck::Check(check) => nan_checks.push(check),
            NanCheck::Unavailable => return Ok(None),
        }
    }
    let nan_predicate = and_collect(nan_checks);

    Ok(match nan_predicate {
        Some(nan_check) => Some(and(nan_check, value_predicate)),
        // No possible NaN-bearing expression remains, so the value predicate is
        // already guarded. Only one registered rule emits this unguarded
        // rewrite so non-float comparisons are not duplicated.
        None if P::EMIT_UNGUARDED_REWRITES => Some(value_predicate),
        None => None,
    })
}
