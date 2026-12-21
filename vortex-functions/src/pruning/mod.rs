// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Statistics-based pruning rewrites for this crate's scalar functions.

use std::cmp::Ordering;

use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::null_count::NullCount;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::StringLike;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::bound::and;
use vortex_expr::bound::and_collect;
use vortex_expr::bound::compare_with_mode;
use vortex_expr::bound::eq;
use vortex_expr::bound::gt;
use vortex_expr::bound::gt_eq;
use vortex_expr::bound::lit;
use vortex_expr::bound::lt;
use vortex_expr::bound::or;
use vortex_expr::stats::derive::StatDerivation;
use vortex_expr::stats::rewrite::StatsRewriteRule;
use vortex_expr::stats::rewrite::falsify;
use vortex_expr::stats::rewrite::helpers::*;
use vortex_expr::stats::rewrite::satisfy;
use vortex_expr::stats::session::StatsSessionExt;
use vortex_session::VortexSession;

use self::dynamic_expression::DynamicExpressionStatsRewrite;
use self::is_null::IsNullAllNonNullStatsRewrite;
use self::is_null::IsNullAllNullStatsRewrite;
use self::is_null::IsNullNullCountStatsRewrite;
use self::like_variant::LikeVariant;
use self::set_disjoint::SetDisjoint;
use self::set_disjoint::SortedValues;
use crate::between::Between;
use crate::dynamic::DynamicComparison;
use crate::expr::bound::dynamic_with_options;
use crate::is_nan::IsNan;
use crate::like::Like;
use crate::list_contains::InList;
use crate::list_contains::ListContains;
use crate::list_contains::PreparedSet;
use crate::list_contains::PreparedSetData;
use crate::lower::Lower;
use crate::lower_bound::LowerBound;
use crate::lower_bound::LowerBoundKind;

#[cfg(test)]
mod derive_tests;
mod dynamic_expression;
mod is_null;
mod like_variant;
mod set_disjoint;
#[cfg(test)]
mod tests;
mod variant_keys;

/// Register the stats rewrite rules for this crate's scalar functions.
pub fn initialize(session: &VortexSession) {
    let stats = session.stats();
    stats.register_rewrite(BetweenStatsRewrite);
    stats.register_rewrite(IsNanNaNCountStatsRewrite);
    stats.register_rewrite(IsNanAllNonNanStatsRewrite);
    stats.register_rewrite(IsNanAllNanStatsRewrite);
    stats.register_rewrite(IsNullNullCountStatsRewrite);
    stats.register_rewrite(IsNullAllNonNullStatsRewrite);
    stats.register_rewrite(IsNullAllNullStatsRewrite);
    stats.register_rewrite(LikeStatsRewrite);
    stats.register_rewrite(ListContainsNanCountStatsRewrite(ListContains.id()));
    stats.register_rewrite(ListContainsAllNonNanStatsRewrite(ListContains.id()));
    stats.register_rewrite(ListContainsNanCountStatsRewrite(InList.id()));
    stats.register_rewrite(ListContainsAllNonNanStatsRewrite(InList.id()));
    stats.register_rewrite(DynamicComparisonNanCountStatsRewrite);
    stats.register_rewrite(DynamicComparisonAllNonNanStatsRewrite);
    stats.register_rewrite(DynamicExpressionStatsRewrite);
    stats.register_stat_derivation(LowerStatDerivation);
    stats.register_stat_derivation(variant_keys::VariantGetStats);
    session
        .kernels()
        .register_scalar_fn(variant_keys::KeyAbsent);
    // Built only by the `IN` pruning rules, so registered only to execute.
    session.kernels().register_scalar_fn(SetDisjoint);
}

#[derive(Debug)]
struct BetweenStatsRewrite;

impl StatsRewriteRule for BetweenStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Between.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        let options = expr.as_::<Between>();
        let arr = expr.child(0).clone();
        let lower = expr.child(1).clone();
        let upper = expr.child(2).clone();

        let lhs = compare_with_mode(
            options.lower_strict.to_operator(),
            CompareMode::TOTAL_ORDER,
            lower,
            arr.clone(),
        )?;
        let rhs = compare_with_mode(
            options.upper_strict.to_operator(),
            CompareMode::TOTAL_ORDER,
            arr,
            upper,
        )?;
        falsify(&and(lhs, rhs), session)
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        let options = expr.as_::<Between>();
        let arr = expr.child(0).clone();
        let lower = expr.child(1).clone();
        let upper = expr.child(2).clone();

        let lhs = compare_with_mode(
            options.lower_strict.to_operator(),
            CompareMode::TOTAL_ORDER,
            lower,
            arr.clone(),
        )?;
        let rhs = compare_with_mode(
            options.upper_strict.to_operator(),
            CompareMode::TOTAL_ORDER,
            arr,
            upper,
        )?;
        satisfy(&and(lhs, rhs), session)
    }
}

/// Rewrites `is_nan` using the `NaNCount` stat: the predicate is falsified when a zone
/// contains no NaN values, and satisfied when every row in the zone is NaN.
#[derive(Debug)]
struct IsNanNaNCountStatsRewrite;

impl StatsRewriteRule for IsNanNaNCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNan.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        nan_count(expr.child(0), session)
            .map(|nan_count| eq(nan_count, lit(0u64)))
            .transpose()
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        nan_count(expr.child(0), session)
            .map(|nan_count| eq(nan_count, row_count()))
            .transpose()
    }
}

/// Falsifies `is_nan` when the `AllNonNan` pruning stat proves that no value in the zone
/// is NaN.
#[derive(Debug)]
struct IsNanAllNonNanStatsRewrite;

impl StatsRewriteRule for IsNanAllNonNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNan.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(all_non_nan(expr.child(0), session))
    }
}

/// Satisfies `is_nan` when the `AllNan` pruning stat proves that every value in the zone
/// is NaN.
#[derive(Debug)]
struct IsNanAllNanStatsRewrite;

impl StatsRewriteRule for IsNanAllNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNan.id()
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(all_nan(expr.child(0), session))
    }
}

#[derive(Debug)]
struct LikeStatsRewrite;

impl StatsRewriteRule for LikeStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Like.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        let like_options = expr.as_::<Like>();
        if like_options.negated || like_options.case_insensitive {
            return Ok(None);
        }

        let Some(pattern) = expr.child(1).as_opt::<Literal>() else {
            return Ok(None);
        };
        let Some(pattern) = pattern.as_utf8().value() else {
            return Ok(None);
        };

        let source = expr.child(0);
        let bounds = || min(source, session).zip(max(source, session));
        Ok(match LikeVariant::from_str(pattern) {
            Some(LikeVariant::Exact(text)) => {
                let Some((source_min, source_max)) = bounds() else {
                    return Ok(None);
                };
                Some(or(
                    gt(source_min, lit(text.as_ref()))?,
                    lt(source_max, lit(text.as_ref()))?,
                ))
            }
            Some(LikeVariant::Prefix(prefix)) => {
                let Some(successor) = prefix.to_string().increment().ok() else {
                    return Ok(None);
                };
                let Some((source_min, source_max)) = bounds() else {
                    return Ok(None);
                };
                Some(or(
                    gt_eq(source_min, lit(successor))?,
                    lt(source_max, lit(prefix.as_ref()))?,
                ))
            }
            None => None,
        })
    }
}

#[derive(Debug)]
struct ListContainsNanCountStatsRewrite(ScalarFnId);

impl StatsRewriteRule for ListContainsNanCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        self.0
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        list_contains_falsify::<NanCountProof>(expr, session)
    }
}

#[derive(Debug)]
struct ListContainsAllNonNanStatsRewrite(ScalarFnId);

impl StatsRewriteRule for ListContainsAllNonNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        self.0
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        list_contains_falsify::<AllNonNanProof>(expr, session)
    }
}

/// Larger lists of primitive, UTF-8 or binary elements compared in total order use one binary
/// range lookup per zone instead of a test per element. Other larger lists use the list's bounds.
const MAX_LIST_ELEMENT_FALSIFICATIONS: usize = 16;

/// The smallest and largest non-null elements, or `None` when there are none or two elements
/// are unordered.
fn non_null_bounds(elements: &[Scalar]) -> Option<(&Scalar, &Scalar)> {
    let mut non_null = elements.iter().filter(|element| !element.is_null());
    let first = non_null.next()?;
    non_null.try_fold((first, first), |(low, high), element| {
        let low = match element.partial_cmp(low)? {
            Ordering::Less => element,
            Ordering::Equal | Ordering::Greater => low,
        };
        let high = match element.partial_cmp(high)? {
            Ordering::Greater => element,
            Ordering::Equal | Ordering::Less => high,
        };
        Some((low, high))
    })
}

/// Stat comparison mode for [`list_contains_falsify`], or `None` if total-order bounds are unsound.
fn list_contains_stat_compare_mode(mode: CompareMode, needle_dtype: &DType) -> Option<CompareMode> {
    let mode = mode.for_dtype(needle_dtype);
    if mode.is_total_order() {
        return Some(CompareMode::TOTAL_ORDER);
    }
    let order = mode.float_order_for(needle_dtype).ok()?;
    if mode.float_order().is_none() {
        return Some(CompareMode::UNSPECIFIED);
    }
    if !needle_dtype.is_float() {
        // Total-order bounds on nested/extension float types do not refine coarser float orders.
        return None;
    }
    match order {
        FloatOrder::TotalOrder => Some(CompareMode::TOTAL_ORDER),
        // Non-NaN guards exclude NaNs in `needle`, so `ZerosEqual` matches signed-zero equality
        // while keeping bitwise NaN order for `non_null_bounds`.
        FloatOrder::ZerosEqual | FloatOrder::Canonical | FloatOrder::Ieee754 => {
            Some(CompareMode::new(FloatOrder::ZerosEqual))
        }
        _ => None,
    }
}

fn list_contains_falsify<P: NonNanProof>(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let (compare_mode, list, needle) = if let Some(&mode) = expr.as_opt::<ListContains>() {
        (mode, expr.child(0), expr.child(1))
    } else if let Some(&mode) = expr.as_opt::<InList>() {
        (mode, expr.child(1), expr.child(0))
    } else {
        return Ok(None);
    };

    let nan_check = P::check(needle, session)?;
    // Only one rule emits non-float proofs, so skip the list work in the other.
    if !P::EMIT_UNGUARDED_REWRITES && matches!(nan_check, NanCheck::NotNeeded) {
        return Ok(None);
    }

    // Reduction replaces a literal list with a set prepared from it.
    let list_scalar = list
        .as_opt::<Literal>()
        .or_else(|| list.as_opt::<PreparedSet>().map(PreparedSetData::list));
    let Some(list) = list_scalar.and_then(|scalar| scalar.as_list_opt()) else {
        return Ok(None);
    };
    let Some(elements) = list.elements() else {
        return Ok(None);
    };
    if elements.is_empty() {
        return Ok(P::EMIT_UNGUARDED_REWRITES.then(|| lit(true)));
    }
    if matches!(nan_check, NanCheck::Unavailable) {
        return Ok(None);
    }

    let Some(stat_compare_mode) = list_contains_stat_compare_mode(compare_mode, needle.dtype())
    else {
        return Ok(None);
    };

    let Some(value_max) = max(needle, session) else {
        return Ok(None);
    };
    let Some(value_min) = min(needle, session) else {
        return Ok(None);
    };

    let cmp = |operator, a, b| compare_with_mode(operator, stat_compare_mode, a, b);
    let per_element = || -> VortexResult<Option<BoundExpression>> {
        let comparisons = elements
            .iter()
            .map(|value| {
                Ok(or(
                    cmp(CompareOperator::Lt, value_max.clone(), lit(value.clone()))?,
                    cmp(CompareOperator::Gt, value_min.clone(), lit(value.clone()))?,
                ))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(and_collect(comparisons))
    };
    let value_predicate = if elements.len() <= MAX_LIST_ELEMENT_FALSIFICATIONS {
        per_element()?
    } else if stat_compare_mode.float_order_for(needle.dtype())? == FloatOrder::TotalOrder
        && SortedValues::supports(list.element_dtype())
        && [&value_min, &value_max]
            .iter()
            .all(|bound| bound.dtype().eq_ignore_nullability(list.element_dtype()))
    {
        let values = SortedValues::new(list.element_dtype().clone(), elements);
        Some(SetDisjoint.try_new_bound_expr(values, [value_min.clone(), value_max.clone()])?)
    } else if let Some((low, high)) = non_null_bounds(&elements) {
        Some(or(
            cmp(CompareOperator::Lt, value_max.clone(), lit(low.clone()))?,
            cmp(CompareOperator::Gt, value_min.clone(), lit(high.clone()))?,
        ))
    } else {
        per_element()?
    };
    value_predicate
        .map(|value_predicate| with_non_nan_guards::<P>([needle], value_predicate, session))
        .transpose()
        .map(Option::flatten)
}

#[derive(Debug)]
struct DynamicComparisonNanCountStatsRewrite;

impl StatsRewriteRule for DynamicComparisonNanCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        DynamicComparison.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        dynamic_comparison_falsify::<NanCountProof>(expr, session)
    }
}

#[derive(Debug)]
struct DynamicComparisonAllNonNanStatsRewrite;

impl StatsRewriteRule for DynamicComparisonAllNonNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        DynamicComparison.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        dynamic_comparison_falsify::<AllNonNanProof>(expr, session)
    }
}

fn dynamic_comparison_falsify<P: NonNanProof>(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let dynamic = expr.as_::<DynamicComparison>();
    let lhs = expr.child(0);

    let Some((operator, lhs_stat)) = (match dynamic.operator() {
        CompareOperator::Eq | CompareOperator::NotEq => None,
        CompareOperator::Gt => max(lhs, session).map(|lhs_stat| (CompareOperator::Lte, lhs_stat)),
        CompareOperator::Gte => max(lhs, session).map(|lhs_stat| (CompareOperator::Lt, lhs_stat)),
        CompareOperator::Lt => min(lhs, session).map(|lhs_stat| (CompareOperator::Gte, lhs_stat)),
        CompareOperator::Lte => min(lhs, session).map(|lhs_stat| (CompareOperator::Gt, lhs_stat)),
    }) else {
        return Ok(None);
    };

    let value_predicate = dynamic_with_options(
        dynamic.with_operator(operator, !dynamic.default()),
        lhs_stat,
    );
    with_non_nan_guards::<P>([lhs], value_predicate, session)
}

/// Bounds the statistics of `lower(input)` from the byte-ordered min/max of `input`.
#[derive(Debug)]
struct LowerStatDerivation;

impl StatDerivation for LowerStatDerivation {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Lower.id()
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression> {
        let input = expr.child(0);
        let kind = if aggregate_fn.is::<Min>() {
            LowerBoundKind::Min
        } else if aggregate_fn.is::<Max>() {
            LowerBoundKind::Max
        } else if aggregate_fn.is::<NullCount>() {
            // Lowercasing maps nulls to nulls and values to values.
            return null_count(input, session);
        } else {
            return None;
        };
        LowerBound
            .try_new_bound_expr(kind, [min(input, session)?, max(input, session)?])
            .ok()
    }
}
