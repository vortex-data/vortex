// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Uses stored zone statistics to prove that filters on a nullable [`Pack`](super::Pack)
//! cannot match.
//!
//! For an integer `s.x`, `min(s.x) >= 10` proves that `s.x < 10` has no matches. A value hidden
//! by `s` can lower the stored minimum, making the proof harder to satisfy. When the stored
//! minimum is still at least 10, the scan can skip the zone.
//!
//! Zone maps beneath a nullable struct are treated as covering hidden values: releases up to
//! 0.88.0 and legacy `vortex.stats` wrote stored stats, and `logical_stats` is not checked yet.

use vortex_aggregates::all_non_nan::AllNonNan;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::nan_count::NanCount;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::mask::Mask;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::stats::Stat;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_expr::bound;
use vortex_expr::stats;
use vortex_expr::stats::stat_fn::StatFn;
use vortex_functions::dynamic::DynamicComparison;

/// Weakens a proof over masked fields so it can use their stored statistics.
///
/// Every true result still proves that a zone can be skipped. Callers must only invoke this on a
/// proof that sits in a monotone (`AND`/`OR`) position relative to the root pruning proof.
pub(super) fn weaken_pruning_proof(proof: BoundExpression) -> VortexResult<BoundExpression> {
    if let Some(op @ (BooleanOperator::And | BooleanOperator::Or)) =
        proof.as_opt::<Boolean>().copied()
    {
        let left = weaken_pruning_proof(proof.child(0).clone())?;
        let right = weaken_pruning_proof(proof.child(1).clone())?;
        let left_non_true = is_non_true_literal(&left);
        let right_non_true = is_non_true_literal(&right);
        return match op {
            BooleanOperator::And if left_non_true || right_non_true => {
                Ok(non_true_literal(proof.dtype()))
            }
            BooleanOperator::Or if left_non_true && right_non_true => {
                Ok(non_true_literal(proof.dtype()))
            }
            BooleanOperator::Or if left_non_true && right.dtype() == proof.dtype() => Ok(right),
            BooleanOperator::Or if right_non_true && left.dtype() == proof.dtype() => Ok(left),
            _ => proof.with_children([left, right]),
        };
    }

    if !proof.contains::<Mask>()? {
        return Ok(proof);
    }

    if let Some(physical) = unmask_proof_clause(&proof)? {
        return Ok(physical);
    }

    // Drop the whole clause. Putting a null placeholder inside `is_null(stat)` would turn
    // an unsupported statistic into a true proof.
    Ok(non_true_literal(proof.dtype()))
}

fn non_true_literal(dtype: &DType) -> BoundExpression {
    if dtype.is_nullable() {
        bound::lit(Scalar::null(dtype.clone()))
    } else {
        bound::lit(false)
    }
}

fn is_non_true_literal(expr: &BoundExpression) -> bool {
    expr.as_opt::<Literal>()
        .is_some_and(|value| value.as_bool().value() != Some(true))
}

fn unmask_proof_clause(proof: &BoundExpression) -> VortexResult<Option<BoundExpression>> {
    if let Some(input) = unmasked_stat_input(proof, |agg| agg.is::<AllNonNan>())? {
        return Ok(Some(stats::bound::all_non_nan(input)));
    }

    if let Some(dynamic) = proof.as_opt::<DynamicComparison>() {
        let left_bound = match dynamic.operator() {
            CompareOperator::Lt | CompareOperator::Lte => StatBound::Upper,
            CompareOperator::Gt | CompareOperator::Gte => StatBound::Lower,
            CompareOperator::Eq | CompareOperator::NotEq => return Ok(None),
        };
        let Some(left) = comparison_operand(proof.child(0), left_bound)? else {
            return Ok(None);
        };
        return Ok(Some(proof.clone().with_children([left])?));
    }

    let Some(options) = proof.as_opt::<Compare>() else {
        return Ok(None);
    };
    let (left, right) = (proof.child(0), proof.child(1));

    if options.operator() == CompareOperator::Eq {
        let (zero, count) = if left.is::<Literal>() {
            (left, right)
        } else {
            (right, left)
        };
        if zero.as_opt::<Literal>().and_then(Scalar::is_zero) != Some(true) {
            return Ok(None);
        }

        // A stored count of zero proves all visible values are non-NaN. A positive count
        // can come from hidden rows, so it gives no proof about the visible values.
        let input = unmasked_stat_input(count, |agg| agg.is::<NanCount>())?;
        return Ok(input.map(stats::bound::all_non_nan));
    }

    // For `<`, hidden values can raise the left upper bound or lower the right lower bound.
    // Both changes make the proof harder to satisfy.
    let (left_bound, right_bound) = match options.operator() {
        CompareOperator::Lt | CompareOperator::Lte => (StatBound::Upper, StatBound::Lower),
        CompareOperator::Gt | CompareOperator::Gte => (StatBound::Lower, StatBound::Upper),
        _ => return Ok(None),
    };

    // Only move bounds used directly by a comparison. A fallible function between a bound and
    // the comparison could fail on a stored value hidden by the parent.
    let Some(left) = comparison_operand(left, left_bound)? else {
        return Ok(None);
    };
    let Some(right) = comparison_operand(right, right_bound)? else {
        return Ok(None);
    };

    Ok(Some(proof.clone().with_children([left, right])?))
}

#[derive(Clone, Copy)]
enum StatBound {
    Lower,
    Upper,
}

impl StatBound {
    fn matches(self, aggregate: &AggregateFnRef) -> bool {
        let stat = Stat::from_aggregate_fn(aggregate);
        match self {
            Self::Lower => stat == Some(Stat::Min) || aggregate.is::<BoundedMin>(),
            Self::Upper => stat == Some(Stat::Max) || aggregate.is::<BoundedMax>(),
        }
    }
}

fn comparison_operand(
    expr: &BoundExpression,
    bound: StatBound,
) -> VortexResult<Option<BoundExpression>> {
    if !expr.contains::<Mask>()? {
        return Ok(Some(expr.clone()));
    }

    let Some(input) = unmasked_stat_input(expr, |agg| bound.matches(agg))? else {
        return Ok(None);
    };
    let unmasked = expr.clone().with_children([input])?;

    Ok((unmasked.dtype() == expr.dtype()).then_some(unmasked))
}

fn unmasked_stat_input(
    stat: &BoundExpression,
    allow: impl FnOnce(&AggregateFnRef) -> bool,
) -> VortexResult<Option<BoundExpression>> {
    let Some(opts) = stat.as_opt::<StatFn>() else {
        return Ok(None);
    };
    let mut input = stat.child(0);
    if !input.is::<Mask>() || !allow(opts.aggregate_fn()) {
        return Ok(None);
    }

    while input.is::<Mask>() {
        input = input.child(0);
    }

    Ok((!input.contains::<Mask>()?).then(|| input.clone()))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_aggregates::max::Max;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_error::VortexResult;
    use vortex_expr::Expression;
    use vortex_expr::and;
    use vortex_expr::cast;
    use vortex_expr::compare_with_mode;
    use vortex_expr::eq;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt_eq;
    use vortex_expr::mask;
    use vortex_expr::not;
    use vortex_expr::or;
    use vortex_expr::root;
    use vortex_expr::stats;
    use vortex_functions::expr::dynamic;
    use vortex_functions::expr::is_null;

    use super::weaken_pruning_proof;

    fn masked_input() -> Expression {
        mask(root(), is_not_null(root()))
    }

    fn max(input: Expression) -> Expression {
        stats::stat(input, Max.bind(NumericalAggregateOpts::skip_nans()))
    }

    fn compare_max(op: CompareOperator, input: Expression) -> Expression {
        compare_with_mode(op, CompareMode::TOTAL_ORDER, max(input), lit(5.0f64))
    }

    fn unknown() -> Expression {
        lit(Scalar::null(DType::Bool(Nullability::Nullable)))
    }

    #[rstest]
    #[case::widening_weakens_proof(
        compare_max(CompareOperator::Lte, masked_input()),
        compare_max(CompareOperator::Lte, root())
    )]
    #[case::widening_strengthens_proof(compare_max(CompareOperator::Gt, masked_input()), unknown())]
    #[case::negated_clause_dropped(
        not(compare_max(CompareOperator::Lte, masked_input())),
        unknown()
    )]
    #[case::zero_nan_count(
        eq(stats::nan_count(masked_input()), lit(0u64)),
        stats::all_non_nan(root())
    )]
    #[case::nonzero_nan_count(eq(stats::nan_count(masked_input()), lit(1u64)), unknown())]
    #[case::null_test(is_null(stats::null_count(masked_input())), lit(false))]
    #[case::fallible_bound(
        lt_eq(
            cast(
                max(masked_input()),
                DType::Primitive(PType::I8, Nullability::Nullable)
            ),
            lit(5i8),
        ),
        unknown()
    )]
    #[case::and_with_dropped_clause_collapses(
        and(
            stats::all_non_nan(masked_input()),
            compare_max(CompareOperator::Eq, masked_input())
        ),
        unknown()
    )]
    #[case::or_with_dropped_clause_keeps_live_branch(
        or(
            compare_max(CompareOperator::Eq, masked_input()),
            compare_max(CompareOperator::Lte, masked_input())
        ),
        compare_max(CompareOperator::Lte, root())
    )]
    fn uses_only_conservative_facts_from_stored_values(
        #[case] proof: Expression,
        #[case] expected: Expression,
    ) -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        assert_eq!(
            weaken_pruning_proof(proof.bind(&dtype)?)?,
            expected.bind(&dtype)?,
        );
        Ok(())
    }

    #[test]
    fn weakens_dynamic_comparison_bounds() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, Nullability::Nullable);
        let lte = dynamic(
            CompareOperator::Lte,
            || Some(ScalarValue::from(5.0f64)),
            dtype.clone(),
            false,
            max(masked_input()),
        )
        .bind(&dtype)?;
        let expected_lte = lte.clone().with_children([max(root()).bind(&dtype)?])?;
        assert_eq!(weaken_pruning_proof(lte)?, expected_lte);

        let gt = dynamic(
            CompareOperator::Gt,
            || Some(ScalarValue::from(5.0f64)),
            dtype.clone(),
            false,
            max(masked_input()),
        )
        .bind(&dtype)?;
        assert_eq!(weaken_pruning_proof(gt)?, unknown().bind(&dtype)?);
        Ok(())
    }
}
