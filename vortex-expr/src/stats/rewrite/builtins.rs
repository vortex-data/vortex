// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::all_nan::AllNan;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::min_max::scalar_is_nan;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::is_not_null::IsNotNull;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::bound::and;
use crate::bound::and_collect;
use crate::bound::cast;
use crate::bound::compare_with_mode;
use crate::bound::eq;
use crate::bound::lit;
use crate::bound::or_collect;
use crate::stats::derive::StatDerivation;
use crate::stats::derive::stat_expr;
use crate::stats::rewrite::StatsRewriteRule;
use crate::stats::rewrite::falsify;
use crate::stats::rewrite::helpers::*;
use crate::stats::rewrite::satisfy;
use crate::stats::session::StatsSession;

/// Register the stats rewrite rules for the scalar functions vortex-array is built on.
pub(crate) fn register_builtins(session: &StatsSession) {
    session.register_rewrite(CompareNanCountStatsRewrite);
    session.register_rewrite(CompareAllNonNanStatsRewrite);
    session.register_rewrite(BooleanNanCountStatsRewrite);
    session.register_rewrite(BooleanAllNonNanStatsRewrite);
    session.register_rewrite(LiteralStatsRewrite);
    session.register_rewrite(IsNotNullNullCountStatsRewrite);
    session.register_rewrite(IsNotNullAllNullStatsRewrite);
    session.register_rewrite(IsNotNullAllNonNullStatsRewrite);
    session.register_stat_derivation(LiteralStatDerivation);
    session.register_stat_derivation(CastStatDerivation);
}

#[derive(Debug)]
struct LiteralStatsRewrite;

impl StatsRewriteRule for LiteralStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Literal.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        _session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(literal_truth(expr).map(|value| lit(!value)))
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        _session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(literal_truth(expr).map(lit))
    }
}

/// A literal's statistics are its value. A statistic that is not meaningful for the literal, such
/// as `NaNCount` over a non-float value, is unknown rather than read from the literal.
#[derive(Debug)]
struct LiteralStatDerivation;

impl StatDerivation for LiteralStatDerivation {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Literal.id()
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        _session: &VortexSession,
    ) -> Option<BoundExpression> {
        let scalar = expr.as_::<Literal>();
        aggregate_fn.return_dtype(scalar.dtype())?;
        if aggregate_fn.is::<Min>() || aggregate_fn.is::<Max>() {
            if scalar_is_nan(scalar) {
                return None;
            }
            return Some(lit(scalar.clone()));
        }
        if aggregate_fn.is::<NullCount>() {
            return Some(lit(if scalar.is_null() { 1u64 } else { 0u64 }));
        }
        if aggregate_fn.is::<AllNull>() {
            return Some(lit(scalar.is_null()));
        }
        if aggregate_fn.is::<AllNonNull>() {
            return Some(lit(!scalar.is_null()));
        }
        let is_nan = scalar_is_nan(scalar);
        if aggregate_fn.is::<NanCount>() {
            return Some(lit(if is_nan { 1u64 } else { 0u64 }));
        }
        // Whether a null is NaN is unknown, so only a non-null value answers these.
        if scalar.is_null() {
            return None;
        }
        if aggregate_fn.is::<AllNan>() {
            return Some(lit(is_nan));
        }
        if aggregate_fn.is::<AllNonNan>() {
            return Some(lit(!is_nan));
        }
        None
    }
}

/// Derives the statistics of `cast(input)` from the statistics of `input`.
#[derive(Debug)]
struct CastStatDerivation;

impl StatDerivation for CastStatDerivation {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Cast.id()
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression> {
        let input = expr.child(0);
        if aggregate_fn.is::<Min>() || aggregate_fn.is::<Max>() {
            // Preserve nullability so missing or empty-zone stats stay null rather than failing a
            // cast to a non-nullable target dtype.
            return stat_expr(input, aggregate_fn, session)
                .map(|stat| cast(stat, expr.as_::<Cast>().as_nullable()));
        }
        // A cast keeps NaNs as NaNs and nulls as nulls. A cast to a non-nullable dtype fails on a
        // null input, so it does not change the null count either. A cast changes the sum's dtype
        // and the size of each value, so neither carries over from the input.
        if aggregate_fn.is::<NanCount>() || aggregate_fn.is::<NullCount>() {
            return stat_expr(input, aggregate_fn, session);
        }
        None
    }
}

/// Bool literal predicate value
fn literal_truth(expr: &BoundExpression) -> Option<bool> {
    expr.as_::<Literal>().as_bool_opt().and_then(|b| b.value())
}

#[derive(Debug)]
struct CompareNanCountStatsRewrite;

impl StatsRewriteRule for CompareNanCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Compare.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        compare_falsify::<NanCountProof>(expr, session)
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        compare_satisfy(expr, session)
    }
}

#[derive(Debug)]
struct CompareAllNonNanStatsRewrite;

impl StatsRewriteRule for CompareAllNonNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Compare.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        compare_falsify::<AllNonNanProof>(expr, session)
    }
}

#[derive(Debug)]
struct BooleanNanCountStatsRewrite;

impl StatsRewriteRule for BooleanNanCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Boolean.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        boolean_falsify::<NanCountProof>(expr, session)
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        boolean_satisfy(expr, session)
    }
}

#[derive(Debug)]
struct BooleanAllNonNanStatsRewrite;

impl StatsRewriteRule for BooleanAllNonNanStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        Boolean.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        boolean_falsify::<AllNonNanProof>(expr, session)
    }
}

fn compare_falsify<P: NonNanProof>(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let options = expr.as_::<Compare>();
    let lhs = expr.child(0);
    let rhs = expr.child(1);

    // The statistics are bounds in total order. Each other float order is a coarser order that
    // total order refines, so these bounds stay valid when the stat comparisons use the mode of
    // the predicate.
    let cmp = |operator, a, b| compare_with_mode(operator, options.compare_mode(), a, b);

    Ok(match options.operator() {
        CompareOperator::Eq => {
            let left = min(lhs, session)
                .zip(max(rhs, session))
                .map(|(a, b)| cmp(CompareOperator::Gt, a, b));
            let right = min(rhs, session)
                .zip(max(lhs, session))
                .map(|(a, b)| cmp(CompareOperator::Gt, a, b));
            or_collect(left.into_iter().chain(right))
                .map(|value_predicate| {
                    with_non_nan_guards::<P>([lhs, rhs], value_predicate, session)
                })
                .transpose()?
                .flatten()
        }
        CompareOperator::NotEq => min(lhs, session)
            .zip(max(rhs, session))
            .zip(max(lhs, session).zip(min(rhs, session)))
            .map(|((min_lhs, max_rhs), (max_lhs, min_rhs))| {
                with_non_nan_guards::<P>(
                    [lhs, rhs],
                    and(
                        cmp(CompareOperator::Eq, min_lhs, max_rhs),
                        cmp(CompareOperator::Eq, max_lhs, min_rhs),
                    ),
                    session,
                )
            })
            .transpose()?
            .flatten(),
        CompareOperator::Gt => max(lhs, session)
            .zip(min(rhs, session))
            .map(|(a, b)| {
                with_non_nan_guards::<P>([lhs, rhs], cmp(CompareOperator::Lte, a, b), session)
            })
            .transpose()?
            .flatten(),
        CompareOperator::Gte => max(lhs, session)
            .zip(min(rhs, session))
            .map(|(a, b)| {
                with_non_nan_guards::<P>([lhs, rhs], cmp(CompareOperator::Lt, a, b), session)
            })
            .transpose()?
            .flatten(),
        CompareOperator::Lt => min(lhs, session)
            .zip(max(rhs, session))
            .map(|(a, b)| {
                with_non_nan_guards::<P>([lhs, rhs], cmp(CompareOperator::Gte, a, b), session)
            })
            .transpose()?
            .flatten(),
        CompareOperator::Lte => min(lhs, session)
            .zip(max(rhs, session))
            .map(|(a, b)| {
                with_non_nan_guards::<P>([lhs, rhs], cmp(CompareOperator::Gt, a, b), session)
            })
            .transpose()?
            .flatten(),
    })
}

fn boolean_falsify<P: NonNanProof>(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let operator = expr.as_::<Boolean>();
    let lhs = expr.child(0);
    let rhs = expr.child(1);

    Ok(match operator {
        BooleanOperator::And => {
            if !P::EMIT_UNGUARDED_REWRITES {
                return Ok(None);
            }

            let lhs_falsifier = falsify(lhs, session)?;
            let rhs_falsifier = falsify(rhs, session)?;
            or_collect(lhs_falsifier.into_iter().chain(rhs_falsifier))
        }
        BooleanOperator::Or => {
            // Check before recursing: falsifying the children first would repeat the
            // whole recursive rewrite once per registered `Boolean` rule, which is
            // exponential in `Or`-nesting depth for chains like `a = 1 OR a = 2 OR ...`.
            if !P::EMIT_UNGUARDED_REWRITES {
                return Ok(None);
            }

            match (falsify(lhs, session)?, falsify(rhs, session)?) {
                (Some(lhs), Some(rhs)) => Some(and(lhs, rhs)),
                _ => None,
            }
        }
    })
}

/// Proves a comparison true for every row: the bounds of the operands order every pair of
/// values, and neither operand holds a null or a NaN, for which a comparison is not true.
fn compare_satisfy(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let options = expr.as_::<Compare>();
    let lhs = expr.child(0);
    let rhs = expr.child(1);

    // As in `compare_falsify`, the total-order bounds stay valid in the mode of the predicate.
    let cmp = |operator, a, b| compare_with_mode(operator, options.compare_mode(), a, b);

    let value_predicate = match options.operator() {
        CompareOperator::Gt => min(lhs, session)
            .zip(max(rhs, session))
            .map(|(a, b)| cmp(CompareOperator::Gt, a, b)),
        CompareOperator::Gte => min(lhs, session)
            .zip(max(rhs, session))
            .map(|(a, b)| cmp(CompareOperator::Gte, a, b)),
        CompareOperator::Lt => max(lhs, session)
            .zip(min(rhs, session))
            .map(|(a, b)| cmp(CompareOperator::Lt, a, b)),
        CompareOperator::Lte => max(lhs, session)
            .zip(min(rhs, session))
            .map(|(a, b)| cmp(CompareOperator::Lte, a, b)),
        CompareOperator::Eq | CompareOperator::NotEq => None,
    };
    let Some(value_predicate) = value_predicate else {
        return Ok(None);
    };
    let Some(null_checks) = [lhs, rhs]
        .into_iter()
        .map(|operand| null_count(operand, session).map(|count| eq(count, lit(0u64))))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let guarded = and_collect(null_checks.into_iter().chain([value_predicate]))
        .vortex_expect("at least one predicate");
    with_non_nan_guards::<NanCountProof>([lhs, rhs], guarded, session)
}

fn boolean_satisfy(
    expr: &BoundExpression,
    session: &VortexSession,
) -> VortexResult<Option<BoundExpression>> {
    let operator = expr.as_::<Boolean>();
    let lhs = expr.child(0);
    let rhs = expr.child(1);

    Ok(match operator {
        BooleanOperator::And => match (satisfy(lhs, session)?, satisfy(rhs, session)?) {
            (Some(lhs), Some(rhs)) => Some(and(lhs, rhs)),
            _ => None,
        },
        BooleanOperator::Or => or_collect(
            satisfy(lhs, session)?
                .into_iter()
                .chain(satisfy(rhs, session)?),
        ),
    })
}

#[derive(Debug)]
struct IsNotNullNullCountStatsRewrite;

impl StatsRewriteRule for IsNotNullNullCountStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNotNull.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(null_count(expr.child(0), session).map(|null_count| eq(null_count, row_count())))
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(null_count(expr.child(0), session).map(|null_count| eq(null_count, lit(0u64))))
    }
}

#[derive(Debug)]
struct IsNotNullAllNullStatsRewrite;

impl StatsRewriteRule for IsNotNullAllNullStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNotNull.id()
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(all_null(expr.child(0), session))
    }
}

#[derive(Debug)]
struct IsNotNullAllNonNullStatsRewrite;

impl StatsRewriteRule for IsNotNullAllNonNullStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        IsNotNull.id()
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(all_non_null(expr.child(0), session))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions as AggEmpty;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::extension::datetime::Date;
    use vortex_array::extension::datetime::TimeUnit;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::EmptyOptions;
    use vortex_array::scalar_fn::ScalarFnId;
    use vortex_array::scalar_fn::ScalarFnVTable;
    use vortex_array::scalar_fn::builtin::boolean::Boolean;
    use vortex_array::scalar_fn::builtin::compare::Compare;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_array::stats::Stat;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use crate::BoundExpression;
    use crate::Expression;
    use crate::ScalarFnExprExt;
    use crate::and;
    use crate::cast;
    use crate::col;
    use crate::compare_with_mode;
    use crate::eq;
    use crate::gt;
    use crate::gt_eq;
    use crate::is_not_null;
    use crate::lambda::row_count::RowCount;
    use crate::lit;
    use crate::lt;
    use crate::lt_eq;
    use crate::or;
    use crate::stats::derive::stat_expr;
    use crate::stats::expr::StatFn;
    use crate::stats::expr::StatOptions;
    use crate::stats::rewrite::BoundExpressionPruneExt;
    use crate::stats::rewrite::StatsRewriteRule;
    use crate::stats::rewrite::helpers::NanCheck;
    use crate::stats::rewrite::helpers::NanCountProof;
    use crate::stats::rewrite::helpers::NonNanProof;
    use crate::stats::session::StatsSessionExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);
    static F64_EXT_ID: CachedId = CachedId::new("test.f64_ext");
    static NESTED_EXT_ID: CachedId = CachedId::new("test.nested_f64_ext");

    fn f64_ext(n: Nullability) -> VortexResult<ExtDTypeRef> {
        ForeignExtDType::from_parts(*F64_EXT_ID, vec![], DType::Primitive(PType::F64, n))
    }

    fn nested_ext(n: Nullability) -> VortexResult<ExtDTypeRef> {
        ForeignExtDType::from_parts(*NESTED_EXT_ID, vec![], DType::Extension(f64_ext(n)?))
    }

    fn ext_f64(v: f64, n: Nullability) -> VortexResult<Scalar> {
        Scalar::try_extension_ref(f64_ext(n)?, Scalar::primitive(v, n))
    }

    fn nested_f64(v: f64, n: Nullability) -> VortexResult<Scalar> {
        Scalar::try_extension_ref(nested_ext(n)?, ext_f64(v, n)?)
    }

    fn stat(expr: Expression, s: Stat) -> Expression {
        StatFn.new_expr(
            StatOptions::new(s.aggregate_fn().expect("stat agg")),
            [expr],
        )
    }

    fn nested_struct_dtype() -> DType {
        DType::Struct(
            StructFields::from_iter([("x", DType::Primitive(PType::F32, Nullability::Nullable))]),
            NonNullable,
        )
    }

    fn test_scope() -> VortexResult<DType> {
        Ok(DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, NonNullable)),
                ("f", DType::Primitive(PType::F32, NonNullable)),
                ("e_f", DType::Extension(f64_ext(NonNullable)?)),
                ("e_nested", DType::Extension(nested_ext(NonNullable)?)),
                (
                    "e_d",
                    DType::Extension(Date::new(TimeUnit::Days, NonNullable).erased()),
                ),
                ("n", nested_struct_dtype()),
            ]),
            NonNullable,
        ))
    }

    fn falsify(expr: &Expression) -> VortexResult<Option<BoundExpression>> {
        expr.bind(&test_scope()?)?.falsify(&SESSION)
    }

    fn satisfy(expr: &Expression) -> VortexResult<Option<BoundExpression>> {
        expr.bind(&test_scope()?)?.satisfy(&SESSION)
    }

    fn bind_opt(expr: Option<Expression>) -> VortexResult<Option<BoundExpression>> {
        let scope = test_scope()?;
        expr.map(|e| e.bind(&scope)).transpose()
    }

    fn nan_guarded(expr: Expression, value_predicate: Expression) -> Expression {
        or(
            and(
                eq(stat(expr.clone(), Stat::NaNCount), lit(0u64)),
                value_predicate.clone(),
            ),
            and(crate::stats::all_non_nan(expr), value_predicate),
        )
    }

    #[derive(Debug)]
    struct VisitCounter(ScalarFnId, Arc<AtomicUsize>);

    impl StatsRewriteRule for VisitCounter {
        fn scalar_fn_id(&self) -> ScalarFnId {
            self.0
        }

        fn falsify(
            &self,
            _expr: &BoundExpression,
            _session: &VortexSession,
        ) -> VortexResult<Option<BoundExpression>> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        }
    }

    #[test]
    fn or_chain_falsify_visits_each_node_once() -> VortexResult<()> {
        let session = VortexSession::empty();
        let visits = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(VisitCounter(Compare.id(), Arc::clone(&visits)));
        session
            .stats()
            .register_rewrite(VisitCounter(Boolean.id(), Arc::clone(&visits)));

        let expr = (1..16).fold(eq(col("a"), lit(0)), |acc, i| or(acc, eq(col("a"), lit(i))));
        assert!(expr.bind(&test_scope()?)?.falsify(&session)?.is_some());
        assert_eq!(visits.load(Ordering::Relaxed), 31);
        Ok(())
    }

    /// Verifies structural invariants and covers every builtin rewrite and stat-derivation arm.
    #[test]
    fn rewrites_builtin_structural_invariants() -> VortexResult<()> {
        let mode = CompareMode::new(FloatOrder::Canonical);
        assert_eq!(
            falsify(&compare_with_mode(
                CompareOperator::Gt,
                mode,
                col("f"),
                lit(-0.0f32)
            ))?,
            bind_opt(Some(nan_guarded(
                col("f"),
                compare_with_mode(
                    CompareOperator::Lte,
                    mode,
                    stat(col("f"), Stat::Max),
                    lit(-0.0f32)
                ),
            )))?
        );

        for op in [
            CompareOperator::Eq,
            CompareOperator::NotEq,
            CompareOperator::Gt,
            CompareOperator::Gte,
            CompareOperator::Lt,
            CompareOperator::Lte,
        ] {
            let cmp_i = compare_with_mode(op, CompareMode::TOTAL_ORDER, col("a"), lit(10));
            assert!(falsify(&cmp_i)?.is_some());
            assert_eq!(
                satisfy(&cmp_i)?.is_some(),
                !matches!(op, CompareOperator::Eq | CompareOperator::NotEq)
            );
            assert!(
                falsify(&compare_with_mode(
                    op,
                    CompareMode::TOTAL_ORDER,
                    col("f"),
                    lit(1.0f32)
                ))?
                .is_some()
            );
        }
        let non_null_a = and(
            eq(stat(col("a"), Stat::NullCount), lit(0u64)),
            eq(lit(0u64), lit(0u64)),
        );
        assert_eq!(
            satisfy(&gt(col("a"), lit(10)))?,
            bind_opt(Some(and(
                non_null_a.clone(),
                gt(stat(col("a"), Stat::Min), lit(10)),
            )))?
        );
        assert_eq!(
            satisfy(&gt_eq(col("a"), lit(10)))?,
            bind_opt(Some(and(
                non_null_a.clone(),
                gt_eq(stat(col("a"), Stat::Min), lit(10)),
            )))?
        );
        assert_eq!(
            satisfy(&lt(col("a"), lit(10)))?,
            bind_opt(Some(and(
                non_null_a.clone(),
                lt(stat(col("a"), Stat::Max), lit(10)),
            )))?
        );
        assert_eq!(
            satisfy(&lt_eq(col("a"), lit(10)))?,
            bind_opt(Some(and(
                non_null_a,
                lt_eq(stat(col("a"), Stat::Max), lit(10)),
            )))?
        );
        assert!(satisfy(&gt(col("f"), lit(1.0f32)))?.is_some());

        assert_eq!(
            falsify(&and(gt(col("a"), lit(10)), lt(col("a"), lit(50))))?,
            bind_opt(Some(or(
                lt_eq(stat(col("a"), Stat::Max), lit(10)),
                gt_eq(stat(col("a"), Stat::Min), lit(50)),
            )))?
        );
        assert_eq!(
            falsify(&or(gt(col("a"), lit(10)), lt(col("a"), lit(50))))?,
            bind_opt(Some(and(
                lt_eq(stat(col("a"), Stat::Max), lit(10)),
                gt_eq(stat(col("a"), Stat::Min), lit(50)),
            )))?
        );
        assert!(falsify(&or(gt(col("a"), lit(10)), eq(col("a"), col("a"))))?.is_some());
        assert_eq!(
            falsify(&or(gt(col("a"), lit(10)), eq(col("n"), col("n"))))?,
            None
        );
        assert!(satisfy(&and(gt(col("a"), lit(10)), lt(col("a"), lit(50))))?.is_some());
        assert_eq!(
            satisfy(&and(gt(col("a"), lit(10)), eq(col("a"), lit(20))))?,
            None
        );
        assert!(satisfy(&or(gt(col("a"), lit(10)), eq(col("a"), lit(20))))?.is_some());
        assert_eq!(falsify(&lit(true))?, bind_opt(Some(lit(false)))?);
        assert_eq!(satisfy(&lit(true))?, bind_opt(Some(lit(true)))?);

        assert_eq!(
            falsify(&is_not_null(col("a")))?,
            bind_opt(Some(or(
                eq(
                    stat(col("a"), Stat::NullCount),
                    RowCount.new_expr(EmptyOptions, [])
                ),
                crate::stats::all_null(col("a")),
            )))?
        );
        assert_eq!(
            satisfy(&is_not_null(col("a")))?,
            bind_opt(Some(or(
                eq(stat(col("a"), Stat::NullCount), lit(0u64)),
                crate::stats::all_non_null(col("a")),
            )))?
        );

        let i64_dt = DType::Primitive(PType::I64, NonNullable);
        assert_eq!(
            falsify(&eq(cast(col("a"), i64_dt.clone()), lit(42i64)))?,
            bind_opt(Some(or(
                gt(
                    cast(stat(col("a"), Stat::Min), i64_dt.as_nullable()),
                    lit(42i64)
                ),
                gt(
                    lit(42i64),
                    cast(stat(col("a"), Stat::Max), i64_dt.as_nullable())
                ),
            )))?
        );
        assert!(satisfy(&gt(cast(col("a"), i64_dt), lit(10i64)))?.is_some());

        assert_literal_stat_derivations()
    }

    fn assert_literal_stat_derivations() -> VortexResult<()> {
        let scope = test_scope()?;
        let aggs = [
            fns::min::Min.bind(NumericalAggregateOpts::skip_nans()),
            fns::max::Max.bind(NumericalAggregateOpts::skip_nans()),
            fns::null_count::NullCount.bind(AggEmpty),
            fns::all_null::AllNull.bind(AggEmpty),
            fns::all_non_null::AllNonNull.bind(AggEmpty),
            fns::nan_count::NanCount.bind(AggEmpty),
            fns::all_nan::AllNan.bind(AggEmpty),
            fns::all_non_nan::AllNonNan.bind(AggEmpty),
        ];
        let struct_s = Scalar::struct_(
            nested_struct_dtype(),
            vec![Scalar::primitive(1.0f32, Nullability::Nullable)],
        );
        let cases: [(Scalar, bool, Option<u64>, Option<bool>); 8] = [
            (Scalar::from(1.0f32), true, Some(0), Some(false)),
            (Scalar::from(f32::NAN), false, Some(1), Some(true)),
            (
                Scalar::null(DType::Primitive(PType::F32, Nullability::Nullable)),
                true,
                Some(0),
                None,
            ),
            (Scalar::from(42i32), true, None, None),
            (ext_f64(f64::NAN, NonNullable)?, false, None, None),
            (nested_f64(f64::NAN, NonNullable)?, false, None, None),
            (nested_f64(1.0, NonNullable)?, true, None, None),
            (struct_s, false, None, None),
        ];
        for (scalar, expect_mm, expect_nc, expect_all_nan) in cases {
            let is_null = scalar.is_null();
            let bound = lit(scalar).bind(&scope)?;
            let mm = expect_mm.then(|| bound.clone());
            let expected = [
                mm.clone(),
                mm,
                Some(lit(u64::from(is_null)).bind(&scope)?),
                Some(lit(is_null).bind(&scope)?),
                Some(lit(!is_null).bind(&scope)?),
                expect_nc.map(|n| lit(n).bind(&scope)).transpose()?,
                expect_all_nan.map(|b| lit(b).bind(&scope)).transpose()?,
                expect_all_nan.map(|b| lit(!b).bind(&scope)).transpose()?,
            ];
            for (agg, exp) in aggs.iter().zip(expected) {
                assert_eq!(stat_expr(&bound, agg, &SESSION), exp);
            }
        }
        Ok(())
    }

    #[test]
    fn nan_guard_tracks_cast_and_extension_source_dtype() -> VortexResult<()> {
        let scope = test_scope()?;
        let i32_dt = DType::Primitive(PType::I32, NonNullable);
        let i64_dt = DType::Primitive(PType::I64, NonNullable);
        let chained = gt(
            cast(cast(col("f"), i32_dt.clone()), i64_dt.clone()),
            lit(5i64),
        );
        assert_eq!(
            falsify(&chained)?,
            bind_opt(Some(nan_guarded(
                col("f"),
                lt_eq(
                    cast(
                        cast(stat(col("f"), Stat::Max), i32_dt.as_nullable()),
                        i64_dt.as_nullable()
                    ),
                    lit(5i64),
                ),
            )))?
        );

        // Float-backed and nested float-backed extension columns lack NaNCount/AllNonNan stats.
        let ext_2 = ext_f64(2.0, NonNullable)?;
        assert_eq!(falsify(&gt(col("e_f"), lit(ext_2)))?, None);
        assert_eq!(
            satisfy(&gt(col("e_f"), lit(ext_f64(0.0, NonNullable)?)))?,
            None
        );
        assert_eq!(
            falsify(&gt(
                cast(
                    col("e_f"),
                    DType::Extension(f64_ext(Nullability::Nullable)?)
                ),
                lit(ext_f64(2.0, Nullability::Nullable)?),
            ))?,
            None
        );
        let nested_2 = nested_f64(2.0, NonNullable)?;
        assert_eq!(falsify(&gt(col("e_nested"), lit(nested_2.clone())))?, None);
        assert_eq!(satisfy(&gt(col("e_nested"), lit(nested_2)))?, None);

        // NaN literals decline Min/Max cleanly and guard with `false` in `non_nan_check`.
        let nested_nan = nested_f64(f64::NAN, NonNullable)?;
        assert_eq!(
            falsify(&gt(
                lit(nested_f64(1.0, NonNullable)?),
                lit(nested_nan.clone())
            ))?,
            None
        );
        for nan_lit in [lit(f32::NAN), lit(nested_nan)] {
            assert!(matches!(
                NanCountProof::check(&nan_lit.bind(&scope)?, &SESSION)?,
                NanCheck::Check(c) if c == lit(false).bind(&scope)?
            ));
        }

        // Integer-backed extensions (Date) cannot hold NaNs and still rewrite unguarded.
        let date_lit = Scalar::try_extension_ref(
            Date::new(TimeUnit::Days, NonNullable).erased(),
            Scalar::from(10i32),
        )?;
        assert_eq!(
            falsify(&gt(col("e_d"), lit(date_lit.clone())))?,
            bind_opt(Some(lt_eq(stat(col("e_d"), Stat::Max), lit(date_lit))))?
        );
        Ok(())
    }

    #[test]
    fn skips_falsifier_when_min_max_unsupported_for_dtype() -> VortexResult<()> {
        let struct_scalar = Scalar::struct_(
            nested_struct_dtype(),
            vec![Scalar::primitive(1.0f32, Nullability::Nullable)],
        );
        assert_eq!(falsify(&lt_eq(col("n"), lit(struct_scalar.clone())))?, None);
        assert_eq!(falsify(&eq(col("n"), lit(struct_scalar)))?, None);
        Ok(())
    }
}
