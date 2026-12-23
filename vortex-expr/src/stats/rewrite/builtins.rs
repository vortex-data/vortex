// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::all_nan::AllNan;
use vortex_aggregates::all_non_nan::AllNonNan;
use vortex_aggregates::all_non_null::AllNonNull;
use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::cast_is_infallible_for_values;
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

/// Returns whether casting from `from` to `to` cannot fail on any input value (including nulls)
/// and preserves order, so stats of `cast(x)` can be derived from stats of `x`.
fn is_infallible_stat_cast(from: &DType, to: &DType) -> bool {
    // Casting a nullable column to non-nullable can fail on null inputs.
    if from.is_nullable() && !to.is_nullable() {
        return false;
    }
    // Every value conversion accepted by `cast_is_infallible_for_values` is also order-preserving.
    cast_is_infallible_for_values(from, to)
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
        let scalar_fn = expr.as_scalar()?;
        let input = expr.child(0);
        let target = expr.as_::<Cast>();
        if !is_infallible_stat_cast(input.dtype(), target) {
            return None;
        }
        let kernels = session.kernels();
        if !kernels.supports(scalar_fn, std::slice::from_ref(input.dtype())) {
            return None;
        }
        if aggregate_fn.is::<Min>() || aggregate_fn.is::<Max>() {
            // Preserve nullability so missing or empty-zone stats stay null rather than failing a
            // cast to a non-nullable target dtype.
            let stat = stat_expr(input, aggregate_fn, session)?;
            let target_nullable = target.as_nullable();
            let stat_cast = Cast.bind(target_nullable.clone());
            if !kernels.supports(&stat_cast, std::slice::from_ref(stat.dtype())) {
                return None;
            }
            return Some(cast(stat, target_nullable));
        }
        // An infallible cast keeps NaNs as NaNs and nulls as nulls. It changes the sum's dtype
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
        CompareOperator::Eq => min(lhs, session)
            .zip(max(rhs, session))
            .zip(max(lhs, session).zip(min(rhs, session)))
            .map(|((min_lhs, max_rhs), (max_lhs, min_rhs))| {
                and(
                    cmp(CompareOperator::Eq, min_lhs, max_rhs),
                    cmp(CompareOperator::Eq, max_lhs, min_rhs),
                )
            }),
        CompareOperator::NotEq => {
            let left = min(lhs, session)
                .zip(max(rhs, session))
                .map(|(a, b)| cmp(CompareOperator::Gt, a, b));
            let right = min(rhs, session)
                .zip(max(lhs, session))
                .map(|(a, b)| cmp(CompareOperator::Gt, a, b));
            or_collect(left.into_iter().chain(right))
        }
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

    use rstest::rstest;
    use vortex_aggregates as fns;
    use vortex_aggregates::stat_aggregate_fn;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions as AggEmpty;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::dtype::extension::ExtDTypeRef;
    use vortex_array::dtype::extension::ForeignExtDType;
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
    use vortex_array::test_harness::ordered_extension_dtype;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::Max;
    use super::Min;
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

    fn f64_ext(n: Nullability) -> ExtDTypeRef {
        ordered_extension_dtype(DType::Primitive(PType::F64, n))
    }

    fn nested_ext(n: Nullability) -> ExtDTypeRef {
        ordered_extension_dtype(DType::Extension(f64_ext(n)))
    }

    fn i32_ext(n: Nullability) -> ExtDTypeRef {
        ordered_extension_dtype(DType::Primitive(PType::I32, n))
    }

    fn ext_f64(v: f64, n: Nullability) -> Scalar {
        Scalar::try_extension_ref(f64_ext(n), Scalar::primitive(v, n))
            .vortex_expect("valid f64 ext scalar")
    }

    fn nested_f64(v: f64, n: Nullability) -> Scalar {
        Scalar::try_extension_ref(nested_ext(n), ext_f64(v, n))
            .vortex_expect("valid nested f64 ext scalar")
    }

    fn struct_scalar() -> Scalar {
        Scalar::struct_(
            nested_struct_dtype(),
            vec![Scalar::primitive(1.0f32, Nullability::Nullable)],
        )
    }

    fn stat(expr: Expression, s: Stat) -> Expression {
        StatFn.new_expr(
            StatOptions::new(stat_aggregate_fn(s).expect("stat agg")),
            [expr],
        )
    }

    fn nested_struct_dtype() -> DType {
        DType::Struct(
            StructFields::from_iter([("x", DType::Primitive(PType::F32, Nullability::Nullable))]),
            NonNullable,
        )
    }

    fn test_scope() -> DType {
        DType::Struct(
            StructFields::from_iter([
                ("a", DType::Primitive(PType::I32, NonNullable)),
                ("b", DType::Primitive(PType::I32, NonNullable)),
                ("f", DType::Primitive(PType::F32, NonNullable)),
                ("d", DType::Decimal(DecimalDType::new(10, 2), NonNullable)),
                ("e_f", DType::Extension(f64_ext(NonNullable))),
                ("e_nested", DType::Extension(nested_ext(NonNullable))),
                ("e_d", DType::Extension(i32_ext(NonNullable))),
                ("n", nested_struct_dtype()),
                ("v", DType::Variant(NonNullable)),
                ("v_nullable", DType::Variant(Nullability::Nullable)),
            ]),
            NonNullable,
        )
    }

    fn falsify(expr: &Expression) -> VortexResult<Option<BoundExpression>> {
        expr.bind(&test_scope())?.falsify(&SESSION)
    }

    fn satisfy(expr: &Expression) -> VortexResult<Option<BoundExpression>> {
        expr.bind(&test_scope())?.satisfy(&SESSION)
    }

    fn bind_opt(expr: Option<Expression>) -> VortexResult<Option<BoundExpression>> {
        let scope = test_scope();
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

    /// Counts how many times the stats rewrite visits a node of one scalar function.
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
        assert!(expr.bind(&test_scope())?.falsify(&session)?.is_some());

        // One visit per `Compare` or `Boolean` node: 16 comparisons plus 15 `or`s.
        assert_eq!(visits.load(Ordering::Relaxed), 31);
        Ok(())
    }

    fn cmp_satisfier(
        lhs_nulls: Expression,
        rhs_nulls: Expression,
        value_predicate: Expression,
    ) -> Expression {
        and(
            and(eq(lhs_nulls, lit(0u64)), eq(rhs_nulls, lit(0u64))),
            value_predicate,
        )
    }

    #[rstest]
    #[case::gt(
        CompareOperator::Gt,
        lt_eq(stat(col("a"), Stat::Max), lit(10)),
        Some(gt(stat(col("a"), Stat::Min), lit(10)))
    )]
    #[case::gte(
        CompareOperator::Gte,
        lt(stat(col("a"), Stat::Max), lit(10)),
        Some(gt_eq(stat(col("a"), Stat::Min), lit(10)))
    )]
    #[case::lt(
        CompareOperator::Lt,
        gt_eq(stat(col("a"), Stat::Min), lit(10)),
        Some(lt(stat(col("a"), Stat::Max), lit(10)))
    )]
    #[case::lte(
        CompareOperator::Lte,
        gt(stat(col("a"), Stat::Min), lit(10)),
        Some(lt_eq(stat(col("a"), Stat::Max), lit(10)))
    )]
    #[case::eq(
        CompareOperator::Eq,
        or(
            gt(stat(col("a"), Stat::Min), lit(10)),
            gt(lit(10), stat(col("a"), Stat::Max)),
        ),
        Some(and(
            eq(stat(col("a"), Stat::Min), lit(10)),
            eq(stat(col("a"), Stat::Max), lit(10)),
        ))
    )]
    #[case::not_eq(
        CompareOperator::NotEq,
        and(
            eq(stat(col("a"), Stat::Min), lit(10)),
            eq(stat(col("a"), Stat::Max), lit(10)),
        ),
        Some(or(
            gt(stat(col("a"), Stat::Min), lit(10)),
            gt(lit(10), stat(col("a"), Stat::Max)),
        ))
    )]
    fn test_rewrites_comparison_falsifier_and_satisfier(
        #[case] op: CompareOperator,
        #[case] expected_falsify: Expression,
        #[case] expected_sat_value: Option<Expression>,
    ) -> VortexResult<()> {
        let cmp_i = compare_with_mode(op, CompareMode::TOTAL_ORDER, col("a"), lit(10));
        assert_eq!(falsify(&cmp_i)?, bind_opt(Some(expected_falsify))?);
        assert!(
            falsify(&compare_with_mode(
                op,
                CompareMode::TOTAL_ORDER,
                col("f"),
                lit(1.0f32),
            ))?
            .is_some()
        );
        let expected_sat = expected_sat_value.map(|value_pred| {
            cmp_satisfier(stat(col("a"), Stat::NullCount), lit(0u64), value_pred)
        });
        assert_eq!(satisfy(&cmp_i)?, bind_opt(expected_sat)?);
        Ok(())
    }

    /// The stat comparison uses the mode of the predicate. When signed zeros are equal,
    /// `f > -0.0` is `f > 0`, so `max = +0.0` falsifies it, but in total order it does not:
    /// `+0.0 <= -0.0` is false there. Total-order bounds are also valid bounds in the coarser
    /// order of the predicate.
    #[test]
    fn test_comparison_falsifier_keeps_compare_mode() -> VortexResult<()> {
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
        assert_eq!(
            satisfy(&gt(col("f"), lit(1.0f32)))?,
            bind_opt(Some(and(
                eq(stat(col("f"), Stat::NaNCount), lit(0u64)),
                cmp_satisfier(
                    stat(col("f"), Stat::NullCount),
                    lit(0u64),
                    gt(stat(col("f"), Stat::Min), lit(1.0f32)),
                ),
            )))?
        );
        // `Eq` and `NotEq` satisfiers preserve the predicate's CompareMode and require NaN guards.
        assert_eq!(
            satisfy(&compare_with_mode(
                CompareOperator::Eq,
                mode,
                col("f"),
                lit(-0.0f32),
            ))?,
            bind_opt(Some(and(
                eq(stat(col("f"), Stat::NaNCount), lit(0u64)),
                cmp_satisfier(
                    stat(col("f"), Stat::NullCount),
                    lit(0u64),
                    and(
                        compare_with_mode(
                            CompareOperator::Eq,
                            mode,
                            stat(col("f"), Stat::Min),
                            lit(-0.0f32),
                        ),
                        compare_with_mode(
                            CompareOperator::Eq,
                            mode,
                            stat(col("f"), Stat::Max),
                            lit(-0.0f32),
                        ),
                    ),
                ),
            )))?
        );
        assert_eq!(
            satisfy(&compare_with_mode(
                CompareOperator::NotEq,
                mode,
                col("f"),
                lit(-0.0f32),
            ))?,
            bind_opt(Some(and(
                eq(stat(col("f"), Stat::NaNCount), lit(0u64)),
                cmp_satisfier(
                    stat(col("f"), Stat::NullCount),
                    lit(0u64),
                    or(
                        compare_with_mode(
                            CompareOperator::Gt,
                            mode,
                            stat(col("f"), Stat::Min),
                            lit(-0.0f32),
                        ),
                        compare_with_mode(
                            CompareOperator::Gt,
                            mode,
                            lit(-0.0f32),
                            stat(col("f"), Stat::Max),
                        ),
                    ),
                ),
            )))?
        );
        Ok(())
    }

    #[test]
    fn test_rewrites_boolean_and_literal_shapes() -> VortexResult<()> {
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
        assert_eq!(
            falsify(&or(gt(col("a"), lit(10)), eq(col("a"), col("b"))))?,
            bind_opt(Some(and(
                lt_eq(stat(col("a"), Stat::Max), lit(10)),
                or(
                    gt(stat(col("a"), Stat::Min), stat(col("b"), Stat::Max)),
                    gt(stat(col("b"), Stat::Min), stat(col("a"), Stat::Max)),
                ),
            )))?
        );
        assert_eq!(
            falsify(&or(gt(col("a"), lit(10)), eq(col("n"), col("n"))))?,
            None
        );

        let sat_gt10 = cmp_satisfier(
            stat(col("a"), Stat::NullCount),
            lit(0u64),
            gt(stat(col("a"), Stat::Min), lit(10)),
        );
        let sat_lt50 = cmp_satisfier(
            stat(col("a"), Stat::NullCount),
            lit(0u64),
            lt(stat(col("a"), Stat::Max), lit(50)),
        );
        let sat_eq20 = cmp_satisfier(
            stat(col("a"), Stat::NullCount),
            lit(0u64),
            and(
                eq(stat(col("a"), Stat::Min), lit(20)),
                eq(stat(col("a"), Stat::Max), lit(20)),
            ),
        );

        assert_eq!(
            satisfy(&and(gt(col("a"), lit(10)), lt(col("a"), lit(50))))?,
            bind_opt(Some(and(sat_gt10.clone(), sat_lt50)))?
        );
        assert_eq!(
            satisfy(&and(gt(col("a"), lit(10)), eq(col("a"), lit(20))))?,
            bind_opt(Some(and(sat_gt10.clone(), sat_eq20.clone())))?
        );
        // A conjunction is proven only when both sides are; a disjunction keeps the provable side.
        assert_eq!(
            satisfy(&and(gt(col("a"), lit(10)), eq(col("n"), col("n"))))?,
            None
        );
        assert_eq!(
            satisfy(&or(gt(col("a"), lit(10)), eq(col("a"), lit(20))))?,
            bind_opt(Some(or(sat_gt10.clone(), sat_eq20)))?
        );
        assert_eq!(
            satisfy(&or(gt(col("a"), lit(10)), eq(col("n"), col("n"))))?,
            bind_opt(Some(sat_gt10))?
        );

        assert_eq!(falsify(&lit(true))?, bind_opt(Some(lit(false)))?);
        assert_eq!(satisfy(&lit(true))?, bind_opt(Some(lit(true)))?);

        Ok(())
    }

    #[test]
    fn test_rewrites_is_not_null_shapes() -> VortexResult<()> {
        let pred = is_not_null(col("a"));

        assert_eq!(
            falsify(&pred)?,
            bind_opt(Some(or(
                eq(
                    stat(col("a"), Stat::NullCount),
                    RowCount.new_expr(EmptyOptions, [])
                ),
                crate::stats::all_null(col("a")),
            )))?
        );
        assert_eq!(
            satisfy(&pred)?,
            bind_opt(Some(or(
                eq(stat(col("a"), Stat::NullCount), lit(0u64)),
                crate::stats::all_non_null(col("a")),
            )))?
        );

        Ok(())
    }

    #[test]
    fn test_rewrites_cast_shapes() -> VortexResult<()> {
        let i64_dt = DType::Primitive(PType::I64, NonNullable);
        let cast_a = cast(col("a"), i64_dt.clone());

        assert_eq!(
            falsify(&eq(cast_a.clone(), lit(42i64)))?,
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
        assert_eq!(
            satisfy(&gt(cast_a, lit(10i64)))?,
            bind_opt(Some(cmp_satisfier(
                stat(col("a"), Stat::NullCount),
                lit(0u64),
                gt(
                    cast(stat(col("a"), Stat::Min), i64_dt.as_nullable()),
                    lit(10i64)
                ),
            )))?
        );

        Ok(())
    }

    #[test]
    fn pruning_skips_bounds_for_unordered_extension_columns() -> VortexResult<()> {
        static ID: CachedId = CachedId::new("test.opaque");
        let storage = DType::Utf8(NonNullable);
        let ext = ForeignExtDType::from_parts(*ID, vec![], storage)?;
        let column = BoundExpression::new_root(DType::Extension(ext));

        assert!(super::min(&column, &SESSION).is_none());
        assert!(super::max(&column, &SESSION).is_none());
        assert!(super::null_count(&column, &SESSION).is_some());
        Ok(())
    }

    #[test]
    fn pruning_skips_unclaimed_literal_bounds() {
        let literal = crate::bound::lit(Scalar::null(DType::Variant(Nullability::Nullable)));

        assert!(super::min(&literal, &SESSION).is_none());
        assert!(super::max(&literal, &SESSION).is_none());
        assert!(super::null_count(&literal, &SESSION).is_some());
    }

    #[rstest]
    #[case::f32_finite(Scalar::from(1.0f32), true, Some(0), Some(false))]
    #[case::f32_nan(Scalar::from(f32::NAN), false, Some(1), Some(true))]
    #[case::f32_null(
        Scalar::null(DType::Primitive(PType::F32, Nullability::Nullable)),
        true,
        Some(0),
        None
    )]
    #[case::i32(Scalar::from(42i32), true, None, None)]
    #[case::ext_f64_nan(ext_f64(f64::NAN, NonNullable), false, None, None)]
    #[case::nested_ext_f64_nan(nested_f64(f64::NAN, NonNullable), false, None, None)]
    #[case::nested_ext_f64_finite(nested_f64(1.0, NonNullable), true, None, None)]
    #[case::struct_scalar(struct_scalar(), false, None, None)]
    fn test_derives_literal_stats(
        #[case] scalar: Scalar,
        #[case] expect_min_max: bool,
        #[case] expect_nan_count: Option<u64>,
        #[case] expect_all_nan: Option<bool>,
    ) -> VortexResult<()> {
        let scope = test_scope();
        let is_null = scalar.is_null();
        let bound = lit(scalar).bind(&scope)?;
        let expected_mm = expect_min_max.then(|| bound.clone());

        assert_eq!(
            stat_expr(
                &bound,
                &Min.bind(NumericalAggregateOpts::skip_nans()),
                &SESSION
            ),
            expected_mm
        );
        assert_eq!(
            stat_expr(
                &bound,
                &Max.bind(NumericalAggregateOpts::skip_nans()),
                &SESSION
            ),
            expected_mm
        );
        assert_eq!(
            stat_expr(&bound, &fns::null_count::NullCount.bind(AggEmpty), &SESSION),
            Some(lit(u64::from(is_null)).bind(&scope)?)
        );
        assert_eq!(
            stat_expr(&bound, &fns::all_null::AllNull.bind(AggEmpty), &SESSION),
            Some(lit(is_null).bind(&scope)?)
        );
        assert_eq!(
            stat_expr(
                &bound,
                &fns::all_non_null::AllNonNull.bind(AggEmpty),
                &SESSION
            ),
            Some(lit(!is_null).bind(&scope)?)
        );
        assert_eq!(
            stat_expr(&bound, &fns::nan_count::NanCount.bind(AggEmpty), &SESSION),
            expect_nan_count.map(|n| lit(n).bind(&scope)).transpose()?
        );
        assert_eq!(
            stat_expr(&bound, &fns::all_nan::AllNan.bind(AggEmpty), &SESSION),
            expect_all_nan.map(|b| lit(b).bind(&scope)).transpose()?
        );
        assert_eq!(
            stat_expr(
                &bound,
                &fns::all_non_nan::AllNonNan.bind(AggEmpty),
                &SESSION
            ),
            expect_all_nan.map(|b| lit(!b).bind(&scope)).transpose()?
        );
        Ok(())
    }

    #[rstest]
    #[case::f32_nan(lit(f32::NAN))]
    #[case::nested_ext_nan(lit(nested_f64(f64::NAN, NonNullable)))]
    fn test_nan_literal_produces_false_nan_check(#[case] nan_lit: Expression) -> VortexResult<()> {
        let scope = test_scope();
        assert!(matches!(
            NanCountProof::check(&nan_lit.bind(&scope)?, &SESSION)?,
            NanCheck::Check(c) if c == lit(false).bind(&scope)?
        ));
        Ok(())
    }

    #[test]
    fn test_nan_guard_tracks_cast_and_extension_source_dtype() -> VortexResult<()> {
        let f64_dtype = DType::Primitive(PType::F64, NonNullable);
        let nullable_f64 = DType::Primitive(PType::F64, Nullability::Nullable);
        // Widening and chained infallible float casts keep the NaN guard on the float source column.
        let chained = gt(
            cast(cast(col("f"), f64_dtype.clone()), nullable_f64.clone()),
            lit(Scalar::primitive(5.0f64, Nullability::Nullable)),
        );
        assert_eq!(
            falsify(&chained)?,
            bind_opt(Some(nan_guarded(
                col("f"),
                lt_eq(
                    cast(
                        cast(stat(col("f"), Stat::Max), f64_dtype.as_nullable()),
                        nullable_f64,
                    ),
                    lit(Scalar::primitive(5.0f64, Nullability::Nullable)),
                ),
            )))?
        );

        // Float-backed and nested float-backed extension columns lack NaNCount/AllNonNan stats.
        let ext_2 = ext_f64(2.0, NonNullable);
        assert_eq!(falsify(&gt(col("e_f"), lit(ext_2)))?, None);
        assert_eq!(
            satisfy(&gt(col("e_f"), lit(ext_f64(0.0, NonNullable))))?,
            None
        );
        assert_eq!(
            falsify(&gt(
                cast(col("e_f"), DType::Extension(f64_ext(Nullability::Nullable))),
                lit(ext_f64(2.0, Nullability::Nullable)),
            ))?,
            None
        );
        let nested_2 = nested_f64(2.0, NonNullable);
        assert_eq!(falsify(&gt(col("e_nested"), lit(nested_2.clone())))?, None);
        assert_eq!(satisfy(&gt(col("e_nested"), lit(nested_2)))?, None);

        // NaN literals decline Min/Max cleanly.
        assert_eq!(
            falsify(&gt(
                lit(nested_f64(1.0, NonNullable)),
                lit(nested_f64(f64::NAN, NonNullable))
            ))?,
            None
        );

        // Integer-backed extensions cannot hold NaNs and still rewrite unguarded.
        let int_ext_lit = Scalar::try_extension_ref(i32_ext(NonNullable), Scalar::from(10i32))?;
        assert_eq!(
            falsify(&gt(col("e_d"), lit(int_ext_lit.clone())))?,
            bind_opt(Some(lt_eq(stat(col("e_d"), Stat::Max), lit(int_ext_lit))))?
        );
        // Casting an integer to float has a float target dtype, but its source cannot contain NaN.
        let int_expr = gt(cast(col("a"), f64_dtype.clone()), lit(5.0f64));
        assert_eq!(
            falsify(&int_expr)?,
            bind_opt(Some(lt_eq(
                cast(stat(col("a"), Stat::Max), f64_dtype.as_nullable()),
                lit(5.0f64),
            )))?
        );
        Ok(())
    }

    #[test]
    fn skips_falsifier_when_min_max_unsupported_for_dtype() -> VortexResult<()> {
        let s = struct_scalar();
        assert_eq!(falsify(&lt_eq(col("n"), lit(s.clone())))?, None);
        assert_eq!(falsify(&eq(col("n"), lit(s)))?, None);
        Ok(())
    }

    #[test]
    fn forwards_min_max_through_decimal_to_f64_cast() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F64, NonNullable);
        let expr = gt(cast(col("d"), dtype.clone()), lit(5.0f64));

        assert_eq!(
            falsify(&expr)?,
            bind_opt(Some(lt_eq(
                cast(stat(col("d"), Stat::Max), dtype.as_nullable()),
                lit(5.0f64),
            )))?
        );
        Ok(())
    }

    #[test]
    fn forwards_null_count_through_outer_nullability_widening() -> VortexResult<()> {
        let variant_pred = is_not_null(cast(col("v"), DType::Variant(Nullability::Nullable)));
        let variant_nulls = stat(col("v"), Stat::NullCount);
        assert_eq!(
            falsify(&variant_pred)?,
            bind_opt(Some(eq(
                variant_nulls.clone(),
                RowCount.new_expr(EmptyOptions, []),
            )))?
        );
        assert_eq!(
            satisfy(&variant_pred)?,
            bind_opt(Some(eq(variant_nulls, lit(0u64))))?
        );

        let union_variants = UnionVariants::new(
            ["i"].into(),
            vec![DType::Primitive(PType::I32, NonNullable)],
        )?;
        let union_scope = DType::Struct(
            StructFields::from_iter([("u", DType::Union(union_variants.clone(), NonNullable))]),
            NonNullable,
        );
        let union_pred = is_not_null(cast(
            col("u"),
            DType::Union(union_variants, Nullability::Nullable),
        ))
        .bind(&union_scope)?;
        assert_eq!(
            union_pred.falsify(&SESSION)?,
            Some(
                eq(
                    stat(col("u"), Stat::NullCount),
                    RowCount.new_expr(EmptyOptions, []),
                )
                .bind(&union_scope)?
            )
        );
        assert_eq!(
            union_pred.satisfy(&SESSION)?,
            Some(eq(stat(col("u"), Stat::NullCount), lit(0u64)).bind(&union_scope)?)
        );
        Ok(())
    }

    #[test]
    fn skips_stats_through_fallible_cast() -> VortexResult<()> {
        // Narrowing integer, signed-to-unsigned, float-to-int, and nullable-to-non-nullable casts
        // can fail on unread zones or selected rows.
        let i16_dtype = DType::Primitive(PType::I16, NonNullable);
        assert_eq!(
            falsify(&eq(cast(col("a"), i16_dtype.clone()), lit(5i16)))?,
            None
        );
        assert_eq!(
            falsify(&is_not_null(cast(col("a"), i16_dtype.clone())))?,
            None
        );
        assert_eq!(satisfy(&is_not_null(cast(col("a"), i16_dtype)))?, None);

        let u32_dtype = DType::Primitive(PType::U32, NonNullable);
        assert_eq!(falsify(&eq(cast(col("a"), u32_dtype), lit(5u32)))?, None);

        let i32_dtype = DType::Primitive(PType::I32, NonNullable);
        assert_eq!(
            falsify(&gt(cast(col("f"), i32_dtype.clone()), lit(5i32)))?,
            None
        );

        let f64_dtype = DType::Primitive(PType::F64, NonNullable);
        let roundtrip_cast =
            cast(cast(col("f"), i32_dtype.clone()), f64_dtype).bind(&test_scope())?;
        assert_eq!(
            stat_expr(
                &roundtrip_cast,
                &fns::nan_count::NanCount.bind(AggEmpty),
                &SESSION
            ),
            None
        );

        let nullable_i32 = DType::Primitive(PType::I32, Nullability::Nullable);
        assert_eq!(
            falsify(&eq(
                cast(cast(col("a"), nullable_i32.clone()), i32_dtype.clone()),
                lit(5i32)
            ))?,
            None
        );
        assert_eq!(
            falsify(&is_not_null(cast(
                cast(col("a"), nullable_i32.clone()),
                i32_dtype.clone()
            )))?,
            None
        );
        assert_eq!(
            satisfy(&is_not_null(cast(cast(col("a"), nullable_i32), i32_dtype)))?,
            None
        );

        // Narrowing Variant/Union casts and unsupported Union variant casts do not forward stats.
        let variant_narrow = is_not_null(cast(col("v_nullable"), DType::Variant(NonNullable)));
        assert_eq!(falsify(&variant_narrow)?, None);
        assert_eq!(satisfy(&variant_narrow)?, None);

        let union_variants = UnionVariants::new(
            ["i"].into(),
            vec![DType::Primitive(PType::I32, NonNullable)],
        )?;
        let wider_union_variants = UnionVariants::new(
            ["i"].into(),
            vec![DType::Primitive(PType::I64, NonNullable)],
        )?;
        let union_scope = DType::Struct(
            StructFields::from_iter([
                ("u", DType::Union(union_variants.clone(), NonNullable)),
                (
                    "u_null",
                    DType::Union(union_variants.clone(), Nullability::Nullable),
                ),
            ]),
            NonNullable,
        );
        let union_variant_cast = is_not_null(cast(
            col("u"),
            DType::Union(wider_union_variants, Nullability::Nullable),
        ))
        .bind(&union_scope)?;
        assert_eq!(union_variant_cast.falsify(&SESSION)?, None);
        assert_eq!(union_variant_cast.satisfy(&SESSION)?, None);

        let union_narrow_cast = is_not_null(cast(
            col("u_null"),
            DType::Union(union_variants, NonNullable),
        ))
        .bind(&union_scope)?;
        assert_eq!(union_narrow_cast.falsify(&SESSION)?, None);
        assert_eq!(union_narrow_cast.satisfy(&SESSION)?, None);
        Ok(())
    }
}
