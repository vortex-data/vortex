// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bind pruning proofs to the statistics available in a file or zone map.
//! Resolve aggregate requests before descending into their inputs, then
//! resolve scope placeholders in the resulting expressions on the way up.

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexResult;

use crate::BoundExpression;
use crate::bound::lit;
use crate::lambda::row_count::RowCount;
use crate::stats::stat_fn::StatFn;
use crate::traversal::NodeExt;
use crate::traversal::NodeRewriter;
use crate::traversal::Transformed;
use crate::traversal::TraversalOrder;
use crate::traversal::pre_order_visit_down;

/// A target that can bind abstract statistics to concrete expressions.
///
/// Implementations define how a pruning proof should read stats from a specific backing
/// representation. For example, a zone-map binder can translate a `max(col)` placeholder into a
/// field reference in the per-zone stats table, while a file-stats binder can translate the same
/// placeholder into a literal value from the file footer.
pub trait StatBinder {
    /// Bind `aggregate_fn(input)` to a concrete expression.
    ///
    /// Implementations should return `Ok(None)` when the requested aggregate
    /// statistic is unavailable in their backing representation.
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>>;

    /// Bind the row count covered by each row of the stats scope.
    ///
    /// Returns `Ok(None)` if unknown. The returned expression must not contain [`RowCount`].
    fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>>;

    /// Resolve a scope-dependent placeholder after binding its children.
    ///
    /// This also visits expressions introduced by [`Self::bind_aggregate`].
    /// Return `None` to keep the expression. Replacements must be fully bound.
    fn bind_placeholder(&self, expr: &BoundExpression) -> VortexResult<Option<BoundExpression>> {
        if expr.children().is_empty() && expr.is::<RowCount>() {
            match self.bind_row_count()? {
                Some(bound) => Ok(Some(bound)),
                None => self.missing_stat(expr.dtype().clone()).map(Some),
            }
        } else {
            Ok(None)
        }
    }

    /// Expression to use when a stat is unavailable.
    ///
    /// The default is a nullable null literal, which preserves three-valued
    /// pruning semantics for stats-table execution.
    fn missing_stat(&self, dtype: DType) -> VortexResult<BoundExpression> {
        null_expr(dtype)
    }
}

/// Bind aggregate requests and scope placeholders in a pruning proof.
pub fn bind_stats<B: StatBinder + ?Sized>(
    predicate: BoundExpression,
    binder: &B,
) -> VortexResult<BoundExpression> {
    Ok(bind_stats_impl(predicate, binder)?.0)
}

/// Bind all `vortex.stat` expressions in `predicate` as [`bind_stats`] does, or return `None` if
/// `binder` binds none of them.
///
/// Only a successful [`StatBinder::bind_aggregate`] counts as reading a stored statistic.
/// A scope placeholder such as [`RowCount`] may be known without reading the stats table.
/// Use [`bind_stats`] to retain proofs that depend only on such placeholders.
pub fn try_bind_stats<B: StatBinder + ?Sized>(
    predicate: BoundExpression,
    binder: &B,
) -> VortexResult<Option<BoundExpression>> {
    let (bound, binds_any) = bind_stats_impl(predicate, binder)?;
    Ok(binds_any.then_some(bound))
}

/// Binds the statistics of `predicate`, and reports whether `binder` bound any of them.
fn bind_stats_impl<B: StatBinder + ?Sized>(
    predicate: BoundExpression,
    binder: &B,
) -> VortexResult<(BoundExpression, bool)> {
    let mut rewriter = StatsRewriter {
        binder,
        binds_any: false,
    };
    let bound = predicate.rewrite(&mut rewriter)?.into_inner();
    Ok((bound, rewriter.binds_any))
}

/// Whether `binder` binds any `vortex.stat` expression in `predicate`.
///
/// Like [`try_bind_stats`], this excludes scope placeholders. A reader can use this check
/// to decide whether it needs to load a stats table.
pub fn binds_any_stat<B: StatBinder + ?Sized>(
    predicate: &BoundExpression,
    binder: &B,
) -> VortexResult<bool> {
    let mut binds_any = false;
    pre_order_visit_down(predicate, |expr| {
        if expr.is::<StatFn>() && bind_stat_fn(expr, binder)?.is_some() {
            binds_any = true;
            return Ok(TraversalOrder::Stop);
        }
        Ok(TraversalOrder::Continue)
    })?;
    Ok(binds_any)
}

struct StatsRewriter<'a, B: ?Sized> {
    binder: &'a B,
    binds_any: bool,
}

impl<B: StatBinder + ?Sized> NodeRewriter for StatsRewriter<'_, B> {
    type NodeTy = BoundExpression;

    fn visit_down(&mut self, expr: BoundExpression) -> VortexResult<Transformed<BoundExpression>> {
        if expr.children().len() != 1 || !expr.is::<StatFn>() {
            return Ok(Transformed::no(expr));
        }

        match bind_stat_fn(&expr, self.binder)? {
            Some(bound) => {
                self.binds_any = true;
                Ok(Transformed::yes(bound))
            }
            None => Ok(Transformed::yes(
                self.binder.missing_stat(expr.dtype().clone())?,
            )),
        }
    }

    fn visit_up(&mut self, expr: BoundExpression) -> VortexResult<Transformed<BoundExpression>> {
        if let Some(bound) = self.binder.bind_placeholder(&expr)? {
            return Ok(Transformed::yes(bound));
        }

        // `a or a` and `a and a` are idempotent under Kleene three-valued logic.
        if let [lhs, rhs] = expr.children()
            && matches!(
                expr.as_opt::<Boolean>(),
                Some(BooleanOperator::Or | BooleanOperator::And)
            )
            && same_small_proof(lhs, rhs)
        {
            return Ok(Transformed::yes(lhs.clone()));
        }
        Ok(Transformed::no(expr))
    }
}

/// Bound the work at each boolean node, including for wide or deeply nested proofs.
/// Eight nodes cover a comparison of two field references with room for casts.
/// If the budget runs out, keeping both operands is always safe.
fn same_small_proof(lhs: &BoundExpression, rhs: &BoundExpression) -> bool {
    fn fits(expr: &BoundExpression, remaining: &mut usize) -> bool {
        if *remaining == 0 {
            return false;
        }
        *remaining -= 1;
        expr.children().iter().all(|child| fits(child, remaining))
    }

    // Equality stops at the first mismatch, so bounding one side is sufficient.
    let mut remaining = 8;
    fits(lhs, &mut remaining) && lhs == rhs
}

fn bind_stat_fn(
    expr: &BoundExpression,
    binder: &(impl StatBinder + ?Sized),
) -> VortexResult<Option<BoundExpression>> {
    let options = expr.as_::<StatFn>();
    let aggregate_fn = options.aggregate_fn();
    // `StatFn` has exactly one child: the expression the aggregate statistic is computed over.
    let input = expr.child(0);

    binder.bind_aggregate(input, aggregate_fn, expr.dtype())
}

fn null_expr(dtype: DType) -> VortexResult<BoundExpression> {
    Ok(lit(Scalar::null(dtype.as_nullable())))
}

#[cfg(test)]
mod tests {
    use vortex_aggregates::all_nan::AllNan;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar_fn::EmptyOptions;
    use vortex_array::stats::Stat;
    use vortex_error::VortexResult;

    use super::*;
    use crate::ScalarFnExprExt;
    use crate::and;
    use crate::col;
    use crate::eq;
    use crate::get_item;
    use crate::is_not_null;
    use crate::lambda::row_count::RowCount as RowCountFn;
    use crate::lit;
    use crate::not;
    use crate::or;
    use crate::root;
    use crate::stats::all_nan;
    use crate::stats::all_non_nan;
    use crate::stats::nan_count;

    struct TestBinder {
        input_scope: DType,
        stats_scope: DType,
        bind_nan_count: bool,
        all_rows_nan: bool,
    }

    impl TestBinder {
        fn new(bind_nan_count: bool) -> Self {
            Self {
                input_scope: DType::Struct(
                    StructFields::from_iter([(
                        "f",
                        DType::Primitive(PType::F32, Nullability::NonNullable),
                    )]),
                    Nullability::NonNullable,
                ),
                stats_scope: DType::Struct(
                    StructFields::from_iter([(
                        "f_nan_count",
                        DType::Primitive(PType::U64, Nullability::NonNullable),
                    )]),
                    Nullability::NonNullable,
                ),
                bind_nan_count,
                all_rows_nan: false,
            }
        }
    }

    impl StatBinder for TestBinder {
        fn bind_aggregate(
            &self,
            _input: &BoundExpression,
            aggregate_fn: &AggregateFnRef,
            _stat_dtype: &DType,
        ) -> VortexResult<Option<BoundExpression>> {
            if aggregate_fn.is::<AllNan>() && self.bind_nan_count {
                return Ok(Some(
                    eq(
                        get_item("f_nan_count", root()),
                        RowCountFn.new_expr(EmptyOptions, []),
                    )
                    .bind(&self.stats_scope)?,
                ));
            }

            let Some(stat) = Stat::from_aggregate_fn(aggregate_fn) else {
                return Ok(None);
            };

            if stat == Stat::NaNCount && self.bind_nan_count {
                if self.all_rows_nan {
                    return Ok(Some(
                        RowCountFn
                            .new_expr(EmptyOptions, [])
                            .bind(&self.stats_scope)?,
                    ));
                }
                Ok(Some(
                    get_item("f_nan_count", root()).bind(&self.stats_scope)?,
                ))
            } else {
                Ok(None)
            }
        }

        fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>> {
            lit(10u64).bind(&self.stats_scope).map(Some)
        }
    }

    #[test]
    fn binder_can_resolve_a_custom_placeholder_in_a_replacement() -> VortexResult<()> {
        struct ConstantSlot(TestBinder);
        impl StatBinder for ConstantSlot {
            fn bind_aggregate(
                &self,
                input: &BoundExpression,
                aggregate: &AggregateFnRef,
                dtype: &DType,
            ) -> VortexResult<Option<BoundExpression>> {
                self.0.bind_aggregate(input, aggregate, dtype)
            }

            fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>> {
                self.0.bind_row_count()
            }

            fn bind_placeholder(
                &self,
                expr: &BoundExpression,
            ) -> VortexResult<Option<BoundExpression>> {
                if *expr == col("f_nan_count").bind(&self.0.stats_scope)? {
                    return lit(3u64).bind(&self.0.stats_scope).map(Some);
                }
                self.0.bind_placeholder(expr)
            }
        }

        let binder = ConstantSlot(TestBinder::new(true));
        let proof = all_nan(col("f")).bind(&binder.0.input_scope)?;
        assert_eq!(
            bind_stats(proof, &binder)?,
            eq(lit(3u64), lit(10u64)).bind(&binder.0.stats_scope)?
        );
        Ok(())
    }

    #[test]
    fn nan_count_binds_to_direct_stat_slot() -> VortexResult<()> {
        let binder = TestBinder::new(true);

        let bound = bind_stats(nan_count(col("f")).bind(&binder.input_scope)?, &binder)?;

        assert_eq!(bound, col("f_nan_count").bind(&binder.stats_scope)?);
        Ok(())
    }

    #[test]
    fn all_non_nan_does_not_derive_from_nan_count() -> VortexResult<()> {
        let binder = TestBinder::new(true);

        let bound = bind_stats(all_non_nan(col("f")).bind(&binder.input_scope)?, &binder)?;

        assert_eq!(
            bound,
            lit(Scalar::null(DType::Bool(Nullability::Nullable))).bind(&binder.stats_scope)?
        );
        Ok(())
    }

    #[test]
    fn row_count_alone_does_not_require_stored_statistics() -> VortexResult<()> {
        let binder = TestBinder::new(false);
        let predicate =
            eq(RowCountFn.new_expr(EmptyOptions, []), lit(0u64)).bind(&binder.input_scope)?;

        assert!(!binds_any_stat(&predicate, &binder)?);
        assert!(try_bind_stats(predicate.clone(), &binder)?.is_none());
        assert_eq!(
            bind_stats(predicate, &binder)?,
            eq(lit(10u64), lit(0u64)).bind(&binder.stats_scope)?
        );
        Ok(())
    }

    #[test]
    fn row_count_at_replacement_root_resolves_in_the_same_pass() -> VortexResult<()> {
        let mut binder = TestBinder::new(true);
        binder.all_rows_nan = true;

        let predicate = nan_count(col("f")).bind(&binder.input_scope)?;
        let bound = try_bind_stats(predicate, &binder)?;

        assert_eq!(bound, Some(lit(10u64).bind(&binder.stats_scope)?));
        Ok(())
    }

    #[test]
    fn binder_emitted_row_count_resolves_in_the_same_pass() -> VortexResult<()> {
        let binder = TestBinder::new(true);

        let bound = bind_stats(all_nan(col("f")).bind(&binder.input_scope)?, &binder)?;

        assert_eq!(
            bound,
            eq(col("f_nan_count"), lit(10u64)).bind(&binder.stats_scope)?
        );
        Ok(())
    }

    #[test]
    fn duplicate_proofs_collapse() -> VortexResult<()> {
        let binder = TestBinder::new(true);

        for combine in [and, or] {
            let predicate = combine(
                eq(nan_count(col("f")), RowCountFn.new_expr(EmptyOptions, [])),
                all_nan(col("f")),
            );
            let bound = bind_stats(predicate.bind(&binder.input_scope)?, &binder)?;

            assert_eq!(
                bound,
                eq(col("f_nan_count"), lit(10u64)).bind(&binder.stats_scope)?
            );
        }
        Ok(())
    }

    #[test]
    fn keep_both_operands_when_the_comparison_budget_runs_out() -> VortexResult<()> {
        let binder = TestBinder::new(false);
        let deep = (0..32).fold(lit(true), |expr, _| not(expr));
        let proof = and(deep.clone(), deep).bind(&binder.input_scope)?;
        assert_eq!(bind_stats(proof.clone(), &binder)?, proof);
        Ok(())
    }

    #[test]
    fn distinct_proofs_are_both_kept() -> VortexResult<()> {
        let binder = TestBinder::new(true);

        let predicate = or(eq(nan_count(col("f")), lit(0u64)), all_nan(col("f")));
        let bound = bind_stats(predicate.bind(&binder.input_scope)?, &binder)?;

        assert_eq!(
            bound,
            or(
                eq(col("f_nan_count"), lit(0u64)),
                eq(col("f_nan_count"), lit(10u64)),
            )
            .bind(&binder.stats_scope)?
        );
        Ok(())
    }

    #[test]
    fn missing_stats_bind_to_null_without_reducing() -> VortexResult<()> {
        let binder = TestBinder::new(false);
        let null_bool = lit(Scalar::null(DType::Bool(Nullability::Nullable)));

        let bound = bind_stats(
            and(lit(false), all_non_nan(col("f"))).bind(&binder.input_scope)?,
            &binder,
        )?;

        assert_eq!(
            bound,
            and(lit(false), null_bool.clone()).bind(&binder.stats_scope)?
        );

        let bound = bind_stats(
            or(lit(true), all_non_nan(col("f"))).bind(&binder.input_scope)?,
            &binder,
        )?;

        assert_eq!(bound, or(lit(true), null_bool).bind(&binder.stats_scope)?);
        Ok(())
    }

    #[test]
    fn binds_any_stat_finds_a_bound_stat() -> VortexResult<()> {
        let binder = TestBinder::new(true);
        let nan_count = nan_count(col("f")).bind(&binder.input_scope)?;
        let all_non_nan = all_non_nan(col("f")).bind(&binder.input_scope)?;
        let no_stat = is_not_null(col("f")).bind(&binder.input_scope)?;

        assert!(binds_any_stat(&nan_count, &binder)?);
        assert!(!binds_any_stat(&nan_count, &TestBinder::new(false))?);
        assert!(!binds_any_stat(&all_non_nan, &binder)?);
        assert!(!binds_any_stat(&no_stat, &binder)?);
        Ok(())
    }

    #[test]
    fn unrelated_expressions_are_preserved() -> VortexResult<()> {
        let binder = TestBinder::new(false);

        let bound = bind_stats(is_not_null(col("f")).bind(&binder.input_scope)?, &binder)?;

        assert_eq!(bound, is_not_null(col("f")).bind(&binder.input_scope)?);
        Ok(())
    }
}
