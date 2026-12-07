// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bind abstract `vortex.stat` expressions to a concrete stats representation.
//!
//! Stats rewrite rules describe pruning in terms of `vortex.stat(input, aggregate_fn)` placeholders
//! so the rewrite is independent of where statistics are stored. These stat placeholders are
//! abstract because they name the statistic needed for a proof, but not how that statistic is
//! represented by a specific layout or reader.
//!
//! Binding is the later pass that replaces each abstract placeholder with the representation used
//! by a caller: zone-map field references, file-level stat literals, or typed nulls for missing
//! stats. This lets all callers share the same falsification rules while keeping layout-specific
//! stat storage behind [`StatBinder`].
//!
//! Binding also resolves [`RowCount`] placeholders and collapses duplicate boolean operands
//! (`a or a`, `a and a`) produced when independent rewrite rules lower to the same expression.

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
    fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>> {
        Ok(None)
    }

    /// Expression to use when a stat is unavailable.
    ///
    /// The default is a nullable null literal, which preserves three-valued
    /// pruning semantics for stats-table execution.
    fn missing_stat(&self, dtype: DType) -> VortexResult<BoundExpression> {
        null_expr(dtype)
    }
}

/// Bind all `vortex.stat` and `vortex.row_count` expressions in `predicate`.
///
/// The predicate is usually the output of a stats rewrite rule. Rewrite rules
/// are responsible for expressing stat semantics; binding maps aggregate-backed
/// stat requests to the concrete stats representation supported by the binder.
pub fn bind_stats<B: StatBinder + ?Sized>(
    predicate: BoundExpression,
    binder: &B,
) -> VortexResult<BoundExpression> {
    let mut rewriter = StatsRewriter { binder };
    Ok(predicate.rewrite(&mut rewriter)?.into_inner())
}

struct StatsRewriter<'a, B: ?Sized> {
    binder: &'a B,
}

impl<B: StatBinder + ?Sized> NodeRewriter for StatsRewriter<'_, B> {
    type NodeTy = BoundExpression;

    fn visit_down(&mut self, expr: BoundExpression) -> VortexResult<Transformed<BoundExpression>> {
        // Traversal recurses into substituted children, resolving binder-emitted `RowCount` in one pass.
        if expr.is::<RowCount>() {
            return match self.binder.bind_row_count()? {
                Some(bound) => Ok(Transformed::yes(bound)),
                None => Ok(Transformed::no(expr)),
            };
        }
        if !expr.is::<StatFn>() {
            return Ok(Transformed::no(expr));
        }

        match bind_stat_fn(&expr, self.binder)? {
            Some(bound) => Ok(Transformed::yes(bound)),
            None => Ok(Transformed::yes(
                self.binder.missing_stat(expr.dtype().clone())?,
            )),
        }
    }

    fn visit_up(&mut self, expr: BoundExpression) -> VortexResult<Transformed<BoundExpression>> {
        // `a or a` and `a and a` are idempotent under Kleene three-valued logic.
        let is_duplicate = expr
            .as_opt::<Boolean>()
            .is_some_and(|operator| matches!(operator, BooleanOperator::Or | BooleanOperator::And))
            && expr.child(0) == expr.child(1);

        if is_duplicate {
            return Ok(Transformed::yes(expr.child(0).clone()));
        }
        Ok(Transformed::no(expr))
    }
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
    use vortex_array::aggregate_fn::fns::all_nan::AllNan;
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
    use crate::or;
    use crate::root;
    use crate::stats::all_nan;
    use crate::stats::all_non_nan;
    use crate::stats::nan_count;

    struct TestBinder {
        input_scope: DType,
        stats_scope: DType,
        bind_nan_count: bool,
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

        let predicate = or(
            eq(nan_count(col("f")), RowCountFn.new_expr(EmptyOptions, [])),
            all_nan(col("f")),
        );
        let bound = bind_stats(predicate.bind(&binder.input_scope)?, &binder)?;

        assert_eq!(
            bound,
            eq(col("f_nan_count"), lit(10u64)).bind(&binder.stats_scope)?
        );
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
    fn unrelated_expressions_are_preserved() -> VortexResult<()> {
        let binder = TestBinder::new(false);

        let bound = bind_stats(is_not_null(col("f")).bind(&binder.input_scope)?, &binder)?;

        assert_eq!(bound, is_not_null(col("f")).bind(&binder.input_scope)?);
        Ok(())
    }
}
