// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::null_count::NullCount;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::arrays::NullArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::bound::lit;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::between::Between;
use vortex_session::VortexSession;

use crate::FileStatistics;

pub(crate) fn is_falsified_by_file_stats(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: &FileStatistics,
    session: &VortexSession,
) -> VortexResult<bool> {
    if matches!(expr.dtype(), DType::Bool(_)) && is_infallible(expr) {
        return cannot_match(expr, row_count, file_stats, session);
    }
    falsified_by_rewrite(expr, row_count, file_stats, session)
}

fn is_infallible(expr: &BoundExpression) -> bool {
    expr.as_scalar()
        .is_none_or(|f| f.signature().is_infallible())
        && expr.children().iter().all(is_infallible)
}

fn cannot_match(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: &FileStatistics,
    session: &VortexSession,
) -> VortexResult<bool> {
    if let Some(op) = expr.as_opt::<Boolean>() {
        let left = cannot_match(expr.child(0), row_count, file_stats, session)?;
        return Ok(match op {
            BooleanOperator::And => {
                left || cannot_match(expr.child(1), row_count, file_stats, session)?
            }
            BooleanOperator::Or => {
                left && cannot_match(expr.child(1), row_count, file_stats, session)?
            }
        });
    }

    // A null bound makes BETWEEN unable to match, but it can still return false.
    // Only use this weaker proof in filter position, never underneath NOT.
    if always_null(expr, row_count, file_stats)
        || (expr.is::<Between>()
            && expr
                .children()
                .iter()
                .any(|c| always_null(c, row_count, file_stats)))
    {
        return Ok(true);
    }
    falsified_by_rewrite(expr, row_count, file_stats, session)
}

fn always_null(expr: &BoundExpression, row_count: u64, file_stats: &FileStatistics) -> bool {
    if !expr.dtype().is_nullable() {
        return false;
    }
    if let Some(path) = direct_field_path(expr)
        && let Some((stats, field_dtype)) = file_stats.get_by_path(&path)
        && field_dtype.as_nullable() == expr.dtype().as_nullable()
    {
        if let Some(count) = stats.get(&NullCount.bind(EmptyOptions)).as_exact() {
            return u64::try_from(&count).ok() == Some(row_count);
        }
        if let Some(flag) = stats.get(&AllNull.bind(EmptyOptions)).as_exact() {
            return flag.as_bool().value() == Some(true);
        }
    }
    expr.as_scalar().is_some_and(|f| f.signature().is_strict())
        && expr
            .children()
            .iter()
            .any(|c| always_null(c, row_count, file_stats))
}

fn falsified_by_rewrite(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: &FileStatistics,
    session: &VortexSession,
) -> VortexResult<bool> {
    let Some(pruning_expr) = expr.falsify(session)? else {
        return Ok(false);
    };

    evaluate_file_stats_proof(pruning_expr, row_count, file_stats, session)
}

pub(crate) fn is_satisfied_by_file_stats(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: &FileStatistics,
    session: &VortexSession,
) -> VortexResult<bool> {
    let Some(proof) = expr.satisfy(session)? else {
        return Ok(false);
    };
    evaluate_file_stats_proof(proof, row_count, file_stats, session)
}

fn evaluate_file_stats_proof(
    pruning_expr: BoundExpression,
    row_count: u64,
    file_stats: &FileStatistics,
    session: &VortexSession,
) -> VortexResult<bool> {
    let binder = FileStatsBinder {
        file_stats,
        row_count,
    };
    let pruning_expr = bind_stats(pruning_expr, &binder)?;

    if let Some(result) = pruning_expr.as_opt::<Literal>() {
        return Ok(result.as_bool().value() == Some(true));
    }

    let pruning = NullArray::new(1).into_array().apply_bound(&pruning_expr)?;

    let mut ctx = session.create_execution_ctx();
    let result = pruning
        .execute::<Canonical>(&mut ctx)?
        .into_bool()
        .into_array()
        .execute_scalar(0, &mut ctx)?;

    Ok(result.as_bool().value() == Some(true))
}

struct FileStatsBinder<'a> {
    file_stats: &'a FileStatistics,
    row_count: u64,
}

impl StatBinder for FileStatsBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        let Some(field_path) = direct_field_path(input) else {
            return Ok(None);
        };
        Ok(self.aggregate_ref(&field_path, input.dtype(), aggregate_fn, stat_dtype))
    }

    fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>> {
        Ok(Some(lit(self.row_count)))
    }
}

impl FileStatsBinder<'_> {
    /// Binds `aggregate_fn` to the value of the file aggregate that best satisfies it. Pruning
    /// only needs a bound, so an approximate value (e.g. a byte-bounded max for `max`) works too.
    fn aggregate_ref(
        &self,
        field_path: &FieldPath,
        input_dtype: &DType,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> Option<BoundExpression> {
        let (aggregates, field_dtype) = self.file_stats.get_by_path(field_path)?;
        if field_dtype.as_nullable() != input_dtype.as_nullable() {
            return None;
        }
        let value = aggregates.get(aggregate_fn).into_inner()?;
        let value = if value.dtype() == stat_dtype {
            value
        } else if value.dtype().as_nullable() == *stat_dtype {
            value.into_nullable()
        } else {
            return None;
        };
        Some(lit(value))
    }
}

fn direct_field_path(expr: &BoundExpression) -> Option<FieldPath> {
    if expr.is_root() {
        return Some(FieldPath::root());
    }

    let field_name = expr.as_opt::<GetItem>()?;
    direct_field_path(expr.child(0)).map(|path| path.push(field_name.clone()))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::scalar::Scalar;
    use vortex_array::stats::Precision;
    use vortex_error::VortexResult;
    use vortex_expr::cast;
    use vortex_expr::get_item;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::root;
    use vortex_layout::layouts::file_stats::AggregateStat;
    use vortex_layout::layouts::file_stats::AggregateStats;
    use vortex_layout::session::LayoutSession;
    use vortex_session::VortexSession;

    use super::is_falsified_by_file_stats;
    use crate::FileStatistics;

    fn test_session() -> VortexSession {
        let session = VortexSession::empty().with::<LayoutSession>();
        vortex_functions::initialize(&session);
        session
    }

    #[test]
    fn does_not_prune_through_fallible_cast_under_get_item() -> VortexResult<()> {
        let session = test_session();
        let i64_dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        let scope = DType::Struct(
            StructFields::from_iter([("a", i64_dtype.clone())]),
            Nullability::NonNullable,
        );
        let narrowed_scope = DType::Struct(
            StructFields::from_iter([("a", DType::Primitive(PType::I8, Nullability::NonNullable))]),
            Nullability::NonNullable,
        );

        let stats = AggregateStats::new(vec![
            AggregateStat::from_value(
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::from(1i64)),
            ),
            AggregateStat::from_value(
                Max.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(Scalar::from(1000i64)),
            ),
        ]);
        let file_stats = FileStatistics::new(
            Arc::from([stats]),
            Arc::from([i64_dtype]),
            Arc::from([FieldPath::from_name("a")]),
        );

        // Casting root's i64 field a = [1, 1000] to i8 overflows on 1000; pruning must not
        // strip the cast under get_item and falsify the file using the narrowed min 1.
        let narrowed = lt(get_item("a", cast(root(), narrowed_scope)), lit(0i8)).bind(&scope)?;
        assert!(!is_falsified_by_file_stats(
            &narrowed,
            2,
            &file_stats,
            &session
        )?);

        // Even when the field dtype is unchanged, a nullable-to-non-nullable struct cast under
        // get_item can fail on a null parent row and must not be stripped.
        let nullable_scope = scope.as_nullable();
        let null_assert_struct =
            lt(get_item("a", cast(root(), scope.clone())), lit(0i64)).bind(&nullable_scope)?;
        assert!(!is_falsified_by_file_stats(
            &null_assert_struct,
            2,
            &file_stats,
            &session
        )?);

        // Control: direct field predicate is still falsified.
        let direct = lt(get_item("a", root()), lit(0i64)).bind(&scope)?;
        assert!(is_falsified_by_file_stats(
            &direct,
            2,
            &file_stats,
            &session
        )?);

        // Control: infallible top-level cast still prunes via CastStatDerivation.
        let widened = lt(
            cast(
                get_item("a", root()),
                DType::Primitive(PType::F64, Nullability::NonNullable),
            ),
            lit(0.0f64),
        )
        .bind(&scope)?;
        assert!(is_falsified_by_file_stats(
            &widened,
            2,
            &file_stats,
            &session
        )?);

        Ok(())
    }
}
