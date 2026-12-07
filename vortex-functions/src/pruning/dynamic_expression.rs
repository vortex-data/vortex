// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stats proofs of dynamic expressions.

use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions as AggregateEmptyOptions;
use vortex_array::aggregate_fn::fns::all_nan::AllNan;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::stats::Stat;
use vortex_error::VortexResult;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::bound::get_item;
use vortex_expr::bound::lit;
use vortex_expr::lambda::row_count::RowCount;
use vortex_expr::stats::bound::stat;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_expr::stats::rewrite::StatsRewriteRule;
use vortex_expr::stats::stat_fn::StatFn;
use vortex_session::VortexSession;

use crate::dynamic_expression::DynamicExpression;
use crate::dynamic_expression::DynamicExpressionSource;
use crate::dynamic_expression::DynamicPredicate;
use crate::dynamic_expression::input_field_name;

/// Which stats proof a rewrite builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StatsProof {
    Falsify,
    Satisfy,
}

/// Builds a dynamic stats proof for a dynamic expression.
///
/// Zone pruning builds and lowers the proof of a predicate once, then evaluates it again when a
/// dynamic expression changes. Thus the proof is itself a dynamic expression. Its children are
/// the statistics of the inputs that a proof can use, and the row count, so lowering binds them
/// to the stats of each zone. Each generation proves the current predicate again.
///
/// The scans of a query each bind their own copy of the predicate, so the predicate keeps its
/// proofs: every copy gets the same proof, which proves each generation once for all of them,
/// with the rules of the session that asked for it first.
pub(crate) fn dynamic_stats_proof(
    expr: &BoundExpression,
    session: &VortexSession,
    proof: StatsProof,
) -> VortexResult<Option<BoundExpression>> {
    let options = expr.as_::<DynamicExpression>();
    let input_dtypes = expr
        .children()
        .iter()
        .map(|child| child.dtype().clone())
        .collect::<Vec<_>>();

    let mut stats = Vec::new();
    let mut children = Vec::new();
    for (input_idx, input) in expr.children().iter().enumerate() {
        for aggregate_fn in proof_aggregates() {
            if aggregate_fn.return_dtype(input.dtype()).is_some() {
                children.push(stat(input.clone(), aggregate_fn.clone()));
                stats.push((input_idx, aggregate_fn));
            }
        }
    }
    children.push(RowCount.try_new_bound_expr(EmptyOptions, [])?);

    let proof_options = options.stats_proof(proof, &input_dtypes, |predicate| {
        Arc::new(StatsProofSource {
            predicate,
            input_dtypes: input_dtypes.clone(),
            stats,
            proof,
            session: session.clone(),
        })
    });
    Ok(Some(
        DynamicExpression.try_new_bound_expr(proof_options, children)?,
    ))
}

/// The statistics a proof of a dynamic expression can read.
fn proof_aggregates() -> Vec<AggregateFnRef> {
    [Stat::Min, Stat::Max, Stat::NullCount, Stat::NaNCount]
        .into_iter()
        .filter_map(|stat| stat.aggregate_fn())
        .chain([
            AllNull.bind(AggregateEmptyOptions),
            AllNonNull.bind(AggregateEmptyOptions),
            AllNan.bind(AggregateEmptyOptions),
            AllNonNan.bind(AggregateEmptyOptions),
        ])
        .collect()
}

/// The source of a dynamic stats proof, see [`dynamic_stats_proof`].
#[derive(Debug)]
struct StatsProofSource {
    predicate: DynamicPredicate,
    input_dtypes: Vec<DType>,
    /// The input and aggregate of each statistic child, in child order. The row count follows.
    stats: Vec<(usize, AggregateFnRef)>,
    proof: StatsProof,
    session: VortexSession,
}

impl StatsProofSource {
    /// Replace the statistics and row count in `proof` by fields of `scope`. Returns `None` when
    /// the proof reads a statistic that is not a child.
    fn bind_children(
        &self,
        proof: &BoundExpression,
        scope: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        if let Some(options) = proof.as_opt::<StatFn>() {
            let child = proof.child(0);
            let Some(field) = child.as_opt::<GetItem>() else {
                return Ok(None);
            };
            if !child.child(0).is_root() {
                return Ok(None);
            }
            let Some(stat_idx) = self.stats.iter().position(|(input_idx, aggregate_fn)| {
                input_field_name(*input_idx) == *field && aggregate_fn == options.aggregate_fn()
            }) else {
                return Ok(None);
            };
            return Ok(Some(scope_field(stat_idx, scope)?));
        }

        if proof.is::<RowCount>() {
            return Ok(Some(scope_field(self.stats.len(), scope)?));
        }

        if proof.is_root() {
            return Ok(None);
        }

        let mut children = Vec::with_capacity(proof.children().len());
        for child in proof.children() {
            let Some(child) = self.bind_children(child, scope)? else {
                return Ok(None);
            };
            children.push(child);
        }
        Ok(Some(proof.clone().with_children(children)?))
    }
}

fn scope_field(idx: usize, scope: &DType) -> VortexResult<BoundExpression> {
    Ok(get_item(
        input_field_name(idx),
        BoundExpression::new_root(scope.clone()),
    ))
}

impl Display for StatsProofSource {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let proof = match self.proof {
            StatsProof::Falsify => "falsify",
            StatsProof::Satisfy => "satisfy",
        };
        write!(f, "{proof}({})", self.predicate.source())
    }
}

impl DynamicExpressionSource for StatsProofSource {
    fn generation(&self) -> u64 {
        self.predicate.source().generation()
    }

    fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
        let names = (0..self.input_dtypes.len())
            .map(input_field_name)
            .collect::<FieldNames>();
        let input_scope = DType::Struct(
            StructFields::new(names, self.input_dtypes.clone()),
            Nullability::NonNullable,
        );
        let predicate = self.predicate.current(&input_scope)?.optimize_recursive()?;
        let proof = match self.proof {
            StatsProof::Falsify => predicate.falsify(&self.session)?,
            StatsProof::Satisfy => predicate.satisfy(&self.session)?,
        };

        // A proof that is `false` proves nothing.
        Ok(match proof {
            Some(proof) => self
                .bind_children(&proof, scope)?
                .unwrap_or_else(|| lit(false)),
            None => lit(false),
        })
    }
}

/// Proves a [`DynamicExpression`] through its current source expression.
#[derive(Debug)]
pub(super) struct DynamicExpressionStatsRewrite;

impl StatsRewriteRule for DynamicExpressionStatsRewrite {
    fn scalar_fn_id(&self) -> ScalarFnId {
        DynamicExpression.id()
    }

    fn is_cacheable(&self) -> bool {
        false
    }

    fn falsify(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        dynamic_stats_proof(expr, session, StatsProof::Falsify)
    }

    fn satisfy(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        dynamic_stats_proof(expr, session, StatsProof::Satisfy)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::col;
    use vortex_expr::get_item as unbound_get_item;
    use vortex_expr::lit as unbound_lit;
    use vortex_expr::lt;
    use vortex_expr::pack;
    use vortex_expr::root;
    use vortex_expr::stats::StatsSession;

    use super::*;
    use crate::expr::dynamic_expression;

    #[derive(Debug, Default)]
    struct Threshold(AtomicU64);

    impl Display for Threshold {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "threshold")
        }
    }

    impl DynamicExpressionSource for Threshold {
        fn generation(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }

        fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
            if self.generation().is_multiple_of(3) {
                unbound_lit(true).bind(scope)
            } else {
                lt(
                    unbound_get_item(
                        "value",
                        pack(
                            [("value", unbound_get_item(input_field_name(0), root()))],
                            Nullability::NonNullable,
                        ),
                    ),
                    unbound_lit(if self.generation() == 2 { 8u64 } else { 5u64 }),
                )
                .bind(scope)
            }
        }
    }

    #[test]
    fn session_does_not_keep_dynamic_predicates() -> VortexResult<()> {
        let session = VortexSession::empty().with::<StatsSession>();
        crate::initialize(&session);
        let threshold = Arc::new(Threshold::default());
        let dtype = DType::struct_(
            [("a", DType::Primitive(PType::U64, Nullability::NonNullable))],
            Nullability::NonNullable,
        );

        let predicate = dynamic_expression(
            Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
            [col("a")],
        )
        .bind(&dtype)?;
        assert!(predicate.falsify(&session)?.is_some());
        assert!(predicate.satisfy(&session)?.is_some());
        drop(predicate);

        assert_eq!(Arc::strong_count(&threshold), 1);
        Ok(())
    }

    #[test]
    fn copies_of_a_predicate_share_its_proofs() -> VortexResult<()> {
        let session = VortexSession::empty().with::<StatsSession>();
        crate::initialize(&session);
        let predicate = dynamic_expression(
            Arc::new(Threshold::default()) as Arc<dyn DynamicExpressionSource>,
            [col("a")],
        );
        let bind = |nullability| {
            predicate.bind(&DType::struct_(
                [("a", DType::Primitive(PType::U64, nullability))],
                Nullability::NonNullable,
            ))
        };
        let first = bind(Nullability::NonNullable)?;
        let copy = bind(Nullability::NonNullable)?;
        let nullable = bind(Nullability::Nullable)?;

        let proof = first.falsify(&session)?;
        assert_eq!(copy.falsify(&session)?, proof);
        assert_ne!(nullable.falsify(&session)?, proof);
        assert_ne!(first.satisfy(&session)?, proof);
        Ok(())
    }

    #[test]
    fn existing_proofs_follow_new_generations() -> VortexResult<()> {
        let session = VortexSession::empty().with::<StatsSession>();
        crate::initialize(&session);
        let threshold = Arc::new(Threshold::default());
        let dtype = DType::struct_(
            [("a", DType::Primitive(PType::U64, Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        let predicate = dynamic_expression(
            Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
            [col("a")],
        )
        .bind(&dtype)?;
        let proofs = [
            predicate.falsify(&session)?.unwrap(),
            predicate.satisfy(&session)?.unwrap(),
        ];
        let columns = proofs[0]
            .children()
            .iter()
            .map(|child| {
                if let Some(options) = child.as_opt::<StatFn>() {
                    match Stat::from_aggregate_fn(options.aggregate_fn()) {
                        Some(Stat::Min) => return buffer![7u64].into_array(),
                        Some(Stat::Max) => return buffer![9u64].into_array(),
                        Some(Stat::NullCount) => return buffer![0u64].into_array(),
                        _ => {}
                    }
                }
                ConstantArray::new(Scalar::null(child.dtype().as_nullable()), 1).into_array()
            })
            .collect::<Vec<_>>();
        let names = (0..columns.len())
            .map(input_field_name)
            .collect::<FieldNames>();
        let stats = StructArray::try_new(names, columns, 1, Validity::NonNullable)?.into_array();
        let mut ctx = session.create_execution_ctx();
        for (generation, expected) in [
            (0, [false, true]),
            (1, [true, false]),
            (2, [false, false]),
            (3, [false, true]),
        ] {
            threshold.0.store(generation, Ordering::SeqCst);
            for (proof, expected) in proofs.iter().zip(expected) {
                let proof = proof.as_::<DynamicExpression>().current(stats.dtype())?;
                assert_arrays_eq!(
                    stats.clone().apply_bound(&proof)?,
                    BoolArray::from_iter([expected]),
                    &mut ctx
                );
            }
        }
        Ok(())
    }
}
