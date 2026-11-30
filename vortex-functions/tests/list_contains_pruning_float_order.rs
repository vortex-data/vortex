// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::bound;
use vortex_expr::col;
use vortex_expr::lit;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::expr::list_contains_opts;
use vortex_functions::list_contains::ListContainsOptions;
use vortex_functions::list_contains::PreparedSet;
use vortex_functions::list_contains::PreparedSetData;
use vortex_session::VortexSession;

struct ZoneStats {
    min: Scalar,
    max: Scalar,
    nan_count: u64,
    use_nan_count: bool,
}

impl StatBinder for ZoneStats {
    fn bind_aggregate(
        &self,
        _input: &BoundExpression,
        aggregate: &AggregateFnRef,
        _dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        Ok(if aggregate.is::<Min>() {
            Some(bound::lit(self.min.clone()))
        } else if aggregate.is::<Max>() {
            Some(bound::lit(self.max.clone()))
        } else if aggregate.is::<NanCount>() && self.use_nan_count {
            Some(bound::lit(self.nan_count))
        } else if aggregate.is::<AllNonNan>() && !self.use_nan_count {
            Some(bound::lit(self.nan_count == 0))
        } else {
            None
        })
    }
}

// A bounded sweep rather than monomorphized cases: both list-size branches, both stat proofs,
// and both literal representations must obey the same implication in every float order.
#[expect(
    clippy::cast_possible_truncation,
    reason = "finite fixtures are exactly representable in f32"
)]
fn pruning_violations() -> VortexResult<Vec<String>> {
    let session = VortexSession::empty();
    vortex_array::initialize(&session);
    vortex_expr::initialize(&session);
    vortex_functions::initialize(&session);
    let nan = f64::from_bits(0xfff8_0000_0000_0001);
    let zones = [
        vec![Some(-1.0), Some(-0.0)],
        vec![Some(-0.0), Some(-0.0)],
        vec![Some(0.0), Some(1.0)],
        vec![Some(0.0), Some(0.0)],
        vec![Some(-1.0), Some(1.0)],
        vec![Some(1.0), Some(2.0)],
        vec![Some(nan), Some(1.0)],
        vec![Some(f64::NAN), Some(-0.0)],
        vec![Some(f64::NEG_INFINITY), Some(f64::INFINITY)],
        vec![None, Some(-0.0)],
        vec![None, None],
        vec![Some(40.0), Some(41.0)],
    ];
    let mut lists = vec![vec![], vec![None], vec![Some(nan); 17]];
    for len in [2, 16, 17] {
        for sign in [1.0, -1.0] {
            lists.push((0..len).map(|i| Some(sign * f64::from(i))).collect());
        }
    }
    lists.push(
        std::iter::once(Some(nan))
            .chain((1..=16).map(|i| Some(f64::from(i))))
            .collect(),
    );
    lists.push(
        std::iter::once(None)
            .chain((0..16).map(|i| Some(f64::from(i))))
            .collect(),
    );

    let mut violations = Vec::new();
    for ptype in [PType::F32, PType::F64] {
        let dtype = DType::Primitive(ptype, Nullability::Nullable);
        let scalar = |v: Option<f64>| -> VortexResult<Scalar> { Scalar::from(v).cast(&dtype) };
        for order in [
            FloatOrder::TotalOrder,
            FloatOrder::ZerosEqual,
            FloatOrder::Canonical,
            FloatOrder::Ieee754,
        ] {
            for elements in &lists {
                let list = Scalar::list(
                    Arc::new(dtype.clone()),
                    elements
                        .iter()
                        .copied()
                        .map(scalar)
                        .collect::<VortexResult<Vec<_>>>()?,
                    Nullability::NonNullable,
                );
                for prepared in [false, true] {
                    let list = if prepared {
                        PreparedSet.new_expr(PreparedSetData::try_new(list.clone())?, [])
                    } else {
                        lit(list.clone())
                    };
                    let expr = list_contains_opts(
                        list,
                        col("x"),
                        ListContainsOptions {
                            compare_mode: CompareMode::new(order),
                            ..Default::default()
                        },
                    );
                    for values in &zones {
                        let array = match ptype {
                            PType::F32 => PrimitiveArray::from_option_iter(
                                values.iter().map(|v| v.map(|v| v as f32)),
                            )
                            .into_array(),
                            _ => PrimitiveArray::from_option_iter(values.iter().copied())
                                .into_array(),
                        };
                        let input = StructArray::from_fields(&[("x", array)])?.into_array();
                        let bound = expr.bind(input.dtype())?;
                        let mut ctx = session.create_execution_ctx();
                        let exact = input
                            .clone()
                            .apply_bound(&bound)?
                            .execute::<BoolArray>(&mut ctx)?;
                        let mut matching = false;
                        for i in 0..exact.len() {
                            matching |=
                                exact.is_valid(i, &mut ctx)? && exact.to_bit_buffer().value(i);
                        }
                        let finite: Vec<_> = values
                            .iter()
                            .flatten()
                            .copied()
                            .filter(|v| !v.is_nan())
                            .collect();
                        let low = finite.iter().copied().min_by(f64::total_cmp);
                        let high = finite.iter().copied().max_by(f64::total_cmp);
                        for use_nan_count in [true, false] {
                            let Some(falsifier) = bound.falsify(&session)? else {
                                continue;
                            };
                            let stats = ZoneStats {
                                min: scalar(low)?,
                                max: scalar(high)?,
                                nan_count: values.iter().flatten().filter(|v| v.is_nan()).count()
                                    as u64,
                                use_nan_count,
                            };
                            // An unavailable stat proof must not permit pruning either.
                            let predicate = bind_stats(falsifier, &stats)?;
                            let result = input
                                .clone()
                                .apply_bound(&predicate)?
                                .execute::<BoolArray>(&mut ctx)?;
                            let pruned =
                                result.is_valid(0, &mut ctx)? && result.to_bit_buffer().value(0);
                            if matching && pruned {
                                violations.push(format!("unsound pruning: {ptype:?} {order:?} prepared={prepared} nan_count={use_nan_count} list={elements:?} zone={values:?}"));
                            }
                            if values[0] == Some(40.0)
                                && !elements.is_empty()
                                && elements.iter().all(|v| v.is_some_and(|v| v.is_finite()))
                                && !pruned
                            {
                                violations.push(format!("disjoint finite zone was not pruned: {ptype:?} {order:?} prepared={prepared} list={elements:?}"));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(violations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_contains_falsify_never_prunes_matching_float_zone() -> VortexResult<()> {
        let violations = pruning_violations()?;
        assert!(violations.is_empty(), "{}", violations.join("\n"));
        Ok(())
    }

    #[test]
    fn nested_float_bounds_keep_total_order() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_expr::initialize(&session);
        vortex_functions::initialize(&session);
        let scalar = |values: [f64; 2]| {
            Scalar::list(
                Arc::new(DType::Primitive(PType::F64, Nullability::NonNullable)),
                values.into_iter().map(Scalar::from).collect(),
                Nullability::NonNullable,
            )
        };
        // Merging the first elements' zeros reverses these lists' lexicographic order.
        let a = scalar([-0.0, 1.0]);
        let b = scalar([0.0, 0.0]);
        let list = Scalar::list(
            Arc::new(a.dtype().clone()),
            std::iter::once(a.clone())
                .chain(std::iter::repeat_n(b, 16))
                .collect(),
            Nullability::NonNullable,
        );
        let input =
            StructArray::from_fields(&[("x", ConstantArray::new(a.clone(), 1).into_array())])?
                .into_array();
        let expr = list_contains_opts(
            lit(list),
            col("x"),
            ListContainsOptions {
                compare_mode: CompareMode::new(FloatOrder::Canonical),
                ..Default::default()
            },
        )
        .bind(input.dtype())?;
        let mut ctx = session.create_execution_ctx();
        let exact = input
            .clone()
            .apply_bound(&expr)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_eq!(exact.to_bit_buffer().true_count(), 1);
        let falsifier = expr
            .falsify(&session)?
            .expect("list_contains over a nested float list builds a falsifier");
        let stats = ZoneStats {
            min: a.clone(),
            max: a,
            nan_count: 0,
            use_nan_count: true,
        };
        let result = input
            .apply_bound(&bind_stats(falsifier, &stats)?)?
            .execute::<BoolArray>(&mut ctx)?;
        assert!(!result.is_valid(0, &mut ctx)? || !result.to_bit_buffer().value(0));
        Ok(())
    }
}
