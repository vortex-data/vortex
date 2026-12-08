// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plan-based evaluation of file-level column statistics and whole-file pruning over multi-zone
//! (`vortex.zoned` / `vortex.zoned.v2`) layouts.

use std::sync::Arc;

use futures::future::BoxFuture;
use futures::future::FutureExt;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::all_nan::AllNan;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
use vortex_array::aggregate_fn::fns::is_constant::IsConstant;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::nan_count::NanCount;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::stats::Precision;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::lambda::row_count::contains_row_count;
use vortex_expr::lambda::row_count::substitute_row_count;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_expr::stats::stat_fn::StatFn;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_scan::plan::Concat;
use vortex_scan::plan::Eval;
use vortex_scan::plan::EvalPlan;
use vortex_scan::plan::Filter;
use vortex_scan::plan::Pack;
use vortex_scan::plan::PlanRef;
use vortex_scan::plan::Zoned;
use vortex_scan::plan::optimize_file_pruning;
use vortex_scan::plan::optimize_file_stats;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::layouts::file_stats::AggregateStat;
use crate::layouts::file_stats::AggregateStats;
use crate::layouts::zoned::zone_map::ZoneMap;
use crate::lowering::SegmentScan;
use crate::lowering::ZoneMaps;
use crate::lowering::segment_scan::decode_segment;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Evaluates exact file-level [`AggregateStats`] for `expr` (bound to `root.dtype()`) using the
/// scan plan optimizer over `vortex.zoned` / `vortex.zoned.v2` zone maps.
///
/// Prefers single-zone (whole-column) zone maps so reading file stats is O(1) (one row), and
/// falls back to merging the coarsest available zone map when a column only has multi-zone tables.
/// Returns `Ok(None)` when `expr` cannot be answered from zone statistics alone.
pub async fn eval_plan_expression_stats(
    root: PlanRef,
    expr: &BoundExpression,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<Option<AggregateStats>> {
    let eval = EvalPlan::try_new(expr.clone(), root)?.into_plan();
    let optimized = optimize_file_stats(eval, session)?;
    let mut cache = HashMap::default();
    eval_expression_stats_plan(&optimized, &mut cache, segment_source, session).await
}

fn eval_expression_stats_plan<'a>(
    plan: &'a PlanRef,
    cache: &'a mut HashMap<SegmentId, ArrayRef>,
    segment_source: &'a Arc<dyn SegmentSource>,
    session: &'a VortexSession,
) -> BoxFuture<'a, VortexResult<Option<AggregateStats>>> {
    async move {
        if let Some(zm) = plan.as_opt::<ZoneMaps>() {
            let zone_maps = ZoneMaps::zone_maps(zm);
            if zone_maps.is_empty() {
                return Ok(None);
            }
            let row_count = zm.row_count();
            // Prefer whole-column (single-zone) zone maps so only 1 row is read.
            let whole_indices: Vec<usize> = zone_maps
                .iter()
                .enumerate()
                .filter(|(_, z)| (z.zone_len() as u64) >= row_count)
                .map(|(idx, _)| idx)
                .collect();
            if !whole_indices.is_empty() {
                let mut combined = Vec::new();
                for idx in whole_indices {
                    let table_plan = ZoneMaps::zone_table_plan(zm, idx)?;
                    let stats = read_zone_table_stats(
                        &table_plan,
                        zone_maps[idx].aggregate_fns(),
                        zm.dtype(),
                        cache,
                        segment_source,
                        session,
                    )
                    .await?;
                    for stat in stats.iter() {
                        if !combined
                            .iter()
                            .any(|existing: &AggregateStat| existing.aggregate_fn() == stat.aggregate_fn())
                        {
                            combined.push(stat.clone());
                        }
                    }
                }
                return Ok((!combined.is_empty()).then(|| AggregateStats::new(combined)));
            }

            // Fall back to the coarsest zone map and merge its zone rows.
            let Some((idx, spec)) = zone_maps
                .iter()
                .enumerate()
                .max_by_key(|(_, z)| z.zone_len())
            else {
                return Ok(None);
            };
            let table_plan = ZoneMaps::zone_table_plan(zm, idx)?;
            let stats = read_zone_table_stats(
                &table_plan,
                spec.aggregate_fns(),
                zm.dtype(),
                cache,
                segment_source,
                session,
            )
            .await?;
            return Ok((!stats.is_empty()).then_some(stats));
        }

        if let Some(zoned) = plan.as_opt::<Zoned>() {
            if zoned.is_pruning() {
                return Ok(None);
            }
            let table_plan = zoned.zones_plan()?;
            let stats = read_zone_table_stats(
                &table_plan,
                zoned.aggregate_fns(),
                zoned.dtype(),
                cache,
                segment_source,
                session,
            )
            .await?;
            return Ok((!stats.is_empty()).then_some(stats));
        }

        if let Some(concat) = plan.as_opt::<Concat>() {
            let mut merged: Option<AggregateStats> = None;
            for child in concat.children() {
                let child = child?;
                if child.row_count() == 0 {
                    continue;
                }
                let Some(child_stats) =
                    eval_expression_stats_plan(child, cache, segment_source, session).await?
                else {
                    return Ok(None);
                };
                merged = match merged {
                    None => Some(child_stats),
                    Some(acc) => Some(acc.merge_partials(&child_stats, plan.dtype())?),
                };
            }
            return Ok(merged);
        }

        if let Some(eval) = plan.as_opt::<Eval>() {
            let expr = eval
                .expression()
                .clone()
                .try_optimize_recursive()?
                .unwrap_or_else(|| eval.expression().clone());
            // Schema-evolved missing columns or constant expressions fold to a `Literal`.
            if let Some(scalar) = expr.as_opt::<Literal>() {
                return Ok(Some(constant_aggregate_stats(scalar, plan.row_count())));
            }
            // Statistics-preserving `Cast` chain directly over a leaf column.
            if is_stats_preserving_cast_chain(&expr) {
                let child = eval.child_plan()?;
                if let Some(child_stats) =
                    eval_expression_stats_plan(&child, cache, segment_source, session).await?
                {
                    return Ok(cast_aggregate_stats(
                        &child_stats,
                        child.dtype(),
                        plan.dtype(),
                    ));
                }
            }
        }

        Ok(None)
    }
    .boxed()
}

/// Evaluates whether single-zone (whole-column) zone maps in `root` prove that `filter` (bound to
/// `root.dtype()`) matches zero rows.
///
/// Only reads whole-column zone tables (`zone_len >= row_count`); fine-grained zone tables and
/// data segments are never touched.
pub async fn eval_plan_file_pruning(
    root: PlanRef,
    filter: &BoundExpression,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<bool> {
    let mut cache = HashMap::default();
    for conjunct in split_and_conjuncts(filter) {
        let Some(proof) = conjunct.falsify(session)? else {
            continue;
        };
        let eval = EvalPlan::try_new(proof, root.clone())?.into_plan();
        let optimized = optimize_file_pruning(eval, session)?;
        if !is_whole_column_pruning_only(&optimized)? {
            continue;
        }
        let array = eval_pruning_array(&optimized, &mut cache, segment_source, session).await?;
        let mut ctx = session.create_execution_ctx();
        let result = array
            .execute::<Canonical>(&mut ctx)?
            .into_bool()
            .into_array()
            .execute_scalar(0, &mut ctx)?;
        if result.as_bool().value() == Some(true) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_whole_column_pruning_only(plan: &PlanRef) -> VortexResult<bool> {
    if let Some(zoned) = plan.as_opt::<Zoned>() {
        return Ok(zoned.is_pruning() && zoned.zone_len() >= zoned.row_count());
    }
    if let Some(eval) = plan.as_opt::<Eval>() {
        if contains_stat_fn(eval.expression())? {
            return Ok(false);
        }
        let expr = eval
            .expression()
            .clone()
            .try_optimize_recursive()?
            .unwrap_or_else(|| eval.expression().clone());
        if expr.as_opt::<Literal>().is_some() {
            return Ok(true);
        }
        let child = eval.child_plan()?;
        return is_whole_column_pruning_only(&child);
    }
    if plan.is::<Pack>() || plan.is::<Concat>() {
        for child in plan.children() {
            if !is_whole_column_pruning_only(child?)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    Ok(false)
}

fn eval_pruning_array<'a>(
    plan: &'a PlanRef,
    cache: &'a mut HashMap<SegmentId, ArrayRef>,
    segment_source: &'a Arc<dyn SegmentSource>,
    session: &'a VortexSession,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if let Some(zoned) = plan.as_opt::<Zoned>() {
            let (Some(expression), Some(column_dtype)) =
                (zoned.pruning_expression(), zoned.pruning_column_dtype())
            else {
                vortex_bail!("eval_pruning_array encountered non-pruning ZonedPlan");
            };
            let table_plan = zoned.zones_plan()?;
            let table_arr = read_plan_array(&table_plan, cache, segment_source, session).await?;
            let mut ctx = session.create_execution_ctx();
            let table = table_arr.execute::<StructArray>(&mut ctx)?;
            let zone_map = ZoneMap::try_new(
                column_dtype.clone(),
                table,
                Arc::clone(zoned.aggregate_fns()),
                zoned.zone_len(),
                zoned.row_count(),
            )?;
            let pruned = zone_map.prune(expression, session)?;
            let scalar = Scalar::from(pruned.all_true()).cast(plan.dtype())?;
            return Ok(ConstantArray::new(scalar, 1).into_array());
        }

        if let Some(eval) = plan.as_opt::<Eval>() {
            let expr = eval
                .expression()
                .clone()
                .try_optimize_recursive()?
                .unwrap_or_else(|| eval.expression().clone());
            if let Some(scalar) = expr.as_opt::<Literal>() {
                return Ok(ConstantArray::new(scalar.clone(), 1).into_array());
            }
            let child = eval.child_plan()?;
            let input = eval_pruning_array(&child, cache, segment_source, session).await?;
            let applied = input.apply_bound(eval.expression())?;
            if !contains_row_count(&applied) {
                return Ok(applied);
            }
            let row_count = ConstantArray::new(plan.row_count(), applied.len()).into_array();
            return substitute_row_count(applied, &row_count);
        }

        if let Some(pack) = plan.as_opt::<Pack>() {
            let nfields = pack.nfields();
            let mut fields = Vec::with_capacity(nfields);
            for idx in 0..nfields {
                let child = pack.field(idx)?;
                fields.push(eval_pruning_array(&child, cache, segment_source, session).await?);
            }
            let validity = if pack.dtype().is_nullable() {
                let Some(val_plan) = pack.validity()? else {
                    vortex_bail!("Nullable Pack missing validity child");
                };
                let val_arr = eval_pruning_array(&val_plan, cache, segment_source, session).await?;
                Validity::Array(val_arr)
            } else {
                Validity::NonNullable
            };
            return Ok(
                StructArray::try_new(pack.fields().names().clone(), fields, 1, validity)?
                    .into_array(),
            );
        }

        if let Some(concat) = plan.as_opt::<Concat>() {
            if !plan.dtype().is_boolean() {
                vortex_bail!(
                    "eval_pruning_array only supports boolean Concat plans, found {}",
                    plan.dtype()
                );
            }
            let mut ctx = session.create_execution_ctx();
            let mut all_true = true;
            let mut any_false = false;
            for child in concat.children() {
                let child = child?;
                if child.row_count() == 0 {
                    continue;
                }
                let arr = eval_pruning_array(child, cache, segment_source, session).await?;
                let val = arr
                    .execute::<Canonical>(&mut ctx)?
                    .into_bool()
                    .into_array()
                    .execute_scalar(0, &mut ctx)?
                    .as_bool()
                    .value();
                match val {
                    Some(true) => {}
                    Some(false) => {
                        all_true = false;
                        any_false = true;
                    }
                    None => all_true = false,
                }
            }
            let scalar = if all_true {
                Scalar::from(true).cast(plan.dtype())?
            } else if any_false {
                Scalar::from(false).cast(plan.dtype())?
            } else if plan.dtype().is_nullable() {
                Scalar::null(plan.dtype().clone())
            } else {
                Scalar::from(false)
            };
            return Ok(ConstantArray::new(scalar, 1).into_array());
        }

        vortex_bail!("Unsupported plan node in file pruning evaluation: {plan}")
    }
    .boxed()
}

/// Reads and decodes a zone-table plan (`SegmentScan`, `Eval`, or `Concat`) directly via
/// `segment_source`.
fn read_plan_array<'a>(
    plan: &'a PlanRef,
    cache: &'a mut HashMap<SegmentId, ArrayRef>,
    segment_source: &'a Arc<dyn SegmentSource>,
    session: &'a VortexSession,
) -> BoxFuture<'a, VortexResult<ArrayRef>> {
    async move {
        if let Some(scan) = plan.as_opt::<SegmentScan>() {
            let segment_id = SegmentScan::segment_id(scan);
            if let Some(cached) = cache.get(&segment_id) {
                return Ok(cached.clone());
            }
            let buffer = segment_source.request(segment_id).await?;
            let array = decode_segment(scan, buffer, session)?;
            cache.insert(segment_id, array.clone());
            return Ok(array);
        }

        if let Some(filter) = plan.as_opt::<Filter>() {
            // `FlatLayout::new_plan` wraps `SegmentScan` in a `FilterPlan` with no predicate.
            if filter.nslots() == 1 || filter.slot(1)?.is_none() {
                let child = filter.slot_required(0)?;
                return read_plan_array(&child, cache, segment_source, session).await;
            }
        }

        if let Some(pack) = plan.as_opt::<Pack>() {
            let nfields = pack.nfields();
            let mut fields = Vec::with_capacity(nfields);
            for idx in 0..nfields {
                let child = pack.field(idx)?;
                fields.push(read_plan_array(&child, cache, segment_source, session).await?);
            }
            let validity = if pack.dtype().is_nullable() {
                let Some(val_plan) = pack.validity()? else {
                    vortex_bail!("Nullable Pack missing validity child");
                };
                let val_arr = read_plan_array(&val_plan, cache, segment_source, session).await?;
                Validity::Array(val_arr)
            } else {
                Validity::NonNullable
            };
            return Ok(StructArray::try_new(
                pack.fields().names().clone(),
                fields,
                usize::try_from(pack.row_count())?,
                validity,
            )?
            .into_array());
        }

        if let Some(eval) = plan.as_opt::<Eval>() {
            let child = eval.child_plan()?;
            let input = read_plan_array(&child, cache, segment_source, session).await?;
            return input.apply_bound(eval.expression());
        }

        if let Some(concat) = plan.as_opt::<Concat>() {
            let mut chunks = Vec::new();
            for child in concat.children() {
                let child = child?;
                if child.row_count() == 0 {
                    continue;
                }
                chunks.push(read_plan_array(child, cache, segment_source, session).await?);
            }
            if chunks.len() == 1 {
                return Ok(chunks.pop().ok_or_else(|| vortex_err!("empty chunks"))?);
            }
            return Ok(ChunkedArray::try_new(chunks, plan.dtype().clone())?.into_array());
        }

        vortex_bail!("Unsupported zone-table plan node: {plan}")
    }
    .boxed()
}

/// Reads a zone-table plan and converts its stored partials into file-level [`AggregateStats`].
///
/// For a 1-row whole-column zone table this reads row 0 directly; for a multi-row zone table it
/// merges partials across all zone rows in order.
async fn read_zone_table_stats(
    table_plan: &PlanRef,
    aggregate_fns: &[AggregateFnRef],
    column_dtype: &DType,
    cache: &mut HashMap<SegmentId, ArrayRef>,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<AggregateStats> {
    let table_arr = read_plan_array(table_plan, cache, segment_source, session).await?;
    let mut ctx = session.create_execution_ctx();
    let table = table_arr.execute::<StructArray>(&mut ctx)?;
    let num_zones = table.len();
    if num_zones == 0 {
        return Ok(AggregateStats::default());
    }

    let mut stats = Vec::with_capacity(aggregate_fns.len());
    for (idx, aggregate_fn) in aggregate_fns.iter().enumerate() {
        let Some(state_dtype) = aggregate_fn.state_dtype(column_dtype).or_else(|| {
            if let DType::Extension(ext) = column_dtype {
                aggregate_fn.state_dtype(ext.storage_dtype())
            } else {
                None
            }
        }) else {
            continue;
        };
        let field = table.unmasked_field(idx);
        if num_zones == 1 {
            let partial = field.execute_scalar(0, &mut ctx)?;
            if !partial.is_null() {
                stats.push(AggregateStat::try_from_partial(
                    aggregate_fn.clone(),
                    partial.cast(&state_dtype)?,
                    column_dtype,
                )?);
            }
        } else {
            let mut acc = aggregate_fn.accumulator(column_dtype)?;
            for row in 0..num_zones {
                let partial = field.execute_scalar(row, &mut ctx)?;
                if !partial.is_null() {
                    acc.combine_partials(&partial.cast(&state_dtype)?)?;
                }
            }
            let partial = acc.partial_scalar()?;
            if !partial.is_null() {
                stats.push(AggregateStat::try_from_partial(
                    aggregate_fn.clone(),
                    partial,
                    column_dtype,
                )?);
            }
        }
    }

    Ok(AggregateStats::new(stats))
}

fn contains_stat_fn(expression: &BoundExpression) -> VortexResult<bool> {
    let mut found = false;
    expression.clone().transform_down(|node| {
        if node
            .as_scalar()
            .is_some_and(|scalar_fn| scalar_fn.is::<StatFn>())
        {
            found = true;
            return Ok(Transformed {
                value: node,
                order: TraversalOrder::Skip,
                changed: false,
            });
        }
        Ok(Transformed::no(node))
    })?;
    Ok(found)
}

fn split_and_conjuncts(expr: &BoundExpression) -> Vec<BoundExpression> {
    let mut out = Vec::new();
    collect_and_conjuncts(expr, &mut out);
    out
}

fn collect_and_conjuncts(expr: &BoundExpression, out: &mut Vec<BoundExpression>) {
    if expr.as_opt::<Boolean>() == Some(&BooleanOperator::And) {
        collect_and_conjuncts(expr.child(0), out);
        collect_and_conjuncts(expr.child(1), out);
    } else {
        out.push(expr.clone());
    }
}

/// Extracts a [`FieldPath`] from a rooted chain of `GetItem` and statistics-preserving `Cast`
/// nodes. Returns `None` if the expression traverses a `VariantGet`, `Mask`, or any expression
/// whose statistics cannot be derived directly from the leaf field.
pub fn extract_direct_field_path(expr: &BoundExpression) -> Option<FieldPath> {
    if expr.is_root() {
        return Some(FieldPath::root());
    }
    if expr.is::<Cast>() {
        let inner = expr.child(0);
        if !is_stats_preserving_cast(inner.dtype(), expr.dtype()) {
            return None;
        }
        return extract_direct_field_path(inner);
    }
    let field_name = expr.as_opt::<GetItem>()?;
    extract_direct_field_path(expr.child(0)).map(|path| path.push(field_name.clone()))
}

fn is_stats_preserving_cast_chain(expr: &BoundExpression) -> bool {
    if expr.is_root() {
        return true;
    }
    if expr.is::<Cast>() {
        let inner = expr.child(0);
        return is_stats_preserving_cast(inner.dtype(), expr.dtype())
            && is_stats_preserving_cast_chain(inner);
    }
    false
}

/// Returns whether casting values from `from` to `to` is total and strictly order-preserving, so
/// field-level `Min`, `Max`, `NullCount`, `NaNCount`, and `IsConstant` statistics transform
/// soundly under the cast.
fn is_stats_preserving_cast(from: &DType, to: &DType) -> bool {
    if from.as_nullable() == to.as_nullable() {
        return true;
    }
    match (from, to) {
        (DType::Primitive(p_from, _), DType::Primitive(p_to, _)) => {
            ((p_from.is_signed_int() && p_to.is_signed_int())
                || (p_from.is_unsigned_int() && p_to.is_unsigned_int())
                || (p_from.is_float() && p_to.is_float()))
                && p_from.byte_width() <= p_to.byte_width()
        }
        _ => false,
    }
}

fn cast_aggregate_stats(aggs: &AggregateStats, from: &DType, to: &DType) -> Option<AggregateStats> {
    if from.as_nullable() == to.as_nullable() {
        return Some(aggs.clone());
    }
    if !is_stats_preserving_cast(from, to) {
        return None;
    }
    let mut out = Vec::new();
    for stat in aggs.iter() {
        let agg = stat.aggregate_fn();
        if agg.is::<NullCount>()
            || agg.is::<IsConstant>()
            || agg.is::<NanCount>()
            || agg.is::<AllNull>()
            || agg.is::<AllNonNull>()
            || agg.is::<AllNan>()
            || agg.is::<AllNonNan>()
        {
            out.push(stat.clone());
        } else if agg.is::<Min>()
            || agg.is::<Max>()
            || agg.is::<BoundedMin>()
            || agg.is::<BoundedMax>()
        {
            let target = to.as_nullable();
            let casted = stat
                .value()
                .clone()
                .and_then(|scalar| scalar.cast(&target).ok());
            if !casted.is_absent() {
                out.push(AggregateStat::from_value(agg.clone(), casted));
            }
        }
    }
    Some(AggregateStats::new(out))
}

fn constant_aggregate_stats(scalar: &Scalar, row_count: u64) -> AggregateStats {
    let mut stats = Vec::with_capacity(4);
    let null_count = if scalar.is_null() { row_count } else { 0 };
    stats.push(AggregateStat::from_value(
        NullCount.bind(EmptyOptions),
        Precision::exact(Scalar::from(null_count)),
    ));
    stats.push(AggregateStat::from_value(
        IsConstant.bind(EmptyOptions),
        Precision::exact(Scalar::from(true)),
    ));
    if scalar.dtype().is_float() {
        let is_nan = !scalar.is_null()
            && scalar
                .as_primitive_opt()
                .and_then(|p| p.as_::<f64>())
                .is_some_and(f64::is_nan);
        let nan_count = if is_nan { row_count } else { 0 };
        stats.push(AggregateStat::from_value(
            NanCount.bind(EmptyOptions),
            Precision::exact(Scalar::from(nan_count)),
        ));
        if !scalar.is_null()
            && !is_nan
            && row_count > 0
            && let Ok(val) = scalar.cast(&scalar.dtype().as_nullable())
        {
            stats.push(AggregateStat::from_value(
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(val.clone()),
            ));
            stats.push(AggregateStat::from_value(
                Max.bind(NumericalAggregateOpts::skip_nans()),
                Precision::exact(val),
            ));
        }
    } else if !scalar.is_null()
        && row_count > 0
        && let Ok(val) = scalar.cast(&scalar.dtype().as_nullable())
    {
        stats.push(AggregateStat::from_value(
            Min.bind(NumericalAggregateOpts::skip_nans()),
            Precision::exact(val.clone()),
        ));
        stats.push(AggregateStat::from_value(
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Precision::exact(val),
        ));
    }
    AggregateStats::new(stats)
}
