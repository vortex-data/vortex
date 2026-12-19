// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plan-based evaluation of file-level column statistics and whole-file pruning over multi-zone
//! (`vortex.zoned` / `vortex.zoned.v2`) layouts.

use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::future::FutureExt;
use vortex_aggregates::all_nan::AllNan;
use vortex_aggregates::all_non_nan::AllNonNan;
use vortex_aggregates::all_non_null::AllNonNull;
use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::nan_count::NanCount;
use vortex_aggregates::null_count::NullCount;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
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
use vortex_array::scalar_fn::builtin::mask::Mask;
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
use vortex_scan::execution::zone_map::aggregate_state_dtype;
use vortex_scan::plan::Concat;
use vortex_scan::plan::Eval;
use vortex_scan::plan::EvalPlan;
use vortex_scan::plan::Filter;
use vortex_scan::plan::Pack;
use vortex_scan::plan::PlanRef;
use vortex_scan::plan::Zoned;
use vortex_scan::plan::contains_stat_fn;
use vortex_scan::plan::optimize::optimize_file_stats;
use vortex_scan::plan::prune_zones;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::LayoutRef;
use crate::layouts::file_stats::AggregateStat;
use crate::layouts::file_stats::AggregateStats;
use crate::layouts::variant::contains_variant;
use crate::layouts::variant::load_variant_dtypes;
use crate::lowering::SegmentScan;
use crate::lowering::segment_scan::decode_segment;
use crate::scan::scan_builder::referenced_field_masks;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Evaluates [`AggregateStats`] for `expr` (bound to `layout.dtype()`) using the
/// scan plan optimizer over `vortex.zoned` / `vortex.zoned.v2` zone maps.
///
/// Prefers single-zone (whole-column) zone maps so reading file stats is O(1) (one row), and
/// falls back to merging the coarsest available zone map when a column only has multi-zone tables.
/// A partial range uses only overlapping zones and yields conservative bounds.
/// Returns `Ok(None)` when `expr` cannot be answered from zone statistics alone.
pub async fn eval_plan_expression_stats(
    layout: &LayoutRef,
    expr: &BoundExpression,
    rows: Range<u64>,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<Option<AggregateStats>> {
    let root = stats_plan(layout, expr, segment_source, session).await?;
    let eval = EvalPlan::try_new(expr.clone(), root)?.into_plan();
    let optimized = optimize_file_stats(eval, session)?;
    let mut cache = HashMap::default();
    let full = rows == (0..layout.row_count());
    let stats =
        eval_expression_stats_plan(&optimized, rows, &mut cache, segment_source, session).await?;
    Ok(if full {
        stats
    } else {
        stats.map(inexact_bounds)
    })
}

// A stats probe can be the first operation on a file. Load just the referenced
// Variant schemas before lowering, as a V2 scan would do during preparation.
async fn stats_plan(
    layout: &LayoutRef,
    expr: &BoundExpression,
    segments: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<PlanRef> {
    if contains_variant(layout.dtype()) {
        let masks = referenced_field_masks(expr, None)?;
        load_variant_dtypes(layout, &masks, segments.as_ref(), session).await?;
    }
    layout.new_plan()
}

fn eval_expression_stats_plan<'a>(
    plan: &'a PlanRef,
    rows: Range<u64>,
    cache: &'a mut HashMap<SegmentId, ArrayRef>,
    segment_source: &'a Arc<dyn SegmentSource>,
    session: &'a VortexSession,
) -> BoxFuture<'a, VortexResult<Option<AggregateStats>>> {
    async move {
        if let Some(zm) = plan.as_opt::<Zoned>() {
            let zone_maps = zm.zone_maps();
            let row_count = zm.row_count();
            // A whole-file probe needs the coarsest map. A split benefits from
            // the narrowest covering zones, even when the file also has a 1-row map.
            let full = rows == (0..row_count);
            // Some legacy v1 files contain zero-width maps. They cover no rows.
            let readable = zone_maps
                .iter()
                .enumerate()
                .filter(|(_, z)| z.is_readable());
            let widths = readable.clone().map(|(_, z)| z.zone_len());
            let target = if full { widths.max() } else { widths.min() };
            let Some(target) = target else {
                return Ok(None);
            };
            let mut combined = AggregateStats::default();
            for (index, spec) in readable {
                let width = spec.zone_len() as u64;
                if spec.zone_len() != target && !(full && width >= row_count) {
                    continue;
                }
                let first = usize::try_from(rows.start / width)?;
                let end = usize::try_from(rows.end.div_ceil(width))?;
                let table = zm.zones_plan(index)?;
                let stats = read_zone_table_stats(
                    &table,
                    spec.aggregate_fns(),
                    zm.dtype(),
                    first..end,
                    cache,
                    segment_source,
                    session,
                )
                .await?;
                combined.extend_missing(&stats);
            }
            return Ok((!combined.is_empty()).then_some(combined));
        }

        if let Some(concat) = plan.as_opt::<Concat>() {
            let mut merged: Option<AggregateStats> = None;
            let mut offset = 0;
            for child in concat.children() {
                let child = child?;
                let start = rows.start.saturating_sub(offset);
                let end = rows.end.saturating_sub(offset).min(child.row_count());
                offset += child.row_count();
                if start >= end {
                    continue;
                }
                let Some(child_stats) =
                    eval_expression_stats_plan(child, start..end, cache, segment_source, session)
                        .await?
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
            // A nullable parent (including a shredded Variant) lowers to
            // mask(values, validity). It can hide either extreme, but cannot introduce
            // a new value. Only bounds survive, and neither needs the validity segment.
            if expr.is::<Mask>()
                && let Some(name) = expr.child(0).as_opt::<GetItem>()
                && expr.child(0).child(0).is_root()
                && let Some(pack) = eval.child_plan()?.as_opt::<Pack>()
                && let Some(index) = pack.fields().find(name)
            {
                let values = pack.field(index)?;
                let Some(stats) =
                    eval_expression_stats_plan(&values, rows, cache, segment_source, session)
                        .await?
                else {
                    return Ok(None);
                };
                return Ok(Some(inexact_bounds(stats)));
            }
            // Statistics-preserving `Cast` chain directly over a leaf column.
            if is_stats_preserving_cast_chain(&expr) {
                let child = eval.child_plan()?;
                if let Some(child_stats) =
                    eval_expression_stats_plan(&child, rows, cache, segment_source, session).await?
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

/// Evaluates whether single-zone (whole-column) zone maps in `layout` prove that `filter` (bound to
/// `layout.dtype()`) matches zero rows.
///
/// Only reads whole-column zone tables (`zone_len >= row_count`); fine-grained zone tables and
/// data segments are never touched.
pub async fn eval_plan_file_pruning(
    layout: &LayoutRef,
    filter: &BoundExpression,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<bool> {
    let mut cache = HashMap::default();
    let root = stats_plan(layout, filter, segment_source, session).await?;
    for conjunct in split_and_conjuncts(filter) {
        let Some(proof) = conjunct.falsify(session)? else {
            continue;
        };
        let eval = EvalPlan::try_new(proof, root.clone())?.into_plan();
        let optimized = optimize_file_stats(eval, session)?;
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
        return Ok(
            zoned.is_pruning() && zoned.zone_maps()[0].zone_len() as u64 >= zoned.row_count()
        );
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
            let table = zoned.zones_plan(0)?;
            let table = read_plan_array(&table, cache, segment_source, session).await?;
            let pruned = prune_zones(zoned, session, table)?;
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
                return chunks.pop().ok_or_else(|| vortex_err!("empty chunks"));
            }
            return Ok(ChunkedArray::try_new(chunks, plan.dtype().clone())?.into_array());
        }

        vortex_bail!("Unsupported zone-table plan node: {plan}")
    }
    .boxed()
}

/// Reads a zone-table plan and converts its stored partials into file-level [`AggregateStats`].
///
/// Fold in zone order and keep a slot even when every partial in a column is null.
async fn read_zone_table_stats(
    table_plan: &PlanRef,
    aggregate_fns: &[AggregateFnRef],
    column_dtype: &DType,
    zones: Range<usize>,
    cache: &mut HashMap<SegmentId, ArrayRef>,
    segment_source: &Arc<dyn SegmentSource>,
    session: &VortexSession,
) -> VortexResult<AggregateStats> {
    let table_arr = read_plan_array(table_plan, cache, segment_source, session).await?;
    let mut ctx = session.create_execution_ctx();
    let table = table_arr.slice(zones)?.execute::<StructArray>(&mut ctx)?;
    let num_zones = table.len();
    if num_zones == 0 {
        return Ok(AggregateStats::default());
    }

    let mut stats = Vec::with_capacity(aggregate_fns.len());
    for (idx, aggregate_fn) in aggregate_fns.iter().enumerate() {
        let Some(state_dtype) = aggregate_state_dtype(column_dtype, aggregate_fn) else {
            stats.push(AggregateStat::absent(aggregate_fn.clone()));
            continue;
        };
        let field = table.unmasked_field(idx);
        let mut acc = aggregate_fn.accumulator(column_dtype)?;
        for row in 0..num_zones {
            let partial = field.execute_scalar(row, &mut ctx)?;
            // Null is an aggregate-specific state. For Sum it records overflow,
            // so skipping it would return a sum over just the remaining zones.
            acc.combine_partials(&partial.cast(&state_dtype)?)?;
        }
        stats.push(AggregateStat::from_accumulator(aggregate_fn.clone(), &acc)?);
    }

    Ok(AggregateStats::new(stats))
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

// A mask or a partial zone can hide any value. Neither counts nor exact extrema survive.
fn inexact_bounds(stats: AggregateStats) -> AggregateStats {
    AggregateStats::new(
        stats
            .iter()
            .map(|stat| {
                let agg = stat.aggregate_fn().clone();
                if is_bound(&agg) {
                    AggregateStat::from_value(agg, stat.value().clone().into_inexact())
                } else {
                    AggregateStat::absent(agg)
                }
            })
            .collect(),
    )
}

fn is_bound(agg: &AggregateFnRef) -> bool {
    agg.is::<Min>() || agg.is::<Max>() || agg.is::<BoundedMin>() || agg.is::<BoundedMax>()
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
        if agg.is::<IsConstant>()
            && let Some(partial) = stat.partial()
        {
            // The result is a boolean, but the partial also stores the first
            // value. Widen that value before combining it with another partition.
            let partial = partial.cast(&agg.state_dtype(to)?).ok()?;
            out.push(AggregateStat::try_from_partial(agg.clone(), partial, to).ok()?);
        } else if agg.is::<NullCount>()
            || agg.is::<IsConstant>()
            || agg.is::<NanCount>()
            || agg.is::<AllNull>()
            || agg.is::<AllNonNull>()
            || agg.is::<AllNan>()
            || agg.is::<AllNonNan>()
        {
            out.push(stat.clone());
        } else if is_bound(agg) {
            let target = to.as_nullable();
            let casted = stat
                .value()
                .clone()
                .and_then(|scalar| scalar.cast(&target).ok());
            out.push(AggregateStat::from_value(agg.clone(), casted));
        } else {
            out.push(AggregateStat::absent(agg.clone()));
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
    let is_nan = scalar
        .as_primitive_opt()
        .is_some_and(|value| value.is_nan());
    if scalar.dtype().is_float() {
        let nan_count = if is_nan { row_count } else { 0 };
        stats.push(AggregateStat::from_value(
            NanCount.bind(EmptyOptions),
            Precision::exact(Scalar::from(nan_count)),
        ));
    }
    // A missing column is a typed null literal. Keep its empty extrema so
    // concatenating it with a projected column can retain the latter's bounds.
    let min = Min.bind(NumericalAggregateOpts::skip_nans());
    if min.state_dtype(scalar.dtype()).is_some() {
        let value = if is_nan || row_count == 0 {
            Scalar::null(scalar.dtype().as_nullable())
        } else {
            scalar.clone().into_nullable()
        };
        stats.push(AggregateStat::from_value(
            min,
            Precision::exact(value.clone()),
        ));
        stats.push(AggregateStat::from_value(
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Precision::exact(value),
        ));
    }
    AggregateStats::new(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_preserves_mergeable_is_constant_state() -> VortexResult<()> {
        let session = VortexSession::empty();
        let mut ctx = session.create_execution_ctx();
        let agg = IsConstant.bind(EmptyOptions);
        let from = Scalar::from(7i32);
        let to = Scalar::from(7i64);
        let summarize =
            |scalar: &Scalar, ctx: &mut vortex_array::ExecutionCtx| -> VortexResult<_> {
                let mut acc = agg.accumulator(scalar.dtype())?;
                acc.accumulate(&ConstantArray::new(scalar.clone(), 2).into_array(), ctx)?;
                Ok(AggregateStats::new(vec![AggregateStat::from_accumulator(
                    agg.clone(),
                    &acc,
                )?]))
            };
        let input = summarize(&from, &mut ctx)?;
        let widened = cast_aggregate_stats(&input, from.dtype(), to.dtype()).unwrap();
        for other in [7i64, 9] {
            let right = summarize(&Scalar::from(other), &mut ctx)?;
            let merged = widened.merge_partials(&right, to.dtype())?;
            assert_eq!(merged.get(&agg), Precision::exact(Scalar::from(other == 7)));
        }
        Ok(())
    }

    #[test]
    fn missing_column_keeps_the_other_partitions_projected_bounds() -> VortexResult<()> {
        let scalar = Scalar::from(7i32).into_nullable();
        let dtype = scalar.dtype();
        let projected = inexact_bounds(constant_aggregate_stats(&scalar, 3));
        let missing = constant_aggregate_stats(&Scalar::null(dtype.clone()), 2);
        for merged in [
            projected.merge_partials(&missing, dtype)?,
            missing.merge_partials(&projected, dtype)?,
        ] {
            for bound in [
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Max.bind(NumericalAggregateOpts::skip_nans()),
            ] {
                assert_eq!(merged.get(&bound), Precision::inexact(scalar.clone()));
            }
            assert!(merged.get(&NullCount.bind(EmptyOptions)).is_absent());
        }
        Ok(())
    }
}
