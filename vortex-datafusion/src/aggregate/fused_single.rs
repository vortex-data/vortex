// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused dictionary-aware execution for single-key `GROUP BY k0` with `MIN`/`MAX`
//! aggregates over Vortex V2 scans, with optional Top-K and dynamic cutoff pushdown.
//!
//! Replaces the three-operator subtree:
//!
//! ```text
//! AggregateExec(FinalPartitioned, gby=[k0], aggr=[min/max...])
//!   RepartitionExec(Hash([k0], N))
//!     VortexPartialAggregateExec(SingleUtf8)
//! ```
//!
//! Eliminates `RepartitionExec` string hashing/taking and DataFusion's `GroupValuesBytesView`
//! by accumulating `MIN`/`MAX` in dictionary code space, hashing each active dictionary entry
//! once, streaming contiguous per-shard byte chunks to flat 64-byte cache-line-aligned
//! inline-key open-addressing tables, and (when a Top-K `SortExec` sits above) emitting only
//! each shard's Top-K rows (plus pushing a dynamic zone-map cutoff for `ORDER BY MIN ASC` /
//! `MAX DESC`).

#![expect(
    clippy::cast_possible_truncation,
    reason = "integer dictionary code dispatch and hash-table indexing truncate across 64-bit targets"
)]

use std::cmp::Ordering;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering as AtomicOrdering;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::StringArray;
use arrow_array::StringViewArray;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_schema::DataType;
use arrow_schema::SchemaRef;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::exec_datafusion_err;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_expr::Operator as DFOperator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::aggregates::AggregateMode;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;
use futures::stream;
use parking_lot::Mutex;
use tokio::sync::Barrier;
use tokio::sync::Notify;
use tokio::sync::mpsc;
use vortex::array::AnyCanonical;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::aggregate_fn::AggregateFnVTableExt;
use vortex::array::aggregate_fn::EmptyOptions;
use vortex::array::aggregate_fn::NumericalAggregateOpts;
use vortex::array::aggregate_fn::fns::max::Max as MaxAgg;
use vortex::array::aggregate_fn::fns::min::Min as MinAgg;
use vortex::array::aggregate_fn::fns::null_count::NullCount as NullCountAgg;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Filter;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::Slice;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::chunked::ChunkedArrayExt;
use vortex::array::arrays::filter::FilterArraySlotsExt;
use vortex::array::arrays::slice::SliceArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::match_each_integer_ptype;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::DType;
use vortex::dtype::FieldPath;
use vortex::dtype::PType;
use vortex::expr::Expression;
use vortex::functions::variant_get::VariantGet;
use vortex::functions::variant_get::VariantPathElement;
use vortex::layout::scan::v2::partition_row_range;
use vortex::mask::Mask;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex_utils::aliases::hash_map::HashMap;

use super::AggSpec;
use super::GroupPlan;
use super::SingleSlot;
use super::VortexPartialAggregateExec;
use super::accumulate_single_slots_direct;
use super::append_agg_columns_from_slots;
use super::arrow_str_at;
use super::execute_arrow_dt;
use super::execute_i64_aggs;
use super::fused_distinct::bytes_eq_fast;
use super::fused_distinct::hash_bytes_64;
use super::fused_distinct::shard_for_hash;
use super::match_column_opt;
use super::merge_single_slot;
use super::try_unwrap_dict;
use crate::VortexSource;
use crate::persistent::opener::ScanChunk;
use crate::persistent::opener::VortexOpener;

const PREFETCH_BATCH: usize = 16;
const MAX_PUSHED_TOP_K: usize = 1024;
const INLINE_KEY_CAP: usize = 36;
const SHARD_FLUSH_THRESHOLD: usize = 1024;

/// Primary sort score computed from a group's `i64` aggregate values.
#[derive(Debug, Clone, Copy)]
enum TopKExpr {
    /// Direct reference to `aggs[agg_idx]` (e.g., `ORDER BY MIN(time_us) ASC`).
    Agg { agg_idx: usize },
    /// `aggs[lhs_idx] / lhs_div - aggs[rhs_idx] / rhs_div` (e.g., `MAX/1000 - MIN/1000`).
    ScaledDiff {
        lhs_idx: usize,
        lhs_div: i64,
        rhs_idx: usize,
        rhs_div: i64,
    },
}

impl TopKExpr {
    #[inline]
    fn eval(&self, valid_mask: u32, v0: i64, v1: i64) -> Option<i64> {
        let get = |idx: usize| -> Option<i64> {
            let bit = 1u32 << idx;
            if valid_mask & bit == 0 {
                None
            } else if idx == 0 {
                Some(v0)
            } else {
                Some(v1)
            }
        };
        match *self {
            Self::Agg { agg_idx } => get(agg_idx),
            Self::ScaledDiff {
                lhs_idx,
                lhs_div,
                rhs_idx,
                rhs_div,
            } => {
                let lhs = get(lhs_idx)?;
                let rhs = get(rhs_idx)?;
                let q0 = if lhs_div == 1 {
                    lhs
                } else {
                    lhs.checked_div(lhs_div)?
                };
                let q1 = if rhs_div == 1 {
                    rhs
                } else {
                    rhs.checked_div(rhs_div)?
                };
                q0.checked_sub(q1)
            }
        }
    }
}

/// Per-shard Top-K pruning specification pushed down from an ancestor `SortExec(fetch=K)`.
#[derive(Debug, Clone)]
struct TopKSpec {
    fetch: usize,
    primary: TopKExpr,
    primary_desc: bool,
    primary_nulls_first: bool,
    /// Optional secondary tie-breaker on the group key (`col 0`): `(descending, nulls_first)`.
    key_tiebreak: Option<(bool, bool)>,
}

/// Fast single-column accumulation shape when all aggregates read the same `i64` column.
#[derive(Debug, Clone, Copy)]
enum SameColMode {
    /// `[Min(col_idx)]`
    MinOnly { col_idx: usize },
    /// `[Max(col_idx)]`
    MaxOnly { col_idx: usize },
    /// `[Min(col_idx), Max(col_idx)]`
    MinMax { col_idx: usize },
    /// `[Max(col_idx), Min(col_idx)]`
    MaxMin { col_idx: usize },
}

impl SameColMode {
    fn from_aggs(aggs: &[AggSpec]) -> Option<Self> {
        match aggs {
            [AggSpec::MinI64 { col_idx, .. }] => Some(Self::MinOnly { col_idx: *col_idx }),
            [AggSpec::MaxI64 { col_idx, .. }] => Some(Self::MaxOnly { col_idx: *col_idx }),
            [
                AggSpec::MinI64 { col_idx: c0, .. },
                AggSpec::MaxI64 { col_idx: c1, .. },
            ] if c0 == c1 => Some(Self::MinMax { col_idx: *c0 }),
            [
                AggSpec::MaxI64 { col_idx: c0, .. },
                AggSpec::MinI64 { col_idx: c1, .. },
            ] if c0 == c1 => Some(Self::MaxMin { col_idx: *c0 }),
            _ => None,
        }
    }

    #[inline]
    fn col_idx(self) -> usize {
        match self {
            Self::MinOnly { col_idx }
            | Self::MaxOnly { col_idx }
            | Self::MinMax { col_idx }
            | Self::MaxMin { col_idx } => col_idx,
        }
    }

    #[inline]
    fn unpack(self, min: i64, max: i64, has_val: bool) -> (u32, i64, i64) {
        if !has_val {
            return (0, 0, 0);
        }
        match self {
            Self::MinOnly { .. } => (1, min, 0),
            Self::MaxOnly { .. } => (1, max, 0),
            Self::MinMax { .. } => (3, min, max),
            Self::MaxMin { .. } => (3, max, min),
        }
    }
}

/// Fused Vortex scan + sharded single-key aggregation for high-cardinality `GROUP BY k0` with
/// `MIN`/`MAX` aggregates.
pub struct VortexFusedSingleAggExec {
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
    col_idx: usize,
    output_type: DataType,
    aggs: Vec<AggSpec>,
    num_scanners: usize,
    num_shards: usize,
    total_files: usize,
    top_k: Option<TopKSpec>,
    active_run: Mutex<Option<Arc<FusedSingleRun>>>,
}

impl fmt::Debug for VortexFusedSingleAggExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexFusedSingleAggExec")
            .field("col_idx", &self.col_idx)
            .field("aggs", &self.aggs)
            .field("num_scanners", &self.num_scanners)
            .field("num_shards", &self.num_shards)
            .field("top_k", &self.top_k)
            .finish()
    }
}

impl VortexFusedSingleAggExec {
    /// Attempts to fuse a `FinalPartitioned` [`AggregateExec`] above a `RepartitionExec` above a
    /// [`VortexPartialAggregateExec`] with [`GroupPlan::SingleUtf8`] containing 1–2 `MIN`/`MAX`
    /// aggregates.
    pub fn try_from_aggregate(
        final_agg: &AggregateExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if *final_agg.mode() != AggregateMode::FinalPartitioned
            || !final_agg.group_expr().is_single()
            || final_agg.limit_options().is_some()
            || !final_agg.dynamic_expressions_produced().is_empty()
            || !final_agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(repart) = final_agg.input().downcast_ref::<RepartitionExec>() else {
            return Ok(None);
        };
        let Some(partial) = repart.input().downcast_ref::<VortexPartialAggregateExec>() else {
            return Ok(None);
        };
        let GroupPlan::SingleUtf8 {
            col_idx,
            output_type,
            aggs,
        } = &partial.plan
        else {
            return Ok(None);
        };

        // Only fuse high-cardinality MIN/MAX queries (1–2 MIN/MAX aggregates, no COUNT(*), e.g.
        // Q3/Q4).
        if aggs.is_empty() || aggs.len() > 2 || aggs.iter().any(|a| matches!(a, AggSpec::CountAll))
        {
            return Ok(None);
        }

        // Verify final_agg groups on column 0 and has matching aggregate count/types.
        let gby = final_agg.group_expr().expr();
        if gby.len() != 1 || match_column_opt(gby[0].0.as_ref()) != Some(0) {
            return Ok(None);
        }
        let final_schema = final_agg.schema();
        if final_schema.fields().len() != 1 + aggs.len()
            || final_schema.field(0).data_type() != output_type
        {
            return Ok(None);
        }
        if final_agg.aggr_expr().len() != aggs.len() {
            return Ok(None);
        }
        for (idx, (df_aggr, spec)) in final_agg.aggr_expr().iter().zip(aggs.iter()).enumerate() {
            if df_aggr.is_distinct() || !df_aggr.order_bys().is_empty() {
                return Ok(None);
            }
            let out_dt = final_schema.field(1 + idx).data_type();
            let expected_name = match spec {
                AggSpec::CountAll => {
                    if *out_dt != DataType::Int64 {
                        return Ok(None);
                    }
                    "count"
                }
                AggSpec::MinI64 { output_type, .. } => {
                    if out_dt != output_type {
                        return Ok(None);
                    }
                    "min"
                }
                AggSpec::MaxI64 { output_type, .. } => {
                    if out_dt != output_type {
                        return Ok(None);
                    }
                    "max"
                }
            };
            if df_aggr.fun().name() != expected_name {
                return Ok(None);
            }
        }

        let num_scanners = partial.file_scan_config.file_groups.len();
        let num_shards = final_agg.properties().partitioning.partition_count();
        if num_shards == 0 || num_scanners > num_shards {
            return Ok(None);
        }
        let total_files: usize = partial
            .file_scan_config
            .file_groups
            .iter()
            .map(|fg| fg.files().len())
            .sum();

        Ok(Some(Arc::new(Self {
            schema: final_schema,
            properties: Arc::clone(final_agg.properties()),
            source_exec: Arc::clone(&partial.source_exec),
            file_scan_config: Arc::clone(&partial.file_scan_config),
            vortex_source: Arc::clone(&partial.vortex_source),
            col_idx: *col_idx,
            output_type: output_type.clone(),
            aggs: aggs.clone(),
            num_scanners,
            num_shards,
            total_files,
            top_k: None,
            active_run: Mutex::new(None),
        })))
    }

    /// Attempts to push per-partition Top-K pruning from a `SortExec(fetch=K)` (optionally separated
    /// by a `ProjectionExec`) down into a child [`VortexFusedSingleAggExec`].
    ///
    /// Keeps the `ProjectionExec` and `SortExec` intact above so output schemas and ordering remain
    /// unchanged while each shard emits at most `K` rows instead of full group cardinality.
    pub fn try_push_top_k(sort: &SortExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(fetch) = sort.fetch() else {
            return Ok(None);
        };
        if fetch == 0 || fetch > MAX_PUSHED_TOP_K {
            return Ok(None);
        }
        let sort_exprs = sort.expr();
        if sort_exprs.is_empty() || sort_exprs.len() > 2 {
            return Ok(None);
        }

        let (proj_opt, fused) =
            if let Some(fused) = sort.input().downcast_ref::<VortexFusedSingleAggExec>() {
                (None, fused)
            } else if let Some(proj) = sort.input().downcast_ref::<ProjectionExec>()
                && let Some(fused) = proj.input().downcast_ref::<VortexFusedSingleAggExec>()
            {
                (Some(proj), fused)
            } else {
                return Ok(None);
            };

        if fused.top_k.is_some() {
            return Ok(None);
        }

        // Resolve sort expressions through optional ProjectionExec back to fused's output columns.
        let resolve = |expr: &Arc<dyn PhysicalExpr>| -> Option<Arc<dyn PhysicalExpr>> {
            match proj_opt {
                None => Some(Arc::clone(expr)),
                Some(proj) => {
                    let idx = match_column_opt(expr.as_ref())?;
                    proj.expr().get(idx).map(|p| Arc::clone(&p.expr))
                }
            }
        };

        let primary_sort = &sort_exprs[0];
        let Some(primary_resolved) = resolve(&primary_sort.expr) else {
            return Ok(None);
        };
        let Some(primary) = parse_top_k_expr(primary_resolved.as_ref(), fused.aggs.len()) else {
            return Ok(None);
        };

        let key_tiebreak = if sort_exprs.len() == 2 {
            let sec = &sort_exprs[1];
            let Some(sec_resolved) = resolve(&sec.expr) else {
                return Ok(None);
            };
            if match_column_opt(sec_resolved.as_ref()) != Some(0) {
                return Ok(None);
            }
            Some((sec.options.descending, sec.options.nulls_first))
        } else {
            None
        };

        let spec = TopKSpec {
            fetch,
            primary,
            primary_desc: primary_sort.options.descending,
            primary_nulls_first: primary_sort.options.nulls_first,
            key_tiebreak,
        };

        let new_fused: Arc<dyn ExecutionPlan> = Arc::new(Self {
            schema: Arc::clone(&fused.schema),
            properties: Arc::clone(&fused.properties),
            source_exec: Arc::clone(&fused.source_exec),
            file_scan_config: Arc::clone(&fused.file_scan_config),
            vortex_source: Arc::clone(&fused.vortex_source),
            col_idx: fused.col_idx,
            output_type: fused.output_type.clone(),
            aggs: fused.aggs.clone(),
            num_scanners: fused.num_scanners,
            num_shards: fused.num_shards,
            total_files: fused.total_files,
            top_k: Some(spec),
            active_run: Mutex::new(None),
        });

        let new_sort_child = match proj_opt {
            None => new_fused,
            Some(proj) => Arc::new(ProjectionExec::try_new(proj.expr().to_vec(), new_fused)?),
        };
        let new_sort: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(sort.expr().clone(), new_sort_child)
                .with_fetch(sort.fetch())
                .with_preserve_partitioning(sort.preserve_partitioning()),
        );
        Ok(Some(new_sort))
    }

    /// Returns `(agg_col_idx, is_max)` if dynamic Top-K range pruning is mathematically exact for
    /// this plan (`ORDER BY MIN(col) ASC NULLS LAST LIMIT K` or `ORDER BY MAX(col) DESC NULLS LAST
    /// LIMIT K`).
    fn dynamic_cutoff_config(&self) -> Option<(usize, bool)> {
        let spec = self.top_k.as_ref()?;
        if spec.primary_nulls_first {
            return None;
        }
        let TopKExpr::Agg { agg_idx } = spec.primary else {
            return None;
        };
        match (&self.aggs.get(agg_idx)?, spec.primary_desc) {
            (AggSpec::MinI64 { col_idx, .. }, false) => Some((*col_idx, false)),
            (AggSpec::MaxI64 { col_idx, .. }, true) => Some((*col_idx, true)),
            _ => None,
        }
    }

    /// Returns file-level zone-map bound pruning configuration when mathematically exact for this
    /// Top-K plan.
    fn bound_prune_mode(&self) -> Option<BoundPruneMode> {
        let spec = self.top_k.as_ref()?;
        if spec.primary_nulls_first {
            return None;
        }
        if let Some((col_idx, is_max)) = self.dynamic_cutoff_config()
            && self.total_files >= 2
        {
            return Some(BoundPruneMode::SingleExtreme { col_idx, is_max });
        }
        if let TopKExpr::ScaledDiff {
            lhs_idx,
            lhs_div,
            rhs_idx,
            rhs_div,
        } = spec.primary
            && spec.primary_desc
            && lhs_div == rhs_div
            && lhs_div > 0
            && self.total_files >= 3
            && let (
                Some(AggSpec::MaxI64 { col_idx: c_max, .. }),
                Some(AggSpec::MinI64 { col_idx: c_min, .. }),
            ) = (self.aggs.get(lhs_idx), self.aggs.get(rhs_idx))
            && c_max == c_min
        {
            return Some(BoundPruneMode::Span {
                col_idx: *c_max,
                divisor: lhs_div,
            });
        }
        None
    }
}

/// Exact file-level zone-map bound pruning mode for multi-file Top-K plans.
#[derive(Debug, Clone, Copy)]
enum BoundPruneMode {
    /// `ORDER BY MIN(col) ASC NULLS LAST LIMIT K` or `ORDER BY MAX(col) DESC NULLS LAST LIMIT K`.
    SingleExtreme { col_idx: usize, is_max: bool },
    /// `ORDER BY MAX(col) / divisor - MIN(col) / divisor DESC NULLS LAST LIMIT K` (`divisor > 0`).
    Span { col_idx: usize, divisor: i64 },
}

impl BoundPruneMode {
    fn col_idx(self) -> usize {
        match self {
            Self::SingleExtreme { col_idx, .. } | Self::Span { col_idx, .. } => col_idx,
        }
    }
}

fn parse_top_k_expr(expr: &dyn PhysicalExpr, num_aggs: usize) -> Option<TopKExpr> {
    if let Some(col_idx) = match_column_opt(expr)
        && col_idx >= 1
        && col_idx <= num_aggs
    {
        return Some(TopKExpr::Agg {
            agg_idx: col_idx - 1,
        });
    }
    if let Some(bin) = expr.downcast_ref::<df_expr::BinaryExpr>()
        && *bin.op() == DFOperator::Minus
    {
        let (lhs_idx, lhs_div) = parse_agg_or_div_i64(bin.left().as_ref(), num_aggs)?;
        let (rhs_idx, rhs_div) = parse_agg_or_div_i64(bin.right().as_ref(), num_aggs)?;
        return Some(TopKExpr::ScaledDiff {
            lhs_idx,
            lhs_div,
            rhs_idx,
            rhs_div,
        });
    }
    None
}

fn parse_agg_or_div_i64(expr: &dyn PhysicalExpr, num_aggs: usize) -> Option<(usize, i64)> {
    if let Some(col_idx) = match_column_opt(expr)
        && col_idx >= 1
        && col_idx <= num_aggs
    {
        return Some((col_idx - 1, 1));
    }
    let bin = expr.downcast_ref::<df_expr::BinaryExpr>()?;
    if *bin.op() != DFOperator::Divide {
        return None;
    }
    let col_idx = match_column_opt(bin.left().as_ref())?;
    if col_idx < 1 || col_idx > num_aggs {
        return None;
    }
    let lit = bin.right().downcast_ref::<df_expr::Literal>()?;
    let div = match lit.value() {
        ScalarValue::Int64(Some(v)) if *v != 0 => *v,
        ScalarValue::Int32(Some(v)) if *v != 0 => i64::from(*v),
        _ => return None,
    };
    Some((col_idx - 1, div))
}

impl DisplayAs for VortexFusedSingleAggExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                if let Some(tk) = &self.top_k {
                    write!(
                        f,
                        "VortexFusedSingleAggExec: col={}, aggs={}, scanners={}, shards={}, top_k={}",
                        self.col_idx,
                        self.aggs.len(),
                        self.num_scanners,
                        self.num_shards,
                        tk.fetch
                    )
                } else {
                    write!(
                        f,
                        "VortexFusedSingleAggExec: col={}, aggs={}, scanners={}, shards={}",
                        self.col_idx,
                        self.aggs.len(),
                        self.num_scanners,
                        self.num_shards
                    )
                }
            }
        }
    }
}

impl ExecutionPlan for VortexFusedSingleAggExec {
    fn name(&self) -> &'static str {
        "VortexFusedSingleAggExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        self.source_exec.apply_expressions(f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(exec_datafusion_err!(
                "VortexFusedSingleAggExec expects 0 children, got {}",
                children.len()
            ));
        }
        Ok(self)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        self.source_exec.metrics()
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let dynamic_cfg = self.dynamic_cutoff_config();
        let prune_mode = self.bound_prune_mode();
        let (run, tx_opt, rx, dynamic_cutoff) = {
            let mut guard = self.active_run.lock();
            let run = Arc::clone(guard.get_or_insert_with(|| {
                let cutoff = dynamic_cfg.map(|(agg_col_idx, is_max)| {
                    let fetch = self.top_k.as_ref().map_or(1, |tk| tk.fetch);
                    let col_expr = self
                        .vortex_source
                        .projection
                        .as_ref()
                        .get(agg_col_idx)
                        .map(|p| Arc::clone(&p.expr));
                    Arc::new(DynamicTopKCutoff::new(fetch, is_max, col_expr))
                });
                Arc::new(FusedSingleRun::new(
                    self.num_scanners,
                    self.num_shards,
                    cutoff,
                ))
            }));
            let tx_opt = if partition < self.num_scanners {
                Some(run.take_scanner_senders(partition)?)
            } else {
                None
            };
            let rx = run.take_shard_receiver(partition)?;
            let cutoff = run.dynamic_cutoff.clone();
            if run.mark_claimed() == self.num_shards {
                *guard = None;
            }
            (run, tx_opt, rx, cutoff)
        };

        let scanner_setup = if let Some(txs) = tx_opt {
            let object_store = context
                .runtime_env()
                .object_store(&self.file_scan_config.object_store_url)?;
            let mut opener = self.vortex_source.create_vortex_opener(
                object_store,
                &self.file_scan_config,
                partition,
            )?;
            if let Some(dyn_expr) = dynamic_cutoff
                .as_ref()
                .and_then(|dc| dc.dynamic_filter_expr())
            {
                opener.filter = Some(match opener.filter.take() {
                    Some(existing) => Arc::new(df_expr::BinaryExpr::new(
                        existing,
                        DFOperator::And,
                        dyn_expr,
                    )),
                    None => dyn_expr,
                });
            }
            let files: Vec<PartitionedFile> = self
                .file_scan_config
                .file_groups
                .get(partition)
                .map(|fg| fg.files().to_vec())
                .unwrap_or_default();
            let ctx = self.vortex_source.session.create_execution_ctx();
            Some((opener, files, ctx, txs))
        } else {
            None
        };

        let col_idx = self.col_idx;
        let output_type = self.output_type.clone();
        let aggs = self.aggs.clone();
        let aggs_consumer = self.aggs.clone();
        let aggs_out = self.aggs.clone();
        let schema = Arc::clone(&self.schema);
        let num_scanners = self.num_scanners;
        let num_shards = self.num_shards;
        let total_files = self.total_files;
        let top_k = self.top_k.clone();
        let top_k_consumer = self.top_k.clone();
        let run_scan = Arc::clone(&run);
        let run_consume = Arc::clone(&run);

        let initial_cap = if prune_mode.is_some() || dynamic_cutoff.is_some() {
            2_048
        } else if total_files > 20 {
            65_536
        } else if total_files > 2 {
            16_384
        } else {
            4_096
        };

        let fut = async move {
            let scan_fut = async {
                if let Some((opener, files, mut ctx, txs)) = scanner_setup {
                    let mut scanner = SingleScannerState::new(
                        col_idx,
                        output_type.clone(),
                        aggs,
                        num_shards,
                        txs,
                        dynamic_cutoff.clone(),
                    );

                    match prune_mode {
                        None => {
                            for file in files {
                                scan_single_file(&opener, file, &mut scanner, &mut ctx).await?;
                            }
                        }
                        Some(mode) => {
                            // Step 1: Probe exact footer [min, max] bounds for assigned files in
                            // parallel across all scanners.
                            let probe_col = mode.col_idx();
                            let mut local_probed = Vec::with_capacity(files.len());
                            for file in files {
                                let bounds = read_i64_col_bounds(&opener, &file, probe_col)
                                    .await
                                    .ok()
                                    .flatten();
                                local_probed.push(ProbedFile { file, bounds });
                            }
                            run_scan.record_probed(local_probed);
                            let is_leader = run_scan.probe_barrier.wait().await.is_leader();
                            if is_leader {
                                run_scan.plan_waves(mode);
                            }
                            run_scan.plan_barrier.wait().await;

                            match mode {
                                BoundPruneMode::SingleExtreme { is_max, .. } => {
                                    // Wave 1: scan the first extreme file (plus any unbounded
                                    // files) to establish an exact tight cutoff.
                                    while let Some(pf) = run_scan.pop_wave1() {
                                        scan_single_file(&opener, pf.file, &mut scanner, &mut ctx)
                                            .await?;
                                    }
                                    run_scan.wave1_scan_barrier.wait().await;

                                    // Wave 2: drain remaining files, skipping any whose footer
                                    // bounds prove no row can enter the Top-K.
                                    while let Some(pf) = run_scan.pop_wave2() {
                                        if let Some(dc) = &dynamic_cutoff
                                            && let Some(cutoff) = dc.current()
                                            && pf.pruned_by_single_cutoff(cutoff, is_max)
                                        {
                                            continue;
                                        }
                                        scan_single_file(&opener, pf.file, &mut scanner, &mut ctx)
                                            .await?;
                                    }
                                }
                                BoundPruneMode::Span { .. } => {
                                    // Wave 1: scan the 2 extreme boundary files (min and max)
                                    // in parallel, flush to shards, and synchronize to compute
                                    // the exact global K-th span S_K across all shards.
                                    while let Some(pf) = run_scan.pop_wave1() {
                                        scan_single_file(&opener, pf.file, &mut scanner, &mut ctx)
                                            .await?;
                                    }
                                    let use_wave_barrier = run_scan.span_wave_active();
                                    if use_wave_barrier {
                                        scanner.flush_wave1(&mut ctx)?;
                                        let notified = run_scan.wave1_ready.notified();
                                        if !run_scan.wave1_ready_flag.load(AtomicOrdering::Acquire)
                                        {
                                            notified.await;
                                        }
                                    }

                                    // Wave 2: skip any middle file whose entire range lies
                                    // strictly inside the dead zone (Q_max - S_K, Q_min + S_K).
                                    let span_dead_zone = run_scan.span_dead_zone();
                                    while let Some(pf) = run_scan.pop_wave2() {
                                        if let Some((div, lo_keep, hi_keep)) = span_dead_zone
                                            && pf.pruned_by_span_dead_zone(div, lo_keep, hi_keep)
                                        {
                                            continue;
                                        }
                                        scan_single_file(&opener, pf.file, &mut scanner, &mut ctx)
                                            .await?;
                                    }
                                }
                            }
                        }
                    }
                    scanner.finish(&mut ctx)?;
                }
                Ok::<(), DataFusionError>(())
            };

            let consume_fut = async move {
                let mut rx = rx;
                let mut table = ShardSingleAggMap::new(initial_cap);
                let mut wave1_done_seen = 0usize;
                while let Some(msg) = rx.recv().await {
                    match msg {
                        SingleShardMsg::Chunk(chunk) => {
                            table.ingest_chunk(&chunk, &aggs_consumer);
                        }
                        SingleShardMsg::Wave1Done => {
                            wave1_done_seen += 1;
                            if wave1_done_seen == num_scanners {
                                if let Some(spec) = &top_k_consumer {
                                    let local_scores = table.collect_top_k_non_null_scores(spec);
                                    run_consume.report_wave1_shard_scores(
                                        local_scores,
                                        spec.fetch,
                                        num_shards,
                                    );
                                } else {
                                    run_consume.report_wave1_shard_scores(
                                        Vec::new(),
                                        1,
                                        num_shards,
                                    );
                                }
                            }
                        }
                    }
                }
                Ok::<ShardSingleAggMap, DataFusionError>(table)
            };

            let ((), table) = tokio::try_join!(scan_fut, consume_fut)?;
            let batch_opt = match &top_k {
                Some(spec) => {
                    table.into_record_batch_top_k(spec, &output_type, &aggs_out, &schema)?
                }
                None => table.into_record_batch(&output_type, &aggs_out, &schema)?,
            };
            let batches: Vec<DFResult<RecordBatch>> = batch_opt.into_iter().map(Ok).collect();
            Ok::<_, DataFusionError>(stream::iter(batches))
        };

        let s = stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            s,
        )))
    }
}

/// Exact non-null `i64` range of a projected column within a file, resolved from footer
/// `FileStatistics` or `FileStatsLayout` segments without reading data or zone segments.
#[derive(Debug, Clone, Copy)]
enum FileI64Bounds {
    /// Every row in the file is null (or the file has zero rows).
    Empty,
    /// Exact inclusive `[min, max]` over all non-null values in the file.
    Range { min: i64, max: i64 },
}

async fn read_i64_col_bounds(
    opener: &VortexOpener,
    file: &PartitionedFile,
    col_idx: usize,
) -> DFResult<Option<FileI64Bounds>> {
    if !opener.scan_v2
        || opener.limit.is_some()
        || !opener.table_schema.table_partition_cols().is_empty()
        || !opener.projection_pushdown
    {
        return Ok(None);
    }
    let Some(proj_expr) = opener.projection.as_ref().get(col_idx) else {
        return Ok(None);
    };

    let vxf = opener.open_vortex_file(file).await?;
    let row_count = vxf.row_count();
    if row_count == 0 {
        return Ok(Some(FileI64Bounds::Empty));
    }

    let row_range = match &file.range {
        Some(range) => {
            let byte_range = Range {
                start: u64::try_from(range.start)
                    .map_err(|_| exec_datafusion_err!("Vortex file range start is negative"))?,
                end: u64::try_from(range.end)
                    .map_err(|_| exec_datafusion_err!("Vortex file range end is negative"))?,
            };
            let rows = partition_row_range(byte_range, file.object_meta.size, row_count);
            if rows.is_empty() {
                return Ok(Some(FileI64Bounds::Empty));
            }
            rows
        }
        None => 0..row_count,
    };

    // File-level statistics cover the whole file; decline partial byte-range splits.
    if row_range != (0..row_count) {
        return Ok(None);
    }

    let unified_file_schema = Arc::clone(opener.table_schema.file_schema());
    let this_file_schema = opener.file_physical_schema(file, &vxf)?;

    let expr_adapter = opener
        .expr_adapter_factory
        .create(unified_file_schema, Arc::clone(&this_file_schema))?;
    let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
    let adapted = simplifier.simplify(expr_adapter.rewrite(Arc::clone(&proj_expr.expr))?)?;
    let Ok(Some(vortex_expr)) = opener
        .expression_converter
        .try_convert(&adapted, &this_file_schema)
    else {
        return Ok(None);
    };

    let Some(field_path) = extract_i64_stats_path(&vortex_expr) else {
        return Ok(None);
    };
    let Some((aggregates, field_dtype)) = vxf.field_stats(&field_path).await.ok().flatten() else {
        return Ok(None);
    };
    if !matches!(field_dtype, DType::Primitive(PType::I64, _)) {
        return Ok(None);
    }

    let min_agg = MinAgg.bind(NumericalAggregateOpts::skip_nans());
    let max_agg = MaxAgg.bind(NumericalAggregateOpts::skip_nans());
    let min_val = aggregates
        .get(&min_agg)
        .as_exact()
        .and_then(|s| s.as_primitive().as_::<i64>());
    let max_val = aggregates
        .get(&max_agg)
        .as_exact()
        .and_then(|s| s.as_primitive().as_::<i64>());
    if let (Some(min), Some(max)) = (min_val, max_val) {
        return Ok(Some(FileI64Bounds::Range { min, max }));
    }

    let null_count_agg = NullCountAgg.bind(EmptyOptions);
    if aggregates
        .get(&null_count_agg)
        .as_exact()
        .and_then(|s| s.as_primitive().as_::<u64>())
        == Some(row_count)
    {
        return Ok(Some(FileI64Bounds::Empty));
    }

    Ok(None)
}

/// Resolves a rooted struct / shredded-Variant `i64` column expression to its stats [`FieldPath`].
fn extract_i64_stats_path(expr: &Expression) -> Option<FieldPath> {
    let mut rev_names = Vec::new();
    let mut cur = expr;
    loop {
        if cur.is_root() {
            rev_names.reverse();
            let mut path = FieldPath::root();
            for name in rev_names {
                path = path.push(name);
            }
            return Some(path);
        }
        let scalar_fn = cur.as_scalar()?;
        if let Some(field_name) = scalar_fn.as_opt::<GetItem>() {
            rev_names.push(field_name.clone());
            cur = cur.child(0);
            continue;
        }
        if let Some(opts) = scalar_fn.as_opt::<VariantGet>() {
            if !matches!(opts.dtype(), Some(DType::Primitive(PType::I64, _))) {
                return None;
            }
            for elem in opts.path().elements().iter().rev() {
                match elem {
                    VariantPathElement::Field(name) => rev_names.push(name.clone()),
                    VariantPathElement::Index(_) => return None,
                }
            }
            cur = cur.child(0);
            continue;
        }
        if let Some(target_dt) = scalar_fn.as_opt::<Cast>()
            && matches!(target_dt, DType::Primitive(PType::I64, _))
        {
            cur = cur.child(0);
            continue;
        }
        return None;
    }
}

async fn scan_single_file(
    opener: &VortexOpener,
    file: PartitionedFile,
    scanner: &mut SingleScannerState,
    ctx: &mut ExecutionCtx,
) -> DFResult<()> {
    let mut file_stream = opener.open_vortex_chunks(file)?.await?;
    while let Some(chunk) = file_stream.try_next().await? {
        match chunk {
            ScanChunk::Vortex {
                chunk,
                column_indices,
            } => {
                scanner.ingest_vortex(chunk, &column_indices, ctx)?;
            }
            ScanChunk::Arrow(batch) => {
                scanner.ingest_arrow(&batch)?;
            }
        }
    }
    Ok(())
}

/// Shared exact cutoff tracker for `GROUP BY k ORDER BY MIN(x) ASC NULLS LAST LIMIT K`
/// (or `ORDER BY MAX(x) DESC NULLS LAST LIMIT K`).
///
/// Tracks the `K` distinct keys with the best observed `x` values and publishes the `K`-th value
/// into an atomic bound (and optional DataFusion [`DynamicFilterPhysicalExpr`]). Any row strictly
/// worse than the published bound can never affect the global Top-K result (ties are retained via
/// `<=` / `>=`).
struct DynamicTopKCutoff {
    fetch: usize,
    is_max: bool,
    has_cutoff: AtomicBool,
    cutoff: AtomicI64,
    inner: Mutex<Vec<(Option<Vec<u8>>, i64)>>,
    df_filter: Option<(
        Arc<df_expr::DynamicFilterPhysicalExpr>,
        Arc<dyn PhysicalExpr>,
    )>,
}

impl DynamicTopKCutoff {
    fn new(fetch: usize, is_max: bool, col_expr: Option<Arc<dyn PhysicalExpr>>) -> Self {
        let df_filter = col_expr.map(|expr| {
            let filter = Arc::new(df_expr::DynamicFilterPhysicalExpr::new(
                vec![Arc::clone(&expr)],
                df_expr::lit(true),
            ));
            (filter, expr)
        });
        Self {
            fetch,
            is_max,
            has_cutoff: AtomicBool::new(false),
            cutoff: AtomicI64::new(if is_max { i64::MIN } else { i64::MAX }),
            inner: Mutex::new(Vec::with_capacity(fetch + 1)),
            df_filter,
        }
    }

    fn dynamic_filter_expr(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.df_filter
            .as_ref()
            .map(|(f, _)| Arc::clone(f) as Arc<dyn PhysicalExpr>)
    }

    #[inline]
    fn current(&self) -> Option<i64> {
        self.has_cutoff
            .load(AtomicOrdering::Relaxed)
            .then(|| self.cutoff.load(AtomicOrdering::Relaxed))
    }

    #[inline]
    fn is_strictly_worse(&self, val: i64) -> bool {
        if let Some(c) = self.current() {
            if self.is_max { val < c } else { val > c }
        } else {
            false
        }
    }

    #[inline]
    fn might_improve(&self, val: i64) -> bool {
        if let Some(c) = self.current() {
            if self.is_max { val > c } else { val < c }
        } else {
            true
        }
    }

    fn observe(&self, key: Option<&[u8]>, val: i64) {
        if !self.might_improve(val) {
            return;
        }
        let mut entries = self.inner.lock();
        if entries.len() >= self.fetch {
            let worst = entries[self.fetch - 1].1;
            let improves = if self.is_max {
                val > worst
            } else {
                val < worst
            };
            if !improves {
                return;
            }
        }
        if let Some(existing) = entries.iter_mut().find(|(k, _)| k.as_deref() == key) {
            if self.is_max {
                if val > existing.1 {
                    existing.1 = val;
                }
            } else if val < existing.1 {
                existing.1 = val;
            }
        } else {
            entries.push((key.map(|b| b.to_vec()), val));
        }
        if self.is_max {
            entries.sort_unstable_by_key(|a| Reverse(a.1));
        } else {
            entries.sort_unstable_by_key(|a| a.1);
        }
        if entries.len() > self.fetch {
            entries.truncate(self.fetch);
        }
        if entries.len() == self.fetch {
            let new_cutoff = entries[self.fetch - 1].1;
            let prev_has = self.has_cutoff.load(AtomicOrdering::Relaxed);
            let prev_cutoff = self.cutoff.load(AtomicOrdering::Relaxed);
            self.cutoff.store(new_cutoff, AtomicOrdering::Relaxed);
            self.has_cutoff.store(true, AtomicOrdering::Release);
            if (!prev_has || new_cutoff != prev_cutoff)
                && let Some((df_filter, col_expr)) = &self.df_filter
            {
                let op = if self.is_max {
                    DFOperator::GtEq
                } else {
                    DFOperator::LtEq
                };
                drop(df_filter.update(Arc::new(df_expr::BinaryExpr::new(
                    Arc::clone(col_expr),
                    op,
                    df_expr::lit(new_cutoff),
                ))));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SingleShardEntry {
    hash: u64,
    offset: u32,
    len_and_mask: u32,
    v0: i64,
    v1: i64,
}

impl SingleShardEntry {
    #[inline]
    fn pack(hash: u64, offset: u32, len: u32, valid_mask: u32, v0: i64, v1: i64) -> Self {
        Self {
            hash,
            offset,
            len_and_mask: (len << 2) | (valid_mask & 0x3),
            v0,
            v1,
        }
    }

    #[inline]
    fn len(&self) -> u32 {
        self.len_and_mask >> 2
    }

    #[inline]
    fn valid_mask(&self) -> u32 {
        self.len_and_mask & 0x3
    }
}

struct SingleShardChunk {
    bytes: Vec<u8>,
    entries: Vec<SingleShardEntry>,
    null_slot: Option<SingleSlot>,
}

impl SingleShardChunk {
    fn with_cap(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap.saturating_mul(32)),
            entries: Vec::with_capacity(cap),
            null_slot: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.null_slot.is_none()
    }
}

enum SingleShardMsg {
    Chunk(SingleShardChunk),
    Wave1Done,
}

struct ProbedFile {
    file: PartitionedFile,
    bounds: Option<FileI64Bounds>,
}

impl ProbedFile {
    fn pruned_by_single_cutoff(&self, cutoff: i64, is_max: bool) -> bool {
        match self.bounds {
            Some(FileI64Bounds::Empty) => true,
            Some(FileI64Bounds::Range { min, max }) => {
                if is_max {
                    max < cutoff
                } else {
                    min > cutoff
                }
            }
            None => false,
        }
    }

    fn pruned_by_span_dead_zone(&self, div: i128, lo_keep: i128, hi_keep: i128) -> bool {
        match self.bounds {
            Some(FileI64Bounds::Empty) => true,
            Some(FileI64Bounds::Range { min, max }) => {
                let q_min = i128::from(min) / div;
                let q_max = i128::from(max) / div;
                q_min > lo_keep && q_max < hi_keep
            }
            None => false,
        }
    }
}

#[derive(Clone, Copy)]
struct SpanGlobalBounds {
    divisor: i128,
    q_min: i128,
    q_max: i128,
}

struct FusedSingleRun {
    scanner_senders: Vec<Mutex<Option<Vec<mpsc::UnboundedSender<SingleShardMsg>>>>>,
    shard_receivers: Vec<Mutex<Option<mpsc::UnboundedReceiver<SingleShardMsg>>>>,
    dynamic_cutoff: Option<Arc<DynamicTopKCutoff>>,
    probe_barrier: Barrier,
    plan_barrier: Barrier,
    wave1_scan_barrier: Barrier,
    probed_files: Mutex<Vec<ProbedFile>>,
    wave1_queue: Mutex<VecDeque<ProbedFile>>,
    wave2_queue: Mutex<VecDeque<ProbedFile>>,
    span_global: Mutex<Option<SpanGlobalBounds>>,
    span_wave_enabled: AtomicBool,
    wave1_scores: Mutex<Vec<i64>>,
    wave1_shards_done: AtomicUsize,
    wave1_span_cutoff: Mutex<Option<i64>>,
    wave1_ready_flag: AtomicBool,
    wave1_ready: Notify,
    claimed: Mutex<usize>,
}

impl FusedSingleRun {
    fn new(
        num_scanners: usize,
        num_shards: usize,
        dynamic_cutoff: Option<Arc<DynamicTopKCutoff>>,
    ) -> Self {
        let mut txs = Vec::with_capacity(num_shards);
        let mut rxs = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            let (tx, rx) = mpsc::unbounded_channel();
            txs.push(tx);
            rxs.push(Mutex::new(Some(rx)));
        }
        let mut scanner_senders = Vec::with_capacity(num_scanners);
        for _ in 0..num_scanners {
            scanner_senders.push(Mutex::new(Some(txs.clone())));
        }
        drop(txs);
        let barrier_n = num_scanners.max(1);
        Self {
            scanner_senders,
            shard_receivers: rxs,
            dynamic_cutoff,
            probe_barrier: Barrier::new(barrier_n),
            plan_barrier: Barrier::new(barrier_n),
            wave1_scan_barrier: Barrier::new(barrier_n),
            probed_files: Mutex::new(Vec::new()),
            wave1_queue: Mutex::new(VecDeque::new()),
            wave2_queue: Mutex::new(VecDeque::new()),
            span_global: Mutex::new(None),
            span_wave_enabled: AtomicBool::new(false),
            wave1_scores: Mutex::new(Vec::new()),
            wave1_shards_done: AtomicUsize::new(0),
            wave1_span_cutoff: Mutex::new(None),
            wave1_ready_flag: AtomicBool::new(false),
            wave1_ready: Notify::new(),
            claimed: Mutex::new(0),
        }
    }

    fn take_scanner_senders(
        &self,
        partition: usize,
    ) -> DFResult<Vec<mpsc::UnboundedSender<SingleShardMsg>>> {
        self.scanner_senders[partition]
            .lock()
            .take()
            .ok_or_else(|| exec_datafusion_err!("scanner partition {partition} already claimed"))
    }

    fn take_shard_receiver(
        &self,
        partition: usize,
    ) -> DFResult<mpsc::UnboundedReceiver<SingleShardMsg>> {
        self.shard_receivers[partition]
            .lock()
            .take()
            .ok_or_else(|| exec_datafusion_err!("shard partition {partition} already claimed"))
    }

    fn record_probed(&self, files: Vec<ProbedFile>) {
        self.probed_files.lock().extend(files);
    }

    fn plan_waves(&self, mode: BoundPruneMode) {
        let mut files = std::mem::take(&mut *self.probed_files.lock());
        if files.is_empty() {
            return;
        }
        let mut w1 = VecDeque::new();
        let mut w2 = VecDeque::new();

        match mode {
            BoundPruneMode::SingleExtreme { is_max, .. } => {
                // Place unbounded files first so they are never skipped, then sort bounded files
                // by their extreme bound (`min ASC` or `max DESC`), then all-null files last.
                files.sort_by(|a, b| {
                    let key = |pf: &ProbedFile| -> (u8, i64) {
                        match pf.bounds {
                            None => (0, 0),
                            Some(FileI64Bounds::Range { min, max }) => {
                                if is_max {
                                    (1, i64::MAX.saturating_sub(max))
                                } else {
                                    (1, min)
                                }
                            }
                            Some(FileI64Bounds::Empty) => (2, 0),
                        }
                    };
                    key(a).cmp(&key(b))
                });
                let mut iter = files.into_iter();
                for pf in &mut iter {
                    let is_unbounded = pf.bounds.is_none();
                    w1.push_back(pf);
                    if !is_unbounded {
                        break;
                    }
                }
                w2.extend(iter);
            }
            BoundPruneMode::Span { divisor, .. } => {
                // Span pruning requires exact bounds on every file to know global [Q_min, Q_max].
                let all_bounded = files.iter().all(|pf| pf.bounds.is_some());
                if !all_bounded {
                    w2.extend(files);
                } else {
                    let mut global_min = i64::MAX;
                    let mut global_max = i64::MIN;
                    let mut min_idx: Option<usize> = None;
                    let mut max_idx: Option<usize> = None;
                    for (i, pf) in files.iter().enumerate() {
                        if let Some(FileI64Bounds::Range { min, max }) = pf.bounds {
                            if min < global_min {
                                global_min = min;
                                min_idx = Some(i);
                            }
                            if max > global_max {
                                global_max = max;
                                max_idx = Some(i);
                            }
                        }
                    }
                    let total_span = i128::from(global_max) - i128::from(global_min);
                    let has_separation = total_span > 0
                        && files.iter().any(|pf| {
                            matches!(
                                pf.bounds,
                                Some(FileI64Bounds::Range { min, max })
                                    if (i128::from(max) - i128::from(min)) * 2 < total_span
                            )
                        });
                    if !has_separation || min_idx.is_none() || max_idx.is_none() {
                        w2.extend(files);
                    } else {
                        let lo_i = min_idx.unwrap_or(0);
                        let hi_i = max_idx.unwrap_or(0);
                        let d = i128::from(divisor);
                        *self.span_global.lock() = Some(SpanGlobalBounds {
                            divisor: d,
                            q_min: i128::from(global_min) / d,
                            q_max: i128::from(global_max) / d,
                        });
                        self.span_wave_enabled.store(true, AtomicOrdering::Release);
                        for (i, pf) in files.into_iter().enumerate() {
                            if i == lo_i || i == hi_i {
                                w1.push_back(pf);
                            } else {
                                w2.push_back(pf);
                            }
                        }
                    }
                }
            }
        }

        *self.wave1_queue.lock() = w1;
        *self.wave2_queue.lock() = w2;
    }

    fn pop_wave1(&self) -> Option<ProbedFile> {
        self.wave1_queue.lock().pop_front()
    }

    fn pop_wave2(&self) -> Option<ProbedFile> {
        self.wave2_queue.lock().pop_front()
    }

    fn span_wave_active(&self) -> bool {
        self.span_wave_enabled.load(AtomicOrdering::Acquire)
    }

    fn report_wave1_shard_scores(&self, scores: Vec<i64>, fetch: usize, num_shards: usize) {
        if !scores.is_empty() {
            self.wave1_scores.lock().extend(scores);
        }
        if self.wave1_shards_done.fetch_add(1, AtomicOrdering::AcqRel) + 1 == num_shards {
            let mut all = self.wave1_scores.lock();
            if all.len() >= fetch {
                all.sort_unstable_by(|a, b| b.cmp(a));
                *self.wave1_span_cutoff.lock() = Some(all[fetch - 1]);
            }
            drop(all);
            self.wave1_ready_flag.store(true, AtomicOrdering::Release);
            self.wave1_ready.notify_waiters();
        }
    }

    /// Returns `(divisor, lo_keep, hi_keep)` if Wave 1 established a non-empty dead zone
    /// `(lo_keep, hi_keep)` where any file strictly inside can be safely pruned.
    fn span_dead_zone(&self) -> Option<(i128, i128, i128)> {
        let g = (*self.span_global.lock())?;
        let sk = i128::from((*self.wave1_span_cutoff.lock())?);
        let lo_keep = g.q_max - sk;
        let hi_keep = g.q_min + sk;
        (lo_keep < hi_keep).then_some((g.divisor, lo_keep, hi_keep))
    }

    fn mark_claimed(&self) -> usize {
        let mut g = self.claimed.lock();
        *g += 1;
        *g
    }
}

/// Compact 16-byte local dictionary slot for single-column `MIN`/`MAX` accumulation.
///
/// Initialized to `(min = i64::MAX, max = i64::MIN)`: after any valid `i64` value `v` (including
/// `i64::MIN` or `i64::MAX`), `min <= v <= max` holds unconditionally.
#[derive(Clone, Copy)]
struct LocalMinMax {
    min: i64,
    max: i64,
}

impl LocalMinMax {
    const EMPTY: Self = Self {
        min: i64::MAX,
        max: i64::MIN,
    };

    #[inline]
    fn has_val(self) -> bool {
        self.min <= self.max
    }

    #[inline]
    fn update(&mut self, v: i64) {
        if v < self.min {
            self.min = v;
        }
        if v > self.max {
            self.max = v;
        }
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        if other.has_val() {
            if other.min < self.min {
                self.min = other.min;
            }
            if other.max > self.max {
                self.max = other.max;
            }
        }
    }
}

enum LocalDictSlots {
    SameCol {
        mode: SameColMode,
        slots: Vec<LocalMinMax>,
        /// Lazily allocated only when a chunk has null `time_us` values so all-null-value groups
        /// are still preserved.
        null_touched: Vec<u8>,
        has_null_touched: bool,
    },
    General {
        slots: Vec<SingleSlot>,
    },
}

struct ActiveFusedSingleDict {
    values: ArrayRef,
    values_valid: Mask,
    slots: LocalDictSlots,
    has_data: bool,
}

struct SingleScannerState {
    col_idx: usize,
    output_type: DataType,
    aggs: Vec<AggSpec>,
    same_col: Option<SameColMode>,
    num_shards: usize,
    txs: Vec<mpsc::UnboundedSender<SingleShardMsg>>,
    shard_bufs: Vec<SingleShardChunk>,
    dynamic_cutoff: Option<Arc<DynamicTopKCutoff>>,
    active: Option<ActiveFusedSingleDict>,
    reusable_minmax: Vec<LocalMinMax>,
    reusable_null_touched: Vec<u8>,
    reusable_slots: Vec<SingleSlot>,
    fallback: HashMap<Option<String>, SingleSlot>,
}

impl SingleScannerState {
    fn new(
        col_idx: usize,
        output_type: DataType,
        aggs: Vec<AggSpec>,
        num_shards: usize,
        txs: Vec<mpsc::UnboundedSender<SingleShardMsg>>,
        dynamic_cutoff: Option<Arc<DynamicTopKCutoff>>,
    ) -> Self {
        let same_col = SameColMode::from_aggs(&aggs);
        let init_cap = if dynamic_cutoff.is_some() {
            16
        } else {
            SHARD_FLUSH_THRESHOLD
        };
        let shard_bufs = (0..num_shards)
            .map(|_| SingleShardChunk::with_cap(init_cap))
            .collect();
        Self {
            col_idx,
            output_type,
            aggs,
            same_col,
            num_shards,
            txs,
            shard_bufs,
            dynamic_cutoff,
            active: None,
            reusable_minmax: Vec::new(),
            reusable_null_touched: Vec::new(),
            reusable_slots: Vec::new(),
            fallback: HashMap::default(),
        }
    }

    #[inline]
    fn push_entry(&mut self, h: u64, bytes: &[u8], valid_mask: u32, v0: i64, v1: i64) {
        let shard = shard_for_hash(h, self.num_shards);
        let dst = &mut self.shard_bufs[shard];
        let off = dst.bytes.len() as u32;
        dst.bytes.extend_from_slice(bytes);
        dst.entries.push(SingleShardEntry::pack(
            h,
            off,
            bytes.len() as u32,
            valid_mask,
            v0,
            v1,
        ));
        if dst.entries.len() >= SHARD_FLUSH_THRESHOLD {
            let full = std::mem::replace(dst, SingleShardChunk::with_cap(SHARD_FLUSH_THRESHOLD));
            drop(self.txs[shard].send(SingleShardMsg::Chunk(full)));
        }
    }

    /// Flushes all accumulated Wave 1 data to shard consumers and signals `Wave1Done` on every
    /// shard so consumers can compute the global span cutoff before Wave 2 begins.
    fn flush_wave1(&mut self, ctx: &mut ExecutionCtx) -> DFResult<()> {
        if let Some(prev) = self.active.take() {
            self.flush_active_dict(prev, ctx)?;
        }
        for (k_opt, slot) in std::mem::take(&mut self.fallback) {
            match k_opt {
                None => self.merge_null_slot(slot),
                Some(s) => {
                    let bytes = s.as_bytes();
                    let h = hash_bytes_64(bytes) | 1;
                    self.push_entry(
                        h,
                        bytes,
                        slot.valid_mask as u32,
                        slot.values[0],
                        slot.values[1],
                    );
                }
            }
        }
        for shard in 0..self.num_shards {
            if !self.shard_bufs[shard].is_empty() {
                let chunk = std::mem::replace(
                    &mut self.shard_bufs[shard],
                    SingleShardChunk::with_cap(SHARD_FLUSH_THRESHOLD),
                );
                drop(self.txs[shard].send(SingleShardMsg::Chunk(chunk)));
            }
            drop(self.txs[shard].send(SingleShardMsg::Wave1Done));
        }
        Ok(())
    }

    #[inline]
    fn merge_null_slot(&mut self, slot: SingleSlot) {
        match &mut self.shard_bufs[0].null_slot {
            Some(existing) => merge_single_slot(existing, &slot, &self.aggs),
            None => self.shard_bufs[0].null_slot = Some(slot),
        }
    }

    fn ingest_vortex(
        &mut self,
        chunk: ArrayRef,
        column_indices: &[usize],
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if let Some(chunked) = chunk.as_opt::<Chunked>() {
            for piece in chunked.chunks() {
                self.ingest_vortex(piece, column_indices, ctx)?;
            }
            return Ok(());
        }
        if let Some(filter) = chunk.as_opt::<Filter>()
            && let Some(chunked) = filter.child().as_opt::<Chunked>()
        {
            let mask = filter.filter_mask();
            let mut offset = 0usize;
            for piece in chunked.chunks() {
                let len = piece.len();
                let sub_mask = mask.slice(offset..offset + len);
                offset += len;
                if !sub_mask.all_false() {
                    let filtered = piece
                        .filter(sub_mask)
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    self.ingest_vortex(filtered, column_indices, ctx)?;
                }
            }
            return Ok(());
        }
        if let Some(slice) = chunk.as_opt::<Slice>()
            && let Some(chunked) = slice.child().as_opt::<Chunked>()
        {
            let range = slice.slice_range().clone();
            let mut offset = 0usize;
            for piece in chunked.chunks() {
                let len = piece.len();
                let piece_end = offset + len;
                if piece_end > range.start && offset < range.end {
                    let s = range.start.saturating_sub(offset);
                    let e = range.end.min(piece_end) - offset;
                    let sliced = if s == 0 && e == len {
                        piece
                    } else {
                        piece.slice(s..e).map_err(|e| exec_datafusion_err!("{e}"))?
                    };
                    self.ingest_vortex(sliced, column_indices, ctx)?;
                }
                offset = piece_end;
            }
            return Ok(());
        }

        let struct_arr = chunk
            .execute::<StructArray>(ctx)
            .map_err(|e| exec_datafusion_err!("Failed to execute scan struct: {e}"))?;

        if let Some(mode) = self.same_col {
            let agg_prim = struct_arr
                .unmasked_field(column_indices[mode.col_idx()])
                .clone()
                .execute::<PrimitiveArray>(ctx)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let agg_valid = agg_prim
                .validity()
                .and_then(|v| v.execute_mask(agg_prim.len(), ctx))
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            let ts_slice = agg_prim.as_slice::<i64>();

            // When dynamic Top-K cutoff is active and already tightened, skip the entire chunk
            // without touching the key column if no value can enter the Top-K.
            if let Some(dc) = &self.dynamic_cutoff
                && let Some(cutoff) = dc.current()
            {
                let any_candidate = if agg_valid.all_true() {
                    if dc.is_max {
                        ts_slice.iter().any(|&v| v >= cutoff)
                    } else {
                        ts_slice.iter().any(|&v| v <= cutoff)
                    }
                } else if dc.is_max {
                    ts_slice
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| agg_valid.value(i) && v >= cutoff)
                } else {
                    ts_slice
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| agg_valid.value(i) && v <= cutoff)
                };
                if !any_candidate {
                    return Ok(());
                }
            }

            let key_arr = struct_arr
                .unmasked_field(column_indices[self.col_idx])
                .clone();
            return self.ingest_same_col(key_arr, mode, ts_slice, &agg_valid, 0, ctx);
        }

        let key_arr = struct_arr
            .unmasked_field(column_indices[self.col_idx])
            .clone();
        let agg_arrays = execute_i64_aggs(&self.aggs, &struct_arr, column_indices, ctx)?;
        let slices: Vec<Option<(&[i64], &Mask)>> = agg_arrays
            .iter()
            .map(|opt| opt.as_ref().map(|(p, m)| (p.as_slice::<i64>(), m)))
            .collect();
        self.ingest_single_col_general(key_arr, &slices, 0, ctx)
    }

    fn ingest_same_col(
        &mut self,
        key_arr: ArrayRef,
        mode: SameColMode,
        ts_all: &[i64],
        ts_valid_all: &Mask,
        base_offset: usize,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if key_arr.is_empty() {
            return Ok(());
        }
        if let Some(chunked) = key_arr.as_opt::<Chunked>() {
            let mut off = base_offset;
            for piece in chunked.chunks() {
                let len = piece.len();
                self.ingest_same_col(piece, mode, ts_all, ts_valid_all, off, ctx)?;
                off += len;
            }
            return Ok(());
        }

        let len = key_arr.len();
        let ts_slice = &ts_all[base_offset..base_offset + len];
        let sub_valid_opt = if base_offset == 0 && ts_valid_all.len() == len {
            None
        } else {
            Some(ts_valid_all.slice(base_offset..base_offset + len))
        };
        let ts_valid = sub_valid_opt.as_ref().unwrap_or(ts_valid_all);

        if let Some(dict) =
            try_unwrap_dict(key_arr.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?
        {
            let same_dict = self
                .active
                .as_ref()
                .is_some_and(|a| ArrayRef::ptr_eq(&a.values, &dict.values));
            if !same_dict {
                if let Some(prev) = self.active.take() {
                    self.flush_active_dict(prev, ctx)?;
                }
                let vlen = dict.values.len();
                let values_valid = dict
                    .values
                    .validity()
                    .and_then(|v| v.execute_mask(vlen, ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let mut slots = std::mem::take(&mut self.reusable_minmax);
                slots.clear();
                slots.resize(vlen + 1, LocalMinMax::EMPTY);
                let mut null_touched = std::mem::take(&mut self.reusable_null_touched);
                null_touched.clear();
                self.active = Some(ActiveFusedSingleDict {
                    values: dict.values,
                    values_valid,
                    slots: LocalDictSlots::SameCol {
                        mode,
                        slots,
                        null_touched,
                        has_null_touched: false,
                    },
                    has_data: false,
                });
            }
            let Some(acc) = self.active.as_mut() else {
                return Err(exec_datafusion_err!("active dict not initialized"));
            };
            acc.has_data = true;
            let LocalDictSlots::SameCol {
                slots,
                null_touched,
                has_null_touched,
                ..
            } = &mut acc.slots
            else {
                return Err(exec_datafusion_err!("mismatched local slot variant"));
            };
            accumulate_same_col_direct(
                dict.codes,
                dict.extra_mask,
                ts_slice,
                ts_valid,
                slots,
                null_touched,
                has_null_touched,
                ctx,
            )
            .map_err(|e| exec_datafusion_err!("{e}"))?;

            // Immediately tighten the shared dynamic cutoff on the very first chunk so other
            // scanners can zone-prune remaining files right away.
            if let Some(dc) = &self.dynamic_cutoff {
                update_dynamic_cutoff_from_dict(dc, &acc.values, &acc.values_valid, slots, ctx)?;
            }
            return Ok(());
        }

        // Fallback for non-dict key columns (Constant or canonical Utf8).
        let agg_slices: Vec<Option<(&[i64], &Mask)>> = self
            .aggs
            .iter()
            .map(|_| Some((ts_slice, ts_valid)))
            .collect();
        self.ingest_non_dict(key_arr, &agg_slices, ctx)?;
        if let Some(dc) = &self.dynamic_cutoff {
            for (k_opt, slot) in &self.fallback {
                if slot.valid_mask & 1 != 0 {
                    dc.observe(k_opt.as_deref().map(str::as_bytes), slot.values[0]);
                }
            }
        }
        Ok(())
    }

    fn ingest_single_col_general(
        &mut self,
        key_arr: ArrayRef,
        agg_slices: &[Option<(&[i64], &Mask)>],
        base_offset: usize,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if key_arr.is_empty() {
            return Ok(());
        }
        if let Some(chunked) = key_arr.as_opt::<Chunked>() {
            let mut off = base_offset;
            for piece in chunked.chunks() {
                let len = piece.len();
                self.ingest_single_col_general(piece, agg_slices, off, ctx)?;
                off += len;
            }
            return Ok(());
        }

        let len = key_arr.len();
        let sub_masks: Vec<Option<Mask>> = if base_offset == 0
            && agg_slices
                .iter()
                .all(|o| o.is_none_or(|(s, _)| s.len() == len))
        {
            Vec::new()
        } else {
            agg_slices
                .iter()
                .map(|opt| opt.map(|(_, m)| m.slice(base_offset..base_offset + len)))
                .collect()
        };
        let sub_slices_vec: Vec<Option<(&[i64], &Mask)>> = if sub_masks.is_empty() {
            Vec::new()
        } else {
            agg_slices
                .iter()
                .zip(sub_masks.iter())
                .map(|(opt, m)| {
                    opt.zip(m.as_ref())
                        .map(|((s, _), mask)| (&s[base_offset..base_offset + len], mask))
                })
                .collect()
        };
        let cur_slices = if sub_slices_vec.is_empty() {
            agg_slices
        } else {
            &sub_slices_vec
        };

        if let Some(dict) =
            try_unwrap_dict(key_arr.clone(), ctx).map_err(|e| exec_datafusion_err!("{e}"))?
        {
            let same_dict = self
                .active
                .as_ref()
                .is_some_and(|a| ArrayRef::ptr_eq(&a.values, &dict.values));
            if !same_dict {
                if let Some(prev) = self.active.take() {
                    self.flush_active_dict(prev, ctx)?;
                }
                let vlen = dict.values.len();
                let values_valid = dict
                    .values
                    .validity()
                    .and_then(|v| v.execute_mask(vlen, ctx))
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let mut slots = std::mem::take(&mut self.reusable_slots);
                slots.clear();
                slots.resize(vlen + 1, SingleSlot::EMPTY);
                self.active = Some(ActiveFusedSingleDict {
                    values: dict.values,
                    values_valid,
                    slots: LocalDictSlots::General { slots },
                    has_data: false,
                });
            }
            let Some(acc) = self.active.as_mut() else {
                return Err(exec_datafusion_err!("active dict not initialized"));
            };
            acc.has_data = true;
            let LocalDictSlots::General { slots } = &mut acc.slots else {
                return Err(exec_datafusion_err!("mismatched local slot variant"));
            };
            accumulate_single_slots_direct(
                dict.codes,
                dict.extra_mask,
                &self.aggs,
                cur_slices,
                slots,
                ctx,
            )
            .map_err(|e| exec_datafusion_err!("{e}"))?;
            return Ok(());
        }

        self.ingest_non_dict(key_arr, cur_slices, ctx)
    }

    fn ingest_non_dict(
        &mut self,
        key_arr: ArrayRef,
        cur_slices: &[Option<(&[i64], &Mask)>],
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        let len = key_arr.len();
        if let Some(c) = key_arr.as_opt::<Constant>() {
            let scalar = c.scalar();
            let key = if scalar.is_null() {
                None
            } else {
                scalar.as_utf8().value().map(|s| s.as_str().to_owned())
            };
            let entry = self.fallback.entry(key).or_insert(SingleSlot::EMPTY);
            entry.count += len as i64;
            for (a_idx, spec) in self.aggs.iter().enumerate() {
                if let Some((slice, valid)) = cur_slices[a_idx] {
                    let bit = 1u64 << a_idx;
                    for (row, &v) in slice.iter().enumerate() {
                        if valid.value(row) {
                            if entry.valid_mask & bit == 0 {
                                entry.values[a_idx] = v;
                                entry.valid_mask |= bit;
                            } else {
                                match spec {
                                    AggSpec::MinI64 { .. } => {
                                        entry.values[a_idx] = entry.values[a_idx].min(v)
                                    }
                                    AggSpec::MaxI64 { .. } => {
                                        entry.values[a_idx] = entry.values[a_idx].max(v)
                                    }
                                    AggSpec::CountAll => {}
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        let arrow_key = execute_arrow_dt(key_arr, &self.output_type, ctx)?;
        super::ingest_single_arrow_slices(
            &arrow_key,
            &self.aggs,
            false,
            cur_slices,
            &mut self.fallback,
        );
        Ok(())
    }

    fn ingest_arrow(&mut self, batch: &RecordBatch) -> DFResult<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let key = batch.column(self.col_idx);
        let agg_arrays: Vec<Option<(Vec<i64>, Mask)>> = self
            .aggs
            .iter()
            .map(|a| match a {
                AggSpec::CountAll => None,
                AggSpec::MinI64 { col_idx, .. } | AggSpec::MaxI64 { col_idx, .. } => {
                    let arr = batch.column(*col_idx).as_primitive::<Int64Type>();
                    let vals = arr.values().to_vec();
                    let mask = if arr.null_count() == 0 {
                        Mask::new_true(arr.len())
                    } else {
                        Mask::from_iter((0..arr.len()).map(|i| arr.is_valid(i)))
                    };
                    Some((vals, mask))
                }
            })
            .collect();
        super::ingest_single_arrow_key_owned(
            key,
            &self.aggs,
            false,
            &agg_arrays,
            &mut self.fallback,
        );
        if let Some(dc) = &self.dynamic_cutoff {
            for (k_opt, slot) in &self.fallback {
                if slot.valid_mask & 1 != 0 {
                    dc.observe(k_opt.as_deref().map(str::as_bytes), slot.values[0]);
                }
            }
        }
        Ok(())
    }

    fn flush_active_dict(
        &mut self,
        acc: ActiveFusedSingleDict,
        ctx: &mut ExecutionCtx,
    ) -> DFResult<()> {
        if !acc.has_data {
            self.return_slots(acc.slots);
            return Ok(());
        }

        let vlen = acc.values.len();
        let values_all_valid = acc.values_valid.all_true();

        match acc.slots {
            LocalDictSlots::SameCol {
                mode,
                slots,
                null_touched,
                has_null_touched,
            } => {
                let mut null_mm = slots[vlen];
                let mut null_has_row = null_mm.has_val()
                    || (has_null_touched && null_touched.get(vlen).copied().unwrap_or(0) != 0);

                // If `acc.values` is still compressed (e.g., `Shared(OnPair)` when `compact_take`
                // did not run), collect the strictly-sorted active codes first and only take/decode
                // those entries when sparse, avoiding decompressing inactive dictionary strings.
                if !acc.values.is::<AnyCanonical>() {
                    let mut active_codes: Vec<u32> = Vec::new();
                    let mut active_meta: Vec<(LocalMinMax, bool)> = Vec::new();
                    let dc_ref = self.dynamic_cutoff.as_deref();
                    let has_cutoff = dc_ref.is_some_and(|dc| dc.current().is_some());

                    for (code, &mm) in slots[..vlen].iter().enumerate() {
                        let has_val = mm.has_val();
                        if !has_val {
                            if !has_null_touched || null_touched[code] == 0 || has_cutoff {
                                continue;
                            }
                        } else if let Some(dc) = dc_ref {
                            let val = if dc.is_max { mm.max } else { mm.min };
                            if dc.is_strictly_worse(val) {
                                continue;
                            }
                        }
                        if !values_all_valid && !acc.values_valid.value(code) {
                            null_mm.merge(mm);
                            null_has_row = true;
                            continue;
                        }
                        active_codes.push(code as u32);
                        active_meta.push((mm, has_val));
                    }

                    if !active_codes.is_empty() {
                        if active_codes.len().saturating_mul(2) < vlen {
                            let indices = PrimitiveArray::new(
                                Buffer::from(active_codes),
                                Validity::NonNullable,
                            )
                            .into_array();
                            let taken = acc
                                .values
                                .take(indices)
                                .map_err(|e| exec_datafusion_err!("{e}"))?;
                            let arrow_vals = execute_arrow_dt(taken, &self.output_type, ctx)?;
                            if let Some(sv) = arrow_vals.as_any().downcast_ref::<StringViewArray>()
                            {
                                let sv_nulls = sv.null_count() > 0;
                                for (i, &(mm, has_val)) in active_meta.iter().enumerate() {
                                    if sv_nulls && !sv.is_valid(i) {
                                        null_mm.merge(mm);
                                        null_has_row = true;
                                        continue;
                                    }
                                    let bytes = sv.value(i).as_bytes();
                                    let h = hash_bytes_64(bytes) | 1;
                                    let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                                    self.push_entry(h, bytes, vm, v0, v1);
                                }
                            } else {
                                for (i, &(mm, has_val)) in active_meta.iter().enumerate() {
                                    match arrow_str_at(&arrow_vals, i) {
                                        None => {
                                            null_mm.merge(mm);
                                            null_has_row = true;
                                        }
                                        Some(s) => {
                                            let bytes = s.as_bytes();
                                            let h = hash_bytes_64(bytes) | 1;
                                            let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                                            self.push_entry(h, bytes, vm, v0, v1);
                                        }
                                    }
                                }
                            }
                        } else {
                            let arrow_vals = execute_arrow_dt(acc.values, &self.output_type, ctx)?;
                            if let Some(sv) = arrow_vals.as_any().downcast_ref::<StringViewArray>()
                            {
                                let sv_nulls = sv.null_count() > 0;
                                for (&code, &(mm, has_val)) in
                                    active_codes.iter().zip(active_meta.iter())
                                {
                                    let c = code as usize;
                                    if sv_nulls && !sv.is_valid(c) {
                                        null_mm.merge(mm);
                                        null_has_row = true;
                                        continue;
                                    }
                                    let bytes = sv.value(c).as_bytes();
                                    let h = hash_bytes_64(bytes) | 1;
                                    let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                                    self.push_entry(h, bytes, vm, v0, v1);
                                }
                            } else {
                                for (&code, &(mm, has_val)) in
                                    active_codes.iter().zip(active_meta.iter())
                                {
                                    match arrow_str_at(&arrow_vals, code as usize) {
                                        None => {
                                            null_mm.merge(mm);
                                            null_has_row = true;
                                        }
                                        Some(s) => {
                                            let bytes = s.as_bytes();
                                            let h = hash_bytes_64(bytes) | 1;
                                            let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                                            self.push_entry(h, bytes, vm, v0, v1);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if null_has_row {
                        let (vm, v0, v1) = mode.unpack(null_mm.min, null_mm.max, null_mm.has_val());
                        self.merge_null_slot(SingleSlot {
                            count: 1,
                            values: [v0, v1, 0, 0],
                            valid_mask: u64::from(vm),
                        });
                    }

                    self.reusable_minmax = slots;
                    self.reusable_null_touched = null_touched;
                    return Ok(());
                }

                // Already canonical `VarBinView` (e.g. after `compact_take`).
                if let Some(dc) = &self.dynamic_cutoff
                    && let Some(cutoff) = dc.current()
                {
                    let any_surviving = slots.iter().any(|s| {
                        s.has_val()
                            && if dc.is_max {
                                s.max >= cutoff
                            } else {
                                s.min <= cutoff
                            }
                    });
                    if !any_surviving {
                        self.reusable_minmax = slots;
                        self.reusable_null_touched = null_touched;
                        return Ok(());
                    }
                }

                let arrow_vals = execute_arrow_dt(acc.values, &self.output_type, ctx)?;
                let dc_has_cutoff = self
                    .dynamic_cutoff
                    .as_ref()
                    .is_some_and(|dc| dc.current().is_some());
                let dc_opt = self.dynamic_cutoff.clone();

                if let Some(sv) = arrow_vals.as_any().downcast_ref::<StringViewArray>() {
                    let has_nulls = !values_all_valid || sv.null_count() > 0;
                    for (code, &mm) in slots[..vlen].iter().enumerate() {
                        let has_val = mm.has_val();
                        if !has_val {
                            if !has_null_touched || null_touched[code] == 0 || dc_has_cutoff {
                                continue;
                            }
                        } else if let Some(dc) = &dc_opt {
                            let val = if dc.is_max { mm.max } else { mm.min };
                            if dc.is_strictly_worse(val) {
                                continue;
                            }
                        }
                        if has_nulls && (!acc.values_valid.value(code) || !sv.is_valid(code)) {
                            null_mm.merge(mm);
                            null_has_row = true;
                            continue;
                        }
                        let bytes = sv.value(code).as_bytes();
                        let h = hash_bytes_64(bytes) | 1;
                        let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                        self.push_entry(h, bytes, vm, v0, v1);
                    }
                } else {
                    for (code, &mm) in slots[..vlen].iter().enumerate() {
                        let has_val = mm.has_val();
                        if !has_val {
                            if !has_null_touched || null_touched[code] == 0 || dc_has_cutoff {
                                continue;
                            }
                        } else if let Some(dc) = &dc_opt {
                            let val = if dc.is_max { mm.max } else { mm.min };
                            if dc.is_strictly_worse(val) {
                                continue;
                            }
                        }
                        if !values_all_valid && !acc.values_valid.value(code) {
                            null_mm.merge(mm);
                            null_has_row = true;
                            continue;
                        }
                        match arrow_str_at(&arrow_vals, code) {
                            None => {
                                null_mm.merge(mm);
                                null_has_row = true;
                            }
                            Some(s) => {
                                let bytes = s.as_bytes();
                                let h = hash_bytes_64(bytes) | 1;
                                let (vm, v0, v1) = mode.unpack(mm.min, mm.max, has_val);
                                self.push_entry(h, bytes, vm, v0, v1);
                            }
                        }
                    }
                }

                if null_has_row {
                    let (vm, v0, v1) = mode.unpack(null_mm.min, null_mm.max, null_mm.has_val());
                    self.merge_null_slot(SingleSlot {
                        count: 1,
                        values: [v0, v1, 0, 0],
                        valid_mask: u64::from(vm),
                    });
                }

                self.reusable_minmax = slots;
                self.reusable_null_touched = null_touched;
            }
            LocalDictSlots::General { slots } => {
                let arrow_vals = execute_arrow_dt(acc.values, &self.output_type, ctx)?;
                let mut null_slot = slots[vlen];

                if let Some(sv) = arrow_vals.as_any().downcast_ref::<StringViewArray>() {
                    let has_nulls = !values_all_valid || sv.null_count() > 0;
                    for (code, &slot) in slots[..vlen].iter().enumerate() {
                        if slot.count == 0 {
                            continue;
                        }
                        if has_nulls && (!acc.values_valid.value(code) || !sv.is_valid(code)) {
                            merge_single_slot(&mut null_slot, &slot, &self.aggs);
                            continue;
                        }
                        let bytes = sv.value(code).as_bytes();
                        let h = hash_bytes_64(bytes) | 1;
                        self.push_entry(
                            h,
                            bytes,
                            slot.valid_mask as u32,
                            slot.values[0],
                            slot.values[1],
                        );
                    }
                } else {
                    for (code, &slot) in slots[..vlen].iter().enumerate() {
                        if slot.count == 0 {
                            continue;
                        }
                        if !values_all_valid && !acc.values_valid.value(code) {
                            merge_single_slot(&mut null_slot, &slot, &self.aggs);
                            continue;
                        }
                        match arrow_str_at(&arrow_vals, code) {
                            None => merge_single_slot(&mut null_slot, &slot, &self.aggs),
                            Some(s) => {
                                let bytes = s.as_bytes();
                                let h = hash_bytes_64(bytes) | 1;
                                self.push_entry(
                                    h,
                                    bytes,
                                    slot.valid_mask as u32,
                                    slot.values[0],
                                    slot.values[1],
                                );
                            }
                        }
                    }
                }

                if null_slot.count > 0 {
                    self.merge_null_slot(null_slot);
                }

                self.reusable_slots = slots;
            }
        }
        Ok(())
    }

    fn return_slots(&mut self, slots: LocalDictSlots) {
        match slots {
            LocalDictSlots::SameCol {
                slots,
                null_touched,
                ..
            } => {
                self.reusable_minmax = slots;
                self.reusable_null_touched = null_touched;
            }
            LocalDictSlots::General { slots } => {
                self.reusable_slots = slots;
            }
        }
    }

    fn finish(mut self, ctx: &mut ExecutionCtx) -> DFResult<()> {
        if let Some(prev) = self.active.take() {
            self.flush_active_dict(prev, ctx)?;
        }
        for (k_opt, slot) in std::mem::take(&mut self.fallback) {
            match k_opt {
                None => self.merge_null_slot(slot),
                Some(s) => {
                    let bytes = s.as_bytes();
                    let h = hash_bytes_64(bytes) | 1;
                    self.push_entry(
                        h,
                        bytes,
                        slot.valid_mask as u32,
                        slot.values[0],
                        slot.values[1],
                    );
                }
            }
        }
        for (shard, sc) in self.shard_bufs.into_iter().enumerate() {
            if !sc.is_empty() {
                drop(self.txs[shard].send(SingleShardMsg::Chunk(sc)));
            }
        }
        drop(self.txs);
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn accumulate_same_col_direct(
    codes: ArrayRef,
    extra_mask: Option<Mask>,
    ts_slice: &[i64],
    ts_valid: &Mask,
    slots: &mut [LocalMinMax],
    null_touched: &mut Vec<u8>,
    has_null_touched: &mut bool,
    ctx: &mut ExecutionCtx,
) -> vortex::error::VortexResult<()> {
    let len = codes.len();
    let vlen = slots.len() - 1;
    let codes_prim = codes.execute::<PrimitiveArray>(ctx)?;
    let mut valid = codes_prim.validity()?.execute_mask(len, ctx)?;
    if let Some(em) = extra_mask {
        valid = valid & &em;
    }

    let ts_all_valid = ts_valid.all_true();
    if !ts_all_valid && !*has_null_touched {
        null_touched.resize(vlen + 1, 0);
        *has_null_touched = true;
    }

    if valid.all_false() {
        let null_slot = &mut slots[vlen];
        if ts_all_valid {
            for &v in ts_slice {
                null_slot.update(v);
            }
        } else {
            for (row, &v) in ts_slice.iter().enumerate() {
                if ts_valid.value(row) {
                    null_slot.update(v);
                } else {
                    null_touched[vlen] = 1;
                }
            }
        }
        return Ok(());
    }

    match_each_integer_ptype!(codes_prim.ptype(), |P| {
        let slice = codes_prim.as_slice::<P>();
        if valid.all_true() && ts_all_valid {
            for (&c, &v) in slice.iter().zip(ts_slice.iter()) {
                let idx = c as usize;
                // SAFETY: `DictArray` guarantees all valid codes are in `0..vlen < slots.len()`.
                let slot = unsafe { slots.get_unchecked_mut(idx) };
                slot.update(v);
            }
        } else if valid.all_true() {
            for (row, (&c, &v)) in slice.iter().zip(ts_slice.iter()).enumerate() {
                let idx = c as usize;
                if ts_valid.value(row) {
                    slots[idx].update(v);
                } else {
                    null_touched[idx] = 1;
                }
            }
        } else if ts_all_valid {
            for (row, (&c, &v)) in slice.iter().zip(ts_slice.iter()).enumerate() {
                let idx = if valid.value(row) { c as usize } else { vlen };
                slots[idx].update(v);
            }
        } else {
            for (row, (&c, &v)) in slice.iter().zip(ts_slice.iter()).enumerate() {
                let idx = if valid.value(row) { c as usize } else { vlen };
                if ts_valid.value(row) {
                    slots[idx].update(v);
                } else {
                    null_touched[idx] = 1;
                }
            }
        }
    });
    Ok(())
}

/// Inspects a chunk's accumulated dictionary slots and feeds any candidate entries that can tighten
/// `dc` without decompressing the entire dictionary.
fn update_dynamic_cutoff_from_dict(
    dc: &DynamicTopKCutoff,
    values: &ArrayRef,
    values_valid: &Mask,
    slots: &[LocalMinMax],
    ctx: &mut ExecutionCtx,
) -> DFResult<()> {
    let vlen = values.len();
    let fetch = dc.fetch;
    let is_max = dc.is_max;

    // Maintain a tiny local top-`fetch` of `(code, val)` pairs from this chunk.
    let mut best: Vec<(usize, i64)> = Vec::with_capacity(fetch + 1);
    let mut local_bound = dc.current();

    for (code, &mm) in slots.iter().enumerate() {
        if !mm.has_val() {
            continue;
        }
        let val = if is_max { mm.max } else { mm.min };
        if let Some(b) = local_bound {
            if is_max {
                if val <= b {
                    continue;
                }
            } else if val >= b {
                continue;
            }
        }
        best.push((code, val));
        if best.len() > fetch * 2 {
            if is_max {
                best.sort_unstable_by_key(|a| Reverse(a.1));
            } else {
                best.sort_unstable_by_key(|a| a.1);
            }
            best.truncate(fetch);
            if best.len() == fetch {
                let b = best[fetch - 1].1;
                local_bound = Some(match local_bound {
                    Some(prev) => {
                        if is_max {
                            prev.max(b)
                        } else {
                            prev.min(b)
                        }
                    }
                    None => b,
                });
            }
        }
    }

    if best.is_empty() {
        return Ok(());
    }
    if is_max {
        best.sort_unstable_by_key(|a| Reverse(a.1));
    } else {
        best.sort_unstable_by_key(|a| a.1);
    }
    best.truncate(fetch);

    let values_all_valid = values_valid.all_true();
    for (code, val) in best {
        if !dc.might_improve(val) {
            break;
        }
        if code == vlen || (!values_all_valid && !values_valid.value(code)) {
            dc.observe(None, val);
        } else {
            let scalar = values
                .execute_scalar(code, ctx)
                .map_err(|e| exec_datafusion_err!("{e}"))?;
            if scalar.is_null() {
                dc.observe(None, val);
            } else if let Some(s) = scalar.as_utf8().value() {
                dc.observe(Some(s.as_str().as_bytes()), val);
            }
        }
    }
    Ok(())
}

/// Cache-line-aligned 64-byte slot holding full 64-bit hash, 2 `i64` aggregates, and up to
/// 36 bytes of inline key bytes so keys like `did:plc:...` (32 bytes) require zero arena reads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct InlineAggSlot {
    /// Full 64-bit hash (`0` marks an empty slot; occupied slots always have `hash & 1 == 1`).
    hash: u64,
    v0: i64,
    v1: i64,
    /// Bits `0..2`: valid mask for `v0`/`v1`. Bits `2..32`: key byte length.
    len_and_mask: u32,
    /// Inline key bytes when `len <= INLINE_KEY_CAP`; otherwise `inline[0..4]` is the `u32`
    /// byte offset into `arena`.
    inline: [u8; INLINE_KEY_CAP],
}

const _: () = assert!(size_of::<InlineAggSlot>() == 64);

impl InlineAggSlot {
    const EMPTY: Self = Self {
        hash: 0,
        v0: 0,
        v1: 0,
        len_and_mask: 0,
        inline: [0u8; INLINE_KEY_CAP],
    };

    #[inline]
    fn len(&self) -> usize {
        (self.len_and_mask >> 2) as usize
    }

    #[inline]
    fn valid_mask(&self) -> u32 {
        self.len_and_mask & 0x3
    }

    #[inline]
    fn arena_offset(&self) -> usize {
        u32::from_le_bytes([
            self.inline[0],
            self.inline[1],
            self.inline[2],
            self.inline[3],
        ]) as usize
    }

    #[inline]
    fn key_bytes<'a>(&'a self, arena: &'a [u8]) -> &'a [u8] {
        let len = self.len();
        if len <= INLINE_KEY_CAP {
            &self.inline[..len]
        } else {
            let off = self.arena_offset();
            &arena[off..off + len]
        }
    }

    #[inline]
    fn merge_vals(&mut self, valid_mask: u32, v0: i64, v1: i64, aggs: &[AggSpec]) {
        let cur_mask = self.len_and_mask & 0x3;
        let mut new_mask = cur_mask;
        if valid_mask & 1 != 0 {
            if cur_mask & 1 == 0 {
                self.v0 = v0;
                new_mask |= 1;
            } else {
                match aggs[0] {
                    AggSpec::MinI64 { .. } => {
                        if v0 < self.v0 {
                            self.v0 = v0;
                        }
                    }
                    AggSpec::MaxI64 { .. } => {
                        if v0 > self.v0 {
                            self.v0 = v0;
                        }
                    }
                    AggSpec::CountAll => {}
                }
            }
        }
        if aggs.len() > 1 && valid_mask & 2 != 0 {
            if cur_mask & 2 == 0 {
                self.v1 = v1;
                new_mask |= 2;
            } else {
                match aggs[1] {
                    AggSpec::MinI64 { .. } => {
                        if v1 < self.v1 {
                            self.v1 = v1;
                        }
                    }
                    AggSpec::MaxI64 { .. } => {
                        if v1 > self.v1 {
                            self.v1 = v1;
                        }
                    }
                    AggSpec::CountAll => {}
                }
            }
        }
        if new_mask != cur_mask {
            self.len_and_mask = (self.len_and_mask & !0x3) | new_mask;
        }
    }

    #[inline]
    fn to_single_slot(self) -> SingleSlot {
        SingleSlot {
            count: 1,
            values: [self.v0, self.v1, 0, 0],
            valid_mask: u64::from(self.valid_mask()),
        }
    }
}

struct ShardSingleAggMap {
    slots: Vec<InlineAggSlot>,
    mask: usize,
    len: usize,
    grow_at: usize,
    /// Overflow arena only used for keys longer than `INLINE_KEY_CAP` (36 bytes).
    arena: Vec<u8>,
    null_slot: Option<SingleSlot>,
    overflow: HashMap<Vec<u8>, SingleSlot>,
}

impl ShardSingleAggMap {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(64);
        Self {
            slots: vec![InlineAggSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            grow_at: (cap * 3) / 4,
            arena: Vec::new(),
            null_slot: None,
            overflow: HashMap::default(),
        }
    }

    #[inline]
    fn ensure_capacity_for(&mut self, extra: usize) {
        if self.len + extra >= self.grow_at {
            while self.len + extra >= self.grow_at {
                self.grow();
            }
        }
    }

    #[inline]
    fn prefetch_slot(&self, h: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = (h as usize) & self.mask;
            // SAFETY: `idx` is masked to `0..self.slots.len()`; prefetch is a non-faulting hint.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.slots.as_ptr().add(idx).cast::<i8>(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = h;
    }

    fn ingest_chunk(&mut self, chunk: &SingleShardChunk, aggs: &[AggSpec]) {
        if let Some(ns) = chunk.null_slot {
            match &mut self.null_slot {
                Some(existing) => merge_single_slot(existing, &ns, aggs),
                None => self.null_slot = Some(ns),
            }
        }
        let entries = &chunk.entries;
        let n = entries.len();
        if n == 0 {
            return;
        }
        let all_bytes = &chunk.bytes;

        let mut base = 0usize;
        while base < n {
            let batch_len = (n - base).min(PREFETCH_BATCH);
            let slice = &entries[base..base + batch_len];
            self.ensure_capacity_for(batch_len);

            for e in slice {
                self.prefetch_slot(e.hash);
            }
            for e in slice {
                let start = e.offset as usize;
                let bytes = &all_bytes[start..start + e.len() as usize];
                self.insert_or_merge(e.hash, bytes, e.valid_mask(), e.v0, e.v1, aggs);
            }
            base += batch_len;
        }
    }

    #[inline]
    fn insert_or_merge(
        &mut self,
        h: u64,
        bytes: &[u8],
        valid_mask: u32,
        v0: i64,
        v1: i64,
        aggs: &[AggSpec],
    ) {
        if self.len >= self.grow_at {
            self.grow();
        }
        let key_len = bytes.len();
        let mut idx = (h as usize) & self.mask;
        if key_len <= INLINE_KEY_CAP {
            loop {
                // SAFETY: `idx` is masked to `0..self.slots.len()`.
                let slot = unsafe { self.slots.get_unchecked_mut(idx) };
                if slot.hash == 0 {
                    slot.hash = h;
                    slot.v0 = v0;
                    slot.v1 = v1;
                    slot.len_and_mask = ((key_len as u32) << 2) | (valid_mask & 0x3);
                    slot.inline[..key_len].copy_from_slice(bytes);
                    self.len += 1;
                    return;
                }
                if slot.hash == h
                    && slot.len() == key_len
                    && bytes_eq_fast(&slot.inline[..key_len], bytes)
                {
                    slot.merge_vals(valid_mask, v0, v1, aggs);
                    return;
                }
                idx = (idx + 1) & self.mask;
            }
        }

        // Keys longer than INLINE_KEY_CAP (36 bytes) use the arena (or overflow map if > 4 GiB).
        if key_len > (u32::MAX >> 2) as usize
            || self.arena.len().saturating_add(key_len) > u32::MAX as usize
        {
            let src = SingleSlot {
                count: 1,
                values: [v0, v1, 0, 0],
                valid_mask: u64::from(valid_mask),
            };
            let entry = self
                .overflow
                .entry(bytes.to_vec())
                .or_insert(SingleSlot::EMPTY);
            merge_single_slot(entry, &src, aggs);
            return;
        }
        loop {
            // SAFETY: `idx` is masked to `0..self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.hash == 0 {
                let off = self.arena.len() as u32;
                self.arena.extend_from_slice(bytes);
                slot.hash = h;
                slot.v0 = v0;
                slot.v1 = v1;
                slot.len_and_mask = ((key_len as u32) << 2) | (valid_mask & 0x3);
                slot.inline[..4].copy_from_slice(&off.to_le_bytes());
                self.len += 1;
                return;
            }
            if slot.hash == h && slot.len() == key_len {
                let off = slot.arena_offset();
                if bytes_eq_fast(&self.arena[off..off + key_len], bytes) {
                    slot.merge_vals(valid_mask, v0, v1, aggs);
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![InlineAggSlot::EMPTY; new_cap];
        for &slot in &self.slots {
            if slot.hash != 0 {
                let mut idx = (slot.hash as usize) & new_mask;
                while new_slots[idx].hash != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.grow_at = (new_cap * 3) / 4;
    }

    /// Returns up to `spec.fetch` highest non-null scores currently in this shard (for descending
    /// span pruning after Wave 1).
    fn collect_top_k_non_null_scores(&self, spec: &TopKSpec) -> Vec<i64> {
        let fetch = spec.fetch;
        let mut best: Vec<i64> = Vec::with_capacity(fetch + 1);
        let mut cutoff = i64::MIN;
        let mut push_score = |s: i64| {
            if best.len() < fetch {
                best.push(s);
                if best.len() == fetch {
                    best.sort_unstable_by(|a, b| b.cmp(a));
                    cutoff = best[fetch - 1];
                }
            } else if s > cutoff {
                best[fetch - 1] = s;
                let mut i = fetch - 1;
                while i > 0 && best[i] > best[i - 1] {
                    best.swap(i, i - 1);
                    i -= 1;
                }
                cutoff = best[fetch - 1];
            }
        };
        for slot in &self.slots {
            if slot.hash != 0
                && let Some(s) = spec.primary.eval(slot.valid_mask(), slot.v0, slot.v1)
            {
                push_score(s);
            }
        }
        for agg in self.overflow.values() {
            if let Some(s) = spec
                .primary
                .eval(agg.valid_mask as u32, agg.values[0], agg.values[1])
            {
                push_score(s);
            }
        }
        if let Some(ns) = self.null_slot
            && let Some(s) = spec
                .primary
                .eval(ns.valid_mask as u32, ns.values[0], ns.values[1])
        {
            push_score(s);
        }
        best
    }

    /// Scans the shard's slots in-place and emits only the shard's Top-K groups as a tiny
    /// `RecordBatch`, avoiding full-cardinality string materialization and downstream sorting.
    fn into_record_batch_top_k(
        self,
        spec: &TopKSpec,
        output_type: &DataType,
        aggs: &[AggSpec],
        schema: &SchemaRef,
    ) -> DFResult<Option<RecordBatch>> {
        enum KeySource {
            Slot(usize),
            Overflow(Vec<u8>),
            Null,
        }

        struct Candidate {
            score: Option<i64>,
            key: KeySource,
            single: SingleSlot,
        }

        let fetch = spec.fetch;
        let desc = spec.primary_desc;
        let nulls_first = spec.primary_nulls_first;
        let key_tie = spec.key_tiebreak;

        fn key_bytes_of<'a>(
            src: &'a KeySource,
            slots: &'a [InlineAggSlot],
            arena: &'a [u8],
        ) -> Option<&'a [u8]> {
            match src {
                KeySource::Slot(idx) => Some(slots[*idx].key_bytes(arena)),
                KeySource::Overflow(v) => Some(v.as_slice()),
                KeySource::Null => None,
            }
        }
        let slots_ref = &self.slots;
        let arena_ref = &self.arena;

        let cmp_score = |a: Option<i64>, b: Option<i64>| -> Ordering {
            match (a, b) {
                (Some(x), Some(y)) => {
                    if desc {
                        y.cmp(&x)
                    } else {
                        x.cmp(&y)
                    }
                }
                (None, None) => Ordering::Equal,
                (None, Some(_)) => {
                    if nulls_first {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
                (Some(_), None) => {
                    if nulls_first {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
            }
        };

        let cmp_cand = |a: &Candidate, b: &Candidate| -> Ordering {
            let ord = cmp_score(a.score, b.score);
            if ord != Ordering::Equal {
                return ord;
            }
            if let Some((k_desc, k_nf)) = key_tie {
                match (
                    key_bytes_of(&a.key, slots_ref, arena_ref),
                    key_bytes_of(&b.key, slots_ref, arena_ref),
                ) {
                    (Some(x), Some(y)) => {
                        if k_desc {
                            y.cmp(x)
                        } else {
                            x.cmp(y)
                        }
                    }
                    (None, None) => Ordering::Equal,
                    (None, Some(_)) => {
                        if k_nf {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                    }
                    (Some(_), None) => {
                        if k_nf {
                            Ordering::Greater
                        } else {
                            Ordering::Less
                        }
                    }
                }
            } else {
                Ordering::Equal
            }
        };

        let mut top: Vec<Candidate> = Vec::with_capacity(fetch + 1);
        // Fast scalar cutoff once `top.len() == fetch` and the worst score is non-null.
        let mut cutoff_val: Option<i64> = None;

        let try_insert =
            |cand: Candidate, top: &mut Vec<Candidate>, cutoff_val: &mut Option<i64>| {
                if top.len() < fetch {
                    top.push(cand);
                    if top.len() == fetch {
                        top.sort_unstable_by(&cmp_cand);
                        *cutoff_val = top[fetch - 1].score;
                    }
                    return;
                }
                if cmp_cand(&cand, &top[fetch - 1]) == Ordering::Less {
                    top[fetch - 1] = cand;
                    // Keep `top` sorted (fetch is tiny, typically 3).
                    let mut i = fetch - 1;
                    while i > 0 && cmp_cand(&top[i], &top[i - 1]) == Ordering::Less {
                        top.swap(i, i - 1);
                        i -= 1;
                    }
                    *cutoff_val = top[fetch - 1].score;
                }
            };

        // Fast scalar scan over `self.slots`: skips 99.99% of slots without reading key bytes.
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            if slot.hash == 0 {
                continue;
            }
            let score = spec.primary.eval(slot.valid_mask(), slot.v0, slot.v1);
            if top.len() == fetch {
                match (score, cutoff_val) {
                    (Some(s), Some(c)) => {
                        if desc {
                            if s < c {
                                continue;
                            }
                        } else if s > c {
                            continue;
                        }
                    }
                    (None, Some(_)) if !nulls_first => continue,
                    _ => {}
                }
            }
            try_insert(
                Candidate {
                    score,
                    key: KeySource::Slot(slot_idx),
                    single: slot.to_single_slot(),
                },
                &mut top,
                &mut cutoff_val,
            );
        }

        for (k, agg) in &self.overflow {
            let score = spec
                .primary
                .eval(agg.valid_mask as u32, agg.values[0], agg.values[1]);
            try_insert(
                Candidate {
                    score,
                    key: KeySource::Overflow(k.clone()),
                    single: *agg,
                },
                &mut top,
                &mut cutoff_val,
            );
        }

        if let Some(ns) = self.null_slot {
            let score = spec
                .primary
                .eval(ns.valid_mask as u32, ns.values[0], ns.values[1]);
            try_insert(
                Candidate {
                    score,
                    key: KeySource::Null,
                    single: ns,
                },
                &mut top,
                &mut cutoff_val,
            );
        }

        if top.is_empty() {
            return Ok(None);
        }
        top.sort_unstable_by(&cmp_cand);

        let total = top.len();
        let mut out_slots = Vec::with_capacity(total);
        let key_col: ArrowArrayRef = match output_type {
            DataType::Utf8View => {
                let mut builder = arrow_array::builder::StringViewBuilder::with_capacity(total);
                for cand in &top {
                    match key_bytes_of(&cand.key, slots_ref, arena_ref) {
                        Some(b) => {
                            // SAFETY: Every key came from a valid UTF-8 `&str`.
                            let s = unsafe { std::str::from_utf8_unchecked(b) };
                            builder.append_value(s);
                        }
                        None => builder.append_null(),
                    }
                    out_slots.push(cand.single);
                }
                Arc::new(builder.finish())
            }
            _ => {
                let mut keys: Vec<Option<&str>> = Vec::with_capacity(total);
                for cand in &top {
                    match key_bytes_of(&cand.key, slots_ref, arena_ref) {
                        Some(b) => {
                            // SAFETY: Every key came from a valid UTF-8 `&str`.
                            keys.push(Some(unsafe { std::str::from_utf8_unchecked(b) }));
                        }
                        None => keys.push(None),
                    }
                    out_slots.push(cand.single);
                }
                Arc::new(StringArray::from_iter(keys))
            }
        };

        let row_count = out_slots.len();
        let mut cols = Vec::with_capacity(1 + aggs.len());
        cols.push(key_col);
        append_agg_columns_from_slots(&out_slots, aggs, &mut cols);
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?;
        Ok(Some(batch))
    }

    fn into_record_batch(
        self,
        output_type: &DataType,
        aggs: &[AggSpec],
        schema: &SchemaRef,
    ) -> DFResult<Option<RecordBatch>> {
        let total = self.len + usize::from(self.null_slot.is_some()) + self.overflow.len();
        if total == 0 {
            return Ok(None);
        }

        let mut out_slots = Vec::with_capacity(total);
        let key_col: ArrowArrayRef = match output_type {
            DataType::Utf8View => {
                let mut builder = arrow_array::builder::StringViewBuilder::with_capacity(total);
                for slot in &self.slots {
                    if slot.hash != 0 {
                        let b = slot.key_bytes(&self.arena);
                        // SAFETY: Every key inserted came from a valid UTF-8 `&str`.
                        let s = unsafe { std::str::from_utf8_unchecked(b) };
                        builder.append_value(s);
                        out_slots.push(slot.to_single_slot());
                    }
                }
                for (k, agg) in &self.overflow {
                    // SAFETY: Every key inserted into `self.overflow` came from a valid `&str`.
                    let s = unsafe { std::str::from_utf8_unchecked(k) };
                    builder.append_value(s);
                    out_slots.push(*agg);
                }
                if let Some(ns) = self.null_slot {
                    builder.append_null();
                    out_slots.push(ns);
                }
                Arc::new(builder.finish())
            }
            _ => {
                let mut keys: Vec<Option<&str>> = Vec::with_capacity(total);
                for slot in &self.slots {
                    if slot.hash != 0 {
                        let b = slot.key_bytes(&self.arena);
                        // SAFETY: Every key inserted came from a valid UTF-8 `&str`.
                        let s = unsafe { std::str::from_utf8_unchecked(b) };
                        keys.push(Some(s));
                        out_slots.push(slot.to_single_slot());
                    }
                }
                for (k, agg) in &self.overflow {
                    // SAFETY: Every key inserted into `self.overflow` came from a valid `&str`.
                    let s = unsafe { std::str::from_utf8_unchecked(k) };
                    keys.push(Some(s));
                    out_slots.push(*agg);
                }
                if let Some(ns) = self.null_slot {
                    keys.push(None);
                    out_slots.push(ns);
                }
                Arc::new(StringArray::from_iter(keys))
            }
        };

        let row_count = out_slots.len();
        let mut cols = Vec::with_capacity(1 + aggs.len());
        cols.push(key_col);
        append_agg_columns_from_slots(&out_slots, aggs, &mut cols);
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?;
        Ok(Some(batch))
    }
}
