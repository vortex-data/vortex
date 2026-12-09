// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! General physical execution operators for Vortex-backed DataFusion plans:
//! - [`VortexDateTruncAggExec`]: `GROUP BY date_trunc(unit, ts_col)` + `COUNT(*)` using whole-file
//!   `[min, max]` stats to turn constant-bucket files into 0-column exact counts.
//! - [`VortexTopKExec`]: `ORDER BY col DESC/ASC LIMIT K` using whole-file `[min, max]` wave
//!   pruning and fine-grained `ZonedLayout` zone-map Top-K pruning before materializing the
//!   winning `K` rows.
//! - [`optimize_vortex_limit`]: collapses `DataSourceExec(VortexSource)` file groups under small
//!   unordered `GlobalLimitExec(fetch=K)` into a single sequential group so early files satisfy
//!   `LIMIT K` without eagerly opening every remaining file on object storage.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::Array as ArrowArray;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::TimestampMicrosecondArray;
use arrow_array::TimestampMillisecondArray;
use arrow_array::TimestampNanosecondArray;
use arrow_array::TimestampSecondArray;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::types::TimestampMicrosecondType;
use arrow_array::types::TimestampMillisecondType;
use arrow_array::types::TimestampNanosecondType;
use arrow_array::types::TimestampSecondType;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use arrow_schema::TimeUnit;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::arrow::compute::sort_to_indices;
use datafusion_common::arrow::compute::take_record_batch;
use datafusion_common::exec_datafusion_err;
use datafusion_common::stats::Precision as DFPrecision;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::Partitioning;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::aggregates::AggregateMode;
use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_physical_plan::execution_plan::Boundedness;
use datafusion_physical_plan::execution_plan::EmissionType;
use datafusion_physical_plan::limit::GlobalLimitExec;
use datafusion_physical_plan::limit::LocalLimitExec;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future::try_join_all;
use futures::stream;
use vortex::array::MaskFuture;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::stream::ArrayStreamExt;
use vortex::buffer::Buffer;
use vortex::expr::and_collect;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::file::VortexFile;
use vortex::layout::LayoutRef;
use vortex::layout::layouts::struct_::Struct;
use vortex::layout::layouts::zoned::Zoned;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::mask::Mask;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_utils::aliases::hash_map::HashMap;

use crate::VortexSource;
use crate::convert::schema::calculate_physical_schema;
use crate::persistent::opener::VortexOpener;
use crate::persistent::opener::simplify_tautological_conjuncts;

/// Supported `date_trunc` bucket widths in the column's native integer tick units.
fn date_trunc_unit_ticks(unit: &str, ts_unit: TimeUnit) -> Option<i64> {
    let ticks_per_sec: i64 = match ts_unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    };
    let secs = match unit.to_ascii_lowercase().as_str() {
        "second" => 1i64,
        "minute" => 60,
        "hour" => 3_600,
        "day" => 86_400,
        _ => return None,
    };
    secs.checked_mul(ticks_per_sec)
}

fn scalar_to_i64_ticks(sv: &ScalarValue, dt: &DataType) -> Option<i64> {
    match (sv, dt) {
        (ScalarValue::Int64(Some(v)), DataType::Int64) => Some(*v),
        (ScalarValue::TimestampSecond(Some(v), _), DataType::Timestamp(TimeUnit::Second, _)) => {
            Some(*v)
        }
        (
            ScalarValue::TimestampMillisecond(Some(v), _),
            DataType::Timestamp(TimeUnit::Millisecond, _),
        ) => Some(*v),
        (
            ScalarValue::TimestampMicrosecond(Some(v), _),
            DataType::Timestamp(TimeUnit::Microsecond, _),
        ) => Some(*v),
        (
            ScalarValue::TimestampNanosecond(Some(v), _),
            DataType::Timestamp(TimeUnit::Nanosecond, _),
        ) => Some(*v),
        _ => None,
    }
}

fn i64_vec_to_arrow(values: Vec<Option<i64>>, dt: &DataType) -> DFResult<ArrowArrayRef> {
    match dt {
        DataType::Int64 => Ok(Arc::new(Int64Array::from(values))),
        DataType::Timestamp(TimeUnit::Second, tz) => Ok(Arc::new(
            TimestampSecondArray::from(values).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok(Arc::new(
            TimestampMillisecondArray::from(values).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok(Arc::new(
            TimestampMicrosecondArray::from(values).with_timezone_opt(tz.clone()),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => Ok(Arc::new(
            TimestampNanosecondArray::from(values).with_timezone_opt(tz.clone()),
        )),
        _ => Err(exec_datafusion_err!("Unsupported tick DataType: {dt:?}")),
    }
}

fn extract_i64_ticks_from_arrow(arr: &ArrowArrayRef) -> DFResult<Vec<Option<i64>>> {
    match arr.data_type() {
        DataType::Int64 => Ok(arr.as_primitive::<Int64Type>().iter().collect()),
        DataType::Timestamp(TimeUnit::Second, _) => {
            Ok(arr.as_primitive::<TimestampSecondType>().iter().collect())
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => Ok(arr
            .as_primitive::<TimestampMillisecondType>()
            .iter()
            .collect()),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Ok(arr
            .as_primitive::<TimestampMicrosecondType>()
            .iter()
            .collect()),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Ok(arr
            .as_primitive::<TimestampNanosecondType>()
            .iter()
            .collect()),
        other => Err(exec_datafusion_err!("Unsupported tick column: {other:?}")),
    }
}

/// Partial `GROUP BY date_trunc(unit, ts_col)` + `COUNT(*)` directly over a Vortex
/// [`DataSourceExec`].
///
/// For any file whose whole-file `[min, max]` timestamp bounds fall within a single truncated
/// bucket (and have zero nulls), evaluates the bucket count via
/// [`VortexOpener::exact_filtered_row_count`] without reading the timestamp column at all.
/// Files spanning multiple buckets fall back to scanning and bucketing rows normally.
pub struct VortexDateTruncAggExec {
    col_idx: usize,
    unit_ticks: i64,
    num_counts: usize,
    output_ts_type: DataType,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
}

impl fmt::Debug for VortexDateTruncAggExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexDateTruncAggExec")
            .field("col_idx", &self.col_idx)
            .field("unit_ticks", &self.unit_ticks)
            .field("output_ts_type", &self.output_ts_type)
            .finish()
    }
}

impl VortexDateTruncAggExec {
    /// Attempts to replace a `Partial` [`AggregateExec`] performing
    /// `GROUP BY date_trunc(unit, ts_col)` + `COUNT(*)` over a Vortex [`DataSourceExec`].
    pub fn try_from_aggregate(agg: &AggregateExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if *agg.mode() != AggregateMode::Partial
            || !agg.group_expr().is_single()
            || agg.limit_options().is_some()
            || !agg.dynamic_expressions_produced().is_empty()
            || !agg.filter_expr().iter().all(Option::is_none)
        {
            return Ok(None);
        }

        let Some(source_exec) = agg.input().downcast_ref::<DataSourceExec>() else {
            return Ok(None);
        };
        let Some(file_scan_config) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        else {
            return Ok(None);
        };
        let Some(vortex_source) = file_scan_config
            .file_source()
            .downcast_ref::<VortexSource>()
        else {
            return Ok(None);
        };
        if file_scan_config.limit.is_some() {
            return Ok(None);
        }

        // All aggregates must be COUNT(*).
        let aggr_exprs = agg.aggr_expr();
        if aggr_exprs.is_empty() {
            return Ok(None);
        }
        for expr in aggr_exprs {
            if expr.fun().name() != "count" {
                return Ok(None);
            }
            let args = expr.expressions();
            let is_count_star = args.is_empty()
                || (args.len() == 1
                    && args[0]
                        .downcast_ref::<df_expr::Literal>()
                        .is_some_and(|l| !l.value().is_null()));
            if !is_count_star {
                return Ok(None);
            }
        }

        // Single group expression: `date_trunc('<unit>', Column(col_idx))`.
        let [(g0, _)] = agg.group_expr().expr() else {
            return Ok(None);
        };
        let Some(sf) = g0.downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };
        if sf.fun().name() != "date_trunc" || sf.args().len() != 2 {
            return Ok(None);
        }
        let Some(unit_lit) = sf.args()[0].downcast_ref::<df_expr::Literal>() else {
            return Ok(None);
        };
        let unit_str = match unit_lit.value() {
            ScalarValue::Utf8(Some(s)) | ScalarValue::Utf8View(Some(s)) => s.as_str(),
            _ => return Ok(None),
        };
        let Some(col) = sf.args()[1].downcast_ref::<df_expr::Column>() else {
            return Ok(None);
        };
        let col_idx = col.index();
        let input_dt = agg.input_schema().field(col_idx).data_type().clone();
        let output_ts_type = agg.schema().field(0).data_type().clone();
        if input_dt != output_ts_type {
            return Ok(None);
        }
        let DataType::Timestamp(ts_unit, _) = &input_dt else {
            return Ok(None);
        };
        let Some(unit_ticks) = date_trunc_unit_ticks(unit_str, *ts_unit) else {
            return Ok(None);
        };

        Ok(Some(Arc::new(Self {
            col_idx,
            unit_ticks,
            num_counts: aggr_exprs.len(),
            output_ts_type,
            schema: agg.schema(),
            properties: Arc::clone(agg.properties()),
            source_exec: Arc::new(source_exec.clone()),
            file_scan_config: Arc::new(file_scan_config.clone()),
            vortex_source: Arc::new(vortex_source.clone()),
        })))
    }
}

impl DisplayAs for VortexDateTruncAggExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        write!(
            f,
            "VortexDateTruncAggExec: col={}, unit_ticks={}",
            self.col_idx, self.unit_ticks
        )
    }
}

impl ExecutionPlan for VortexDateTruncAggExec {
    fn name(&self) -> &str {
        "VortexDateTruncAggExec"
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        self.source_exec.apply_expressions(f)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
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
        let object_store = context
            .runtime_env()
            .object_store(&self.file_scan_config.object_store_url)?;
        let opener = self.vortex_source.create_vortex_opener(
            object_store,
            &self.file_scan_config,
            partition,
        )?;
        let files: Vec<PartitionedFile> = self.file_scan_config.file_groups[partition]
            .files()
            .to_vec();
        let col_idx = self.col_idx;
        let unit_ticks = self.unit_ticks;
        let num_counts = self.num_counts;
        let output_ts_type = self.output_ts_type.clone();
        let schema = Arc::clone(&self.schema);
        let schema_stream = Arc::clone(&self.schema);

        let fut = async move {
            let mut counts: HashMap<Option<i64>, i64> = HashMap::default();
            for file in files {
                // Open the VortexFile once so its footer is populated in `FileMetadataCache`
                // before stats + exact count run concurrently (avoids duplicate cold footer GETs!).
                drop(opener.open_vortex_file(&file).await?);
                let mut handled = false;
                let (stats_opt, count_opt) = futures::try_join!(
                    opener.projected_column_stats(&file, col_idx),
                    opener.exact_filtered_row_count(&file),
                )?;
                if let Some((row_count, stats)) = stats_opt {
                    if row_count == 0 {
                        handled = true;
                    } else if stats.null_count == DFPrecision::Exact(0)
                        && let (Some(min_sv), Some(max_sv)) =
                            (stats.min_value.get_value(), stats.max_value.get_value())
                        && let (Some(min_v), Some(max_v)) = (
                            scalar_to_i64_ticks(min_sv, &output_ts_type),
                            scalar_to_i64_ticks(max_sv, &output_ts_type),
                        )
                    {
                        let b_min = min_v.div_euclid(unit_ticks) * unit_ticks;
                        let b_max = max_v.div_euclid(unit_ticks) * unit_ticks;
                        if b_min == b_max
                            && let Some(cnt) = count_opt
                        {
                            if cnt > 0 {
                                *counts.entry(Some(b_min)).or_insert(0) += cnt as i64;
                            }
                            handled = true;
                        }
                    }
                }
                if handled {
                    continue;
                }

                // General fallback: stream the file through FileOpener and bucket each row.
                let mut stream = FileOpener::open(&opener, file)?.await?;
                while let Some(batch) = stream.try_next().await? {
                    let ticks = extract_i64_ticks_from_arrow(batch.column(col_idx))?;
                    for t in ticks {
                        let key = t.map(|v| v.div_euclid(unit_ticks) * unit_ticks);
                        *counts.entry(key).or_insert(0) += 1;
                    }
                }
            }

            if counts.is_empty() {
                return Ok(None);
            }
            let mut keys = Vec::with_capacity(counts.len());
            let mut vals = Vec::with_capacity(counts.len());
            for (k, v) in counts {
                keys.push(k);
                vals.push(v);
            }
            let row_count = vals.len();
            let key_arr = i64_vec_to_arrow(keys, &output_ts_type)?;
            let cnt_arr: ArrowArrayRef = Arc::new(Int64Array::from(vals));
            let mut cols = Vec::with_capacity(1 + num_counts);
            cols.push(key_arr);
            for _ in 0..num_counts {
                cols.push(Arc::clone(&cnt_arr));
            }
            let batch = RecordBatch::try_new_with_options(
                schema,
                cols,
                &RecordBatchOptions::new().with_row_count(Some(row_count)),
            )?;
            Ok(Some(batch))
        };

        let s = stream::once(fut).filter_map(|r| async move {
            match r {
                Ok(Some(b)) => Some(Ok(b)),
                Ok(None) => None,
                Err(e) => Some(Err(e)),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema_stream, s)))
    }
}

/// General Top-K execution plan (`ORDER BY col DESC/ASC LIMIT K`) over a Vortex
/// [`DataSourceExec`].
///
/// 1. Probes whole-file `[min, max]` stats on the sort column across all files in parallel.
/// 2. Orders files by bound optimism (`max DESC` / `min ASC`) and scans files in waves, stopping
///    as soon as `K` rows beat the next file's best possible value.
/// 3. Within each file, reads the sort column's fine-grained `ZonedLayout` zone map, scans zones
///    in descending/ascending zone-bound order while evaluating the file's filter (including any
///    `vortex.indexed` auxiliary indexes), and materializes all projected output columns ONLY for
///    the final winning `<= K` row indices.
pub struct VortexTopKExec {
    sort_col_idx: usize,
    sort_col_name: String,
    sort_col_type: DataType,
    descending: bool,
    nulls_first: bool,
    fetch: usize,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
}

impl fmt::Debug for VortexTopKExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexTopKExec")
            .field("sort_col", &self.sort_col_name)
            .field("descending", &self.descending)
            .field("fetch", &self.fetch)
            .finish()
    }
}

impl VortexTopKExec {
    /// Attempts to replace a Top-K `SortExec` (or `SortPreservingMergeExec(SortExec)`) over a
    /// Vortex [`DataSourceExec`] with [`VortexTopKExec`].
    pub fn try_from_plan(plan: &Arc<dyn ExecutionPlan>) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let (sort_exprs, fetch, below_sort, wrap_proj): (
            &LexOrdering,
            usize,
            &Arc<dyn ExecutionPlan>,
            Option<&ProjectionExec>,
        ) = if let Some(spm) = plan.downcast_ref::<SortPreservingMergeExec>() {
            let Some(fetch) = spm.fetch() else {
                return Ok(None);
            };
            if let Some(sort) = spm.input().downcast_ref::<SortExec>() {
                (spm.expr(), fetch, sort.input(), None)
            } else if let Some(proj) = spm.input().downcast_ref::<ProjectionExec>()
                && let Some(sort) = proj.input().downcast_ref::<SortExec>()
            {
                (sort.expr(), fetch, sort.input(), Some(proj))
            } else {
                return Ok(None);
            }
        } else if let Some(sort) = plan.downcast_ref::<SortExec>() {
            let Some(fetch) = sort.fetch() else {
                return Ok(None);
            };
            if sort.preserve_partitioning() {
                return Ok(None);
            }
            (sort.expr(), fetch, sort.input(), None)
        } else {
            return Ok(None);
        };

        if fetch == 0 || sort_exprs.len() != 1 {
            return Ok(None);
        }
        let sort_expr: &PhysicalSortExpr = &sort_exprs[0];
        let Some(col) = sort_expr.expr.downcast_ref::<df_expr::Column>() else {
            return Ok(None);
        };

        let source_plan =
            if let Some(coal) = below_sort.downcast_ref::<CoalescePartitionsExec>() {
                coal.input()
            } else {
                below_sort
            };
        let Some(source_exec) = source_plan.downcast_ref::<DataSourceExec>() else {
            return Ok(None);
        };
        let Some(file_scan_config) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        else {
            return Ok(None);
        };
        let Some(vortex_source) = file_scan_config
            .file_source()
            .downcast_ref::<VortexSource>()
        else {
            return Ok(None);
        };
        if file_scan_config.limit.is_some()
            || !file_scan_config.table_partition_cols().is_empty()
        {
            return Ok(None);
        }

        let schema = source_exec.schema();
        let sort_col_idx = col.index();
        let sort_field = schema.field(sort_col_idx);
        let sort_col_type = sort_field.data_type().clone();
        if !matches!(
            sort_col_type,
            DataType::Int64
                | DataType::Timestamp(
                    TimeUnit::Second
                        | TimeUnit::Millisecond
                        | TimeUnit::Microsecond
                        | TimeUnit::Nanosecond,
                    _
                )
        ) {
            return Ok(None);
        }

        let eq_props = EquivalenceProperties::new_with_orderings(
            Arc::clone(&schema),
            [sort_exprs.clone()],
        );
        let properties = Arc::new(PlanProperties::new(
            eq_props,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        let topk: Arc<dyn ExecutionPlan> = Arc::new(Self {
            sort_col_idx,
            sort_col_name: sort_field.name().clone(),
            sort_col_type,
            descending: sort_expr.options.descending,
            nulls_first: sort_expr.options.nulls_first,
            fetch,
            schema,
            properties,
            source_exec: Arc::new(source_exec.clone()),
            file_scan_config: Arc::new(file_scan_config.clone()),
            vortex_source: Arc::new(vortex_source.clone()),
        });
        if let Some(proj) = wrap_proj {
            Ok(Some(Arc::new(ProjectionExec::try_new(
                proj.expr().to_vec(),
                topk,
            )?)))
        } else {
            Ok(Some(topk))
        }
    }
}

impl DisplayAs for VortexTopKExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        write!(
            f,
            "VortexTopKExec: sort={} {}, fetch={}",
            self.sort_col_name,
            if self.descending { "DESC" } else { "ASC" },
            self.fetch
        )
    }
}

impl ExecutionPlan for VortexTopKExec {
    fn name(&self) -> &str {
        "VortexTopKExec"
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        self.source_exec.apply_expressions(f)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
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
        if partition != 0 {
            return Err(exec_datafusion_err!(
                "VortexTopKExec only has 1 output partition, got {partition}"
            ));
        }
        let object_store = context
            .runtime_env()
            .object_store(&self.file_scan_config.object_store_url)?;
        let opener = Arc::new(self.vortex_source.create_vortex_opener(
            object_store,
            &self.file_scan_config,
            0,
        )?);
        let all_files: Vec<PartitionedFile> = self
            .file_scan_config
            .file_groups
            .iter()
            .flat_map(|g| g.files().iter().cloned())
            .collect();

        let sort_col_idx = self.sort_col_idx;
        let sort_col_name = self.sort_col_name.clone();
        let sort_col_type = self.sort_col_type.clone();
        let descending = self.descending;
        let nulls_first = self.nulls_first;
        let fetch = self.fetch;
        let schema = Arc::clone(&self.schema);
        let schema_stream = Arc::clone(&self.schema);

        let fut = async move {
            if all_files.is_empty() {
                return Ok(None);
            }

            // Step 1: Probe whole-file [min, max] bounds on sort_col_idx across all files in parallel.
            let stat_futs = all_files.iter().enumerate().map(|(idx, file)| {
                let opener = Arc::clone(&opener);
                let sort_col_type = sort_col_type.clone();
                let file = file.clone();
                async move {
                    let bound = match opener.projected_column_stats(&file, sort_col_idx).await? {
                        Some((0, _)) => return Ok::<_, datafusion_common::DataFusionError>(None),
                        Some((_, stats)) => {
                            let min_v = stats
                                .min_value
                                .get_value()
                                .and_then(|sv| scalar_to_i64_ticks(sv, &sort_col_type));
                            let max_v = stats
                                .max_value
                                .get_value()
                                .and_then(|sv| scalar_to_i64_ticks(sv, &sort_col_type));
                            (min_v, max_v)
                        }
                        None => (None, None),
                    };
                    Ok(Some((idx, file, bound.0, bound.1)))
                }
            });
            let mut candidates: Vec<(usize, PartitionedFile, Option<i64>, Option<i64>)> =
                try_join_all(stat_futs)
                    .await?
                    .into_iter()
                    .flatten()
                    .collect();

            // Order files by bound optimism: highest max first for DESC, lowest min first for ASC.
            candidates.sort_by(|a, b| {
                if descending {
                    let ka = a.3.unwrap_or(i64::MAX);
                    let kb = b.3.unwrap_or(i64::MAX);
                    kb.cmp(&ka).then_with(|| a.0.cmp(&b.0))
                } else {
                    let ka = a.2.unwrap_or(i64::MIN);
                    let kb = b.2.unwrap_or(i64::MIN);
                    ka.cmp(&kb).then_with(|| a.0.cmp(&b.0))
                }
            });

            // Maintain Top-K candidates: either (sort_val, file_idx, row_id) from indexed/zoned
            // files or fallback materialized Arrow batches.
            let mut top_rows: Vec<(Option<i64>, usize, u64)> = Vec::new();
            let mut opened_files: HashMap<usize, (PartitionedFile, VortexFile)> =
                HashMap::default();
            let mut fallback_batches: Vec<RecordBatch> = Vec::new();

            let is_better = |a: Option<i64>, b: Option<i64>| -> bool {
                match (a, b) {
                    (None, None) => false,
                    (None, Some(_)) => nulls_first,
                    (Some(_), None) => !nulls_first,
                    (Some(x), Some(y)) => {
                        if descending {
                            x > y
                        } else {
                            x < y
                        }
                    }
                }
            };
            let sort_key_cmp = |a: &(Option<i64>, usize, u64), b: &(Option<i64>, usize, u64)| {
                match (a.0, b.0) {
                    (None, None) => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)),
                    (None, Some(_)) => {
                        if nulls_first {
                            std::cmp::Ordering::Less
                        } else {
                            std::cmp::Ordering::Greater
                        }
                    }
                    (Some(_), None) => {
                        if nulls_first {
                            std::cmp::Ordering::Greater
                        } else {
                            std::cmp::Ordering::Less
                        }
                    }
                    (Some(x), Some(y)) => {
                        let c = if descending { y.cmp(&x) } else { x.cmp(&y) };
                        c.then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                    }
                }
            };

            for (f_idx, file, file_min, file_max) in candidates {
                // Wave-level file pruning!
                if fallback_batches.is_empty() && top_rows.len() >= fetch {
                    if let Some(thresh) = top_rows[fetch - 1].0 {
                        let can_beat = if descending {
                            file_max.is_none_or(|m| m > thresh)
                        } else {
                            file_min.is_none_or(|m| m < thresh)
                        };
                        if !can_beat {
                            break;
                        }
                    }
                }

                // Try zone-pruned fast path on this file!
                match scan_file_topk_zoned(
                    &opener,
                    &file,
                    f_idx,
                    &sort_col_name,
                    &sort_col_type,
                    descending,
                    fetch,
                    &mut top_rows,
                    &sort_key_cmp,
                    &is_better,
                )
                .await?
                {
                    Some(vxf) => {
                        opened_files.insert(f_idx, (file, vxf));
                    }
                    None => {
                        // General fallback: stream through FileOpener.
                        let mut s = FileOpener::open(opener.as_ref(), file)?.await?;
                        while let Some(b) = s.try_next().await? {
                            if b.num_rows() > 0 {
                                fallback_batches.push(b);
                            }
                        }
                    }
                }
            }

            if !fallback_batches.is_empty() {
                // Materialize any zoned winners into fallback_batches, concat, and sort top-K.
                if !top_rows.is_empty() {
                    if let Some(b) = materialize_topk_winners(
                        &opener,
                        &opened_files,
                        &top_rows,
                        &schema,
                    )
                    .await?
                    {
                        fallback_batches.push(b);
                    }
                }
                let combined = concat_batches(&schema, &fallback_batches)?;
                if combined.num_rows() == 0 {
                    return Ok(None);
                }
                let sort_col = combined.column(sort_col_idx);
                let sort_opts = arrow_schema::SortOptions {
                    descending,
                    nulls_first,
                };
                let indices = sort_to_indices(sort_col, Some(sort_opts), Some(fetch))?;
                let taken = take_record_batch(&combined, &indices)?;
                return Ok(Some(taken));
            }

            if top_rows.is_empty() {
                return Ok(None);
            }
            top_rows.sort_by(sort_key_cmp);
            top_rows.truncate(fetch);
            let batch = materialize_topk_winners(&opener, &opened_files, &top_rows, &schema).await?;
            Ok(batch)
        };

        let s = stream::once(fut).filter_map(|r| async move {
            match r {
                Ok(Some(b)) => Some(Ok(b)),
                Ok(None) => None,
                Err(e) => Some(Err(e)),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema_stream, s)))
    }
}

/// Inspects a file's root `Struct` layout to find the fine-grained `Zoned` layout for `col_name`.
fn find_zoned_child(layout: &LayoutRef, col_name: &str) -> Option<LayoutRef> {
    let s = layout.as_opt::<Struct>()?;
    let fields = layout.dtype().as_struct_fields_opt()?;
    let idx = fields.find(col_name)?;
    let child_idx = s.slot_to_child(idx + 1)?;
    let children = layout.children().ok()?;
    let child = children.get(child_idx)?.clone();
    if child.is::<Zoned>() {
        Some(child)
    } else {
        None
    }
}

/// Scans a single file using its `ZonedLayout` 8,192-row zone maps on `sort_col_name` +
/// `LayoutReader` filter evaluation, updating `top_rows` in-place.
/// Returns `Ok(Some(vxf))` if handled via the zoned path, or `Ok(None)` to fall back.
#[expect(clippy::too_many_arguments)]
async fn scan_file_topk_zoned<F, G>(
    opener: &VortexOpener,
    file: &PartitionedFile,
    f_idx: usize,
    sort_col_name: &str,
    sort_col_type: &DataType,
    descending: bool,
    fetch: usize,
    top_rows: &mut Vec<(Option<i64>, usize, u64)>,
    sort_key_cmp: &F,
    is_better: &G,
) -> DFResult<Option<VortexFile>>
where
    F: Fn(&(Option<i64>, usize, u64), &(Option<i64>, usize, u64)) -> std::cmp::Ordering,
    G: Fn(Option<i64>, Option<i64>) -> bool,
{
    if file.range.is_some() {
        return Ok(None);
    }
    let vxf = opener.open_vortex_file(file).await?;
    let row_count = vxf.row_count();
    if row_count == 0 {
        return Ok(Some(vxf));
    }
    let Some(zoned_layout) = find_zoned_child(vxf.footer().layout(), sort_col_name) else {
        return Ok(None);
    };
    let Some(zoned) = zoned_layout.as_opt::<Zoned>() else {
        return Ok(None);
    };
    let Some(fine_zm) = zoned.zone_maps().last() else {
        return Ok(None);
    };
    let zone_len = fine_zm.zone_len() as u64;
    let num_zones = row_count.div_ceil(zone_len);

    // Adapt and convert filter.
    let this_file_schema = opener.file_physical_schema(file, &vxf)?;
    let expr_adapter = opener.expr_adapter_factory.create(
        Arc::clone(opener.table_schema.file_schema()),
        Arc::clone(&this_file_schema),
    )?;
    let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
    let (filter, _dynamic_filters) = opener.split_dynamic_filters();
    // Dynamic filters pushed from the replaced `SortExec(fetch=K)` are pruning hints only —
    // `VortexTopKExec` enforces the exact Top-K threshold directly via file + zone-map bounds.
    let filter = filter
        .map(|f| simplifier.simplify(expr_adapter.rewrite(f)?))
        .transpose()?;
    let mut native_filters = Vec::new();
    if let Some(filter) = &filter {
        for expr in split_conjunction(filter) {
            match opener.expression_converter.try_convert(expr, &this_file_schema)? {
                Some(converted) => native_filters.push(converted),
                None => return Ok(None), // residual filter -> fallback
            }
        }
    }
    let native_filters = simplify_tautological_conjuncts(&vxf, native_filters).await;
    let native_filter = and_collect(native_filters)
        .map(|f| f.bind(vxf.dtype())?.optimize_recursive())
        .transpose()
        .map_err(|e| exec_datafusion_err!("Bind filter failed: {e}"))?;

    if let Some(ref nf) = native_filter
        && vxf.can_prune_bound_async(nf).await.unwrap_or(false)
    {
        return Ok(Some(vxf));
    }

    // Read the fine-grained zone table (min, max) for sort_col_name in 1 tiny read!
    let zoned_children = zoned_layout
        .children()
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let zm_layout = zoned_children
        .get(zoned.zone_maps().len())
        .ok_or_else(|| exec_datafusion_err!("Missing zone map child layout"))?
        .clone();
    let zm_reader = zm_layout
        .new_reader(
            Arc::from("topk_zones"),
            vxf.segment_source(),
            vxf.session(),
            &Default::default(),
        )
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let zm_len = zm_layout.row_count();
    let zm_bound = vortex::expr::BoundExpression::new_root(zm_layout.dtype().clone());
    let zm_arr = zm_reader
        .projection_evaluation(&(0..zm_len), &zm_bound, MaskFuture::new_true(zm_len as usize))
        .map_err(|e| exec_datafusion_err!("{e}"))?
        .await
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let mut exec_ctx = vxf.session().create_execution_ctx();
    let zm_struct = zm_arr
        .execute::<StructArray>(&mut exec_ctx)
        .map_err(|e| exec_datafusion_err!("{e}"))?;

    let find_stat_field = |needle: &str| -> Option<usize> {
        zm_struct
            .struct_fields()
            .names()
            .iter()
            .position(|n| n.as_ref().contains(needle))
    };
    let min_col_idx = find_stat_field("min");
    let max_col_idx = find_stat_field("max");
    let (Some(min_idx), Some(max_idx)) = (min_col_idx, max_col_idx) else {
        return Ok(None);
    };

    let field_hint = Field::new("", sort_col_type.clone(), true);
    let min_arrow = zm_struct
        .unmasked_field(min_idx)
        .clone()
        .execute_arrow(Some(&field_hint), &mut exec_ctx)
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let max_arrow = zm_struct
        .unmasked_field(max_idx)
        .clone()
        .execute_arrow(Some(&field_hint), &mut exec_ctx)
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let zone_mins = extract_i64_ticks_from_arrow(&min_arrow)?;
    let zone_maxs = extract_i64_ticks_from_arrow(&max_arrow)?;

    let layout_reader = vxf
        .layout_reader()
        .map_err(|e| exec_datafusion_err!("{e}"))?;

    // Step 1: Collect zones whose sort-column bound can still improve our Top-K threshold.
    let initial_thresh = if top_rows.len() >= fetch {
        top_rows[fetch - 1].0
    } else {
        None
    };
    let mut competitive_zones: Vec<(u64, Option<i64>, Option<i64>)> = (0..num_zones)
        .filter_map(|z| {
            let zi = z as usize;
            let z_min = zone_mins.get(zi).copied().flatten();
            let z_max = zone_maxs.get(zi).copied().flatten();
            if let Some(th) = initial_thresh {
                let can_beat = if descending {
                    z_max.is_none_or(|m| m > th)
                } else {
                    z_min.is_none_or(|m| m < th)
                };
                if !can_beat {
                    return None;
                }
            }
            Some((z, z_min, z_max))
        })
        .collect();
    if competitive_zones.is_empty() {
        return Ok(Some(vxf));
    }

    // Step 2: Run `pruning_evaluation` across all competitive zones in parallel (touches only
    // cached FTS index + tiny column zone maps, never data columns!).
    let mut surviving_zones: Vec<(u64, Option<i64>, Option<i64>)> = Vec::new();
    if let Some(ref nf) = native_filter {
        for batch in competitive_zones.chunks(256) {
            let futs = batch.iter().map(|&(z, z_min, z_max)| {
                let layout_reader = Arc::clone(&layout_reader);
                let nf = nf.clone();
                async move {
                    let z_start = z * zone_len;
                    let z_end = (z_start + zone_len).min(row_count);
                    let z_len = (z_end - z_start) as usize;
                    let pruned = layout_reader
                        .pruning_evaluation(&(z_start..z_end), &nf, Mask::new_true(z_len))
                        .map_err(|e| exec_datafusion_err!("{e}"))?
                        .await
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    Ok::<_, datafusion_common::DataFusionError>(
                        (!pruned.all_false()).then_some((z, z_min, z_max)),
                    )
                }
            });
            for hit in try_join_all(futs).await? {
                if let Some(item) = hit {
                    surviving_zones.push(item);
                }
            }
        }
    } else {
        surviving_zones.append(&mut competitive_zones);
    }
    if surviving_zones.is_empty() {
        return Ok(Some(vxf));
    }

    // Step 3: Coalesce adjacent surviving zones into contiguous ranges of up to 16 zones
    // (131,072 rows ≈ one 1 MiB sort-column data block) so every data block is read AT MOST ONCE,
    // eliminating multi-wave read amplification on multi-key sorted files!
    const MAX_COALESCED_ZONES: u64 = 16;
    struct CoalescedRange {
        row_range: Range<u64>,
        min_val: Option<i64>,
        max_val: Option<i64>,
    }
    let mut ranges: Vec<CoalescedRange> = Vec::new();
    for (z, z_min, z_max) in surviving_zones {
        let z_start = z * zone_len;
        let z_end = (z_start + zone_len).min(row_count);
        let max_span = MAX_COALESCED_ZONES * zone_len;
        if let Some(last) = ranges.last_mut()
            && z_start == last.row_range.end
            && (z_end - last.row_range.start) <= max_span
        {
            last.row_range.end = z_end;
            last.min_val = match (last.min_val, z_min) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            };
            last.max_val = match (last.max_val, z_max) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
        } else {
            ranges.push(CoalescedRange {
                row_range: z_start..z_end,
                min_val: z_min,
                max_val: z_max,
            });
        }
    }

    // Sort coalesced ranges by bound optimism (highest max first for DESC, lowest min first for ASC).
    ranges.sort_by(|a, b| {
        if descending {
            b.max_val
                .unwrap_or(i64::MAX)
                .cmp(&a.max_val.unwrap_or(i64::MAX))
                .then_with(|| a.row_range.start.cmp(&b.row_range.start))
        } else {
            a.min_val
                .unwrap_or(i64::MIN)
                .cmp(&b.min_val.unwrap_or(i64::MIN))
                .then_with(|| a.row_range.start.cmp(&b.row_range.start))
        }
    });

    let sort_expr = get_item(sort_col_name, root())
        .bind(vxf.dtype())
        .map_err(|e| exec_datafusion_err!("{e}"))?;

    // Step 4: Evaluate coalesced ranges in parallel waves of 64, pruning remaining waves once
    // no remaining range can beat our Top-K threshold!
    let mut queue: VecDeque<CoalescedRange> = ranges.into();
    const WAVE_RANGES: usize = 64;

    while !queue.is_empty() {
        let thresh = if top_rows.len() >= fetch {
            top_rows[fetch - 1].0
        } else {
            None
        };
        if let Some(th) = thresh {
            let best_remaining = if descending {
                queue[0].max_val
            } else {
                queue[0].min_val
            };
            let can_beat = if descending {
                best_remaining.is_none_or(|m| m > th)
            } else {
                best_remaining.is_none_or(|m| m < th)
            };
            if !can_beat {
                break;
            }
        }

        let mut wave: Vec<Range<u64>> = Vec::with_capacity(WAVE_RANGES);
        while wave.len() < WAVE_RANGES {
            let Some(item) = queue.pop_front() else {
                break;
            };
            if let Some(th) = thresh {
                let can_beat = if descending {
                    item.max_val.is_none_or(|m| m > th)
                } else {
                    item.min_val.is_none_or(|m| m < th)
                };
                if !can_beat {
                    queue.clear();
                    break;
                }
            }
            wave.push(item.row_range);
        }
        if wave.is_empty() {
            continue;
        }

        // Evaluate filter + sort column across this wave in parallel!
        let wave_futs = wave.into_iter().map(|z_range| {
            let layout_reader = Arc::clone(&layout_reader);
            let native_filter = native_filter.clone();
            let sort_expr = sort_expr.clone();
            let session = vxf.session().clone();
            let field_hint = field_hint.clone();
            async move {
                let z_len = (z_range.end - z_range.start) as usize;
                let final_mask = match &native_filter {
                    Some(nf) => {
                        let pruned = layout_reader
                            .pruning_evaluation(&z_range, nf, Mask::new_true(z_len))
                            .map_err(|e| exec_datafusion_err!("{e}"))?
                            .await
                            .map_err(|e| exec_datafusion_err!("{e}"))?;
                        if pruned.all_false() {
                            return Ok::<_, datafusion_common::DataFusionError>(Vec::new());
                        }
                        layout_reader
                            .filter_evaluation(&z_range, nf, MaskFuture::ready(pruned))
                            .map_err(|e| exec_datafusion_err!("{e}"))?
                            .await
                            .map_err(|e| exec_datafusion_err!("{e}"))?
                    }
                    None => Mask::new_true(z_len),
                };
                if final_mask.all_false() {
                    return Ok::<_, datafusion_common::DataFusionError>(Vec::new());
                }
                let arr = layout_reader
                    .projection_evaluation(
                        &z_range,
                        &sort_expr,
                        MaskFuture::ready(final_mask.clone()),
                    )
                    .map_err(|e| exec_datafusion_err!("{e}"))?
                    .await
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let mut ctx = session.create_execution_ctx();
                let arrow_vals = arr
                    .execute_arrow(Some(&field_hint), &mut ctx)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;
                let ticks = extract_i64_ticks_from_arrow(&arrow_vals)?;
                let mut hits = Vec::with_capacity(ticks.len());
                match final_mask {
                    Mask::AllTrue(_) => {
                        for (off, val) in ticks.into_iter().enumerate() {
                            hits.push((val, z_range.start + off as u64));
                        }
                    }
                    Mask::AllFalse(_) => {}
                    Mask::Values(mv) => {
                        for (&idx, val) in mv.indices().iter().zip(ticks.into_iter()) {
                            hits.push((val, z_range.start + idx as u64));
                        }
                    }
                }
                Ok(hits)
            }
        });

        let wave_results = try_join_all(wave_futs).await?;
        let batch_thresh = if top_rows.len() >= fetch {
            Some(top_rows[fetch - 1].0)
        } else {
            None
        };
        for hits in wave_results {
            for (val, row_id) in hits {
                if batch_thresh.is_none_or(|th| is_better(val, th)) {
                    top_rows.push((val, f_idx, row_id));
                }
            }
        }
        top_rows.sort_by(sort_key_cmp);
        top_rows.truncate(fetch);
    }

    Ok(Some(vxf))
}

/// Materializes all projected output columns for ONLY the winning `top_rows` (preserving their
/// exact sorted order!).
async fn materialize_topk_winners(
    opener: &VortexOpener,
    opened_files: &HashMap<usize, (PartitionedFile, VortexFile)>,
    top_rows: &[(Option<i64>, usize, u64)],
    output_schema: &SchemaRef,
) -> DFResult<Option<RecordBatch>> {
    if top_rows.is_empty() {
        return Ok(None);
    }
    // Group winning row IDs by file, remembering each winner's final output position.
    let mut by_file: BTreeMap<usize, Vec<(u64, usize)>> = BTreeMap::new();
    for (out_pos, &(_, f_idx, row_id)) in top_rows.iter().enumerate() {
        by_file.entry(f_idx).or_default().push((row_id, out_pos));
    }

    let mut batches: Vec<RecordBatch> = Vec::with_capacity(by_file.len());
    let mut batch_row_out_pos: Vec<usize> = Vec::with_capacity(top_rows.len());

    for (f_idx, mut rows) in by_file {
        rows.sort_unstable_by_key(|&(row_id, _)| row_id);
        let (file, vxf) = opened_files
            .get(&f_idx)
            .ok_or_else(|| exec_datafusion_err!("Missing opened file {f_idx}"))?;
        let this_file_schema = opener.file_physical_schema(file, vxf)?;
        let expr_adapter = opener.expr_adapter_factory.create(
            Arc::clone(opener.table_schema.file_schema()),
            Arc::clone(&this_file_schema),
        )?;
        let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
        let adapted_proj = opener
            .projection
            .clone()
            .try_map_exprs(|p| simplifier.simplify(expr_adapter.rewrite(p)?))?;
        let processed = opener.expression_converter.split_projection(
            adapted_proj,
            &this_file_schema,
            output_schema.as_ref(),
        )?;
        let scan_projection = processed
            .scan_projection
            .bind(vxf.dtype())
            .and_then(|p| p.optimize_recursive())
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let stream_schema = calculate_physical_schema(
            scan_projection.dtype(),
            &processed.scan_reference_schema,
            &vxf.session().arrow(),
        )?;
        let leftover_projection = processed.leftover_projection.try_map_exprs(|expr| {
            datafusion_physical_expr::utils::reassign_expr_columns(expr, &stream_schema)
        })?;
        let projector = leftover_projection.make_projector(&stream_schema)?;
        let target_field = Field::new_struct("", stream_schema.fields().clone(), false);

        let row_ids: Buffer<u64> = rows.iter().map(|&(r, _)| r).collect();
        let strict = StrictSortedBuffer::try_new(row_ids)
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let layout_reader = vxf
            .layout_reader()
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let chunks = ScanBuilder::new(vxf.session().clone(), layout_reader)
            .with_projection(scan_projection)
            .with_selection(Selection::IncludeByIndex(strict))
            .with_ordered(true)
            .into_array_stream()
            .map_err(|e| exec_datafusion_err!("{e}"))?
            .read_all()
            .await
            .map_err(|e| exec_datafusion_err!("{e}"))?;

        let mut ctx = vxf.session().create_execution_ctx();
        let arrow_arr = chunks
            .execute_arrow(Some(&target_field), &mut ctx)
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        let raw_batch = RecordBatch::from(arrow_arr.as_struct());
        let projected = projector.project_batch(&raw_batch)?;
        let (_, cols, rcnt) = projected.into_parts();
        let out_batch = RecordBatch::try_new_with_options(
            Arc::clone(output_schema),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(rcnt)),
        )?;
        batches.push(out_batch);
        for &(_, out_pos) in &rows {
            batch_row_out_pos.push(out_pos);
        }
    }

    let combined = concat_batches(output_schema, &batches)?;
    // Reorder combined rows into the exact final `top_rows` order!
    let mut inv = vec![0u32; batch_row_out_pos.len()];
    for (src_idx, &dst_idx) in batch_row_out_pos.iter().enumerate() {
        inv[dst_idx] = src_idx as u32;
    }
    let take_idx = arrow_array::UInt32Array::from(inv);
    let ordered = take_record_batch(&combined, &take_idx)?;
    Ok(Some(ordered))
}

/// Optimizes small unordered `GlobalLimitExec(fetch=K, skip=0)` OR
/// `CoalescePartitionsExec(fetch=K)` directly above a Vortex [`DataSourceExec`] by collapsing
/// `file_groups` into a single sequential group so early files satisfy `LIMIT K` without eagerly
/// opening every remaining file on object storage.
pub fn optimize_vortex_limit(
    plan: &Arc<dyn ExecutionPlan>,
) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
    let (fetch, source_plan, wrap_global) = if let Some(gl) = plan.downcast_ref::<GlobalLimitExec>()
    {
        let Some(fetch) = gl.fetch() else {
            return Ok(None);
        };
        if gl.skip() != 0 || fetch == 0 || fetch > 10_000 {
            return Ok(None);
        }
        let coal = gl.input().downcast_ref::<CoalescePartitionsExec>();
        let after_coal = coal.map_or(gl.input(), CoalescePartitionsExec::input);
        let local_limit = after_coal.downcast_ref::<LocalLimitExec>();
        let source_plan = local_limit.map_or(after_coal, LocalLimitExec::input);
        (fetch, source_plan, true)
    } else if let Some(coal) = plan.downcast_ref::<CoalescePartitionsExec>() {
        let Some(fetch) = coal.fetch() else {
            return Ok(None);
        };
        if fetch == 0 || fetch > 10_000 {
            return Ok(None);
        }
        let local_limit = coal.input().downcast_ref::<LocalLimitExec>();
        let source_plan = local_limit.map_or(coal.input(), LocalLimitExec::input);
        (fetch, source_plan, false)
    } else {
        return Ok(None);
    };

    let Some(source_exec) = source_plan.downcast_ref::<DataSourceExec>() else {
        return Ok(None);
    };
    let Some(fsc) = source_exec.data_source().downcast_ref::<FileScanConfig>() else {
        return Ok(None);
    };
    if fsc.file_source().downcast_ref::<VortexSource>().is_none() || fsc.file_groups.len() <= 1 {
        return Ok(None);
    }

    let all_files: Vec<PartitionedFile> = fsc
        .file_groups
        .iter()
        .flat_map(|g| g.files().iter().cloned())
        .collect();
    let new_fsc = FileScanConfigBuilder::from(fsc.clone())
        .with_file_groups(vec![FileGroup::new(all_files)])
        .with_limit(Some(fetch))
        .build();
    let new_source: Arc<dyn ExecutionPlan> = Arc::new(DataSourceExec::new(Arc::new(new_fsc)));
    if wrap_global {
        Ok(Some(Arc::new(GlobalLimitExec::new(
            new_source,
            0,
            Some(fetch),
        ))))
    } else {
        Ok(Some(Arc::new(
            CoalescePartitionsExec::new(new_source).with_fetch(Some(fetch)),
        )))
    }
}
