// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! File-stats-backed `GROUP BY date_trunc(unit, ts_col)` + `COUNT(*)` partial aggregate pushdown.

use std::fmt;
use std::fmt::Formatter;
use std::sync::Arc;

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
use arrow_schema::SchemaRef;
use arrow_schema::TimeUnit;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::exec_datafusion_err;
use datafusion_common::stats::Precision as DFPrecision;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::aggregates::AggregateMode;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use vortex_utils::aliases::hash_map::HashMap;

use crate::VortexSource;

/// Supported fixed-width `date_trunc` bucket widths in the column's native integer tick units.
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
/// [`crate::persistent::opener::VortexOpener::exact_filtered_row_count`] without reading the
/// timestamp column. Files spanning multiple buckets or requiring row-level filtering fall back to
/// streaming and bucketing rows normally.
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
        let DataType::Timestamp(ts_unit, tz) = &input_dt else {
            return Ok(None);
        };
        // Fixed-width epoch truncation is exact only for timezone-naive and UTC timestamps.
        if !tz
            .as_deref()
            .is_none_or(|z| z.eq_ignore_ascii_case("UTC") || z == "+00:00" || z == "Z")
        {
            return Ok(None);
        }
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
                // before stats + exact count run concurrently.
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
                            let cnt_i64 = i64::try_from(cnt).map_err(|_| {
                                exec_datafusion_err!("Row count {cnt} exceeds i64::MAX")
                            })?;
                            if cnt_i64 > 0 {
                                *counts.entry(Some(b_min)).or_insert(0) += cnt_i64;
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::RecordBatch;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use arrow_schema::TimeUnit;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::common::tree_node::Transformed;
    use datafusion::common::tree_node::TreeNode;
    use datafusion::config::ConfigOptions;
    use datafusion::datasource::file_format::FileFormat;
    use datafusion::datasource::listing::ListingOptions;
    use datafusion::datasource::listing::ListingTable;
    use datafusion::datasource::listing::ListingTableConfig;
    use datafusion::datasource::listing::ListingTableUrl;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::prelude::SessionConfig;
    use datafusion::prelude::SessionContext;
    use datafusion_common::Result as DFResult;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::aggregates::AggregateExec;
    use datafusion_physical_plan::displayable;
    use tempfile::TempDir;
    use vortex::VortexSessionDefault;
    use vortex::editions::EditionSessionExt;
    use vortex::editions::UNSTABLE;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::file::WriteStrategyBuilder;
    use vortex::io::session::RuntimeSessionExt;
    use vortex::session::VortexSession;
    use vortex_arrow::ArrowSessionExt;

    use super::*;
    use crate::VortexFormat;
    use crate::VortexTableOptions;

    #[derive(Debug)]
    struct DateTruncAggRule;

    impl PhysicalOptimizerRule for DateTruncAggRule {
        fn optimize(
            &self,
            plan: Arc<dyn ExecutionPlan>,
            _config: &ConfigOptions,
        ) -> DFResult<Arc<dyn ExecutionPlan>> {
            Ok(plan
                .transform_up(|node| {
                    if let Some(agg) = node.downcast_ref::<AggregateExec>()
                        && let Some(rewritten) = VortexDateTruncAggExec::try_from_aggregate(agg)?
                    {
                        return Ok(Transformed::yes(rewritten));
                    }
                    Ok(Transformed::no(node))
                })?
                .data)
        }

        fn name(&self) -> &str {
            "vortex_date_trunc_agg"
        }

        fn schema_check(&self) -> bool {
            true
        }
    }

    async fn write_ts_file(
        session: &VortexSession,
        path: &std::path::Path,
        timestamps_us: Vec<Option<i64>>,
        tags: Vec<i64>,
        tz: Option<Arc<str>>,
    ) -> anyhow::Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, tz.clone()),
                true,
            ),
            Field::new("tag", DataType::Int64, false),
        ]));
        let ts_arr: ArrowArrayRef =
            Arc::new(TimestampMicrosecondArray::from(timestamps_us).with_timezone_opt(tz));
        let tag_arr: ArrowArrayRef = Arc::new(Int64Array::from(tags));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ts_arr, tag_arr])?;
        let vx_arr = session.arrow().from_arrow_record_batch(batch, &schema)?;

        let strategy = WriteStrategyBuilder::from_session(session)
            .with_file_stats_zone_maps()
            .build();
        let mut f = tokio::fs::File::create(path).await?;
        session
            .write_options()
            .with_strategy(strategy)
            .exclude_legacy_statistics()
            .write(&mut f, vx_arr.to_array_stream())
            .await?;
        Ok(())
    }

    async fn make_ctx(
        dir: &str,
        tz: Option<Arc<str>>,
        enable_pushdown: bool,
    ) -> anyhow::Result<SessionContext> {
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;
        let config = SessionConfig::new().with_target_partitions(2);
        let mut builder = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features();
        if enable_pushdown {
            builder = builder.with_physical_optimizer_rule(Arc::new(DateTruncAggRule));
        }
        let ctx = SessionContext::new_with_state(builder.build());
        let format: Arc<dyn FileFormat> = Arc::new(VortexFormat::new_with_options(
            session,
            VortexTableOptions::default(),
        ));
        let table_path = ListingTableUrl::parse(dir)?;
        let listing_options = ListingOptions::new(format).with_file_extension(".vortex");
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, tz), true),
            Field::new("tag", DataType::Int64, false),
        ]));
        let table_cfg = ListingTableConfig::new(table_path)
            .with_listing_options(listing_options)
            .with_schema(schema);
        ctx.register_table("events", Arc::new(ListingTable::try_new(table_cfg)?))?;
        Ok(ctx)
    }

    fn format_batches(batches: &[RecordBatch]) -> String {
        pretty_format_batches(batches).unwrap().to_string()
    }

    #[tokio::test]
    async fn single_bucket_and_multi_bucket_match_standard_datafusion() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;

        let hour_us = 3_600_000_000i64;
        // File 0: single hour bucket, non-null (answered from file stats fast path).
        write_ts_file(
            &session,
            &dir.path().join("f0.vortex"),
            vec![
                Some(10 * hour_us + 100),
                Some(10 * hour_us + 50_000),
                Some(10 * hour_us + hour_us - 1),
            ],
            vec![1, 1, 1],
            Some(Arc::from("UTC")),
        )
        .await?;

        // File 1: spans multiple buckets + includes NULL and negative timestamp (fallback scan).
        write_ts_file(
            &session,
            &dir.path().join("f1.vortex"),
            vec![
                Some(10 * hour_us + 5),
                Some(11 * hour_us + 42),
                Some(-500),
                None,
            ],
            vec![1, 2, 1, 1],
            Some(Arc::from("UTC")),
        )
        .await?;

        // File 2: single hour bucket in a later day (prunable or tautological depending on filter).
        write_ts_file(
            &session,
            &dir.path().join("f2.vortex"),
            vec![Some(48 * hour_us + 10), Some(48 * hour_us + 20)],
            vec![2, 2],
            Some(Arc::from("UTC")),
        )
        .await?;

        let dir_str = dir.path().to_string_lossy().to_string();
        let baseline = make_ctx(&dir_str, Some(Arc::from("UTC")), false).await?;
        let pushed = make_ctx(&dir_str, Some(Arc::from("UTC")), true).await?;

        let queries = [
            "SELECT date_trunc('hour', ts) AS b, COUNT(*) AS cnt FROM events GROUP BY b ORDER BY b ASC NULLS FIRST",
            "SELECT date_trunc('day', ts) AS b, COUNT(*) AS cnt FROM events WHERE tag = 1 GROUP BY b ORDER BY b ASC NULLS FIRST",
            "SELECT date_trunc('hour', ts) AS b, COUNT(*) AS cnt FROM events WHERE tag >= 1 AND tag <= 2 GROUP BY b ORDER BY b ASC NULLS FIRST",
        ];

        for (idx, sql) in queries.iter().enumerate() {
            let df_pushed = pushed.sql(sql).await?;
            let plan = df_pushed.clone().create_physical_plan().await?;
            let plan_str = displayable(plan.as_ref()).indent(true).to_string();
            assert!(
                plan_str.contains("VortexDateTruncAggExec"),
                "Query {idx} did not use VortexDateTruncAggExec:\n{plan_str}"
            );

            let expected = baseline.sql(sql).await?.collect().await?;
            let actual = df_pushed.collect().await?;
            assert_eq!(
                format_batches(&actual),
                format_batches(&expected),
                "Mismatch on query {idx}: {sql}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn declines_non_utc_timezone() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;
        write_ts_file(
            &session,
            &dir.path().join("f0.vortex"),
            vec![Some(3_600_000_000)],
            vec![1],
            Some(Arc::from("America/New_York")),
        )
        .await?;

        let dir_str = dir.path().to_string_lossy().to_string();
        let pushed = make_ctx(&dir_str, Some(Arc::from("America/New_York")), true).await?;
        let plan = pushed
            .sql("SELECT date_trunc('day', ts) AS b, COUNT(*) FROM events GROUP BY b")
            .await?
            .create_physical_plan()
            .await?;
        let plan_str = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            !plan_str.contains("VortexDateTruncAggExec"),
            "Non-UTC timezone must not rewrite to epoch-based truncation:\n{plan_str}"
        );
        Ok(())
    }
}
