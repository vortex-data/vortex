// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! File- and zone-pruned Top-K execution plan (`ORDER BY col DESC/ASC LIMIT K`) over Vortex
//! tables.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::types::TimestampMicrosecondType;
use arrow_array::types::TimestampMillisecondType;
use arrow_array::types::TimestampNanosecondType;
use arrow_array::types::TimestampSecondType;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use arrow_schema::SortOptions;
use arrow_schema::TimeUnit;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::arrow::compute::sort_to_indices;
use datafusion_common::arrow::compute::take_record_batch;
use datafusion_common::exec_datafusion_err;
use datafusion_common::stats::Precision as DFPrecision;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::reassign_expr_columns;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::Partitioning;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_physical_plan::execution_plan::Boundedness;
use datafusion_physical_plan::execution_plan::EmissionType;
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
use vortex::expr::BoundExpression;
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

use crate::VortexAccessPlan;
use crate::VortexSource;
use crate::convert::schema::calculate_physical_schema;
use crate::persistent::opener::VortexOpener;
use crate::persistent::opener::simplify_tautological_conjuncts;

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

/// Top-K execution plan (`ORDER BY col DESC/ASC LIMIT K`) over a Vortex [`DataSourceExec`].
///
/// 1. Probes whole-file `[min, max]` bounds on the sort column across all files in parallel.
/// 2. Orders files by bound optimism (`max DESC` / `min ASC`) and stops as soon as `K` rows beat
///    every remaining file's best possible value.
/// 3. Within each file, reads the sort column's fine-grained `ZonedLayout` zone map, prunes zones
///    against the filter in parallel, coalesces surviving adjacent zones into block-sized ranges,
///    and evaluates the sort column in waves.
/// 4. Materializes all projected output columns only for the winning `<= K` row indices via
///    [`Selection::IncludeByIndex`].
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
    /// Attempts to replace a Top-K `SortExec` (or `SortPreservingMergeExec(SortExec)`, with an
    /// optional `ProjectionExec` between them) over a Vortex [`DataSourceExec`] with
    /// [`VortexTopKExec`].
    pub fn try_from_plan(
        plan: &Arc<dyn ExecutionPlan>,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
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

        let source_plan = if let Some(coal) = below_sort.downcast_ref::<CoalescePartitionsExec>() {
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
        if file_scan_config.limit.is_some() || !file_scan_config.table_partition_cols().is_empty() {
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

        let eq_props =
            EquivalenceProperties::new_with_orderings(Arc::clone(&schema), [sort_exprs.clone()]);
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

            struct FileCandidate {
                idx: usize,
                file: PartitionedFile,
                min_v: Option<i64>,
                max_v: Option<i64>,
                no_nulls: bool,
            }

            // Step 1: Probe whole-file [min, max] bounds on sort_col_idx across all files in parallel.
            let stat_futs = all_files.iter().enumerate().map(|(idx, file)| {
                let opener = Arc::clone(&opener);
                let sort_col_type = sort_col_type.clone();
                let file = file.clone();
                async move {
                    let (min_v, max_v, no_nulls) =
                        match opener.projected_column_stats(&file, sort_col_idx).await? {
                            Some((0, _)) => return Ok::<_, DataFusionError>(None),
                            Some((_, stats)) => {
                                let min_v = stats
                                    .min_value
                                    .get_value()
                                    .and_then(|sv| scalar_to_i64_ticks(sv, &sort_col_type));
                                let max_v = stats
                                    .max_value
                                    .get_value()
                                    .and_then(|sv| scalar_to_i64_ticks(sv, &sort_col_type));
                                let no_nulls = stats.null_count == DFPrecision::Exact(0);
                                (min_v, max_v, no_nulls)
                            }
                            None => (None, None, false),
                        };
                    Ok(Some(FileCandidate {
                        idx,
                        file,
                        min_v,
                        max_v,
                        no_nulls,
                    }))
                }
            });
            let mut candidates: Vec<FileCandidate> = try_join_all(stat_futs)
                .await?
                .into_iter()
                .flatten()
                .collect();

            // Order files by bound optimism: highest max first for DESC, lowest min first for ASC.
            // When `nulls_first` is set, files that may contain nulls must be visited before
            // pruning any non-null threshold.
            candidates.sort_by(|a, b| {
                let null_pri = if nulls_first {
                    a.no_nulls.cmp(&b.no_nulls)
                } else {
                    Ordering::Equal
                };
                null_pri.then_with(|| {
                    if descending {
                        let ka = a.max_v.unwrap_or(i64::MAX);
                        let kb = b.max_v.unwrap_or(i64::MAX);
                        kb.cmp(&ka).then_with(|| a.idx.cmp(&b.idx))
                    } else {
                        let ka = a.min_v.unwrap_or(i64::MIN);
                        let kb = b.min_v.unwrap_or(i64::MIN);
                        ka.cmp(&kb).then_with(|| a.idx.cmp(&b.idx))
                    }
                })
            });

            // Maintain Top-K candidates: either (sort_val, file_idx, row_id) from zoned files or
            // fallback materialized Arrow batches.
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
            let sort_key_cmp =
                |a: &(Option<i64>, usize, u64), b: &(Option<i64>, usize, u64)| match (a.0, b.0) {
                    (None, None) => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)),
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
                    (Some(x), Some(y)) => {
                        let ord = if descending { y.cmp(&x) } else { x.cmp(&y) };
                        ord.then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                    }
                };

            for FileCandidate {
                idx: f_idx,
                file,
                min_v: file_min,
                max_v: file_max,
                no_nulls: file_no_nulls,
            } in candidates
            {
                // Wave-level file pruning.
                let can_prune_by_value = !nulls_first || file_no_nulls;
                if fallback_batches.is_empty()
                    && top_rows.len() >= fetch
                    && can_prune_by_value
                    && let Some(thresh) = top_rows[fetch - 1].0
                {
                    let can_beat = if descending {
                        file_max.is_none_or(|m| m > thresh)
                    } else {
                        file_min.is_none_or(|m| m < thresh)
                    };
                    if !can_beat {
                        break;
                    }
                }

                // Try zone-pruned fast path on this file.
                match scan_file_topk_zoned(
                    &opener,
                    &file,
                    f_idx,
                    &sort_col_name,
                    &sort_col_type,
                    descending,
                    can_prune_by_value,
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
                if !top_rows.is_empty()
                    && let Some(b) =
                        materialize_topk_winners(&opener, &opened_files, &top_rows, &schema).await?
                {
                    fallback_batches.push(b);
                }
                let combined = concat_batches(&schema, &fallback_batches)?;
                if combined.num_rows() == 0 {
                    return Ok(None);
                }
                let sort_col = combined.column(sort_col_idx);
                let sort_opts = SortOptions {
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
            let batch =
                materialize_topk_winners(&opener, &opened_files, &top_rows, &schema).await?;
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
    let child = Arc::clone(children.get(child_idx)?);
    child.is::<Zoned>().then_some(child)
}

struct CoalescedRange {
    row_range: Range<u64>,
    min_val: Option<i64>,
    max_val: Option<i64>,
}

/// Coalesces adjacent surviving zones into contiguous ranges of up to `MAX_COALESCED_ZONES`
/// zones and orders them by bound optimism (`max DESC` / `min ASC`).
fn coalesce_and_order_zones(
    surviving_zones: Vec<(u64, Option<i64>, Option<i64>)>,
    zone_len: u64,
    row_count: u64,
    descending: bool,
) -> VecDeque<CoalescedRange> {
    const MAX_COALESCED_ZONES: u64 = 16;
    let max_span = MAX_COALESCED_ZONES * zone_len;
    let mut ranges: Vec<CoalescedRange> = Vec::new();
    for (z, z_min, z_max) in surviving_zones {
        let z_start = z * zone_len;
        let z_end = (z_start + zone_len).min(row_count);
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
    ranges.into()
}

/// Scans a single file using its `ZonedLayout` zone maps on `sort_col_name` + `LayoutReader`
/// filter evaluation, updating `top_rows` in-place.
///
/// Returns `Ok(Some(vxf))` if handled via the zoned path, or `Ok(None)` to fall back.
#[expect(clippy::too_many_arguments)]
async fn scan_file_topk_zoned<F, G>(
    opener: &VortexOpener,
    file: &PartitionedFile,
    f_idx: usize,
    sort_col_name: &str,
    sort_col_type: &DataType,
    descending: bool,
    can_prune_by_value: bool,
    fetch: usize,
    top_rows: &mut Vec<(Option<i64>, usize, u64)>,
    sort_key_cmp: &F,
    is_better: &G,
) -> DFResult<Option<VortexFile>>
where
    F: Fn(&(Option<i64>, usize, u64), &(Option<i64>, usize, u64)) -> Ordering,
    G: Fn(Option<i64>, Option<i64>) -> bool,
{
    if file.range.is_some() || file.extensions.get::<VortexAccessPlan>().is_some() {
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
    // Dynamic filters pushed from the replaced `SortExec(fetch = K)` are pruning hints only —
    // `VortexTopKExec` enforces the exact Top-K threshold directly via file + zone-map bounds.
    let filter = filter
        .map(|f| simplifier.simplify(expr_adapter.rewrite(f)?))
        .transpose()?;
    let mut native_filters = Vec::new();
    if let Some(filter) = &filter {
        for expr in split_conjunction(filter) {
            match opener
                .expression_converter
                .try_convert(expr, &this_file_schema)?
            {
                Some(converted) => native_filters.push(converted),
                None => return Ok(None),
            }
        }
    }
    let native_filters = simplify_tautological_conjuncts(&vxf, native_filters).await;
    let native_filter = and_collect(native_filters)
        .map(|f| f.bind(vxf.dtype())?.optimize_recursive())
        .transpose()
        .map_err(|e| exec_datafusion_err!("Bind filter failed: {e}"))?;

    if let Some(nf) = &native_filter
        && vxf.can_prune_bound_async(nf).await.unwrap_or(false)
    {
        return Ok(Some(vxf));
    }

    // Read the fine-grained zone table (min, max) for `sort_col_name`.
    let zoned_children = zoned_layout
        .children()
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let zm_layout = Arc::clone(
        zoned_children
            .get(zoned.zone_maps().len())
            .ok_or_else(|| exec_datafusion_err!("Missing zone map child layout"))?,
    );
    let zm_reader = zm_layout
        .new_reader(
            Arc::from("topk_zones"),
            vxf.segment_source(),
            vxf.session(),
            &Default::default(),
        )
        .map_err(|e| exec_datafusion_err!("{e}"))?;
    let zm_len = zm_layout.row_count();
    let zm_len_usize =
        usize::try_from(zm_len).map_err(|_| exec_datafusion_err!("Zone map length overflow"))?;
    let zm_bound = BoundExpression::new_root(zm_layout.dtype().clone());
    let zm_arr = zm_reader
        .projection_evaluation(&(0..zm_len), &zm_bound, MaskFuture::new_true(zm_len_usize))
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
    let (Some(min_idx), Some(max_idx)) = (find_stat_field("min"), find_stat_field("max")) else {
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
    let initial_thresh = if can_prune_by_value && top_rows.len() >= fetch {
        top_rows[fetch - 1].0
    } else {
        None
    };
    let mut competitive_zones: Vec<(u64, Option<i64>, Option<i64>)> = (0..num_zones)
        .filter_map(|z| {
            let zi = usize::try_from(z).ok()?;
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

    // Step 2: Run `pruning_evaluation` across all competitive zones in parallel.
    let mut surviving_zones: Vec<(u64, Option<i64>, Option<i64>)> = Vec::new();
    if let Some(nf) = &native_filter {
        for batch in competitive_zones.chunks(256) {
            let futs = batch.iter().map(|&(z, z_min, z_max)| {
                let layout_reader = Arc::clone(&layout_reader);
                let nf = nf.clone();
                async move {
                    let z_start = z * zone_len;
                    let z_end = (z_start + zone_len).min(row_count);
                    let z_len = usize::try_from(z_end - z_start)
                        .map_err(|_| exec_datafusion_err!("Zone length overflow"))?;
                    let pruned = layout_reader
                        .pruning_evaluation(&(z_start..z_end), &nf, Mask::new_true(z_len))
                        .map_err(|e| exec_datafusion_err!("{e}"))?
                        .await
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    Ok::<_, DataFusionError>((!pruned.all_false()).then_some((z, z_min, z_max)))
                }
            });
            surviving_zones.extend(try_join_all(futs).await?.into_iter().flatten());
        }
    } else {
        surviving_zones.append(&mut competitive_zones);
    }
    if surviving_zones.is_empty() {
        return Ok(Some(vxf));
    }

    // Step 3: Coalesce adjacent surviving zones and sort by bound optimism.
    let mut queue = coalesce_and_order_zones(surviving_zones, zone_len, row_count, descending);

    let sort_expr = get_item(sort_col_name, root())
        .bind(vxf.dtype())
        .map_err(|e| exec_datafusion_err!("{e}"))?;

    // Step 4: Evaluate coalesced ranges in parallel waves of 64, pruning remaining waves once no
    // remaining range can beat our Top-K threshold.
    const WAVE_RANGES: usize = 64;

    while !queue.is_empty() {
        let thresh = if can_prune_by_value && top_rows.len() >= fetch {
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

        // Evaluate filter + sort column across this wave in parallel.
        let wave_futs = wave.into_iter().map(|z_range| {
            let layout_reader = Arc::clone(&layout_reader);
            let native_filter = native_filter.clone();
            let sort_expr = sort_expr.clone();
            let session = vxf.session().clone();
            let field_hint = field_hint.clone();
            async move {
                let z_len = usize::try_from(z_range.end - z_range.start)
                    .map_err(|_| exec_datafusion_err!("Range length overflow"))?;
                let final_mask = match &native_filter {
                    Some(nf) => {
                        let pruned = layout_reader
                            .pruning_evaluation(&z_range, nf, Mask::new_true(z_len))
                            .map_err(|e| exec_datafusion_err!("{e}"))?
                            .await
                            .map_err(|e| exec_datafusion_err!("{e}"))?;
                        if pruned.all_false() {
                            return Ok::<_, DataFusionError>(Vec::new());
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
                    return Ok::<_, DataFusionError>(Vec::new());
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
                        for (&idx, val) in mv.indices().iter().zip(ticks) {
                            hits.push((val, z_range.start + idx as u64));
                        }
                    }
                }
                Ok(hits)
            }
        });

        let wave_results = try_join_all(wave_futs).await?;
        let batch_thresh = (top_rows.len() >= fetch).then(|| top_rows[fetch - 1].0);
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

/// Materializes all projected output columns for only the winning `top_rows`, preserving their
/// exact sorted order.
async fn materialize_topk_winners(
    opener: &VortexOpener,
    opened_files: &HashMap<usize, (PartitionedFile, VortexFile)>,
    top_rows: &[(Option<i64>, usize, u64)],
    output_schema: &SchemaRef,
) -> DFResult<Option<RecordBatch>> {
    if top_rows.is_empty() {
        return Ok(None);
    }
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
        let leftover_projection = processed
            .leftover_projection
            .try_map_exprs(|expr| reassign_expr_columns(expr, &stream_schema))?;
        let projector = leftover_projection.make_projector(&stream_schema)?;
        let target_field = Field::new_struct("", stream_schema.fields().clone(), false);

        let row_ids: Buffer<u64> = rows.iter().map(|&(r, _)| r).collect();
        let strict =
            StrictSortedBuffer::try_new(row_ids).map_err(|e| exec_datafusion_err!("{e}"))?;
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
    let mut inv = vec![0u32; batch_row_out_pos.len()];
    for (src_idx, &dst_idx) in batch_row_out_pos.iter().enumerate() {
        inv[dst_idx] = u32::try_from(src_idx)
            .map_err(|_| exec_datafusion_err!("Top-K winner index exceeds u32::MAX"))?;
    }
    let take_idx = UInt32Array::from(inv);
    let ordered = take_record_batch(&combined, &take_idx)?;
    Ok(Some(ordered))
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::Int64Array;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use arrow_array::TimestampMicrosecondArray;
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
    struct TopKRule;

    impl PhysicalOptimizerRule for TopKRule {
        fn optimize(
            &self,
            plan: Arc<dyn ExecutionPlan>,
            _config: &ConfigOptions,
        ) -> DFResult<Arc<dyn ExecutionPlan>> {
            Ok(plan
                .transform_up(|node| {
                    if let Some(rewritten) = VortexTopKExec::try_from_plan(&node)? {
                        return Ok(Transformed::yes(rewritten));
                    }
                    Ok(Transformed::no(node))
                })?
                .data)
        }

        fn name(&self) -> &str {
            "vortex_topk"
        }

        fn schema_check(&self) -> bool {
            true
        }
    }

    async fn write_events_file(
        session: &VortexSession,
        path: &Path,
        rows: &[(Option<i64>, i64, &str)],
    ) -> anyhow::Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                true,
            ),
            Field::new("tag", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let ts_arr: ArrowArrayRef = Arc::new(
            TimestampMicrosecondArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>())
                .with_timezone_opt(Some(Arc::from("UTC"))),
        );
        let tag_arr: ArrowArrayRef =
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1)));
        let payload_arr: ArrowArrayRef =
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.2)));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ts_arr, tag_arr, payload_arr])?;
        let vx_arr = session.arrow().from_arrow_record_batch(batch, &schema)?;

        let strategy = WriteStrategyBuilder::from_session(session)
            .with_row_block_size(4)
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

    async fn make_ctx(dir: &str, enable_pushdown: bool) -> anyhow::Result<SessionContext> {
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;
        let config = SessionConfig::new().with_target_partitions(2);
        let mut builder = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features();
        if enable_pushdown {
            builder = builder.with_physical_optimizer_rule(Arc::new(TopKRule));
        }
        let ctx = SessionContext::new_with_state(builder.build());
        let format: Arc<dyn FileFormat> = Arc::new(VortexFormat::new_with_options(
            session,
            VortexTableOptions::default(),
        ));
        let table_path = ListingTableUrl::parse(dir)?;
        let listing_options = ListingOptions::new(format).with_file_extension(".vortex");
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                true,
            ),
            Field::new("tag", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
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
    async fn topk_desc_asc_filtered_and_projected_match_standard_datafusion() -> anyhow::Result<()>
    {
        let dir = TempDir::new()?;
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;

        // Three files spanning distinct and overlapping timestamp ranges, including NULLs.
        let f0 = vec![
            (Some(100), 1, "a0"),
            (Some(150), 2, "a1"),
            (Some(200), 1, "a2"),
            (Some(250), 2, "a3"),
            (Some(300), 1, "a4"),
            (Some(350), 2, "a5"),
        ];
        let f1 = vec![
            (Some(1_000), 1, "b0"),
            (Some(1_100), 2, "b1"),
            (Some(1_200), 1, "b2"),
            (Some(1_300), 1, "b3"),
            (None, 2, "b_null"),
            (Some(1_400), 2, "b4"),
        ];
        let f2 = vec![
            (Some(500), 2, "c0"),
            (Some(600), 1, "c1"),
            (Some(1_250), 2, "c2"),
            (Some(1_350), 1, "c3"),
            (Some(1_500), 1, "c4"),
            (Some(1_600), 2, "c5"),
        ];

        write_events_file(&session, &dir.path().join("f0.vortex"), &f0).await?;
        write_events_file(&session, &dir.path().join("f1.vortex"), &f1).await?;
        write_events_file(&session, &dir.path().join("f2.vortex"), &f2).await?;

        let dir_str = dir.path().to_string_lossy().to_string();
        let baseline = make_ctx(&dir_str, false).await?;
        let pushed = make_ctx(&dir_str, true).await?;

        let queries = [
            // Unfiltered DESC NULLS LAST
            "SELECT ts, tag, payload FROM events ORDER BY ts DESC NULLS LAST LIMIT 5",
            // Unfiltered ASC NULLS LAST
            "SELECT ts, tag, payload FROM events ORDER BY ts ASC NULLS LAST LIMIT 5",
            // Unfiltered ASC NULLS FIRST (must surface NULL row even across files)
            "SELECT ts, tag, payload FROM events ORDER BY ts ASC NULLS FIRST LIMIT 4",
            // Filtered Top-K DESC
            "SELECT ts, tag, payload FROM events WHERE tag = 2 ORDER BY ts DESC NULLS LAST LIMIT 4",
            // Projected Top-K where sort column is projected away above SortExec
            "SELECT tag, payload FROM events WHERE tag = 1 ORDER BY ts DESC NULLS LAST LIMIT 3",
        ];

        for (idx, sql) in queries.iter().enumerate() {
            let df_pushed = pushed.sql(sql).await?;
            let plan = df_pushed.clone().create_physical_plan().await?;
            let plan_str = displayable(plan.as_ref()).indent(true).to_string();
            assert!(
                plan_str.contains("VortexTopKExec"),
                "Query {idx} did not use VortexTopKExec:\n{plan_str}"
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
}
