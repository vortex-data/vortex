// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Two-phase Top-K late materialization with file-wave and zone-map pruning over Vortex scans.
//!
//! When DataFusion plans a Top-K (`SortPreservingMergeExec(fetch=K)` above `SortExec(fetch=K)`
//! with an optional intermediate `ProjectionExec`, or a single-partition `SortExec(fetch=K)` over
//! an optional `CoalescePartitionsExec`) above a Vortex `DataSourceExec`, materializing wide or
//! non-sort columns across every filtered row before Top-K discards almost all of that work.
//!
//! [`VortexTopKLateMaterializationExec`] splits execution into two phases:
//! 1. **Phase 1**: Deduplicates split file ranges to whole files, orders files by primary-key
//!    statistics, and scans files in adaptive waves under a shared dynamic Top-K bound. For
//!    single-column `Int64`/`Timestamp` sorts over `ZonedLayout` files with natively convertible
//!    filters, Phase 1 reads the sort column's fine-grained zone map and evaluates surviving
//!    coalesced zones in descending/ascending bound order; otherwise it streams narrow
//!    `(sort_cols, row_index())` batches through [`FileOpener`].
//! 2. **Phase 2**: Materializes the full requested projection only for the `<= K` winning
//!    `(file_idx, row_idx)` rows via Vortex point-take (`Selection::IncludeByIndex`), then
//!    reorders them into the exact global Top-K order.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Formatter;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_array::TimestampMicrosecondArray;
use arrow_array::TimestampMillisecondArray;
use arrow_array::TimestampNanosecondArray;
use arrow_array::TimestampSecondArray;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::types::TimestampMicrosecondType;
use arrow_array::types::TimestampMillisecondType;
use arrow_array::types::TimestampNanosecondType;
use arrow_array::types::TimestampSecondType;
use arrow_array::types::UInt64Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use arrow_schema::SortOptions;
use arrow_schema::TimeUnit;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::arrow::compute::take_record_batch;
use datafusion_common::arrow::row::OwnedRow;
use datafusion_common::arrow::row::RowConverter;
use datafusion_common::arrow::row::SortField;
use datafusion_common::exec_datafusion_err;
use datafusion_common::tree_node::Transformed;
use datafusion_common::tree_node::TreeNode;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_execution::TaskContext;
use datafusion_expr::Operator;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::PhysicalSortExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::utils::conjunction_opt;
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
use parking_lot::Mutex;
use vortex::array::MaskFuture;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::buffer::Buffer;
use vortex::expr::BoundExpression;
use vortex::expr::and_collect;
use vortex::expr::get_item;
use vortex::expr::root;
use vortex::layout::LayoutRef;
use vortex::layout::layouts::struct_::Struct;
use vortex::layout::layouts::zoned::Zoned;
use vortex::mask::Mask;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_arrow::ExecuteArrowExt;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;
use vortex_utils::parallelism::get_available_parallelism;

use crate::VortexAccessPlan;
use crate::VortexSource;
use crate::persistent::opener::VortexOpener;
use crate::row_index::row_index;

/// Upper bound on `LIMIT K` for two-phase Top-K late materialization.
const MAX_TOP_K_FETCH: usize = 1024;

/// Minimum known table row count to activate within-file zone-ordered Top-K even when all files
/// overlap or only a single large file is present.
const MIN_ROWS_FOR_SINGLE_FILE_ZONED_TOPK: usize = 65_536;

/// Internal column name appended to Phase 1 and Phase 2 projections to carry file-local row IDs.
const ROW_IDX_ALIAS: &str = "__vortex_top_k_row_idx__";

/// Primary sort key descriptor for dynamic Top-K bound pruning and zone-ordered Phase 1.
#[derive(Debug, Clone)]
struct PrimaryKeySpec {
    /// Column name in the table schema.
    table_col_name: String,
    /// Column index in the table schema.
    table_col_idx: usize,
    /// Logical Arrow data type of the primary sort column.
    data_type: DataType,
    /// Index of this key in `phase1_sort_exprs`.
    sort_expr_idx: usize,
    /// Sort direction & null ordering.
    options: SortOptions,
    /// Whether publishing a non-null cutoff (`>=` / `<=`) is exact (true when `!nulls_first` or
    /// the column is non-nullable).
    can_prune_non_null: bool,
}

impl PrimaryKeySpec {
    /// Whether this primary key supports the within-file `ZonedLayout` zone-ordered Phase 1 path.
    fn supports_zoned_fast_path(&self) -> bool {
        self.can_prune_non_null
            && matches!(
                self.data_type,
                DataType::Int64
                    | DataType::Timestamp(
                        TimeUnit::Second
                            | TimeUnit::Millisecond
                            | TimeUnit::Microsecond
                            | TimeUnit::Nanosecond,
                        _
                    )
            )
    }
}

/// Two-phase Top-K late materialization operator directly over a Vortex [`DataSourceExec`].
pub struct VortexTopKLateMaterializationExec {
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    source_exec: Arc<DataSourceExec>,
    file_scan_config: Arc<FileScanConfig>,
    vortex_source: Arc<VortexSource>,
    /// Deduplicated whole files (`range = None`) to scan in Phase 1.
    files: Vec<PartitionedFile>,
    /// Full sort ordering on `schema`.
    sort_exprs: LexOrdering,
    /// Phase 1 projection (only columns referenced by `sort_exprs`, plus `row_index()`).
    phase1_projection: ProjectionExprs,
    /// `sort_exprs` remapped onto the Phase 1 output schema.
    phase1_sort_exprs: Vec<PhysicalSortExpr>,
    /// Static filter with any stale dynamic filters stripped.
    static_filter: Option<PhysicalExprRef>,
    /// Static full predicate for file pruning with any stale dynamic filters stripped.
    static_file_pruning: Option<PhysicalExprRef>,
    /// Primary sort key for publishing a dynamic Top-K bound during Phase 1.
    primary_key: Option<PrimaryKeySpec>,
    /// Number of rows to fetch (`LIMIT K`).
    fetch: usize,
}

impl fmt::Debug for VortexTopKLateMaterializationExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VortexTopKLateMaterializationExec")
            .field("fetch", &self.fetch)
            .field("files", &self.files.len())
            .field("primary_key", &self.primary_key)
            .finish()
    }
}

impl VortexTopKLateMaterializationExec {
    /// Attempts to replace a Top-K `SortPreservingMergeExec` or single-partition `SortExec` over
    /// a Vortex [`DataSourceExec`] with two-phase late materialization.
    pub fn try_from_plan(
        plan: &Arc<dyn ExecutionPlan>,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() {
            return Self::try_from_sort_merge(merge);
        }
        if let Some(sort) = plan.downcast_ref::<SortExec>() {
            return Self::try_from_sort(sort);
        }
        Ok(None)
    }

    /// Attempts to replace a `SortPreservingMergeExec(fetch=K)` above `SortExec(fetch=K)` (with
    /// an optional intermediate `ProjectionExec`) above a Vortex `DataSourceExec` with two-phase
    /// late materialization.
    pub fn try_from_sort_merge(
        merge: &SortPreservingMergeExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(fetch) = merge.fetch() else {
            return Ok(None);
        };
        if let Some(sort) = merge.input().downcast_ref::<SortExec>() {
            if sort.fetch() != Some(fetch) {
                return Ok(None);
            }
            return Self::try_build(merge.expr().clone(), fetch, sort.input());
        }
        if let Some(proj) = merge.input().downcast_ref::<ProjectionExec>()
            && let Some(sort) = proj.input().downcast_ref::<SortExec>()
            && sort.fetch() == Some(fetch)
        {
            let Some(topk) = Self::try_build(sort.expr().clone(), fetch, sort.input())? else {
                return Ok(None);
            };
            return Ok(Some(Arc::new(ProjectionExec::try_new(
                proj.expr().to_vec(),
                topk,
            )?)));
        }
        Ok(None)
    }

    /// Attempts to replace a single-partition `SortExec(fetch=K)` directly above a Vortex
    /// `DataSourceExec` (or `CoalescePartitionsExec` over one) with two-phase late
    /// materialization.
    pub fn try_from_sort(sort: &SortExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(fetch) = sort.fetch() else {
            return Ok(None);
        };
        if sort.properties().partitioning.partition_count() != 1 {
            return Ok(None);
        }
        Self::try_build(sort.expr().clone(), fetch, sort.input())
    }

    fn try_build(
        sort_exprs: LexOrdering,
        fetch: usize,
        input: &Arc<dyn ExecutionPlan>,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        if fetch == 0 || fetch > MAX_TOP_K_FETCH {
            return Ok(None);
        }

        let source_plan = if let Some(coal) = input.downcast_ref::<CoalescePartitionsExec>() {
            coal.input()
        } else {
            input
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

        if !file_scan_config.table_partition_cols().is_empty() || file_scan_config.limit.is_some() {
            return Ok(None);
        }

        let output_schema = source_exec.schema();
        let orig_proj = vortex_source.projection.as_ref();
        if orig_proj.len() != output_schema.fields().len() {
            return Ok(None);
        }

        // Collect all output column indices referenced by the sort expressions.
        let mut needed_cols: Vec<usize> = Vec::new();
        let mut seen = HashSet::new();
        for se in sort_exprs.iter() {
            for col in collect_columns(&se.expr) {
                if seen.insert(col.index()) {
                    needed_cols.push(col.index());
                }
            }
        }
        needed_cols.sort_unstable();

        // Only worth doing two-phase late materialization when at least one deferred output column
        // is genuinely expensive to materialize across all filtered rows (a nested/Variant column
        // such as `payload`, or a full-text string/binary column matched by a `LIKE`/`ILIKE`
        // predicate in the filter). Narrow/dictionary-encoded projections are faster in a single
        // pass without a second file open + point-take round trip.
        let static_filter = strip_dynamic_filters(vortex_source.vortex_predicate.as_ref());
        let like_table_cols = collect_like_columns(static_filter.as_ref());
        let has_heavy_deferred = (0..orig_proj.len()).any(|idx| {
            if seen.contains(&idx) {
                return false;
            }
            let dt = output_schema.field(idx).data_type();
            if matches!(
                dt,
                DataType::Struct(_)
                    | DataType::List(_)
                    | DataType::LargeList(_)
                    | DataType::ListView(_)
                    | DataType::LargeListView(_)
                    | DataType::FixedSizeList(_, _)
                    | DataType::Map(_, _)
                    | DataType::Union(_, _)
            ) {
                return true;
            }
            if matches!(
                dt,
                DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Utf8View
                    | DataType::Binary
                    | DataType::LargeBinary
                    | DataType::BinaryView
            ) && let Some(table_col) = orig_proj[idx].expr.downcast_ref::<df_expr::Column>()
            {
                return like_table_cols.contains(&table_col.index());
            }
            false
        });

        // Map original output column index -> Phase 1 column index.
        let mut orig_to_p1: HashMap<usize, usize> = HashMap::with_capacity(needed_cols.len());
        let mut p1_proj_exprs: Vec<ProjectionExpr> = Vec::with_capacity(needed_cols.len() + 1);
        for (p1_idx, &orig_idx) in needed_cols.iter().enumerate() {
            orig_to_p1.insert(orig_idx, p1_idx);
            p1_proj_exprs.push(orig_proj[orig_idx].clone());
        }
        p1_proj_exprs.push(ProjectionExpr {
            expr: row_index(),
            alias: ROW_IDX_ALIAS.to_string(),
        });
        let phase1_projection = ProjectionExprs::new(p1_proj_exprs);

        // Remap sort_exprs onto Phase 1 column indices.
        let mut phase1_sort_exprs = Vec::with_capacity(sort_exprs.len());
        for se in sort_exprs.iter() {
            let remapped = Arc::clone(&se.expr)
                .transform_up(|node| {
                    if let Some(col) = node.downcast_ref::<df_expr::Column>() {
                        let Some(&p1_idx) = orig_to_p1.get(&col.index()) else {
                            return Err(exec_datafusion_err!(
                                "sort column {} not in Phase 1 projection",
                                col.name()
                            ));
                        };
                        Ok(Transformed::yes(
                            Arc::new(df_expr::Column::new(col.name(), p1_idx)) as PhysicalExprRef,
                        ))
                    } else {
                        Ok(Transformed::no(node))
                    }
                })?
                .data;
            phase1_sort_exprs.push(PhysicalSortExpr::new(remapped, se.options));
        }

        // Identify the first non-constant sort expression that maps cleanly to a supported table
        // column for dynamic Top-K bound pruning.
        let table_schema = vortex_source.table_schema.table_schema();
        let mut primary_key = None;
        for (sort_idx, se) in sort_exprs.iter().enumerate() {
            if let Some(col) = se.expr.downcast_ref::<df_expr::Column>() {
                let proj_expr = &orig_proj[col.index()].expr;
                if proj_expr.downcast_ref::<df_expr::Literal>().is_some() {
                    // Constant column (e.g., `2 AS text_score`, `TRUE AS phrase_match`) — skip!
                    continue;
                }
                if let Some(table_col) = proj_expr.downcast_ref::<df_expr::Column>() {
                    let field = table_schema.field(table_col.index());
                    if matches!(
                        field.data_type(),
                        DataType::Int32
                            | DataType::Int64
                            | DataType::UInt32
                            | DataType::UInt64
                            | DataType::Timestamp(_, _)
                            | DataType::Date32
                    ) {
                        primary_key = Some(PrimaryKeySpec {
                            table_col_name: field.name().clone(),
                            table_col_idx: table_col.index(),
                            data_type: field.data_type().clone(),
                            sort_expr_idx: sort_idx,
                            options: se.options,
                            can_prune_non_null: !se.options.nulls_first || !field.is_nullable(),
                        });
                    }
                }
                break;
            }
            break;
        }

        // Deduplicate whole files across all file_groups (clearing byte ranges so every file is
        // opened once and row_index() is exact file-relative 0..row_count).
        let mut seen_paths = HashSet::new();
        let mut files = Vec::new();
        for fg in &file_scan_config.file_groups {
            for f in fg.files() {
                if seen_paths.insert(f.object_meta.location.clone()) {
                    let mut whole = f.clone();
                    whole.range = None;
                    files.push(whole);
                }
            }
        }

        let total_known_rows: usize = files
            .iter()
            .filter_map(|f| f.statistics.as_ref()?.num_rows.get_value().copied())
            .sum();
        let has_large_zoned_candidate = sort_exprs.len() == 1
            && primary_key
                .as_ref()
                .is_some_and(PrimaryKeySpec::supports_zoned_fast_path)
            && total_known_rows >= MIN_ROWS_FOR_SINGLE_FILE_ZONED_TOPK;

        if !(has_heavy_deferred && needed_cols.len() < orig_proj.len())
            && !has_prunable_file_ranges(&files, primary_key.as_ref())
            && !has_large_zoned_candidate
        {
            return Ok(None);
        }

        let static_file_pruning = strip_dynamic_filters(vortex_source.full_predicate.as_ref());

        let eq_properties = EquivalenceProperties::new_with_orderings(
            Arc::clone(&output_schema),
            [sort_exprs.clone()],
        );
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        Ok(Some(Arc::new(Self {
            schema: output_schema,
            properties,
            source_exec: Arc::new(source_exec.clone()),
            file_scan_config: Arc::new(file_scan_config.clone()),
            vortex_source: Arc::new(vortex_source.clone()),
            files,
            sort_exprs,
            phase1_projection,
            phase1_sort_exprs,
            static_filter,
            static_file_pruning,
            primary_key,
            fetch,
        })))
    }
}

struct OrderedFileEntry {
    file_idx: usize,
    file: PartitionedFile,
    min_val: Option<ScalarValue>,
    max_val: Option<ScalarValue>,
}

fn order_files_for_topk(
    files: &[PartitionedFile],
    primary_key: Option<&PrimaryKeySpec>,
) -> Vec<OrderedFileEntry> {
    let mut entries: Vec<OrderedFileEntry> = files
        .iter()
        .enumerate()
        .map(|(file_idx, file)| {
            let (min_val, max_val) = primary_key
                .and_then(|pk| {
                    let stats = file.statistics.as_ref()?;
                    let col_stats = stats.column_statistics.get(pk.table_col_idx)?;
                    let min_v = col_stats
                        .min_value
                        .get_value()
                        .filter(|v| !v.is_null())
                        .cloned();
                    let max_v = col_stats
                        .max_value
                        .get_value()
                        .filter(|v| !v.is_null())
                        .cloned();
                    Some((min_v, max_v))
                })
                .unwrap_or((None, None));
            OrderedFileEntry {
                file_idx,
                file: file.clone(),
                min_val,
                max_val,
            }
        })
        .collect();

    if let Some(pk) = primary_key
        && pk.can_prune_non_null
    {
        if pk.options.descending {
            entries.sort_by(|a, b| match (&a.max_val, &b.max_val) {
                (None, None) => a.file_idx.cmp(&b.file_idx),
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(av), Some(bv)) => bv.partial_cmp(av).unwrap_or(Ordering::Equal),
            });
        } else {
            entries.sort_by(|a, b| match (&a.min_val, &b.min_val) {
                (None, None) => a.file_idx.cmp(&b.file_idx),
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(av), Some(bv)) => av.partial_cmp(bv).unwrap_or(Ordering::Equal),
            });
        }
    }
    entries
}

fn is_file_pruned(
    entry: &OrderedFileEntry,
    primary_key: Option<&PrimaryKeySpec>,
    heap_full: bool,
    bound: Option<&ScalarValue>,
) -> bool {
    if !heap_full {
        return false;
    }
    let (Some(pk), Some(b)) = (primary_key, bound) else {
        return false;
    };
    if !pk.can_prune_non_null {
        return false;
    }
    if pk.options.descending {
        entry.max_val.as_ref().is_some_and(|max_v| max_v < b)
    } else {
        entry.min_val.as_ref().is_some_and(|min_v| min_v > b)
    }
}

fn files_overlap_pivot(
    pivot: &OrderedFileEntry,
    cand: &OrderedFileEntry,
    primary_key: Option<&PrimaryKeySpec>,
) -> bool {
    let Some(pk) = primary_key else {
        return true;
    };
    if !pk.can_prune_non_null {
        return true;
    }
    if pk.options.descending {
        match (&pivot.min_val, &cand.max_val) {
            (Some(p_min), Some(c_max)) => c_max >= p_min,
            _ => true,
        }
    } else {
        match (&pivot.max_val, &cand.min_val) {
            (Some(p_max), Some(c_min)) => c_min <= p_max,
            _ => true,
        }
    }
}

/// Returns true when file-level primary-key ranges are disjoint enough that wave-ordered Top-K
/// scanning can prune at least half the files without opening them.
fn has_prunable_file_ranges(
    files: &[PartitionedFile],
    primary_key: Option<&PrimaryKeySpec>,
) -> bool {
    if files.len() < 2 {
        return false;
    }
    let Some(pk) = primary_key else {
        return false;
    };
    if !pk.can_prune_non_null {
        return false;
    }
    let ordered = order_files_for_topk(files, Some(pk));
    let pivot = &ordered[0];
    let overlapping = ordered
        .iter()
        .skip(1)
        .filter(|cand| files_overlap_pivot(pivot, cand, Some(pk)))
        .count();
    overlapping * 2 < files.len()
}

fn collect_like_columns(expr: Option<&PhysicalExprRef>) -> HashSet<usize> {
    let mut cols = HashSet::new();
    let Some(expr) = expr else {
        return cols;
    };
    drop(expr.apply(|node| {
        if let Some(like) = node.downcast_ref::<df_expr::LikeExpr>() {
            for col in collect_columns(like.expr()) {
                cols.insert(col.index());
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }));
    cols
}

fn strip_dynamic_filters(expr: Option<&PhysicalExprRef>) -> Option<PhysicalExprRef> {
    let expr = expr?;
    let kept: Vec<PhysicalExprRef> = split_conjunction(expr)
        .into_iter()
        .filter(|c| !DynamicFilterTracking::classify(c).contains_dynamic_filter())
        .cloned()
        .collect();
    conjunction_opt(kept)
}

#[derive(Clone)]
struct TopKEntry {
    sort_key: OwnedRow,
    primary_val: Option<ScalarValue>,
    file_idx: usize,
    row_idx: u64,
}

impl PartialEq for TopKEntry {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key == other.sort_key
            && self.file_idx == other.file_idx
            && self.row_idx == other.row_idx
    }
}

impl Eq for TopKEntry {}

// Max-heap on `sort_key` so `.peek()` is always the WORST (largest in sort order) item in the Top-K.
impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key
            .cmp(&other.sort_key)
            .then_with(|| self.file_idx.cmp(&other.file_idx))
            .then_with(|| self.row_idx.cmp(&other.row_idx))
    }
}

struct SharedTopK {
    fetch: usize,
    heap: BinaryHeap<TopKEntry>,
    primary_key: Option<PrimaryKeySpec>,
    dynamic_filter: Option<(Arc<df_expr::DynamicFilterPhysicalExpr>, PhysicalExprRef)>,
    published_bound: Option<ScalarValue>,
}

impl SharedTopK {
    fn new(
        fetch: usize,
        primary_key: Option<PrimaryKeySpec>,
        dynamic_filter: Option<(Arc<df_expr::DynamicFilterPhysicalExpr>, PhysicalExprRef)>,
    ) -> Self {
        Self {
            fetch,
            heap: BinaryHeap::with_capacity(fetch + 1),
            primary_key,
            dynamic_filter,
            published_bound: None,
        }
    }

    fn merge_entries(&mut self, entries: impl IntoIterator<Item = TopKEntry>) {
        for entry in entries {
            if self.heap.len() < self.fetch {
                self.heap.push(entry);
            } else if let Some(worst) = self.heap.peek()
                && entry.sort_key < worst.sort_key
            {
                self.heap.pop();
                self.heap.push(entry);
            }
        }
        self.maybe_publish_bound();
    }

    /// Tightens the shared dynamic filter bound using a single file's full local Top-K cutoff
    /// without inserting entries into the global heap (each file merges its final heap once).
    fn observe_local_cutoff(&mut self, worst_primary: Option<&ScalarValue>) {
        let Some(spec) = &self.primary_key else {
            return;
        };
        if !spec.can_prune_non_null {
            return;
        }
        let Some((df_filter, col_expr)) = &self.dynamic_filter else {
            return;
        };
        let Some(val) = worst_primary else {
            return;
        };
        if val.is_null() {
            return;
        }
        let should_update = match &self.published_bound {
            None => true,
            Some(prev) => {
                if spec.options.descending {
                    val > prev
                } else {
                    val < prev
                }
            }
        };
        if should_update {
            let op = if spec.options.descending {
                Operator::GtEq
            } else {
                Operator::LtEq
            };
            let pred: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
                Arc::clone(col_expr),
                op,
                df_expr::lit(val.clone()),
            ));
            drop(df_filter.update(pred));
            self.published_bound = Some(val.clone());
        }
    }

    fn maybe_publish_bound(&mut self) {
        if self.heap.len() < self.fetch {
            return;
        }
        let worst_val = self.heap.peek().and_then(|w| w.primary_val.clone());
        self.observe_local_cutoff(worst_val.as_ref());
    }
}

impl DisplayAs for VortexTopKLateMaterializationExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "VortexTopKLateMaterializationExec: fetch={}, files={}, expr=[{}]",
                    self.fetch,
                    self.files.len(),
                    self.sort_exprs
                )
            }
            DisplayFormatType::TreeRender => {
                write!(f, "fetch={}\nfiles={}", self.fetch, self.files.len())
            }
        }
    }
}

impl ExecutionPlan for VortexTopKLateMaterializationExec {
    fn name(&self) -> &str {
        "VortexTopKLateMaterializationExec"
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&PhysicalExprRef) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        for se in self.sort_exprs.iter() {
            if f(&se.expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(exec_datafusion_err!(
                "VortexTopKLateMaterializationExec has no children"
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
        if partition != 0 {
            return Err(exec_datafusion_err!(
                "VortexTopKLateMaterializationExec only has 1 output partition, got {partition}"
            ));
        }

        let schema = Arc::clone(&self.schema);
        let object_store = context
            .runtime_env()
            .object_store(&self.file_scan_config.object_store_url)?;
        let base_opener =
            self.vortex_source
                .create_vortex_opener(object_store, &self.file_scan_config, 0)?;

        let files = self.files.clone();
        let fetch = self.fetch;
        let phase1_projection = self.phase1_projection.clone();
        let phase1_sort_exprs = self.phase1_sort_exprs.clone();
        let orig_projection = self.vortex_source.projection.clone();
        let static_filter = self.static_filter.clone();
        let static_file_pruning = self.static_file_pruning.clone();
        let primary_key = self.primary_key.clone();
        let concurrency = get_available_parallelism().unwrap_or(1).max(1);

        let fut = async move {
            if files.is_empty() {
                return Ok(RecordBatch::new_empty(schema));
            }

            // Build optional dynamic Top-K filter on the primary sort key.
            let dyn_filter_pair: Option<(
                Arc<df_expr::DynamicFilterPhysicalExpr>,
                PhysicalExprRef,
            )> = primary_key.as_ref().and_then(|pk| {
                pk.can_prune_non_null.then(|| {
                    let col: PhysicalExprRef =
                        Arc::new(df_expr::Column::new(&pk.table_col_name, pk.table_col_idx));
                    let dyn_f = Arc::new(df_expr::DynamicFilterPhysicalExpr::new(
                        vec![Arc::clone(&col)],
                        df_expr::lit(true),
                    ));
                    (dyn_f, col)
                })
            });

            // Phase 1 opener: narrow projection (sort cols + row_index) + static & dynamic filter.
            let mut p1_opener = base_opener.clone();
            p1_opener.projection = phase1_projection;
            p1_opener.limit = None;
            p1_opener.has_output_ordering = false;
            p1_opener.dynamic_filters = Arc::new(Default::default());
            p1_opener.filter = match (&static_filter, &dyn_filter_pair) {
                (Some(sf), Some((df, _))) => {
                    conjunction_opt([Arc::clone(sf), Arc::clone(df) as PhysicalExprRef])
                }
                (None, Some((df, _))) => Some(Arc::clone(df) as PhysicalExprRef),
                (Some(sf), None) => Some(Arc::clone(sf)),
                (None, None) => None,
            };
            let p1_file_pruning = match (&static_file_pruning, &dyn_filter_pair) {
                (Some(sf), Some((df, _))) => {
                    conjunction_opt([Arc::clone(sf), Arc::clone(df) as PhysicalExprRef])
                }
                (None, Some((df, _))) => Some(Arc::clone(df) as PhysicalExprRef),
                (Some(sf), None) => Some(Arc::clone(sf)),
                (None, None) => None,
            };
            p1_opener.file_pruning_predicate = p1_file_pruning;

            let shared_topk = Arc::new(Mutex::new(SharedTopK::new(
                fetch,
                primary_key.clone(),
                dyn_filter_pair,
            )));

            // Phase 1: order files by primary-key statistics and scan in adaptive waves so
            // time-ordered or non-overlapping files prune remaining files before opening them,
            // while overlapping/unsorted files still scan at full parallelism in wave 1.
            let p1_opener = Arc::new(p1_opener);
            let p1_sort_exprs = Arc::new(phase1_sort_exprs);
            let primary_key_arc = Arc::new(primary_key.clone());

            let ordered_files = order_files_for_topk(&files, primary_key.as_ref());
            let mut cursor = 0usize;
            let mut min_wave = 1usize;

            while cursor < ordered_files.len() {
                let (heap_full, bound) = {
                    let guard = shared_topk.lock();
                    (guard.heap.len() >= fetch, guard.published_bound.clone())
                };

                // Skip files strictly pruned by the current global Top-K cutoff.
                while cursor < ordered_files.len()
                    && is_file_pruned(
                        &ordered_files[cursor],
                        primary_key.as_ref(),
                        heap_full,
                        bound.as_ref(),
                    )
                {
                    cursor += 1;
                }
                if cursor >= ordered_files.len() {
                    break;
                }

                let wave_start = cursor;
                cursor += 1;
                let pivot = &ordered_files[wave_start];
                while cursor < ordered_files.len() && (cursor - wave_start) < concurrency {
                    let cand = &ordered_files[cursor];
                    if is_file_pruned(cand, primary_key.as_ref(), heap_full, bound.as_ref()) {
                        cursor += 1;
                        continue;
                    }
                    let force_include = (cursor - wave_start) < min_wave;
                    if !force_include && !files_overlap_pivot(pivot, cand, primary_key.as_ref()) {
                        break;
                    }
                    cursor += 1;
                }

                let wave: Vec<(usize, PartitionedFile)> = ordered_files[wave_start..cursor]
                    .iter()
                    .filter(|entry| {
                        !is_file_pruned(entry, primary_key.as_ref(), heap_full, bound.as_ref())
                    })
                    .map(|entry| (entry.file_idx, entry.file.clone()))
                    .collect();

                if wave.is_empty() {
                    continue;
                }

                let static_filter_arc = Arc::new(static_filter.clone());
                stream::iter(wave)
                    .map(|(file_idx, file)| {
                        let opener = Arc::clone(&p1_opener);
                        let sort_exprs = Arc::clone(&p1_sort_exprs);
                        let topk = Arc::clone(&shared_topk);
                        let pk = Arc::clone(&primary_key_arc);
                        let static_filter = Arc::clone(&static_filter_arc);
                        async move {
                            if sort_exprs.len() == 1
                                && let Some(pk_spec) = pk.as_ref()
                                && pk_spec.supports_zoned_fast_path()
                                && try_scan_file_phase1_zoned(
                                    &opener,
                                    &file,
                                    file_idx,
                                    pk_spec,
                                    static_filter.as_ref().as_ref(),
                                    fetch,
                                    &topk,
                                )
                                .await?
                            {
                                return Ok::<(), DataFusionError>(());
                            }

                            let mut file_stream = opener.open(file)?.await?;
                            let mut local_heap: BinaryHeap<TopKEntry> =
                                BinaryHeap::with_capacity(fetch + 1);
                            let mut converter: Option<RowConverter> = None;

                            while let Some(batch) = file_stream.try_next().await? {
                                let n = batch.num_rows();
                                if n == 0 {
                                    continue;
                                }
                                let row_idx_col = batch
                                    .column(batch.num_columns() - 1)
                                    .as_primitive::<UInt64Type>();

                                let mut sort_arrays = Vec::with_capacity(sort_exprs.len());
                                for se in sort_exprs.iter() {
                                    let arr = se.expr.evaluate(&batch)?.into_array(n)?;
                                    sort_arrays.push(arr);
                                }

                                let conv = match converter.as_mut() {
                                    Some(c) => c,
                                    None => {
                                        let fields: Vec<SortField> = sort_arrays
                                            .iter()
                                            .zip(sort_exprs.iter())
                                            .map(|(a, se)| {
                                                SortField::new_with_options(
                                                    a.data_type().clone(),
                                                    se.options,
                                                )
                                            })
                                            .collect();
                                        converter.insert(RowConverter::new(fields)?)
                                    }
                                };
                                let rows = conv.convert_columns(&sort_arrays)?;

                                let mut batch_improved = false;
                                for i in 0..n {
                                    let row = rows.row(i);
                                    let take = if local_heap.len() < fetch {
                                        true
                                    } else if let Some(worst) = local_heap.peek() {
                                        row.as_ref() < worst.sort_key.as_ref()
                                    } else {
                                        false
                                    };
                                    if take {
                                        let primary_val = if let Some(pk_spec) = pk.as_ref() {
                                            Some(ScalarValue::try_from_array(
                                                sort_arrays[pk_spec.sort_expr_idx].as_ref(),
                                                i,
                                            )?)
                                        } else {
                                            None
                                        };
                                        if local_heap.len() == fetch {
                                            local_heap.pop();
                                        }
                                        local_heap.push(TopKEntry {
                                            sort_key: row.owned(),
                                            primary_val,
                                            file_idx,
                                            row_idx: row_idx_col.value(i),
                                        });
                                        batch_improved = true;
                                    }
                                }

                                if batch_improved && local_heap.len() == fetch {
                                    // Publish tightened cutoff so other files can prune early,
                                    // without duplicating entries in the global heap.
                                    if let Some(worst) = local_heap.peek() {
                                        topk.lock()
                                            .observe_local_cutoff(worst.primary_val.as_ref());
                                    }
                                }
                            }

                            if !local_heap.is_empty() {
                                topk.lock().merge_entries(local_heap);
                            }
                            Ok::<(), DataFusionError>(())
                        }
                    })
                    .buffer_unordered(concurrency)
                    .try_collect::<Vec<()>>()
                    .await?;

                min_wave = (min_wave * 2).min(concurrency);
            }

            // Extract global <= K winners in exact sorted order.
            let mut winners: Vec<TopKEntry> = {
                let mut guard = shared_topk.lock();
                std::mem::take(&mut guard.heap).into_vec()
            };
            if winners.is_empty() {
                return Ok(RecordBatch::new_empty(schema));
            }
            winners.sort();

            // Group winning row indices by file_idx -> Vec<(row_idx, global_rank)>.
            let mut by_file: HashMap<usize, Vec<(u64, usize)>> = HashMap::new();
            for (rank, entry) in winners.iter().enumerate() {
                by_file
                    .entry(entry.file_idx)
                    .or_default()
                    .push((entry.row_idx, rank));
            }

            // Phase 2 opener: full original projection + row_index() (to match exact global_rank),
            // NO filter (rows were already selected in Phase 1).
            let mut p2_proj_vec: Vec<ProjectionExpr> = orig_projection.as_ref().to_vec();
            p2_proj_vec.push(ProjectionExpr {
                expr: row_index(),
                alias: ROW_IDX_ALIAS.to_string(),
            });
            let mut p2_opener = base_opener;
            p2_opener.projection = ProjectionExprs::new(p2_proj_vec);
            p2_opener.filter = None;
            p2_opener.file_pruning_predicate = None;
            p2_opener.dynamic_filters = Arc::new(Default::default());
            p2_opener.limit = None;
            p2_opener.has_output_ordering = false;
            let p2_opener = Arc::new(p2_opener);

            let num_output_cols = schema.fields().len();
            let total_winners = winners.len();

            // Phase 2: point-take winning rows per file in parallel.
            let per_file_results: Vec<(Vec<RecordBatch>, Vec<usize>)> = stream::iter(by_file)
                .map(|(file_idx, mut row_ranks)| {
                    let opener = Arc::clone(&p2_opener);
                    let out_schema = Arc::clone(&schema);
                    let mut file = files[file_idx].clone();
                    async move {
                        row_ranks.sort_unstable_by_key(|&(row_idx, _)| row_idx);
                        let row_to_rank: HashMap<u64, usize> = row_ranks.iter().copied().collect();
                        let indices = StrictSortedBuffer::try_new(
                            row_ranks
                                .iter()
                                .map(|&(row_idx, _)| row_idx)
                                .collect::<Buffer<u64>>(),
                        )
                        .map_err(|e| {
                            exec_datafusion_err!("row indices not strictly sorted: {e}")
                        })?;

                        file.range = None;
                        file.extensions.insert(
                            VortexAccessPlan::default()
                                .with_selection(Selection::IncludeByIndex(indices)),
                        );

                        let mut file_stream = opener.open(file)?.await?;
                        let mut batches = Vec::new();
                        let mut ranks = Vec::with_capacity(row_ranks.len());
                        while let Some(batch) = file_stream.try_next().await? {
                            let n = batch.num_rows();
                            if n == 0 {
                                continue;
                            }
                            let r_col = batch.column(num_output_cols).as_primitive::<UInt64Type>();
                            for i in 0..n {
                                let ridx = r_col.value(i);
                                let rank = *row_to_rank.get(&ridx).ok_or_else(|| {
                                    exec_datafusion_err!(
                                        "Phase 2 returned unexpected row_idx {ridx}"
                                    )
                                })?;
                                ranks.push(rank);
                            }
                            // Drop the trailing __vortex_top_k_row_idx__ column.
                            let cols = batch.columns()[..num_output_cols].to_vec();
                            let trimmed = RecordBatch::try_new_with_options(
                                Arc::clone(&out_schema),
                                cols,
                                &RecordBatchOptions::new().with_row_count(Some(n)),
                            )?;
                            batches.push(trimmed);
                        }
                        Ok::<(Vec<RecordBatch>, Vec<usize>), DataFusionError>((batches, ranks))
                    }
                })
                .buffer_unordered(concurrency)
                .try_collect()
                .await?;

            let mut all_batches = Vec::new();
            let mut rank_to_pos = vec![0u32; total_winners];
            let mut pos = 0u32;
            for (batches, ranks) in per_file_results {
                for b in batches {
                    all_batches.push(b);
                }
                for rank in ranks {
                    rank_to_pos[rank] = pos;
                    pos += 1;
                }
            }

            if all_batches.is_empty() {
                return Ok(RecordBatch::new_empty(schema));
            }
            let combined = concat_batches(&schema, &all_batches)?;
            let take_idx = UInt32Array::from(rank_to_pos);
            let ordered = take_record_batch(&combined, &take_idx)?;
            Ok(ordered)
        };

        let s = stream::once(fut);
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema(), s)))
    }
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

fn i64_opt_to_scalar(val: Option<i64>, dt: &DataType) -> ScalarValue {
    match dt {
        DataType::Int64 => ScalarValue::Int64(val),
        DataType::Timestamp(TimeUnit::Second, tz) => ScalarValue::TimestampSecond(val, tz.clone()),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            ScalarValue::TimestampMillisecond(val, tz.clone())
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            ScalarValue::TimestampMicrosecond(val, tz.clone())
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            ScalarValue::TimestampNanosecond(val, tz.clone())
        }
        _ => ScalarValue::Null,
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
        other => Err(exec_datafusion_err!("Unsupported tick DataType: {other:?}")),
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

/// Inspects a file's root `Struct` layout to find the `Zoned` layout for `col_name`.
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

fn can_bound_beat_threshold(
    z_min: Option<i64>,
    z_max: Option<i64>,
    thresh: i64,
    descending: bool,
) -> bool {
    if descending {
        z_max.is_none_or(|m| m >= thresh)
    } else {
        z_min.is_none_or(|m| m <= thresh)
    }
}

fn cmp_i64_top_row(
    lhs: &(Option<i64>, u64),
    rhs: &(Option<i64>, u64),
    descending: bool,
    nulls_first: bool,
) -> Ordering {
    match (lhs.0, rhs.0) {
        (None, None) => lhs.1.cmp(&rhs.1),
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
        (Some(lv), Some(rv)) => {
            let ord = if descending { rv.cmp(&lv) } else { lv.cmp(&rv) };
            ord.then_with(|| lhs.1.cmp(&rhs.1))
        }
    }
}

/// Evaluates Phase 1 for a single file using its `ZonedLayout` fine-grained zone map in
/// descending/ascending zone-bound order, pruning zones against both the live global Top-K
/// threshold and `LayoutReader::pruning_evaluation` before reading sort-column data blocks.
///
/// Returns `Ok(true)` if the file was handled (and its winners merged into `shared_topk`), or
/// `Ok(false)` to fall back to general [`FileOpener`] Phase 1 scanning.
async fn try_scan_file_phase1_zoned(
    opener: &VortexOpener,
    file: &PartitionedFile,
    file_idx: usize,
    pk: &PrimaryKeySpec,
    static_filter: Option<&PhysicalExprRef>,
    fetch: usize,
    shared_topk: &Arc<Mutex<SharedTopK>>,
) -> DFResult<bool> {
    if file.range.is_some() || file.extensions.get::<VortexAccessPlan>().is_some() {
        return Ok(false);
    }
    let (vxf, this_file_schema) = opener.open_vortex_file_and_schema(file).await?;
    let row_count = vxf.row_count();
    if row_count == 0 {
        return Ok(true);
    }
    let Some(zoned_layout) = find_zoned_child(vxf.footer().layout(), &pk.table_col_name) else {
        return Ok(false);
    };
    let Some(zoned) = zoned_layout.as_opt::<Zoned>() else {
        return Ok(false);
    };
    let Some(fine_zm) = zoned.zone_maps().last() else {
        return Ok(false);
    };
    let zone_len = fine_zm.zone_len() as u64;
    let num_zones = row_count.div_ceil(zone_len);

    // Adapt and convert the static filter; fall back to FileOpener if any conjunct is residual.
    let expr_adapter = opener.expr_adapter_factory.create(
        Arc::clone(opener.table_schema.file_schema()),
        Arc::clone(&this_file_schema),
    )?;
    let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
    let adapted_filter = static_filter
        .map(|f| simplifier.simplify(expr_adapter.rewrite(Arc::clone(f))?))
        .transpose()?;
    let mut native_filters = Vec::new();
    if let Some(filter) = &adapted_filter {
        for expr in split_conjunction(filter) {
            match opener
                .expression_converter
                .try_convert(expr, &this_file_schema)?
            {
                Some(converted) => native_filters.push(converted),
                None => return Ok(false),
            }
        }
    }
    let native_filter = and_collect(native_filters)
        .map(|f| f.bind(vxf.dtype())?.optimize_recursive())
        .transpose()
        .map_err(|e| exec_datafusion_err!("Bind filter failed: {e}"))?;

    // Read the fine-grained zone table (min, max) for `pk.table_col_name`.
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
        return Ok(false);
    };

    let field_hint = Field::new("", pk.data_type.clone(), true);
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

    let descending = pk.options.descending;
    let nulls_first = pk.options.nulls_first;

    // Step 1: Collect zones whose sort-column bound can still beat the current global cutoff.
    let global_thresh = {
        let guard = shared_topk.lock();
        guard
            .published_bound
            .as_ref()
            .and_then(|sv| scalar_to_i64_ticks(sv, &pk.data_type))
    };
    let mut competitive_zones: Vec<(u64, Option<i64>, Option<i64>)> = (0..num_zones)
        .filter_map(|z| {
            let zi = usize::try_from(z).ok()?;
            let z_min = zone_mins.get(zi).copied().flatten();
            let z_max = zone_maxs.get(zi).copied().flatten();
            if let Some(th) = global_thresh
                && !can_bound_beat_threshold(z_min, z_max, th, descending)
            {
                return None;
            }
            Some((z, z_min, z_max))
        })
        .collect();
    if competitive_zones.is_empty() {
        return Ok(true);
    }

    let layout_reader = opener.shared_layout_reader_for(file, &vxf)?;

    // Step 2: Run `pruning_evaluation` across competitive zones in parallel.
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
        return Ok(true);
    }

    // Step 3: Coalesce adjacent surviving zones and evaluate in bound-ordered waves.
    let mut queue = coalesce_and_order_zones(surviving_zones, zone_len, row_count, descending);
    let sort_expr = get_item(pk.table_col_name.as_str(), root())
        .bind(vxf.dtype())
        .map_err(|e| exec_datafusion_err!("{e}"))?;

    let mut local_rows: Vec<(Option<i64>, u64)> = Vec::new();
    const WAVE_RANGES: usize = 64;

    while !queue.is_empty() {
        let live_thresh = {
            let local_th = (local_rows.len() >= fetch)
                .then(|| local_rows[fetch - 1].0)
                .flatten();
            let global_th = shared_topk
                .lock()
                .published_bound
                .as_ref()
                .and_then(|sv| scalar_to_i64_ticks(sv, &pk.data_type));
            match (local_th, global_th) {
                (Some(a), Some(b)) => Some(if descending { a.max(b) } else { a.min(b) }),
                (a, b) => a.or(b),
            }
        };
        if let Some(th) = live_thresh
            && !can_bound_beat_threshold(queue[0].min_val, queue[0].max_val, th, descending)
        {
            break;
        }

        let mut wave: Vec<Range<u64>> = Vec::with_capacity(WAVE_RANGES);
        while wave.len() < WAVE_RANGES {
            let Some(item) = queue.pop_front() else {
                break;
            };
            if let Some(th) = live_thresh
                && !can_bound_beat_threshold(item.min_val, item.max_val, th, descending)
            {
                queue.clear();
                break;
            }
            wave.push(item.row_range);
        }
        if wave.is_empty() {
            continue;
        }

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

        for hits in try_join_all(wave_futs).await? {
            local_rows.extend(hits);
        }
        local_rows.sort_by(|a, b| cmp_i64_top_row(a, b, descending, nulls_first));
        local_rows.truncate(fetch);

        if local_rows.len() == fetch
            && let Some(worst_val) = local_rows[fetch - 1].0
        {
            let sv = i64_opt_to_scalar(Some(worst_val), &pk.data_type);
            shared_topk.lock().observe_local_cutoff(Some(&sv));
        }
    }

    if !local_rows.is_empty() {
        let vals: Vec<Option<i64>> = local_rows.iter().map(|&(v, _)| v).collect();
        let arr = i64_vec_to_arrow(vals, &pk.data_type)?;
        let conv = RowConverter::new(vec![SortField::new_with_options(
            pk.data_type.clone(),
            pk.options,
        )])?;
        let rows = conv.convert_columns(&[arr])?;
        let entries: Vec<TopKEntry> = local_rows
            .iter()
            .enumerate()
            .map(|(i, &(val, row_idx))| TopKEntry {
                sort_key: rows.row(i).owned(),
                primary_val: Some(i64_opt_to_scalar(val, &pk.data_type)),
                file_idx,
                row_idx,
            })
            .collect();
        shared_topk.lock().merge_entries(entries);
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::Int64Array;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use arrow_array::StructArray as ArrowStructArray;
    use arrow_array::TimestampMicrosecondArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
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
    use rstest::rstest;
    use tempfile::TempDir;
    use vortex::VortexSessionDefault;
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
                    if let Some(rewritten) =
                        VortexTopKLateMaterializationExec::try_from_plan(&node)?
                    {
                        return Ok(Transformed::yes(rewritten));
                    }
                    Ok(Transformed::no(node))
                })?
                .data)
        }

        fn name(&self) -> &str {
            "vortex_top_k_late_materialization"
        }

        fn schema_check(&self) -> bool {
            true
        }
    }

    fn events_schema() -> SchemaRef {
        let meta_fields = Fields::from(vec![Field::new("detail", DataType::Utf8, false)]);
        Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                true,
            ),
            Field::new("tag", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("meta", DataType::Struct(meta_fields), false),
        ]))
    }

    async fn write_events_file(
        session: &VortexSession,
        path: &Path,
        rows: &[(Option<i64>, i64, &str)],
    ) -> anyhow::Result<()> {
        let schema = events_schema();
        let ts_arr: ArrowArrayRef = Arc::new(
            TimestampMicrosecondArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>())
                .with_timezone_opt(Some(Arc::from("UTC"))),
        );
        let tag_arr: ArrowArrayRef =
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1)));
        let payload_arr: ArrowArrayRef =
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.2)));
        let detail_arr: ArrowArrayRef = Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| format!("detail:{}", r.2)),
        ));
        let meta_fields = Fields::from(vec![Field::new("detail", DataType::Utf8, false)]);
        let meta_arr: ArrowArrayRef = Arc::new(ArrowStructArray::try_new(
            meta_fields,
            vec![detail_arr],
            None,
        )?);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![ts_arr, tag_arr, payload_arr, meta_arr],
        )?;
        let vx_arr = session.arrow().from_arrow_record_batch(batch, &schema)?;

        let strategy = WriteStrategyBuilder::from_session(session)
            .with_row_block_size(4)
            .build();
        let mut f = tokio::fs::File::create(path).await?;
        session
            .write_options()
            .with_strategy(strategy)
            .write(&mut f, vx_arr.to_array_stream())
            .await?;
        Ok(())
    }

    async fn make_ctx(
        dir: &str,
        scan_v2: bool,
        enable_pushdown: bool,
    ) -> anyhow::Result<SessionContext> {
        let session = VortexSession::default().with_tokio();
        let config = SessionConfig::new().with_target_partitions(2);
        let mut builder = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features();
        if enable_pushdown {
            builder = builder.with_physical_optimizer_rule(Arc::new(TopKRule));
        }
        let ctx = SessionContext::new_with_state(builder.build());
        let opts = VortexTableOptions {
            scan_v2,
            ..VortexTableOptions::default()
        };
        let format: Arc<dyn FileFormat> = Arc::new(VortexFormat::new_with_options(session, opts));
        let table_path = ListingTableUrl::parse(dir)?;
        let listing_options = ListingOptions::new(format).with_file_extension(".vortex");
        let table_cfg = ListingTableConfig::new(table_path)
            .with_listing_options(listing_options)
            .with_schema(events_schema());
        ctx.register_table("events", Arc::new(ListingTable::try_new(table_cfg)?))?;
        Ok(ctx)
    }

    fn format_batches(batches: &[RecordBatch]) -> String {
        pretty_format_batches(batches).unwrap().to_string()
    }

    #[rstest]
    #[tokio::test]
    async fn unified_topk_zoned_and_late_mat_match_standard_datafusion(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let session = VortexSession::default().with_tokio();

        let f0 = vec![
            (Some(100), 1, "alpha_0"),
            (Some(150), 2, "beta_1"),
            (Some(200), 1, "alpha_2"),
            (Some(250), 2, "gamma_3"),
            (Some(300), 1, "alpha_4"),
            (Some(350), 2, "beta_5"),
        ];
        let f1 = vec![
            (Some(1_000), 1, "alpha_6"),
            (Some(1_100), 2, "beta_7"),
            (Some(1_200), 1, "gamma_8"),
            (Some(1_300), 1, "alpha_9"),
            (None, 2, "null_ts"),
            (Some(1_400), 2, "beta_10"),
        ];
        let f2 = vec![
            (Some(500), 2, "gamma_11"),
            (Some(600), 1, "alpha_12"),
            (Some(1_250), 2, "beta_13"),
            (Some(1_350), 1, "alpha_14"),
            (Some(1_500), 1, "alpha_15"),
            (Some(1_600), 2, "beta_16"),
        ];

        write_events_file(&session, &dir.path().join("f0.vortex"), &f0).await?;
        write_events_file(&session, &dir.path().join("f1.vortex"), &f1).await?;
        write_events_file(&session, &dir.path().join("f2.vortex"), &f2).await?;

        let dir_str = dir.path().to_string_lossy().to_string();
        let baseline = make_ctx(&dir_str, scan_v2, false).await?;
        let pushed = make_ctx(&dir_str, scan_v2, true).await?;

        let queries = [
            // Single-key zoned DESC NULLS LAST (UTC Timestamp)
            "SELECT ts, tag, payload FROM events ORDER BY ts DESC NULLS LAST LIMIT 5",
            // Single-key zoned ASC NULLS LAST
            "SELECT ts, tag, payload FROM events ORDER BY ts ASC NULLS LAST LIMIT 5",
            // Single-key ASC NULLS FIRST with deferred Struct (must surface NULL row across files)
            "SELECT ts, tag, meta FROM events ORDER BY ts ASC NULLS FIRST LIMIT 4",
            // Filtered zoned Top-K
            "SELECT ts, tag, payload FROM events WHERE tag = 2 ORDER BY ts DESC NULLS LAST LIMIT 4",
            // Projected Top-K where sort column is projected away above SortExec
            "SELECT tag, payload FROM events WHERE tag = 1 ORDER BY ts DESC NULLS LAST LIMIT 3",
            // Multi-column sort with deferred nested Struct column (general Phase 1 + RowConverter)
            "SELECT tag, ts, meta FROM events ORDER BY tag DESC, ts DESC NULLS LAST LIMIT 5",
            // LIKE filter + deferred nested Struct column (general Phase 1 late materialization)
            "SELECT ts, payload, meta FROM events WHERE payload LIKE 'beta%' ORDER BY ts DESC NULLS LAST LIMIT 4",
        ];

        for (idx, sql) in queries.iter().enumerate() {
            let df_pushed = pushed.sql(sql).await?;
            let plan = df_pushed.clone().create_physical_plan().await?;
            let plan_str = displayable(plan.as_ref()).indent(true).to_string();
            assert!(
                plan_str.contains("VortexTopKLateMaterializationExec"),
                "[scan_v2={scan_v2}] Query {idx} did not use VortexTopKLateMaterializationExec:\n{plan_str}"
            );

            let expected = baseline.sql(sql).await?.collect().await?;
            let actual = df_pushed.collect().await?;
            assert_eq!(
                format_batches(&actual),
                format_batches(&expected),
                "[scan_v2={scan_v2}] Mismatch on query {idx}: {sql}"
            );
        }

        Ok(())
    }
}
