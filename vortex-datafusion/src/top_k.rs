// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Two-phase Top-K late materialization over Vortex V2 scans.
//!
//! When DataFusion plans a Top-K (`SortPreservingMergeExec(fetch=K)` above `SortExec(fetch=K)`
//! above a Vortex V2 `DataSourceExec`) and the scan projects wide or non-sort columns (such as a
//! shredded `Variant` `payload` or large `input`/`output` text columns), materializing every
//! filtered row before the Top-K discards almost all of that work.
//!
//! [`VortexTopKLateMaterializationExec`] splits execution into two phases:
//! 1. **Phase 1**: Deduplicates split file ranges to whole files and scans only the sort-key
//!    columns plus [`row_index()`] under the original predicate and a shared dynamic Top-K bound
//!    on the primary sort key, maintaining a bounded global Top-K heap of `(sort_key, file_idx,
//!    row_idx)`.
//! 2. **Phase 2**: Materializes the full requested projection (including wide columns) only for
//!    the `<= K` winning `(file_idx, row_idx)` rows via Vortex point-take
//!    (`Selection::IncludeByIndex`), then reorders them into the exact global Top-K order.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::HashSet;
use std::fmt;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::RecordBatch;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use arrow_schema::SchemaRef;
use arrow_schema::SortOptions;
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
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::utils::conjunction_opt;
use datafusion_physical_plan::DisplayAs;
use datafusion_physical_plan::DisplayFormatType;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::PlanProperties;
use datafusion_physical_plan::execution_plan::Boundedness;
use datafusion_physical_plan::execution_plan::EmissionType;
use datafusion_physical_plan::Partitioning;
use datafusion_physical_plan::metrics::MetricsSet;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use parking_lot::Mutex;
use vortex::buffer::Buffer;
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::parallelism::get_available_parallelism;

use crate::VortexAccessPlan;
use crate::VortexSource;
use crate::row_index::row_index;

/// Upper bound on `LIMIT K` for two-phase Top-K late materialization.
const MAX_TOP_K_FETCH: usize = 1024;

/// Internal column name appended to Phase 1 and Phase 2 projections to carry file-local row IDs.
const ROW_IDX_ALIAS: &str = "__vortex_top_k_row_idx__";

/// Primary sort key descriptor for dynamic Top-K bound pruning.
#[derive(Debug, Clone)]
struct PrimaryKeySpec {
    /// Column name in the table schema.
    table_col_name: String,
    /// Column index in the table schema.
    table_col_idx: usize,
    /// Index of this key in `phase1_sort_exprs`.
    sort_expr_idx: usize,
    /// Sort direction & null ordering.
    options: SortOptions,
    /// Whether publishing a non-null cutoff (`>=` / `<=`) is exact (true when `!nulls_first` or
    /// the column is non-nullable).
    can_prune_non_null: bool,
}

/// Two-phase Top-K late materialization operator directly over a Vortex V2 [`DataSourceExec`].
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
    /// Attempts to replace a `SortPreservingMergeExec(fetch=K)` above `SortExec(fetch=K)` above a
    /// Vortex V2 `DataSourceExec` with two-phase late materialization.
    pub fn try_from_sort_merge(
        merge: &SortPreservingMergeExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(fetch) = merge.fetch() else {
            return Ok(None);
        };
        let Some(sort) = merge.input().downcast_ref::<SortExec>() else {
            return Ok(None);
        };
        if sort.fetch() != Some(fetch) {
            return Ok(None);
        }
        Self::try_build(merge.expr().clone(), fetch, sort.input())
    }

    /// Attempts to replace a single-partition `SortExec(fetch=K)` directly above a Vortex V2
    /// `DataSourceExec` with two-phase late materialization.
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

        let Some(source_exec) = input.downcast_ref::<DataSourceExec>() else {
            return Ok(None);
        };
        let Some(file_scan_config) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        else {
            return Ok(None);
        };
        let Some(vortex_source) = file_scan_config.file_source().downcast_ref::<VortexSource>()
        else {
            return Ok(None);
        };

        if !vortex_source.is_scan_v2()
            || !file_scan_config.table_partition_cols().is_empty()
            || file_scan_config.limit.is_some()
        {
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
        if needed_cols.len() >= orig_proj.len() {
            return Ok(None);
        }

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
                        Ok(Transformed::yes(Arc::new(df_expr::Column::new(
                            col.name(),
                            p1_idx,
                        ))
                            as PhysicalExprRef))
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
                            | DataType::Timestamp(_, None)
                            | DataType::Date32
                    ) {
                        primary_key = Some(PrimaryKeySpec {
                            table_col_name: field.name().clone(),
                            table_col_idx: table_col.index(),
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

        if !has_heavy_deferred && !has_prunable_file_ranges(&files, primary_key.as_ref()) {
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
    if files.len() < 4 {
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
    dynamic_filter: Option<(
        Arc<df_expr::DynamicFilterPhysicalExpr>,
        PhysicalExprRef,
    )>,
    published_bound: Option<ScalarValue>,
}

impl SharedTopK {
    fn new(
        fetch: usize,
        primary_key: Option<PrimaryKeySpec>,
        dynamic_filter: Option<(
            Arc<df_expr::DynamicFilterPhysicalExpr>,
            PhysicalExprRef,
        )>,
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
                write!(
                    f,
                    "fetch={}\nfiles={}",
                    self.fetch,
                    self.files.len()
                )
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
        let base_opener = self.vortex_source.create_vortex_opener(
            object_store,
            &self.file_scan_config,
            0,
        )?;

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
                (Some(sf), Some((df, _))) => conjunction_opt([
                    Arc::clone(sf),
                    Arc::clone(df) as PhysicalExprRef,
                ]),
                (None, Some((df, _))) => Some(Arc::clone(df) as PhysicalExprRef),
                (Some(sf), None) => Some(Arc::clone(sf)),
                (None, None) => None,
            };
            let p1_file_pruning = match (&static_file_pruning, &dyn_filter_pair) {
                (Some(sf), Some((df, _))) => conjunction_opt([
                    Arc::clone(sf),
                    Arc::clone(df) as PhysicalExprRef,
                ]),
                (None, Some((df, _))) => Some(Arc::clone(df) as PhysicalExprRef),
                (Some(sf), None) => Some(Arc::clone(sf)),
                (None, None) => None,
            };
            p1_opener.set_file_pruning_predicate(p1_file_pruning);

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
                    && is_file_pruned(&ordered_files[cursor], primary_key.as_ref(), heap_full, bound.as_ref())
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

                stream::iter(wave)
                    .map(|(file_idx, file)| {
                        let opener = Arc::clone(&p1_opener);
                        let sort_exprs = Arc::clone(&p1_sort_exprs);
                        let topk = Arc::clone(&shared_topk);
                        let pk = Arc::clone(&primary_key_arc);
                        async move {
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
                                    .as_primitive::<arrow_array::types::UInt64Type>();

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
                                        topk.lock().observe_local_cutoff(worst.primary_val.as_ref());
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
            p2_opener.set_file_pruning_predicate(None);
            p2_opener.dynamic_filters = Arc::new(Default::default());
            p2_opener.limit = None;
            p2_opener.has_output_ordering = false;
            let p2_opener = Arc::new(p2_opener);

            let num_output_cols = schema.fields().len();
            let total_winners = winners.len();

            // Phase 2: point-take winning rows per file in parallel.
            let per_file_results: Vec<(Vec<RecordBatch>, Vec<usize>)> =
                stream::iter(by_file.into_iter())
                    .map(|(file_idx, mut row_ranks)| {
                        let opener = Arc::clone(&p2_opener);
                        let mut file = files[file_idx].clone();
                        async move {
                            row_ranks.sort_unstable_by_key(|&(row_idx, _)| row_idx);
                            let row_to_rank: HashMap<u64, usize> =
                                row_ranks.iter().copied().collect();
                            let indices = StrictSortedBuffer::try_new(
                                row_ranks.iter().map(|&(row_idx, _)| row_idx).collect::<Buffer<u64>>(),
                            )
                            .map_err(|e| exec_datafusion_err!("row indices not strictly sorted: {e}"))?;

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
                                let r_col = batch
                                    .column(num_output_cols)
                                    .as_primitive::<arrow_array::types::UInt64Type>();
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
                                let trimmed = RecordBatch::try_new(
                                    Arc::new(arrow_schema::Schema::new(
                                        batch.schema().fields()[..num_output_cols].to_vec(),
                                    )),
                                    cols,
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
