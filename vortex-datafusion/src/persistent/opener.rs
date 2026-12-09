// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::convert::Infallible;
use std::future::ready;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Weak;

use arrow_array::RecordBatchOptions;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use datafusion_common::ColumnStatistics;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::array::RecordBatch;
use datafusion_common::exec_datafusion_err;
use datafusion_common::stats::Precision as DFPrecision;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file_stream::FileOpenFuture;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::utils::conjunction_opt;
use datafusion_physical_expr::utils::reassign_expr_columns;
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion_physical_expr_adapter::replace_columns_with_literals;
use datafusion_physical_plan::expressions as df_expr;
use datafusion_physical_plan::filter::batch_filter;
use datafusion_physical_plan::limit::LimitStream;
use datafusion_physical_plan::metrics::BaselineMetrics;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::metrics::MetricBuilder;
use datafusion_physical_plan::metrics::MetricCategory;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use futures::stream;
use futures::stream::BoxStream;
use object_store::ObjectMeta;
use tracing::Instrument;
use vortex::array::ArrayRef;
use vortex::dtype::DType;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::expr::Expression;
use vortex::expr::and_collect;
use vortex::expr::lit;
use vortex::expr::not;
use vortex::expr::transform::replace;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::VortexFile;
use vortex::io::InstrumentedReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutReader;
use vortex::layout::LayoutRef;
use vortex::layout::layouts::indexed::Indexed;
use vortex::layout::scan::metrics::ScanMetrics;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::scan::split_by::SplitBy;
use vortex::layout::scan::v2::ScanBuilder as V2ScanBuilder;
use vortex::layout::scan::v2::partition_row_range;
use vortex::layout::segments::SegmentSource;
use vortex::metrics::Label;
use vortex::metrics::MetricsRegistry;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::scan::execution::driver::ChunkBudget;
use vortex::scan::execution::driver::ScanDriver;
use vortex::scan::prepare::ScanCache;
use vortex::scan::prepare::WeakScanCache;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_utils::aliases::dash_map::DashMap;
use vortex_utils::aliases::dash_map::Entry;

use crate::VortexAccessPlan;
use crate::convert::exprs::ExpressionConverter;
use crate::convert::exprs::ProcessedProjection;
use crate::convert::exprs::raw_projection;
use crate::convert::schema::calculate_physical_schema;
use crate::convert::stats::aggregate_stats_to_df;
use crate::convert::to_record_batch;
use crate::metrics::PARTITION_LABEL;
use crate::metrics::PATH_LABEL;
use crate::persistent::cache::CacheScope;
use crate::persistent::cache::CachedVortexMetadata;
use crate::persistent::cache::FileCache;
use crate::persistent::cache::ObjectGeneration;
use crate::persistent::cache::is_cached_metadata_valid;
use crate::persistent::pruning::FilePruner;
use crate::persistent::pruning::FilePruningCache;
use crate::persistent::reader::VortexReaderFactory;
use crate::persistent::stream::PrunableStream;
use crate::v2::dynamic_filters::convert_dynamic_filter;

#[derive(Clone)]
pub(crate) struct VortexOpener {
    /// The partition this opener is assigned to. Only used for labeling metrics.
    pub partition: usize,
    pub session: VortexSession,
    pub cache_scope: CacheScope,
    pub vortex_reader_factory: Arc<dyn VortexReaderFactory>,
    /// Optional table schema projection. The indices are w.r.t. the `table_schema`, which is
    /// all fields in the final scan result not including the partition columns.
    pub projection: ProjectionExprs,
    /// Exact filter accepted during planning. Per-file adaptation may move parts
    /// of it to DataFusion residual evaluation before projection and limits.
    pub filter: Option<PhysicalExprRef>,
    /// Filter expression used by DataFusion's FilePruner to eliminate files based on
    /// statistics and partition values without opening them.
    pub file_pruning_predicate: Option<PhysicalExprRef>,
    pub file_pruning_cache: Arc<FilePruningCache>,
    pub expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    /// This is the table's schema without partition columns. It may contain fields which do
    /// not exist in the file, and are supplied by the `schema_adapter_factory`.
    pub table_schema: TableSchema,
    /// If provided, the scan will not return more than this many rows.
    pub limit: Option<u64>,
    /// A metrics object for tracking performance of the scan.
    pub metrics_registry: Arc<dyn MetricsRegistry>,
    /// Aggregate scan counters shared across the source.
    pub scan_metrics: ScanMetrics,
    /// DataFusion-native metrics exposed through `DataSourceExec`.
    pub df_metrics: ExecutionPlanMetricsSet,
    /// A shared cache of file readers keyed by path with their object generation.
    ///
    /// To save on the overhead of reparsing FlatBuffers and rebuilding the layout tree, we cache
    /// a file reader the first time we read a file generation.
    pub layout_readers: Arc<FileCache<Weak<dyn LayoutReader>>>,
    /// Shared V2 segment sources keyed by path with their object generation.
    ///
    /// Partitions of one file read through one source, so a chunk straddling a partition
    /// boundary and the file's metadata segments are read once, as they are for V1 through the
    /// shared layout reader.
    pub segment_sources: Arc<FileCache<Weak<dyn SegmentSource>>>,
    /// The V2 scan cache each open file's partitions share: its lowered layout, filter and
    /// projection plans, pruned zones and dictionary values, built once per file generation.
    pub scan_caches: Arc<FileCache<WeakScanCache>>,
    /// Shared V1 full-file natural splits keyed by path with their object generation.
    pub natural_splits: Arc<FileCache<Arc<NaturalSplits>>>,
    /// Shared physical Arrow schemas of each file, keyed by path with their object generation.
    pub file_schemas: Arc<FileCache<SchemaRef>>,
    /// The Vortex expression of each dynamic filter of `filter`, converted once for every file
    /// and partition of the scan. Sharing it lets the scan cache of each file keep the filter's
    /// plans for every partition that scans the file.
    pub dynamic_filters: Arc<DashMap<DynamicFilterKey, Expression>>,
    /// Whether the query has output ordering specified
    pub has_output_ordering: bool,

    pub expression_converter: Arc<dyn ExpressionConverter>,
    pub file_metadata_cache: Option<Arc<FileMetadataCache>>,
    /// Whether to enable expression pushdown into the underlying Vortex scan.
    pub projection_pushdown: bool,
    pub scan_concurrency: Option<usize>,
    pub scan_v2: bool,
    /// The chunks in flight that the V2 scans of all partitions share, unless `scan_concurrency`
    /// bounds each file's scan instead.
    pub chunk_budget: ChunkBudget,
}

/// Identifies a dynamic filter of a scan's predicate by its allocation, which the predicate keeps
/// alive for as long as the scan.
pub(crate) type DynamicFilterKey = usize;

impl VortexOpener {
    /// The predicate without its dynamic filters, and each dynamic filter's columns and Vortex
    /// expression. A dynamic filter is converted once, against the table schema, for the whole
    /// scan.
    pub(crate) fn split_dynamic_filters(&self) -> (Option<PhysicalExprRef>, Vec<(Vec<String>, Expression)>) {
        let Some(filter) = &self.filter else {
            return (None, Vec::new());
        };
        let (dynamic, exact): (Vec<_>, Vec<_>) =
            split_conjunction(filter).into_iter().partition(|conjunct| {
                DynamicFilterTracking::classify(conjunct).contains_dynamic_filter()
            });
        if dynamic.is_empty() {
            return (Some(Arc::clone(filter)), Vec::new());
        }
        let dynamic = dynamic
            .into_iter()
            .map(|conjunct| {
                let columns = collect_columns(conjunct)
                    .into_iter()
                    .map(|column| column.name().to_string())
                    .collect();
                let key = Arc::as_ptr(conjunct).cast::<()>().addr();
                let expression = self
                    .dynamic_filters
                    .entry(key)
                    .or_insert_with(|| {
                        convert_dynamic_filter(
                            Arc::clone(conjunct),
                            Arc::clone(self.table_schema.file_schema()),
                            Arc::clone(&self.expression_converter),
                        )
                    })
                    .clone();
                (columns, expression)
            })
            .collect();
        (conjunction_opt(exact.into_iter().cloned()), dynamic)
    }
}

/// Replaces every expression in `projection` that one of `filters` equates to a literal with
/// that literal.
///
/// The scan applies `filters` before `projection`, so in every row it projects such an expression
/// has the literal's value. DataFusion still asks for it, because it plans the projection before
/// the scan absorbs the filter. Folding saves computing it again, which for a `variant_get` is a
/// pass over the Variant.
///
/// Only computed expressions of types whose equal values are identical are folded: floats are
/// left alone because `0.0 = -0.0`, and plain columns because reading them is cheap.
fn fold_filter_equalities(
    projection: Expression,
    filters: &[Expression],
    scope: &DType,
) -> Expression {
    filters.iter().fold(projection, |projection, filter| {
        if filter.as_opt::<Compare>().map(|options| options.operator()) != Some(CompareOperator::Eq)
        {
            return projection;
        }
        let (expr, literal) = match (
            filter.child(0).as_opt::<Literal>(),
            filter.child(1).as_opt::<Literal>(),
        ) {
            (None, Some(literal)) => (filter.child(0), literal),
            (Some(literal), None) => (filter.child(1), literal),
            _ => return projection,
        };
        if literal.is_null() || expr.is::<GetItem>() {
            return projection;
        }
        let Ok(dtype) = expr.return_dtype(scope) else {
            return projection;
        };
        let identical_when_equal = match &dtype {
            DType::Bool(_) | DType::Utf8(_) | DType::Binary(_) => true,
            DType::Primitive(ptype, _) => ptype.is_int(),
            _ => false,
        };
        if !identical_when_equal {
            return projection;
        }
        match literal.cast(&dtype) {
            Ok(value) => replace(projection, expr, lit(value)),
            Err(_) => projection,
        }
    })
}

impl FileOpener for VortexOpener {
    fn open(&self, file: PartitionedFile) -> DFResult<FileOpenFuture> {
        // Calculate the output schema before replacing partition columns with literals so it
        // retains the table and partition-field metadata declared by the plan.
        let output_schema = Arc::new(
            self.projection
                .project_schema(self.table_schema.table_schema())?,
        );
        let session = self.session.clone();
        let cache_scope = self.cache_scope.clone();
        let metrics_registry = Arc::clone(&self.metrics_registry);
        let scan_metrics = self.scan_metrics.clone();
        let labels = vec![
            Label::new(PATH_LABEL, file.path().to_string()),
            Label::new(PARTITION_LABEL, self.partition.to_string()),
        ];

        let mut projection = self.projection.clone();
        let (mut filter, dynamic_filters) = self.split_dynamic_filters();

        let reader = self.vortex_reader_factory.create_reader(&file, &session)?;

        let reader =
            InstrumentedReadAt::new_with_labels(reader, metrics_registry.as_ref(), labels.clone());

        let mut file_pruning_predicate = self.file_pruning_predicate.clone();
        let expr_adapter_factory = Arc::clone(&self.expr_adapter_factory);
        let file_metadata_cache = self.file_metadata_cache.clone();

        let unified_file_schema = Arc::clone(self.table_schema.file_schema());
        let limit = self.limit;
        let layout_readers = Arc::clone(&self.layout_readers);
        let segment_sources = Arc::clone(&self.segment_sources);
        let scan_caches = Arc::clone(&self.scan_caches);
        let natural_splits = Arc::clone(&self.natural_splits);
        let file_schemas = Arc::clone(&self.file_schemas);
        let has_output_ordering = self.has_output_ordering;
        let scan_concurrency = self.scan_concurrency;
        let chunk_budget = self.chunk_budget.clone();
        let scan_v2 = self.scan_v2;
        let file_pruning_cache = (scan_v2 && self.table_schema.table_partition_cols().is_empty())
            .then(|| Arc::clone(&self.file_pruning_cache));

        let expr_converter = Arc::clone(&self.expression_converter);
        let projection_pushdown = self.projection_pushdown;

        let predicate_creation_errors = MetricBuilder::new(&self.df_metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("num_predicate_creation_errors");

        // Replace column access for partition columns with literals
        #[expect(clippy::disallowed_types)]
        let literal_value_cols = self
            .table_schema
            .table_partition_cols()
            .iter()
            .map(|f| f.name())
            .cloned()
            .zip(file.partition_values.clone())
            .collect::<std::collections::HashMap<String, ScalarValue>>();

        if !literal_value_cols.is_empty() {
            projection = projection.try_map_exprs(|expr| {
                replace_columns_with_literals(Arc::clone(&expr), &literal_value_cols)
            })?;
            filter = filter
                .map(|p| replace_columns_with_literals(p, &literal_value_cols))
                .transpose()?;
            file_pruning_predicate = file_pruning_predicate
                .map(|p| replace_columns_with_literals(p, &literal_value_cols))
                .transpose()?;
        }

        Ok(async move {
            let mut file_pruner = file_pruning_predicate.and_then(|predicate| {
                FilePruner::try_new(
                    predicate,
                    &unified_file_schema,
                    &file,
                    predicate_creation_errors,
                    file_pruning_cache,
                )
            });

            // Check if this file should be pruned based on statistics/partition values.
            // Returns empty stream if file can be skipped entirely.
            if let Some(file_pruner) = file_pruner.as_mut()
                && file_pruner.should_prune_initial().await?
            {
                return Ok(stream::empty().boxed());
            }

            let mut open_opts = session
                .open_options()
                .with_file_size(file.object_meta.size)
                .with_metrics_registry(Arc::clone(&metrics_registry))
                .with_labels(labels);

            let cached_footer = file_metadata_cache
                .as_ref()
                .and_then(|cache| cache.get(file.path()))
                .filter(|entry| is_cached_metadata_valid(entry, &file.object_meta))
                .and_then(|entry| {
                    entry
                        .file_metadata
                        .as_any()
                        .downcast_ref::<CachedVortexMetadata>()
                        .filter(|vortex_metadata| vortex_metadata.matches_scope(&cache_scope))
                        .map(|vortex_metadata| vortex_metadata.footer().clone())
                });
            let footer_cache_hit = cached_footer.is_some();

            if let Some(footer) = cached_footer {
                open_opts = open_opts.with_footer(footer);
            }

            let vxf = open_opts
                .open_read(reader)
                .await
                .map_err(|e| exec_datafusion_err!("Failed to open Vortex file {e}"))?;

            // On a miss, cache the parsed footer so other partitions and later executions
            // skip the footer fetch and parse. `infer_schema`/`infer_stats` also populate
            // this cache, but only when planning goes through `VortexFormat`.
            if !footer_cache_hit && let Some(cache) = &file_metadata_cache {
                cache.put(
                    file.path(),
                    CachedFileMetadataEntry::new(
                        file.object_meta.clone(),
                        Arc::new(CachedVortexMetadata::new(&vxf, cache_scope.clone())),
                    ),
                );
            }

            // Check if there are rows in this file. If not, we can save
            // ourselves some work and return an empty stream.
            if vxf.row_count() == 0 {
                return Ok(stream::empty().boxed());
            }

            // Reconcile against the whole file before adapting expressions. Cache by path and
            // object generation because every partition needs the same schema, including
            // extension identity checks.
            let this_file_schema = if let Some(entry) = file_schemas.get(&file.object_meta.location)
                && entry.value().0.matches_meta(&file.object_meta)
            {
                Arc::clone(&entry.value().1)
            } else {
                let schema = Arc::new(
                    calculate_physical_schema(vxf.dtype(), &unified_file_schema, &session.arrow())
                        .map_err(|e| {
                            exec_datafusion_err!(
                                "Failed to compute the physical schema of {}: {e}",
                                file.path()
                            )
                        })?,
                );
                file_schemas.insert(
                    file.object_meta.location.clone(),
                    (
                        ObjectGeneration::from_meta(&file.object_meta),
                        Arc::clone(&schema),
                    ),
                );
                schema
            };

            let expr_adapter = expr_adapter_factory.create(
                Arc::clone(&unified_file_schema),
                Arc::clone(&this_file_schema),
            )?;

            let simplifier = PhysicalExprSimplifier::new(&this_file_schema);

            // The adapter rewrites the expressions to the local file schema, allowing
            // for schema evolution and divergence between the table's schema and individual files.
            let filter = filter
                .map(|filter| {
                    // Expression might now reference columns that don't exist in the file, so we can give it
                    // another simplification pass.
                    simplifier.simplify(expr_adapter.rewrite(filter)?)
                })
                .transpose()
                .map_err(|e| {
                    exec_datafusion_err!("Failed to adapt filter in {}: {e}", file.path())
                })?;
            let projection =
                projection.try_map_exprs(|p| simplifier.simplify(expr_adapter.rewrite(p)?))?;

            // Split the adapted filter into conjuncts Vortex evaluates natively and residual
            // conjuncts DataFusion evaluates on the raw scan output.
            let mut native_filters = Vec::new();
            let mut residual_filters = Vec::new();
            if let Some(filter) = &filter {
                if filter.data_type(&this_file_schema)? != DataType::Boolean {
                    return Err(exec_datafusion_err!(
                        "Filter must be Boolean in {}: {filter}",
                        file.path()
                    ));
                }
                for expr in split_conjunction(filter) {
                    let converted = expr_converter
                        .try_convert(expr, &this_file_schema)
                        .map_err(|e| {
                            exec_datafusion_err!(
                                "Failed to convert filter {expr} in {}: {e}",
                                file.path()
                            )
                        })?;
                    match converted {
                        Some(expr) => native_filters.push(expr),
                        None => residual_filters.push(Arc::clone(expr)),
                    }
                }
            }
            // The scan applies these exactly, unlike the dynamic filters below.
            let exact_filters = native_filters.clone();
            // The operator that produces a dynamic filter enforces it exactly, so the scan
            // evaluates it only where the file has every column it reads.
            native_filters.extend(
                dynamic_filters
                    .iter()
                    .filter(|(columns, _)| {
                        columns.iter().all(|column| {
                            this_file_schema.field_with_name(column).is_ok()
                                && !literal_value_cols.contains_key(column)
                        })
                    })
                    .map(|(_, expression)| expression.clone()),
            );
            let shared_segments =
                shared_segment_source(&segment_sources, &file.object_meta, vxf.segment_source());
            let pruning_vxf = vxf
                .clone()
                .with_segment_source(Arc::clone(&shared_segments));
            let native_filters =
                simplify_tautological_conjuncts(&pruning_vxf, native_filters).await;
            let residual_filter = conjunction_opt(residual_filters);
            let native_filter = and_collect(native_filters)
                .map(|filter| filter.bind(vxf.dtype())?.optimize_recursive())
                .transpose()
                .map_err(|e| {
                    exec_datafusion_err!("Couldn't bind Vortex scan filter in {}: {e}", file.path())
                })?;

            // Residual filters must see raw inputs before computed projections or aliases.
            let ProcessedProjection {
                scan_projection,
                scan_reference_schema,
                leftover_projection,
            } = if let Some(residual) = &residual_filter {
                raw_projection(&this_file_schema, projection, Some(residual))?
            } else if projection_pushdown {
                expr_converter.split_projection(
                    projection,
                    &this_file_schema,
                    output_schema.as_ref(),
                )?
            } else {
                expr_converter.no_pushdown_projection(projection, &this_file_schema)?
            };

            // The schema of the stream returned from the vortex scan.
            // We use a reference schema for types that don't roundtrip (Dictionary, Utf8, etc.).
            let scan_projection =
                fold_filter_equalities(scan_projection, &exact_filters, vxf.dtype())
                    .bind(vxf.dtype())
                    .and_then(|projection| projection.optimize_recursive())
                    .map_err(|_e| {
                        exec_datafusion_err!(
                            "Couldn't get the dtype for the underlying Vortex scan"
                        )
                    })?;
            let scan_dtype = scan_projection.dtype().clone();

            let stream_schema =
                calculate_physical_schema(&scan_dtype, &scan_reference_schema, &session.arrow())?;

            let leftover_projection = leftover_projection
                .try_map_exprs(|expr| reassign_expr_columns(expr, &stream_schema))?;
            let residual_filter = residual_filter
                .map(|expr| reassign_expr_columns(expr, &stream_schema))
                .transpose()?;
            let projector = leftover_projection.make_projector(&stream_schema)?;

            let byte_range = file
                .range
                .as_ref()
                .map(|range| -> DFResult<Range<u64>> {
                    Ok(Range {
                        start: u64::try_from(range.start).map_err(|_| {
                            exec_datafusion_err!("Vortex file range start is negative")
                        })?,
                        end: u64::try_from(range.end).map_err(|_| {
                            exec_datafusion_err!("Vortex file range end is negative")
                        })?,
                    })
                })
                .transpose()?;

            let stream_target_field = Field::new_struct("", stream_schema.fields().clone(), false);
            let residual_path = file.path().clone();
            let has_indexed = layout_contains_indexed(vxf.footer().layout());
            let use_v2 = scan_v2 && !has_indexed;
            let native_limit = limit
                .filter(|_| use_v2 && residual_filter.is_none())
                .map(|limit| (limit, Arc::clone(&output_schema)));
            let map_batch = move |chunk| to_record_batch(chunk, &stream_target_field, &session);

            if let Some(filter) = &native_filter
                && pruning_vxf
                    .can_prune_bound_async(filter)
                    .await
                    .unwrap_or(false)
            {
                return Ok(stream::empty().boxed());
            }

            // 0-column exact count fast path (e.g. `SELECT count(*) FROM t WHERE <indexed_pred>`):
            // when no columns are projected and no residual filter or byte range slice applies,
            // ask the layout reader for an exact index-backed row count before creating splits.
            if stream_schema.fields().is_empty()
                && output_schema.fields().is_empty()
                && residual_filter.is_none()
                && byte_range.is_none()
                && limit.is_none()
                && file.extensions.get::<VortexAccessPlan>().is_none()
            {
                let exact_count = match &native_filter {
                    None => Some(vxf.row_count()),
                    Some(filter) if has_indexed => {
                        let layout_reader =
                            shared_layout_reader(&layout_readers, &file.object_meta, &pruning_vxf)?;
                        match layout_reader.exact_row_count(filter) {
                            Ok(Some(fut)) => Some(fut.await.map_err(|e| {
                                exec_datafusion_err!(
                                    "Exact index count failed in {}: {e}",
                                    file.path()
                                )
                            })?),
                            _ => None,
                        }
                    }
                    Some(_) => None,
                };
                if let Some(count) = exact_count {
                    if count == 0 {
                        return Ok(stream::empty().boxed());
                    }
                    let batch = RecordBatch::try_new_with_options(
                        Arc::clone(&output_schema),
                        vec![],
                        &RecordBatchOptions::new().with_row_count(Some(count as usize)),
                    )?;
                    return Ok(stream::once(ready(Ok(batch))).boxed());
                }
            }

            let stream = if use_v2 {
                let mut scan_file = vxf.scan_file();
                scan_file.segments = shared_segments;
                scan_file.cache = Some(shared_scan_cache(&scan_caches, &file.object_meta));
                let mut builder = V2ScanBuilder::new(vxf.session().clone(), scan_file)
                    .with_projection(scan_projection)
                    .with_some_filter(native_filter)
                    // Dynamic filters are pushed down inexactly: the TopK or join that produces
                    // one applies it again, so the scan may stop evaluating one that rejects
                    // almost nothing.
                    .with_skip_unselective_dynamic(true);
                if let Some(bytes) = byte_range {
                    // Every partition maps the same byte boundary to the same row boundary.
                    let rows = partition_row_range(bytes, file.object_meta.size, vxf.row_count());
                    if rows.is_empty() {
                        return Ok(stream::empty().boxed());
                    }
                    builder = builder.with_row_range(rows);
                }
                if let Some(selection) = file
                    .extensions
                    .get::<VortexAccessPlan>()
                    .and_then(VortexAccessPlan::selection)
                {
                    builder = builder.with_selection(selection.clone());
                }
                let handle = vxf.session().handle();
                // Lowering and planning a wide file is real CPU: it runs where compute runs.
                let scan = handle
                    .spawn_cpu(move || builder.prepare())
                    .await
                    .map_err(|e| exec_datafusion_err!("Failed to plan Vortex scan: {e}"))?;
                let driver = match scan_concurrency {
                    Some(concurrency) => ScanDriver::new(handle, concurrency, has_output_ordering),
                    None => ScanDriver::with_budget(handle, chunk_budget, has_output_ordering),
                };
                Ok(driver.run_prepared(scan, map_batch))
            } else {
                // Share V1 layout readers across partitions of the same file generation.
                let layout_reader =
                    shared_layout_reader(&layout_readers, &file.object_meta, &pruning_vxf)?;

                let mut scan_builder = ScanBuilder::new(vxf.session().clone(), layout_reader)
                    .with_projection(scan_projection)
                    .with_some_filter(native_filter);
                if let Some(vortex_plan) = file.extensions.get::<VortexAccessPlan>() {
                    scan_builder = vortex_plan.apply_to_builder(scan_builder);
                }
                // Residual filters need the full scan output before DataFusion applies the limit.
                if let Some(limit) = limit
                    && residual_filter.is_none()
                {
                    scan_builder = scan_builder.with_limit(limit);
                } else if has_indexed && byte_range.is_none() {
                    // When scanning a full indexed file without a row limit, avoid fragmenting
                    // splits on the unprojected indexed column's data chunks so companion columns
                    // coalesce cleanly into single object-store reads.
                    scan_builder = scan_builder
                        .with_split_by(SplitBy::RowCount(2_097_152))
                        .with_concurrency(scan_concurrency.filter(|&c| c > 0).unwrap_or(32));
                }
                // In V1, 0 means use the default concurrency rather than clamping to 1; V2 also accepts zero.
                if let Some(concurrency) = scan_concurrency.filter(|&concurrency| concurrency > 0) {
                    scan_builder = scan_builder.with_concurrency(concurrency);
                }
                if let Some(bytes) = byte_range
                    && (bytes.start != 0 || bytes.end != file.object_meta.size)
                {
                    let splits = natural_splits_for_file(
                        natural_splits.as_ref(),
                        &file.object_meta,
                        &scan_builder,
                    )?;
                    let Some(rows) = split_aligned_row_range(bytes, splits.as_ref()) else {
                        return Ok(stream::empty().boxed());
                    };
                    scan_builder = scan_builder
                        .with_row_range(rows)
                        .with_natural_splits(Arc::clone(&splits.row_boundaries));
                }
                scan_builder
                    .with_scan_metrics(scan_metrics)
                    .with_ordered(has_output_ordering)
                    .map(map_batch)
                    .into_stream()
                    .map(StreamExt::boxed)
            }
            .map_err(|e| exec_datafusion_err!("Failed to create Vortex stream: {e}"))?
            .map_err(move |e: VortexError| {
                DataFusionError::External(Box::new(e.with_context(format!(
                    "Failed to read Vortex file: {}",
                    file.object_meta.location
                ))))
            })
            .map(move |batch| -> DFResult<Option<RecordBatch>> {
                let mut batch = batch?;
                if let Some(residual) = &residual_filter {
                    batch = batch_filter(&batch, residual).map_err(|e| {
                        exec_datafusion_err!(
                            "Failed to evaluate residual filter {residual} in {residual_path}: {e}"
                        )
                    })?;
                    // Do not evaluate the projection on batches the residual filter emptied.
                    if batch.num_rows() == 0 {
                        return Ok(None);
                    }
                }
                let batch = projector.project_batch(&batch)?;

                let (_, columns, row_count) = batch.into_parts();
                Ok(Some(RecordBatch::try_new_with_options(
                    Arc::clone(&output_schema),
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(row_count)),
                )?))
            })
            .filter_map(|batch| ready(batch.transpose()))
            .boxed();

            let stream = if let Some((limit, schema)) = native_limit {
                LimitStream::new(
                    Box::pin(RecordBatchStreamAdapter::new(schema, stream)),
                    0,
                    Some(
                        usize::try_from(limit)
                            .map_err(|e| exec_datafusion_err!("Invalid scan limit: {e}"))?,
                    ),
                    BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
                )
                .boxed()
            } else {
                stream
            };

            if let Some(file_pruner) = file_pruner
                && file_pruner.is_watching()
            {
                Ok(PrunableStream::new(file_pruner, stream).boxed())
            } else {
                Ok(stream)
            }
        }
        .in_current_span()
        .boxed())
    }
}

impl VortexOpener {
    /// Opens `file` reusing the metadata cache and shared `SegmentSource` for this scan.
    pub(crate) async fn open_vortex_file(&self, file: &PartitionedFile) -> DFResult<VortexFile> {
        let labels = vec![
            Label::new(PATH_LABEL, file.path().to_string()),
            Label::new(PARTITION_LABEL, self.partition.to_string()),
        ];
        let reader = self
            .vortex_reader_factory
            .create_reader(file, &self.session)?;
        let reader = InstrumentedReadAt::new_with_labels(
            reader,
            self.metrics_registry.as_ref(),
            labels.clone(),
        );

        let mut open_opts = self
            .session
            .open_options()
            .with_file_size(file.object_meta.size)
            .with_metrics_registry(Arc::clone(&self.metrics_registry))
            .with_labels(labels);

        let cached_footer = self
            .file_metadata_cache
            .as_ref()
            .and_then(|cache| cache.get(file.path()))
            .filter(|entry| is_cached_metadata_valid(entry, &file.object_meta))
            .and_then(|entry| {
                entry
                    .file_metadata
                    .as_any()
                    .downcast_ref::<CachedVortexMetadata>()
                    .filter(|vortex_metadata| vortex_metadata.matches_scope(&self.cache_scope))
                    .map(|vortex_metadata| vortex_metadata.footer().clone())
            });
        let footer_cache_hit = cached_footer.is_some();
        if let Some(footer) = cached_footer {
            open_opts = open_opts.with_footer(footer);
        }

        let vxf = open_opts
            .open_read(reader)
            .await
            .map_err(|e| exec_datafusion_err!("Failed to open Vortex file {e}"))?;

        if !footer_cache_hit && let Some(cache) = &self.file_metadata_cache {
            cache.put(
                file.path(),
                CachedFileMetadataEntry::new(
                    file.object_meta.clone(),
                    Arc::new(CachedVortexMetadata::new(&vxf, self.cache_scope.clone())),
                ),
            );
        }

        let segment_source = shared_segment_source(
            &self.segment_sources,
            &file.object_meta,
            vxf.segment_source(),
        );
        Ok(vxf.with_segment_source(segment_source))
    }

    /// Returns the cached physical Arrow schema for `file`, computing and caching it on first use.
    pub(crate) fn file_physical_schema(
        &self,
        file: &PartitionedFile,
        vxf: &VortexFile,
    ) -> DFResult<SchemaRef> {
        if let Some(entry) = self.file_schemas.get(&file.object_meta.location)
            && entry.value().0.matches_meta(&file.object_meta)
        {
            return Ok(Arc::clone(&entry.value().1));
        }

        let unified_file_schema = self.table_schema.file_schema();
        let schema = Arc::new(
            calculate_physical_schema(vxf.dtype(), unified_file_schema, &self.session.arrow())
                .map_err(|e| {
                    exec_datafusion_err!(
                        "Failed to compute the physical schema of {}: {e}",
                        file.path()
                    )
                })?,
        );
        self.file_schemas.insert(
            file.object_meta.location.clone(),
            (
                ObjectGeneration::from_meta(&file.object_meta),
                Arc::clone(&schema),
            ),
        );
        Ok(schema)
    }

    /// Resolves file-level `(row_count, ColumnStatistics)` for projected output column `col_idx`
    /// of `file`, evaluating the adapted projection expression through [`VortexFile::expression_stats`].
    ///
    /// For partial byte-range splits, whole-file `[min, max]` bounds are returned as sound
    /// `Precision::Inexact` superset bounds (or `Exact` all-null when the whole file is all-null).
    pub(crate) async fn projected_column_stats(
        &self,
        file: &PartitionedFile,
        col_idx: usize,
    ) -> DFResult<Option<(u64, ColumnStatistics)>> {
        if self.limit.is_some() || !self.table_schema.table_partition_cols().is_empty() {
            return Ok(None);
        }
        let Some(proj_expr) = self.projection.as_ref().get(col_idx) else {
            return Ok(None);
        };
        if !self.projection_pushdown && proj_expr.expr.downcast_ref::<df_expr::Column>().is_none() {
            return Ok(None);
        }

        let vxf = self.open_vortex_file(file).await?;
        let row_count = vxf.row_count();
        if row_count == 0 {
            return Ok(Some((
                0,
                ColumnStatistics {
                    null_count: DFPrecision::Exact(0),
                    ..ColumnStatistics::new_unknown()
                },
            )));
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
                    return Ok(Some((
                        0,
                        ColumnStatistics {
                            null_count: DFPrecision::Exact(0),
                            ..ColumnStatistics::new_unknown()
                        },
                    )));
                }
                rows
            }
            None => 0..row_count,
        };
        let is_partial = row_range != (0..row_count);

        let unified_file_schema = Arc::clone(self.table_schema.file_schema());
        let this_file_schema = self.file_physical_schema(file, &vxf)?;

        let expr_adapter = self
            .expr_adapter_factory
            .create(unified_file_schema, Arc::clone(&this_file_schema))?;
        let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
        let adapted = simplifier.simplify(expr_adapter.rewrite(Arc::clone(&proj_expr.expr))?)?;
        let target_arrow_type = adapted.data_type(&this_file_schema)?;
        let Ok(Some(vortex_expr)) = self
            .expression_converter
            .try_convert(&adapted, &this_file_schema)
        else {
            return Ok(None);
        };

        let Ok(bound_expr) = vortex_expr.bind(vxf.dtype()) else {
            return Ok(None);
        };
        let Some(aggregates) = vxf.expression_stats(&bound_expr).await.ok().flatten() else {
            return Ok(None);
        };

        let col_stats = aggregate_stats_to_df(&aggregates, bound_expr.dtype(), &target_arrow_type);
        if is_partial {
            let split_rows = row_range.end - row_range.start;
            let all_null = col_stats.null_count
                == DFPrecision::Exact(usize::try_from(row_count).unwrap_or(usize::MAX));
            if all_null {
                return Ok(Some((
                    split_rows,
                    ColumnStatistics {
                        null_count: DFPrecision::Exact(
                            usize::try_from(split_rows).unwrap_or(usize::MAX),
                        ),
                        ..ColumnStatistics::new_unknown()
                    },
                )));
            }
            return Ok(Some((
                split_rows,
                ColumnStatistics {
                    null_count: DFPrecision::Absent,
                    max_value: col_stats.max_value.to_inexact(),
                    min_value: col_stats.min_value.to_inexact(),
                    sum_value: DFPrecision::Absent,
                    distinct_count: DFPrecision::Absent,
                    byte_size: DFPrecision::Absent,
                },
            )));
        }
        Ok(Some((row_count, col_stats)))
    }

    /// Opens a [`PartitionedFile`] and streams raw Vortex chunks when the V2 scan can evaluate all
    /// filters and projections natively, falling back to Arrow [`RecordBatch`]es otherwise.
    pub(crate) fn open_vortex_chunks(
        &self,
        file: PartitionedFile,
    ) -> DFResult<BoxFuture<'static, DFResult<VortexChunkStream>>> {
        if !self.scan_v2 || self.limit.is_some() {
            let fut = FileOpener::open(self, file)?;
            return Ok(async move {
                let s = fut.await?;
                Ok(s.map_ok(ScanChunk::Arrow).boxed())
            }
            .boxed());
        }

        let output_schema = Arc::new(
            self.projection
                .project_schema(self.table_schema.table_schema())?,
        );
        let session = self.session.clone();
        let cache_scope = self.cache_scope.clone();
        let metrics_registry = Arc::clone(&self.metrics_registry);
        let labels = vec![
            Label::new(PATH_LABEL, file.path().to_string()),
            Label::new(PARTITION_LABEL, self.partition.to_string()),
        ];

        let mut projection = self.projection.clone();
        let (mut filter, dynamic_filters) = self.split_dynamic_filters();
        let reader = self.vortex_reader_factory.create_reader(&file, &session)?;
        let reader =
            InstrumentedReadAt::new_with_labels(reader, metrics_registry.as_ref(), labels.clone());

        let mut file_pruning_predicate = self.file_pruning_predicate.clone();
        let expr_adapter_factory = Arc::clone(&self.expr_adapter_factory);
        let file_metadata_cache = self.file_metadata_cache.clone();

        let unified_file_schema = Arc::clone(self.table_schema.file_schema());
        let layout_readers = Arc::clone(&self.layout_readers);
        let segment_sources = Arc::clone(&self.segment_sources);
        let scan_caches = Arc::clone(&self.scan_caches);
        let file_schemas = Arc::clone(&self.file_schemas);
        let has_output_ordering = self.has_output_ordering;
        let scan_concurrency = self.scan_concurrency;
        let chunk_budget = self.chunk_budget.clone();
        let file_pruning_cache = self
            .table_schema
            .table_partition_cols()
            .is_empty()
            .then(|| Arc::clone(&self.file_pruning_cache));

        let expr_converter = Arc::clone(&self.expression_converter);
        let projection_pushdown = self.projection_pushdown;

        let predicate_creation_errors = MetricBuilder::new(&self.df_metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("num_predicate_creation_errors");

        #[expect(clippy::disallowed_types)]
        let literal_value_cols = self
            .table_schema
            .table_partition_cols()
            .iter()
            .map(|f| f.name())
            .cloned()
            .zip(file.partition_values.clone())
            .collect::<std::collections::HashMap<String, ScalarValue>>();

        if !literal_value_cols.is_empty() {
            projection = projection.try_map_exprs(|expr| {
                replace_columns_with_literals(Arc::clone(&expr), &literal_value_cols)
            })?;
            filter = filter
                .map(|p| replace_columns_with_literals(p, &literal_value_cols))
                .transpose()?;
            file_pruning_predicate = file_pruning_predicate
                .map(|p| replace_columns_with_literals(p, &literal_value_cols))
                .transpose()?;
        }

        let fallback_opener = self.clone();
        let fallback_file = file.clone();

        Ok(async move {
            let mut file_pruner = file_pruning_predicate.and_then(|predicate| {
                FilePruner::try_new(
                    predicate,
                    &unified_file_schema,
                    &file,
                    predicate_creation_errors,
                    file_pruning_cache,
                )
            });

            if let Some(file_pruner) = file_pruner.as_mut()
                && file_pruner.should_prune_initial().await?
            {
                return Ok(stream::empty().boxed());
            }

            let mut open_opts = session
                .open_options()
                .with_file_size(file.object_meta.size)
                .with_metrics_registry(Arc::clone(&metrics_registry))
                .with_labels(labels);

            let cached_footer = file_metadata_cache
                .as_ref()
                .and_then(|cache| cache.get(file.path()))
                .filter(|entry| is_cached_metadata_valid(entry, &file.object_meta))
                .and_then(|entry| {
                    entry
                        .file_metadata
                        .as_any()
                        .downcast_ref::<CachedVortexMetadata>()
                        .filter(|vortex_metadata| vortex_metadata.matches_scope(&cache_scope))
                        .map(|vortex_metadata| vortex_metadata.footer().clone())
                });
            let footer_cache_hit = cached_footer.is_some();

            if let Some(footer) = cached_footer {
                open_opts = open_opts.with_footer(footer);
            }

            let vxf = open_opts
                .open_read(reader)
                .await
                .map_err(|e| exec_datafusion_err!("Failed to open Vortex file {e}"))?;

            if !footer_cache_hit && let Some(cache) = &file_metadata_cache {
                cache.put(
                    file.path(),
                    CachedFileMetadataEntry::new(
                        file.object_meta.clone(),
                        Arc::new(CachedVortexMetadata::new(&vxf, cache_scope.clone())),
                    ),
                );
            }

            if vxf.row_count() == 0 {
                return Ok(stream::empty().boxed());
            }

            let this_file_schema = if let Some(entry) = file_schemas.get(&file.object_meta.location)
                && entry.value().0.matches_meta(&file.object_meta)
            {
                Arc::clone(&entry.value().1)
            } else {
                let schema = Arc::new(
                    calculate_physical_schema(vxf.dtype(), &unified_file_schema, &session.arrow())
                        .map_err(|e| {
                            exec_datafusion_err!(
                                "Failed to compute the physical schema of {}: {e}",
                                file.path()
                            )
                        })?,
                );
                file_schemas.insert(
                    file.object_meta.location.clone(),
                    (
                        ObjectGeneration::from_meta(&file.object_meta),
                        Arc::clone(&schema),
                    ),
                );
                schema
            };

            let expr_adapter = expr_adapter_factory.create(
                Arc::clone(&unified_file_schema),
                Arc::clone(&this_file_schema),
            )?;
            let simplifier = PhysicalExprSimplifier::new(&this_file_schema);

            let filter = filter
                .map(|filter| simplifier.simplify(expr_adapter.rewrite(filter)?))
                .transpose()
                .map_err(|e| {
                    exec_datafusion_err!("Failed to adapt filter in {}: {e}", file.path())
                })?;
            let projection =
                projection.try_map_exprs(|p| simplifier.simplify(expr_adapter.rewrite(p)?))?;

            let mut native_filters = Vec::new();
            let mut residual_filters = Vec::new();
            if let Some(filter) = &filter {
                if filter.data_type(&this_file_schema)? != DataType::Boolean {
                    return Err(exec_datafusion_err!(
                        "Filter must be Boolean in {}: {filter}",
                        file.path()
                    ));
                }
                for expr in split_conjunction(filter) {
                    let converted = expr_converter
                        .try_convert(expr, &this_file_schema)
                        .map_err(|e| {
                            exec_datafusion_err!(
                                "Failed to convert filter {expr} in {}: {e}",
                                file.path()
                            )
                        })?;
                    match converted {
                        Some(expr) => native_filters.push(expr),
                        None => residual_filters.push(Arc::clone(expr)),
                    }
                }
            }
            if !residual_filters.is_empty() || !projection_pushdown {
                let s = FileOpener::open(&fallback_opener, fallback_file)?.await?;
                return Ok(s.map_ok(ScanChunk::Arrow).boxed());
            }

            let exact_filters = native_filters.clone();
            native_filters.extend(
                dynamic_filters
                    .iter()
                    .filter(|(columns, _)| {
                        columns.iter().all(|column| {
                            this_file_schema.field_with_name(column).is_ok()
                                && !literal_value_cols.contains_key(column)
                        })
                    })
                    .map(|(_, expression)| expression.clone()),
            );
            let shared_segments =
                shared_segment_source(&segment_sources, &file.object_meta, vxf.segment_source());
            let pruning_vxf = vxf
                .clone()
                .with_segment_source(Arc::clone(&shared_segments));
            let native_filters =
                simplify_tautological_conjuncts(&pruning_vxf, native_filters).await;
            let native_filter = and_collect(native_filters)
                .map(|filter| filter.bind(vxf.dtype())?.optimize_recursive())
                .transpose()
                .map_err(|e| {
                    exec_datafusion_err!("Couldn't bind Vortex scan filter in {}: {e}", file.path())
                })?;

            let ProcessedProjection {
                scan_projection,
                scan_reference_schema,
                leftover_projection,
            } = expr_converter.split_projection(
                projection,
                &this_file_schema,
                output_schema.as_ref(),
            )?;

            let scan_projection =
                fold_filter_equalities(scan_projection, &exact_filters, vxf.dtype())
                    .bind(vxf.dtype())
                    .and_then(|projection| projection.optimize_recursive())
                    .map_err(|_e| {
                        exec_datafusion_err!(
                            "Couldn't get the dtype for the underlying Vortex scan"
                        )
                    })?;
            let scan_dtype = scan_projection.dtype().clone();
            let stream_schema =
                calculate_physical_schema(&scan_dtype, &scan_reference_schema, &session.arrow())?;
            let leftover_projection = leftover_projection
                .try_map_exprs(|expr| reassign_expr_columns(expr, &stream_schema))?;

            // Only stay on the raw Vortex path when leftover_projection is a pure column remap
            // (no residual expressions) and no dynamic file pruner is watching.
            let column_indices: Option<Vec<usize>> = leftover_projection
                .iter()
                .map(|p| {
                    p.expr
                        .downcast_ref::<df_expr::Column>()
                        .map(df_expr::Column::index)
                })
                .collect();
            let Some(column_indices) = column_indices.filter(|_| {
                file_pruner
                    .as_ref()
                    .is_none_or(|pruner| !pruner.is_watching())
            }) else {
                let s = FileOpener::open(&fallback_opener, fallback_file)?.await?;
                return Ok(s.map_ok(ScanChunk::Arrow).boxed());
            };
            let column_indices: Arc<[usize]> = Arc::from(column_indices);

            let byte_range = file
                .range
                .as_ref()
                .map(|range| -> DFResult<Range<u64>> {
                    Ok(Range {
                        start: u64::try_from(range.start).map_err(|_| {
                            exec_datafusion_err!("Vortex file range start is negative")
                        })?,
                        end: u64::try_from(range.end).map_err(|_| {
                            exec_datafusion_err!("Vortex file range end is negative")
                        })?,
                    })
                })
                .transpose()?;

            if let Some(filter) = &native_filter
                && pruning_vxf
                    .can_prune_bound_async(filter)
                    .await
                    .unwrap_or(false)
            {
                return Ok(stream::empty().boxed());
            }

            if layout_contains_indexed(vxf.footer().layout()) {
                let layout_reader =
                    shared_layout_reader(&layout_readers, &file.object_meta, &pruning_vxf)?;
                let mut scan_builder = ScanBuilder::new(vxf.session().clone(), layout_reader)
                    .with_projection(scan_projection)
                    .with_some_filter(native_filter);
                if let Some(vortex_plan) = file.extensions.get::<VortexAccessPlan>() {
                    scan_builder = vortex_plan.apply_to_builder(scan_builder);
                }
                scan_builder = scan_builder
                    .with_split_by(SplitBy::RowCount(2_097_152))
                    .with_concurrency(scan_concurrency.filter(|&c| c > 0).unwrap_or(32));
                let raw_stream = scan_builder
                    .with_ordered(has_output_ordering)
                    .into_stream()
                    .map_err(|e| exec_datafusion_err!("Failed to create Vortex stream: {e}"))?
                    .map_err(move |e: VortexError| {
                        DataFusionError::External(Box::new(e.with_context(format!(
                            "Failed to read Vortex file: {}",
                            file.object_meta.location
                        ))))
                    })
                    .map_ok(move |chunk| ScanChunk::Vortex {
                        chunk,
                        column_indices: Arc::clone(&column_indices),
                    })
                    .boxed();
                return Ok(raw_stream);
            }

            let mut scan_file = vxf.scan_file();
            scan_file.segments = shared_segments;
            scan_file.cache = Some(shared_scan_cache(&scan_caches, &file.object_meta));
            let mut builder = V2ScanBuilder::new(vxf.session().clone(), scan_file)
                .with_projection(scan_projection)
                .with_some_filter(native_filter)
                .with_skip_unselective_dynamic(true);
            if let Some(bytes) = byte_range {
                let rows = partition_row_range(bytes, file.object_meta.size, vxf.row_count());
                if rows.is_empty() {
                    return Ok(stream::empty().boxed());
                }
                builder = builder.with_row_range(rows);
            }
            if let Some(selection) = file
                .extensions
                .get::<VortexAccessPlan>()
                .and_then(VortexAccessPlan::selection)
            {
                builder = builder.with_selection(selection.clone());
            }
            let handle = vxf.session().handle();
            let scan = handle
                .spawn_cpu(move || builder.prepare())
                .await
                .map_err(|e| exec_datafusion_err!("Failed to plan Vortex scan: {e}"))?;
            let driver = match scan_concurrency {
                Some(concurrency) => ScanDriver::new(handle, concurrency, has_output_ordering),
                None => ScanDriver::with_budget(handle, chunk_budget, has_output_ordering),
            };
            let raw_stream = driver
                .run_prepared(scan, Ok)
                .map_err(move |e: VortexError| {
                    DataFusionError::External(Box::new(e.with_context(format!(
                        "Failed to read Vortex file: {}",
                        file.object_meta.location
                    ))))
                })
                .map_ok(move |chunk| ScanChunk::Vortex {
                    chunk,
                    column_indices: Arc::clone(&column_indices),
                })
                .boxed();
            Ok(raw_stream)
        }
        .in_current_span()
        .boxed())
    }

    /// Evaluates the exact filtered row count of `file` using whole-file pruning and
    /// [`LayoutReader::exact_row_count`] when available, avoiding any data column reads.
    pub(crate) async fn exact_filtered_row_count(
        &self,
        file: &PartitionedFile,
    ) -> DFResult<Option<u64>> {
        if file.range.is_some()
            || self.limit.is_some()
            || !self.table_schema.table_partition_cols().is_empty()
            || file.extensions.get::<VortexAccessPlan>().is_some()
        {
            return Ok(None);
        }
        let vxf = self.open_vortex_file(file).await?;
        if vxf.row_count() == 0 {
            return Ok(Some(0));
        }
        let this_file_schema = self.file_physical_schema(file, &vxf)?;
        let expr_adapter = self.expr_adapter_factory.create(
            Arc::clone(self.table_schema.file_schema()),
            Arc::clone(&this_file_schema),
        )?;
        let simplifier = PhysicalExprSimplifier::new(&this_file_schema);
        let (filter, dynamic_filters) = self.split_dynamic_filters();
        if !dynamic_filters.is_empty() {
            return Ok(None);
        }
        let filter = filter
            .map(|f| simplifier.simplify(expr_adapter.rewrite(f)?))
            .transpose()?;
        let mut native_filters = Vec::new();
        if let Some(filter) = &filter {
            for expr in split_conjunction(filter) {
                match self.expression_converter.try_convert(expr, &this_file_schema)? {
                    Some(converted) => native_filters.push(converted),
                    None => return Ok(None),
                }
            }
        }
        let native_filters = simplify_tautological_conjuncts(&vxf, native_filters).await;
        let native_filter = and_collect(native_filters)
            .map(|f| f.bind(vxf.dtype())?.optimize_recursive())
            .transpose()
            .map_err(|e| exec_datafusion_err!("Failed to bind filter in {}: {e}", file.path()))?;
        let Some(filter) = native_filter else {
            return Ok(Some(vxf.row_count()));
        };
        if vxf.can_prune_bound_async(&filter).await.unwrap_or(false) {
            return Ok(Some(0));
        }
        if !layout_contains_indexed(vxf.footer().layout()) {
            return Ok(None);
        }
        let layout_reader = shared_layout_reader(&self.layout_readers, &file.object_meta, &vxf)?;
        match layout_reader.exact_row_count(&filter) {
            Ok(Some(fut)) => {
                let cnt = fut.await.map_err(|e| {
                    exec_datafusion_err!("Exact index count failed in {}: {e}", file.path())
                })?;
                Ok(Some(cnt))
            }
            _ => Ok(None),
        }
    }
}

/// Returns `true` if any layout node in `layout` is a `vortex.indexed` layout.
pub(crate) fn layout_contains_indexed(layout: &LayoutRef) -> bool {
    if layout.is::<Indexed>() {
        return true;
    }
    layout
        .children()
        .is_ok_and(|children| children.iter().any(layout_contains_indexed))
}

/// Flatten any nested `Boolean(And)` expressions into atomic conjuncts.
fn flatten_and_conjuncts(expr: Expression, out: &mut Vec<Expression>) {
    if expr.as_opt::<vortex::scalar_fn::builtin::boolean::Boolean>()
        == Some(&vortex::scalar_fn::builtin::operators::BooleanOperator::And)
    {
        for child in expr.children().iter() {
            flatten_and_conjuncts(child.clone(), out);
        }
    } else {
        out.push(expr);
    }
}

/// Negate an expression in a form that Vortex's file-level pruning predicate can directly evaluate.
fn negate_for_pruning(expr: &Expression) -> Expression {
    if let Some(opts) = expr.as_opt::<Compare>()
        && expr.children().len() == 2
    {
        let inv_op = opts.operator().inverse();
        let inv_opts = vortex::scalar_fn::builtin::compare::CompareOptions::new(
            inv_op,
            opts.compare_mode(),
        );
        return vortex::expr::ScalarFnExprExt::new_expr(
            &Compare,
            inv_opts,
            [expr.child(0).clone(), expr.child(1).clone()],
        );
    }
    not(expr.clone())
}

/// Drops non-nullable conjuncts that are provably tautologically TRUE across the entire file
/// (i.e., `NOT(conjunct)` is falsified by the file's whole-column statistics).
pub(crate) async fn simplify_tautological_conjuncts(
    vxf: &VortexFile,
    filters: Vec<Expression>,
) -> Vec<Expression> {
    let mut flat = Vec::with_capacity(filters.len());
    for f in filters {
        flatten_and_conjuncts(f, &mut flat);
    }
    let mut kept = Vec::with_capacity(flat.len());
    for expr in flat {
        let is_tautology = match expr.clone().bind(vxf.dtype()) {
            Ok(bound) if !bound.dtype().is_nullable() => {
                match negate_for_pruning(&expr)
                    .bind(vxf.dtype())
                    .and_then(|e| e.optimize_recursive())
                {
                    Ok(negated) => vxf.can_prune_bound_async(&negated).await.unwrap_or(false),
                    Err(_) => false,
                }
            }
            _ => false,
        };
        if !is_tautology {
            kept.push(expr);
        }
    }
    kept
}

/// A chunk yielded by [`VortexOpener::open_vortex_chunks`].
pub(crate) enum ScanChunk {
    /// A raw Vortex struct chunk (still keeping dictionary encodings un-expanded) alongside the
    /// index mapping from output schema columns to struct fields.
    Vortex {
        chunk: ArrayRef,
        column_indices: Arc<[usize]>,
    },
    /// Fallback materialized Arrow [`RecordBatch`] (used when residual filters, limits, V1 scans,
    /// or non-trivial leftover projections apply).
    Arrow(RecordBatch),
}

pub(crate) type VortexChunkStream = BoxStream<'static, DFResult<ScanChunk>>;

/// A file's natural split boundaries plus the precomputed byte each split is assigned to,
/// enabling [`split_aligned_row_range`] to translate a DataFusion byte range into row
/// boundaries with a binary search instead of re-projecting every split per partition.
///
/// The boundaries are computed for the fields referenced by the scan's projection and filter.
/// All partitions translate through the first opener's cached entry (the cache lives on the
/// source, so projection and filter are fixed for its lifetime), which keeps the byte ranges
/// tiling the file's rows exactly once.
#[derive(Debug)]
pub(crate) struct NaturalSplits {
    /// Sorted row boundaries of the natural splits; split `i` covers
    /// `row_boundaries[i]..row_boundaries[i + 1]`. Shared so partitions can hand the
    /// boundaries back to the scan via [`ScanBuilder::with_natural_splits`], skipping the
    /// per-partition layout walk in `prepare`.
    row_boundaries: Arc<[u64]>,
    /// For each split, the byte a DataFusion byte range must contain to own it (see
    /// [`split_assignment_byte`]); one entry per split, sorted because split midpoints
    /// increase monotonically under the row-to-byte projection.
    assignment_bytes: Box<[u64]>,
}

impl NaturalSplits {
    fn new(row_boundaries: Arc<[u64]>, total_size: u64) -> Self {
        let row_count = row_boundaries.last().copied().unwrap_or_default();
        let assignment_bytes = if row_count == 0 {
            Box::default()
        } else {
            row_boundaries
                .windows(2)
                .enumerate()
                .map(|(idx, boundaries)| {
                    split_assignment_byte(
                        idx,
                        &(boundaries[0]..boundaries[1]),
                        row_count,
                        total_size,
                    )
                })
                .collect()
        };

        debug_assert!(assignment_bytes.is_sorted());
        debug_assert_eq!(
            assignment_bytes.len() + usize::from(!row_boundaries.is_empty()),
            row_boundaries.len()
        );

        Self {
            row_boundaries,
            assignment_bytes,
        }
    }
}

/// Returns the live shared entry for `meta`'s identity (`size`, `last_modified`, `e_tag`,
/// `version`), or registers a fresh one.
///
/// Entries are held weakly so they expire once all streams referencing them are dropped, and are
/// replaced whenever any non-path `ObjectMeta` field changes (even when `e_tag` and `version` are
/// absent).
fn shared_weak_entry<T, W, E>(
    cache: &FileCache<W>,
    meta: &ObjectMeta,
    upgrade: impl Fn(&W) -> Option<T>,
    downgrade: impl Fn(&T) -> W,
    create: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if let Some(entry) = cache.get(&meta.location)
        && entry.value().0.matches_meta(meta)
        && let Some(shared) = upgrade(&entry.value().1)
    {
        return Ok(shared);
    }

    let generation = ObjectGeneration::from_meta(meta);
    match cache.entry(meta.location.clone()) {
        Entry::Occupied(mut entry) => {
            if entry.get().0 == generation
                && let Some(shared) = upgrade(&entry.get().1)
            {
                return Ok(shared);
            }
            let fresh = create()?;
            entry.insert((generation, downgrade(&fresh)));
            Ok(fresh)
        }
        Entry::Vacant(entry) => {
            let fresh = create()?;
            entry.insert((generation, downgrade(&fresh)));
            Ok(fresh)
        }
    }
}

/// Returns the live layout reader matching `meta`, or registers a new one.
fn shared_layout_reader(
    layout_readers: &FileCache<Weak<dyn LayoutReader>>,
    meta: &ObjectMeta,
    vxf: &VortexFile,
) -> DFResult<Arc<dyn LayoutReader>> {
    shared_weak_entry(layout_readers, meta, Weak::upgrade, Arc::downgrade, || {
        tracing::trace!("creating layout reader for {}", meta.location);
        vxf.layout_reader()
            .map_err(|e| DataFusionError::Execution(format!("Failed to create layout reader: {e}")))
    })
}

/// Returns the live scan cache matching `meta`, or registers a new one. Streams hold a strong
/// reference until they end, so the cache expires once no stream references it.
fn shared_scan_cache(scan_caches: &FileCache<WeakScanCache>, meta: &ObjectMeta) -> ScanCache {
    shared_weak_entry(
        scan_caches,
        meta,
        WeakScanCache::upgrade,
        ScanCache::downgrade,
        || Ok::<_, Infallible>(ScanCache::default()),
    )
    .unwrap_or_else(|e| match e {})
}

/// Returns the live segment source matching `meta`, or registers `fresh` as that source. Streams
/// hold a strong reference until they end, so the source expires once no stream references it.
fn shared_segment_source(
    segment_sources: &FileCache<Weak<dyn SegmentSource>>,
    meta: &ObjectMeta,
    fresh: Arc<dyn SegmentSource>,
) -> Arc<dyn SegmentSource> {
    shared_weak_entry(segment_sources, meta, Weak::upgrade, Arc::downgrade, || {
        Ok::<_, Infallible>(fresh)
    })
    .unwrap_or_else(|e| match e {})
}

/// Return the cached [`NaturalSplits`] for `meta`'s generation, computing and caching them on
/// first use.
fn natural_splits_for_file<A: 'static + Send>(
    natural_splits: &FileCache<Arc<NaturalSplits>>,
    meta: &ObjectMeta,
    scan_builder: &ScanBuilder<A>,
) -> DFResult<Arc<NaturalSplits>> {
    if let Some(entry) = natural_splits.get(&meta.location)
        && entry.value().0.matches_meta(meta)
    {
        return Ok(Arc::clone(&entry.value().1));
    }

    let generation = ObjectGeneration::from_meta(meta);
    // Compute while holding the entry so concurrent partitions opening the same file wait
    // for the winner instead of all walking the layout tree; the redundant walks contend on
    // the lazily-initialized layout children and dominate the cost of the computation itself.
    match natural_splits.entry(meta.location.clone()) {
        Entry::Occupied(mut entry) => {
            if entry.get().0 == generation {
                return Ok(Arc::clone(&entry.get().1));
            }
            let splits = compute_natural_splits(scan_builder, meta.size)?;
            entry.insert((generation, Arc::clone(&splits)));
            Ok(splits)
        }
        Entry::Vacant(entry) => {
            let splits = compute_natural_splits(scan_builder, meta.size)?;
            entry.insert((generation, Arc::clone(&splits)));
            Ok(splits)
        }
    }
}

/// Walk the layout tree to compute the file's full natural split boundaries for the fields
/// referenced by the scan's projection and filter.
fn compute_natural_splits<A: 'static + Send>(
    scan_builder: &ScanBuilder<A>,
    total_size: u64,
) -> DFResult<Arc<NaturalSplits>> {
    let row_boundaries = scan_builder
        .full_file_splits()
        .map_err(|e| exec_datafusion_err!("Failed to compute Vortex natural splits: {e}"))?;

    Ok(Arc::new(NaturalSplits::new(
        row_boundaries.into(),
        total_size,
    )))
}

/// Translate a DataFusion byte range to the contiguous natural split ranges it owns.
/// Most splits are assigned by midpoint, but the leading split stays with the range that owns
/// byte 0 so a tiny first byte range still claims the first rows.
fn split_aligned_row_range(
    byte_range: Range<u64>,
    natural_splits: &NaturalSplits,
) -> Option<Range<u64>> {
    if byte_range.start >= byte_range.end {
        return None;
    }

    let first_split = natural_splits
        .assignment_bytes
        .partition_point(|&assignment_byte| assignment_byte < byte_range.start);
    let after_last_split = natural_splits
        .assignment_bytes
        .partition_point(|&assignment_byte| assignment_byte < byte_range.end);
    if first_split == after_last_split {
        return None;
    }

    Some(
        natural_splits.row_boundaries[first_split]..natural_splits.row_boundaries[after_last_split],
    )
}

fn split_assignment_byte(
    idx: usize,
    split_range: &Range<u64>,
    row_count: u64,
    total_size: u64,
) -> u64 {
    if idx == 0 && split_range.start == 0 {
        // Byte 0 is the only stable representative for the leading split. A midpoint can fall
        // into the next DataFusion byte range and leave the first range with no rows to read.
        0
    } else {
        split_midpoint_to_byte(split_range, row_count, total_size)
    }
}

fn split_midpoint_to_byte(split_range: &Range<u64>, row_count: u64, total_size: u64) -> u64 {
    let midpoint_row = split_range.start + (split_range.end - split_range.start) / 2;
    let midpoint_byte = (u128::from(midpoint_row) * u128::from(total_size)) / u128::from(row_count);

    u64::try_from(midpoint_byte).vortex_expect("midpoint byte projection should fit into u64")
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use arrow_array::record_batch;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::Metadata;
    use arrow_schema::SchemaRef;
    use datafusion::arrow::array::DictionaryArray;
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::array::RecordBatch;
    use datafusion::arrow::array::StringArray;
    use datafusion::arrow::array::StructArray;
    use datafusion::arrow::compute::sort;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::arrow::datatypes::Schema;
    use datafusion::arrow::datatypes::UInt32Type;
    use datafusion::arrow::util::display::FormatOptions;
    use datafusion::arrow::util::pretty::pretty_format_batches_with_options;
    use datafusion::datasource::file_format::FileFormat;
    use datafusion::logical_expr::col;
    use datafusion::logical_expr::lit;
    use datafusion::physical_expr::planner::logical2physical;
    use datafusion::physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
    use datafusion::scalar::ScalarValue;
    use datafusion_common::Statistics;
    use datafusion_common::arrow::compute::concat_batches;
    use datafusion_common::assert_batches_eq;
    use datafusion_common::stats::Precision;
    use datafusion_datasource::file::FileSource;
    use datafusion_datasource::file_groups::FileGroup;
    use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
    use datafusion_datasource::source::DataSourceExec;
    use datafusion_execution::cache::default_cache::DefaultCache;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions as df_expr;
    use datafusion_physical_expr::projection::ProjectionExpr;
    use datafusion_physical_plan::collect;
    use futures::TryStreamExt;
    use insta::assert_snapshot;
    use itertools::Itertools;
    use object_store::ObjectStore;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use rstest::rstest;
    use vortex::VortexSessionDefault;
    use vortex::buffer::Buffer;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::dtype::StructFields;
    use vortex::expr::byte_length;
    use vortex::expr::eq;
    use vortex::expr::get_item;
    use vortex::expr::gt;
    use vortex::expr::lit as vx_lit;
    use vortex::expr::lower;
    use vortex::expr::pack;
    use vortex::expr::root;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::io::VortexWrite;
    use vortex::io::object_store::ObjectStoreWrite;
    use vortex::layout::scan::metrics::ScanMetrics;
    use vortex::metrics::DefaultMetricsRegistry;
    use vortex::metrics::MetricValue;
    use vortex::scan::selection::Selection;
    use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
    use vortex::session::VortexSession;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;

    use super::*;
    use crate::VortexAccessPlan;
    use crate::VortexSource;
    use crate::VortexTableOptions;
    use crate::common_tests::TestSessionContext;
    use crate::convert::exprs::DefaultExpressionConverter;
    use crate::persistent::reader::DefaultVortexReaderFactory;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::default);

    /// Test-only expr used to test error reporting.
    #[derive(Debug, Eq, Hash, PartialEq)]
    struct SnapshotErrorExpr;

    impl fmt::Display for SnapshotErrorExpr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "snapshot_error")
        }
    }

    impl PhysicalExpr for SnapshotErrorExpr {
        fn data_type(&self, _input_schema: &Schema) -> DFResult<DataType> {
            Ok(DataType::Boolean)
        }

        fn nullable(&self, _input_schema: &Schema) -> DFResult<bool> {
            Ok(false)
        }

        fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Display::fmt(self, f)
        }

        fn evaluate(&self, _batch: &RecordBatch) -> DFResult<datafusion_expr::ColumnarValue> {
            Err(DataFusionError::Internal(
                "intentional snapshot error".to_owned(),
            ))
        }

        fn children(&self) -> Vec<&PhysicalExprRef> {
            Vec::new()
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<PhysicalExprRef>,
        ) -> DFResult<PhysicalExprRef> {
            assert!(children.is_empty());
            Ok(self)
        }

        fn snapshot(&self) -> DFResult<Option<PhysicalExprRef>> {
            Err(DataFusionError::Internal(
                "intentional snapshot error".to_owned(),
            ))
        }
    }

    fn natural_splits(total_size: u64, split_ranges: &[Range<u64>]) -> NaturalSplits {
        let mut row_boundaries = Vec::with_capacity(split_ranges.len() + 1);
        if let Some(first) = split_ranges.first() {
            row_boundaries.push(first.start);
            row_boundaries.extend(split_ranges.iter().map(|range| range.end));
        }
        NaturalSplits::new(row_boundaries.into(), total_size)
    }

    #[rstest]
    #[case(0..3, 10, vec![0..2, 2..5, 5..10], Some(0..2))]
    #[case(3..7, 10, vec![0..2, 2..5, 5..10], Some(2..5))]
    #[case(1..8, 10, vec![0..1, 1..9, 9..10], Some(1..9))]
    #[case(1..4, 16, vec![0..1, 1..2, 2..3, 3..4], None)]
    #[case(0..1, 10, vec![0..2, 2..10], Some(0..2))]
    #[case(0..2, 2, vec![], None)]
    fn test_split_aligned_row_range(
        #[case] byte_range: Range<u64>,
        #[case] total_size: u64,
        #[case] split_ranges: Vec<Range<u64>>,
        #[case] expected: Option<Range<u64>>,
    ) {
        assert_eq!(
            split_aligned_row_range(byte_range, &natural_splits(total_size, &split_ranges)),
            expected
        );
    }

    #[test]
    fn test_split_aligned_ranges_cover_splits_exactly_once() {
        let split_ranges = vec![0..1, 1..4, 4..10, 10..13];
        let byte_ranges = [0..4, 4..8, 8..12, 12..16];
        let natural_splits = natural_splits(16, &split_ranges);

        let assigned = byte_ranges
            .into_iter()
            .filter_map(|byte_range| split_aligned_row_range(byte_range, &natural_splits))
            .collect::<Vec<_>>();

        assert_eq!(assigned, vec![0..4, 4..10, 10..13]);
        assert_eq!(
            assigned
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u64>(),
            13
        );

        let split_starts = split_ranges
            .iter()
            .map(|range| range.start)
            .collect::<Vec<_>>();
        let split_ends = split_ranges
            .iter()
            .map(|range| range.end)
            .collect::<Vec<_>>();

        for range in &assigned {
            assert!(split_starts.contains(&range.start));
            assert!(split_ends.contains(&range.end));
        }

        for (left, right) in assigned.iter().tuple_windows() {
            assert_eq!(left.end, right.start);
        }
    }

    #[rstest]
    #[case(vec![], 10)]
    #[case(vec![0], 10)]
    #[case(vec![], 0)]
    #[case(vec![0], 0)]
    fn test_natural_splits_empty_file(#[case] row_boundaries: Vec<u64>, #[case] total_size: u64) {
        let splits = NaturalSplits::new(row_boundaries.clone().into(), total_size);

        assert!(splits.assignment_bytes.is_empty());
        assert_eq!(splits.row_boundaries.as_ref(), row_boundaries.as_slice());
        assert_eq!(split_aligned_row_range(0..u64::MAX, &splits), None);
    }

    #[test]
    fn test_split_aligned_row_range_keeps_colliding_assignments_together() {
        let natural_splits = natural_splits(2, &[0..1, 1..2, 2..3, 3..4]);

        assert_eq!(natural_splits.assignment_bytes.as_ref(), [0, 0, 1, 1]);
        assert_eq!(split_aligned_row_range(0..1, &natural_splits), Some(0..2));
        assert_eq!(split_aligned_row_range(1..2, &natural_splits), Some(2..4));
    }

    /// Byte partitions read every row exactly once, independently of footer cache state.
    #[rstest]
    #[tokio::test]
    async fn test_repartitioned_rows_tile_the_file(
        #[values(false, true)] scan_v2: bool,
        #[values(false, true)] warm_cache: bool,
        #[values(3, 8)] partitions: usize,
    ) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "rows/file.vortex";
        let values: Vec<Option<i32>> = (0..30_000).map(Some).collect();
        let batch = record_batch!(("a", Int32, values)).unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;
        let file = PartitionedFile::new(file_path.to_string(), data_size);
        let table_schema = TableSchema::from(batch.schema());

        let cache: Arc<FileMetadataCache> = Arc::new(
            DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
        );
        let mut opener = make_opener(Arc::clone(&object_store), table_schema.clone(), None);
        opener.file_metadata_cache = Some(Arc::clone(&cache));
        opener.scan_v2 = scan_v2;
        opener.has_output_ordering = true;
        if warm_cache {
            opener
                .open(file.clone())?
                .await?
                .try_collect::<Vec<_>>()
                .await?;
        }

        let source =
            VortexSource::new(table_schema, SESSION.clone()).with_file_metadata_cache(cache);
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(source.clone()),
        )
        .with_file_group(FileGroup::new(vec![file]))
        .build();
        let partitioned = source
            .repartitioned(partitions, 0, None, &config)?
            .ok_or_else(|| anyhow::anyhow!("file was not repartitioned"))?;
        let files: Vec<_> = partitioned
            .file_groups
            .iter()
            .flat_map(FileGroup::iter)
            .collect();
        assert_eq!(files.len(), partitions);

        let mut data = Vec::new();
        for file in files {
            let batches = opener
                .open(file.clone())?
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            if scan_v2 {
                let bytes = file.range.as_ref().expect("partition has a byte range");
                let rows = partition_row_range(
                    u64::try_from(bytes.start)?..u64::try_from(bytes.end)?,
                    data_size,
                    batch.num_rows() as u64,
                );
                assert_eq!(
                    concat_batches(&batch.schema(), &batches)?,
                    batch.slice(
                        usize::try_from(rows.start)?,
                        usize::try_from(rows.end - rows.start)?,
                    ),
                );
            }
            data.extend(batches);
        }
        assert_eq!(concat_batches(&batch.schema(), &data)?, batch);
        if scan_v2 {
            assert!(opener.layout_readers.is_empty());
            assert!(opener.natural_splits.is_empty());
        }
        Ok(())
    }

    async fn write_arrow_to_vortex(
        object_store: Arc<dyn ObjectStore>,
        path: &str,
        rb: RecordBatch,
    ) -> anyhow::Result<u64> {
        let schema = rb.schema();
        let array = SESSION.arrow().from_arrow_record_batch(rb, &schema)?;
        let path = Path::parse(path)?;

        let mut write = ObjectStoreWrite::new(object_store, &path).await?;
        let summary = SESSION
            .write_options()
            .write(&mut write, array.to_array_stream())
            .await?;
        write.shutdown().await?;

        Ok(summary.size())
    }

    fn make_opener(
        object_store: Arc<dyn ObjectStore>,
        table_schema: TableSchema,
        filter: Option<PhysicalExprRef>,
    ) -> VortexOpener {
        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(object_store)),
            projection: ProjectionExprs::from_indices(&[0], table_schema.file_schema()),
            filter,
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema,
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        }
    }

    #[tokio::test]
    async fn test_scan_metrics_are_shared_across_file_opens() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let opener = make_opener(
            Arc::clone(&object_store),
            TableSchema::from(batch.schema()),
            None,
        );
        for (index, path) in ["metrics/first.vortex", "metrics/second.vortex"]
            .into_iter()
            .enumerate()
        {
            let size =
                write_arrow_to_vortex(Arc::clone(&object_store), path, batch.clone()).await?;
            let batches = opener
                .open(PartitionedFile::new(path, size))?
                .await?
                .try_collect::<Vec<_>>()
                .await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            let metrics = opener
                .metrics_registry
                .snapshot()
                .into_iter()
                .filter(|metric| metric.name().starts_with("scan."))
                .collect::<Vec<_>>();
            assert_eq!(metrics.len(), 5);
            let attempts = metrics
                .iter()
                .find(|metric| metric.name() == "scan.file_scans.attempted")
                .expect("file scan counter");
            match attempts.value() {
                MetricValue::Counter(counter) => assert_eq!(counter.value(), index as u64 + 1),
                _ => panic!("expected a scan counter"),
            }
        }
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_open(#[values(false, true)] scan_v2: bool) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "part=1/file.vortex";
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let file_schema = batch.schema();
        let mut file = PartitionedFile::new(file_path.to_string(), data_size);
        file.partition_values = vec![ScalarValue::Int32(Some(1))];

        let table_schema = TableSchema::builder(Arc::clone(&file_schema))
            .with_table_partition_cols(vec![Arc::new(Field::new("part", DataType::Int32, false))])
            .build();

        // filter matches partition value
        let filter = col("part").eq(lit(1));
        let filter = logical2physical(&filter, table_schema.table_schema());

        let mut opener = make_opener(
            Arc::clone(&object_store),
            table_schema.clone(),
            Some(filter),
        );
        opener.scan_v2 = scan_v2;
        let stream = opener.open(file.clone()).unwrap().await.unwrap();

        let data = stream.try_collect::<Vec<_>>().await?;
        let num_batches = data.len();
        let num_rows = data.iter().map(|rb| rb.num_rows()).sum::<usize>();

        assert_eq!((num_batches, num_rows), (1, 3));
        assert_eq!(concat_batches(&batch.schema(), &data)?, batch);

        // filter doesn't matches partition value
        let filter = col("part").eq(lit(2));
        let filter = logical2physical(&filter, table_schema.table_schema());

        let mut opener = make_opener(
            Arc::clone(&object_store),
            table_schema.clone(),
            Some(filter),
        );
        opener.scan_v2 = scan_v2;
        let stream = opener.open(file.clone()).unwrap().await.unwrap();

        let data = stream.try_collect::<Vec<_>>().await?;
        let num_batches = data.len();
        let num_rows = data.iter().map(|rb| rb.num_rows()).sum::<usize>();
        assert_eq!((num_batches, num_rows), (0, 0));

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_residual_filter_unprojected_column(
        #[values(false, true)] projection_pushdown: bool,
        #[values(false, true)] reordered_schema: bool,
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(
            ("a", Int32, vec![10, 20, 30, 40]),
            ("unused", Int32, vec![0, 0, 0, 0]),
            ("b", Int32, vec![Some(1), Some(2), None, Some(4)])
        )?;
        let size =
            write_arrow_to_vortex(Arc::clone(&store), "residual.vortex", batch.clone()).await?;
        let schema = Arc::new(batch.schema().project(if reordered_schema {
            &[2, 0, 1]
        } else {
            &[0, 1, 2]
        })?);
        let modulo: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("b", schema.index_of("b")?)),
            Operator::Modulo,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
        ));
        let filter = Arc::new(df_expr::BinaryExpr::new(
            modulo,
            Operator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0)))),
        ));
        let mut opener = make_opener(store, TableSchema::from(Arc::clone(&schema)), Some(filter));
        opener.projection = ProjectionExprs::from_indices(&[schema.index_of("a")?], &schema);
        opener.projection_pushdown = projection_pushdown;
        opener.scan_v2 = scan_v2;
        opener.limit = Some(1);
        let batches = opener
            .open(PartitionedFile::new("residual.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert_batches_eq!(
            ["+----+", "| a  |", "+----+", "| 20 |", "| 40 |", "+----+"],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_open_preserves_declared_schema_metadata() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "part=1/file.vortex";
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let file_schema = Arc::new(
            batch.schema().as_ref().clone().with_metadata(
                [("table".to_string(), "metadata".to_string())]
                    .into_iter()
                    .collect::<Metadata>(),
            ),
        );
        let table_schema = TableSchema::builder(file_schema)
            .with_table_partition_cols(vec![Arc::new(
                Field::new("part", DataType::Int32, false).with_metadata(
                    [("partition".to_string(), "metadata".to_string())]
                        .into_iter()
                        .collect::<Metadata>(),
                ),
            )])
            .build();
        let projection = ProjectionExprs::from_indices(&[0, 1], table_schema.table_schema());
        let expected_schema = Arc::new(projection.project_schema(table_schema.table_schema())?);

        assert_eq!(
            expected_schema.metadata().get("table"),
            Some(&"metadata".to_string())
        );
        assert_eq!(
            expected_schema.field(1).metadata().get("partition"),
            Some(&"metadata".to_string())
        );

        for projection_pushdown in [false, true] {
            let mut opener = make_opener(Arc::clone(&object_store), table_schema.clone(), None);
            opener.projection = projection.clone();
            opener.projection_pushdown = projection_pushdown;

            let mut file = PartitionedFile::new(file_path.to_string(), data_size);
            file.partition_values = vec![ScalarValue::Int32(Some(1))];
            let batches = opener.open(file)?.await?.try_collect::<Vec<_>>().await?;

            assert!(!batches.is_empty());
            let expected = RecordBatch::try_new(
                Arc::clone(&expected_schema),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3])),
                    Arc::new(Int32Array::from(vec![1, 1, 1])),
                ],
            )?;
            assert_eq!(concat_batches(&expected_schema, &batches)?, expected);
            for batch in batches {
                assert_eq!(batch.schema().as_ref(), expected_schema.as_ref());
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_open_all_valid_nullable_columns_with_nonnullable_table_schema()
    -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "nullable/file.vortex";
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)])),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3)]))],
        )?;
        let data_size = write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch).await?;

        let expected_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let table_schema = TableSchema::from(Arc::clone(&expected_schema));

        for projection_pushdown in [false, true] {
            let mut opener = make_opener(Arc::clone(&object_store), table_schema.clone(), None);
            opener.projection_pushdown = projection_pushdown;

            let file = PartitionedFile::new(file_path.to_string(), data_size);
            let batches = opener.open(file)?.await?.try_collect::<Vec<_>>().await?;

            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].schema().as_ref(), expected_schema.as_ref());
            let expected = RecordBatch::try_new(
                Arc::clone(&expected_schema),
                vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            )?;
            assert_eq!(concat_batches(&expected_schema, &batches)?, expected);
        }

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_file_pruning_creation_errors_are_reported(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "metrics/file.vortex";
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;
        let mut statistics = Statistics::new_unknown(batch.schema().as_ref());
        statistics.column_statistics[0].null_count = Precision::Exact(0);
        let file = PartitionedFile::new(file_path, data_size).with_statistics(Arc::new(statistics));

        let mut opener = make_opener(object_store, TableSchema::from(batch.schema()), None);
        opener.scan_v2 = scan_v2;
        opener.file_pruning_predicate = Some(Arc::new(SnapshotErrorExpr));
        let df_metrics = opener.df_metrics.clone();

        let batches = opener.open(file)?.await?.try_collect::<Vec<_>>().await?;

        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        assert_eq!(concat_batches(&batch.schema(), &batches)?, batch);
        assert_eq!(
            df_metrics
                .clone_inner()
                .sum_by_name("num_predicate_creation_errors")
                .map(|metric| metric.as_usize()),
            Some(1)
        );

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_open_applies_limit_after_filtering(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "filtered-limit/file.vortex";
        let batch = record_batch!((
            "a",
            Int32,
            vec![
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7)
            ]
        ))
        .unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;
        let file = PartitionedFile::new(file_path.to_string(), data_size);
        let table_schema = TableSchema::from(batch.schema());
        // `a > 3` excludes the first three rows, so a limit applied *before* filtering would take
        // rows [1, 2, 3] and filter them all out (yielding nothing), whereas a limit applied
        // *after* filtering yields the first three matching rows [4, 5, 6]. Asserting the values
        // (not just the count) detects a pre-filter regression; the extra matching row also
        // ensures the limit is actually enforced.
        let filter = logical2physical(&col("a").gt(lit(3_i32)), table_schema.table_schema());

        let mut opener = make_opener(object_store, table_schema, Some(filter));
        opener.limit = Some(3);
        opener.scan_v2 = scan_v2;

        let batches = opener.open(file)?.await?.try_collect::<Vec<_>>().await?;
        let values = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("projected column should be Int32")
                    .values()
                    .to_vec()
            })
            .collect::<Vec<i32>>();

        assert_eq!(values, [4, 5, 6]);

        Ok(())
    }

    #[tokio::test]
    async fn test_open_empty_file() -> anyhow::Result<()> {
        use futures::TryStreamExt;

        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let data_batch = record_batch!(("a", Int32, Vec::<i32>::new())).unwrap();
        let file_path = "part=1/empty.vortex";
        let file_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, data_batch.clone()).await?;

        let file_schema = data_batch.schema();
        // Parallel scans may attach a byte range even for empty files; the
        // opener must return early before attempting split-aligned translation.
        let file =
            PartitionedFile::new_with_range(file_path.to_string(), file_size, 0, file_size as i64);

        let table_schema = TableSchema::from(Arc::clone(&file_schema));

        let opener = make_opener(object_store, table_schema, None);
        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;

        assert_eq!(data.len(), 0);

        Ok(())
    }

    #[tokio::test]
    async fn test_open_populates_file_metadata_cache() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "cached/file.vortex";
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let file = PartitionedFile::new(file_path.to_string(), data_size);
        let table_schema = TableSchema::from(batch.schema());

        let cache: Arc<FileMetadataCache> = Arc::new(
            DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
        );
        let mut opener = make_opener(Arc::clone(&object_store), table_schema, None);
        opener.file_metadata_cache = Some(Arc::clone(&cache));

        // The first open misses the cache and must write the parsed footer back.
        let stream = opener.open(file.clone())?.await?;
        let first = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(concat_batches(&batch.schema(), &first)?, batch);

        let entry = cache
            .get(file.path())
            .ok_or_else(|| anyhow::anyhow!("footer was not cached after open"))?;
        assert!(is_cached_metadata_valid(&entry, &file.object_meta));
        assert!(
            entry
                .file_metadata
                .as_any()
                .downcast_ref::<CachedVortexMetadata>()
                .is_some()
        );

        // The second open hits the cache and still returns the same data.
        let stream = opener.open(file.clone())?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(data.iter().map(|rb| rb.num_rows()).sum::<usize>(), 3);
        assert_eq!(concat_batches(&batch.schema(), &data)?, batch);
        let second_entry = cache
            .get(file.path())
            .ok_or_else(|| anyhow::anyhow!("footer missing from cache after second open"))?;
        assert!(Arc::ptr_eq(
            &entry.file_metadata,
            &second_entry.file_metadata
        ));

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_open_files_different_table_schema() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let file1 = {
            let file1_path = "/path/file1.vortex";
            let batch1 = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)])).unwrap();
            let data_size1 =
                write_arrow_to_vortex(Arc::clone(&object_store), file1_path, batch1).await?;
            PartitionedFile::new(file1_path.to_string(), data_size1)
        };

        let file2 = {
            let file2_path = "/path/file2.vortex";
            let batch2 = record_batch!(("a", Int16, vec![Some(-1), Some(-2), Some(-3)])).unwrap();
            let data_size2 =
                write_arrow_to_vortex(Arc::clone(&object_store), file2_path, batch2).await?;
            PartitionedFile::new(file2_path.to_string(), data_size2)
        };

        // Table schema has can accommodate both files
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![Field::new(
            "a",
            DataType::Int32,
            true,
        )])));

        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        let make_opener = |filter| VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(Arc::clone(
                &object_store,
            ))),
            projection: ProjectionExprs::from_indices(&[0], table_schema.file_schema()),
            filter: Some(filter),
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema: table_schema.clone(),
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        };

        let filter = col("a").lt(lit(100_i32));
        let filter = logical2physical(&filter, table_schema.table_schema());

        let opener1 = make_opener(Arc::clone(&filter));
        let stream = opener1.open(file1)?.await?;

        let format_opts = FormatOptions::new().with_types_info(true);

        let data = stream.try_collect::<Vec<_>>().await?;
        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+
        | a     |
        | Int32 |
        +-------+
        | 1     |
        | 2     |
        | 3     |
        +-------+
        ");

        let opener2 = make_opener(Arc::clone(&filter));
        let stream = opener2.open(file2)?.await?;

        let data = stream.try_collect::<Vec<_>>().await?;
        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+
        | a     |
        | Int32 |
        +-------+
        | -1    |
        | -2    |
        | -3    |
        +-------+
        ");

        Ok(())
    }

    #[tokio::test]
    // This test verifies that files with different column order than the
    // table schema can be opened without errors. The fix ensures that the
    // schema mapper is only used for type casting, not for reordering,
    // since the vortex projection already handles reordering.
    async fn test_schema_different_column_order() -> anyhow::Result<()> {
        use datafusion::arrow::util::pretty::pretty_format_batches_with_options;

        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        // File has columns in order: c, b, a
        let batch = record_batch!(
            ("c", Int32, vec![Some(300), Some(301), Some(302)]),
            ("b", Int32, vec![Some(200), Some(201), Some(202)]),
            ("a", Int32, vec![Some(100), Some(101), Some(102)])
        )
        .unwrap();
        let data_size = write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch).await?;
        let file = PartitionedFile::new(file_path.to_string(), data_size);

        // Table schema has columns in different order: a, b, c
        let table_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
            Field::new("c", DataType::Int32, true),
        ]));

        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        let opener = VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(object_store)),
            projection: ProjectionExprs::from_indices(&[0, 1, 2], &table_schema),
            filter: None,
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema: TableSchema::from(Arc::clone(&table_schema)),
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        };

        let stream = opener.open(file)?.await?;

        let format_opts = FormatOptions::new().with_types_info(true);
        let data = stream.try_collect::<Vec<_>>().await?;

        // Verify the output has columns in table schema order (a, b, c)
        // not file order (c, b, a)
        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+-------+-------+
        | a     | b     | c     |
        | Int32 | Int32 | Int32 |
        +-------+-------+-------+
        | 100   | 200   | 300   |
        | 101   | 201   | 301   |
        | 102   | 202   | 302   |
        +-------+-------+-------+
        ");

        Ok(())
    }

    #[tokio::test]
    // This test verifies that expression rewriting doesn't fail when there is
    // a nested schema mismatch between the physical file schema and logical
    // table schema.
    async fn test_adapter_logical_physical_struct_mismatch() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";
        let file_struct_fields = Fields::from(vec![
            Field::new("field1", DataType::Utf8, true),
            Field::new("field2", DataType::Utf8, true),
        ]);
        let struct_array = StructArray::new(
            file_struct_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec!["value1", "value2", "value3"])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "my_struct",
                DataType::Struct(file_struct_fields),
                true,
            )])),
            vec![Arc::new(struct_array)],
        )?;
        let data_size = write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch).await?;

        // Table schema has an extra utf8 field.
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![Field::new(
            "my_struct",
            DataType::Struct(Fields::from(vec![
                Field::new(
                    "field1",
                    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                    true,
                ),
                Field::new(
                    "field2",
                    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                    true,
                ),
                Field::new("field3", DataType::Utf8, true),
            ])),
            true,
        )])));

        let opener = make_opener(
            Arc::clone(&object_store),
            table_schema.clone(),
            // expression references my_struct column which has different fields in each
            // field.
            Some(logical2physical(
                &col("my_struct").is_not_null(),
                table_schema.table_schema(),
            )),
        );

        // The opener should be able to open the file with a filter on the
        // struct column.
        let data = opener
            .open(PartitionedFile::new(file_path.to_string(), data_size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;

        assert_eq!(data.len(), 1);
        assert_eq!(data[0].num_rows(), 3);
        assert_eq!(
            data[0].schema().as_ref(),
            table_schema.table_schema().as_ref()
        );
        let fields = match table_schema.table_schema().field(0).data_type() {
            DataType::Struct(fields) => fields.clone(),
            _ => unreachable!(),
        };
        let expected_struct = StructArray::new(
            fields,
            vec![
                Arc::new(DictionaryArray::<UInt32Type>::from_iter([
                    "value1", "value2", "value3",
                ])),
                Arc::new(DictionaryArray::<UInt32Type>::from_iter(["a", "b", "c"])),
                Arc::new(StringArray::from(vec![None::<&str>; 3])),
            ],
            None,
        );
        let expected = RecordBatch::try_new(
            Arc::clone(table_schema.table_schema()),
            vec![Arc::new(expected_struct)],
        )?;
        assert_eq!(concat_batches(&expected.schema(), &data)?, expected);

        Ok(())
    }

    #[tokio::test]
    // Minimal reproducing test for the schema projection bug.
    // Before the fix, this would fail with a cast error when the file schema
    // and table schema have different field orders and we project a subset of columns.
    async fn test_projection_bug_minimal_repro() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        // File has columns in order: a, b, c with simple types
        let batch = record_batch!(
            ("a", Int32, vec![Some(1)]),
            ("b", Utf8, vec![Some("test")]),
            ("c", Int32, vec![Some(2)])
        )
        .unwrap();
        let data_size = write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch).await?;

        // Table schema has columns in DIFFERENT order: c, a, b
        // and different types that require casting (Utf8 -> Dictionary)
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![
            Field::new("c", DataType::Int32, true),
            Field::new("a", DataType::Int32, true),
            Field::new(
                "b",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                true,
            ),
        ])));

        // Project columns [0, 2] from table schema, which should give us: c, b
        // Before the fix, the schema adapter would get confused about which fields
        // to select from the file, causing incorrect type mappings.
        let projection = vec![0, 2];

        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        let opener = VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(Arc::clone(
                &object_store,
            ))),
            projection: ProjectionExprs::from_indices(
                projection.as_ref(),
                table_schema.file_schema(),
            ),
            filter: None,
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema: table_schema.clone(),
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        };

        // This should succeed and return the correctly projected and cast data
        let data = opener
            .open(PartitionedFile::new(file_path.to_string(), data_size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;

        // Verify the columns are in the right order and have the right values
        use datafusion::arrow::util::pretty::pretty_format_batches_with_options;
        let format_opts = FormatOptions::new().with_types_info(true);
        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+--------------------------+
        | c     | b                        |
        | Int32 | Dictionary(UInt32, Utf8) |
        +-------+--------------------------+
        | 2     | test                     |
        +-------+--------------------------+
        ");

        Ok(())
    }

    fn make_test_batch_with_10_rows() -> RecordBatch {
        record_batch!(
            ("a", Int32, (0..=9).map(Some).collect::<Vec<_>>()),
            (
                "b",
                Utf8,
                (0..=9).map(|i| Some(format!("r{}", i))).collect::<Vec<_>>()
            )
        )
        .unwrap()
    }

    fn make_test_opener(
        object_store: Arc<dyn ObjectStore>,
        schema: SchemaRef,
        projection: ProjectionExprs,
    ) -> VortexOpener {
        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(object_store)),
            projection,
            filter: None,
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema: TableSchema::from(schema),
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        }
    }

    #[tokio::test]
    // Test that Selection::IncludeByIndex filters to specific row indices.
    async fn test_selection_include_by_index() -> anyhow::Result<()> {
        use datafusion::arrow::util::pretty::pretty_format_batches_with_options;

        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        let batch = make_test_batch_with_10_rows();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let schema = batch.schema();
        let mut file = PartitionedFile::new(file_path.to_string(), data_size);
        file.extensions
            .insert(
                VortexAccessPlan::default().with_selection(Selection::IncludeByIndex(
                    StrictSortedBuffer::try_new(Buffer::from_iter(vec![1, 3, 5, 7]))?,
                )),
            );

        let opener = make_test_opener(
            Arc::clone(&object_store),
            Arc::clone(&schema),
            ProjectionExprs::from_indices(&[0, 1], &schema),
        );

        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;
        let format_opts = FormatOptions::new().with_types_info(true);

        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+------+
        | a     | b    |
        | Int32 | Utf8 |
        +-------+------+
        | 1     | r1   |
        | 3     | r3   |
        | 5     | r5   |
        | 7     | r7   |
        +-------+------+
        ");

        Ok(())
    }

    #[tokio::test]
    // Test that Selection::ExcludeByIndex excludes specific row indices.
    async fn test_selection_exclude_by_index() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        let batch = make_test_batch_with_10_rows();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let schema = batch.schema();
        let mut file = PartitionedFile::new(file_path.to_string(), data_size);
        file.extensions
            .insert(
                VortexAccessPlan::default().with_selection(Selection::ExcludeByIndex(
                    StrictSortedBuffer::try_new(Buffer::from_iter(vec![0, 2, 4, 6, 8]))?,
                )),
            );

        let opener = make_test_opener(
            Arc::clone(&object_store),
            Arc::clone(&schema),
            ProjectionExprs::from_indices(&[0, 1], &schema),
        );

        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;
        let format_opts = FormatOptions::new().with_types_info(true);

        assert_snapshot!(pretty_format_batches_with_options(&data, &format_opts)?.to_string(), @r"
        +-------+------+
        | a     | b    |
        | Int32 | Utf8 |
        +-------+------+
        | 1     | r1   |
        | 3     | r3   |
        | 5     | r5   |
        | 7     | r7   |
        | 9     | r9   |
        +-------+------+
        ");

        Ok(())
    }

    #[tokio::test]
    // Test that Selection::All returns all rows.
    async fn test_selection_all() -> anyhow::Result<()> {
        use vortex::scan::selection::Selection;

        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        let batch = make_test_batch_with_10_rows();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let schema = batch.schema();
        let mut file = PartitionedFile::new(file_path.to_string(), data_size);
        file.extensions
            .insert(VortexAccessPlan::default().with_selection(Selection::All));

        let opener = make_test_opener(
            Arc::clone(&object_store),
            Arc::clone(&schema),
            ProjectionExprs::from_indices(&[0], &schema),
        );

        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;

        let total_rows: usize = data.iter().map(|rb| rb.num_rows()).sum();
        assert_eq!(total_rows, 10);
        let expected = batch.project(&[0])?;
        assert_eq!(concat_batches(&expected.schema(), &data)?, expected);

        Ok(())
    }

    #[tokio::test]
    // Test that when no extensions are provided, all rows are returned (backward compatibility).
    async fn test_selection_no_extensions() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        let batch = make_test_batch_with_10_rows();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let schema = batch.schema();
        let file = PartitionedFile::new(file_path.to_string(), data_size);
        // file.extensions is None by default

        let opener = make_test_opener(
            Arc::clone(&object_store),
            Arc::clone(&schema),
            ProjectionExprs::from_indices(&[0], &schema),
        );

        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;

        let total_rows: usize = data.iter().map(|rb| rb.num_rows()).sum();
        assert_eq!(total_rows, 10);
        let expected = batch.project(&[0])?;
        assert_eq!(concat_batches(&expected.schema(), &data)?, expected);

        Ok(())
    }

    #[tokio::test]
    async fn test_projection_expr_pushdown() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "/path/file.vortex";

        let batch = record_batch!(
            ("a", Int32, vec![Some(1), Some(2), Some(3)]),
            ("b", Int32, vec![Some(10), Some(20), Some(30)])
        )
        .unwrap();
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let file_schema = batch.schema();
        let table_schema = TableSchema::from(Arc::clone(&file_schema));

        // Create a projection that includes an arithmetic expression: a + b * 2
        let col_a = df_expr::col("a", &file_schema)?;
        let col_b = df_expr::col("b", &file_schema)?;
        let two = df_expr::lit(ScalarValue::Int32(Some(2)));

        // b * 2
        let b_times_2 = df_expr::binary(col_b, Operator::Multiply, two, &file_schema)?;
        // a + (b * 2)
        let a_plus_b_times_2 = df_expr::binary(col_a, Operator::Plus, b_times_2, &file_schema)?;

        let projection = ProjectionExprs::new(vec![ProjectionExpr::new(
            a_plus_b_times_2,
            "result".to_string(),
        )]);

        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        let opener = VortexOpener {
            partition: 1,
            session: SESSION.clone(),
            cache_scope: CacheScope::object_store(&object_store),
            vortex_reader_factory: Arc::new(DefaultVortexReaderFactory::new(Arc::clone(
                &object_store,
            ))),
            projection,
            filter: None,
            file_pruning_predicate: None,
            file_pruning_cache: Arc::default(),
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            table_schema,
            limit: None,
            metrics_registry: Arc::<DefaultMetricsRegistry>::clone(&metrics_registry),
            scan_metrics: ScanMetrics::new(metrics_registry.as_ref()),
            df_metrics: ExecutionPlanMetricsSet::new(),
            layout_readers: Default::default(),
            segment_sources: Default::default(),
            scan_caches: Default::default(),
            chunk_budget: ChunkBudget::new(1),
            natural_splits: Default::default(),
            file_schemas: Default::default(),
            dynamic_filters: Default::default(),
            has_output_ordering: false,
            expression_converter: Arc::new(DefaultExpressionConverter::default()),
            file_metadata_cache: None,
            projection_pushdown: false,
            scan_concurrency: None,
            scan_v2: false,
        };

        let file = PartitionedFile::new(file_path.to_string(), data_size);
        let stream = opener.open(file)?.await?;
        let data = stream.try_collect::<Vec<_>>().await?;

        // Expected: a + b * 2
        // row 0: 1 + 10 * 2 = 21
        // row 1: 2 + 20 * 2 = 42
        // row 2: 3 + 30 * 2 = 63
        assert_snapshot!(pretty_format_batches_with_options(&data, &FormatOptions::new().with_types_info(true))?.to_string(), @r"
        +--------+
        | result |
        | Int32  |
        +--------+
        | 21     |
        | 42     |
        | 63     |
        +--------+
        ");

        Ok(())
    }

    /// When a Struct contains Dictionary fields, writing to vortex and reading back
    /// should preserve the Dictionary type.
    #[tokio::test]
    async fn test_struct_with_dictionary_roundtrip() -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;

        let struct_fields = Fields::from(vec![
            Field::new_dictionary("a", DataType::UInt32, DataType::Utf8, true),
            Field::new_dictionary("b", DataType::UInt32, DataType::Utf8, true),
        ]);
        let struct_array = StructArray::new(
            struct_fields.clone(),
            vec![
                Arc::new(DictionaryArray::<UInt32Type>::from_iter(["x", "y", "x"])),
                Arc::new(DictionaryArray::<UInt32Type>::from_iter(["p", "p", "q"])),
            ],
            None,
        );

        let schema = Arc::new(Schema::new(vec![Field::new(
            "labels",
            DataType::Struct(struct_fields.clone()),
            false,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(struct_array)])?;

        let file_path = "/test.vortex";
        let data_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;

        let opener = make_test_opener(
            Arc::clone(&object_store),
            Arc::clone(&schema),
            ProjectionExprs::from_indices(&[0], &schema),
        );
        let data: Vec<_> = opener
            .open(PartitionedFile::new(file_path.to_string(), data_size))?
            .await?
            .try_collect()
            .await?;

        assert_eq!(concat_batches(&schema, &data)?, batch);
        assert_eq!(
            data[0].schema().field(0).data_type(),
            &DataType::Struct(struct_fields),
            "Struct(Dictionary) type should be preserved"
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_temporal_adapter_residual(
        #[values(false, true)] projection_pushdown: bool,
    ) -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new(
                "ts",
                DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, None),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30])),
                Arc::new(arrow_array::TimestampMillisecondArray::from(vec![
                    Some(1_000),
                    None,
                    Some(2_000),
                ])),
            ],
        )?;
        let size = write_arrow_to_vortex(Arc::clone(&store), "temporal.vortex", batch).await?;
        let logical = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new(
                "ts",
                DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
                true,
            ),
        ]));
        let filter: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("ts", 1)),
            Operator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::TimestampMicrosecond(
                Some(1_000_000),
                None,
            ))),
        ));
        assert!(
            DefaultExpressionConverter::default()
                .try_convert(&filter, &logical)?
                .is_some()
        );
        let mut opener = make_opener(store, TableSchema::from(logical), Some(filter));
        opener.projection_pushdown = projection_pushdown;
        let batches = opener
            .open(PartitionedFile::new("temporal.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert_batches_eq!(["+----+", "| a  |", "+----+", "| 10 |", "+----+"], &batches);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_residual_literal_retains_zero_column_rows(
        #[values(Some(true), Some(false), None)] value: Option<bool>,
    ) -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, vec![1, 2, 3]))?;
        let size =
            write_arrow_to_vortex(Arc::clone(&store), "literal.vortex", batch.clone()).await?;
        let mut opener = make_opener(
            store,
            TableSchema::from(batch.schema()),
            Some(Arc::new(df_expr::Literal::new(ScalarValue::Boolean(value)))),
        );
        opener.projection = Vec::<ProjectionExpr>::new().into();
        // Force a supported physical expression to use the residual path.
        opener.expression_converter = Arc::new(ResidualConverter);
        let batches = opener
            .open(PartitionedFile::new("literal.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert!(batches.iter().all(|batch| batch.num_columns() == 0));
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            if value == Some(true) { 3 } else { 0 }
        );
        Ok(())
    }

    struct ResidualConverter;
    impl ExpressionConverter for ResidualConverter {
        fn try_convert(
            &self,
            _expr: &PhysicalExprRef,
            _schema: &Schema,
        ) -> DFResult<Option<Expression>> {
            Ok(None)
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_native_and_residual_composition(
        #[values(Operator::And, Operator::Or)] operator: Operator,
    ) -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(
            ("a", Int32, vec![10, 20, 30, 40]),
            ("b", Int32, vec![Some(1), None, Some(2), Some(4)])
        )?;
        let size =
            write_arrow_to_vortex(Arc::clone(&store), "composition.vortex", batch.clone()).await?;
        let native: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            Operator::Gt,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(35)))),
        ));
        let residual: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("b", 1)),
                Operator::Modulo,
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
            )),
            Operator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0)))),
        ));
        let filter: PhysicalExprRef =
            Arc::new(df_expr::BinaryExpr::new(native, operator, residual));
        let expected = batch_filter(&batch, &filter)?.project(&[0])?;
        let opener = make_opener(store, TableSchema::from(batch.schema()), Some(filter));
        let actual = opener
            .open(PartitionedFile::new("composition.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        let actual = concat_batches(&expected.schema(), &actual)?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_error_has_file_and_predicate() -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, vec![1, 2]))?;
        let size =
            write_arrow_to_vortex(Arc::clone(&store), "filter-error.vortex", batch.clone()).await?;
        let filter: PhysicalExprRef = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                Operator::Divide,
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0)))),
            )),
            Operator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
        ));
        let mut opener = make_opener(store, TableSchema::from(batch.schema()), Some(filter));
        opener.expression_converter = Arc::new(ResidualConverter);
        let result = opener
            .open(PartitionedFile::new("filter-error.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await;
        let error = result
            .err()
            .ok_or_else(|| anyhow::anyhow!("Expected division by zero"))?
            .to_string();
        assert!(error.contains("filter-error.vortex"), "{error}");
        assert!(error.contains("residual filter"), "{error}");
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_rejects_rows_before_projection_evaluation() -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, vec![1, 2]))?;
        let size =
            write_arrow_to_vortex(Arc::clone(&store), "empty-projection.vortex", batch.clone())
                .await?;
        let mut opener = make_opener(
            store,
            TableSchema::from(batch.schema()),
            Some(Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(
                false,
            ))))),
        );
        opener.expression_converter = Arc::new(ResidualConverter);
        opener.projection = vec![ProjectionExpr {
            expr: Arc::new(SnapshotErrorExpr),
            alias: "failure".into(),
        }]
        .into();
        let actual = opener
            .open(PartitionedFile::new("empty-projection.vortex", size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        Ok(())
    }

    fn scope() -> DType {
        DType::Struct(
            StructFields::from_iter([
                ("s", DType::Utf8(Nullability::Nullable)),
                ("f", DType::Primitive(PType::F64, Nullability::Nullable)),
            ]),
            Nullability::NonNullable,
        )
    }

    fn lowered() -> Expression {
        lower(get_item("s", root()))
    }

    fn projection(expr: Expression) -> Expression {
        pack([("out", expr)], Nullability::NonNullable)
    }

    #[rstest]
    #[case::expr_eq_literal(eq(lowered(), vx_lit("a")))]
    #[case::literal_eq_expr(eq(vx_lit("a"), lowered()))]
    fn folds_an_expression_the_filter_pins(#[case] filter: Expression) {
        let folded = fold_filter_equalities(projection(lowered()), &[filter], &scope());

        // The literal takes the nullable dtype of the expression it replaces.
        let literal = vx_lit(vortex::scalar::Scalar::utf8("a", Nullability::Nullable));
        assert_eq!(folded, projection(literal));
    }

    #[rstest]
    // A range does not pin the value.
    #[case::not_an_equality(byte_length(lowered()), gt(byte_length(lowered()), vx_lit(1u64)))]
    // Reading a column is cheap.
    #[case::plain_column(get_item("s", root()), eq(get_item("s", root()), vx_lit("a")))]
    // `0.0 = -0.0`, so an equal float is not necessarily the same value.
    #[case::float(get_item("f", root()), eq(get_item("f", root()), vx_lit(0.0f64)))]
    fn keeps_other_expressions(#[case] expr: Expression, #[case] filter: Expression) {
        let folded = fold_filter_equalities(projection(expr.clone()), &[filter], &scope());

        assert_eq!(folded, projection(expr));
    }

    #[tokio::test]
    async fn test_reused_source_byte_partitions_after_object_replacement() -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();
        let path = "replaced_splits.vortex";
        let initial = record_batch!(("a", Int32, (0..100).map(Some).collect::<Vec<_>>()))?;
        let new_source = || -> Arc<VortexSource> {
            Arc::new(
                VortexSource::new(TableSchema::from(initial.schema()), SESSION.clone())
                    .with_options(VortexTableOptions {
                        scan_v2: false,
                        ..Default::default()
                    }),
            )
        };
        let shared_source = new_source();
        let mut prev_file_schemas = None;
        let mut prev_natural_splits = None;

        for rows in [100_i32, 1_000_i32] {
            let batch = record_batch!(("a", Int32, (0..rows).map(Some).collect::<Vec<_>>()))?;
            ctx.write_arrow_batch(path, &batch).await?;
            let meta = ctx.store.head(&Path::from(path)).await?;
            let size = i64::try_from(meta.size)?;
            let file = PartitionedFile::from(meta);
            let config = |source: Arc<VortexSource>| {
                FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
                    .with_file_group(FileGroup::new(vec![file.clone().with_range(0, size / 2)]))
                    .with_file_group(FileGroup::new(vec![
                        file.clone().with_range(size / 2, size),
                    ]))
                    .build()
            };

            let control = collect(
                DataSourceExec::from_data_source(config(new_source())),
                ctx.session.task_ctx(),
            )
            .await?;
            assert_eq!(
                control.iter().map(RecordBatch::num_rows).sum::<usize>(),
                usize::try_from(rows)?
            );

            let actual = collect(
                DataSourceExec::from_data_source(config(Arc::clone(&shared_source))),
                ctx.session.task_ctx(),
            )
            .await?;
            let actual_batch = concat_batches(&batch.schema(), &actual)?;
            let sorted_actual = sort(actual_batch.column(0), None)?;
            let actual_array = SESSION
                .arrow()
                .from_arrow_array(sorted_actual, batch.schema().field(0))?;
            let expected_array = SESSION
                .arrow()
                .from_arrow_array(Arc::clone(batch.column(0)), batch.schema().field(0))?;
            assert_arrays_eq!(
                actual_array,
                expected_array,
                &mut SESSION.create_execution_ctx()
            );
            let caches = shared_source
                .store_caches
                .get(&ObjectStoreUrl::local_filesystem())
                .expect("local filesystem store caches");
            if let Some(prev) = &prev_file_schemas {
                assert!(Arc::ptr_eq(prev, &caches.file_schemas));
            }
            if let Some(prev) = &prev_natural_splits {
                assert!(Arc::ptr_eq(prev, &caches.natural_splits));
            }
            prev_file_schemas = Some(Arc::clone(&caches.file_schemas));
            prev_natural_splits = Some(Arc::clone(&caches.natural_splits));
            assert_eq!(caches.file_schemas.len(), 1);
            assert_eq!(caches.natural_splits.len(), 1);
            assert_eq!(caches.layout_readers.len(), 1);
        }

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_reused_source_schema_after_object_replacement(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let ctx = TestSessionContext::default();
        let old = record_batch!(("a", Int32, vec![Some(1), Some(2)]))?;
        let new = record_batch!(
            ("a", Int32, vec![Some(1), Some(2)]),
            ("b", Int32, vec![Some(8), Some(9)])
        )?;
        let path = "replaced_schema.vortex";

        let new_source = || -> Arc<VortexSource> {
            Arc::new(
                VortexSource::new(TableSchema::from(new.schema()), SESSION.clone()).with_options(
                    VortexTableOptions {
                        scan_v2,
                        ..Default::default()
                    },
                ),
            )
        };
        let shared_source = new_source();

        for (batch, expected_b) in [(&old, vec![None, None]), (&new, vec![Some(8), Some(9)])] {
            ctx.write_arrow_batch(path, batch).await?;
            let meta = ctx.store.head(&Path::from(path)).await?;
            let file = PartitionedFile::from(meta);
            let config = |source: Arc<VortexSource>| {
                FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
                    .with_file_group(FileGroup::new(vec![file.clone()]))
                    .build()
            };

            let control = collect(
                DataSourceExec::from_data_source(config(new_source())),
                ctx.session.task_ctx(),
            )
            .await?;
            let actual = collect(
                DataSourceExec::from_data_source(config(Arc::clone(&shared_source))),
                ctx.session.task_ctx(),
            )
            .await?;

            let expected_array = SESSION.arrow().from_arrow_array(
                Arc::new(Int32Array::from(expected_b)),
                new.schema().field(1),
            )?;
            let control_batch = concat_batches(&new.schema(), &control)?;
            let actual_batch = concat_batches(&new.schema(), &actual)?;
            let control_b = SESSION
                .arrow()
                .from_arrow_array(Arc::clone(control_batch.column(1)), new.schema().field(1))?;
            let actual_b = SESSION
                .arrow()
                .from_arrow_array(Arc::clone(actual_batch.column(1)), new.schema().field(1))?;

            let mut exec_ctx = SESSION.create_execution_ctx();
            assert_arrays_eq!(control_b, expected_array, &mut exec_ctx);
            assert_arrays_eq!(actual_b, expected_array, &mut exec_ctx);
            let caches = shared_source
                .store_caches
                .get(&ObjectStoreUrl::local_filesystem())
                .expect("local filesystem store caches");
            assert_eq!(caches.file_schemas.len(), 1);
            if scan_v2 {
                assert_eq!(caches.segment_sources.len(), 1);
                assert_eq!(caches.scan_caches.len(), 1);
            } else {
                assert_eq!(caches.layout_readers.len(), 1);
            }
        }

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_unchanged_object_hits_per_file_caches(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "cached_unchanged.vortex";
        let path = Path::from(file_path);
        let batch = record_batch!(("a", Int32, (0..100).map(Some).collect::<Vec<_>>()))?;
        write_arrow_to_vortex(Arc::clone(&object_store), file_path, batch.clone()).await?;
        let meta = object_store.head(&path).await?;
        let size = i64::try_from(meta.size)?;

        let mut opener = make_opener(
            Arc::clone(&object_store),
            TableSchema::from(batch.schema()),
            None,
        );
        opener.scan_v2 = scan_v2;
        opener.has_output_ordering = true;

        let file = PartitionedFile::from(meta);
        let first_half = opener
            .open(file.clone().with_range(0, size / 2))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        let cached_schema = Arc::clone(
            &opener
                .file_schemas
                .get(&path)
                .expect("file schema should be cached")
                .value()
                .1,
        );
        let cached_splits = (!scan_v2).then(|| {
            Arc::clone(
                &opener
                    .natural_splits
                    .get(&path)
                    .expect("natural splits should be cached in V1")
                    .value()
                    .1,
            )
        });

        let second_half = opener
            .open(file.with_range(size / 2, size))?
            .await?
            .try_collect::<Vec<_>>()
            .await?;

        assert_eq!(opener.file_schemas.len(), 1);
        assert!(Arc::ptr_eq(
            &cached_schema,
            &opener.file_schemas.get(&path).unwrap().value().1,
        ));
        if let Some(cached_splits) = cached_splits {
            assert_eq!(opener.natural_splits.len(), 1);
            assert!(Arc::ptr_eq(
                &cached_splits,
                &opener.natural_splits.get(&path).unwrap().value().1,
            ));
        }

        let mut all_batches = first_half;
        all_batches.extend(second_half);
        assert_eq!(concat_batches(&batch.schema(), &all_batches)?, batch);

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_same_size_same_timestamp_etag_replacement_invalidates_caches(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let object_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "same_size_etag.vortex";
        let first = record_batch!(("a", Int32, vec![Some(1), Some(2)]))?;
        let second = record_batch!(("b", Int32, vec![Some(8), Some(9)]))?;
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ])));

        let cache: Arc<FileMetadataCache> = Arc::new(
            DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
        );
        let mut opener = make_opener(Arc::clone(&object_store), table_schema.clone(), None);
        opener.projection = ProjectionExprs::from_indices(&[0, 1], table_schema.file_schema());
        opener.file_metadata_cache = Some(cache);
        opener.scan_v2 = scan_v2;

        let path = Path::from(file_path);
        let first_size = write_arrow_to_vortex(Arc::clone(&object_store), file_path, first).await?;
        let first_meta = object_store.head(&path).await?;
        let pinned_timestamp = first_meta.last_modified;

        // Keep `first_stream` open while opening the replacement so the weak cache entries from
        // the first generation are still live when the new ETag arrives.
        let first_stream = opener.open(PartitionedFile::from(first_meta))?.await?;
        let first_reader = (!scan_v2).then(|| {
            opener
                .layout_readers
                .get(&path)
                .expect("live layout reader for first generation")
                .value()
                .1
                .upgrade()
                .expect("first layout reader should be alive")
        });
        let first_segment_source = scan_v2.then(|| {
            opener
                .segment_sources
                .get(&path)
                .expect("live segment source for first generation")
                .value()
                .1
                .upgrade()
                .expect("first segment source should be alive")
        });

        let second_size =
            write_arrow_to_vortex(Arc::clone(&object_store), file_path, second).await?;
        assert_eq!(first_size, second_size);
        let mut second_meta = object_store.head(&path).await?;
        // Simulate a coarse-clock store (e.g. 1s S3 mtime) where only `e_tag` changed.
        second_meta.last_modified = pinned_timestamp;

        let second_stream = opener.open(PartitionedFile::from(second_meta))?.await?;
        if let Some(first_reader) = first_reader {
            let second_reader = opener
                .layout_readers
                .get(&path)
                .expect("live layout reader for second generation")
                .value()
                .1
                .upgrade()
                .expect("second layout reader should be alive");
            assert!(!Arc::ptr_eq(&first_reader, &second_reader));
        }
        if let Some(first_segment_source) = first_segment_source {
            let second_segment_source = opener
                .segment_sources
                .get(&path)
                .expect("live segment source for second generation")
                .value()
                .1
                .upgrade()
                .expect("second segment source should be alive");
            assert!(!Arc::ptr_eq(&first_segment_source, &second_segment_source));
        }

        drop(first_stream);

        let second_out = second_stream.try_collect::<Vec<_>>().await?;
        let actual_b = SESSION.arrow().from_arrow_array(
            Arc::clone(second_out[0].column(1)),
            table_schema.file_schema().field(1),
        )?;
        let expected_b = SESSION.arrow().from_arrow_array(
            Arc::new(Int32Array::from(vec![Some(8), Some(9)])),
            table_schema.file_schema().field(1),
        )?;
        assert_arrays_eq!(actual_b, expected_b, &mut SESSION.create_execution_ctx());
        assert_eq!(opener.file_schemas.len(), 1);
        if scan_v2 {
            assert_eq!(opener.segment_sources.len(), 1);
            assert_eq!(opener.scan_caches.len(), 1);
        } else {
            assert_eq!(opener.layout_readers.len(), 1);
        }

        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn test_reused_source_isolates_caches_across_object_stores(
        #[values(false, true)] scan_v2: bool,
    ) -> anyhow::Result<()> {
        let store_a = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let store_b = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let file_path = "part.vortex";
        let batch_a = record_batch!(("a", Int32, vec![Some(1), Some(2)]))?;
        let batch_b = record_batch!(("b", Int32, vec![Some(8), Some(9)]))?;
        let size_a = write_arrow_to_vortex(Arc::clone(&store_a), file_path, batch_a).await?;
        let size_b = write_arrow_to_vortex(Arc::clone(&store_b), file_path, batch_b).await?;
        assert_eq!(size_a, size_b);

        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ])));
        let cache: Arc<FileMetadataCache> = Arc::new(
            DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
        );
        let shared_source = Arc::new(
            VortexSource::new(table_schema.clone(), SESSION.clone())
                .with_file_metadata_cache(cache)
                .with_options(VortexTableOptions {
                    scan_v2,
                    ..Default::default()
                }),
        );
        let store_url = ObjectStoreUrl::parse("memory://shared-store/")?;
        let config = FileScanConfigBuilder::new(
            store_url,
            Arc::clone(&shared_source) as Arc<dyn FileSource>,
        )
        .build();

        let opener_a = shared_source.create_file_opener(Arc::clone(&store_a), &config, 0)?;
        let opener_b = shared_source.create_file_opener(Arc::clone(&store_b), &config, 0)?;

        // Keep `stream_a` alive while opening `stream_b` with identical size, epoch timestamp,
        // and no `e_tag`/`version` to prove both source caches and the shared footer cache stay
        // isolated across stores.
        let file = PartitionedFile::new(file_path, size_a);
        let stream_a = opener_a.open(file.clone())?.await?;
        let stream_b = opener_b.open(file.clone())?.await?;

        let out_a = concat_batches(
            table_schema.file_schema(),
            &stream_a.try_collect::<Vec<_>>().await?,
        )?;
        let out_b = concat_batches(
            table_schema.file_schema(),
            &stream_b.try_collect::<Vec<_>>().await?,
        )?;
        let mut exec_ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(
            SESSION.arrow().from_arrow_array(
                Arc::clone(out_a.column(0)),
                table_schema.file_schema().field(0)
            )?,
            SESSION.arrow().from_arrow_array(
                Arc::new(Int32Array::from(vec![Some(1), Some(2)])),
                table_schema.file_schema().field(0)
            )?,
            &mut exec_ctx
        );
        assert_arrays_eq!(
            SESSION.arrow().from_arrow_array(
                Arc::clone(out_b.column(1)),
                table_schema.file_schema().field(1)
            )?,
            SESSION.arrow().from_arrow_array(
                Arc::new(Int32Array::from(vec![Some(8), Some(9)])),
                table_schema.file_schema().field(1)
            )?,
            &mut exec_ctx
        );

        // Also verify a custom `VortexReaderFactory` on a cloned source does not share source
        // caches or `FileMetadataCache` entries with the default `ObjectStore` path at the same URL.
        let custom_source = Arc::new((*shared_source).clone().with_vortex_reader_factory(
            Arc::new(DefaultVortexReaderFactory::new(Arc::clone(&store_b))),
        ));
        let custom_config = FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("memory://shared-store/")?,
            Arc::clone(&custom_source) as Arc<dyn FileSource>,
        )
        .build();
        let custom_opener =
            custom_source.create_file_opener(Arc::clone(&store_a), &custom_config, 0)?;
        let custom_stream = custom_opener.open(file.clone())?.await?;
        let custom_out = concat_batches(
            table_schema.file_schema(),
            &custom_stream.try_collect::<Vec<_>>().await?,
        )?;
        assert_arrays_eq!(
            SESSION.arrow().from_arrow_array(
                Arc::clone(custom_out.column(1)),
                table_schema.file_schema().field(1)
            )?,
            SESSION.arrow().from_arrow_array(
                Arc::new(Int32Array::from(vec![Some(8), Some(9)])),
                table_schema.file_schema().field(1)
            )?,
            &mut exec_ctx
        );

        // Also verify `VortexFormat::infer_schema` and `infer_stats` do not collide in the
        // runtime's shared `FileMetadataCache` across stores.
        let session_ctx = TestSessionContext::default().session;
        let format = crate::VortexFormat::new(SESSION.clone());
        let meta = file.object_meta;
        let schema_a = format
            .infer_schema(&session_ctx.state(), &store_a, std::slice::from_ref(&meta))
            .await?;
        let schema_b = format
            .infer_schema(&session_ctx.state(), &store_b, std::slice::from_ref(&meta))
            .await?;
        assert_eq!(schema_a.fields().len(), 1);
        assert_eq!(schema_a.field(0).name(), "a");
        assert_eq!(schema_b.fields().len(), 1);
        assert_eq!(schema_b.field(0).name(), "b");

        let stats_a = format
            .infer_stats(&session_ctx.state(), &store_a, Arc::clone(&schema_a), &meta)
            .await?;
        let stats_b = format
            .infer_stats(&session_ctx.state(), &store_b, Arc::clone(&schema_b), &meta)
            .await?;
        assert_eq!(
            stats_a.column_statistics[0].min_value.get_value(),
            Some(&ScalarValue::Int32(Some(1)))
        );
        assert_eq!(
            stats_b.column_statistics[0].min_value.get_value(),
            Some(&ScalarValue::Int32(Some(8)))
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_projected_column_stats_and_multi_zone_file_pruning() -> anyhow::Result<()> {
        use arrow_array::Int64Array;
        use datafusion::functions::core::expr_fn::get_field;
        use datafusion::logical_expr::col;
        use datafusion::logical_expr::lit;
        use datafusion_common::stats::Precision;
        use datafusion_datasource::FileRange;
        use datafusion_physical_expr::projection::ProjectionExpr;
        use vortex::array::IntoArray;
        use vortex::array::arrays::PrimitiveArray;
        use vortex::array::arrays::StructArray;
        use vortex::editions::EditionSessionExt;
        use vortex::editions::UNSTABLE;
        use vortex::file::WriteStrategyBuilder;

        let session = SESSION.clone();
        session.enable_edition(UNSTABLE)?;

        let ids =
            PrimitiveArray::from_option_iter([Some(10i64), None, Some(20), Some(30)]).into_array();
        let ts = PrimitiveArray::from_option_iter([Some(100i64), Some(250), None, Some(900)])
            .into_array();
        let nested = StructArray::from_fields(&[("ts", ts)])?.into_array();
        let array = StructArray::from_fields(&[("id", ids), ("nested", nested)])?.into_array();

        let strategy = WriteStrategyBuilder::from_session(&session)
            .with_row_block_size(2)
            .with_file_stats_zone_maps()
            .build();
        let mut buf = Vec::new();
        session
            .write_options()
            .with_strategy(strategy)
            .exclude_legacy_statistics()
            .write(&mut buf, array.to_array_stream())
            .await?;

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let file_path = Path::from("multi_zone_stats.vortex");
        store.put(&file_path, buf.into()).await?;
        let meta = store.head(&file_path).await?;
        let file = PartitionedFile::from(meta.clone());

        let nested_field = Field::new(
            "nested",
            DataType::Struct(vec![Field::new("ts", DataType::Int64, true)].into()),
            false,
        );
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            nested_field,
            Field::new("extra", DataType::Int64, true),
        ]));
        let table_schema = TableSchema::from(Arc::clone(&file_schema));

        // Verify `VortexFormat::infer_stats` resolves column stats from multi-zone layouts when
        // legacy footer statistics are omitted.
        let session_ctx = TestSessionContext::default().session;
        let format = crate::VortexFormat::new(session.clone());
        let table_stats = format
            .infer_stats(&session_ctx.state(), &store, Arc::clone(&file_schema), &meta)
            .await?;
        assert_eq!(table_stats.num_rows, Precision::Exact(4));
        assert_eq!(
            table_stats.column_statistics[0].min_value,
            Precision::Exact(ScalarValue::Int64(Some(10)))
        );
        assert_eq!(
            table_stats.column_statistics[0].max_value,
            Precision::Exact(ScalarValue::Int64(Some(30)))
        );
        assert_eq!(
            table_stats.column_statistics[0].null_count,
            Precision::Exact(1)
        );

        let id_expr = logical2physical(&col("id"), &file_schema);
        let ts_expr = logical2physical(&get_field(col("nested"), "ts"), &file_schema);
        let extra_expr = logical2physical(&col("extra"), &file_schema);

        let mut opener = make_opener(Arc::clone(&store), table_schema, None);
        opener.session = session;
        opener.scan_v2 = true;
        opener.projection_pushdown = true;
        opener.projection = ProjectionExprs::new(vec![
            ProjectionExpr::new(id_expr, "id"),
            ProjectionExpr::new(ts_expr, "ts"),
            ProjectionExpr::new(extra_expr, "extra"),
        ]);

        // Col 0: top-level `id`.
        let (rows0, stats0) = opener
            .projected_column_stats(&file, 0)
            .await?
            .expect("top-level `id` stats should resolve from whole-column zone map");
        assert_eq!(rows0, 4);
        assert_eq!(
            stats0.min_value,
            Precision::Exact(ScalarValue::Int64(Some(10)))
        );
        assert_eq!(
            stats0.max_value,
            Precision::Exact(ScalarValue::Int64(Some(30)))
        );
        assert_eq!(stats0.null_count, Precision::Exact(1));

        // Col 1: nested `nested.ts`.
        let (rows1, stats1) = opener
            .projected_column_stats(&file, 1)
            .await?
            .expect("nested `nested.ts` stats should resolve from whole-column zone map");
        assert_eq!(rows1, 4);
        assert_eq!(
            stats1.min_value,
            Precision::Exact(ScalarValue::Int64(Some(100)))
        );
        assert_eq!(
            stats1.max_value,
            Precision::Exact(ScalarValue::Int64(Some(900)))
        );
        assert_eq!(stats1.null_count, Precision::Exact(1));

        // Col 1 on an empty byte-range split (< ROW_BLOCK_SIZE rows): returns 0 rows.
        let mut empty_split = file.clone();
        empty_split.range = Some(FileRange {
            start: 0,
            end: i64::try_from(meta.size / 2)?,
        });
        let (empty_rows, empty_stats) = opener
            .projected_column_stats(&empty_split, 1)
            .await?
            .expect("empty byte-range split should report 0 rows");
        assert_eq!(empty_rows, 0);
        assert_eq!(empty_stats.null_count, Precision::Exact(0));

        // Non-empty partial byte-range split (> ROW_BLOCK_SIZE rows): returns sound whole-file
        // `Inexact` superset bounds.
        let big_len = 16_384i64;
        let big_ids = PrimitiveArray::from_iter(0..big_len).into_array();
        let big_ts = PrimitiveArray::from_iter((0..big_len).map(|i| 100 + i * 10)).into_array();
        let big_nested = StructArray::from_fields(&[("ts", big_ts)])?.into_array();
        let big_array =
            StructArray::from_fields(&[("id", big_ids), ("nested", big_nested)])?.into_array();
        let big_strategy = WriteStrategyBuilder::from_session(&opener.session)
            .with_file_stats_zone_maps()
            .build();
        let mut big_buf = Vec::new();
        opener
            .session
            .write_options()
            .with_strategy(big_strategy)
            .exclude_legacy_statistics()
            .write(&mut big_buf, big_array.to_array_stream())
            .await?;
        let big_path = Path::from("multi_zone_stats_big.vortex");
        store.put(&big_path, big_buf.into()).await?;
        let big_meta = store.head(&big_path).await?;
        let mut partial_big = PartitionedFile::from(big_meta.clone());
        partial_big.range = Some(FileRange {
            start: 0,
            end: i64::try_from(big_meta.size / 2)?,
        });
        let (partial_rows, partial_stats) = opener
            .projected_column_stats(&partial_big, 1)
            .await?
            .expect("non-empty partial byte-range split should yield sound Inexact bounds");
        assert!(partial_rows > 0 && partial_rows < big_len as u64);
        assert_eq!(
            partial_stats.min_value,
            Precision::Inexact(ScalarValue::Int64(Some(100)))
        );
        assert_eq!(
            partial_stats.max_value,
            Precision::Inexact(ScalarValue::Int64(Some(100 + (big_len - 1) * 10)))
        );

        // Col 2: schema-evolved missing `extra` column (adapted to lit(null)).
        let (rows2, stats2) = opener
            .projected_column_stats(&file, 2)
            .await?
            .expect("missing column `extra` should resolve as all-null");
        assert_eq!(rows2, 4);
        assert_eq!(stats2.null_count, Precision::Exact(4));

        // Whole-file pruning via `can_prune_bound_async` skips the file for out-of-range nested
        // filter without legacy footer `FileStatistics`.
        let pruned_filter = logical2physical(
            &get_field(col("nested"), "ts").lt(lit(100i64)),
            &file_schema,
        );
        opener.filter = Some(pruned_filter);
        let batches = opener
            .open(file.clone())?
            .await?
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        // In-range filter reads back the matching row.
        let matching_filter = logical2physical(
            &get_field(col("nested"), "ts").eq(lit(250i64)),
            &file_schema,
        );
        opener.filter = Some(matching_filter);
        let batches = opener.open(file)?.await?.try_collect::<Vec<_>>().await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let ts_col = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64Array");
        assert_eq!(ts_col.value(0), 250);

        Ok(())
    }
}
