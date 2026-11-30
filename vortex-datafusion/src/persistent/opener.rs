// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::ready;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Weak;

use arrow_array::RecordBatchOptions;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::SchemaRef;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::array::RecordBatch;
use datafusion_common::exec_datafusion_err;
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
use futures::stream;
use object_store::path::Path;
use tracing::Instrument;
use vortex::dtype::DType;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::expr::Expression;
use vortex::expr::and_collect;
use vortex::expr::lit;
use vortex::expr::transform::replace;
use vortex::file::OpenOptionsSessionExt;
use vortex::io::InstrumentedReadAt;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutReader;
use vortex::layout::scan::metrics::ScanMetrics;
use vortex::layout::scan::scan_builder::ScanBuilder;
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
use crate::convert::to_record_batch;
use crate::metrics::PARTITION_LABEL;
use crate::metrics::PATH_LABEL;
use crate::persistent::cache::CachedVortexMetadata;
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
    /// A shared cache of file readers.
    ///
    /// To save on the overhead of reparsing FlatBuffers and rebuilding the layout tree, we cache
    /// a file reader the first time we read a file.
    pub layout_readers: Arc<DashMap<Path, Weak<dyn LayoutReader>>>,
    /// Shared V2 segment sources keyed by file path.
    ///
    /// Partitions of one file read through one source, so a chunk straddling a partition
    /// boundary and the file's metadata segments are read once, as they are for V1 through the
    /// shared layout reader.
    pub segment_sources: Arc<DashMap<Path, Weak<dyn SegmentSource>>>,
    /// The V2 scan cache each open file's partitions share: its lowered layout, filter and
    /// projection plans, pruned zones and dictionary values, built once per file.
    pub scan_caches: Arc<DashMap<Path, WeakScanCache>>,
    /// Shared V1 full-file natural splits keyed by file path.
    pub natural_splits: Arc<DashMap<Path, Arc<NaturalSplits>>>,
    /// Shared physical Arrow schemas of each file, keyed by file path.
    pub file_schemas: Arc<DashMap<Path, SchemaRef>>,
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
    fn split_dynamic_filters(&self) -> (Option<PhysicalExprRef>, Vec<(Vec<String>, Expression)>) {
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
                .filter(|entry| entry.is_valid_for(&file.object_meta))
                .and_then(|entry| {
                    entry
                        .file_metadata
                        .as_any()
                        .downcast_ref::<CachedVortexMetadata>()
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
                        Arc::new(CachedVortexMetadata::new(&vxf)),
                    ),
                );
            }

            // Check if there are rows in this file. If not, we can save
            // ourselves some work and return an empty stream.
            if vxf.row_count() == 0 {
                return Ok(stream::empty().boxed());
            }

            // Reconcile against the whole file before adapting expressions. Cache by file because
            // every partition needs the same schema, including extension identity checks.
            let this_file_schema = match file_schemas.get(&file.object_meta.location) {
                Some(schema) => Arc::clone(schema.value()),
                None => {
                    let schema = Arc::new(
                        calculate_physical_schema(
                            vxf.dtype(),
                            &unified_file_schema,
                            &session.arrow(),
                        )
                        .map_err(|e| {
                            exec_datafusion_err!(
                                "Failed to compute the physical schema of {}: {e}",
                                file.path()
                            )
                        })?,
                    );
                    file_schemas.insert(file.object_meta.location.clone(), Arc::clone(&schema));
                    schema
                }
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
                let mut indices = projection.column_indices();
                indices.extend(
                    collect_columns(residual)
                        .iter()
                        .map(|column| column.index()),
                );
                indices.sort_unstable();
                indices.dedup();
                raw_projection(&indices, &this_file_schema, projection)?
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
            let native_limit = limit
                .filter(|_| scan_v2 && residual_filter.is_none())
                .map(|limit| (limit, Arc::clone(&output_schema)));
            let map_batch = move |chunk| to_record_batch(chunk, &stream_target_field, &session);
            let stream = if scan_v2 {
                let mut scan_file = vxf.scan_file();
                scan_file.segments = shared_segment_source(
                    &segment_sources,
                    &file.object_meta.location,
                    scan_file.segments,
                );
                scan_file.cache = Some(shared_scan_cache(&scan_caches, &file.object_meta.location));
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
                // Share V1 layout readers across partitions of the file.
                let layout_reader = match layout_readers.entry(file.object_meta.location.clone()) {
                    Entry::Occupied(mut occupied_entry) => {
                        if let Some(reader) = occupied_entry.get().upgrade() {
                            tracing::trace!("reusing layout reader for {}", occupied_entry.key());
                            reader
                        } else {
                            tracing::trace!("creating layout reader for {}", occupied_entry.key());
                            let reader = vxf.layout_reader().map_err(|e| {
                                DataFusionError::Execution(format!(
                                    "Failed to create layout reader: {e}"
                                ))
                            })?;
                            occupied_entry.insert(Arc::downgrade(&reader));
                            reader
                        }
                    }
                    Entry::Vacant(vacant_entry) => {
                        tracing::trace!("creating layout reader for {}", vacant_entry.key());
                        let reader = vxf.layout_reader().map_err(|e| {
                            DataFusionError::Execution(format!(
                                "Failed to create layout reader: {e}"
                            ))
                        })?;
                        vacant_entry.insert(Arc::downgrade(&reader));

                        reader
                    }
                };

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
                        &file.object_meta.location,
                        &scan_builder,
                        file.object_meta.size,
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

/// Returns the scan cache other partitions of `path` are planning with, or registers a new one.
/// A scan holds its cache until its stream ends, so the cache lives as long as one scan.
fn shared_scan_cache(scan_caches: &DashMap<Path, WeakScanCache>, path: &Path) -> ScanCache {
    match scan_caches.entry(path.clone()) {
        Entry::Occupied(mut entry) => {
            if let Some(shared) = entry.get().upgrade() {
                tracing::trace!("reusing scan cache for {path}");
                shared
            } else {
                let fresh = ScanCache::default();
                entry.insert(fresh.downgrade());
                fresh
            }
        }
        Entry::Vacant(entry) => {
            let fresh = ScanCache::default();
            entry.insert(fresh.downgrade());
            fresh
        }
    }
}

/// Returns the segment source other partitions of `path` are reading through, or registers
/// `fresh` as that source. Like the layout readers, a source lives only as long as one scan.
fn shared_segment_source(
    segment_sources: &DashMap<Path, Weak<dyn SegmentSource>>,
    path: &Path,
    fresh: Arc<dyn SegmentSource>,
) -> Arc<dyn SegmentSource> {
    match segment_sources.entry(path.clone()) {
        Entry::Occupied(mut entry) => {
            if let Some(shared) = entry.get().upgrade() {
                tracing::trace!("reusing segment source for {path}");
                shared
            } else {
                entry.insert(Arc::downgrade(&fresh));
                fresh
            }
        }
        Entry::Vacant(entry) => {
            entry.insert(Arc::downgrade(&fresh));
            fresh
        }
    }
}

/// Return the cached [`NaturalSplits`] for `path`, computing and caching them on first use.
fn natural_splits_for_file<A: 'static + Send>(
    natural_splits: &DashMap<Path, Arc<NaturalSplits>>,
    path: &Path,
    scan_builder: &ScanBuilder<A>,
    total_size: u64,
) -> DFResult<Arc<NaturalSplits>> {
    if let Some(splits) = natural_splits.get(path) {
        return Ok(Arc::clone(splits.value()));
    }

    // Compute while holding the entry so concurrent partitions opening the same file wait
    // for the winner instead of all walking the layout tree; the redundant walks contend on
    // the lazily-initialized layout children and dominate the cost of the computation itself.
    match natural_splits.entry(path.clone()) {
        Entry::Occupied(entry) => Ok(Arc::clone(entry.get())),
        Entry::Vacant(entry) => {
            let splits = compute_natural_splits(scan_builder, total_size)?;
            entry.insert(Arc::clone(&splits));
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
    use datafusion::arrow::array::DictionaryArray;
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::array::RecordBatch;
    use datafusion::arrow::array::StringArray;
    use datafusion::arrow::array::StructArray;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::arrow::datatypes::Schema;
    use datafusion::arrow::datatypes::UInt32Type;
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
    use datafusion_execution::cache::default_cache::DefaultCache;
    use datafusion_execution::object_store::ObjectStoreUrl;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions as df_expr;
    use datafusion_physical_expr::projection::ProjectionExpr;
    use futures::TryStreamExt;
    use itertools::Itertools;
    use object_store::ObjectStore;
    use object_store::memory::InMemory;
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

    use super::*;
    use crate::VortexAccessPlan;
    use crate::VortexSource;
    use crate::convert::exprs::DefaultExpressionConverter;
    use crate::persistent::reader::DefaultVortexReaderFactory;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::default);

    /// Test-only expr that fails on both `snapshot` and `evaluate`.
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
        scan_v2: bool,
    ) -> VortexOpener {
        let metrics_registry = Arc::new(DefaultMetricsRegistry::default());
        VortexOpener {
            partition: 1,
            session: SESSION.clone(),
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
            scan_v2,
        }
    }

    async fn write_single(
        path: &str,
        rb: RecordBatch,
    ) -> anyhow::Result<(Arc<dyn ObjectStore>, PartitionedFile)> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let size = write_arrow_to_vortex(Arc::clone(&store), path, rb).await?;
        Ok((store, PartitionedFile::new(path, size)))
    }

    async fn open_collect(
        opener: &VortexOpener,
        file: PartitionedFile,
    ) -> anyhow::Result<Vec<RecordBatch>> {
        Ok(opener.open(file)?.await?.try_collect::<Vec<_>>().await?)
    }

    fn bin(lhs: PhysicalExprRef, op: Operator, rhs: PhysicalExprRef) -> PhysicalExprRef {
        Arc::new(df_expr::BinaryExpr::new(lhs, op, rhs))
    }

    fn col_expr(name: &str, index: usize) -> PhysicalExprRef {
        Arc::new(df_expr::Column::new(name, index))
    }

    fn i32_lit(v: i32) -> PhysicalExprRef {
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(v))))
    }

    fn natural_splits(total_size: u64, split_ranges: &[Range<u64>]) -> NaturalSplits {
        let mut row_boundaries = Vec::with_capacity(split_ranges.len() + 1);
        if let Some(first) = split_ranges.first() {
            row_boundaries.push(first.start);
            row_boundaries.extend(split_ranges.iter().map(|range| range.end));
        }
        NaturalSplits::new(row_boundaries.into(), total_size)
    }

    #[test]
    fn test_split_aligned_row_range() {
        for (byte_range, total_size, split_ranges, expected) in [
            (0..3, 10, vec![0..2, 2..5, 5..10], Some(0..2)),
            (3..7, 10, vec![0..2, 2..5, 5..10], Some(2..5)),
            (1..8, 10, vec![0..1, 1..9, 9..10], Some(1..9)),
            (1..4, 16, vec![0..1, 1..2, 2..3, 3..4], None),
            (0..1, 10, vec![0..2, 2..10], Some(0..2)),
            (0..2, 2, vec![], None),
        ] {
            assert_eq!(
                split_aligned_row_range(byte_range, &natural_splits(total_size, &split_ranges)),
                expected
            );
        }
    }

    #[test]
    fn test_split_aligned_ranges_cover_splits_exactly_once() {
        let split_ranges = vec![0..1, 1..4, 4..10, 10..13];
        let natural_splits = natural_splits(16, &split_ranges);
        let assigned: Vec<_> = [0..4, 4..8, 8..12, 12..16]
            .into_iter()
            .filter_map(|r| split_aligned_row_range(r, &natural_splits))
            .collect();

        assert_eq!(assigned, vec![0..4, 4..10, 10..13]);
        assert_eq!(assigned.iter().map(|r| r.end - r.start).sum::<u64>(), 13);
        let starts: Vec<_> = split_ranges.iter().map(|r| r.start).collect();
        let ends: Vec<_> = split_ranges.iter().map(|r| r.end).collect();
        for range in &assigned {
            assert!(starts.contains(&range.start) && ends.contains(&range.end));
        }
        for (left, right) in assigned.iter().tuple_windows() {
            assert_eq!(left.end, right.start);
        }
    }

    #[test]
    fn test_natural_splits_empty_file() {
        for (row_boundaries, total_size) in [(vec![], 10), (vec![0], 10), (vec![], 0), (vec![0], 0)]
        {
            let splits = NaturalSplits::new(row_boundaries.clone().into(), total_size);
            assert!(splits.assignment_bytes.is_empty());
            assert_eq!(splits.row_boundaries.as_ref(), row_boundaries.as_slice());
            assert_eq!(split_aligned_row_range(0..u64::MAX, &splits), None);
        }
    }

    #[test]
    fn test_split_aligned_row_range_keeps_colliding_assignments_together() {
        let natural_splits = natural_splits(2, &[0..1, 1..2, 2..3, 3..4]);
        assert_eq!(natural_splits.assignment_bytes.as_ref(), [0, 0, 1, 1]);
        assert_eq!(split_aligned_row_range(0..1, &natural_splits), Some(0..2));
        assert_eq!(split_aligned_row_range(1..2, &natural_splits), Some(2..4));
    }

    /// Byte partitions read every row exactly once, independently of footer cache state.
    #[tokio::test]
    async fn test_repartitioned_rows_tile_the_file() -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, (0..30_000).map(Some).collect::<Vec<_>>()))?;
        let data_size =
            write_arrow_to_vortex(Arc::clone(&store), "rows/file.vortex", batch.clone()).await?;
        let file = PartitionedFile::new("rows/file.vortex", data_size);
        let table_schema = TableSchema::from(batch.schema());

        for scan_v2 in [false, true] {
            for warm_cache in [false, true] {
                for partitions in [3, 8] {
                    let cache: Arc<FileMetadataCache> =
                        Arc::new(DefaultCache::<Path, CachedFileMetadataEntry>::new(
                            64 * 1024 * 1024,
                        ));
                    let mut opener =
                        make_opener(Arc::clone(&store), table_schema.clone(), None, scan_v2);
                    opener.file_metadata_cache = Some(Arc::clone(&cache));
                    opener.has_output_ordering = true;
                    if warm_cache {
                        open_collect(&opener, file.clone()).await?;
                    }

                    let source = VortexSource::new(table_schema.clone(), SESSION.clone())
                        .with_file_metadata_cache(cache);
                    let config = FileScanConfigBuilder::new(
                        ObjectStoreUrl::local_filesystem(),
                        Arc::new(source.clone()),
                    )
                    .with_file_group(FileGroup::new(vec![file.clone()]))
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
                    for part in files {
                        let batches = open_collect(&opener, part.clone()).await?;
                        if scan_v2 {
                            let bytes = part.range.as_ref().expect("partition has a byte range");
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
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_scan_metrics_are_shared_across_file_opens() -> anyhow::Result<()> {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let opener = make_opener(
            Arc::clone(&store),
            TableSchema::from(batch.schema()),
            None,
            false,
        );
        for (index, path) in ["metrics/first.vortex", "metrics/second.vortex"]
            .into_iter()
            .enumerate()
        {
            let size = write_arrow_to_vortex(Arc::clone(&store), path, batch.clone()).await?;
            let batches = open_collect(&opener, PartitionedFile::new(path, size)).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            let metrics: Vec<_> = opener
                .metrics_registry
                .snapshot()
                .into_iter()
                .filter(|m| m.name().starts_with("scan."))
                .collect();
            assert_eq!(metrics.len(), 5);
            let attempts = metrics
                .iter()
                .find(|m| m.name() == "scan.file_scans.attempted")
                .expect("file scan counter");
            match attempts.value() {
                MetricValue::Counter(counter) => assert_eq!(counter.value(), index as u64 + 1),
                _ => panic!("expected a scan counter"),
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_partition_filter() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let (store, mut file) = write_single("part=1/file.vortex", batch.clone()).await?;
        file.partition_values = vec![ScalarValue::Int32(Some(1))];

        let table_schema = TableSchema::builder(batch.schema())
            .with_table_partition_cols(vec![Arc::new(Field::new("part", DataType::Int32, false))])
            .build();

        let matching = logical2physical(&col("part").eq(lit(1)), table_schema.table_schema());
        let mismatch = logical2physical(&col("part").eq(lit(2)), table_schema.table_schema());
        for scan_v2 in [false, true] {
            let data = open_collect(
                &make_opener(
                    Arc::clone(&store),
                    table_schema.clone(),
                    Some(Arc::clone(&matching)),
                    scan_v2,
                ),
                file.clone(),
            )
            .await?;
            assert_eq!(concat_batches(&batch.schema(), &data)?, batch);

            assert!(
                open_collect(
                    &make_opener(
                        Arc::clone(&store),
                        table_schema.clone(),
                        Some(Arc::clone(&mismatch)),
                        scan_v2,
                    ),
                    file.clone(),
                )
                .await?
                .is_empty()
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_filter_unprojected_column() -> anyhow::Result<()> {
        let batch = record_batch!(
            ("a", Int32, vec![10, 20, 30, 40]),
            ("unused", Int32, vec![0, 0, 0, 0]),
            ("b", Int32, vec![Some(1), Some(2), None, Some(4)])
        )?;
        let (store, file) = write_single("residual.vortex", batch.clone()).await?;
        for projection_pushdown in [false, true] {
            for reordered_schema in [false, true] {
                let schema = Arc::new(batch.schema().project(if reordered_schema {
                    &[2, 0, 1]
                } else {
                    &[0, 1, 2]
                })?);
                let filter = bin(
                    bin(
                        col_expr("b", schema.index_of("b")?),
                        Operator::Modulo,
                        i32_lit(2),
                    ),
                    Operator::Eq,
                    i32_lit(0),
                );
                let mut opener = make_opener(
                    Arc::clone(&store),
                    TableSchema::from(Arc::clone(&schema)),
                    Some(filter),
                    false,
                );
                opener.projection =
                    ProjectionExprs::from_indices(&[schema.index_of("a")?], &schema);
                opener.projection_pushdown = projection_pushdown;
                opener.limit = Some(1);
                let batches = open_collect(&opener, file.clone()).await?;
                assert_batches_eq!(
                    ["+----+", "| a  |", "+----+", "| 20 |", "| 40 |", "+----+"],
                    &batches
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_preserves_declared_schema_metadata() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let (store, mut file) = write_single("part=1/file.vortex", batch.clone()).await?;
        file.partition_values = vec![ScalarValue::Int32(Some(1))];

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
        let expected = RecordBatch::try_new(
            Arc::clone(&expected_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![1, 1, 1])),
            ],
        )?;

        for projection_pushdown in [false, true] {
            let mut opener = make_opener(Arc::clone(&store), table_schema.clone(), None, false);
            opener.projection = projection.clone();
            opener.projection_pushdown = projection_pushdown;
            let batches = open_collect(&opener, file.clone()).await?;
            assert_eq!(concat_batches(&expected_schema, &batches)?, expected);
            assert!(
                batches
                    .iter()
                    .all(|b| b.schema().as_ref() == expected_schema.as_ref())
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_all_valid_nullable_columns_with_nonnullable_table_schema()
    -> anyhow::Result<()> {
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)])),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3)]))],
        )?;
        let (store, file) = write_single("nullable/file.vortex", batch).await?;
        let expected_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let expected = RecordBatch::try_new(
            Arc::clone(&expected_schema),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )?;
        for projection_pushdown in [false, true] {
            let mut opener = make_opener(
                Arc::clone(&store),
                TableSchema::from(Arc::clone(&expected_schema)),
                None,
                false,
            );
            opener.projection_pushdown = projection_pushdown;
            let batches = open_collect(&opener, file.clone()).await?;
            assert_eq!(batches[0].schema().as_ref(), expected_schema.as_ref());
            assert_eq!(concat_batches(&expected_schema, &batches)?, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_file_pruning_creation_errors_are_reported() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let (store, file) = write_single("metrics/file.vortex", batch.clone()).await?;
        let mut statistics = Statistics::new_unknown(batch.schema().as_ref());
        statistics.column_statistics[0].null_count = Precision::Exact(0);
        let file = file.with_statistics(Arc::new(statistics));

        for scan_v2 in [false, true] {
            let mut opener = make_opener(
                Arc::clone(&store),
                TableSchema::from(batch.schema()),
                None,
                scan_v2,
            );
            opener.file_pruning_predicate = Some(Arc::new(SnapshotErrorExpr));
            let df_metrics = opener.df_metrics.clone();
            let batches = open_collect(&opener, file.clone()).await?;
            assert_eq!(concat_batches(&batch.schema(), &batches)?, batch);
            assert_eq!(
                df_metrics
                    .clone_inner()
                    .sum_by_name("num_predicate_creation_errors")
                    .map(|m| m.as_usize()),
                Some(1)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_applies_limit_after_filtering() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, (1..=7).map(Some).collect::<Vec<_>>()))?;
        let (store, file) = write_single("limit/file.vortex", batch.clone()).await?;
        let table_schema = TableSchema::from(batch.schema());
        let filter = logical2physical(&col("a").gt(lit(3_i32)), table_schema.table_schema());
        for scan_v2 in [false, true] {
            let mut opener = make_opener(
                Arc::clone(&store),
                table_schema.clone(),
                Some(Arc::clone(&filter)),
                scan_v2,
            );
            opener.limit = Some(3);
            let batches = open_collect(&opener, file.clone()).await?;
            assert_batches_eq!(
                [
                    "+---+", "| a |", "+---+", "| 4 |", "| 5 |", "| 6 |", "+---+"
                ],
                &batches
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_open_empty_file() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, Vec::<i32>::new()))?;
        let (store, file) = write_single("part=1/empty.vortex", batch.clone()).await?;
        let size = file.object_meta.size;
        let ranged = PartitionedFile::new_with_range(
            "part=1/empty.vortex".to_string(),
            size,
            0,
            size as i64,
        );
        let opener = make_opener(store, TableSchema::from(batch.schema()), None, false);
        assert!(open_collect(&opener, ranged).await?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn test_open_populates_file_metadata_cache() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3)]))?;
        let (store, file) = write_single("cached/file.vortex", batch.clone()).await?;
        let cache: Arc<FileMetadataCache> = Arc::new(
            DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
        );
        let mut opener = make_opener(store, TableSchema::from(batch.schema()), None, false);
        opener.file_metadata_cache = Some(Arc::clone(&cache));

        assert_eq!(
            concat_batches(&batch.schema(), &open_collect(&opener, file.clone()).await?)?,
            batch
        );
        let entry = cache
            .get(file.path())
            .ok_or_else(|| anyhow::anyhow!("footer not cached"))?;
        assert!(entry.is_valid_for(&file.object_meta));
        assert!(
            entry
                .file_metadata
                .as_any()
                .downcast_ref::<CachedVortexMetadata>()
                .is_some()
        );
        assert_eq!(
            concat_batches(&batch.schema(), &open_collect(&opener, file).await?)?,
            batch
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_adapter_logical_physical_struct_mismatch() -> anyhow::Result<()> {
        let file_fields = Fields::from(vec![
            Field::new("field1", DataType::Utf8, true),
            Field::new("field2", DataType::Utf8, true),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "my_struct",
                DataType::Struct(file_fields.clone()),
                true,
            )])),
            vec![Arc::new(StructArray::new(
                file_fields,
                vec![
                    Arc::new(StringArray::from(vec!["value1", "value2", "value3"])),
                    Arc::new(StringArray::from(vec!["a", "b", "c"])),
                ],
                None,
            ))],
        )?;
        let (store, file) = write_single("/path/file.vortex", batch).await?;
        let table_fields = Fields::from(vec![
            Field::new_dictionary("field1", DataType::UInt32, DataType::Utf8, true),
            Field::new_dictionary("field2", DataType::UInt32, DataType::Utf8, true),
            Field::new("field3", DataType::Utf8, true),
        ]);
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![Field::new(
            "my_struct",
            DataType::Struct(table_fields.clone()),
            true,
        )])));
        let filter = logical2physical(&col("my_struct").is_not_null(), table_schema.table_schema());
        let data = open_collect(
            &make_opener(store, table_schema.clone(), Some(filter), false),
            file,
        )
        .await?;
        let expected = RecordBatch::try_new(
            Arc::clone(table_schema.table_schema()),
            vec![Arc::new(StructArray::new(
                table_fields,
                vec![
                    Arc::new(DictionaryArray::<UInt32Type>::from_iter([
                        "value1", "value2", "value3",
                    ])),
                    Arc::new(DictionaryArray::<UInt32Type>::from_iter(["a", "b", "c"])),
                    Arc::new(StringArray::from(vec![None::<&str>; 3])),
                ],
                None,
            ))],
        )?;
        assert_eq!(concat_batches(&expected.schema(), &data)?, expected);
        Ok(())
    }

    #[tokio::test]
    async fn test_projection_reordered_subset_with_cast() -> anyhow::Result<()> {
        let batch = record_batch!(
            ("a", Int32, vec![Some(1)]),
            ("b", Utf8, vec![Some("test")]),
            ("c", Int32, vec![Some(2)])
        )?;
        let (store, file) = write_single("/path/file.vortex", batch).await?;
        let table_schema = TableSchema::from(Arc::new(Schema::new(vec![
            Field::new("c", DataType::Int32, true),
            Field::new("a", DataType::Int32, true),
            Field::new_dictionary("b", DataType::UInt32, DataType::Utf8, true),
        ])));
        let mut opener = make_opener(store, table_schema.clone(), None, false);
        opener.projection = ProjectionExprs::from_indices(&[0, 2], table_schema.file_schema());
        let data = open_collect(&opener, file).await?;
        assert_batches_eq!(
            [
                "+---+------+",
                "| c | b    |",
                "+---+------+",
                "| 2 | test |",
                "+---+------+"
            ],
            &data
        );
        assert_eq!(
            data[0].schema().field(1).data_type(),
            &DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8))
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_access_plan_selection() -> anyhow::Result<()> {
        let batch = record_batch!(
            ("a", Int32, (0..10).map(Some).collect::<Vec<_>>()),
            (
                "b",
                Utf8,
                (0..10).map(|i| Some(format!("r{i}"))).collect::<Vec<_>>()
            )
        )?;
        let (store, base_file) = write_single("/path/file.vortex", batch.clone()).await?;
        let schema = batch.schema();
        let cases = [
            (
                Some(Selection::IncludeByIndex(
                    StrictSortedBuffer::try_new(Buffer::from_iter([1, 3, 5, 7])).unwrap(),
                )),
                vec![1, 3, 5, 7],
            ),
            (
                Some(Selection::ExcludeByIndex(
                    StrictSortedBuffer::try_new(Buffer::from_iter([0, 2, 4, 6, 8])).unwrap(),
                )),
                vec![1, 3, 5, 7, 9],
            ),
            (Some(Selection::All), (0..10).collect()),
            (None, (0..10).collect()),
        ];

        for (selection, expected_a) in cases {
            let expected = record_batch!(
                (
                    "a",
                    Int32,
                    expected_a.iter().copied().map(Some).collect::<Vec<_>>()
                ),
                (
                    "b",
                    Utf8,
                    expected_a
                        .iter()
                        .map(|i| Some(format!("r{i}")))
                        .collect::<Vec<_>>()
                )
            )?;
            for scan_v2 in [false, true] {
                let mut file = base_file.clone();
                if let Some(sel) = &selection {
                    file.extensions
                        .insert(VortexAccessPlan::default().with_selection(sel.clone()));
                }
                let mut opener = make_opener(
                    Arc::clone(&store),
                    TableSchema::from(Arc::clone(&schema)),
                    None,
                    scan_v2,
                );
                opener.projection = ProjectionExprs::from_indices(&[0, 1], &schema);
                let combined = concat_batches(&schema, &open_collect(&opener, file).await?)?;
                assert_eq!(combined, expected);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_temporal_adapter_residual() -> anyhow::Result<()> {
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
        let (store, file) = write_single("temporal.vortex", batch).await?;
        let logical = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new(
                "ts",
                DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None),
                true,
            ),
        ]));
        let filter = bin(
            col_expr("ts", 1),
            Operator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::TimestampMicrosecond(
                Some(1_000_000),
                None,
            ))),
        );
        assert!(
            DefaultExpressionConverter::default()
                .try_convert(&filter, &logical)?
                .is_some()
        );
        for projection_pushdown in [false, true] {
            let mut opener = make_opener(
                Arc::clone(&store),
                TableSchema::from(Arc::clone(&logical)),
                Some(Arc::clone(&filter)),
                false,
            );
            opener.projection_pushdown = projection_pushdown;
            assert_batches_eq!(
                ["+----+", "| a  |", "+----+", "| 10 |", "+----+"],
                &open_collect(&opener, file.clone()).await?
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_literal_retains_zero_column_rows() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![1, 2, 3]))?;
        let (store, file) = write_single("literal.vortex", batch.clone()).await?;
        for value in [Some(true), Some(false), None] {
            let mut opener = make_opener(
                Arc::clone(&store),
                TableSchema::from(batch.schema()),
                Some(Arc::new(df_expr::Literal::new(ScalarValue::Boolean(value)))),
                false,
            );
            opener.projection = Vec::<ProjectionExpr>::new().into();
            opener.expression_converter = Arc::new(ResidualConverter);
            let batches = open_collect(&opener, file.clone()).await?;
            assert!(batches.iter().all(|b| b.num_columns() == 0));
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                if value == Some(true) { 3 } else { 0 }
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_native_and_residual_composition() -> anyhow::Result<()> {
        let batch = record_batch!(
            ("a", Int32, vec![10, 20, 30, 40]),
            ("b", Int32, vec![Some(1), None, Some(2), Some(4)])
        )?;
        let (store, file) = write_single("composition.vortex", batch.clone()).await?;
        for operator in [Operator::And, Operator::Or] {
            let native = bin(col_expr("a", 0), Operator::Gt, i32_lit(35));
            let residual = bin(
                bin(col_expr("b", 1), Operator::Modulo, i32_lit(2)),
                Operator::Eq,
                i32_lit(0),
            );
            let filter = bin(native, operator, residual);
            let expected = batch_filter(&batch, &filter)?.project(&[0])?;
            let actual = open_collect(
                &make_opener(
                    Arc::clone(&store),
                    TableSchema::from(batch.schema()),
                    Some(filter),
                    false,
                ),
                file.clone(),
            )
            .await?;
            assert_eq!(concat_batches(&expected.schema(), &actual)?, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_error_has_file_and_predicate() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![1, 2]))?;
        let (store, file) = write_single("filter-error.vortex", batch.clone()).await?;
        let filter = bin(
            bin(col_expr("a", 0), Operator::Divide, i32_lit(0)),
            Operator::Eq,
            i32_lit(1),
        );
        let mut opener = make_opener(
            store,
            TableSchema::from(batch.schema()),
            Some(filter),
            false,
        );
        opener.expression_converter = Arc::new(ResidualConverter);
        let error = open_collect(&opener, file)
            .await
            .err()
            .ok_or_else(|| anyhow::anyhow!("Expected division by zero"))?
            .to_string();
        assert!(
            error.contains("filter-error.vortex") && error.contains("residual filter"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_residual_rejects_rows_before_projection_evaluation() -> anyhow::Result<()> {
        let batch = record_batch!(("a", Int32, vec![1, 2]))?;
        let (store, file) = write_single("empty-projection.vortex", batch.clone()).await?;
        let mut opener = make_opener(
            store,
            TableSchema::from(batch.schema()),
            Some(Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(
                false,
            ))))),
            false,
        );
        opener.expression_converter = Arc::new(ResidualConverter);
        opener.projection = vec![ProjectionExpr {
            expr: Arc::new(SnapshotErrorExpr),
            alias: "failure".into(),
        }]
        .into();
        assert_eq!(
            open_collect(&opener, file)
                .await?
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            0
        );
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
        let literal = vx_lit(vortex::scalar::Scalar::utf8("a", Nullability::Nullable));
        assert_eq!(folded, projection(literal));
    }

    #[rstest]
    #[case::not_an_equality(byte_length(lowered()), gt(byte_length(lowered()), vx_lit(1u64)))]
    #[case::plain_column(get_item("s", root()), eq(get_item("s", root()), vx_lit("a")))]
    #[case::float(get_item("f", root()), eq(get_item("f", root()), vx_lit(0.0f64)))]
    fn keeps_other_expressions(#[case] expr: Expression, #[case] filter: Expression) {
        let folded = fold_filter_equalities(projection(expr.clone()), &[filter], &scope());
        assert_eq!(folded, projection(expr));
    }
}
