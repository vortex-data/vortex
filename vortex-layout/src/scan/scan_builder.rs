// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;
use std::task::ready;

use futures::Stream;
use futures::stream::BoxStream;
use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::iter::ArrayIterator;
use vortex_array::iter::ArrayIteratorAdapter;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::stream::ArrayStream;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_array::stream::ScanScope;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::stats::StatsSessionExt;
use vortex_functions::between::Between;
use vortex_functions::between::find_between;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::Task;
use vortex_io::session::RuntimeSessionExt;
use vortex_metrics::MetricsRegistry;
use vortex_scan::selection::Selection;
use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex_session::SessionExt;
use vortex_session::VortexSession;

use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::analysis::referenced_field_paths;
use crate::layouts::row_idx::RowIdx;
use crate::layouts::row_idx::RowIdxLayoutReader;
use crate::scan::limit::RowLimit;
use crate::scan::limit::ScanLimit;
use crate::scan::metrics::ScanMetrics;
use crate::scan::metrics::ScanUsage;
use crate::scan::planning_metrics::PlanningEvent;
use crate::scan::planning_metrics::PlanningMetrics;
use crate::scan::planning_metrics::PlanningScope;
use crate::scan::planning_metrics::PlanningStage;
use crate::scan::repeated_scan::RepeatedScan;
use crate::scan::repeated_scan::ScanTasks;
use crate::scan::repeated_scan::SplitConcurrency;
use crate::scan::split_by::BoundedSplitError;
use crate::scan::split_by::SplitBy;
use crate::scan::splits::Splits;
use crate::scan::splits::attempt_split_ranges;

/// Builder for scanning a [`LayoutReader`] into arrays, streams, iterators, or mapped outputs.
///
/// A scan has three independent row restriction mechanisms:
///
/// - [`with_row_range`](Self::with_row_range) selects a contiguous range before scanning.
/// - [`with_selection`](Self::with_selection) applies a [`Selection`] inside that range.
/// - [`with_filter`](Self::with_filter) evaluates an expression predicate during execution.
///
/// Projection and filter expressions must be bound against the reader dtype. Work is divided by
/// the configured [`SplitBy`] strategy or by explicit selection ranges.
pub struct ScanBuilder<A> {
    session: VortexSession,
    scope: Arc<ScanScope>,
    layout_reader: LayoutReaderRef,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    /// Whether the scan needs to return splits in the order they appear in the file.
    ordered: bool,
    /// Optionally read a subset of the rows in the file.
    row_range: Option<Range<u64>>,
    /// The selection mask to apply to the selected row range.
    // TODO(joe): replace this is usage of row_id selection, see
    selection: Selection,
    /// How to split the file for concurrent processing.
    split_by: SplitBy,
    /// Precomputed full-file natural split boundaries; when set, [`prepare`](Self::prepare)
    /// uses them instead of walking the layout.
    natural_splits: Option<Arc<[u64]>>,
    split_boundary_budget: Option<usize>,
    /// The number of splits to make progress on concurrently **per-thread**.
    concurrency: SplitConcurrency,
    /// Function to apply to each [`ArrayRef`] within the spawned split tasks.
    map_fn: Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>,
    /// Caller-owned resource usage that the scan adds to.
    usage: Option<Arc<ScanUsage>>,
    /// Registry counters that the scan adds to.
    metrics: Option<ScanMetrics>,
    /// Maximal number of rows to read after filtering.
    limit: Option<ScanLimit>,
    has_map: bool,
    /// The row-offset assigned to the first row of the file. Used by the `row_idx` expression,
    /// but not by the scan [`Selection`] which remains relative.
    row_offset: u64,
}

impl ScanBuilder<ArrayRef> {
    /// Create a scan builder over `layout_reader` using `session` for runtime and execution state.
    pub fn new(session: VortexSession, layout_reader: Arc<dyn LayoutReader>) -> Self {
        let projection = BoundExpression::new_root(layout_reader.dtype().clone());
        Self {
            session,
            scope: Arc::default(),
            layout_reader,
            projection,
            filter: None,
            ordered: true,
            row_range: None,
            selection: Default::default(),
            split_by: SplitBy::default(),
            natural_splits: None,
            split_boundary_budget: None,
            // We default to four tasks per worker thread, which allows for some I/O lookahead
            // without too much impact on work-stealing.
            concurrency: SplitConcurrency {
                per_worker: 4,
                max: None,
            },
            map_fn: Arc::new(Ok),
            usage: None,
            metrics: None,
            has_map: false,
            limit: None,
            row_offset: 0,
        }
    }

    /// Returns an [`ArrayStream`] with tasks spawned onto the session's runtime handle.
    ///
    /// See [`ScanBuilder::into_stream`] for more details.
    pub fn into_array_stream(self) -> VortexResult<impl ArrayStream + Send + 'static> {
        let dtype = self.dtype()?;
        let selected = self.filter.is_some() || !matches!(self.selection, Selection::All);
        let declined = if self.has_map {
            Some("custom split mapper")
        } else if self.filter.is_some() {
            Some("filter expression")
        } else if !matches!(self.selection, Selection::All) {
            Some("row selection")
        } else if self.limit.is_some() {
            Some("row limit")
        } else if self.row_offset != 0 {
            Some("row offset")
        } else if !self.ordered {
            Some("unordered scan")
        } else if self.natural_splits.is_some() {
            Some("caller-supplied natural boundaries")
        } else if !self.session.get::<crate::ScanPreparationOptions>().enabled {
            Some("scan preparation disabled")
        } else {
            None
        };
        let metadata = if let Some(reason) = declined {
            self.layout_reader.scan_metadata_declined(reason);
            None
        } else {
            self.layout_reader.scan_metadata(
                &self.projection,
                &self
                    .row_range
                    .clone()
                    .unwrap_or_else(|| 0..self.layout_reader.row_count()),
                self.split_by,
            )
        };
        let scope = Arc::clone(&self.scope);
        let stream = self.into_stream()?;
        Ok(ArrayStreamAdapter::new(dtype, stream)
            .with_scan_scope(scope)
            .with_source_metadata(metadata)
            .with_row_selection(selected))
    }

    /// Share execution state with the other partitions of the same logical scan.
    pub(crate) fn with_scope(mut self, scope: Arc<ScanScope>) -> Self {
        self.scope = scope;
        self
    }

    /// Returns an [`ArrayIterator`] using the given blocking runtime.
    pub fn into_array_iter<B: BlockingRuntime>(
        self,
        runtime: &B,
    ) -> VortexResult<impl ArrayIterator + 'static> {
        let stream = self.into_array_stream()?;
        let dtype = stream.dtype().clone();
        Ok(ArrayIteratorAdapter::new(
            dtype,
            runtime.block_on_stream(stream),
        ))
    }
}

impl<A: 'static + Send> ScanBuilder<A> {
    /// Add a filter expression bound against the reader dtype.
    pub fn with_filter(mut self, filter: BoundExpression) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Add or clear a filter expression bound against the reader dtype.
    pub fn with_some_filter(mut self, filter: Option<BoundExpression>) -> Self {
        self.filter = filter;
        self
    }

    /// Set a projection expression bound against the reader dtype.
    pub fn with_projection(mut self, projection: BoundExpression) -> Self {
        self.projection = projection;
        self
    }

    /// Returns whether output chunks are yielded in file order.
    pub fn ordered(&self) -> bool {
        self.ordered
    }

    /// Configure whether output chunks must be yielded in file order.
    pub fn with_ordered(mut self, ordered: bool) -> Self {
        self.ordered = ordered;
        self
    }

    /// Restrict scanning to a contiguous row range.
    pub fn with_row_range(mut self, row_range: Range<u64>) -> Self {
        self.row_range = Some(row_range);
        self
    }

    /// Apply a row selection to the selected row range.
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Select rows by strictly sorted absolute indices relative to the scan input.
    pub fn with_row_indices(mut self, row_indices: StrictSortedBuffer<u64>) -> Self {
        self.selection = Selection::IncludeByIndex(row_indices);
        self
    }

    /// Set the root row offset used by row-index expressions.
    pub fn with_row_offset(mut self, row_offset: u64) -> Self {
        self.row_offset = row_offset;
        self
    }

    /// Configure how natural scan work is split for concurrency.
    pub fn with_split_by(mut self, split_by: SplitBy) -> Self {
        self.split_by = split_by;
        self
    }

    /// Bound logical boundary-vector reservations during native split planning only.
    /// Sparse selections and supplied natural boundaries retain precedence and are not capped.
    /// A refusal returns an error; callers may explicitly retry with an unbounded builder.
    /// See [`SplitBy::splits_bounded`] for the reservation scope and conservative refusal rules.
    pub fn with_split_boundary_budget(mut self, max_boundaries: usize) -> Self {
        self.split_boundary_budget = Some(max_boundaries);
        self
    }

    /// Supply precomputed full-file natural split boundaries (see
    /// [`full_file_splits`](Self::full_file_splits)) so [`prepare`](Self::prepare) reuses them
    /// instead of walking the layout. Callers translating external partitions into row ranges
    /// can compute the boundaries once per file and share them across partitions.
    ///
    /// Takes precedence over [`with_split_by`](Self::with_split_by); boundaries outside the
    /// scan's row range are clamped during execution. Boundaries must be strictly increasing.
    pub fn with_natural_splits(mut self, boundaries: Arc<[u64]>) -> Self {
        debug_assert!(
            boundaries.windows(2).all(|w| w[0] < w[1]),
            "natural split boundaries must be strictly increasing"
        );
        self.natural_splits = Some(boundaries);
        self
    }

    /// Compute the full-file natural split boundaries for the fields referenced by this scan's
    /// projection and filter, ignoring any configured row range.
    ///
    /// These are the boundaries [`prepare`](Self::prepare) derives for a whole-file scan; hand
    /// them back via [`with_natural_splits`](Self::with_natural_splits) to skip the layout walk
    /// in `prepare`.
    pub fn full_file_splits(&self) -> VortexResult<Vec<u64>> {
        let field_mask = referenced_field_masks(&self.projection, self.filter.as_ref())?;
        self.split_by.splits(
            self.layout_reader.as_ref(),
            &(0..self.layout_reader.row_count()),
            &field_mask,
        )
    }

    /// Returns the per-worker row-split concurrency.
    pub fn concurrency(&self) -> usize {
        self.concurrency.per_worker
    }

    /// Returns the most row splits in progress at once, in all, if a bound is set.
    pub fn max_splits_in_flight(&self) -> Option<NonZeroUsize> {
        self.concurrency.max
    }

    /// The number of row splits to make progress on concurrently per-thread.
    ///
    /// Values less than 1 are clamped to 1.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency.per_worker = concurrency.max(1);
        self
    }

    /// Bound the row splits in progress at once to `max` in all, whatever the per-worker
    /// concurrency and the machine's core count. `None` removes the bound. A filtered, limited
    /// scan may hold one more trimmed array per split while it is mapped.
    ///
    /// Each split in progress holds the decoded chunks of every column it overlaps, so a scan
    /// that runs alongside others, such as one task of several on a machine, can set this to
    /// reduce memory held by concurrent decoding. This does not cap total memory or I/O read-ahead.
    pub fn with_some_max_splits_in_flight(mut self, max: Option<NonZeroUsize>) -> Self {
        self.concurrency.max = max;
        self
    }

    /// Adds the resource usage of this scan to `usage`.
    ///
    /// The caller owns the scope. Share one value across scans to get the total of a partition or
    /// a query. A prepared [`RepeatedScan`] adds every execution to the same value.
    pub fn with_usage(self, usage: Arc<ScanUsage>) -> Self {
        self.with_some_usage(Some(usage))
    }

    /// Sets or clears the resource usage that this scan adds to.
    pub fn with_some_usage(mut self, usage: Option<Arc<ScanUsage>>) -> Self {
        self.usage = usage;
        self
    }

    /// Registers scan counters in `metrics`.
    ///
    /// Each call registers new counters. For many scans, register once with [`ScanMetrics::new`]
    /// and use [`Self::with_scan_metrics`].
    pub fn with_metrics_registry(self, metrics: Arc<dyn MetricsRegistry>) -> Self {
        self.with_some_metrics_registry(Some(metrics))
    }

    /// Registers scan counters in `metrics`, or clears them.
    pub fn with_some_metrics_registry(self, metrics: Option<Arc<dyn MetricsRegistry>>) -> Self {
        self.with_some_scan_metrics(metrics.as_deref().map(ScanMetrics::new))
    }

    /// Uses shared registry counters without new registry entries.
    pub fn with_scan_metrics(self, metrics: ScanMetrics) -> Self {
        self.with_some_scan_metrics(Some(metrics))
    }

    /// Sets or clears shared registry counters.
    pub fn with_some_scan_metrics(mut self, metrics: Option<ScanMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Add or clear the maximum number of rows returned after filtering.
    ///
    /// A prepared [`RepeatedScan`] applies the limit to each of its executions independently.
    pub fn with_some_limit(mut self, limit: Option<u64>) -> Self {
        self.limit = limit.map(ScanLimit::PerExecution);
        self
    }

    /// Set the maximum number of rows returned after filtering.
    ///
    /// A prepared [`RepeatedScan`] applies the limit to each of its executions independently.
    pub fn with_limit(self, limit: u64) -> Self {
        self.with_some_limit(Some(limit))
    }

    /// Draw rows from a budget shared with sibling partitions instead of a limit of its own.
    pub(crate) fn with_shared_limit(mut self, limit: RowLimit) -> Self {
        self.limit = Some(ScanLimit::Shared(limit));
        self
    }

    /// The [`DType`] returned by the scan, after applying the projection.
    pub fn dtype(&self) -> VortexResult<DType> {
        Ok(self.projection.dtype().clone())
    }

    /// The session used by the scan.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Map each split of the scan. The function will be run on the spawned task.
    pub fn map<B: 'static>(
        self,
        map_fn: impl Fn(A) -> VortexResult<B> + 'static + Send + Sync,
    ) -> ScanBuilder<B> {
        let old_map_fn = self.map_fn;
        ScanBuilder {
            session: self.session,
            scope: self.scope,
            layout_reader: self.layout_reader,
            projection: self.projection,
            filter: self.filter,
            ordered: self.ordered,
            row_range: self.row_range,
            selection: self.selection,
            split_by: self.split_by,
            natural_splits: self.natural_splits,
            split_boundary_budget: self.split_boundary_budget,
            concurrency: self.concurrency,
            usage: self.usage,
            metrics: self.metrics,
            limit: self.limit,
            row_offset: self.row_offset,
            map_fn: Arc::new(move |a| old_map_fn(a).and_then(&map_fn)),
            has_map: true,
        }
    }

    /// Rewrite range comparisons in the filter into betweens, compute split ranges, and return an
    /// executable repeated scan.
    pub fn prepare(self) -> VortexResult<RepeatedScan<A>> {
        // Validate split configuration before selecting the range strategy so empty row ranges,
        // sparse selections, and natural splits fail consistently with full scans.
        self.split_by.validate()?;

        let dtype = self.dtype()?;

        // Spin up the root layout reader, and wrap it in a FilterLayoutReader to perform
        // conjunction splitting if a filter is provided.
        let mut layout_reader = self.layout_reader;

        // Enrich the layout reader to support RowIdx expressions if scan uses #row_idx.
        // Note that this is applied below the filter layout reader since it can perform
        // better over individual conjunctions.
        let mut found_row_idx = self.projection.contains::<RowIdx>()?;
        if !found_row_idx && let Some(filter) = self.filter.as_ref() {
            found_row_idx = filter.contains::<RowIdx>()?;
        }
        if found_row_idx {
            layout_reader = Arc::new(RowIdxLayoutReader::new(
                self.row_offset,
                layout_reader,
                self.session.clone(),
            ));
        }

        let bound_projection = self.projection;
        let bound_filter = if self.session.stats().has_rewrite_for(Between.id()) {
            self.filter.map(find_between).transpose()?
        } else {
            self.filter
        };

        // Compute the row splits of the scan.
        let splits = if let Some(ranges) =
            attempt_split_ranges(&self.selection, self.row_range.as_ref())
        {
            PlanningMetrics::record(&self.session, PlanningEvent::SparsePath, 1);
            Splits::Ranges(ranges)
        } else if let Some(boundaries) = self.natural_splits {
            // Caller-supplied full-file boundaries; execution clamps them to the row range.
            PlanningMetrics::record(&self.session, PlanningEvent::PrecomputedPath, 1);
            Splits::Natural(boundaries)
        } else {
            PlanningMetrics::record(&self.session, PlanningEvent::NativePath, 1);
            let scope = PlanningScope::new(&self.session, PlanningStage::FieldMasks);
            let field_mask = scope.finish(referenced_field_masks(
                &bound_projection,
                bound_filter.as_ref(),
            ))?;
            let split_range = self
                .row_range
                .clone()
                .unwrap_or_else(|| 0..layout_reader.row_count());
            let scope = PlanningScope::new(&self.session, PlanningStage::NativeSplits);
            let boundaries = scope.finish(if let Some(budget) = self.split_boundary_budget {
                self.split_by
                    .splits_bounded(layout_reader.as_ref(), &split_range, &field_mask, budget)
                    .map_err(|err| match err {
                        BoundedSplitError::BudgetExceeded => {
                            PlanningMetrics::record(&self.session, PlanningEvent::BudgetRefusal, 1);
                            vortex_err!("native split boundary budget exceeded")
                        }
                        BoundedSplitError::InvalidInput(err) | BoundedSplitError::Layout(err) => {
                            err
                        }
                    })
            } else {
                self.split_by
                    .splits(layout_reader.as_ref(), &split_range, &field_mask)
            })?;
            PlanningMetrics::record(
                &self.session,
                PlanningEvent::Boundaries,
                boundaries.len() as u64,
            );
            PlanningMetrics::record(
                &self.session,
                PlanningEvent::BoundaryBytes,
                (boundaries.len() as u64).saturating_mul(8),
            );
            Splits::Natural(boundaries.into())
        };

        Ok(RepeatedScan::new(
            self.session.clone(),
            layout_reader,
            bound_projection,
            bound_filter,
            self.ordered,
            self.row_range,
            self.selection,
            splits,
            self.concurrency,
            self.map_fn,
            self.usage,
            self.metrics,
            self.limit,
            dtype,
        ))
    }

    /// Constructs a task per row split of the scan, returned as a vector of futures.
    ///
    /// Scans with row limits must use [`Self::into_stream`] or [`Self::into_iter`] so the scan
    /// can coordinate the limit across splits.
    pub fn build(self) -> VortexResult<ScanTasks<A>> {
        self.prepare()?.execute(None)
    }

    /// Returns a [`Stream`] with tasks spawned onto the session's runtime handle.
    ///
    /// Preparation and initial stream construction begin on the first poll. Errors from either
    /// step are returned as the stream's next item.
    pub fn into_stream(
        self,
    ) -> VortexResult<impl Stream<Item = VortexResult<A>> + Send + 'static + use<A>> {
        Ok(LazyScanStream::new(self))
    }

    /// Returns an [`Iterator`] using the session's runtime.
    pub fn into_iter<B: BlockingRuntime>(
        self,
        runtime: &B,
    ) -> VortexResult<impl Iterator<Item = VortexResult<A>> + 'static> {
        let stream = self.into_stream()?;
        Ok(runtime.block_on_stream(stream))
    }
}

enum LazyScanState<A: 'static + Send> {
    Builder(Option<Box<ScanBuilder<A>>>),
    Preparing(Task<VortexResult<BoxStream<'static, VortexResult<A>>>>),
    Stream(BoxStream<'static, VortexResult<A>>),
    Error(Option<vortex_error::VortexError>),
}

struct LazyScanStream<A: 'static + Send> {
    state: LazyScanState<A>,
}

impl<A: 'static + Send> LazyScanStream<A> {
    fn new(builder: ScanBuilder<A>) -> Self {
        Self {
            state: LazyScanState::Builder(Some(Box::new(builder))),
        }
    }
}

impl<A: 'static + Send> Unpin for LazyScanStream<A> {}

impl<A: 'static + Send> Stream for LazyScanStream<A> {
    type Item = VortexResult<A>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            match &mut self.state {
                LazyScanState::Builder(builder) => {
                    let builder = builder.take().vortex_expect("polled after completion");
                    let handle = builder.session.handle();
                    if builder.layout_reader.is_resident()
                        && builder
                            .session
                            .get::<crate::ScanPreparationOptions>()
                            .enabled
                    {
                        self.state =
                            match builder.prepare().and_then(|scan| scan.execute_stream(None)) {
                                Ok(stream) => LazyScanState::Stream(stream),
                                Err(err) => LazyScanState::Error(Some(err)),
                            };
                    } else {
                        self.state = LazyScanState::Preparing(
                            handle.spawn_cpu(move || builder.prepare()?.execute_stream(None)),
                        );
                    }
                }
                LazyScanState::Preparing(task) => match ready!(Pin::new(task).poll(cx)) {
                    Ok(stream) => self.state = LazyScanState::Stream(stream),
                    Err(err) => self.state = LazyScanState::Error(Some(err)),
                },
                LazyScanState::Stream(stream) => return stream.as_mut().poll_next(cx),
                LazyScanState::Error(err) => return Poll::Ready(err.take().map(Err)),
            }
        }
    }
}

/// Compute masks of field paths referenced by the projection and filter in the scan.
///
/// Projection and filter must be pre-simplified and bound against the scan dtype.
pub fn referenced_field_masks(
    projection: &BoundExpression,
    filter: Option<&BoundExpression>,
) -> VortexResult<Vec<FieldMask>> {
    let mut field_paths = referenced_field_paths(projection)?;
    if let Some(filter) = filter {
        field_paths.extend(referenced_field_paths(filter)?);
    }
    Ok(field_paths
        .into_iter()
        .map(|path| {
            if path.is_root() {
                FieldMask::All
            } else {
                FieldMask::Prefix(path)
            }
        })
        .collect_vec())
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::task::Context;
    use std::task::Poll;
    use std::time::Duration;

    use futures::Stream;
    use futures::StreamExt;
    use futures::TryStreamExt;
    use futures::task::noop_waker_ref;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_expr::BoundExpression;
    use vortex_expr::ExactBoundExpr;
    use vortex_expr::and;
    use vortex_expr::col;
    use vortex_expr::eq;
    use vortex_expr::get_item;
    use vortex_expr::gt_eq;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::root;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_functions::expr::between;
    use vortex_io::runtime::BlockingRuntime;
    use vortex_io::runtime::current::CurrentThreadRuntime;
    use vortex_io::runtime::single::SingleThreadRuntime;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_metrics::DefaultMetricsRegistry;
    use vortex_metrics::MetricValue;
    use vortex_metrics::MetricsRegistry;
    use vortex_scan::selection::Selection;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;
    use vortex_session::VortexSession;

    use super::ScanBuilder;
    use super::referenced_field_masks;
    use crate::ArrayFuture;
    use crate::LayoutReader;
    use crate::LayoutStrategy;
    use crate::RowSplits;
    use crate::SplitRange;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::layouts::row_idx::row_idx;
    use crate::layouts::struct_::writer::StructStrategy;
    use crate::scan::limit::RowLimit;
    use crate::scan::planning_metrics::PlanningMetrics;
    use crate::scan::split_by::SplitBy;
    use crate::scan::test::SCAN_SESSION;
    use crate::scan::test::TestLayoutReader;
    use crate::scan::test::collect_scan_values;
    use crate::scan::test::drain_runtime;
    use crate::scan::test::keep_all;
    use crate::scan::test::keep_odd;
    use crate::scan::test::new_session;
    use crate::scan::test::session_with_handle;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn nested_dtype() -> DType {
        DType::Struct(
            StructFields::from_iter([
                (
                    "a",
                    DType::Struct(
                        StructFields::from_iter([
                            ("1", DType::Primitive(PType::I32, Nullability::NonNullable)),
                            ("2", DType::Primitive(PType::I32, Nullability::NonNullable)),
                        ]),
                        Nullability::NonNullable,
                    ),
                ),
                ("b", DType::Primitive(PType::I32, Nullability::NonNullable)),
            ]),
            Nullability::NonNullable,
        )
    }

    #[test]
    fn bound_setters_preserve_identity() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let projection = eq(root(), lit(1_i32)).bind(&dtype)?;
        let filter = eq(root(), lit(2_i32)).bind(&dtype)?;
        let expected_projection = ExactBoundExpr(projection.clone());
        let expected_filter = ExactBoundExpr(filter.clone());
        let reader = Arc::new(CountingLayoutReader::new(Arc::new(AtomicUsize::new(0))));

        let builder = ScanBuilder::new(SCAN_SESSION.clone(), reader)
            .with_projection(projection)
            .with_filter(filter);

        assert_eq!(ExactBoundExpr(builder.projection), expected_projection);
        assert_eq!(builder.filter.map(ExactBoundExpr), Some(expected_filter));
        Ok(())
    }

    #[test]
    fn root_projection_produces_all_mask() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let projection = root().bind(&dtype)?;

        assert_eq!(referenced_field_masks(&projection, None)?, [FieldMask::All]);
        Ok(())
    }

    #[test]
    fn nested_projection_preserves_field_path_in_split_mask() -> VortexResult<()> {
        let dtype = nested_dtype();
        let projection = get_item("1", get_item("a", root())).bind(&dtype)?;
        let filter = eq(get_item("2", get_item("a", root())), lit(0_i32)).bind(&dtype)?;

        let field_masks = referenced_field_masks(&projection, Some(&filter))?;

        assert_eq!(field_masks.len(), 2);
        assert!(field_masks.contains(&FieldMask::Prefix(FieldPath::from_name("a").push("1"))));
        assert!(field_masks.contains(&FieldMask::Prefix(FieldPath::from_name("a").push("2"))));
        Ok(())
    }

    #[test]
    fn filter_path_covers_nested_projection_path() -> VortexResult<()> {
        let dtype = nested_dtype();
        let projection = get_item("1", get_item("a", root())).bind(&dtype)?;
        let filter = is_not_null(get_item("a", root())).bind(&dtype)?;

        let field_masks = referenced_field_masks(&projection, Some(&filter))?;

        assert_eq!(field_masks, [FieldMask::Prefix(FieldPath::from_name("a"))]);
        Ok(())
    }

    #[test]
    fn parent_projection_path_covers_nested_filter_path() -> VortexResult<()> {
        let dtype = nested_dtype();
        let projection = get_item("a", root()).bind(&dtype)?;
        let filter = is_not_null(get_item("1", get_item("a", root()))).bind(&dtype)?;

        let field_masks = referenced_field_masks(&projection, Some(&filter))?;

        assert_eq!(field_masks, [FieldMask::Prefix(FieldPath::from_name("a"))]);
        Ok(())
    }

    #[derive(Debug)]
    struct CountingLayoutReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        register_splits_calls: Arc<AtomicUsize>,
    }

    impl CountingLayoutReader {
        fn new(register_splits_calls: Arc<AtomicUsize>) -> Self {
            Self {
                name: Arc::from("counting"),
                dtype: DType::Primitive(PType::I32, Nullability::NonNullable),
                row_count: 1,
                register_splits_calls,
            }
        }
    }

    impl LayoutReader for CountingLayoutReader {
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn dtype(&self) -> &DType {
            &self.dtype
        }

        fn row_count(&self) -> u64 {
            self.row_count
        }

        fn register_splits(
            &self,
            _field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            self.register_splits_calls.fetch_add(1, Ordering::Relaxed);
            splits.push(split_range.root_row_range().end);
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: Mask,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test");
        }

        fn filter_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test");
        }

        fn projection_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            Ok(Box::pin(async move {
                unreachable!("scan should not be polled in this test")
            }))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn into_stream_is_lazy() {
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(CountingLayoutReader::new(Arc::clone(&calls)));

        let session = SCAN_SESSION.clone();

        let _stream = ScanBuilder::new(session, reader).into_stream().unwrap();

        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[derive(Debug)]
    struct SplittingLayoutReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        preparation_thread: Option<std::thread::ThreadId>,
        register_splits_calls: Arc<AtomicUsize>,
        blocking_projection: Option<BlockingProjection>,
    }

    #[derive(Debug)]
    struct BlockingProjection {
        started: mpsc::Sender<()>,
        gate: Arc<Mutex<()>>,
    }

    impl SplittingLayoutReader {
        fn new(register_splits_calls: Arc<AtomicUsize>) -> Self {
            Self {
                name: Arc::from("splitting"),
                dtype: DType::Primitive(PType::I32, Nullability::NonNullable),
                row_count: 4,
                preparation_thread: None,
                register_splits_calls,
                blocking_projection: None,
            }
        }

        fn with_blocking_projection(
            register_splits_calls: Arc<AtomicUsize>,
            gate: Arc<Mutex<()>>,
            started: mpsc::Sender<()>,
        ) -> Self {
            let mut reader = Self::new(register_splits_calls);
            reader.blocking_projection = Some(BlockingProjection { started, gate });
            reader
        }
    }

    impl LayoutReader for SplittingLayoutReader {
        fn is_resident(&self) -> bool {
            self.preparation_thread.is_some()
        }
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn dtype(&self) -> &DType {
            &self.dtype
        }

        fn row_count(&self) -> u64 {
            self.row_count
        }

        fn register_splits(
            &self,
            _field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            if let Some(thread) = self.preparation_thread {
                assert_eq!(std::thread::current().id(), thread);
            }
            self.register_splits_calls.fetch_add(1, Ordering::Relaxed);
            for split in (split_range.row_range().start + 1)..=split_range.row_range().end {
                splits.push(split_range.row_offset() + split);
            }
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            mask: Mask,
        ) -> VortexResult<MaskFuture> {
            Ok(MaskFuture::ready(mask))
        }

        fn filter_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            mask: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            Ok(mask)
        }

        fn projection_evaluation(
            &self,
            row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            if let Some(blocking_projection) = &self.blocking_projection {
                blocking_projection
                    .started
                    .send(())
                    .map_err(|_| vortex_err!("test projection-start receiver dropped"))?;
                let _guard = blocking_projection.gate.lock();
            }

            let start = usize::try_from(row_range.start)
                .map_err(|_| vortex_err!("row_range.start must fit in usize"))?;
            let end = usize::try_from(row_range.end)
                .map_err(|_| vortex_err!("row_range.end must fit in usize"))?;

            let values: VortexResult<Vec<i32>> = (start..end)
                .map(|v| i32::try_from(v).map_err(|_| vortex_err!("split value must fit in i32")))
                .collect();

            let array = PrimitiveArray::from_iter(values?).into_array();
            Ok(Box::pin(async move { Ok(array) }))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[rstest::rstest]
    #[case::resident(true)]
    #[case::ordinary(false)]
    fn resident_preparation_runs_inline_and_drop_cancels_split_tasks(
        #[case] resident: bool,
    ) -> VortexResult<()> {
        let calls = Arc::new(AtomicUsize::new(0));
        let mapped = Arc::new(AtomicUsize::new(0));
        let mut reader = SplittingLayoutReader::new(Arc::clone(&calls));
        reader.preparation_thread = resident.then(|| std::thread::current().id());
        let reader = Arc::new(reader);
        // SingleThreadRuntime's lazy abort handle detaches a spawn cancelled before its
        // handle is delivered (also on ordinary file scans). Exercise the FFI runtime.
        let runtime = CurrentThreadRuntime::new();
        let session = session_with_handle(runtime.handle());
        let count = Arc::clone(&mapped);
        let mut stream = ScanBuilder::new(
            session.clone(),
            Arc::<SplittingLayoutReader>::clone(&reader),
        )
        .map(move |array| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(array)
        })
        .into_stream()?;
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let waker = noop_waker_ref();
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
        assert_eq!(calls.load(Ordering::Relaxed), usize::from(resident));
        assert_eq!(mapped.load(Ordering::Relaxed), 0);
        drop(stream);
        // Drive the same runtime after cancellation; abandoned split mappers must not run.
        let chunks = ScanBuilder::new(session, reader)
            .with_row_range(1..3)
            .into_iter(&runtime)?
            .collect::<VortexResult<Vec<_>>>()?;
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = chunks
            .into_iter()
            .map(|array| {
                Ok(array
                    .execute::<PrimitiveArray>(&mut ctx)?
                    .into_buffer::<i32>()[0])
            })
            .collect::<VortexResult<Vec<_>>>()?;
        assert_eq!(values, [1, 2]);
        assert_eq!(mapped.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[test]
    fn into_stream_executes_after_prepare() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(SplittingLayoutReader::new(Arc::clone(&calls)));

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let stream = ScanBuilder::new(session, reader).into_stream()?;
        let mut iter = runtime.block_on_stream(stream);

        let mut values = Vec::new();
        for chunk in &mut iter {
            let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            values.extend(prim.into_buffer::<i32>().iter().copied());
        }

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(values.as_ref(), [0, 1, 2, 3]);

        Ok(())
    }

    #[test]
    fn supplied_natural_splits_skip_layout_walk() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(SplittingLayoutReader::new(Arc::clone(&calls)));

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let stream = ScanBuilder::new(session, reader)
            .with_natural_splits(vec![0u64, 2, 4].into())
            .with_row_range(1..4)
            .into_stream()?;
        let mut iter = runtime.block_on_stream(stream);

        let mut chunks = Vec::new();
        for chunk in &mut iter {
            let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            chunks.push(prim.into_buffer::<i32>().to_vec());
        }

        assert_eq!(calls.load(Ordering::Relaxed), 0);
        // Supplied full-file boundaries [0, 2, 4] clamped to rows 1..4.
        assert_eq!(chunks, [vec![1], vec![2, 3]]);

        Ok(())
    }

    #[rstest]
    #[case::eager(false)]
    #[case::filtered_limit(true)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn scan_constructs_tasks_off_the_poller(#[case] filtered: bool) -> VortexResult<()> {
        let gate = Arc::new(Mutex::new(()));
        let guard = gate.lock();
        let calls = Arc::new(AtomicUsize::new(0));
        let (started_send, started_recv) = mpsc::channel();
        let reader = Arc::new(SplittingLayoutReader::with_blocking_projection(
            Arc::clone(&calls),
            Arc::clone(&gate),
            started_send,
        ));

        let runtime = TokioRuntime::new(tokio::runtime::Handle::current());
        let session = session_with_handle(runtime.handle());
        let filter = is_not_null(root()).bind(reader.dtype())?;
        let builder = ScanBuilder::new(session, reader);
        let mut stream = if filtered {
            // Drive the prepared stream directly so its first poll must construct a split.
            builder
                .with_filter(filter)
                .with_limit(1)
                .prepare()?
                .execute_stream(None)?
        } else {
            builder.into_stream()?.boxed()
        };

        let (poll_send, poll_recv) = mpsc::channel();
        let (release_send, release_recv) = mpsc::channel();
        let join = std::thread::spawn(move || {
            let waker = noop_waker_ref();
            let mut cx = Context::from_waker(waker);
            let poll = Pin::new(&mut stream).poll_next(&mut cx);
            let _ = poll_send.send(matches!(poll, Poll::Pending));
            let _ = release_recv.recv();
        });

        let poll_result = poll_recv.recv_timeout(Duration::from_secs(1));
        let projection_started = started_recv.recv_timeout(Duration::from_secs(1));

        // Release the task and join its caller before reporting a failed assertion.
        drop(guard);
        let _ = release_send.send(());
        drop(join.join());

        assert!(
            poll_result.is_ok_and(|poll_pending| poll_pending),
            "first poll must return while scan task construction is blocked"
        );
        projection_started
            .map_err(|_| vortex_err!("stream construction did not begin in the background"))?;
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        Ok(())
    }

    #[tokio::test]
    async fn into_stream_reports_stream_construction_errors() -> VortexResult<()> {
        let range_start = i32::MAX as u64 + 1;
        let reader = Arc::new(SplittingLayoutReader::new(Arc::new(AtomicUsize::new(0))));
        let session = session_with_handle(TokioRuntime::current());
        let mut stream = ScanBuilder::new(session, reader)
            .with_row_range(range_start..range_start + 1)
            .into_stream()?;

        assert!(matches!(stream.next().await, Some(Err(_))));
        assert!(stream.next().await.is_none());

        Ok(())
    }

    #[rstest]
    #[case::limit_below_matches(8, keep_all, 3, &[0, 1, 2])]
    #[case::limit_zero(8, keep_all, 0, &[])]
    #[case::limit_exceeds_matches(8, keep_odd, 100, &[1, 3, 5, 7])]
    #[case::empty_input(0, keep_all, 3, &[])]
    fn filtered_limit_yields_expected_rows(
        #[case] row_count: u64,
        #[case] keep_row: fn(u64) -> bool,
        #[case] limit: u64,
        #[case] expected: &[i32],
    ) -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = Arc::new(
            TestLayoutReader::new(row_count)
                .with_split_size(2)
                .with_keep_row(keep_row),
        );
        let filter = root().bind(reader.dtype())?;

        let stream = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_limit(limit)
            .into_stream()?;
        let values = collect_scan_values(runtime.block_on_stream(stream))?;
        drain_runtime(&runtime);

        assert_eq!(values.as_slice(), expected);
        Ok(())
    }

    /// An ordered filtered limit takes rows in split order, so it returns the earliest matching
    /// rows even when later splits finish first.
    #[test]
    fn ordered_filtered_limit_returns_the_earliest_rows() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = Arc::new(TestLayoutReader::new(12).with_split_size(4));
        let filter = root().bind(reader.dtype())?;

        let stream = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_limit(6)
            .into_stream()?;
        let values = collect_scan_values(runtime.block_on_stream(stream))?;
        drain_runtime(&runtime);

        assert_eq!(values, [0, 1, 2, 3, 4, 5]);
        Ok(())
    }

    /// `map` applies to every emitted split, including the trimmed output of a filtered limit.
    #[rstest]
    #[case::unlimited(None, 8)]
    #[case::limited(Some(3), 3)]
    fn map_applies_to_every_emitted_split(
        #[case] limit: Option<u64>,
        #[case] expected_rows: usize,
    ) -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = Arc::new(TestLayoutReader::new(8).with_split_size(2));
        let filter = root().bind(reader.dtype())?;

        let rows = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_some_limit(limit)
            .map(|array| Ok(array.len()))
            .into_iter(&runtime)?
            .sum::<VortexResult<usize>>()?;
        drain_runtime(&runtime);

        assert_eq!(rows, expected_rows);
        Ok(())
    }

    #[rstest]
    #[case::filter_error(true, None)]
    #[case::filter_error_with_limit(true, Some(2))]
    #[case::projection_error(false, None)]
    #[case::projection_error_with_limit(false, Some(2))]
    fn errors_end_the_scan(
        #[case] fail_filter: bool,
        #[case] limit: Option<u64>,
    ) -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = TestLayoutReader::new(2).with_split_size(1);
        let reader = Arc::new(if fail_filter {
            reader.with_fail_first_filter()
        } else {
            reader.with_fail_first_projection()
        });
        let filter = root().bind(reader.dtype())?;
        let stream = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_some_limit(limit)
            .into_stream()?;
        let mut iter = runtime.block_on_stream(stream);

        assert!(matches!(iter.next(), Some(Err(_))));
        assert!(iter.next().is_none());
        drop(iter);
        drain_runtime(&runtime);
        Ok(())
    }

    #[test]
    fn full_file_splits_ignore_row_range() -> VortexResult<()> {
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(SplittingLayoutReader::new(Arc::clone(&calls)));

        let splits = ScanBuilder::new(SCAN_SESSION.clone(), reader)
            .with_row_range(1..3)
            .full_file_splits()?;

        assert_eq!(splits, [0, 1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn projection_errors_are_stream_items() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let projection_masks = Arc::new(Mutex::new(Vec::new()));
        let reader = Arc::new(
            TestLayoutReader::new(1)
                .with_projection_masks(Arc::clone(&projection_masks))
                .with_projection_error(),
        );
        let filter = root().bind(reader.dtype())?;
        let stream = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_limit(1)
            .into_stream()?;
        let mut iter = runtime.block_on_stream(stream);

        assert!(matches!(iter.next(), Some(Err(_))));
        assert!(iter.next().is_none());
        assert_eq!(projection_masks.lock().as_slice(), [1]);
        Ok(())
    }

    #[test]
    fn prepared_scan_limits_filtered_results() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = Arc::new(
            TestLayoutReader::new(8)
                .with_split_size(2)
                .with_keep_row(keep_odd),
        );
        let filter = root().bind(reader.dtype())?;

        let scan = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .with_limit(3)
            .prepare()?;
        let values = collect_scan_values(scan.execute_array_iter(None, &runtime)?)?;
        drain_runtime(&runtime);

        assert_eq!(values, [1, 3, 5]);
        Ok(())
    }

    #[test]
    fn scan_evaluates_filter_ranges_as_between() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        vortex_functions::initialize(&session);
        let filter_exprs = Arc::new(Mutex::new(Vec::new()));
        let dtype = nested_dtype();
        let reader = Arc::new(
            TestLayoutReader::new(4)
                .with_dtype(dtype.clone())
                .with_filter_exprs(Arc::clone(&filter_exprs)),
        );
        let filter = and(gt_eq(col("b"), lit(2_i32)), lt(col("b"), lit(5_i32))).bind(&dtype)?;

        let values = collect_scan_values(
            ScanBuilder::new(session, reader)
                .with_projection(col("b").bind(&dtype)?)
                .with_filter(filter)
                .into_array_iter(&runtime)?,
        )?;
        drain_runtime(&runtime);

        assert_eq!(values, [0, 1, 2, 3]);
        let expected = between(
            col("b"),
            lit(2_i32),
            lit(5_i32),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::Strict,
            },
        )
        .bind(&dtype)?;
        assert_eq!(filter_exprs.lock().as_slice(), [expected]);
        Ok(())
    }

    #[test]
    fn prepared_scan_split_futures_can_be_polled_in_reverse() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let projection_masks = Arc::new(Mutex::new(Vec::new()));
        let reader = Arc::new(
            TestLayoutReader::new(8)
                .with_split_size(2)
                .with_keep_row(keep_odd)
                .with_projection_masks(Arc::clone(&projection_masks)),
        );
        let filter = root().bind(reader.dtype())?;
        let scan = ScanBuilder::new(session, reader)
            .with_filter(filter)
            .prepare()?;
        let tasks = scan.execute(Some(1..7))?;
        assert!(projection_masks.lock().is_empty());

        let mut arrays = Vec::new();
        for task in tasks.into_iter().rev() {
            if let Some(array) = runtime.block_on(task)? {
                arrays.push(Ok(array));
            }
        }
        assert_eq!(collect_scan_values(arrays)?, [5, 3, 1]);
        Ok(())
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    fn prepared_scan_split_futures_reject_limits(#[case] shared: bool) -> VortexResult<()> {
        let reader = Arc::new(TestLayoutReader::new(8).with_split_size(2));
        let builder = ScanBuilder::new(SCAN_SESSION.clone(), reader);
        let builder = if shared {
            builder.with_shared_limit(RowLimit::new(1))
        } else {
            builder.with_limit(1)
        };

        assert!(builder.prepare()?.execute(None).is_err());
        Ok(())
    }

    #[derive(Debug)]
    struct BlockingSplitsLayoutReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        register_splits_calls: Arc<AtomicUsize>,
        gate: Arc<Mutex<()>>,
    }

    impl BlockingSplitsLayoutReader {
        fn new(gate: Arc<Mutex<()>>, register_splits_calls: Arc<AtomicUsize>) -> Self {
            Self {
                name: Arc::from("blocking-splits"),
                dtype: DType::Primitive(PType::I32, Nullability::NonNullable),
                row_count: 1,
                register_splits_calls,
                gate,
            }
        }
    }

    impl LayoutReader for BlockingSplitsLayoutReader {
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn dtype(&self) -> &DType {
            &self.dtype
        }

        fn row_count(&self) -> u64 {
            self.row_count
        }

        fn register_splits(
            &self,
            _field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            self.register_splits_calls.fetch_add(1, Ordering::Relaxed);
            let _guard = self.gate.lock();
            splits.push(split_range.root_row_range().end);
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: Mask,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test");
        }

        fn filter_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed for this test");
        }

        fn projection_evaluation(
            &self,
            _row_range: &Range<u64>,
            _expr: &BoundExpression,
            _mask: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            Ok(Box::pin(async move {
                unreachable!("scan should not be polled in this test")
            }))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn into_stream_first_poll_does_not_block() {
        let gate = Arc::new(Mutex::new(()));
        let guard = gate.lock();

        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(BlockingSplitsLayoutReader::new(
            Arc::clone(&gate),
            Arc::clone(&calls),
        ));

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let mut stream = ScanBuilder::new(session, reader).into_stream().unwrap();

        let (send, recv) = mpsc::channel::<bool>();
        let join = std::thread::spawn(move || {
            let waker = noop_waker_ref();
            let mut cx = Context::from_waker(waker);
            let poll = Pin::new(&mut stream).poll_next(&mut cx);
            let _ = send.send(matches!(poll, Poll::Pending));
        });

        let polled_pending = recv.recv_timeout(Duration::from_secs(1)).ok();

        // Always release the gate and join the thread so failures don't hang the test process.
        drop(guard);
        drop(join.join());

        let polled_pending = polled_pending.expect("poll_next blocked; expected quick return");
        assert!(
            polled_pending,
            "expected Poll::Pending while prepare is blocked"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        drop(runtime);
    }

    #[test]
    fn into_stream_with_row_range() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(SplittingLayoutReader::new(Arc::clone(&calls)));

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let stream = ScanBuilder::new(session, reader)
            .with_row_range(1..3)
            .into_stream()?;
        let mut iter = runtime.block_on_stream(stream);

        let mut values = Vec::new();
        for chunk in &mut iter {
            let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            values.extend(prim.into_buffer::<i32>().iter().copied());
        }

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(values.as_ref(), [1, 2]);

        Ok(())
    }

    #[test]
    fn prepare_rejects_zero_split_size_for_empty_range_and_sparse_selection() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let sparse_indices = StrictSortedBuffer::try_new(Buffer::from_iter([0u64, 2u64]))?;

        for split_by in [
            SplitBy::RowCount(0),
            SplitBy::LayoutSubSplitting { max_rows: 0 },
        ] {
            let empty_err = ScanBuilder::new(
                session.clone(),
                Arc::new(SplittingLayoutReader::new(Arc::new(AtomicUsize::new(0)))),
            )
            .with_row_range(0..0)
            .with_split_by(split_by)
            .prepare()
            .err()
            .expect("empty row range should reject zero split size");
            assert!(empty_err.to_string().contains("must be greater than zero"));

            let sparse_err = ScanBuilder::new(
                session.clone(),
                Arc::new(SplittingLayoutReader::new(Arc::new(AtomicUsize::new(0)))),
            )
            .with_selection(Selection::IncludeByIndex(sparse_indices.clone()))
            .with_split_by(split_by)
            .prepare()
            .err()
            .expect("sparse selection should reject zero split size");
            assert!(sparse_err.to_string().contains("must be greater than zero"));
        }

        Ok(())
    }

    #[test]
    fn bounded_scan_consumer_map_and_selection_precedence() -> VortexResult<()> {
        let calls = Arc::new(AtomicUsize::new(0));
        let make = || {
            ScanBuilder::new(
                SCAN_SESSION.clone(),
                Arc::new(SplittingLayoutReader::new(Arc::clone(&calls))),
            )
        };
        let error = make().with_split_boundary_budget(2).map(Ok).prepare();
        assert!(error.is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        make().with_split_boundary_budget(5).prepare()?;
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        make()
            .with_split_boundary_budget(0)
            .with_natural_splits(vec![0, 4].into())
            .prepare()?;
        make()
            .with_split_boundary_budget(0)
            .with_row_indices(StrictSortedBuffer::try_new(buffer![1u64, 3])?)
            .prepare()?;
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        Ok(())
    }

    #[tokio::test]
    async fn bounded_actual_struct_scan_nullable_filter_order_and_row_ids() -> VortexResult<()> {
        let session = new_session().with_tokio();
        let array = StructArray::from_fields(&[
            (
                "a",
                PrimitiveArray::from_option_iter([
                    Some(10i32),
                    Some(20),
                    Some(30),
                    Some(40),
                    None,
                    Some(60),
                ])
                .into_array(),
            ),
            (
                "b",
                PrimitiveArray::from_option_iter([
                    Some(1i32),
                    Some(1),
                    None,
                    Some(0),
                    Some(1),
                    Some(0),
                ])
                .into_array(),
            ),
            ("unused", buffer![9i32; 6].into_array()),
        ])?
        .into_array();
        let chunks = |n| {
            Arc::new(RepartitionStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                RepartitionWriterOptions {
                    block_size_minimum: 0,
                    block_len_multiple: n,
                    block_size_target: None,
                    canonicalize: true,
                },
            )) as Arc<dyn LayoutStrategy>
        };
        let strategy = StructStrategy::new(Arc::new(FlatLayoutStrategy::default()), chunks(2))
            .with_field_writer("b", chunks(3))
            .with_field_writer("unused", chunks(1));
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                array.to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await?;
        let reader =
            layout.new_reader("bounded".into(), segments, &session, &Default::default())?;
        let projection = get_item("a", root()).bind(reader.dtype())?;
        let filter = eq(get_item("b", root()), lit(1i32)).bind(reader.dtype())?;
        let masks = referenced_field_masks(&projection, Some(&filter))?;
        assert_eq!(masks.len(), 2);
        assert!(masks.contains(&FieldMask::Prefix(FieldPath::from_name("a"))));
        assert!(masks.contains(&FieldMask::Prefix(FieldPath::from_name("b"))));
        let baseline = SplitBy::Layout.splits(reader.as_ref(), &(1..6), &masks)?;
        assert_eq!(baseline, [1, 2, 3, 4, 6]);
        assert_eq!(
            SplitBy::Layout
                .splits_bounded(reader.as_ref(), &(1..6), &masks, 64)
                .unwrap(),
            baseline
        );
        assert!(
            SplitBy::Layout
                .splits_bounded(reader.as_ref(), &(1..6), &masks, 3)
                .is_err()
        );
        let expected = PrimitiveArray::from_option_iter([Some(20i32), None]).into_array();
        let mut ctx = session.create_execution_ctx();
        for budget in [None, Some(64)] {
            let mut builder = ScanBuilder::new(session.clone(), Arc::clone(&reader))
                .with_projection(projection.clone())
                .with_filter(filter.clone())
                .with_row_range(1..6)
                .with_row_offset(100);
            if let Some(budget) = budget {
                builder = builder.with_split_boundary_budget(budget);
            }
            let chunks = builder.into_stream()?.try_collect::<Vec<_>>().await?;
            let result = ChunkedArray::try_new(chunks, expected.dtype().clone())?;
            assert_arrays_eq!(result, expected, &mut ctx);
            let mut rows = ScanBuilder::new(session.clone(), Arc::clone(&reader))
                .with_projection(row_idx().bind(reader.dtype())?)
                .with_filter(filter.clone())
                .with_row_range(1..6)
                .with_row_offset(100);
            if let Some(budget) = budget {
                rows = rows.with_split_boundary_budget(budget);
            }
            let dtype = rows.dtype()?;
            let chunks = rows.into_stream()?.try_collect::<Vec<_>>().await?;
            assert_arrays_eq!(
                ChunkedArray::try_new(chunks, dtype)?,
                buffer![101u64, 104].into_array(),
                &mut ctx
            );
        }
        Ok(())
    }

    #[test]
    fn planning_attribution_actual_prepare_failure_then_retry() -> VortexResult<()> {
        let registry = DefaultMetricsRegistry::default();
        let session = new_session().with_some(PlanningMetrics::new(&registry));
        let calls = Arc::new(AtomicUsize::new(0));
        let make = || {
            ScanBuilder::new(
                session.clone(),
                Arc::new(SplittingLayoutReader::new(Arc::clone(&calls))),
            )
        };
        assert!(make().with_split_boundary_budget(1).prepare().is_err());
        for _ in 0..3 {
            make().with_split_boundary_budget(5).prepare()?;
        }
        make()
            .with_split_boundary_budget(0)
            .with_natural_splits(vec![0, 4].into())
            .prepare()?;
        make()
            .with_split_boundary_budget(0)
            .with_row_indices(StrictSortedBuffer::try_new(buffer![1u64, 3])?)
            .prepare()?;
        let snapshot = registry.snapshot();
        assert_eq!(snapshot.len(), 43);
        for (name, expected) in [
            ("planning.native_splits.attempts", 4),
            ("planning.native_splits.failure", 1),
            ("planning.native_splits.success", 3),
            ("planning.budget_refusal", 1),
            ("planning.precomputed_path", 1),
            ("planning.sparse_path", 1),
        ] {
            let metric = snapshot.iter().find(|m| m.name().as_ref() == name).unwrap();
            let MetricValue::Counter(counter) = metric.value() else {
                panic!("counter")
            };
            assert_eq!(counter.value(), expected, "{name}");
        }
        Ok(())
    }
}
