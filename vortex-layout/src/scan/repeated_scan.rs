// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::iter;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::task::Poll;

use futures::Future;
use futures::FutureExt;
use futures::Stream;
use futures::StreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::ready;
use futures::stream;
use futures::stream::BoxStream;
use itertools::Either;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::iter::ArrayIterator;
use vortex_array::iter::ArrayIteratorAdapter;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::stream::ArrayStream;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_expr::BoundExpression;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_scan::row_mask::RowMask;
use vortex_scan::selection::Selection;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::scan::filter::FilterExpr;
use crate::scan::limit::RowLimit;
use crate::scan::limit::ScanLimit;
use crate::scan::metrics::ScanMetrics;
use crate::scan::metrics::ScanRecorder;
use crate::scan::metrics::ScanUsage;
use crate::scan::splits::SplitRanges;
use crate::scan::splits::Splits;
use crate::scan::tasks::SplitFuture;
use crate::scan::tasks::TaskContext;
use crate::scan::tasks::split_exec;

/// A projected subset (by indices, range, and filter) of rows from a Vortex data source.
///
/// The method of this struct enable, possibly concurrent, scanning of multiple row ranges of this
/// data source.
pub struct RepeatedScan<A> {
    session: VortexSession,
    layout_reader: LayoutReaderRef,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    ordered: bool,
    /// Optionally read a subset of the rows in the file.
    row_range: Option<Range<u64>>,
    /// The selection mask to apply to the selected row range.
    selection: Arc<Selection>,
    /// The natural splits of the file.
    splits: Splits,
    /// How many splits to make progress on at once.
    concurrency: SplitConcurrency,
    /// Function to apply to each [`ArrayRef`] within the spawned split tasks.
    map_fn: MapFn<A>,
    /// Caller-owned usage that every execution adds to.
    usage: Option<Arc<ScanUsage>>,
    /// Registry counters that every execution adds to.
    metrics: Option<ScanMetrics>,
    /// Maximal number of rows to read (after filtering).
    limit: Option<ScanLimit>,
    /// The dtype of the projected arrays.
    dtype: DType,
}

/// Split tasks for one scan execution.
pub type ScanTasks<A> = Vec<BoxFuture<'static, VortexResult<Option<A>>>>;

/// A function applied to each projected split array.
type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

impl RepeatedScan<ArrayRef> {
    pub fn execute_array_iter<B: BlockingRuntime>(
        &self,
        row_range: Option<Range<u64>>,
        runtime: &B,
    ) -> VortexResult<impl ArrayIterator + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        let iter = runtime.block_on_stream(stream);
        Ok(ArrayIteratorAdapter::new(dtype, iter))
    }

    pub fn execute_array_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<impl ArrayStream + Send + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        Ok(ArrayStreamAdapter::new(dtype, stream))
    }
}

impl<A: 'static + Send> RepeatedScan<A> {
    /// Create split futures for an executor that schedules its own scan work.
    ///
    /// No tasks are spawned. Each future returns the mapped split, or `None` when its split is
    /// filtered out. The futures may be polled independently in any order.
    ///
    /// Scans with row limits must use [`Self::execute_stream`] so the scan can coordinate the
    /// limit across splits.
    pub fn execute(&self, row_range: Option<Range<u64>>) -> VortexResult<ScanTasks<A>> {
        if self.limit.is_some() {
            vortex_bail!("Split futures do not support row limits; use a scan stream or iterator");
        }
        self.check_row_range(row_range.as_ref())?;

        let ctx = self.task_context();
        let mut masks = self.split_masks(row_range).peekable();
        if masks.peek().is_some() && can_prune_file(&ctx)? {
            return Ok(Vec::new());
        }
        masks
            .map(|mask| Ok(map_split(split_exec(&ctx, mask)?, &self.map_fn)))
            .collect()
    }

    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn check_row_range(&self, row_range: Option<&Range<u64>>) -> VortexResult<()> {
        let Some(range) = row_range else {
            return Ok(());
        };
        let len = self.layout_reader.row_count();
        vortex_ensure!(range.start <= len);
        vortex_ensure!(range.end <= len);
        Ok(())
    }

    /// Constructor just to allow `scan_builder` to create a `RepeatedScan`.
    #[expect(
        clippy::too_many_arguments,
        reason = "all arguments are needed for scan construction"
    )]
    pub(crate) fn new(
        session: VortexSession,
        layout_reader: LayoutReaderRef,
        projection: BoundExpression,
        filter: Option<BoundExpression>,
        ordered: bool,
        row_range: Option<Range<u64>>,
        selection: Selection,
        splits: Splits,
        concurrency: SplitConcurrency,
        map_fn: MapFn<A>,
        usage: Option<Arc<ScanUsage>>,
        metrics: Option<ScanMetrics>,
        limit: Option<ScanLimit>,
        dtype: DType,
    ) -> Self {
        Self {
            session,
            layout_reader,
            projection,
            filter,
            ordered,
            row_range,
            selection: Arc::new(selection),
            splits,
            concurrency,
            map_fn,
            usage,
            metrics,
            limit,
            dtype,
        }
    }

    /// Each execution gets its own recorder, so file events count once for each execution.
    fn task_context(&self) -> Arc<TaskContext> {
        Arc::new(TaskContext {
            filter: self
                .filter
                .clone()
                .map(|filter| Arc::new(FilterExpr::new(filter))),
            reader: Arc::clone(&self.layout_reader),
            projection: self.projection.clone(),
            session: self.session.clone(),
            recorder: ScanRecorder::new(self.usage.clone(), self.metrics.clone()),
        })
    }

    fn split_ranges(&self, row_range: Option<Range<u64>>) -> SplitRanges {
        let selection_range: Option<Range<u64>> = match self.selection.as_ref() {
            Selection::IncludeByIndex(buf) if !buf.is_empty() => {
                Some(buf[0]..buf[buf.len() - 1] + 1)
            }
            Selection::IncludeRoaring(roaring) if !roaring.is_empty() => {
                Some(roaring.min().vortex_expect("empty")..roaring.max().vortex_expect("empty") + 1)
            }
            _ => None,
        };
        let row_range = intersect_ranges(self.row_range.as_ref(), row_range);
        let row_range = intersect_ranges(row_range.as_ref(), selection_range);

        self.splits.iter_ranges(row_range)
    }

    /// The non-empty row masks of the splits within `row_range`, in split order.
    fn split_masks(&self, row_range: Option<Range<u64>>) -> impl Iterator<Item = RowMask> + '_ {
        self.split_ranges(row_range)
            .filter_map(|range| selected_mask(&self.selection, &range))
    }

    /// Execute the scan over `row_range` as a stream of the mapped split arrays.
    ///
    /// Split tasks are constructed lazily as the stream is polled, so per-split construction
    /// errors are yielded by the stream. The stream ends after yielding its first error.
    pub fn execute_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        self.check_row_range(row_range.as_ref())?;
        let concurrency = self.concurrency.splits_in_flight();
        let handle = self.session.handle();
        let ordered = self.ordered;
        let limit = self.limit.as_ref().map(ScanLimit::budget);
        if limit.as_ref().is_some_and(RowLimit::is_exhausted) {
            return Ok(stream::empty().boxed());
        }
        let ctx = self.task_context();
        let mut ranges = self.split_ranges(row_range);
        let first_mask = ranges
            .by_ref()
            .find_map(|range| selected_mask(&self.selection, &range));
        let Some(first_mask) = first_mask else {
            return Ok(stream::empty().boxed());
        };
        if can_prune_file(&ctx)? {
            return Ok(stream::empty().boxed());
        }

        let map_fn = &self.map_fn;

        let arrays = match limit {
            // With a filter, a split's output row count is unknown until its filter has run.
            // Splits therefore filter and project ahead of the consumer, and the rows they
            // return are taken from the limit as they are emitted, discarding the excess. Split
            // tasks are built lazily so that no new splits start once the budget is spent. The
            // map function needs the trimmed arrays, so it runs in a second stage of CPU tasks.
            Some(limit) if ctx.filter.is_some() => {
                let gate = limit.clone();
                let selection = Arc::clone(&self.selection);
                let split_handle = handle.clone();
                let tasks = stream::iter(
                    iter::once(Either::Left(first_mask)).chain(ranges.map(Either::Right)),
                )
                .take_while(move |_| future::ready(!gate.is_exhausted()))
                .map(move |split| {
                    let ctx = Arc::clone(&ctx);
                    let selection = Arc::clone(&selection);
                    split_handle.spawn_nested(move |handle| async move {
                        let task = handle
                            .spawn_cpu(move || {
                                let Some(row_mask) =
                                    split.either(Some, |range| selected_mask(&selection, &range))
                                else {
                                    return Ok(None);
                                };
                                split_exec(&ctx, row_mask).map(Some)
                            })
                            .await?;
                        match task {
                            Some(task) => task.await,
                            None => Ok(None),
                        }
                    })
                });
                let map_fn = Arc::clone(map_fn);
                let arrays = buffer(tasks, ordered, concurrency)
                    .filter_map(|array| future::ready(array.transpose()))
                    .boxed();
                let session = self.session.clone();
                let mapped = limit_rows(arrays, limit).map(move |array| {
                    let map_fn = Arc::clone(&map_fn);
                    let session = session.clone();
                    handle.spawn_cpu(move || map_fn(array?.optimize_ctx(&session)?))
                });
                buffer(mapped, ordered, concurrency)
            }
            limit => {
                // Without a filter, selected row counts are exact, so any limit is reserved
                // lazily in split order. Pre-build up to one concurrency window of tasks so their
                // segment reads register up front for coalescing, and build remaining splits
                // lazily off the poller so huge row counts stay bounded to O(concurrency).
                let selection = Arc::clone(&self.selection);
                let mut pending_first = Some(first_mask);
                let mut masks = iter::from_fn(move || {
                    loop {
                        if limit.as_ref().is_some_and(RowLimit::is_exhausted) {
                            return None;
                        }
                        let row_mask = match pending_first.take() {
                            Some(mask) => mask,
                            None => {
                                let range = ranges.next()?;
                                let Some(mask) = selected_mask(&selection, &range) else {
                                    continue;
                                };
                                mask
                            }
                        };
                        let row_mask = match &limit {
                            Some(limit) => {
                                let mask = limit.limit(row_mask.mask().clone());
                                if mask.all_false() {
                                    return None;
                                }
                                RowMask::new(row_mask.row_range().start, mask)
                            }
                            None => row_mask,
                        };
                        return Some(row_mask);
                    }
                });

                let mut initial_tasks = Vec::with_capacity(concurrency.min(64));
                let mut construction_failed = false;
                for row_mask in masks.by_ref().take(concurrency) {
                    match split_exec(&ctx, row_mask) {
                        Ok(task) => initial_tasks.push(map_split(task, map_fn)),
                        Err(err) => {
                            initial_tasks.push(future::ready(Err(err)).boxed());
                            construction_failed = true;
                            break;
                        }
                    }
                }

                let map_fn = Arc::clone(map_fn);
                let remaining = (!construction_failed)
                    .then_some(masks)
                    .into_iter()
                    .flatten()
                    .map(Either::Right);
                let tasks = stream::iter(
                    initial_tasks.into_iter().map(Either::Left).chain(remaining),
                )
                .map(move |split| match split {
                    Either::Left(task) => handle.spawn(task),
                    Either::Right(row_mask) => {
                        let ctx = Arc::clone(&ctx);
                        let map_fn = Arc::clone(&map_fn);
                        handle.spawn_nested(move |handle| async move {
                            let task = handle.spawn_cpu(move || split_exec(&ctx, row_mask)).await?;
                            task.await?.map(|array| map_fn(array)).transpose()
                        })
                    }
                });
                buffer(tasks, ordered, concurrency)
                    .filter_map(|array| future::ready(array.transpose()))
                    .boxed()
            }
        };

        Ok(stop_on_error(arrays))
    }
}

/// This function returns `None` if the selection excludes every row in `range`.
fn selected_mask(selection: &Selection, range: &Range<u64>) -> Option<RowMask> {
    let mask = selection.row_mask(range);
    (!mask.mask().all_false()).then_some(mask)
}

fn can_prune_file(ctx: &TaskContext) -> VortexResult<bool> {
    ctx.count::<true>(ScanRecorder::attempt_file_scan);
    if let Some(filter) = &ctx.filter
        && can_prune_conjuncts(filter, ctx.reader.as_ref())?
    {
        ctx.count::<true>(ScanRecorder::prune_file);
        return Ok(true);
    }
    Ok(false)
}

/// Apply `map_fn` to a split's array within the split's task.
fn map_split<A: 'static + Send>(
    task: SplitFuture,
    map_fn: &MapFn<A>,
) -> BoxFuture<'static, VortexResult<Option<A>>> {
    let map_fn = Arc::clone(map_fn);
    task.map(move |array| array?.map(|array| map_fn(array)).transpose())
        .boxed()
}

/// Trim arrays to the budget and drop upstream work as soon as it is exhausted.
fn limit_rows(
    arrays: BoxStream<'static, VortexResult<ArrayRef>>,
    limit: RowLimit,
) -> BoxStream<'static, VortexResult<ArrayRef>> {
    let mut arrays = Some(arrays);
    stream::poll_fn(move |cx| {
        loop {
            if limit.is_exhausted() {
                arrays = None;
            }
            let Some(stream) = arrays.as_mut() else {
                return Poll::Ready(None);
            };
            let array = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(array)) => array,
                end => {
                    arrays = None;
                    return Poll::Ready(end);
                }
            };
            let granted = limit.take(array.len());
            if limit.is_exhausted() {
                arrays = None;
            }
            if granted != 0 {
                return Poll::Ready(Some(if granted < array.len() {
                    array.slice(0..granted)
                } else {
                    Ok(array)
                }));
            }
        }
    })
    .boxed()
}

/// Yield the first error and drop upstream without polling it again.
fn stop_on_error<T: Send + 'static>(
    stream: BoxStream<'static, VortexResult<T>>,
) -> BoxStream<'static, VortexResult<T>> {
    let mut stream = Some(stream);
    stream::poll_fn(move |cx| {
        let Some(input) = stream.as_mut() else {
            return Poll::Ready(None);
        };
        let item = ready!(input.poll_next_unpin(cx));
        if !matches!(item, Some(Ok(_))) {
            stream = None;
        }
        Poll::Ready(item)
    })
    .boxed()
}

/// How many splits a scan makes progress on at once: `per_worker` for each worker thread, as
/// [`get_available_parallelism`] counts them, and at most `max` in all when that is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitConcurrency {
    pub(crate) per_worker: usize,
    pub(crate) max: Option<NonZeroUsize>,
}

impl SplitConcurrency {
    fn splits_in_flight(self) -> usize {
        let scaled = self
            .per_worker
            .saturating_mul(get_available_parallelism().unwrap_or(1));
        self.max.map_or(scaled, |max| scaled.min(max.get()))
    }
}

/// Run up to `concurrency` futures of `tasks` at once, in order when `ordered` is set.
fn buffer<T: Send + 'static>(
    tasks: impl Stream<Item = impl Future<Output = T> + Send + 'static> + Send + 'static,
    ordered: bool,
    concurrency: usize,
) -> BoxStream<'static, T> {
    if ordered {
        tasks.buffered(concurrency).boxed()
    } else {
        tasks.buffer_unordered(concurrency).boxed()
    }
}

fn intersect_ranges(left: Option<&Range<u64>>, right: Option<Range<u64>>) -> Option<Range<u64>> {
    match (left, right) {
        (None, None) => None,
        (None, Some(r)) => Some(r),
        (Some(l), None) => Some(l.clone()),
        (Some(l), Some(r)) => Some(cmp::max(l.start, r.start)..cmp::min(l.end, r.end)),
    }
}

fn can_prune_conjuncts(filter: &FilterExpr, reader: &dyn LayoutReader) -> VortexResult<bool> {
    // Per original conjunct: a unit is prunable wherever any of its members is.
    for conjunct in (0..filter.conjuncts().len()).flat_map(|idx| filter.members(idx)) {
        if reader.can_prune_file(conjunct)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Poll;

    use futures::FutureExt;
    use futures::StreamExt;
    use futures::TryStreamExt;
    use futures::stream;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::StructFields;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_error::vortex_err;
    use vortex_expr::BoundExpression;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_mask::Mask;

    use super::SplitConcurrency;
    use super::limit_rows;
    use super::stop_on_error;
    use crate::ArrayFuture;
    use crate::LayoutReader;
    use crate::RowSplits;
    use crate::SplitRange;
    use crate::scan::limit::RowLimit;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::scan::split_by::SplitBy;
    use crate::scan::test::session_with_handle;

    #[test]
    fn split_cap_handles_oversized_per_worker_concurrency() {
        let concurrency = SplitConcurrency {
            per_worker: usize::MAX,
            max: NonZeroUsize::new(1),
        };
        assert_eq!(concurrency.splits_in_flight(), 1);
    }

    #[rstest]
    #[case::whole_array(4)]
    #[case::trimmed_array(2)]
    fn limit_ends_before_pending_work(#[case] rows: usize) -> VortexResult<()> {
        let array = PrimitiveArray::from_iter(0..4i32).into_array();
        let alive = Arc::new(());
        let dropped = Arc::downgrade(&alive);
        let pending = stream::poll_fn(move |_| {
            let _ = &alive;
            Poll::Pending
        });
        let arrays = stream::iter([Ok(array)]).chain(pending).boxed();
        let mut limited = limit_rows(arrays, RowLimit::new(rows as u64));

        let array = limited
            .next()
            .now_or_never()
            .expect("ready")
            .expect("array")?;
        assert_eq!(array.len(), rows);
        assert!(dropped.upgrade().is_none());
        assert!(matches!(limited.next().now_or_never(), Some(None)));
        Ok(())
    }

    #[test]
    fn exhausted_shared_limit_ends_before_pending_work() {
        let limit = RowLimit::new(1);
        let mut limited = limit_rows(stream::pending().boxed(), limit.clone());
        assert!(limited.next().now_or_never().is_none());

        assert_eq!(limit.take(1), 1);
        assert!(matches!(limited.next().now_or_never(), Some(None)));
    }

    #[test]
    fn zero_limit_does_not_poll_input() {
        let arrays = stream::poll_fn(|_| panic!("zero limit must not poll input")).boxed();
        let mut limited = limit_rows(arrays, RowLimit::new(0));
        assert!(matches!(limited.next().now_or_never(), Some(None)));
    }

    #[test]
    fn error_ends_before_pending_work() {
        let arrays = stream::iter([Err::<(), _>(vortex_err!("scan failed"))])
            .chain(stream::pending())
            .boxed();
        let mut stream = stop_on_error(arrays);

        assert!(matches!(stream.next().now_or_never(), Some(Some(Err(_)))));
        assert!(matches!(stream.next().now_or_never(), Some(None)));
    }

    struct CountingEmptyStructReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        fail_at_start: Option<u64>,
        projection_calls: Arc<AtomicUsize>,
    }

    impl CountingEmptyStructReader {
        fn new(
            row_count: u64,
            fail_at_start: Option<u64>,
            projection_calls: Arc<AtomicUsize>,
        ) -> Self {
            Self {
                name: Arc::from("counting-empty-struct"),
                dtype: DType::Struct(StructFields::empty(), Nullability::NonNullable),
                row_count,
                fail_at_start,
                projection_calls,
            }
        }
    }

    impl LayoutReader for CountingEmptyStructReader {
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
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
            splits.push(split_range.root_row_range().end);
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            mask: Mask,
        ) -> VortexResult<MaskFuture> {
            Ok(MaskFuture::ready(mask))
        }

        fn filter_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            mask: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            Ok(mask)
        }

        fn projection_evaluation(
            &self,
            row_range: &Range<u64>,
            _: &BoundExpression,
            mask: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            self.projection_calls.fetch_add(1, Ordering::Relaxed);
            if self.fail_at_start == Some(row_range.start) {
                vortex_bail!("split construction failed at {}", row_range.start);
            }
            Ok(Box::pin(async move {
                let mask = mask.await?;
                Ok(StructArray::try_new_with_dtype(
                    vec![],
                    StructFields::empty(),
                    mask.true_count(),
                    Validity::NonNullable,
                )?
                .into_array())
            }))
        }
    }

    #[tokio::test]
    async fn huge_scan_bounds_constructed_split_tasks() -> VortexResult<()> {
        const HUGE_ROWS: u64 = 850_000_000_000;
        let session = session_with_handle(TokioRuntime::current());
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(CountingEmptyStructReader::new(
            HUGE_ROWS,
            None,
            Arc::clone(&calls),
        ));

        let batches: Vec<_> = ScanBuilder::new(session.clone(), Arc::clone(&reader) as _)
            .with_some_max_splits_in_flight(NonZeroUsize::new(2))
            .prepare()?
            .execute_stream(None)?
            .take(3)
            .try_collect()
            .await?;
        assert_eq!(batches.len(), 3);
        let constructed = calls.load(Ordering::Relaxed);
        assert!(
            constructed <= 6,
            "expected bounded lazy split construction, got {constructed}"
        );

        calls.store(0, Ordering::Relaxed);
        let batches: Vec<_> = ScanBuilder::new(session.clone(), Arc::clone(&reader) as _)
            .with_some_max_splits_in_flight(NonZeroUsize::new(2))
            .with_limit(250_000)
            .prepare()?
            .execute_stream(None)?
            .try_collect()
            .await?;
        let lens: Vec<_> = batches.iter().map(|array| array.len()).collect();
        assert_eq!(lens, vec![100_000, 100_000, 50_000]);
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        calls.store(0, Ordering::Relaxed);
        let batches: Vec<_> = ScanBuilder::new(session, reader)
            .with_some_max_splits_in_flight(NonZeroUsize::new(2))
            .with_limit(5)
            .prepare()?
            .execute_stream(None)?
            .try_collect()
            .await?;
        let lens: Vec<_> = batches.iter().map(|array| array.len()).collect();
        assert_eq!(lens, vec![5]);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        Ok(())
    }

    #[rstest]
    #[case::beyond_initial_window(1)]
    #[case::within_initial_window(4)]
    #[tokio::test]
    async fn split_construction_error_streams_consistently(
        #[case] max_in_flight: usize,
    ) -> VortexResult<()> {
        let session = session_with_handle(TokioRuntime::current());
        let calls = Arc::new(AtomicUsize::new(0));
        let reader = Arc::new(CountingEmptyStructReader::new(
            4,
            Some(2),
            Arc::clone(&calls),
        ));

        let mut stream = ScanBuilder::new(session, reader)
            .with_split_by(SplitBy::RowCount(1))
            .with_some_max_splits_in_flight(NonZeroUsize::new(max_in_flight))
            .prepare()?
            .execute_stream(None)?;

        assert_eq!(stream.next().await.transpose()?.map(|a| a.len()), Some(1));
        assert_eq!(stream.next().await.transpose()?.map(|a| a.len()), Some(1));
        let err = stream
            .next()
            .await
            .expect("expected error on third split")
            .expect_err("third split should fail");
        assert!(err.to_string().contains("failed at 2"), "{err}");
        assert!(stream.next().await.is_none());
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        Ok(())
    }
}
