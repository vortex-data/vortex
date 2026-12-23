// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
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
use itertools::Itertools;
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
    selection: Selection,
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
        self.execute_array_iter_with_selection(row_range, Selection::All, runtime)
    }

    /// Execute the scan with an additional per-execution [`Selection`] intersected with any
    /// selection configured when preparing this scan.
    pub fn execute_array_iter_with_selection<B: BlockingRuntime>(
        &self,
        row_range: Option<Range<u64>>,
        selection: Selection,
        runtime: &B,
    ) -> VortexResult<impl ArrayIterator + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream_with_selection(row_range, selection)?;
        let iter = runtime.block_on_stream(stream);
        Ok(ArrayIteratorAdapter::new(dtype, iter))
    }

    pub fn execute_array_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<impl ArrayStream + Send + 'static> {
        self.execute_array_stream_with_selection(row_range, Selection::All)
    }

    /// Execute the scan as an [`ArrayStream`] with an additional per-execution [`Selection`]
    /// intersected with any selection configured when preparing this scan.
    pub fn execute_array_stream_with_selection(
        &self,
        row_range: Option<Range<u64>>,
        selection: Selection,
    ) -> VortexResult<impl ArrayStream + Send + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream_with_selection(row_range, selection)?;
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
        self.execute_with_selection(row_range, Selection::All)
    }

    /// Create split futures restricted to `row_range` and `selection`.
    ///
    /// `selection` is intersected with any selection configured when preparing this scan, reusing
    /// the prepared layout reader and natural splits without re-walking the layout tree.
    ///
    /// Scans with row limits must use [`Self::execute_stream_with_selection`] so the scan can
    /// coordinate the limit across splits.
    pub fn execute_with_selection(
        &self,
        row_range: Option<Range<u64>>,
        selection: Selection,
    ) -> VortexResult<ScanTasks<A>> {
        if self.limit.is_some() {
            vortex_bail!("Split futures do not support row limits; use a scan stream or iterator");
        }
        self.check_row_range(row_range.as_ref())?;

        let selection = intersect_selection(&self.selection, selection);
        let ctx = self.task_context();
        let mut masks = self.split_masks(row_range, &selection).peekable();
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
            selection,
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

    fn split_ranges(
        &self,
        row_range: Option<Range<u64>>,
        selection: &Selection,
    ) -> Vec<Range<u64>> {
        let row_range = intersect_ranges(self.row_range.as_ref(), row_range);
        if row_range.as_ref().is_some_and(Range::is_empty) {
            return Vec::new();
        }

        if let (Splits::Natural(vec), Selection::IncludeByIndex(buf)) = (&self.splits, selection) {
            debug_assert!(vec.is_sorted());
            return natural_split_ranges_for_indices(vec, buf.as_slice(), row_range);
        }

        let selection_range: Option<Range<u64>> = match selection {
            Selection::IncludeByIndex(buf) => {
                if buf.is_empty() {
                    return Vec::new();
                }
                Some(buf[0]..buf[buf.len() - 1].saturating_add(1))
            }
            Selection::IncludeRoaring(roaring) => {
                if roaring.is_empty() {
                    return Vec::new();
                }
                Some(
                    roaring.min().vortex_expect("empty")
                        ..roaring.max().vortex_expect("empty").saturating_add(1),
                )
            }
            _ => None,
        };
        let row_range = intersect_ranges(row_range.as_ref(), selection_range);

        match &self.splits {
            Splits::Natural(vec) => {
                debug_assert!(vec.is_sorted());
                let splits_iter = match row_range {
                    None => Either::Left(vec.iter().copied()),
                    Some(range) => {
                        if range.is_empty() {
                            return Vec::new();
                        }
                        let lo = vec.partition_point(|&x| x <= range.start);
                        let hi = vec.partition_point(|&x| x < range.end);
                        Either::Right(
                            iter::once(range.start)
                                .chain(vec[lo..hi].iter().copied())
                                .chain(iter::once(range.end)),
                        )
                    }
                };

                splits_iter
                    .tuple_windows()
                    .map(|(start, end)| start..end)
                    .collect()
            }
            Splits::Ranges(ranges) => match row_range {
                None => ranges.to_vec(),
                Some(range) => {
                    if range.is_empty() {
                        return Vec::new();
                    }
                    ranges
                        .iter()
                        .filter_map(move |r| {
                            let start = cmp::max(r.start, range.start);
                            let end = cmp::min(r.end, range.end);
                            (start < end).then_some(start..end)
                        })
                        .collect()
                }
            },
        }
    }

    /// The non-empty row masks of the splits within `row_range` and `selection`, in split order.
    fn split_masks<'a>(
        &'a self,
        row_range: Option<Range<u64>>,
        selection: &'a Selection,
    ) -> impl Iterator<Item = RowMask> + 'a {
        self.split_ranges(row_range, selection)
            .into_iter()
            .filter_map(move |range| selected_mask(selection, &range))
    }

    /// Execute the scan over `row_range` as a stream of the mapped split arrays.
    ///
    /// The stream ends after yielding its first error.
    pub fn execute_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        self.execute_stream_with_selection(row_range, Selection::All)
    }

    /// Execute the scan over `row_range` and `selection` as a stream of the mapped split arrays.
    ///
    /// `selection` is intersected with any selection configured when preparing this scan.
    /// The stream ends after yielding its first error.
    pub fn execute_stream_with_selection(
        &self,
        row_range: Option<Range<u64>>,
        selection: Selection,
    ) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        self.check_row_range(row_range.as_ref())?;
        let concurrency = self.concurrency.splits_in_flight();
        let handle = self.session.handle();
        let ordered = self.ordered;
        let limit = self.limit.as_ref().map(ScanLimit::budget);
        if limit.as_ref().is_some_and(RowLimit::is_exhausted) {
            return Ok(stream::empty().boxed());
        }
        let selection = intersect_selection(&self.selection, selection);
        let ctx = self.task_context();
        let mut ranges = self.split_ranges(row_range, &selection).into_iter();
        let first_mask = ranges
            .by_ref()
            .find_map(|range| selected_mask(&selection, &range));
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
                let selection = selection.into_owned();
                let split_handle = handle.clone();
                let tasks = stream::iter(
                    iter::once(Either::Left(first_mask)).chain(ranges.map(Either::Right)),
                )
                .take_while(move |_| future::ready(!gate.is_exhausted()))
                .map(move |split| {
                    let ctx = Arc::clone(&ctx);
                    let selection = selection.clone();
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
                // Build eagerly to register I/O up front. Without a filter, selected row counts
                // are exact, so a limit can also be reserved here in split order.
                let mut tasks = Vec::new();
                for row_mask in iter::once(first_mask)
                    .chain(ranges.filter_map(|range| selected_mask(&selection, &range)))
                {
                    let row_mask = match &limit {
                        Some(limit) if limit.is_exhausted() => break,
                        Some(limit) => RowMask::new(
                            row_mask.row_range().start,
                            limit.limit(row_mask.mask().clone()),
                        ),
                        None => row_mask,
                    };
                    tasks.push(map_split(split_exec(&ctx, row_mask)?, map_fn));
                }
                buffer(
                    stream::iter(tasks).map(move |task| handle.spawn(task)),
                    ordered,
                    concurrency,
                )
                .filter_map(|array| future::ready(array.transpose()))
                .boxed()
            }
        };

        Ok(stop_on_error(arrays))
    }
}

/// Intersect `base` and `extra` without cloning when either side is [`Selection::All`].
fn intersect_selection<'a>(base: &'a Selection, extra: Selection) -> Cow<'a, Selection> {
    match (base, extra) {
        (base, Selection::All) => Cow::Borrowed(base),
        (Selection::All, extra) => Cow::Owned(extra),
        (base, extra) => Cow::Owned(extra.intersect(base)),
    }
}

/// Compute the sub-ranges of natural split `boundaries` that contain at least one index in the
/// strictly sorted `indices`, clamped to `row_range` and the natural boundary span.
///
/// Only splits overlapping `indices` are emitted, in `O(M (log S + log k))` where `M` is the
/// number of touched splits, `S` is the number of natural splits, and `k` is `indices.len()`.
fn natural_split_ranges_for_indices(
    boundaries: &[u64],
    indices: &[u64],
    row_range: Option<Range<u64>>,
) -> Vec<Range<u64>> {
    if boundaries.len() < 2 || indices.is_empty() {
        return Vec::new();
    }
    let bounds_start = boundaries[0];
    let bounds_end = boundaries[boundaries.len() - 1];
    let (range_start, range_end) = match row_range {
        Some(range) => (
            cmp::max(range.start, bounds_start),
            cmp::min(range.end, bounds_end),
        ),
        None => (bounds_start, bounds_end),
    };
    if range_start >= range_end {
        return Vec::new();
    }

    let lo = indices.partition_point(|&idx| idx < range_start);
    let hi = indices.partition_point(|&idx| idx < range_end);
    let mut rem = &indices[lo..hi];
    if rem.is_empty() {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let mut split_lo = 0usize;
    while let Some(&first) = rem.first() {
        let next_boundary_idx = split_lo + boundaries[split_lo..].partition_point(|&b| b <= first);
        let split_end = boundaries[next_boundary_idx];

        let count_in_split = rem.partition_point(|&idx| idx < split_end);
        let last = rem[count_in_split - 1];
        ranges.push(first..last + 1);

        rem = &rem[count_in_split..];
        split_lo = next_boundary_idx;
    }
    ranges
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
    use std::sync::Arc;
    use std::task::Poll;

    use futures::FutureExt;
    use futures::StreamExt;
    use futures::stream;
    use parking_lot::Mutex;
    use roaring::RoaringTreemap;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::iter::ArrayIteratorExt;
    use vortex_array::stream::ArrayStreamExt;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::eq;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_io::runtime::BlockingRuntime;
    use vortex_io::runtime::single::SingleThreadRuntime;
    use vortex_scan::selection::Selection;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;

    use super::SplitConcurrency;
    use super::limit_rows;
    use super::stop_on_error;
    use crate::LayoutReaderRef;
    use crate::scan::limit::RowLimit;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::scan::test::TestLayoutReader;
    use crate::scan::test::keep_odd;
    use crate::scan::test::session_with_handle;

    fn strict_sorted(
        indices: impl IntoIterator<Item = u64>,
    ) -> VortexResult<StrictSortedBuffer<u64>> {
        StrictSortedBuffer::try_new(Buffer::from_iter(indices))
    }

    fn include_indices(indices: impl IntoIterator<Item = u64>) -> VortexResult<Selection> {
        Ok(Selection::IncludeByIndex(strict_sorted(indices)?))
    }

    fn collect_i32(array: vortex_array::ArrayRef) -> VortexResult<Vec<i32>> {
        let mut ctx = vortex_session::VortexSession::empty().create_execution_ctx();
        let prim = array.execute::<PrimitiveArray>(&mut ctx)?;
        Ok(prim.as_slice::<i32>().to_vec())
    }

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

    #[test]
    fn repeated_scan_dynamic_indices_skips_untouched_splits() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let projection_masks = Arc::new(Mutex::new(Vec::new()));
        let reader = Arc::new(
            TestLayoutReader::new(100)
                .with_split_size(10)
                .with_projection_masks(Arc::clone(&projection_masks)),
        );
        let scan = ScanBuilder::new(session, reader).prepare()?;

        // Empty indices touch zero splits.
        let empty = scan
            .execute_array_iter_with_selection(None, include_indices([])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(empty)?, Vec::<i32>::new());
        assert!(projection_masks.lock().is_empty());

        // Single index touches exactly one split.
        let single = scan
            .execute_array_iter_with_selection(None, include_indices([42])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(single)?, vec![42]);
        assert_eq!(*projection_masks.lock(), vec![1]);
        projection_masks.lock().clear();

        // Sparse indices across 3 of 10 splits only evaluate those 3 splits.
        let sparse = scan
            .execute_array_iter_with_selection(None, include_indices([3, 25, 29, 97])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(sparse)?, vec![3, 25, 29, 97]);
        assert_eq!(*projection_masks.lock(), vec![1, 2, 1]);
        projection_masks.lock().clear();

        // Dense indices read all 10 splits.
        let dense = scan
            .execute_array_iter_with_selection(None, include_indices(0..100)?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(dense)?, (0..100).collect::<Vec<_>>());
        assert_eq!(projection_masks.lock().len(), 10);
        projection_masks.lock().clear();

        // Out-of-bounds indices are ignored cleanly.
        let oob = runtime.block_on(
            scan.execute_array_stream_with_selection(None, include_indices([5, 99, 100, 500])?)?
                .read_all(),
        )?;
        assert_eq!(collect_i32(oob)?, vec![5, 99]);
        assert_eq!(*projection_masks.lock(), vec![1, 1]);
        projection_masks.lock().clear();

        // Task-based execution also skips untouched splits.
        let tasks = scan.execute_with_selection(None, include_indices([12, 88])?)?;
        assert_eq!(tasks.len(), 2);
        let mut values = Vec::new();
        for task in tasks {
            if let Some(arr) = runtime.block_on(task)? {
                values.extend(collect_i32(arr)?);
            }
        }
        assert_eq!(values, vec![12, 88]);
        assert_eq!(*projection_masks.lock(), vec![1, 1]);
        Ok(())
    }

    #[test]
    fn repeated_scan_dynamic_indices_with_row_range() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader = Arc::new(TestLayoutReader::new(100).with_split_size(10));
        let scan = ScanBuilder::new(session, reader)
            .with_row_range(10..90)
            .prepare()?;

        let first = scan
            .execute_array_iter_with_selection(None, include_indices([5, 15, 50, 95])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(first)?, vec![15, 50]);

        let narrowed = scan
            .execute_array_iter_with_selection(
                Some(20..60),
                include_indices([15, 25, 55, 65])?,
                &runtime,
            )?
            .read_all()?;
        assert_eq!(collect_i32(narrowed)?, vec![25, 55]);

        let empty_range = scan
            .execute_array_iter_with_selection(Some(50..50), include_indices([50])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(empty_range)?, Vec::<i32>::new());
        Ok(())
    }

    #[test]
    fn repeated_scan_dynamic_indices_composes_with_prepared_selection() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader: LayoutReaderRef = Arc::new(TestLayoutReader::new(50).with_split_size(10));

        // Prepared with sparse IncludeByIndex (Splits::Ranges).
        let sparse_scan = ScanBuilder::new(session.clone(), Arc::clone(&reader))
            .with_row_indices(strict_sorted([1, 5, 15, 25, 35])?)
            .prepare()?;
        let res = sparse_scan
            .execute_array_iter_with_selection(None, include_indices([5, 20, 25, 40])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(res)?, vec![5, 25]);

        // Prepared with ExcludeByIndex (Splits::Natural).
        let exclude_scan = ScanBuilder::new(session.clone(), Arc::clone(&reader))
            .with_selection(Selection::ExcludeByIndex(strict_sorted([5, 15])?))
            .prepare()?;
        let res = exclude_scan
            .execute_array_iter_with_selection(None, include_indices([5, 10, 15, 20])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(res)?, vec![10, 20]);

        // Prepared with IncludeRoaring and ExcludeRoaring.
        let roaring: RoaringTreemap = [2u64, 12, 22, 32].into_iter().collect();
        let include_roaring_scan = ScanBuilder::new(session.clone(), Arc::clone(&reader))
            .with_selection(Selection::IncludeRoaring(roaring.clone()))
            .prepare()?;
        let res = include_roaring_scan
            .execute_array_iter_with_selection(None, include_indices([12, 20, 32])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(res)?, vec![12, 32]);

        let exclude_roaring_scan = ScanBuilder::new(session, reader)
            .with_selection(Selection::ExcludeRoaring(roaring))
            .prepare()?;
        let res = exclude_roaring_scan
            .execute_array_iter_with_selection(None, include_indices([12, 20, 32, 42])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(res)?, vec![20, 42]);
        Ok(())
    }

    #[test]
    fn repeated_scan_dynamic_indices_with_filter_and_limit() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader: LayoutReaderRef = Arc::new(
            TestLayoutReader::new(100)
                .with_split_size(10)
                .with_keep_row(keep_odd),
        );
        let filter = eq(root(), lit(0i32)).bind(reader.dtype())?;

        // Filtered + limited repeated scan.
        let filtered_limited = ScanBuilder::new(session.clone(), Arc::clone(&reader))
            .with_filter(filter)
            .with_limit(2)
            .prepare()?;

        let first = filtered_limited
            .execute_array_iter_with_selection(
                None,
                include_indices([0, 1, 2, 13, 24, 35, 47])?,
                &runtime,
            )?
            .read_all()?;
        assert_eq!(collect_i32(first)?, vec![1, 13]);

        // Limit resets per execution.
        let second = filtered_limited
            .execute_array_iter_with_selection(
                None,
                include_indices([20, 22, 31, 41, 51])?,
                &runtime,
            )?
            .read_all()?;
        assert_eq!(collect_i32(second)?, vec![31, 41]);

        // Unfiltered + limited repeated scan.
        let limited = ScanBuilder::new(session, reader).with_limit(3).prepare()?;
        let res = limited
            .execute_array_iter_with_selection(None, include_indices([3, 14, 25, 36])?, &runtime)?
            .read_all()?;
        assert_eq!(collect_i32(res)?, vec![3, 14, 25]);
        Ok(())
    }
}
