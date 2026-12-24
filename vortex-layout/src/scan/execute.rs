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
use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_expr::BoundExpression;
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

/// Split tasks for one scan execution.
pub type ScanTasks<A> = Vec<BoxFuture<'static, VortexResult<Option<A>>>>;

/// A function applied to each projected split array.
pub(crate) type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

/// Resolved execution state for a single scan built by [`super::scan_builder::ScanBuilder`].
pub(crate) struct ScanPlan<A> {
    pub(crate) session: VortexSession,
    pub(crate) layout_reader: LayoutReaderRef,
    pub(crate) projection: BoundExpression,
    pub(crate) filter: Option<BoundExpression>,
    pub(crate) ordered: bool,
    pub(crate) row_range: Option<Range<u64>>,
    pub(crate) selection: Selection,
    pub(crate) splits: Splits,
    pub(crate) concurrency: SplitConcurrency,
    pub(crate) map_fn: MapFn<A>,
    pub(crate) usage: Option<Arc<ScanUsage>>,
    pub(crate) metrics: Option<ScanMetrics>,
    pub(crate) limit: Option<ScanLimit>,
}

impl<A: 'static + Send> ScanPlan<A> {
    /// Create split futures for an executor that schedules its own scan work.
    pub(crate) fn build_tasks(self) -> VortexResult<ScanTasks<A>> {
        if self.limit.is_some() {
            vortex_bail!("Split futures do not support row limits; use a scan stream or iterator");
        }
        check_row_range(self.row_range.as_ref(), self.layout_reader.row_count())?;

        let ctx = self.task_context();
        let mut masks = self.split_masks().peekable();
        if masks.peek().is_some() && can_prune_file(&ctx)? {
            return Ok(Vec::new());
        }
        masks
            .map(|mask| Ok(map_split(split_exec(&ctx, mask)?, &self.map_fn)))
            .collect()
    }

    /// Execute the scan as a stream of mapped split arrays.
    ///
    /// The stream ends after yielding its first error.
    pub(crate) fn into_stream(self) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        check_row_range(self.row_range.as_ref(), self.layout_reader.row_count())?;
        let concurrency = self.concurrency.splits_in_flight();
        let handle = self.session.handle();
        let ordered = self.ordered;
        let limit = self.limit.as_ref().map(ScanLimit::budget);
        if limit.as_ref().is_some_and(RowLimit::is_exhausted) {
            return Ok(stream::empty().boxed());
        }
        let ctx = self.task_context();
        let mut ranges = self.split_ranges().into_iter();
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
                let selection = self.selection.clone();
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
                    .chain(ranges.filter_map(|range| selected_mask(&self.selection, &range)))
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

    fn split_ranges(&self) -> Vec<Range<u64>> {
        let selection_range: Option<Range<u64>> = match &self.selection {
            Selection::IncludeByIndex(buf) if !buf.is_empty() => Some(
                buf[0]
                    ..buf[buf.len() - 1]
                        .saturating_add(1)
                        .min(self.layout_reader.row_count()),
            ),
            Selection::IncludeRoaring(roaring) if !roaring.is_empty() => Some(
                roaring.min().vortex_expect("empty")
                    ..roaring
                        .max()
                        .vortex_expect("empty")
                        .saturating_add(1)
                        .min(self.layout_reader.row_count()),
            ),
            _ => None,
        };
        let row_range = intersect_ranges(self.row_range.as_ref(), selection_range);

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

    /// The non-empty row masks of the splits, in split order.
    fn split_masks(&self) -> impl Iterator<Item = RowMask> + '_ {
        self.split_ranges()
            .into_iter()
            .filter_map(|range| selected_mask(&self.selection, &range))
    }
}

pub(crate) fn check_row_range(row_range: Option<&Range<u64>>, row_count: u64) -> VortexResult<()> {
    let Some(range) = row_range else {
        return Ok(());
    };
    vortex_ensure!(
        range.start <= row_count,
        "Row range start {} exceeds row count {}",
        range.start,
        row_count
    );
    vortex_ensure!(
        range.end <= row_count,
        "Row range end {} exceeds row count {}",
        range.end,
        row_count
    );
    Ok(())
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
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::SplitConcurrency;
    use super::limit_rows;
    use super::stop_on_error;
    use crate::scan::limit::RowLimit;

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
}
