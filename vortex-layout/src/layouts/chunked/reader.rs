// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future;
use std::future::Future;
use std::iter::once;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::LazyLock;
use std::task::Context;
use std::task::Poll;
use std::task::ready;

use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future::BoxFuture;
use futures::stream::FuturesOrdered;
use futures::stream::FuturesUnordered;
use once_cell::sync::OnceCell;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::arrays::ChunkedArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;

/// A [`LayoutReader`] for chunked layouts.
pub struct ChunkedReader {
    layout: ChunkedLayout,
    name: Arc<str>,
    lazy_children: LazyReaderChildren,
    /// Lazily computed classification of which chunks register no interior splits, letting
    /// [`ChunkedReader::register_splits`] avoid materializing those chunks' readers.
    chunk_skips: OnceCell<ChunkSkips>,
}

/// Which chunks of a chunked layout are known to register no interior splits.
enum ChunkSkips {
    /// Every chunk end is a split boundary and no chunk has interior splits (e.g. all-flat
    /// chunks): splits come straight from the chunk offsets.
    All,
    /// No chunk can be skipped.
    None,
    /// Per-chunk answers.
    Mixed(Box<[bool]>),
}

static UNKNOWN: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("chunked-child"));

impl ChunkedReader {
    pub fn new(
        layout: ChunkedLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: LayoutReaderContext,
    ) -> Self {
        let lazy_children = if cfg!(debug_assertions) {
            // format!() has non-marginal overhead for short queries like random
            // access benchmarks
            let nchildren = layout.nchildren();
            let dtypes = vec![layout.dtype().clone(); nchildren];
            let names = (0..nchildren)
                .map(|idx| Arc::from(format!("{name}.[{idx}]")))
                .collect();
            LazyReaderChildren::new(
                Arc::clone(layout.children()),
                dtypes,
                names,
                segment_source,
                session.clone(),
                ctx,
            )
        } else {
            LazyReaderChildren::new_uniform(
                Arc::clone(layout.children()),
                layout.dtype().clone(),
                Arc::clone(&*UNKNOWN),
                segment_source,
                session.clone(),
                ctx,
            )
        };

        Self {
            layout,
            name,
            lazy_children,
            chunk_skips: OnceCell::new(),
        }
    }

    /// Return the [`LayoutReader`] for the given chunk.
    fn chunk_reader(&self, idx: usize) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(idx)
    }

    /// Classify which chunks are known to be indivisible, without materializing any chunk
    /// layouts or readers.
    fn chunk_skips(&self) -> &ChunkSkips {
        self.chunk_skips.get_or_init(|| {
            let children = self.layout.children();
            let nchildren = self.layout.nchildren();
            if nchildren == 0 {
                return ChunkSkips::All;
            }

            let skips = (0..nchildren)
                .map(|idx| children.child_is_indivisible(idx))
                .collect::<Box<[bool]>>();
            if skips.iter().all(|&skip| skip) {
                ChunkSkips::All
            } else if skips.iter().all(|&skip| !skip) {
                ChunkSkips::None
            } else {
                ChunkSkips::Mixed(skips)
            }
        })
    }

    fn chunk_offset(&self, idx: usize) -> u64 {
        if idx >= self.layout.chunk_offsets.len() {
            vortex_panic!(
                "Internal error: Chunk offset {idx} out of bounds (num_children: {}, num_offsets: {}). \
                This indicates a bug in ChunkedReader initialization or chunk_range calculation.",
                self.layout.nchildren(),
                self.layout.chunk_offsets.len()
            )
        }
        self.layout.chunk_offsets[idx]
    }

    fn chunk_range(&self, row_range: &Range<u64>) -> Range<usize> {
        let start_chunk = self
            .layout
            .chunk_offsets
            .binary_search(&row_range.start)
            .unwrap_or_else(|x| x.saturating_sub(1));
        let end_chunk = self
            .layout
            .chunk_offsets
            .binary_search(&row_range.end)
            .unwrap_or_else(|x| x);
        start_chunk..end_chunk
    }

    fn ranges<'a>(
        &'a self,
        row_range: &'a Range<u64>,
    ) -> impl Iterator<Item = (usize, u64, Range<u64>, Range<usize>)> + 'a {
        self.chunk_range(row_range).map(move |chunk_idx| {
            // Figure out the chunk row range relative to the mask's row range.
            let chunk_row_range = self.chunk_offset(chunk_idx)..self.chunk_offset(chunk_idx + 1);
            let chunk_start = chunk_row_range.start;

            // Find the intersection of the mask and the chunk row ranges.
            let intersecting_row_range =
                row_range.start.max(chunk_row_range.start)..row_range.end.min(chunk_row_range.end);
            let intersecting_len = usize::try_from(
                intersecting_row_range
                    .end
                    .checked_sub(intersecting_row_range.start)
                    .vortex_expect("Invalid row range"),
            )
            .vortex_expect("Row range length exceeds usize::MAX");

            // Figure out the offset into the mask.
            let mask_relative_start = usize::try_from(
                intersecting_row_range
                    .start
                    .checked_sub(row_range.start)
                    .vortex_expect("Invalid row range"),
            )
            .vortex_expect("Mask offset exceeds usize::MAX");
            let mask_relative_end = mask_relative_start
                .checked_add(intersecting_len)
                .vortex_expect("Mask range calculation overflow");
            let mask_range = mask_relative_start..mask_relative_end;

            // Figure out the row range within the chunk.
            let chunk_relative_start = intersecting_row_range
                .start
                .checked_sub(chunk_row_range.start)
                .vortex_expect("Chunk range calculation underflow");
            let chunk_relative_end = chunk_relative_start
                .checked_add(intersecting_len as u64)
                .vortex_expect("Chunk range calculation overflow");
            let chunk_range = chunk_relative_start..chunk_relative_end;

            (chunk_idx, chunk_start, chunk_range, mask_range)
        })
    }
}

impl LayoutReader for ChunkedReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.layout.row_count())?;

        if split_range.is_empty() {
            return Ok(());
        }

        let row_range = split_range.row_range();
        let row_offset = split_range.row_offset();

        // Fast path: no chunk has interior splits (e.g. all-flat chunks), so the splits are
        // exactly the chunk-end boundaries — no chunk layouts or readers needed.
        if matches!(self.chunk_skips(), ChunkSkips::All) {
            let chunk_range = self.chunk_range(row_range);
            if chunk_range.is_empty() {
                return Ok(());
            }
            let offsets = &self.layout.chunk_offsets;
            // The boundaries below are all bounded by the last one, so a single overflow check
            // covers the whole batch.
            let last = row_offset
                .checked_add(offsets[chunk_range.end].min(row_range.end))
                .vortex_expect("Chunked layout split offset overflow");
            splits.reserve(chunk_range.len());
            splits.extend_ascending(
                offsets[chunk_range.start + 1..chunk_range.end]
                    .iter()
                    .map(|&offset| row_offset + offset)
                    .chain(once(last)),
            );
            return Ok(());
        }

        let iter = self.ranges(row_range);
        splits.reserve(iter.size_hint().0);

        let chunk_skips = self.chunk_skips();

        for (chunk_idx, chunk_start, child_range, _) in iter {
            let child_end = child_range.end;

            // Children without interior splits (e.g. flat) would only re-register this chunk's
            // end boundary, so skip materializing a layout and reader for them.
            let skip_child = match chunk_skips {
                ChunkSkips::All => true,
                ChunkSkips::None => false,
                ChunkSkips::Mixed(skips) => skips[chunk_idx],
            };
            if !skip_child {
                let child = self.chunk_reader(chunk_idx)?;
                let child_row_offset = row_offset
                    .checked_add(chunk_start)
                    .vortex_expect("Chunked layout split offset overflow");
                let child_split_range = SplitRange::try_new(child_row_offset, child_range)?;

                child.register_splits(field_mask, &child_split_range, splits)?;
            }

            // Register the split indicating the end of this chunk
            splits.push(
                row_offset
                    .checked_add(chunk_start + child_end)
                    .vortex_expect("Chunked layout split offset overflow"),
            );
        }

        Ok(())
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        if row_range.is_empty() {
            return Ok(MaskFuture::ready(mask));
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .pruning_evaluation(&chunk_range, expr, mask.slice(mask_range))
                .map_err(|err| {
                    err.with_context(format!(
                        "While evaluating pruning filter on chunk {chunk_idx}"
                    ))
                })?;

            chunk_evals.push(chunk_eval);
        }

        let name = Arc::clone(&self.name);
        Ok(MaskFuture::new(mask.len(), async move {
            trace!(
                "Chunked pruning evaluation {} (mask = {})",
                name,
                mask.density()
            );

            // Split the mask over each chunk.
            let masks: Vec<_> = FuturesOrdered::from_iter(chunk_evals).try_collect().await?;

            // If there is only one mask, we can return it directly.
            if masks.len() == 1 {
                return Ok(masks.into_iter().next().vortex_expect("one mask"));
            }

            // Combine the masks.
            Ok(Mask::from_iter(masks))
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if row_range.is_empty() {
            return Ok(mask);
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .filter_evaluation(&chunk_range, expr, mask.slice(mask_range))
                .map_err(|err| {
                    err.with_context(format!("While evaluating filter on chunk {chunk_idx}"))
                })?;
            chunk_evals.push(chunk_eval);
        }

        let name = Arc::clone(&self.name);
        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Chunked mask evaluation {}", name);

            // Split the mask over each chunk.
            let masks: Vec<_> = FuturesOrdered::from_iter(chunk_evals).try_collect().await?;

            // If there is only one mask, we can return it directly.
            if masks.len() == 1 {
                return Ok(masks.into_iter().next().vortex_expect("one mask"));
            }

            // Combine the masks.
            Ok(Mask::from_iter(masks))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        if row_range.is_empty() {
            return Ok(future::ready(
                Canonical::try_empty(expr.dtype()).map(IntoArray::into_array),
            )
            .boxed());
        }

        let mut chunk_evals = vec![];

        for (chunk_idx, _, chunk_range, mask_range) in self.ranges(row_range) {
            let chunk_mask = mask.slice(mask_range);

            // A chunk known to have no selected rows is not read, decoded or filtered, and adds
            // no empty chunk to the result. Random row reads select few rows from many chunks.
            if chunk_mask.peek().is_some_and(Mask::all_false) {
                continue;
            }

            let chunk_reader = self.chunk_reader(chunk_idx)?;
            let chunk_eval = chunk_reader
                .projection_evaluation(&chunk_range, expr, chunk_mask)
                .map_err(|err| {
                    err.with_context(format!("While evaluating projection on chunk {chunk_idx}"))
                })?;
            chunk_evals.push(chunk_eval);
        }

        if chunk_evals.is_empty() {
            return Ok(future::ready(
                Canonical::try_empty(expr.dtype()).map(IntoArray::into_array),
            )
            .boxed());
        }

        if chunk_evals.len() == 1 {
            return Ok(chunk_evals.pop().vortex_expect("one chunk"));
        }

        Ok(ChunkedProjectionFuture::Init(chunk_evals).boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn assemble_chunks(chunks: Vec<ArrayRef>) -> VortexResult<ArrayRef> {
    vortex_ensure!(!chunks.is_empty(), "Empty chunks were checked earlier");

    if chunks.len() == 1 {
        return Ok(chunks.into_iter().next().vortex_expect("one chunk"));
    }

    let return_dtype = chunks[0].dtype().clone();
    Ok(ChunkedArray::try_new(chunks, return_dtype)?.into_array())
}

struct IndexedArrayFuture {
    idx: usize,
    fut: BoxFuture<'static, VortexResult<ArrayRef>>,
}

impl Future for IndexedArrayFuture {
    type Output = VortexResult<(usize, ArrayRef)>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let array = ready!(self.fut.as_mut().poll(cx))?;
        Poll::Ready(Ok((self.idx, array)))
    }
}

/// Evaluates chunk projection futures by probing each chunk once before allocating a
/// [`FuturesUnordered`] stream, so already-ready chunks (e.g. from cache or memory) assemble
/// synchronously on the first poll without async stream overhead.
enum ChunkedProjectionFuture {
    Init(Vec<BoxFuture<'static, VortexResult<ArrayRef>>>),
    Pending {
        resolved: Vec<Option<ArrayRef>>,
        in_flight: FuturesUnordered<IndexedArrayFuture>,
    },
}

impl Future for ChunkedProjectionFuture {
    type Output = VortexResult<ArrayRef>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        match this {
            Self::Init(chunk_evals) => {
                let evals = std::mem::take(chunk_evals);
                let mut ready = Vec::with_capacity(evals.len());
                let mut pending = Vec::new();
                let mut iter = evals.into_iter().enumerate();

                for (idx, mut chunk_eval) in &mut iter {
                    match chunk_eval.as_mut().poll(cx) {
                        Poll::Ready(Ok(array)) => ready.push(array),
                        Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                        Poll::Pending => {
                            pending.push((idx, chunk_eval));
                            break;
                        }
                    }
                }

                if pending.is_empty() {
                    return Poll::Ready(assemble_chunks(ready));
                }

                let total = ready.len() + 1 + iter.len();
                let mut resolved = Vec::with_capacity(total);
                resolved.extend(ready.into_iter().map(Some));
                resolved.resize(total, None);

                for (idx, mut chunk_eval) in iter {
                    match chunk_eval.as_mut().poll(cx) {
                        Poll::Ready(Ok(array)) => resolved[idx] = Some(array),
                        Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                        Poll::Pending => pending.push((idx, chunk_eval)),
                    }
                }

                let in_flight: FuturesUnordered<_> = pending
                    .into_iter()
                    .map(|(idx, fut)| IndexedArrayFuture { idx, fut })
                    .collect();
                *this = Self::Pending {
                    resolved,
                    in_flight,
                };
                // Every pending future was already polled with `cx` above, so its waker is
                // registered; wait for wakeup before driving `FuturesUnordered`.
                Poll::Pending
            }
            Self::Pending {
                resolved,
                in_flight,
            } => {
                while let Some(res) = ready!(in_flight.poll_next_unpin(cx)) {
                    let (idx, array) = res?;
                    resolved[idx] = Some(array);
                }
                let chunks = std::mem::take(resolved)
                    .into_iter()
                    .map(|chunk| chunk.vortex_expect("all pending chunks resolved"))
                    .collect();
                Poll::Ready(assemble_chunks(chunks))
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::sync::Arc;

    use futures::FutureExt;
    use futures::channel::oneshot;
    use futures::stream;
    use parking_lot::Mutex;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Chunked;
    use vortex_array::arrays::chunked::ChunkedArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::registry::ReadContext;
    use vortex_utils::aliases::hash_map::HashMap;

    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::OwnedLayoutChildren;
    use crate::layouts::chunked::ChunkedLayout;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::scan::split_by::SplitBy;
    use crate::segments::SegmentFuture;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt as _;
    use crate::test::SESSION;
    use crate::test::new_session;

    #[fixture]
    /// Create a chunked layout with three chunks of primitive arrays.
    fn chunked_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();

        let segments = Arc::new(TestSegments::default());
        let strategy = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let (mut sequence_id, eof) = SequenceId::root().split();
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    segments2,
                    SequentialStreamAdapter::new(
                        DType::Primitive(PType::I32, NonNullable),
                        stream::iter([
                            Ok(SequentialChunk::fully_defined(
                                sequence_id.advance(),
                                buffer![1, 2, 3].into_array(),
                            )),
                            Ok(SequentialChunk::fully_defined(
                                sequence_id.advance(),
                                buffer![4, 5, 6].into_array(),
                            )),
                            Ok(SequentialChunk::fully_defined(
                                sequence_id.advance(),
                                buffer![7, 8, 9].into_array(),
                            )),
                        ]),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
        })
        .unwrap();

        (segments, layout)
    }

    fn nested_chunked_layout() -> LayoutRef {
        let dtype = DType::Primitive(PType::U8, NonNullable);
        let ctx = ReadContext::new([]);
        let flat = |segment_id| {
            FlatLayout::new(5, dtype.clone(), SegmentId::from(segment_id), ctx.clone())
                .into_layout()
        };
        let nested = |first_segment_id| {
            ChunkedLayout::new(
                10,
                dtype.clone(),
                OwnedLayoutChildren::layout_children(vec![
                    flat(first_segment_id),
                    flat(first_segment_id + 1),
                ]),
            )
            .into_layout()
        };

        ChunkedLayout::new(
            30,
            dtype.clone(),
            OwnedLayoutChildren::layout_children(vec![nested(0), nested(2), nested(4)]),
        )
        .into_layout()
    }

    #[rstest]
    #[case(0..30, [0, 5, 10, 15, 20, 25, 30])]
    #[case(7..23, [7, 10, 15, 20, 23])]
    fn test_nested_chunked_layout_splits(
        #[case] row_range: Range<u64>,
        #[case] expected: impl IntoIterator<Item = u64>,
    ) {
        let layout = nested_chunked_layout();
        let reader = layout
            .new_reader(
                "".into(),
                Arc::new(TestSegments::default()),
                &SESSION,
                &Default::default(),
            )
            .unwrap();

        let splits = SplitBy::Layout
            .splits(reader.as_ref(), &row_range, &[FieldMask::All])
            .unwrap();

        assert_eq!(splits, expected.into_iter().collect::<Vec<_>>());
    }

    #[rstest]
    fn test_chunked_evaluator(
        #[from(chunked_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        block_on(|_h| async {
            let mut ctx = SESSION.create_execution_ctx();
            let reader = layout
                .new_reader("".into(), segments, &SESSION, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(usize::try_from(layout.row_count()).unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    /// Evaluate the whole layout with `mask`, as a projection of every column.
    fn evaluate(
        (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        mask: MaskFuture,
    ) -> ArrayRef {
        block_on(|_h| async {
            let reader = layout
                .new_reader("".into(), segments, &SESSION, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            reader
                .projection_evaluation(&(0..layout.row_count()), &expr, mask)
                .unwrap()
                .await
                .unwrap()
        })
    }

    #[rstest]
    fn test_known_mask_skips_unselected_chunks(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let mask = Mask::from_indices(9, vec![0, 7]);
        let result = evaluate(layout, MaskFuture::ready(mask));

        // The middle chunk has no selected rows, so it adds no chunk.
        let chunked = result.as_opt::<Chunked>().unwrap();
        assert_eq!(chunked.nchunks(), 2);
        assert_arrays_eq!(result, buffer![1i32, 8].into_array(), &mut ctx);
    }

    #[rstest]
    fn test_known_all_false_mask_reads_nothing(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let result = evaluate(layout, MaskFuture::ready(Mask::new_false(9)));
        assert_eq!(result.len(), 0);
    }

    #[rstest]
    fn test_pending_mask_selects_the_same_rows(
        #[from(chunked_layout)] layout: (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        let mut ctx = SESSION.create_execution_ctx();
        let mask = Mask::from_indices(9, vec![0, 7]);
        let pending = MaskFuture::new(9, async move { Ok(mask) });
        assert!(pending.peek().is_none());

        let result = evaluate(layout, pending);
        assert_arrays_eq!(result, buffer![1i32, 8].into_array(), &mut ctx);
    }

    fn fixed_size_binary_flat(segment_id: u32) -> LayoutRef {
        FlatLayout::new(
            5,
            DType::FixedSizeBinary(16, NonNullable),
            SegmentId::from(segment_id),
            ReadContext::new([]),
        )
        .into_layout()
    }

    fn fixed_size_binary_chunked() -> LayoutRef {
        ChunkedLayout::new(
            10,
            DType::FixedSizeBinary(16, NonNullable),
            OwnedLayoutChildren::layout_children(vec![
                fixed_size_binary_flat(0),
                fixed_size_binary_flat(1),
            ]),
        )
        .into_layout()
    }

    /// A reader with no rows to decode returns an empty array of its dtype.
    #[rstest]
    #[case::flat_no_rows_selected(fixed_size_binary_flat(0), 0..5)]
    #[case::chunked_no_rows_selected(fixed_size_binary_chunked(), 0..10)]
    #[case::chunked_empty_row_range(fixed_size_binary_chunked(), 0..0)]
    fn test_fixed_size_binary_without_rows_is_empty(
        #[case] layout: LayoutRef,
        #[case] row_range: Range<u64>,
    ) -> VortexResult<()> {
        block_on(|_h| async {
            let reader = layout.new_reader(
                "".into(),
                Arc::new(TestSegments::default()),
                &SESSION,
                &Default::default(),
            )?;
            let expr = root().bind(reader.dtype())?;
            let mask = MaskFuture::ready(Mask::new_false(usize::try_from(
                row_range.end - row_range.start,
            )?));

            let array = reader
                .projection_evaluation(&row_range, &expr, mask)?
                .await?;
            assert!(array.is_empty());
            assert_eq!(array.dtype(), &DType::FixedSizeBinary(16, NonNullable));
            Ok(())
        })
    }

    #[rstest]
    fn test_all_ready_chunks_resolve_synchronously(
        #[from(chunked_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
        let expr = root().bind(reader.dtype())?;
        let future = reader.projection_evaluation(
            &(0..layout.row_count()),
            &expr,
            MaskFuture::new_true(usize::try_from(layout.row_count())?),
        )?;

        let result = future
            .now_or_never()
            .expect("all-ready chunks should resolve on the first poll")?;
        assert_arrays_eq!(
            result,
            buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array(),
            &mut ctx
        );
        Ok(())
    }

    struct GatedSegments {
        inner: Arc<dyn SegmentSource>,
        gates: Mutex<HashMap<SegmentId, oneshot::Receiver<()>>>,
    }

    impl SegmentSource for GatedSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            let fut = self.inner.request(id);
            if let Some(rx) = self.gates.lock().remove(&id) {
                async move {
                    rx.await.map_err(|_| vortex_err!("gate dropped"))?;
                    fut.await
                }
                .boxed()
            } else {
                fut
            }
        }
    }

    #[rstest]
    fn test_mixed_ready_and_out_of_order_pending_chunks_preserve_order(
        #[from(chunked_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        // Chunk 0 is ready immediately; chunks 1 and 2 are gated and released out of order (2 then 1).
        let (tx1, rx1) = oneshot::channel();
        let (tx2, rx2) = oneshot::channel();
        let mut gates = HashMap::new();
        gates.insert(SegmentId::from(1), rx1);
        gates.insert(SegmentId::from(2), rx2);

        let gated: Arc<dyn SegmentSource> = Arc::new(GatedSegments {
            inner: segments,
            gates: Mutex::new(gates),
        });

        block_on(|_h| async move {
            let mut ctx = SESSION.create_execution_ctx();
            let reader = layout.new_reader("".into(), gated, &SESSION, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let mut future = reader.projection_evaluation(
                &(0..layout.row_count()),
                &expr,
                MaskFuture::new_true(usize::try_from(layout.row_count())?),
            )?;

            use std::sync::atomic::AtomicUsize;
            use std::sync::atomic::Ordering;
            use std::task::Context;
            use std::task::Wake;
            use std::task::Waker;

            struct CountingWaker(AtomicUsize);
            impl Wake for CountingWaker {
                fn wake(self: Arc<Self>) {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }

            let wakes1 = Arc::new(CountingWaker(AtomicUsize::new(0)));
            let waker1 = Waker::from(Arc::clone(&wakes1));
            let mut cx1 = Context::from_waker(&waker1);

            // Poll once before releasing gates: chunk 0 resolves, chunks 1 and 2 stay pending
            // with `waker1` registered.
            assert!(future.as_mut().poll(&mut cx1).is_pending());
            let wakes1_before = wakes1.0.load(Ordering::SeqCst);

            // Release chunk 2 first: must wake `waker1`.
            tx2.send(()).unwrap();
            assert_eq!(wakes1.0.load(Ordering::SeqCst), wakes1_before + 1);

            // Switch to a new parent waker when transitioning into `FuturesUnordered`: chunk 2
            // completes and chunk 1 re-registers under `waker2`.
            let wakes2 = Arc::new(CountingWaker(AtomicUsize::new(0)));
            let waker2 = Waker::from(Arc::clone(&wakes2));
            let mut cx2 = Context::from_waker(&waker2);
            assert!(future.as_mut().poll(&mut cx2).is_pending());
            let wakes2_before = wakes2.0.load(Ordering::SeqCst);

            // Release chunk 1: must wake `waker2` (not only the old `waker1`).
            tx1.send(()).unwrap();
            assert!(wakes2.0.load(Ordering::SeqCst) > wakes2_before);

            let result = future.await?;
            let chunked = result.as_opt::<Chunked>().unwrap();
            assert_eq!(chunked.nchunks(), 3);
            assert_arrays_eq!(
                result,
                buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array(),
                &mut ctx
            );
            Ok(())
        })
    }
}
