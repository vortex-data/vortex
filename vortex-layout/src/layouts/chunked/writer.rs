// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_stream::stream;
use async_trait::async_trait;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::children::OwnedLayoutChildren;
use crate::layouts::chunked::ChunkedLayout;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt as _;

#[derive(Clone)]
pub struct ChunkedLayoutStrategy {
    /// The layout strategy for each chunk.
    pub chunk_strategy: Arc<dyn LayoutStrategy>,
    /// The maximum number of chunks that are written at the same time.
    concurrency: usize,
}

impl ChunkedLayoutStrategy {
    pub fn new<S: LayoutStrategy>(chunk_strategy: S) -> Self {
        Self {
            chunk_strategy: Arc::new(chunk_strategy),
            concurrency: usize::MAX,
        }
    }

    /// Sets the maximum number of chunks that are written at the same time.
    ///
    /// Each chunk in flight is held in memory until the chunks before it are written, so a limit
    /// bounds the memory of a write to an output that is slower than the input. The default is
    /// unlimited. A value of zero is treated as one.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }
}

#[async_trait]
impl LayoutStrategy for ChunkedLayoutStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        mut eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let dtype2 = dtype.clone();
        let chunk_strategy = Arc::clone(&self.chunk_strategy);
        let handle = session.handle();

        // We spawn each child to allow parallelism when processing chunks.
        let stream = stream! {
            let mut stream = stream;
            while let Some(chunk) = stream.next().await {
                let chunk_eof = eof.split_off();

                let chunk_strategy = Arc::clone(&chunk_strategy);
                let ctx = ctx.clone();
                let segment_sink = Arc::clone(&segment_sink);
                let dtype = dtype2.clone();
                let session = session.clone();

                yield handle.spawn_nested(move |_| async move {
                    chunk_strategy
                        .write_stream(
                            ctx,
                            segment_sink,
                            SequentialStreamAdapter::new(
                                dtype,
                                stream::iter([chunk]),
                            )
                            .sendable(),
                            chunk_eof,
                            &session,
                        )
                        .await
                })
            }
        };

        // Poll all of our children concurrently to accumulate their layouts.
        let mut child_layouts: Vec<LayoutRef> =
            stream.buffered(self.concurrency).try_collect().await?;

        if child_layouts.len() == 1 {
            Ok(child_layouts.pop().vortex_expect("must have one child"))
        } else {
            let row_count = child_layouts.iter().map(|layout| layout.row_count()).sum();
            Ok(ChunkedLayout::new(
                row_count,
                dtype,
                OwnedLayoutChildren::layout_children(child_layouts),
            )
            .into_layout())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Poll;

    use async_trait::async_trait;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::SegmentSinkRef;
    use crate::segments::TestSegments;
    use crate::sequence::SendableSequentialStream;
    use crate::sequence::SequenceId;
    use crate::sequence::SequencePointer;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    const CHUNK_COUNT: usize = 8;
    const CHUNK_LEN: usize = 16;

    #[derive(Clone, Default)]
    struct ConcurrentWriteCounter {
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl LayoutStrategy for ConcurrentWriteCounter {
        async fn write_stream(
            &self,
            ctx: LayoutWriterContext,
            segment_sink: SegmentSinkRef,
            stream: SendableSequentialStream,
            eof: SequencePointer,
            session: &VortexSession,
        ) -> VortexResult<LayoutRef> {
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(active, Ordering::SeqCst);
            let mut yielded = false;
            poll_fn(|cx| {
                if yielded {
                    return Poll::Ready(());
                }
                yielded = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            })
            .await;
            let layout = FlatLayoutStrategy::default()
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
            self.active.fetch_sub(1, Ordering::SeqCst);
            layout
        }
    }

    fn peak_concurrent_chunk_writes(concurrency: Option<usize>) -> VortexResult<usize> {
        let chunks = (0..CHUNK_COUNT)
            .map(|_| Buffer::from_iter(0..CHUNK_LEN as u64).into_array())
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let counter = ConcurrentWriteCounter::default();
        let mut strategy = ChunkedLayoutStrategy::new(counter.clone());
        if let Some(concurrency) = concurrency {
            strategy = strategy.with_concurrency(concurrency);
        }
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = chunked.to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx, segments, stream, eof, &session)
                .await
        })?;
        assert_eq!(layout.row_count(), (CHUNK_COUNT * CHUNK_LEN) as u64);
        Ok(counter.peak.load(Ordering::SeqCst))
    }

    #[test]
    fn chunk_writes_are_unbounded_by_default() -> VortexResult<()> {
        assert_eq!(peak_concurrent_chunk_writes(None)?, CHUNK_COUNT);
        Ok(())
    }

    #[test]
    fn concurrency_bounds_chunk_writes_in_flight() -> VortexResult<()> {
        assert_eq!(peak_concurrent_chunk_writes(Some(2))?, 2);
        Ok(())
    }

    #[test]
    fn zero_concurrency_is_clamped_to_one() -> VortexResult<()> {
        assert_eq!(peak_concurrent_chunk_writes(Some(0))?, 1);
        Ok(())
    }
}
