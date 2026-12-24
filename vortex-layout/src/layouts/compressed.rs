// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::stats::Stat;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::Compressor;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// A boxed compressor from arrays into compressed arrays.
///
/// Stateless plugins only implement [`Self::compress_chunk`]. Stateful plugins that reuse
/// compression plans or trained scheme state across chunks of a column override [`Self::fork`] to
/// instantiate an independent compressor per column, and optionally [`Self::fork_write`] to
/// create a fresh write-scoped compressor whose global state is shared across columns of one
/// write without leaking across writes.
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates an independent compressor instance for a single logical column, sharing any
    /// write-scoped global state held by `self` while starting with fresh per-column state.
    ///
    /// Stateless plugins inherit the default (`None`), sharing `self` across all columns.
    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        None
    }

    /// Creates a fresh write-scoped compressor instance for a new file or layout write, resetting
    /// both write-scoped global state and per-column state.
    ///
    /// Plugins without write-scoped global state inherit the default (`None`).
    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        None
    }
}

impl CompressorPlugin for Arc<dyn CompressorPlugin> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress_chunk(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.as_ref().fork()
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.as_ref().fork_write()
    }
}

impl<F> CompressorPlugin for F
where
    F: Fn(&ArrayRef, &mut ExecutionCtx) -> VortexResult<ArrayRef> + Send + Sync + 'static,
{
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self(chunk, ctx)
    }
}

impl CompressorPlugin for CascadingCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.plan_reuse()
            .is_some()
            .then(|| Arc::new(self.fork_column()) as Arc<dyn CompressorPlugin>)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.plan_reuse()
            .is_some()
            .then(|| Arc::new(self.fork_fresh()) as Arc<dyn CompressorPlugin>)
    }
}

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.0
            .plan_reuse()
            .is_some()
            .then(|| Arc::new(self.fork_column()) as Arc<dyn CompressorPlugin>)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.0
            .plan_reuse()
            .is_some()
            .then(|| Arc::new(self.fork_fresh()) as Arc<dyn CompressorPlugin>)
    }
}

impl CompressorPlugin for Arc<dyn Compressor> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork(self).map(|forked| Arc::new(forked) as Arc<dyn CompressorPlugin>)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork_write(self).map(|forked| Arc::new(forked) as Arc<dyn CompressorPlugin>)
    }
}

/// A layout writer that compresses chunks.
///
/// The strategy counts input bytes as pending during compression and compressed bytes as buffered
/// until the child writer takes the chunk. It records each chunk's compression ratio on the
/// [context's backpressure scope](LayoutWriterContext::backpressure) with
/// [`Backpressure::record_ratio`], so the scope can estimate the compressed size of pending input.
///
/// [`Backpressure::record_ratio`]: vortex_io::Backpressure::record_ratio
#[derive(Clone)]
pub struct CompressingStrategy {
    child: Arc<dyn LayoutStrategy>,
    compressor: Arc<dyn CompressorPlugin>,
    stats: Arc<[Stat]>,
    concurrency: usize,
    stateful: bool,
}

impl CompressingStrategy {
    /// Create a new compressing layout strategy with the given child strategy and compressor.
    pub fn new<S: LayoutStrategy, C: CompressorPlugin>(child: S, compressor: C) -> Self {
        Self {
            child: Arc::new(child),
            compressor: Arc::new(compressor),
            stats: Stat::all().collect(),
            concurrency: get_available_parallelism().unwrap_or(1),
            stateful: true,
        }
    }

    /// Sets the number of chunks compressed concurrently.
    ///
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// Configures whether the strategy forks an independent per-column compressor via
    /// [`CompressorPlugin::fork`] when supported by the compressor.
    ///
    /// Defaults to `true`. Pass `false` to compress every chunk independently through
    /// [`CompressorPlugin::compress_chunk`] without per-column state.
    pub fn with_stateful(mut self, stateful: bool) -> Self {
        self.stateful = stateful;
        self
    }

    /// Override the set of statistics computed on each chunk before compression.
    /// Defaults to `Stat::all()`.
    pub fn with_stats(mut self, stats: &[Stat]) -> Self {
        self.stats = stats.into();
        self
    }
}

#[async_trait]
impl LayoutStrategy for CompressingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let stateful = self.stateful;
        let column = stateful
            .then(|| {
                self.compressor
                    .fork_write()
                    .or_else(|| self.compressor.fork())
            })
            .flatten();
        let compressor = column.unwrap_or_else(|| Arc::clone(&self.compressor));
        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();

        let handle = session.handle();
        let stream = stream
            .map(move |chunk| {
                let compressor = if stateful {
                    Arc::clone(&compressor)
                } else {
                    compressor
                        .fork_write()
                        .or_else(|| compressor.fork())
                        .unwrap_or_else(|| Arc::clone(&compressor))
                };
                let stats = Arc::clone(&stats);
                let session = compute_session.clone();
                let backpressure = backpressure.clone();

                // Count the input as uncompressed until its compressed output is counted.
                let input_reservation = chunk
                    .as_ref()
                    .ok()
                    .map(|chunk| backpressure.reserve_pending(chunk.array().nbytes()));

                handle.spawn_cpu(move || {
                    let (sequence_id, chunk, defined) = chunk?.into_parts();
                    let mut ctx = session.create_execution_ctx();
                    // Compute the stats for the chunk prior to compression. The exact
                    // uncompressed size is measured once here and cached for the compressor.
                    // The built-in aggregates compute them, so a session without them registered
                    // still writes them.
                    for &stat in stats.iter() {
                        vortex_aggregates::compute_stat(&chunk, stat, &mut ctx)?;
                    }
                    let uncompressed_size =
                        if UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
                            u64::try_from(uncompressed_size_in_bytes(&chunk, &mut ctx)?)
                                .map_err(|e| vortex_err!("chunk size does not fit in u64: {e}"))?
                        } else {
                            chunk.nbytes()
                        };

                    let compressed = compressor.compress_chunk(&chunk, &mut ctx)?;
                    let compressed_size = compressed.nbytes();
                    backpressure.record_ratio(uncompressed_size, compressed_size);

                    let output_reservation = backpressure.reserve_buffered(compressed_size);
                    drop(input_reservation);
                    Ok((sequence_id, compressed, defined, output_reservation))
                })
            })
            .buffered(self.concurrency)
            .map(|result: VortexResult<_>| {
                // The child counts the chunk when it takes it, so release the compressed bytes
                // here.
                result.and_then(|(sequence_id, compressed, defined, _output_reservation)| {
                    SequentialChunk::try_new(sequence_id, compressed, defined)
                })
            });

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, stream).sendable(),
                eof,
                &session,
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_io::runtime::single::block_on;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSessionExt;

    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::compressed::CompressingStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    const CHUNK_LEN: usize = 1024;

    fn constant_compressor(chunk: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        Ok(ConstantArray::new(7u64, chunk.len()).into_array())
    }

    #[test]
    fn compressing_records_the_ratio_and_releases_reservations() -> VortexResult<()> {
        let chunks = (0..4)
            .map(|_| Buffer::from_iter(0..CHUNK_LEN as u64).into_array())
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let backpressure = ctx.backpressure().clone();

        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            constant_compressor,
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = chunked.to_array_stream().sequenced(ptr);
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx, segments, stream, eof, &session)
                .await
        })?;

        let input_bytes = (4 * CHUNK_LEN * size_of::<u64>()) as f64;
        assert!(backpressure.compression_ratio() > 0.0);
        assert!(backpressure.compression_ratio() < 64.0 / input_bytes);
        assert_eq!(backpressure.pending_bytes(), 0);
        assert_eq!(backpressure.buffered_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn compressing_completes_with_zero_concurrency() -> VortexResult<()> {
        let src = Buffer::from_iter(0..10u64).into_array();
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            constant_compressor,
        )
        .with_concurrency(0);
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = src.to_array_stream().sequenced(ptr);
        let session = new_session().with_handle(TokioRuntime::current());
        let layout = tokio::time::timeout(
            Duration::from_secs(5),
            strategy.write_stream(ctx, segments, stream, eof, &session),
        )
        .await
        .expect("compression write stalled")?;
        assert_eq!(layout.row_count(), 10);
        Ok(())
    }

    #[tokio::test]
    async fn isolate_columns_and_only_reuse_state_within_enabled_columns() -> VortexResult<()> {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        use super::CompressorPlugin;

        struct Recorder {
            forks: Arc<AtomicUsize>,
            calls: AtomicUsize,
            reuse: bool,
        }

        impl CompressorPlugin for Recorder {
            fn compress_chunk(
                &self,
                chunk: &ArrayRef,
                _: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                let prior = self.calls.fetch_add(1, Ordering::Relaxed);
                assert!(prior == 0 || (self.reuse && prior == 1));
                Ok(chunk.clone())
            }

            fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
                self.forks.fetch_add(1, Ordering::Relaxed);
                Some(Arc::new(Self {
                    forks: Arc::clone(&self.forks),
                    calls: AtomicUsize::new(0),
                    reuse: self.reuse,
                }))
            }
        }

        let session = new_session().with_handle(TokioRuntime::current());
        for reuse in [true, false] {
            let forks = Arc::new(AtomicUsize::new(0));
            let strategy = CompressingStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                Recorder {
                    forks: Arc::clone(&forks),
                    calls: AtomicUsize::new(0),
                    reuse,
                },
            )
            .with_stateful(reuse);
            for offset in [0, 100] {
                let chunks = [
                    Buffer::from_iter(offset..offset + 8).into_array(),
                    Buffer::from_iter(offset + 8..offset + 16).into_array(),
                ];
                let dtype = chunks[0].dtype().clone();
                let input = ChunkedArray::try_new(chunks, dtype)?.into_array();
                let (ptr, eof) = SequenceId::root().split();
                strategy
                    .write_stream(
                        ArrayContext::empty().into(),
                        Arc::new(TestSegments::default()),
                        input.to_array_stream().sequenced(ptr),
                        eof,
                        &session,
                    )
                    .await?;
            }
            assert_eq!(forks.load(Ordering::Relaxed), if reuse { 2 } else { 4 });
        }
        Ok(())
    }
}
