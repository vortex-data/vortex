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
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::schemes::binary::BinaryDictScheme;
use vortex_btrblocks::schemes::decimal::DecimalDictScheme;
use vortex_btrblocks::schemes::float::FloatDictScheme;
use vortex_btrblocks::schemes::integer::IntDictScheme;
use vortex_btrblocks::schemes::string::StringDictScheme;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::layouts::dict::writer::DictLayoutTypes;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// A boxed compressor function from arrays into compressed arrays.
///
/// API consumers are free to implement this trait to provide new plugin compressors.
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Returns which column data types may use an outer shared dictionary layout when paired with
    /// this compressor.
    ///
    /// Defaults to [`DictLayoutTypes::all()`] for opaque plugins; [`BtrBlocksCompressor`] derives
    /// the enabled types from its configured dictionary schemes.
    fn dict_layout_types(&self) -> DictLayoutTypes {
        DictLayoutTypes::all()
    }
}

impl CompressorPlugin for Arc<dyn CompressorPlugin> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress_chunk(chunk, ctx)
    }

    fn dict_layout_types(&self) -> DictLayoutTypes {
        self.as_ref().dict_layout_types()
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

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn dict_layout_types(&self) -> DictLayoutTypes {
        DictLayoutTypes {
            integers: self.has_scheme(IntDictScheme.id()),
            floats: self.has_scheme(FloatDictScheme.id()),
            decimals: self.has_scheme(DecimalDictScheme.id()),
            utf8: self.has_scheme(StringDictScheme.id()),
            binary: self.has_scheme(BinaryDictScheme.id()),
        }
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
}

impl CompressingStrategy {
    /// Create a new compressing layout strategy with the given child strategy and compressor.
    pub fn new<S: LayoutStrategy, C: CompressorPlugin>(child: S, compressor: C) -> Self {
        Self {
            child: Arc::new(child),
            compressor: Arc::new(compressor),
            stats: Stat::all().collect(),
            concurrency: get_available_parallelism().unwrap_or(1),
        }
    }

    /// Sets the number of chunks compressed concurrently.
    ///
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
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
        let compressor = Arc::clone(&self.compressor);
        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();

        let handle = session.handle();
        let stream = stream
            .map(move |chunk| {
                let compressor = Arc::clone(&compressor);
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
}
