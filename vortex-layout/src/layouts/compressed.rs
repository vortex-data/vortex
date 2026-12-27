// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_stream::stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::lock::Mutex as AsyncMutex;
use futures::pin_mut;
use futures::stream;
use parking_lot::Mutex;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::Compressor;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// The compressor of one logical column, with the gate through which its first chunk warms it up.
#[derive(Clone)]
struct ColumnCompressor {
    compressor: Arc<dyn CompressorPlugin>,
    /// Holds `true` once a chunk has been compressed. Stateless compressors have no gate.
    warmed_up: Option<Arc<AsyncMutex<bool>>>,
}

impl ColumnCompressor {
    /// Forks a column compressor from a write-scoped one, sharing the latter when it is stateless.
    fn new(write: &Arc<dyn CompressorPlugin>) -> Self {
        match write.fork() {
            Some(compressor) => Self {
                compressor,
                warmed_up: Some(Arc::new(AsyncMutex::new(false))),
            },
            None => Self {
                compressor: Arc::clone(write),
                warmed_up: None,
            },
        }
    }
}

/// The compressors that one write derived from a single template plugin.
struct TemplateCompressors {
    /// Keeps the template alive, so that its address identifies it for the whole write.
    _template: Arc<dyn CompressorPlugin>,
    /// Write-scoped compressor that the column compressors are forked from.
    write: Arc<dyn CompressorPlugin>,
    /// Column compressors by branch path and dtype.
    columns: HashMap<(Vec<u64>, DType), ColumnCompressor>,
}

/// Write-scoped compression state shared by every strategy participating in a single layout or
/// file write.
///
/// Each distinct template [`CompressorPlugin`] gets at most one write-scoped instance per write
/// via [`CompressorPlugin::fork_write`], and each logical column branch `(template, path, dtype)`
/// forks an independent per-column compressor from that write-scoped instance via
/// [`CompressorPlugin::fork`]. Sibling columns therefore share write-scoped global scheme state
/// while keeping isolated per-column state, and repeated runs of the same branch (such as
/// dictionary runs) share one per-column compressor and chunk-0 warmup gate.
#[derive(Clone, Default)]
pub(crate) struct CompressionScope {
    /// Compressors by the address of their template.
    templates: Arc<Mutex<HashMap<usize, TemplateCompressors>>>,
    path: Vec<u64>,
}

impl CompressionScope {
    /// Creates a fresh root scope for a single write.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Derives a child scope for a deterministic logical sub-stream `branch`.
    pub(crate) fn child(&self, branch: u64) -> Self {
        let mut child = self.clone();
        child.path.push(branch);
        child
    }

    /// Returns the column compressor for `(template, self.path, dtype)`, forking it on first use.
    fn acquire(&self, dtype: &DType, template: &Arc<dyn CompressorPlugin>) -> ColumnCompressor {
        let template_id = Arc::as_ptr(template).cast::<()>() as usize;
        let mut templates = self.templates.lock();
        let entry = templates
            .entry(template_id)
            .or_insert_with(|| TemplateCompressors {
                _template: Arc::clone(template),
                write: template
                    .fork_write()
                    .unwrap_or_else(|| Arc::clone(template)),
                columns: HashMap::default(),
            });
        let write = &entry.write;

        entry
            .columns
            .entry((self.path.clone(), dtype.clone()))
            .or_insert_with(|| ColumnCompressor::new(write))
            .clone()
    }
}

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
        Compressor::fork(self).map(into_plugin)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork_write(self).map(into_plugin)
    }
}

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork(self).map(into_plugin)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork_write(self).map(into_plugin)
    }
}

impl CompressorPlugin for Arc<dyn Compressor> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork(self).map(into_plugin)
    }

    fn fork_write(&self) -> Option<Arc<dyn CompressorPlugin>> {
        Compressor::fork_write(self).map(into_plugin)
    }
}

/// Wraps a shared [`Compressor`] as a plugin.
fn into_plugin(compressor: Arc<dyn Compressor>) -> Arc<dyn CompressorPlugin> {
    Arc::new(compressor)
}

/// Returns an instance of `plugin` that shares no learned state with it, or `plugin` itself when it
/// is stateless.
pub(crate) fn fork_isolated(plugin: &Arc<dyn CompressorPlugin>) -> Arc<dyn CompressorPlugin> {
    plugin
        .fork_write()
        .or_else(|| plugin.fork())
        .unwrap_or_else(|| Arc::clone(plugin))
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
        let column = if stateful {
            ctx.compression_scope().acquire(&dtype, &self.compressor)
        } else {
            ColumnCompressor {
                compressor: Arc::clone(&self.compressor),
                warmed_up: None,
            }
        };
        let compressor = column.compressor;
        let warmed_up = column.warmed_up;

        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();
        let handle = session.handle();

        let spawn_chunk = move |chunk: VortexResult<SequentialChunk>| {
            let compressor = if stateful {
                Arc::clone(&compressor)
            } else {
                fork_isolated(&compressor)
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
                let uncompressed_size = if UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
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
        };

        fn finish_chunk<R>(
            result: VortexResult<(SequenceId, ArrayRef, Definedness, R)>,
        ) -> VortexResult<SequentialChunk> {
            // The child counts the chunk when it takes it, so release the compressed bytes here.
            result.and_then(|(sequence_id, compressed, defined, _output_reservation)| {
                SequentialChunk::try_new(sequence_id, compressed, defined)
            })
        }

        let concurrency = self.concurrency;
        let output = stream! {
            let mut stream = stream;
            let mut first = None;

            if let Some(warmed_up) = warmed_up {
                // Take the chunk before the lock, so that sibling runs never wait for our input.
                let Some(chunk) = stream.next().await else {
                    return;
                };

                let mut is_warm = warmed_up.lock().await;
                if *is_warm {
                    first = Some(chunk);
                } else {
                    let compressed = spawn_chunk(chunk).await;
                    *is_warm = true;
                    drop(is_warm);
                    yield finish_chunk(compressed);
                }
            }

            let rest = stream::iter(first)
                .chain(stream)
                .map(spawn_chunk)
                .buffered(concurrency)
                .map(finish_chunk);
            pin_mut!(rest);
            while let Some(chunk) = rest.next().await {
                yield chunk;
            }
        };
        let compressed_stream = SequentialStreamAdapter::new(dtype, output).sendable();

        self.child
            .write_stream(ctx, segment_sink, compressed_stream, eof, &session)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use async_trait::async_trait;
    use parking_lot::Mutex;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayId;
    use vortex_array::ArrayPlugin;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Dict as DictArrayEncoding;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::dict::dict_encode;
    use vortex_btrblocks::ArrayAndStats;
    use vortex_btrblocks::BtrBlocksCompressor;
    use vortex_btrblocks::CascadingCompressor;
    use vortex_btrblocks::Child;
    use vortex_btrblocks::CompressionEstimate;
    use vortex_btrblocks::CompressorContext;
    use vortex_btrblocks::Encoded;
    use vortex_btrblocks::EstimateVerdict;
    use vortex_btrblocks::PlanReuseOptions;
    use vortex_btrblocks::Scheme;
    use vortex_btrblocks::schemes::integer::BitPackingScheme;
    use vortex_btrblocks::schemes::integer::IntDictScheme;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::compressed::CompressingStrategy;
    use crate::layouts::compressed::CompressorPlugin;
    use crate::layouts::dict::Dict;
    use crate::layouts::dict::writer::DictLayoutConstraints;
    use crate::layouts::dict::writer::DictLayoutOptions;
    use crate::layouts::dict::writer::DictStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::struct_::writer::StructStrategy;
    use crate::segments::SegmentSinkRef;
    use crate::segments::TestSegments;
    use crate::sequence::SendableSequentialStream;
    use crate::sequence::SequenceId;
    use crate::sequence::SequencePointer;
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

    struct FailingStrategy;

    #[async_trait]
    impl LayoutStrategy for FailingStrategy {
        async fn write_stream(
            &self,
            _ctx: LayoutWriterContext,
            _segment_sink: SegmentSinkRef,
            _stream: SendableSequentialStream,
            _eof: SequencePointer,
            _session: &VortexSession,
        ) -> VortexResult<LayoutRef> {
            vortex_bail!("unexpected fallback")
        }
    }

    #[derive(Debug)]
    struct CountSelections(Arc<AtomicUsize>);

    impl Scheme for CountSelections {
        fn scheme_name(&self) -> &'static str {
            "test.count_selections"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            canonical.dtype().is_int()
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            self.0.fetch_add(1, Ordering::Relaxed);
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        }
    }

    async fn read_layout(
        layout: &LayoutRef,
        segments: &Arc<TestSegments>,
        session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        let reader = layout.new_reader(
            "".into(),
            Arc::<TestSegments>::clone(segments),
            session,
            &Default::default(),
        )?;
        let rows = layout.row_count();
        reader
            .projection_evaluation(
                &(0..rows),
                &root().bind(reader.dtype())?,
                MaskFuture::new_true(usize::try_from(rows)?),
            )?
            .await
    }

    async fn write_dict_runs(concurrency: usize) -> VortexResult<Vec<(ArrayId, u64)>> {
        const CHUNKS_PER_RUN: usize = 12;
        let session = new_session().with_handle(TokioRuntime::current());
        vortex_file::register_default_encodings(&session);
        let chunks = (0..2 * CHUNKS_PER_RUN)
            .map(|i| {
                let base = if i < CHUNKS_PER_RUN { 0 } else { 16 };
                let distinct = [16, 4, 8][i % 3];
                let values: Buffer<i64> = (0..4096).map(|row| base + row % distinct).collect();
                values.into_array()
            })
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let input = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let selections = Arc::new(AtomicUsize::new(0));
        let options = PlanReuseOptions::default()
            .with_challenge_after(None)
            .with_max_ratio_deviation(0.9)?;
        let compressor = BtrBlocksCompressor(
            CascadingCompressor::empty()
                .with_scheme(BitPackingScheme::v1())
                .with_scheme(CountSelections(Arc::clone(&selections)))
                .with_plan_reuse(Some(options)),
        );
        let codes = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            compressor,
        )
        .with_concurrency(concurrency);
        let strategy = DictStrategy::new(
            codes,
            FlatLayoutStrategy::default(),
            FailingStrategy,
            DictLayoutOptions {
                probe_len: 4096,
                constraints: DictLayoutConstraints {
                    max_len: 16,
                    ..Default::default()
                },
            },
            Arc::new(BtrBlocksCompressor(CascadingCompressor::new([
                IntDictScheme,
            ]))),
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                input.clone().to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await?;
        let runs = layout.children()?;
        assert_eq!(runs.len(), 2);
        // Chunk 0 of run 0 warms up the shared codes compressor; all remaining chunks and run 1
        // replay directly without re-running selection.
        assert_eq!(selections.load(Ordering::Relaxed), 1);
        let actual = read_layout(&layout, &segments, &session).await?;
        assert_arrays_eq!(actual, input, &mut session.create_execution_ctx());

        let mut choices = Vec::new();
        for run in runs {
            assert!(run.is::<Dict>());
            let codes = &run.children()?[1];
            for chunk in codes.children()? {
                if chunk.row_count() > 0 {
                    let array = read_layout(&chunk, &segments, &session).await?;
                    assert!(!array.is_canonical());
                    choices.push((array.encoding_id(), array.nbytes()));
                }
            }
        }
        assert_eq!(choices.len(), 2 * CHUNKS_PER_RUN);
        Ok(choices)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reuses_codes_across_dictionary_runs_concurrently() -> VortexResult<()> {
        tokio::time::timeout(Duration::from_secs(30), async {
            let serial = write_dict_runs(1).await?;
            assert_eq!(write_dict_runs(4).await?, serial);
            VortexResult::Ok(())
        })
        .await
        .expect("dictionary runs stalled")
    }

    #[tokio::test]
    async fn struct_columns_fork_independently() -> VortexResult<()> {
        struct CountingForkCompressor {
            forks: Arc<AtomicUsize>,
        }

        impl CompressorPlugin for CountingForkCompressor {
            fn compress_chunk(
                &self,
                chunk: &ArrayRef,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                Ok(chunk.clone())
            }

            fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
                self.forks.fetch_add(1, Ordering::Relaxed);
                Some(Arc::new(Self {
                    forks: Arc::clone(&self.forks),
                }))
            }
        }

        let session = new_session().with_handle(TokioRuntime::current());
        let chunk = StructArray::from_fields(&[
            ("a", Buffer::from_iter(0..128u64).into_array()),
            ("b", Buffer::from_iter(1000..1128u64).into_array()),
        ])?
        .into_array();

        for stateful in [true, false] {
            let forks = Arc::new(AtomicUsize::new(0));
            let compressing = CompressingStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                CountingForkCompressor {
                    forks: Arc::clone(&forks),
                },
            )
            .with_stateful(stateful);
            let strategy = StructStrategy::new(
                Arc::new(FlatLayoutStrategy::default()),
                Arc::new(compressing),
            );
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments,
                    chunk.clone().to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            assert_eq!(forks.load(Ordering::Relaxed), 2);
        }
        Ok(())
    }

    #[tokio::test]
    async fn chunks_above_the_compressor_share_one_fork() -> VortexResult<()> {
        struct CountForks(Arc<AtomicUsize>);

        impl CompressorPlugin for CountForks {
            fn compress_chunk(
                &self,
                chunk: &ArrayRef,
                _ctx: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                Ok(chunk.clone())
            }

            fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Some(Arc::new(Self(Arc::clone(&self.0))))
            }
        }

        let session = new_session().with_handle(TokioRuntime::current());
        let forks = Arc::new(AtomicUsize::new(0));
        let strategy = ChunkedLayoutStrategy::new(CompressingStrategy::new(
            FlatLayoutStrategy::default(),
            CountForks(Arc::clone(&forks)),
        ));

        let chunks = [
            Buffer::from_iter(0..8u64).into_array(),
            Buffer::from_iter(8..16u64).into_array(),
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

        assert_eq!(forks.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[tokio::test]
    async fn isolate_columns_and_only_reuse_state_within_enabled_columns() -> VortexResult<()> {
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

    #[tokio::test]
    async fn struct_columns_share_write_global_state_without_leaking_across_writes()
    -> VortexResult<()> {
        #[derive(Debug)]
        struct WriteTracker {
            write_id: usize,
            encodes: AtomicUsize,
        }

        #[derive(Debug)]
        struct GlobalTrackingScheme {
            next_write_id: Arc<AtomicUsize>,
            observed: Arc<Mutex<Vec<(usize, usize)>>>,
        }

        impl Scheme for GlobalTrackingScheme {
            fn scheme_name(&self) -> &'static str {
                "test.layout_write_global"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_int()
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                vec![DictArrayEncoding.id()]
            }

            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                _ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(10.0))
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let col_gen = ctx.state::<usize>().copied().unwrap_or(0);
                let tracker = ctx
                    .get_or_init_global_state(|| WriteTracker {
                        write_id: self.next_write_id.fetch_add(1, Ordering::Relaxed),
                        encodes: AtomicUsize::new(0),
                    })
                    .expect("stateful write must attach write-scoped shared state");
                tracker.encodes.fetch_add(1, Ordering::Relaxed);
                self.observed.lock().push((tracker.write_id, col_gen));

                let dict = dict_encode(data.array(), exec_ctx)?;
                let values = dict.values().clone();
                let codes = dict.codes().clone();
                Ok(Encoded::new(
                    Vec::new(),
                    vec![Child::new(self, 0, values), Child::new(self, 1, codes)],
                    |children, _| {
                        let [values, codes] = children.kept()?;
                        Ok(DictArray::try_new(codes, values)?.into_array())
                    },
                )
                .with_state(col_gen + 1))
            }
        }

        let session = new_session().with_handle(TokioRuntime::current());
        let next_write_id = Arc::new(AtomicUsize::new(0));
        let observed = Arc::new(Mutex::new(Vec::new()));
        let options = PlanReuseOptions::default()
            .with_challenge_after(None)
            .with_max_ratio_deviation(0.9)?;
        let compressor = BtrBlocksCompressor(
            CascadingCompressor::empty()
                .with_scheme(GlobalTrackingScheme {
                    next_write_id: Arc::clone(&next_write_id),
                    observed: Arc::clone(&observed),
                })
                .with_plan_reuse(Some(options)),
        );
        // Single strategy reused across two separate file/layout writes.
        let compressing = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            compressor,
        )
        .with_concurrency(1);
        let strategy = StructStrategy::new(
            Arc::new(FlatLayoutStrategy::default()),
            Arc::new(compressing),
        );

        let make_struct_chunk = |base: i64| -> VortexResult<ArrayRef> {
            let a: Buffer<i64> = (0..256).map(|i| base + (i % 8)).collect();
            let b: Buffer<i64> = (0..256).map(|i| base + 1000 + (i % 8)).collect();
            Ok(
                StructArray::from_fields(&[("a", a.into_array()), ("b", b.into_array())])?
                    .into_array(),
            )
        };

        for write_idx in 0..2 {
            let chunks = vec![make_struct_chunk(0)?, make_struct_chunk(16)?];
            let dtype = chunks[0].dtype().clone();
            let input = ChunkedArray::try_new(chunks, dtype)?.into_array();
            let (ptr, eof) = SequenceId::root().split();
            strategy
                .write_stream(
                    LayoutWriterContext::new(ArrayContext::empty()),
                    Arc::new(TestSegments::default()),
                    input.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            assert_eq!(next_write_id.load(Ordering::Relaxed), write_idx + 1);
        }

        let mut events = observed.lock().clone();
        events.sort_unstable();
        // Write 0: both columns share write_id 0, each advancing its own col_gen 0 -> 1.
        // Write 1: both columns share write_id 1 (reset across writes), each col_gen 0 -> 1.
        assert_eq!(
            events,
            vec![
                (0, 0),
                (0, 0),
                (0, 1),
                (0, 1),
                (1, 0),
                (1, 0),
                (1, 1),
                (1, 1),
            ]
        );
        Ok(())
    }
}
