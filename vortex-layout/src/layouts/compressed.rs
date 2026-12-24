// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_stream::stream;
use async_trait::async_trait;
use futures::FutureExt as _;
use futures::StreamExt as _;
use futures::channel::oneshot;
use futures::future::Shared;
use futures::pin_mut;
use parking_lot::Mutex;
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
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

type SlotMap = FxHashMap<(Vec<u64>, DType), Arc<ColumnCompressorSlot>>;

/// Shared table of forked per-column compressors scoped to a group of related layout runs
/// (such as dictionary runs of one column).
///
/// Sibling sub-streams derive distinct [`Self::child`] branches so streams with the same dtype
/// keep independent compressors while repeated runs of the same branch share one forked instance.
#[derive(Clone, Default)]
pub(crate) struct PlanReuseScope {
    slots: Arc<RwLock<SlotMap>>,
    path: Vec<u64>,
}

impl PlanReuseScope {
    /// Creates a fresh root scope.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Derives a child scope for a deterministic logical sub-stream `branch`.
    pub(crate) fn child(&self, branch: u64) -> Self {
        let mut path = Vec::with_capacity(self.path.len() + 1);
        path.extend_from_slice(&self.path);
        path.push(branch);
        Self {
            slots: Arc::clone(&self.slots),
            path,
        }
    }

    /// Acquires the forked column compressor and warmup role for `(self.path, dtype)`.
    ///
    /// Returns `None` when `base` is stateless (`base.fork()` returns `None`).
    fn acquire(
        &self,
        dtype: &DType,
        base: &Arc<dyn CompressorPlugin>,
    ) -> Option<(Arc<dyn CompressorPlugin>, WarmupRole)> {
        let key = (self.path.clone(), dtype.clone());
        let slot = {
            let slots = self.slots.read();
            slots.get(&key).cloned()
        }
        .unwrap_or_else(|| {
            let mut slots = self.slots.write();
            Arc::clone(
                slots
                    .entry(key)
                    .or_insert_with(|| Arc::new(ColumnCompressorSlot::new(base.fork()))),
            )
        });
        let compressor = slot.compressor.clone()?;
        Some((compressor, slot.begin_warmup()))
    }
}

/// Coordinates one-time chunk-0 warmup for a shared per-column compressor.
enum WarmupState {
    Unstarted,
    InProgress(Shared<oneshot::Receiver<()>>),
    Done,
}

/// Drops to mark chunk-0 warmup finished and wake any concurrent sibling runs.
struct WarmupGuard {
    state: Arc<Mutex<WarmupState>>,
    tx: Option<oneshot::Sender<()>>,
}

impl Drop for WarmupGuard {
    fn drop(&mut self) {
        *self.state.lock() = WarmupState::Done;
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(());
        }
    }
}

/// Role assigned to a `CompressingStrategy::write_stream` invocation for a stateful column.
enum WarmupRole {
    /// Compress chunk 0 before fanning out chunks `1..N`, releasing any `WarmupGuard` afterward.
    Warm(Option<WarmupGuard>),
    /// Wait for another run in the same scope to finish chunk-0 warmup before fanning out.
    Wait(Shared<oneshot::Receiver<()>>),
    /// Warmup already completed; stream immediately at full concurrency.
    Ready,
}

/// Shared forked compressor and warmup gate for a single `(branch_path, dtype)` slot.
struct ColumnCompressorSlot {
    compressor: Option<Arc<dyn CompressorPlugin>>,
    warmup: Arc<Mutex<WarmupState>>,
}

impl ColumnCompressorSlot {
    fn new(compressor: Option<Arc<dyn CompressorPlugin>>) -> Self {
        Self {
            compressor,
            warmup: Arc::new(Mutex::new(WarmupState::Unstarted)),
        }
    }

    fn begin_warmup(&self) -> WarmupRole {
        let mut guard = self.warmup.lock();
        match &*guard {
            WarmupState::Unstarted => {
                let (tx, rx) = oneshot::channel();
                *guard = WarmupState::InProgress(rx.shared());
                WarmupRole::Warm(Some(WarmupGuard {
                    state: Arc::clone(&self.warmup),
                    tx: Some(tx),
                }))
            }
            WarmupState::InProgress(ready) => WarmupRole::Wait(ready.clone()),
            WarmupState::Done => WarmupRole::Ready,
        }
    }
}

/// A boxed compressor from arrays into compressed arrays.
///
/// Stateless plugins only implement [`Self::compress_chunk`]. Stateful plugins that reuse
/// compression plans or trained scheme state across chunks of a column can also override
/// [`Self::fork`] to instantiate an independent compressor per column.
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates an independent compressor instance for a single logical column, if stateful.
    ///
    /// Stateless plugins inherit the default (`None`), sharing `self` across all columns.
    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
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
        let stateful_column = if self.stateful {
            match ctx.plan_reuse_scope() {
                Some(scope) => scope.acquire(&dtype, &self.compressor),
                None => self
                    .compressor
                    .fork()
                    .map(|forked| (forked, WarmupRole::Warm(None))),
            }
        } else {
            None
        };

        let (compressor, warmup) = match stateful_column {
            Some((forked, warmup)) => (forked, Some(warmup)),
            None => (Arc::clone(&self.compressor), None),
        };
        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();
        let handle = session.handle();

        let stateful = self.stateful;
        let spawn_chunk = move |chunk: VortexResult<SequentialChunk>| {
            let compressor = if stateful {
                Arc::clone(&compressor)
            } else {
                compressor.fork().unwrap_or_else(|| Arc::clone(&compressor))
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
        let compressed_stream: SendableSequentialStream = match warmup {
            None => SequentialStreamAdapter::new(
                dtype,
                stream
                    .map(spawn_chunk)
                    .buffered(concurrency)
                    .map(finish_chunk),
            )
            .sendable(),
            Some(warmup) => {
                let output = stream! {
                    let mut stream = stream;
                    match warmup {
                        WarmupRole::Warm(guard) => {
                            let Some(first) = stream.next().await else {
                                drop(guard);
                                return;
                            };
                            let first_result = spawn_chunk(first).await;
                            // Release any sibling run as soon as chunk 0 warms up the compressor.
                            drop(guard);
                            yield finish_chunk(first_result);
                        }
                        WarmupRole::Wait(ready) => {
                            let _ = ready.await;
                        }
                        WarmupRole::Ready => {}
                    }

                    let rest = stream
                        .map(spawn_chunk)
                        .buffered(concurrency)
                        .map(finish_chunk);
                    pin_mut!(rest);
                    while let Some(item) = rest.next().await {
                        yield item;
                    }
                };
                SequentialStreamAdapter::new(dtype, output).sendable()
            }
        };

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
    use vortex_array::ArrayContext;
    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_btrblocks::ArrayAndStats;
    use vortex_btrblocks::BtrBlocksCompressor;
    use vortex_btrblocks::CascadingCompressor;
    use vortex_btrblocks::CompressionEstimate;
    use vortex_btrblocks::CompressorContext;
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
}
