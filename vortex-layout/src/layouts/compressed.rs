// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::Arc;

use async_stream::stream;
use async_stream::try_stream;
use async_trait::async_trait;
use futures::FutureExt as _;
use futures::Stream;
use futures::StreamExt as _;
use futures::channel::oneshot;
use futures::future::Shared;
use futures::lock::Mutex as AsyncMutex;
use futures::pin_mut;
use futures::select_biased;
use futures::stream;
use futures::stream::FuturesOrdered;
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
use vortex_btrblocks::ChunkOutcome;
use vortex_btrblocks::ChunkPlan;
use vortex_btrblocks::ColumnCompressor;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_io::runtime::Task;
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

/// The outcome of a chunk is visible to the chunk this many positions later, so at most this many
/// chunks of a [stateful column](ColumnCompressor) are compressed concurrently.
///
/// The bytes of a file depend on this value, so it must not depend on the machine.
const FEEDBACK_LAG: NonZeroU64 = match NonZeroU64::new(8) {
    Some(lag) => lag,
    None => unreachable!(),
};

/// Hands what the first run of a stream learned from its first chunk to the runs after it.
struct RunSeed {
    /// Taken by the first run.
    sender: Mutex<Option<oneshot::Sender<ColumnCompressor>>>,
    receiver: Shared<oneshot::Receiver<ColumnCompressor>>,
}

impl RunSeed {
    fn new() -> Self {
        let (sender, receiver) = oneshot::channel();
        Self {
            sender: Mutex::new(Some(sender)),
            receiver: receiver.shared(),
        }
    }
}

/// The compressor of one logical column, with the gate through which its first chunk warms it up.
#[derive(Clone)]
struct ColumnEntry {
    /// Keeps the template alive, so that its address identifies it for the whole write.
    _template: Arc<dyn CompressorPlugin>,
    compressor: Arc<dyn CompressorPlugin>,
    /// Holds `true` once a chunk has been compressed. Stateless compressors have no gate.
    warmed_up: Option<Arc<AsyncMutex<bool>>>,
    /// Shares the state of a [`CompressorPlugin::column`] between the runs of a stream.
    seed: Arc<RunSeed>,
}

impl ColumnEntry {
    /// Forks a column compressor from `template`, sharing the template when it is stateless.
    fn new(template: &Arc<dyn CompressorPlugin>) -> Self {
        let forked = template.fork();

        Self {
            _template: Arc::clone(template),
            warmed_up: forked.is_some().then(|| Arc::new(AsyncMutex::new(false))),
            compressor: forked.unwrap_or_else(|| Arc::clone(template)),
            seed: Arc::new(RunSeed::new()),
        }
    }
}

/// Identifies a column compressor by its template's address, branch path, and dtype.
type ColumnKey = (usize, Vec<u64>, DType);

/// The column compressors shared by every strategy participating in a single layout or file write.
///
/// Each logical column branch forks its own compressor via [`CompressorPlugin::fork`], so sibling
/// columns stay isolated and no state leaks across writes. Repeated runs of the same branch (such
/// as dictionary runs) share one compressor and its first-chunk gate.
#[derive(Clone, Default)]
pub(crate) struct CompressionScope {
    columns: Arc<Mutex<HashMap<ColumnKey, ColumnEntry>>>,
    path: Vec<u64>,
    /// Which run of a repeated stream this is, or `None` for a stream that is not repeated.
    run: Option<u64>,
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

    /// Derives a scope for run `run` of a stream, counted from zero.
    pub(crate) fn with_run(&self, run: u64) -> Self {
        let mut child = self.clone();
        child.run = Some(run);
        child
    }

    /// Returns the column compressor for `(template, self.path, dtype)`, forking it on first use.
    fn acquire(&self, dtype: &DType, template: &Arc<dyn CompressorPlugin>) -> ColumnEntry {
        let template_id = Arc::as_ptr(template).cast::<()>() as usize;

        self.columns
            .lock()
            .entry((template_id, self.path.clone(), dtype.clone()))
            .or_insert_with(|| ColumnEntry::new(template))
            .clone()
    }
}

/// A boxed compressor from arrays into compressed arrays.
///
/// Stateless plugins only implement [`Self::compress_chunk`]. Stateful plugins that reuse
/// compression plans or trained scheme state across chunks of a column override [`Self::fork`] to
/// instantiate an independent compressor per column.
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates a compressor with the same configuration and empty learned state, for a single
    /// logical column of one write.
    ///
    /// Stateless plugins inherit the default (`None`), sharing `self` across all columns.
    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        None
    }

    /// Creates a compressor for the chunks of one column, whose state the writer advances.
    ///
    /// The writer then observes outcomes on a fixed schedule, so that the file does not depend on
    /// the order in which chunks finish. It prefers this to [`Self::compress_chunk`] on a
    /// [fork](Self::fork), which has no such guarantee when it carries state.
    fn column(&self, _lag: NonZeroU64) -> Option<ColumnCompressor> {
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

    fn column(&self, lag: NonZeroU64) -> Option<ColumnCompressor> {
        self.as_ref().column(lag)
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

    fn column(&self, lag: NonZeroU64) -> Option<ColumnCompressor> {
        CascadingCompressor::column(self, lag)
    }
}

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn CompressorPlugin>> {
        self.plan_reuse()
            .is_some()
            .then(|| Arc::new(self.fork_column()) as Arc<dyn CompressorPlugin>)
    }

    fn column(&self, lag: NonZeroU64) -> Option<ColumnCompressor> {
        self.0.column(lag)
    }
}

/// Returns an instance of `plugin` that shares no learned state with it, or `plugin` itself when it
/// is stateless.
pub(crate) fn fork_isolated(plugin: &Arc<dyn CompressorPlugin>) -> Arc<dyn CompressorPlugin> {
    plugin.fork().unwrap_or_else(|| Arc::clone(plugin))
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

/// A compressed chunk on its way to the child writer.
struct CompressedChunk {
    sequence_id: SequenceId,
    array: ArrayRef,
    defined: Definedness,
    /// What a [`ColumnCompressor`] can learn from the chunk.
    outcome: Option<ChunkOutcome>,
    /// Counts the compressed bytes until the child writer takes the chunk.
    _reservation: BackpressureReservation,
}

impl CompressedChunk {
    fn into_sequential(self) -> VortexResult<SequentialChunk> {
        // The child counts the chunk when it takes it, so the compressed bytes are released here.
        SequentialChunk::try_new(self.sequence_id, self.array, self.defined)
    }
}

/// Compresses one chunk.
enum ChunkCompressor {
    Plugin(Arc<dyn CompressorPlugin>),
    Plan(ChunkPlan),
}

impl ChunkCompressor {
    fn compress(
        self,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, Option<ChunkOutcome>)> {
        match self {
            Self::Plugin(plugin) => Ok((plugin.compress_chunk(chunk, ctx)?, None)),
            Self::Plan(plan) => {
                let (array, outcome) = plan.compress(chunk, ctx)?;
                Ok((array, Some(outcome)))
            }
        }
    }
}

/// Spawns the compression of single chunks.
#[derive(Clone)]
struct ChunkSpawner {
    stats: Arc<[Stat]>,
    session: VortexSession,
    backpressure: Backpressure,
}

/// An uncompressed chunk, counted as pending until its compressed output is counted.
struct PendingChunk {
    chunk: SequentialChunk,
    reservation: BackpressureReservation,
}

impl ChunkSpawner {
    /// Counts `chunk` as pending input.
    fn accept(&self, chunk: SequentialChunk) -> PendingChunk {
        let reservation = self.backpressure.reserve_pending(chunk.array().nbytes());
        PendingChunk { chunk, reservation }
    }

    fn spawn(
        &self,
        pending: PendingChunk,
        compressor: ChunkCompressor,
    ) -> Task<VortexResult<CompressedChunk>> {
        let Self {
            stats,
            session,
            backpressure,
        } = self.clone();

        self.session.handle().spawn_cpu(move || {
            let (sequence_id, chunk, defined) = pending.chunk.into_parts();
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

            let (array, outcome) = compressor.compress(&chunk, &mut ctx)?;
            let compressed_size = array.nbytes();
            backpressure.record_ratio(uncompressed_size, compressed_size);

            let reservation = backpressure.reserve_buffered(compressed_size);
            drop(pending.reservation);
            Ok(CompressedChunk {
                sequence_id,
                array,
                defined,
                outcome,
                _reservation: reservation,
            })
        })
    }
}

/// Compresses the chunks of `stream` with `column`, which observes their outcomes on a fixed
/// schedule. Hands the column over to `seed` once it observed its first chunk.
fn compress_column(
    stream: SendableSequentialStream,
    mut column: ColumnCompressor,
    mut seed: Option<oneshot::Sender<ColumnCompressor>>,
    spawner: ChunkSpawner,
    concurrency: usize,
) -> impl Stream<Item = VortexResult<SequentialChunk>> + Send {
    enum Event {
        Compressed(VortexResult<CompressedChunk>),
        Input(Option<VortexResult<SequentialChunk>>),
    }

    try_stream! {
        let input = stream.fuse();
        pin_mut!(input);
        let mut running = FuturesOrdered::new();
        let mut waiting: Option<PendingChunk> = None;
        // Outcomes of compressed chunks that the column must not see yet.
        let mut outcomes: VecDeque<ChunkOutcome> = VecDeque::new();

        loop {
            let available = column.observed_outcomes() + outcomes.len() as u64;
            let can_plan = running.len() < concurrency && available >= column.required_outcomes();
            if can_plan && let Some(chunk) = waiting.take() {
                while column.observed_outcomes() < column.required_outcomes()
                    && let Some(outcome) = outcomes.pop_front()
                {
                    column.observe(outcome);
                }
                running.push_back(spawner.spawn(chunk, ChunkCompressor::Plan(column.plan())));
                continue;
            }

            // Keep taking results while the input is idle: the child may have to write them before
            // more input can arrive.
            let event = if waiting.is_some() {
                let compressed = running
                    .next()
                    .await
                    .ok_or_else(|| vortex_err!("a chunk waits for an outcome that never comes"))?;
                Event::Compressed(compressed)
            } else {
                select_biased! {
                    compressed = running.select_next_some() => Event::Compressed(compressed),
                    chunk = input.next() => Event::Input(chunk),
                    complete => break,
                }
            };

            match event {
                Event::Input(None) => {}
                Event::Input(Some(chunk)) => waiting = Some(spawner.accept(chunk?)),
                Event::Compressed(compressed) => {
                    let mut compressed = compressed?;
                    outcomes.extend(compressed.outcome.take());

                    // Every later chunk needs the first outcome, so the column can see it now.
                    if column.observed_outcomes() == 0 && let Some(first) = outcomes.pop_front() {
                        column.observe(first);
                        if let Some(seed) = seed.take() {
                            // There may be no other run to receive it.
                            drop(seed.send(column.clone()));
                        }
                    }
                    yield compressed.into_sequential()?;
                }
            }
        }
    }
}

/// Compresses the chunks of `stream` with one shared `plugin`, or with a new fork for each chunk if
/// `isolate` is set. `warmed_up` holds back the other chunks until the first one is compressed.
fn compress_with_plugin(
    mut stream: SendableSequentialStream,
    plugin: Arc<dyn CompressorPlugin>,
    isolate: bool,
    warmed_up: Option<Arc<AsyncMutex<bool>>>,
    spawner: ChunkSpawner,
    concurrency: usize,
) -> impl Stream<Item = VortexResult<SequentialChunk>> + Send {
    let compress = move |chunk: VortexResult<SequentialChunk>| {
        let plugin = if isolate {
            fork_isolated(&plugin)
        } else {
            Arc::clone(&plugin)
        };
        let task = chunk
            .map(|chunk| spawner.spawn(spawner.accept(chunk), ChunkCompressor::Plugin(plugin)));
        async move { task?.await?.into_sequential() }
    };

    stream! {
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
                let compressed = compress(chunk).await;
                *is_warm = true;
                drop(is_warm);
                yield compressed;
            }
        }

        let rest = stream::iter(first)
            .chain(stream)
            .map(compress)
            .buffered(concurrency);
        pin_mut!(rest);
        while let Some(chunk) = rest.next().await {
            yield chunk;
        }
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
        let spawner = ChunkSpawner {
            stats: Arc::clone(&self.stats),
            session: session.clone(),
            backpressure: ctx.backpressure().clone(),
        };

        let compressed = if self.stateful {
            let scope = ctx.compression_scope();
            let entry = scope.acquire(&dtype, &self.compressor);

            match entry.compressor.column(FEEDBACK_LAG) {
                Some(column) => {
                    let (column, seed) = match scope.run {
                        None => (column, None),
                        Some(0) => (column, entry.seed.sender.lock().take()),
                        // The first run drops the sender if it had no chunk to learn from.
                        Some(_) => (entry.seed.receiver.clone().await.unwrap_or(column), None),
                    };
                    compress_column(stream, column, seed, spawner, self.concurrency).boxed()
                }
                None => compress_with_plugin(
                    stream,
                    entry.compressor,
                    false,
                    entry.warmed_up,
                    spawner,
                    self.concurrency,
                )
                .boxed(),
            }
        } else {
            let plugin = Arc::clone(&self.compressor);
            compress_with_plugin(stream, plugin, true, None, spawner, self.concurrency).boxed()
        };
        let compressed_stream = SequentialStreamAdapter::new(dtype, compressed).sendable();

        self.child
            .write_stream(ctx, segment_sink, compressed_stream, eof, session)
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
    use vortex_array::arrays::VarBinViewArray;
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
    use vortex_btrblocks::schemes::string::FSSTScheme;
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
    use crate::segments::SegmentSource;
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
        // Run 1 starts from what run 0 learned from its first chunk, so all remaining chunks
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

    /// Writes a column of strings whose vocabulary drifts, and returns every segment. A segment
    /// holds the symbol table of the chunk that trained it.
    async fn write_drifting(concurrency: usize) -> VortexResult<Vec<Vec<u8>>> {
        let session = new_session().with_handle(TokioRuntime::current());
        vortex_file::register_default_encodings(&session);
        let chunks = (0..48u64)
            .map(|chunk| {
                // Uneven chunks finish out of order.
                let rows = 256 + chunk * 7 % 5 * 512;
                let vocabulary = chunk / 5;
                VarBinViewArray::from_iter_str((0..rows).map(|row| {
                    let word = (row * 31 + chunk) % 97 * (vocabulary * 7919 + 104_729);
                    format!("{vocabulary}/{word:x}/{:x}", word * 31)
                }))
                .into_array()
            })
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let input = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let compressor = BtrBlocksCompressor(
            CascadingCompressor::empty()
                .with_scheme(BitPackingScheme::v1())
                .with_scheme(FSSTScheme),
        );
        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            compressor,
        )
        .with_concurrency(concurrency);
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
        let actual = read_layout(&layout, &segments, &session).await?;
        assert_arrays_eq!(actual, input, &mut session.create_execution_ctx());

        let mut written = Vec::new();
        for chunk in layout.children()? {
            for id in chunk.segment_ids() {
                let segment = segments.request(id).await?;
                written.push(segment.to_host_sync().to_vec());
            }
        }
        Ok(written)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn segments_do_not_depend_on_concurrency() -> VortexResult<()> {
        let serial = write_drifting(1).await?;
        assert_eq!(serial.len(), 48);
        for concurrency in [2, 5, 32] {
            assert_eq!(write_drifting(concurrency).await?, serial);
        }
        Ok(())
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
}
