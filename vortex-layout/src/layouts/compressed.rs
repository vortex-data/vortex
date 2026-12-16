// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::FutureExt as _;
use futures::StreamExt as _;
use futures::channel::oneshot;
use futures::future::Shared;
use parking_lot::Mutex;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::PlanReuse;
use vortex_btrblocks::PlanReuseOptions;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;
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

/// A boxed compressor function from arrays into compressed arrays.
///
/// API consumers are free to implement this trait to provide new plugin compressors.
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Compresses one chunk of a stream, reusing the decisions of earlier chunks.
    ///
    /// `reuse` is the BtrBlocks [`PlanReuse`] state managed by [`CompressingStrategy`] when plan
    /// reuse is enabled. Plugins that do not use BtrBlocks plan reuse only need to implement
    /// [`Self::compress_chunk`]; the default implementation ignores `reuse` and delegates to it.
    fn compress_stream_chunk(
        &self,
        chunk: &ArrayRef,
        reuse: &PlanReuse,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let _ = reuse;
        self.compress_chunk(chunk, ctx)
    }
}

impl CompressorPlugin for Arc<dyn CompressorPlugin> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress_chunk(chunk, ctx)
    }

    fn compress_stream_chunk(
        &self,
        chunk: &ArrayRef,
        reuse: &PlanReuse,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.as_ref().compress_stream_chunk(chunk, reuse, ctx)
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

    fn compress_stream_chunk(
        &self,
        chunk: &ArrayRef,
        reuse: &PlanReuse,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.compress_reusing(chunk, reuse, ctx)
    }
}

/// Stable logical stream identity within a [`PlanReuseScopeQueue`]: the deterministic branch path
/// from the scope root plus the stream's [`DType`].
type PlanReuseKey = (Vec<u64>, DType);

/// Produces sequential [`PlanReuseScope`] turns that share one [`PlanReuse`] per logical stream
/// across runs of a column (for example, the runs of a dictionary layout) without racing.
#[derive(Debug, Default)]
pub(crate) struct PlanReuseScopeQueue {
    reuse: Arc<Mutex<HashMap<PlanReuseKey, Arc<PlanReuse>>>>,
    prev_wait: Option<Shared<oneshot::Receiver<()>>>,
}

impl PlanReuseScopeQueue {
    pub(crate) fn next_run(&mut self) -> PlanReuseScope {
        let (release, next_wait) = oneshot::channel();
        let wait = self.prev_wait.replace(next_wait.shared());
        PlanReuseScope {
            path: Vec::new(),
            reuse: Arc::clone(&self.reuse),
            claimed: Arc::new(Mutex::new(HashSet::new())),
            wait,
            release: Arc::new(release),
        }
    }
}

/// Shares one [`PlanReuse`] per logical stream across sequential runs below a writer context.
///
/// Composite strategies that fan out into multiple child streams derive a deterministic child
/// scope with [`PlanReuseScope::child`] so sibling streams of the same [`DType`] each keep their
/// own persistent plan history regardless of task scheduling order. Every stream in a run awaits
/// the previous run's completion through the shared `wait` handle, and the next run waits until
/// every clone of `release` in this run has dropped. If a strategy still spawns duplicate streams
/// under the exact same path and [`DType`] within a single run, only the first claims the shared
/// [`PlanReuse`] and later claimants use an isolated [`PlanReuse`].
#[derive(Debug, Clone)]
pub(crate) struct PlanReuseScope {
    path: Vec<u64>,
    reuse: Arc<Mutex<HashMap<PlanReuseKey, Arc<PlanReuse>>>>,
    claimed: Arc<Mutex<HashSet<PlanReuseKey>>>,
    wait: Option<Shared<oneshot::Receiver<()>>>,
    release: Arc<oneshot::Sender<()>>,
}

#[derive(Debug)]
struct PlanReuseTurn {
    wait: Option<Shared<oneshot::Receiver<()>>>,
    _release: Arc<oneshot::Sender<()>>,
}

impl PlanReuseScope {
    /// Derives a deterministic child scope for a logical sub-stream (such as a struct field or
    /// list child) within the same run.
    pub(crate) fn child(&self, branch: u64) -> Self {
        let mut path = Vec::with_capacity(self.path.len() + 1);
        path.extend_from_slice(&self.path);
        path.push(branch);
        Self {
            path,
            reuse: Arc::clone(&self.reuse),
            claimed: Arc::clone(&self.claimed),
            wait: self.wait.clone(),
            release: Arc::clone(&self.release),
        }
    }

    fn acquire(
        &self,
        dtype: &DType,
        initial: PlanReuse,
    ) -> (Arc<PlanReuse>, Option<PlanReuseTurn>) {
        let key = (self.path.clone(), dtype.clone());
        if !self.claimed.lock().insert(key.clone()) {
            return (Arc::new(initial), None);
        }
        let reuse = Arc::clone(
            self.reuse
                .lock()
                .entry(key)
                .or_insert_with(|| Arc::new(initial)),
        );
        let turn = PlanReuseTurn {
            wait: self.wait.clone(),
            _release: Arc::clone(&self.release),
        };
        (reuse, Some(turn))
    }
}

/// Maximum number of chunks compressed per wave after the initial plan is established.
///
/// Keeping the wave size independent of `concurrency` ensures that plan snapshots and commits
/// produce identical output regardless of machine core count.
const PLAN_REUSE_WAVE_SIZE: usize = 16;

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
    plan_reuse: Option<PlanReuseOptions>,
}

impl CompressingStrategy {
    /// Create a new compressing layout strategy with the given child strategy and compressor.
    pub fn new<S: LayoutStrategy, C: CompressorPlugin>(child: S, compressor: C) -> Self {
        Self {
            child: Arc::new(child),
            compressor: Arc::new(compressor),
            stats: Stat::all().collect(),
            concurrency: get_available_parallelism().unwrap_or(1),
            plan_reuse: None,
        }
    }

    /// Sets the number of chunks compressed concurrently.
    ///
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// Override how the chunks of one stream reuse the scheme decisions of earlier chunks, or
    /// pass `None` to select schemes for each chunk separately.
    ///
    /// Reuse is off by default. When it is on, the strategy chooses wave boundaries from the plan
    /// and its comparison schedule, independently of `concurrency`. This can limit how many
    /// chunks are in progress at the same time.
    pub fn with_plan_reuse(mut self, plan_reuse: Option<PlanReuseOptions>) -> Self {
        self.plan_reuse = plan_reuse;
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

        let spawn_chunk = move |chunk: VortexResult<SequentialChunk>,
                                chunk_reuse: Option<PlanReuse>| {
            let compressor = Arc::clone(&compressor);
            let stats = Arc::clone(&stats);
            let session = compute_session.clone();
            let backpressure = backpressure.clone();

            // Count the input as pending until its compressed output is counted.
            let input_reservation = chunk
                .as_ref()
                .ok()
                .map(|chunk| backpressure.reserve_pending(chunk.array().nbytes()));

            handle.spawn_cpu(move || {
                let (sequence_id, chunk, defined) = chunk?.into_parts();
                let mut ctx = session.create_execution_ctx();
                // Compute the stats for the chunk prior to compression. The exact
                // uncompressed size is measured once here and cached for the compressor.
                for &stat in stats.iter() {
                    vortex_aggregates::compute_stat(&chunk, stat, &mut ctx)?;
                }
                let uncompressed_size = if UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
                    u64::try_from(uncompressed_size_in_bytes(&chunk, &mut ctx)?)
                        .map_err(|e| vortex_err!("chunk size does not fit in u64: {e}"))?
                } else {
                    chunk.nbytes()
                };

                let compressed = match chunk_reuse.as_ref() {
                    Some(reuse) => compressor.compress_stream_chunk(&chunk, reuse, &mut ctx)?,
                    None => compressor.compress_chunk(&chunk, &mut ctx)?,
                };
                let compressed_size = compressed.nbytes();
                backpressure.record_ratio(uncompressed_size, compressed_size);

                let output_reservation = backpressure.reserve_buffered(compressed_size);
                drop(input_reservation);
                let chunk = SequentialChunk::try_new(sequence_id, compressed, defined)?;
                Ok::<_, VortexError>((chunk, chunk_reuse, output_reservation))
            })
        };

        let Some(options) = self.plan_reuse else {
            let stream = stream
                .map(move |chunk| spawn_chunk(chunk, None))
                .buffered(self.concurrency)
                .map(|result: VortexResult<_>| {
                    // The child counts the chunk when it takes it, so release the compressed bytes
                    // here.
                    result.map(|(chunk, _, _output_reservation)| chunk)
                });

            return self
                .child
                .write_stream(
                    ctx,
                    segment_sink,
                    SequentialStreamAdapter::new(dtype, stream).sendable(),
                    eof,
                    &session,
                )
                .await;
        };

        let initial = PlanReuse::try_new(options)?;
        let (reuse, turn) = match ctx.plan_reuse_scope() {
            Some(scope) => scope.acquire(&dtype, initial),
            None => (Arc::new(initial), None),
        };
        let concurrency = self.concurrency.max(1);
        let compressed_stream = try_stream! {
            // Keep `_release` alive until this stream finishes so later runs in the same
            // `PlanReuseScope` observe committed plan updates in run order.
            let _release = match turn {
                Some(turn) => {
                    if let Some(wait) = turn.wait {
                        let _ = wait.await;
                    }
                    Some(turn._release)
                }
                None => None,
            };

            let mut stream = stream;
            let mut first_wave = !reuse.has_plan();
            loop {
                // Establish the initial plan from one chunk before fanning out so subsequent
                // chunks can replay it. Commit a due comparison before scheduling more
                // chunks, since a constant can leave the comparison pending.
                let mut wave_state = reuse.begin_wave();
                let wave_limit = if first_wave {
                    1
                } else {
                    wave_state.chunk_limit(PLAN_REUSE_WAVE_SIZE)
                };
                first_wave = false;
                let mut wave_commits = Vec::with_capacity(wave_limit);
                let mut yielded = 0usize;

                let mut wave = stream
                    .by_ref()
                    .take(wave_limit)
                    .map(|chunk| spawn_chunk(chunk, Some(wave_state.next_chunk())))
                    .buffered(concurrency);

                while let Some(result) = wave.next().await {
                    let (chunk, chunk_reuse, output_reservation) = result?;
                    yielded += 1;
                    if let Some(chunk_reuse) = chunk_reuse {
                        wave_commits.push(chunk_reuse);
                    }
                    // The child counts the chunk when it takes it, so release the compressed
                    // bytes before yielding across the suspend point.
                    drop(output_reservation);
                    yield chunk;
                }

                drop(wave);
                wave_state.commit(&reuse, wave_commits);

                if yielded < wave_limit {
                    break;
                }
            }
        };

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, Box::pin(compressed_stream)).sendable(),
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

    use async_trait::async_trait;
    use futures::StreamExt as _;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_btrblocks::PlanReuse;
    use vortex_btrblocks::PlanReuseOptions;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_io::runtime::single::block_on;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::compressed::CompressingStrategy;
    use crate::layouts::compressed::PlanReuseScopeQueue;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::SegmentSinkRef;
    use crate::segments::TestSegments;
    use crate::sequence::SendableSequentialStream;
    use crate::sequence::SequenceId;
    use crate::sequence::SequencePointer;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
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

    /// A child strategy that records the buffered bytes of the write each time it takes a chunk.
    struct ObserveBufferedBytes {
        child: Arc<dyn LayoutStrategy>,
        observed: Arc<Mutex<Vec<u64>>>,
    }

    #[async_trait]
    impl LayoutStrategy for ObserveBufferedBytes {
        async fn write_stream(
            &self,
            ctx: LayoutWriterContext,
            segment_sink: SegmentSinkRef,
            stream: SendableSequentialStream,
            eof: SequencePointer,
            session: &VortexSession,
        ) -> VortexResult<LayoutRef> {
            let dtype = stream.dtype().clone();
            let backpressure = ctx.backpressure().clone();
            let observed = Arc::clone(&self.observed);

            let stream =
                stream.inspect(move |_| observed.lock().push(backpressure.buffered_bytes()));

            self.child
                .write_stream(
                    ctx,
                    segment_sink,
                    SequentialStreamAdapter::new(dtype, stream).sendable(),
                    eof,
                    session,
                )
                .await
        }
    }

    /// The child counts a chunk when it takes it. Thus, the compressed output must not stay
    /// reserved while the child holds the chunk.
    #[rstest]
    #[case::without_plan_reuse(None)]
    #[case::with_plan_reuse(Some(PlanReuseOptions::default()))]
    fn child_takes_chunks_without_compressed_reservation(
        #[case] plan_reuse: Option<PlanReuseOptions>,
    ) -> VortexResult<()> {
        let chunks = (0..4)
            .map(|_| Buffer::from_iter(0..CHUNK_LEN as u64).into_array())
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let observed = Arc::new(Mutex::new(Vec::new()));
        let child = ObserveBufferedBytes {
            child: Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
            observed: Arc::clone(&observed),
        };

        // With one chunk in progress, no other compressed output can be reserved.
        let strategy = CompressingStrategy::new(child, constant_compressor)
            .with_concurrency(1)
            .with_plan_reuse(plan_reuse);

        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = chunked.to_array_stream().sequenced(ptr);
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx, segments, stream, eof, &session)
                .await
        })?;

        assert_eq!(*observed.lock(), vec![0; 4]);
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
    async fn plan_reuse_scope_gates_all_streams_and_isolates_duplicate_dtypes() -> VortexResult<()>
    {
        let u64_dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
        let i64_dtype = DType::Primitive(PType::I64, Nullability::NonNullable);

        let mut queue = PlanReuseScopeQueue::default();
        let run1 = queue.next_run();
        let run2 = queue.next_run();

        // Run 1 starts two concurrent streams of distinct dtypes, plus a second stream of the
        // same dtype (e.g. a zone-map stat column).
        let (r1_u64, t1_u64) = run1.acquire(&u64_dtype, PlanReuse::default());
        let (r1_i64, t1_i64) = run1.acquire(&i64_dtype, PlanReuse::default());
        let (r1_u64_dup, t1_u64_dup) = run1.acquire(&u64_dtype, PlanReuse::default());
        drop(run1);

        assert!(t1_u64.is_some());
        assert!(t1_i64.is_some());
        // The duplicate dtype in the same run gets an isolated PlanReuse and no shared turn.
        assert!(t1_u64_dup.is_none());
        assert!(!Arc::ptr_eq(&r1_u64, &r1_u64_dup));

        // Run 2 acquires both dtypes and shares the same PlanReuse instances as run 1's primaries.
        let (r2_u64, t2_u64) = run2.acquire(&u64_dtype, PlanReuse::default());
        let (r2_i64, t2_i64) = run2.acquire(&i64_dtype, PlanReuse::default());
        drop(run2);
        assert!(Arc::ptr_eq(&r1_u64, &r2_u64));
        assert!(Arc::ptr_eq(&r1_i64, &r2_i64));

        let mut wait_u64 = t2_u64.expect("run2 u64 turn").wait.expect("run2 u64 wait");
        let mut wait_i64 = t2_i64.expect("run2 i64 turn").wait.expect("run2 i64 wait");

        // Dropping only one stream of run 1 must NOT release either stream of run 2.
        drop(t1_u64);
        assert!(futures::poll!(&mut wait_u64).is_pending());
        assert!(futures::poll!(&mut wait_i64).is_pending());

        // Dropping the remaining stream of run 1 releases both streams of run 2.
        drop(t1_i64);
        let _ = wait_u64.await;
        let _ = wait_i64.await;

        Ok(())
    }

    #[tokio::test]
    async fn plan_reuse_scope_branches_keep_distinct_histories_across_task_orders()
    -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        let mut queue = PlanReuseScopeQueue::default();
        let run1 = queue.next_run();
        let run2 = queue.next_run();

        // Run 1 acquires branch 0 then branch 1 with the same dtype.
        let (r1_b0, t1_b0) = run1.child(0).acquire(&dtype, PlanReuse::default());
        let (r1_b1, t1_b1) = run1.child(1).acquire(&dtype, PlanReuse::default());
        drop(run1);

        assert!(t1_b0.is_some());
        assert!(t1_b1.is_some());
        assert!(!Arc::ptr_eq(&r1_b0, &r1_b1));

        // Run 2 acquires branch 1 BEFORE branch 0 (opposite scheduling order) and must still bind
        // each branch to its own prior PlanReuse history.
        let (r2_b1, t2_b1) = run2.child(1).acquire(&dtype, PlanReuse::default());
        let (r2_b0, t2_b0) = run2.child(0).acquire(&dtype, PlanReuse::default());
        drop(run2);

        assert!(Arc::ptr_eq(&r1_b0, &r2_b0));
        assert!(Arc::ptr_eq(&r1_b1, &r2_b1));

        let mut wait_b0 = t2_b0.expect("run2 branch 0 turn").wait.expect("wait");
        let mut wait_b1 = t2_b1.expect("run2 branch 1 turn").wait.expect("wait");
        drop(t1_b0);
        assert!(futures::poll!(&mut wait_b0).is_pending());
        assert!(futures::poll!(&mut wait_b1).is_pending());

        drop(t1_b1);
        let _ = wait_b0.await;
        let _ = wait_b1.await;

        Ok(())
    }
}

#[cfg(test)]
mod reuse_tests;
