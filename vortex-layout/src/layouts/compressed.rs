// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::FutureExt as _;
use futures::StreamExt as _;
use futures::channel::oneshot;
use futures::future::Shared;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::CompressionUpdate;
use vortex_btrblocks::CompressorSnapshot;
use vortex_btrblocks::StatefulCompressor;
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

/// Opaque per-chunk state update produced by a [`CompressorSnapshotPlugin`] and committed via
/// [`StatefulCompressorPlugin::commit`].
pub struct CompressorUpdate(Box<dyn Any + Send>);

impl fmt::Debug for CompressorUpdate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompressorUpdate").finish_non_exhaustive()
    }
}

impl CompressorUpdate {
    /// Wraps a plugin-specific state update.
    pub fn new<T: Send + 'static>(update: T) -> Self {
        Self(Box::new(update))
    }

    /// Downcasts a plugin-specific state update, returning an error on type mismatch.
    pub fn downcast<T: Send + 'static>(self) -> VortexResult<T> {
        self.0
            .downcast::<T>()
            .map(|update| *update)
            .map_err(|_| vortex_err!("compressor update type mismatch"))
    }
}

/// Immutable snapshot of a [`StatefulCompressorPlugin`] for compressing chunks concurrently.
pub trait CompressorSnapshotPlugin: Send + Sync + 'static {
    /// Recommended maximum number of chunks to compress against this snapshot before committing.
    fn max_chunks(&self) -> NonZeroUsize;

    /// Compresses the chunk at zero-based `offset` within this snapshot window.
    fn compress(
        &self,
        offset: usize,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressorUpdate)>;
}

/// A stateful per-column compressor supporting deterministic concurrent snapshots.
pub trait StatefulCompressorPlugin: Send + 'static {
    /// Freezes an immutable snapshot for compressing chunks concurrently.
    fn snapshot(&self) -> Arc<dyn CompressorSnapshotPlugin>;

    /// Commits updates produced by the latest [`Self::snapshot`] in contiguous offset order.
    fn commit(&mut self, updates: Vec<CompressorUpdate>) -> VortexResult<()>;
}

/// A boxed compressor factory from arrays into compressed arrays.
///
/// Stateless plugins only implement [`Self::compress_chunk`]. Plugins that reuse compression
/// decisions or trained state across chunks of a column can also implement [`Self::stateful`].
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates a stateful compressor for a single logical column, if supported and enabled.
    ///
    /// Returning `None` compresses every chunk independently through [`Self::compress_chunk`].
    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        None
    }
}

impl CompressorPlugin for Arc<dyn CompressorPlugin> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress_chunk(chunk, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.as_ref().stateful()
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

impl CompressorSnapshotPlugin for CompressorSnapshot {
    fn max_chunks(&self) -> NonZeroUsize {
        self.max_chunks()
    }

    fn compress(
        &self,
        offset: usize,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressorUpdate)> {
        let (output, update) = self.compress(offset, chunk, ctx)?;
        Ok((output, CompressorUpdate::new(update)))
    }
}

impl StatefulCompressorPlugin for StatefulCompressor {
    fn snapshot(&self) -> Arc<dyn CompressorSnapshotPlugin> {
        Arc::new(self.snapshot())
    }

    fn commit(&mut self, updates: Vec<CompressorUpdate>) -> VortexResult<()> {
        let updates = updates
            .into_iter()
            .map(CompressorUpdate::downcast::<CompressionUpdate>)
            .collect::<VortexResult<Vec<_>>>()?;
        self.commit(updates)
    }
}

impl CompressorPlugin for CascadingCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.stateful()
            .map(|stateful| Box::new(stateful) as Box<dyn StatefulCompressorPlugin>)
    }
}

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.0
            .stateful()
            .map(|stateful| Box::new(stateful) as Box<dyn StatefulCompressorPlugin>)
    }
}

/// One writer holds the stateful compressor for the duration of its dictionary run. Workers only
/// receive individual tasks and never acquire the compressor lock.
type SharedStateful = Arc<async_lock::Mutex<Box<dyn StatefulCompressorPlugin>>>;

/// Initialize the stateful compressor once, even when consecutive dictionary runs start
/// concurrently.
type StatefulSlot = Arc<OnceCell<Option<SharedStateful>>>;

/// Each scope carries the current branch. Only visited children allocate nodes.
#[derive(Debug, Default)]
struct Branch<T> {
    local: Mutex<T>,
    children: Mutex<HashMap<u64, Arc<Self>>>,
}

impl<T: Default> Branch<T> {
    fn child(&self, index: u64) -> Arc<Self> {
        Arc::clone(self.children.lock().entry(index).or_default())
    }
}

/// Produces sequential [`PlanReuseScope`] turns that share one stateful compressor per logical
/// stream across runs of a column (for example, the runs of a dictionary layout) without racing.
#[derive(Default)]
pub(crate) struct PlanReuseScopeQueue {
    reuse: Arc<Branch<HashMap<DType, StatefulSlot>>>,
    prev_wait: Option<Shared<oneshot::Receiver<()>>>,
}

impl PlanReuseScopeQueue {
    pub(crate) fn next_run(&mut self) -> PlanReuseScope {
        let (release, next_wait) = oneshot::channel();
        let wait = self.prev_wait.replace(next_wait.shared());
        PlanReuseScope {
            reuse: Arc::clone(&self.reuse),
            claimed: Arc::default(),
            wait,
            release: Arc::new(release),
        }
    }
}

/// Shares one stateful compressor per logical stream across sequential runs below a writer
/// context.
///
/// Composite strategies that fan out into multiple child streams derive a deterministic child
/// scope with [`PlanReuseScope::child`] so sibling streams of the same [`DType`] each keep their
/// own persistent plan history regardless of task scheduling order. Every stream in a run awaits
/// the previous run's completion through the shared `wait` handle, and the next run waits until
/// every clone of `release` in this run has dropped. If a strategy still spawns duplicate streams
/// under the exact same path and [`DType`] within a single run, only the first claims the shared
/// stateful compressor and later claimants use an isolated instance.
#[derive(Clone)]
pub(crate) struct PlanReuseScope {
    reuse: Arc<Branch<HashMap<DType, StatefulSlot>>>,
    claimed: Arc<Branch<HashSet<DType>>>,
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
        Self {
            reuse: self.reuse.child(branch),
            claimed: self.claimed.child(branch),
            wait: self.wait.clone(),
            release: Arc::clone(&self.release),
        }
    }

    fn acquire(&self, dtype: &DType) -> (StatefulSlot, Option<PlanReuseTurn>) {
        if !self.claimed.local.lock().insert(dtype.clone()) {
            return (StatefulSlot::default(), None);
        }
        let reuse = Arc::clone(self.reuse.local.lock().entry(dtype.clone()).or_default());
        let turn = PlanReuseTurn {
            wait: self.wait.clone(),
            _release: Arc::clone(&self.release),
        };
        (reuse, Some(turn))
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

    /// Configures whether the strategy creates a stateful per-column compressor via
    /// [`CompressorPlugin::stateful`] when supported by the compressor.
    ///
    /// Defaults to `true`. Pass `false` to compress every chunk independently via
    /// [`CompressorPlugin::compress_chunk`].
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
        let compressor = Arc::clone(&self.compressor);
        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();

        let handle = session.handle();
        let spawn_chunk =
            move |chunk: VortexResult<SequentialChunk>,
                  snapshot: Option<(Arc<dyn CompressorSnapshotPlugin>, usize)>| {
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
                    let uncompressed_size =
                        if UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
                            u64::try_from(uncompressed_size_in_bytes(&chunk, &mut ctx)?)
                                .map_err(|e| vortex_err!("chunk size does not fit in u64: {e}"))?
                        } else {
                            chunk.nbytes()
                        };

                    let (compressed, update) = match snapshot {
                        Some((snapshot, offset)) => {
                            let (compressed, update) =
                                snapshot.compress(offset, &chunk, &mut ctx)?;
                            (compressed, Some(update))
                        }
                        None => (compressor.compress_chunk(&chunk, &mut ctx)?, None),
                    };
                    let compressed_size = compressed.nbytes();
                    backpressure.record_ratio(uncompressed_size, compressed_size);

                    let output_reservation = backpressure.reserve_buffered(compressed_size);
                    drop(input_reservation);
                    let chunk = SequentialChunk::try_new(sequence_id, compressed, defined)?;
                    Ok::<_, VortexError>((chunk, update, output_reservation))
                })
            };

        let compression = if self.stateful {
            let (slot, turn) = ctx
                .plan_reuse_scope()
                .map(|scope| scope.acquire(&dtype))
                .unwrap_or_default();
            let stateful = slot.get_or_init(|| {
                self.compressor
                    .stateful()
                    .map(|stateful| Arc::new(async_lock::Mutex::new(stateful)))
            });
            stateful.clone().map(|stateful| (stateful, turn))
        } else {
            None
        };
        let Some((compression, turn)) = compression else {
            let stream = stream
                .map(move |chunk| spawn_chunk(chunk, None))
                .buffered(self.concurrency)
                .map(|result: VortexResult<_>| {
                    // The child counts the chunk when it takes it, so release the compressed bytes
                    // here.
                    result.map(|(chunk, _update, _output_reservation)| chunk)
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
            let mut compression = compression.lock().await;
            loop {
                let snapshot = compression.snapshot();
                let limit = snapshot.max_chunks().get();
                let mut updates = Vec::with_capacity(limit);

                let mut jobs = stream
                    .by_ref()
                    .take(limit)
                    .enumerate()
                    .map(|(offset, chunk)| {
                        spawn_chunk(chunk, Some((Arc::clone(&snapshot), offset)))
                    })
                    .buffered(concurrency);

                while let Some(result) = jobs.next().await {
                    let (chunk, update, output_reservation) = result?;
                    if let Some(update) = update {
                        updates.push(update);
                    }
                    // The child counts the chunk when it takes it, so release the compressed
                    // bytes before yielding across the suspend point.
                    drop(output_reservation);
                    yield chunk;
                }

                let yielded = updates.len();
                if yielded == 0 {
                    break;
                }
                compression.commit(updates)?;

                if yielded < limit {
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

    #[rstest]
    #[case::stateless(false)]
    #[case::stateful(true)]
    fn child_takes_chunks_without_compressed_reservation(
        #[case] stateful: bool,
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

        let strategy = CompressingStrategy::new(child, constant_compressor)
            .with_concurrency(1)
            .with_stateful(stateful);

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
    async fn plan_reuse_scope_gates_all_streams_and_isolates_duplicate_dtypes() -> VortexResult<()>
    {
        let u64_dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
        let i64_dtype = DType::Primitive(PType::I64, Nullability::NonNullable);

        let mut queue = PlanReuseScopeQueue::default();
        let run1 = queue.next_run();
        let run2 = queue.next_run();

        let (r1_u64, t1_u64) = run1.acquire(&u64_dtype);
        let (r1_i64, t1_i64) = run1.acquire(&i64_dtype);
        let (r1_u64_dup, t1_u64_dup) = run1.acquire(&u64_dtype);
        drop(run1);

        assert!(t1_u64.is_some());
        assert!(t1_i64.is_some());
        assert!(t1_u64_dup.is_none());
        assert!(!Arc::ptr_eq(&r1_u64, &r1_u64_dup));

        let (r2_u64, t2_u64) = run2.acquire(&u64_dtype);
        let (r2_i64, t2_i64) = run2.acquire(&i64_dtype);
        drop(run2);
        assert!(Arc::ptr_eq(&r1_u64, &r2_u64));
        assert!(Arc::ptr_eq(&r1_i64, &r2_i64));

        let mut wait_u64 = t2_u64.expect("run2 u64 turn").wait.expect("run2 u64 wait");
        let mut wait_i64 = t2_i64.expect("run2 i64 turn").wait.expect("run2 i64 wait");

        drop(t1_u64);
        assert!(futures::poll!(&mut wait_u64).is_pending());
        assert!(futures::poll!(&mut wait_i64).is_pending());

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

        let (r1_b0, t1_b0) = run1.child(0).acquire(&dtype);
        let (r1_b1, t1_b1) = run1.child(1).acquire(&dtype);
        drop(run1);

        assert!(t1_b0.is_some());
        assert!(t1_b1.is_some());
        assert!(!Arc::ptr_eq(&r1_b0, &r1_b1));

        let (r2_b1, t2_b1) = run2.child(1).acquire(&dtype);
        let (r2_b0, t2_b0) = run2.child(0).acquire(&dtype);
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
