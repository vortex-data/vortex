// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::future::Future;
use std::mem;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;

use futures::FutureExt;
use futures::StreamExt;
use futures::TryFutureExt;
use futures::future;
use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::task::AtomicWaker;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_metrics::Counter;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;
use vortex_utils::aliases::dash_map::DashMap;
use vortex_utils::aliases::dash_map::Entry;
use vortex_utils::aliases::hash_map::HashMap;

use super::SegmentFuture;
use super::SegmentId;
use super::SegmentLocation;
use super::SegmentSource;
use super::slot::Completer;
use super::slot::SharedRead;
use super::slot::WeakSharedRead;
use crate::VortexReadAt;
use crate::request::ByteRead;
use crate::request::Completion;
use crate::request::IoIntent;
use crate::request::IoOwnerId;
use crate::request::IoRequest;
use crate::request::IoRequestId;
use crate::request::IoScheduler;
use crate::request::IoScope;
use crate::request::IoSession;
use crate::request::ObjectIdentity;
use crate::request::ObjectRegistration;
use crate::request::ObjectSpec;
use crate::request::PhysicalRead;
use crate::request::PhysicalReadId;
use crate::request::ReadResult;
use crate::runtime::Handle;

/// A [`SegmentSource`] for file-like IO.
///
/// ## Coalescing and pre-fetching
///
/// Each read future has four states:
/// * `registered` - the future has been created, but not yet polled.
/// * `requested` - the future has been polled.
/// * `in-flight` - its bytes are part of a read sent to the underlying storage system.
/// * `resolved` - the future has completed with a result.
///
/// A registered segment triggers no I/O, but a requested segment's read may grow over it, as the
/// reader's [`CoalesceConfig`](crate::CoalesceConfig) allows. Its bytes are then held until it is
/// requested or dropped. Reads are formed in the order segments were requested, and at most
/// [`VortexReadAt::concurrency`] of them are in flight at once.
///
/// Requests for a segment whose read is still awaited share that read. Dropping every waiter on
/// a read withdraws its demand; bytes already in flight are discarded when they arrive.
///
/// Readers queue their requests for one task spawned at open, which keeps the source's demand in
/// an [`IoScheduler`] of its own and performs the reads it forms.
pub struct FileSegmentSource {
    segments: Arc<[SegmentLocation]>,
    events: Arc<EventQueue>,
    next_owner: Arc<AtomicU64>,
    metrics: RequestMetrics,
    /// Reads requested and not yet dropped by every waiter, so that each request for a segment
    /// already being read waits on that read.
    in_flight: DashMap<SegmentId, WeakSharedRead>,
}

/// What a source's readers tell its pump.
enum ReadEvent {
    /// A segment was requested: announce its read.
    Request {
        owner: IoOwnerId,
        read: ByteRead,
        completer: Completer,
    },
    /// The read was polled: fetch it.
    Polled(IoOwnerId),
    /// Every waiter on the read was dropped: withdraw it.
    Dropped(IoOwnerId),
}

/// The readers' events, taken by the pump a batch at a time.
///
/// A push wakes the pump only when the queue was empty: a non-empty queue already has a wake
/// pending, and the pump takes everything queued when it runs.
#[derive(Default)]
struct EventQueue {
    state: Mutex<QueueState>,
    pump: AtomicWaker,
}

#[derive(Default)]
struct QueueState {
    events: Vec<ReadEvent>,
    /// The source has been dropped, so no request follows the events queued.
    is_source_dropped: bool,
    /// The pump has stopped, so an event pushed now is dropped, and with it any completer, which
    /// fails the read's waiters rather than leaving them waiting.
    is_pump_stopped: bool,
}

impl EventQueue {
    fn push(&self, event: ReadEvent) {
        let mut state = self.state.lock();
        if state.is_pump_stopped {
            drop(state);
            drop(event);
            return;
        }
        let was_empty = state.events.is_empty();
        state.events.push(event);
        drop(state);
        if was_empty {
            self.pump.wake();
        }
    }

    fn close_source(&self) {
        self.state.lock().is_source_dropped = true;
        self.pump.wake();
    }

    /// Swaps everything queued into `into`, which must be empty, and reports whether the source
    /// has been dropped.
    fn take(&self, cx: &Context<'_>, into: &mut Vec<ReadEvent>) -> bool {
        self.pump.register(cx.waker());
        let mut state = self.state.lock();
        mem::swap(&mut state.events, into);
        state.is_source_dropped
    }

    fn stop_pump(&self) {
        let events = {
            let mut state = self.state.lock();
            state.is_pump_stopped = true;
            mem::take(&mut state.events)
        };
        drop(events);
    }
}

/// Every read is one request of its own owner.
const REQUEST: IoRequestId = IoRequestId(0);

impl FileSegmentSource {
    /// Open a file-backed segment source over `reader`.
    ///
    /// The returned source spawns a task on `handle` that coalesces and performs its reads.
    pub fn open<R: VortexReadAt + Clone>(
        segments: Arc<[SegmentLocation]>,
        reader: R,
        handle: Handle,
        metrics: RequestMetrics,
    ) -> Self {
        let concurrency = reader.concurrency();
        if concurrency == 0 {
            vortex_panic!(
                "VortexReadAt::concurrency returned 0 (uri={:?}); this would stall I/O",
                reader.uri()
            );
        }
        let max_alignment = segments
            .iter()
            .map(|segment| segment.alignment)
            .max()
            .unwrap_or_else(Alignment::none);
        let coalesce = reader.coalesce_config().map(|mut config| {
            // Aligning the coalesced start down can add up to (alignment - 1) bytes.
            // Increase max_size to keep the effective payload window consistent.
            let extra = (max_alignment.as_usize() as u64).saturating_sub(1);
            config.max_size = config.max_size.saturating_add(extra);
            config
        });
        let scheduler = IoScheduler::new();
        let object = scheduler.registration(ObjectSpec {
            identity: ObjectIdentity::unique(reader.uri().map_or("file", |uri| uri.as_ref())),
            // The pump performs the reads itself.
            open: None,
            concurrency,
            coalesce,
            len: None,
        });
        let events = Arc::new(EventQueue::default());
        let pump = Pump {
            events: Arc::clone(&events),
            batch: Vec::new(),
            is_source_dropped: false,
            scope: scheduler.scope(),
            session: scheduler.session(),
            requests: Vec::new(),
            queued: Vec::new(),
            object,
            reader: Arc::new(reader),
            pending: HashMap::default(),
            reads: FuturesUnordered::new(),
            formed: Vec::new(),
            ready: Vec::new(),
            reads_performed: metrics.coalesced_requests.clone(),
        };
        handle.spawn(pump).detach();
        Self {
            segments,
            events,
            next_owner: Arc::new(AtomicU64::new(0)),
            metrics,
            in_flight: DashMap::with_hasher_and_shard_amount(Default::default(), 64),
        }
    }

    /// Announces a read of `location` and returns its first waiter.
    fn start_read(&self, location: SegmentLocation) -> SharedRead {
        self.metrics.individual_requests.add(1);
        let owner = IoOwnerId(self.next_owner.fetch_add(1, Ordering::Relaxed));
        let (waiter, completer) = SharedRead::new(Some(ReadHooks {
            events: Arc::clone(&self.events),
            owner,
        }));
        let event = ReadEvent::Request {
            owner,
            read: ByteRead::range(location.offset, location.length, location.alignment),
            completer,
        };
        self.events.push(event);
        waiter
    }
}

impl Drop for FileSegmentSource {
    fn drop(&mut self) {
        self.events.close_source();
    }
}

impl SegmentSource for FileSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        // The read is announced here, before the future is polled, so that a read of a segment
        // requested earlier can grow over it.
        let Some(&location) = self.segments.get(*id as usize) else {
            return future::ready(Err(vortex_err!("Missing segment: {}", id))).boxed();
        };
        let read = loop {
            match self.in_flight.entry(id) {
                Entry::Occupied(e) => match e.get().upgrade() {
                    Some(read) => break read,
                    // Every waiter has gone, so the read was cancelled. Start another.
                    None => drop(e.remove()),
                },
                Entry::Vacant(e) => {
                    let read = self.start_read(location);
                    e.insert(read.downgrade());
                    break read;
                }
            }
        };
        read.map_err(VortexError::from).boxed()
    }
}

/// Tells the pump about the waiters of one read.
pub(super) struct ReadHooks {
    events: Arc<EventQueue>,
    owner: IoOwnerId,
}

impl ReadHooks {
    /// A waiter polled the read for the first time while it was pending.
    pub(super) fn polled(&self) {
        // If the pump has stopped, it dropped the completer, so the read has already failed.
        self.events.push(ReadEvent::Polled(self.owner));
    }

    /// Every waiter was dropped before the read completed.
    pub(super) fn dropped(&self) {
        self.events.push(ReadEvent::Dropped(self.owner));
    }
}

struct PendingRead {
    completer: Completer,
    read: ByteRead,
    stage: ReadStage,
}

/// What the pump has told the scheduler about a read.
#[derive(Copy, Clone, PartialEq, Eq)]
enum ReadStage {
    /// Nothing yet: the read is submitted once its batch of events is applied, as a fetch if it
    /// was polled by then and as an announce otherwise.
    Queued {
        is_polled: bool,
    },
    /// Announced, so another read may grow over it, until it is polled or dropped.
    Announced,
    Fetching,
}

/// A physical read the pump performs. A panic while reading fails the read rather than the pump.
struct PerformedRead {
    id: PhysicalReadId,
    read: ByteRead,
    bytes: BoxFuture<'static, VortexResult<BufferHandle>>,
}

impl Future for PerformedRead {
    type Output = (PhysicalReadId, VortexResult<ReadResult>);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let result = match catch_unwind(AssertUnwindSafe(|| this.bytes.poll_unpin(cx))) {
            Ok(Poll::Pending) => return Poll::Pending,
            Ok(Poll::Ready(result)) => result.map(ReadResult::bytes),
            Err(_) => Err(vortex_err!("reading {:?} panicked", this.read)),
        };
        Poll::Ready((this.id, result))
    }
}

/// The task that owns a source's demand: it applies the readers' events, performs the reads the
/// scheduler forms, and completes the readers' futures. It ends once the source and every read
/// of it are gone.
struct Pump<R> {
    events: Arc<EventQueue>,
    /// The events taken from the queue and not yet applied, kept to reuse its allocation.
    batch: Vec<ReadEvent>,
    is_source_dropped: bool,
    /// The scope of every read. It lives as long as the pump, so each read withdraws its own
    /// announce when it is fetched or dropped.
    scope: IoScope,
    session: IoSession,
    /// The requests of one submit, kept to reuse its allocation.
    requests: Vec<IoRequest>,
    /// Reads requested in the batch being applied, submitted once it is applied.
    queued: Vec<IoOwnerId>,
    object: ObjectRegistration,
    reader: Arc<R>,
    pending: HashMap<IoOwnerId, PendingRead>,
    reads: FuturesUnordered<PerformedRead>,
    formed: Vec<PhysicalRead>,
    ready: Vec<Completion>,
    reads_performed: Counter,
}

impl<R: VortexReadAt> Pump<R> {
    fn apply(&mut self, event: ReadEvent) {
        match event {
            ReadEvent::Request {
                owner,
                read,
                completer,
            } => {
                self.pending.insert(
                    owner,
                    PendingRead {
                        completer,
                        read,
                        stage: ReadStage::Queued { is_polled: false },
                    },
                );
                self.queued.push(owner);
            }
            ReadEvent::Polled(owner) => {
                let Some(pending) = self.pending.get_mut(&owner) else {
                    return;
                };
                match pending.stage {
                    ReadStage::Queued { .. } => {
                        pending.stage = ReadStage::Queued { is_polled: true };
                    }
                    ReadStage::Announced => {
                        pending.stage = ReadStage::Fetching;
                        let read = pending.read;
                        // The fetch is staged first, so the entry keeps demand throughout. A fetch
                        // of held bytes takes the announce itself and the withdraw finds none;
                        // with two live reads of the same bytes it takes the other's instead,
                        // which costs at most a second read of them.
                        self.submit(owner, IoIntent::Fetch, read);
                        self.session.withdraw(&self.scope, self.object.id(), read);
                    }
                    ReadStage::Fetching => {}
                }
            }
            ReadEvent::Dropped(owner) => {
                if let Some(pending) = self.pending.remove(&owner)
                    && pending.stage == ReadStage::Announced
                {
                    self.session
                        .withdraw(&self.scope, self.object.id(), pending.read);
                }
                self.session.release(owner);
            }
        }
    }

    /// Submits the reads requested in the batch just applied that are still awaited.
    fn submit_queued(&mut self) {
        let mut queued = mem::take(&mut self.queued);
        for owner in queued.drain(..) {
            let Some(pending) = self.pending.get_mut(&owner) else {
                continue;
            };
            let ReadStage::Queued { is_polled } = pending.stage else {
                continue;
            };
            let (stage, intent) = if is_polled {
                (ReadStage::Fetching, IoIntent::Fetch)
            } else {
                (ReadStage::Announced, IoIntent::Announce)
            };
            pending.stage = stage;
            let read = pending.read;
            self.submit(owner, intent, read);
        }
        self.queued = queued;
    }

    fn submit(&mut self, owner: IoOwnerId, intent: IoIntent, read: ByteRead) {
        self.requests.push(IoRequest {
            intent,
            request: REQUEST,
            read,
        });
        // Staging only fails once the scheduler is gone, and the pump owns it.
        drop(
            self.session
                .submit(&self.scope, self.object.id(), owner, &mut self.requests),
        );
    }

    /// Starts every read the scheduler can form now.
    fn perform_formed(&mut self) {
        self.object
            .scheduler()
            .take_reads(usize::MAX, &mut self.formed);
        for formed in self.formed.drain(..) {
            self.reads_performed.add(1);
            self.reads.push(PerformedRead {
                id: formed.id,
                read: formed.read,
                bytes: perform(&*self.reader, formed.read),
            });
        }
    }

    /// Completes the futures of the reads whose completions have arrived.
    fn deliver(&mut self) -> bool {
        // Completions reach the session only from this task's own flushes and `complete` calls,
        // so its mailbox needs no waker: waking would only reschedule the running task, and the
        // runtime would rouse another worker to steal it.
        let mut cx = Context::from_waker(Waker::noop());
        let mut delivered = false;
        while let Poll::Ready(result) = self.session.poll_completions(&mut cx, &mut self.ready) {
            if result.is_err() {
                // The scheduler is gone, which cannot happen while the pump holds it.
                break;
            }
            for completion in self.ready.drain(..) {
                self.session.release(completion.owner);
                if let Some(pending) = self.pending.remove(&completion.owner) {
                    pending
                        .completer
                        .complete(completion.result.map(|read| read.bytes));
                    delivered = true;
                }
            }
        }
        delivered
    }
}

/// Reads `read` from `reader`.
fn perform<R: VortexReadAt>(
    reader: &R,
    read: ByteRead,
) -> BoxFuture<'static, VortexResult<BufferHandle>> {
    match read {
        ByteRead::Range {
            offset,
            len,
            alignment,
        } => reader.read_at(offset, len as usize, alignment),
        ByteRead::Suffix { .. } => {
            future::ready(Err(vortex_err!("a segment source reads no suffixes"))).boxed()
        }
    }
}

impl<R: VortexReadAt> Future for Pump<R> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        loop {
            // Every event a dropped source sent is queued before it says so.
            this.is_source_dropped = this.events.take(cx, &mut this.batch);
            let mut batch = mem::take(&mut this.batch);
            for event in batch.drain(..) {
                this.apply(event);
            }
            this.batch = batch;
            this.submit_queued();
            if let Err(error) = this.session.flush() {
                tracing::warn!(%error, "applying segment reads failed");
            }
            this.perform_formed();
            let mut progressed = false;
            while let Poll::Ready(Some((id, result))) = this.reads.poll_next_unpin(cx) {
                this.object.scheduler().complete(id, result);
                progressed = true;
            }
            progressed |= this.deliver();
            // Once the source is dropped and every read it started is resolved, no reader holds
            // hooks that could send another event.
            if this.is_source_dropped && this.reads.is_empty() && this.pending.is_empty() {
                return Poll::Ready(());
            }
            if !progressed {
                return Poll::Pending;
            }
        }
    }
}

impl<R> Drop for Pump<R> {
    fn drop(&mut self) {
        self.events.stop_pump();
    }
}

/// Metrics emitted by a [`FileSegmentSource`].
#[derive(Clone)]
pub struct RequestMetrics {
    /// Number of segment reads started, not counting requests that joined a read in flight.
    pub individual_requests: Counter,
    /// Number of physical reads after coalescing.
    pub coalesced_requests: Counter,
}

impl RequestMetrics {
    /// Create request metrics in `metrics_registry` with shared labels.
    pub fn new(metrics_registry: &dyn MetricsRegistry, labels: Vec<Label>) -> Self {
        Self {
            individual_requests: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("io.requests.individual"),
            coalesced_requests: MetricBuilder::new(metrics_registry)
                .add_labels(labels)
                .counter("io.requests.coalesced"),
        }
    }
}

/// A [`SegmentSource`] that resolves segments synchronously from an
/// in-memory [`ByteBuffer`].
///
/// Resolves segments synchronously, bypassing the async I/O pipeline.
pub struct BufferSegmentSource {
    buffer: ByteBuffer,
    segments: Arc<[SegmentLocation]>,
}

impl BufferSegmentSource {
    /// Create a new `BufferSegmentSource` from a buffer and its segment map.
    pub fn new(buffer: ByteBuffer, segments: Arc<[SegmentLocation]>) -> Self {
        Self { buffer, segments }
    }
}

impl SegmentSource for BufferSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let spec = match self.segments.get(*id as usize) {
            Some(spec) => spec,
            None => {
                return future::ready(Err(vortex_err!("Missing segment: {}", id))).boxed();
            }
        };

        let Ok(start) = usize::try_from(spec.offset) else {
            return future::ready(Err(vortex_err!(
                "Segment {} offset {} does not fit in memory",
                *id,
                spec.offset
            )))
            .boxed();
        };
        let end = start + spec.length as usize;
        if end > self.buffer.len() {
            return future::ready(Err(vortex_err!(
                "Segment {} range {}..{} out of bounds for buffer of length {}",
                *id,
                start,
                end,
                self.buffer.len()
            )))
            .boxed();
        }

        let slice = self.buffer.slice(start..end).aligned(spec.alignment);
        future::ready(Ok(BufferHandle::new_host(slice))).boxed()
    }
}

#[cfg(test)]
#[cfg(feature = "tokio")]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use futures::future::BoxFuture;
    use parking_lot::Mutex;
    use vortex_error::vortex_bail;
    use vortex_metrics::DefaultMetricsRegistry;

    use super::SegmentSource;
    use super::*;
    use crate::CoalesceConfig;
    use crate::runtime::tokio::TokioRuntime;

    fn contiguous(count: u64) -> Arc<[SegmentLocation]> {
        (0..count)
            .map(|i| SegmentLocation {
                offset: i * 4,
                length: 4,
                alignment: Alignment::none(),
            })
            .collect()
    }

    fn open(
        segments: Arc<[SegmentLocation]>,
        reader: impl VortexReadAt + Clone,
    ) -> (FileSegmentSource, RequestMetrics) {
        let metrics = RequestMetrics::new(&DefaultMetricsRegistry::default(), vec![]);
        let source =
            FileSegmentSource::open(segments, reader, TokioRuntime::current(), metrics.clone());
        (source, metrics)
    }

    async fn eventually(what: &str, mut done: impl FnMut() -> bool) {
        assert!(
            tokio::time::timeout(Duration::from_secs(1), async {
                while !done() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .is_ok(),
            "timed out waiting until {what}"
        );
    }

    #[derive(Clone)]
    struct PanickingReadAt;

    impl VortexReadAt for PanickingReadAt {
        fn concurrency(&self) -> usize {
            1
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            async { Ok(4) }.boxed()
        }

        fn read_at(
            &self,
            _offset: u64,
            _length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            async {
                panic!("read-at panic");
            }
            .boxed()
        }
    }

    // A panic while reading fails every waiter of the read, and none hangs.
    #[tokio::test]
    async fn a_panicking_read_fails_every_waiter() {
        let (source, _) = open(contiguous(1), PanickingReadAt);
        let results = future::join_all((0..8).map(|_| source.request(SegmentId::from(0)))).await;
        for result in results {
            assert!(result.is_err(), "a panicking read must fail its waiters");
        }
    }

    /// Answers every read with zeroes, counting reads and the most in flight at once. Reads wait
    /// for a permit when `permits` is set.
    #[derive(Clone)]
    struct CountingReader {
        concurrency: usize,
        coalesce: Option<CoalesceConfig>,
        reads: Arc<Mutex<Vec<(u64, usize)>>>,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
        permits: Option<Arc<tokio::sync::Semaphore>>,
    }

    impl CountingReader {
        fn new(concurrency: usize, coalesce: Option<CoalesceConfig>) -> Self {
            Self {
                concurrency,
                coalesce,
                reads: Arc::default(),
                active: Arc::default(),
                max_active: Arc::default(),
                permits: None,
            }
        }

        fn gated(self) -> (Self, Arc<tokio::sync::Semaphore>) {
            let permits = Arc::new(tokio::sync::Semaphore::new(0));
            (
                Self {
                    permits: Some(Arc::clone(&permits)),
                    ..self
                },
                permits,
            )
        }
    }

    impl VortexReadAt for CountingReader {
        fn coalesce_config(&self) -> Option<CoalesceConfig> {
            self.coalesce
        }

        fn concurrency(&self) -> usize {
            self.concurrency
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            async { Ok(1 << 20) }.boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            length: usize,
            alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            self.reads.lock().push((offset, length));
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(active, Ordering::SeqCst);
            let (active, permits) = (Arc::clone(&self.active), self.permits.clone());
            async move {
                if let Some(permits) = permits {
                    let Ok(permit) = permits.acquire_owned().await else {
                        vortex_panic!("test semaphore unexpectedly closed");
                    };
                    permit.forget();
                }
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(BufferHandle::new_host(
                    ByteBuffer::from(vec![0; length]).aligned(alignment),
                ))
            }
            .boxed()
        }
    }

    // Segments registered together coalesce into the read of the first one polled.
    #[tokio::test]
    async fn registered_segments_coalesce_into_one_read() -> VortexResult<()> {
        let reader = CountingReader::new(4, Some(CoalesceConfig::new(0, 1 << 10)));
        let (source, metrics) = open(contiguous(4), reader.clone());

        let results = future::join_all((0..4).map(|i| source.request(SegmentId::from(i)))).await;

        for result in results {
            assert_eq!(result?.len(), 4);
        }
        assert_eq!(reader.reads.lock().as_slice(), [(0, 16)]);
        assert_eq!(metrics.individual_requests.value(), 4);
        assert_eq!(metrics.coalesced_requests.value(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn requests_for_a_segment_in_flight_share_its_read() -> VortexResult<()> {
        let reader = CountingReader::new(4, None);
        let (source, metrics) = open(contiguous(1), reader.clone());

        let results = future::join_all((0..4).map(|_| source.request(SegmentId::from(0)))).await;

        for result in results {
            assert_eq!(result?.len(), 4);
        }
        assert_eq!(metrics.coalesced_requests.value(), 1);

        // Every waiter of that read has dropped, so a new request starts a new read.
        assert_eq!(source.request(SegmentId::from(0)).await?.len(), 4);
        assert_eq!(metrics.coalesced_requests.value(), 2);
        Ok(())
    }

    // Each finished read frees a slot that the next requested segment takes at once, so one slow
    // read does not hold the others back.
    #[tokio::test]
    async fn reads_keep_slots_full_while_a_straggler_is_in_flight() -> VortexResult<()> {
        let (reader, permits) = CountingReader::new(4, None).gated();
        let (source, _) = open(contiguous(8), reader.clone());
        let reads = TokioRuntime::current().spawn(async move {
            future::join_all((0..8).map(|i| source.request(SegmentId::from(i)))).await
        });

        eventually("four reads are in flight", || {
            reader.active.load(Ordering::SeqCst) == 4
        })
        .await;
        for started in 5..=7 {
            permits.add_permits(1);
            eventually("a freed slot is refilled", || {
                reader.reads.lock().len() == started && reader.active.load(Ordering::SeqCst) == 4
            })
            .await;
        }
        assert_eq!(reader.max_active.load(Ordering::SeqCst), 4);

        permits.add_permits(5);
        for result in reads.await {
            assert_eq!(result?.len(), 4);
        }
        assert_eq!(reader.max_active.load(Ordering::SeqCst), 4);
        Ok(())
    }

    // A read whose waiters all drop before it is polled is never performed.
    #[tokio::test]
    async fn a_dropped_unpolled_read_is_not_performed() -> VortexResult<()> {
        let reader = CountingReader::new(4, None);
        let (source, _) = open(contiguous(2), reader.clone());
        drop(source.request(SegmentId::from(0)));
        assert_eq!(source.request(SegmentId::from(1)).await?.len(), 4);
        assert_eq!(reader.reads.lock().as_slice(), [(4, 4)]);
        Ok(())
    }

    // A read outlives its source.
    #[tokio::test]
    async fn a_read_completes_after_its_source_drops() -> VortexResult<()> {
        let (source, _) = open(contiguous(1), CountingReader::new(4, None));
        let read = source.request(SegmentId::from(0));
        drop(source);
        assert_eq!(read.await?.len(), 4);
        Ok(())
    }

    #[derive(Clone)]
    struct SlowErrReadAt;

    impl VortexReadAt for SlowErrReadAt {
        fn concurrency(&self) -> usize {
            4
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            async { Ok(1024) }.boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            _length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            async move {
                // Stagger completions so some reads finish while others are still in flight.
                for _ in 0..(offset % 5 + 1) {
                    tokio::task::yield_now().await;
                }
                vortex_bail!("slow read done")
            }
            .boxed()
        }
    }

    // Many segment reads driven on separate tasks must all make progress and complete.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_reads_make_progress() {
        let n = 16u32;
        let (source, _) = open(contiguous(u64::from(n)), SlowErrReadAt);
        let source = Arc::new(source);

        let handle = TokioRuntime::current();
        let tasks: Vec<_> = (0..n)
            .map(|i| {
                let source = Arc::clone(&source);
                handle.spawn(async move { source.request(SegmentId::from(i)).await })
            })
            .collect();

        let joined = tokio::time::timeout(Duration::from_secs(5), future::join_all(tasks)).await;

        let results = joined.expect("concurrent reads stalled before completing");
        assert_eq!(results.len(), n as usize);
        for result in results {
            let err = result.expect_err("reader must forward the I/O error");
            assert!(err.to_string().contains("slow read done"), "{err}");
        }
    }
}
