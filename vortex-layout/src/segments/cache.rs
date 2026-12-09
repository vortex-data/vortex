// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::task::Poll;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::poll_fn;
use moka::future::Cache;
use moka::future::CacheBuilder;
use moka::policy::EvictionPolicy;
use rustc_hash::FxBuildHasher;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_metrics::Counter;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;

use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;

/// Cache for individual segment byte buffers.
///
/// Caches are optional and operate above a [`SegmentSource`]. They should only store host buffers:
/// device buffers and other non-host handles should be passed through uncached.
///
/// To bring your own cache, implement this trait and give it to the file with
/// `VortexOpenOptions::with_segment_cache`. A [`SegmentId`] is unique only within one file, so a
/// cache that many files share must also key its entries by file. Give each file its own
/// implementation of this trait that holds the [`SegmentSourceId`] of that file and adds it to
/// the key, as [`MokaSegmentCache::for_file`] does with [`FileSegmentCache`].
///
/// The Python bindings accept only a [`MokaSegmentCache`]. A cache written in Python can use the
/// same design as `PyReadable` in `vortex-python`:
///
/// - The Python object has the methods `get(key: str, segment_id: int) -> Buffer | None` and
///   `put(key: str, segment_id: int, data: Buffer) -> None`. `vortex.open` and
///   `vortex.open_readable` accept it with the `cache_key` that they accept now, and the stubs
///   declare it as a `typing.Protocol`. Then users can use `cachetools`, `diskcache`, Redis, or a
///   cache that many processes share.
/// - A Rust adapter holds the Python object and the [`SegmentSourceId`] of one file, and
///   implements this trait. `get` calls Python through `spawn_blocking` and `Python::attach`, as
///   `PyReadable::read_at` does, and wraps the buffer that Python returns without a copy.
///   `put` gives Python a read-only object that owns a clone of the [`ByteBuffer`] and exports
///   it through `__getbuffer__`, as `ReadBuffer` does, so Python can keep it without a copy.
#[async_trait]
pub trait SegmentCache: Send + Sync {
    /// Return a cached segment, or `None` on cache miss.
    ///
    /// Lookups may be polled while a segment request is constructed, before its returned
    /// future is polled. Ready misses preserve the source's eager read registration.
    /// Pending lookups delay registration until they resolve and the caller polls the request,
    /// which can reduce read coalescing. This prevents cache hits from registering source reads.
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>>;
    /// Store a segment in the cache.
    ///
    /// The buffer may be a zero-copy slice of a larger coalesced read. An in-memory cache should
    /// check [`ByteBuffer::backing_capacity`] and [`ByteBuffer::detach`] oversized backings so a
    /// small cached slice cannot pin a much larger allocation or consume its full weight.
    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()>;
}

/// Segment cache implementation that never stores anything.
pub struct NoOpSegmentCache;

#[async_trait]
impl SegmentCache for NoOpSegmentCache {
    async fn get(&self, _id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(None)
    }

    async fn put(&self, _id: SegmentId, _buffer: ByteBuffer) -> VortexResult<()> {
        Ok(())
    }
}

/// Which segments a [`MokaSegmentCache`] evicts when it is full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentEviction {
    /// Admit every new segment and evict the least recently used. Suits a cache shared by readers
    /// that move from file to file, where a newly opened file's segments must displace older ones.
    #[default]
    Lru,
    /// Admit a new segment only if it is likely to be used more often than the one it would
    /// evict. Suits repeated scans of one file larger than the cache, which LRU would evict
    /// entirely on every pass, but rejects a new file's segments while older ones are popular.
    TinyLfu,
}

/// Identifies the contents of one segment source, usually a file, in a cache that many sources
/// share.
///
/// Sources with the same ID share cached segments, so an ID must identify the contents of the
/// source, not only its location. A file that has changed must get a new ID.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegmentSourceId(Arc<str>);

impl SegmentSourceId {
    /// Construct an ID from a string that identifies the contents of a source.
    pub fn new(id: impl Into<Arc<str>>) -> Self {
        Self(id.into())
    }
}

impl From<&str> for SegmentSourceId {
    fn from(id: &str) -> Self {
        Self::new(id)
    }
}

impl From<String> for SegmentSourceId {
    fn from(id: String) -> Self {
        Self::new(id)
    }
}

impl From<Arc<str>> for SegmentSourceId {
    fn from(id: Arc<str>) -> Self {
        Self(id)
    }
}

/// An in-memory Moka cache of segments, capped by total buffer bytes, that any number of files can
/// share.
///
/// A [`SegmentId`] is unique only within one file, so files use the cache through a
/// [`FileSegmentCache`] from [`Self::for_file`], which adds a [`SegmentSourceId`]. Opening the
/// same file again with the same ID reuses the segments an earlier open read.
#[derive(Clone)]
pub struct MokaSegmentCache(Cache<(SegmentSourceId, SegmentId), ByteBuffer, FxBuildHasher>);

impl MokaSegmentCache {
    /// Construct a Moka-backed cache capped by total buffer bytes.
    pub fn new(max_capacity_bytes: u64, eviction: SegmentEviction) -> Self {
        let eviction_policy = match eviction {
            SegmentEviction::Lru => EvictionPolicy::lru(),
            SegmentEviction::TinyLfu => EvictionPolicy::tiny_lfu(),
        };
        Self(
            CacheBuilder::new(max_capacity_bytes)
                .name("vortex-segment-cache")
                // Weight each segment by its retained backing allocation capacity. Because
                // `FileSegmentCache::put` detaches slices whose excess backing exceeds 25% of
                // `len()`, disjoint cached slices cannot share a large backing and double-count.
                .weigher(|_, buffer: &ByteBuffer| {
                    u32::try_from(buffer.backing_capacity().min(u32::MAX as usize))
                        .vortex_expect("must fit")
                })
                .eviction_policy(eviction_policy)
                .build_with_hasher(FxBuildHasher),
        )
    }

    /// The view of this cache for the file identified by `source_id`.
    pub fn for_file(&self, source_id: impl Into<SegmentSourceId>) -> FileSegmentCache {
        FileSegmentCache {
            cache: self.clone(),
            source_id: source_id.into(),
        }
    }

    /// The total backing bytes retained by the cached segments.
    ///
    /// Recent inserts and evictions may not be counted yet; call [`Self::run_pending_tasks`] first
    /// for an exact value.
    pub fn weighted_size(&self) -> u64 {
        self.0.weighted_size()
    }

    /// The number of cached segments, with the same caveat as [`Self::weighted_size`].
    pub fn entry_count(&self) -> u64 {
        self.0.entry_count()
    }

    /// Apply pending inserts and evictions, so that the counts are exact.
    pub async fn run_pending_tasks(&self) {
        self.0.run_pending_tasks().await;
    }

    /// Remove every cached segment.
    pub fn invalidate_all(&self) {
        self.0.invalidate_all();
    }
}

/// One file's view of a [`MokaSegmentCache`]; see [`MokaSegmentCache::for_file`].
#[derive(Clone)]
pub struct FileSegmentCache {
    cache: MokaSegmentCache,
    source_id: SegmentSourceId,
}

#[async_trait]
impl SegmentCache for FileSegmentCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        Ok(self.cache.0.get(&(self.source_id.clone(), id)).await)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.cache
            .0
            .insert((self.source_id.clone(), id), detach_if_oversized(buffer))
            .await;
        Ok(())
    }
}

/// Maximum tolerated excess backing capacity relative to a cached slice's visible length before
/// [`detach_if_oversized`] copies it into a tightly sized buffer.
///
/// A divisor of `4` allows up to 25% excess backing capacity (or `alignment_slack`, whichever is
/// larger) before detaching, bounding wasted cache capacity per entry and ensuring at most one
/// disjoint non-tiny slice from a shared backing can skip detaching.
const MAX_BACKING_SLACK_DIVISOR: usize = 4;

/// Detaches `buffer` only when its backing allocation significantly exceeds the visible slice.
///
/// Tightly allocated buffers (including `BufferMut`'s alignment over-allocation of
/// `max(alignment, DEFAULT_ALIGNMENT)`) are stored zero-copy.
fn detach_if_oversized(buffer: ByteBuffer) -> ByteBuffer {
    let alignment_slack = buffer
        .alignment()
        .as_usize()
        .max(Alignment::DEFAULT_ALIGNMENT.as_usize());
    let slack = buffer.backing_capacity().saturating_sub(buffer.len());
    if slack > alignment_slack.max(buffer.len() / MAX_BACKING_SLACK_DIVISOR) {
        buffer.detach()
    } else {
        buffer
    }
}

/// Wrapper for [`SegmentCache`] that tracks its hit rate.
pub struct InstrumentedSegmentCache<C> {
    segment_cache: C,

    hits: Counter,
    misses: Counter,
    stores: Counter,
}

impl<C: SegmentCache> InstrumentedSegmentCache<C> {
    /// Wrap a segment cache and record hit/miss/store metrics with the supplied labels.
    pub fn new(
        segment_cache: C,
        metrics_registry: &dyn MetricsRegistry,
        labels: Vec<Label>,
    ) -> Self {
        Self {
            segment_cache,
            hits: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.hits"),
            misses: MetricBuilder::new(metrics_registry)
                .add_labels(labels.clone())
                .counter("vortex.file.segments.cache.misses"),
            stores: MetricBuilder::new(metrics_registry)
                .add_labels(labels)
                .counter("vortex.file.segments.cache.stores"),
        }
    }
}

#[async_trait]
impl<C: SegmentCache> SegmentCache for InstrumentedSegmentCache<C> {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let result = self.segment_cache.get(id).await?;
        if result.is_some() {
            self.hits.add(1);
        } else {
            self.misses.add(1);
        }
        Ok(result)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.segment_cache.put(id, buffer).await?;
        self.stores.add(1);
        Ok(())
    }
}

/// [`SegmentSource`] wrapper that consults a [`SegmentCache`] before the underlying source.
pub struct SegmentCacheSourceAdapter {
    cache: Arc<dyn SegmentCache>,
    source: Arc<dyn SegmentSource>,
}

impl SegmentCacheSourceAdapter {
    /// Construct a cache-fronted source.
    pub fn new(cache: Arc<dyn SegmentCache>, source: Arc<dyn SegmentSource>) -> Self {
        Self { cache, source }
    }
}

impl SegmentSource for SegmentCacheSourceAdapter {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let cache = Arc::clone(&self.cache);
        let source = Arc::clone(&self.source);
        let mut request = async move {
            if let Ok(Some(segment)) = cache.get(id).await {
                tracing::debug!("Resolved segment {} from cache", id);
                return Ok(BufferHandle::new_host(segment));
            }
            let delegate = source.request(id);
            // The eager poll may register a miss for coalescing, but only the caller may
            // demand the read. Pending lookups reaching this point later must wake that caller.
            let mut defer = true;
            poll_fn(move |cx| {
                if std::mem::take(&mut defer) {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
            let result = delegate.await?;
            // Cache only CPU buffers; device buffers are not cached.
            if let Some(buffer) = result.as_host_opt()
                && let Err(e) = cache.put(id, buffer.clone()).await
            {
                tracing::warn!("Failed to store segment {} in cache: {}", id, e);
            }
            Ok(result)
        }
        .boxed();

        // Resolve ready lookups while requests are constructed, retaining eager registration
        // of cold misses without allocating a separate future to own the cache lookup.
        match request.as_mut().now_or_never() {
            Some(result) => async move { result }.boxed(),
            None => request,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::channel::oneshot;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_buffer::ByteBuffer;

    use super::*;

    #[rstest]
    #[case::lru(SegmentEviction::Lru)]
    #[case::tiny_lfu(SegmentEviction::TinyLfu)]
    #[tokio::test]
    async fn shared_cache_separates_files(#[case] eviction: SegmentEviction) -> VortexResult<()> {
        let shared = MokaSegmentCache::new(1 << 20, eviction);
        let a = shared.for_file("a");
        let b = shared.for_file("b");
        let id = SegmentId::from(0);

        a.put(id, ByteBuffer::copy_from(b"from a")).await?;
        assert_eq!(a.get(id).await?.as_deref(), Some(b"from a".as_slice()));
        assert!(b.get(id).await?.is_none());

        // A later view with the same source ID sees what the earlier one stored.
        let a_again = shared.for_file("a");
        assert_eq!(
            a_again.get(id).await?.as_deref(),
            Some(b"from a".as_slice())
        );
        Ok(())
    }

    #[rstest]
    #[case::lru(SegmentEviction::Lru)]
    #[case::tiny_lfu(SegmentEviction::TinyLfu)]
    #[tokio::test]
    async fn shared_cache_is_capped_by_bytes(
        #[case] eviction: SegmentEviction,
    ) -> VortexResult<()> {
        let shared = MokaSegmentCache::new(1000, eviction);
        let file = shared.for_file("file");
        for i in 0..10u32 {
            file.put(SegmentId::from(i), ByteBuffer::copy_from(vec![0u8; 400]))
                .await?;
        }

        shared.run_pending_tasks().await;
        assert!(shared.weighted_size() <= 1000);
        assert!(shared.entry_count() <= 2);

        // LRU admits every segment, so the most recently stored one survives.
        if eviction == SegmentEviction::Lru {
            assert!(file.get(SegmentId::from(9)).await?.is_some());
        }
        Ok(())
    }

    fn shares_allocation(inner: &ByteBuffer, outer: &ByteBuffer) -> bool {
        outer
            .as_slice()
            .as_ptr_range()
            .contains(&inner.as_slice().as_ptr())
    }

    #[tokio::test]
    async fn shared_cache_detaches_oversized_slice() -> VortexResult<()> {
        let coalesced = ByteBuffer::copy_from_aligned(vec![7u8; 1 << 20], Alignment::new(64));
        let segment = coalesced.slice(4096..4096 + 128);
        assert!(shares_allocation(&segment, &coalesced));

        let cache = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file");
        cache.put(SegmentId::from(0), segment.clone()).await?;

        let cached = cache
            .get(SegmentId::from(0))
            .await?
            .vortex_expect("segment is cached");
        assert_eq!(cached, segment);
        assert_eq!(cached.alignment(), segment.alignment());
        assert!(!shares_allocation(&cached, &coalesced));
        Ok(())
    }

    #[rstest]
    #[case::small_default_align(16, 1)]
    #[case::small_large_align(16, 4096)]
    #[case::medium_aligned(4096, 64)]
    #[tokio::test]
    async fn shared_cache_keeps_tight_buffer_zero_copy(
        #[case] len: usize,
        #[case] alignment: usize,
    ) -> VortexResult<()> {
        let segment = ByteBuffer::copy_from_aligned(vec![9u8; len], Alignment::new(alignment));
        let cache = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file");
        cache.put(SegmentId::from(0), segment.clone()).await?;

        let cached = cache
            .get(SegmentId::from(0))
            .await?
            .vortex_expect("segment is cached");
        assert_eq!(cached, segment);
        assert_eq!(cached.as_ptr(), segment.as_ptr());
        Ok(())
    }

    #[tokio::test]
    async fn shared_cache_weighs_by_backing_capacity() -> VortexResult<()> {
        let shared = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru);
        let file = shared.for_file("file");

        // Tight buffer: weight includes alignment over-allocation.
        let tight = ByteBuffer::copy_from_aligned(vec![1u8; 64], Alignment::new(4096));
        assert!(tight.backing_capacity() > tight.len());
        file.put(SegmentId::from(0), tight.clone()).await?;
        shared.run_pending_tasks().await;
        assert_eq!(shared.weighted_size(), tight.backing_capacity() as u64);

        // Slice within MAX_BACKING_SLACK_DIVISOR is not detached, and its full backing is weighed.
        let backing = ByteBuffer::copy_from_aligned(vec![2u8; 10_000], Alignment::new(64));
        let large_slice = backing.slice(0..8_500);
        file.put(SegmentId::from(1), large_slice.clone()).await?;
        shared.run_pending_tasks().await;
        assert_eq!(
            shared.weighted_size(),
            (tight.backing_capacity() + backing.backing_capacity()) as u64
        );

        // Oversized slice is detached, so weight drops to the detached backing capacity.
        let small_slice = backing.slice(0..128);
        file.put(SegmentId::from(2), small_slice).await?;
        shared.run_pending_tasks().await;
        let cached_small = file
            .get(SegmentId::from(2))
            .await?
            .vortex_expect("small slice is cached");
        assert!(cached_small.backing_capacity() < backing.backing_capacity());
        assert_eq!(
            shared.weighted_size(),
            (tight.backing_capacity()
                + backing.backing_capacity()
                + cached_small.backing_capacity()) as u64
        );
        Ok(())
    }

    struct StaticSource(ByteBuffer);

    impl SegmentSource for StaticSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            let segment = self.0.clone();
            async move { Ok(BufferHandle::new_host(segment)) }.boxed()
        }
    }

    #[tokio::test]
    async fn cache_miss_detaches_only_oversized_backing() -> VortexResult<()> {
        let coalesced = ByteBuffer::copy_from_aligned(vec![7u8; 1 << 20], Alignment::new(64));
        let oversized_slice = coalesced.slice(4096..4096 + 128);
        let cache = MokaSegmentCache::new(1 << 20, SegmentEviction::Lru).for_file("file");
        let adapter = SegmentCacheSourceAdapter::new(
            Arc::new(cache.clone()),
            Arc::new(StaticSource(oversized_slice.clone())),
        );

        let returned = adapter.request(SegmentId::from(0)).await?.unwrap_host();
        assert!(shares_allocation(&returned, &coalesced));

        let cached = cache
            .get(SegmentId::from(0))
            .await?
            .vortex_expect("segment is cached");
        assert_eq!(cached, oversized_slice);
        assert!(!shares_allocation(&cached, &coalesced));

        // A tight buffer is cached without copying.
        let tight = ByteBuffer::copy_from_aligned(vec![3u8; 256], Alignment::new(64));
        let tight_adapter = SegmentCacheSourceAdapter::new(
            Arc::new(cache.clone()),
            Arc::new(StaticSource(tight.clone())),
        );
        let returned_tight = tight_adapter
            .request(SegmentId::from(1))
            .await?
            .unwrap_host();
        let cached_tight = cache
            .get(SegmentId::from(1))
            .await?
            .vortex_expect("tight segment is cached");
        assert_eq!(returned_tight.as_ptr(), tight.as_ptr());
        assert_eq!(cached_tight.as_ptr(), tight.as_ptr());
        Ok(())
    }

    #[derive(Default)]
    struct CountingSource(AtomicUsize, Arc<AtomicUsize>);

    impl SegmentSource for CountingSource {
        fn request(&self, _id: SegmentId) -> SegmentFuture {
            self.0.fetch_add(1, Ordering::SeqCst);
            let demanded = Arc::clone(&self.1);
            async move {
                demanded.fetch_add(1, Ordering::SeqCst);
                Ok(BufferHandle::new_host(ByteBuffer::copy_from(b"source")))
            }
            .boxed()
        }
    }

    #[tokio::test]
    async fn cache_lookup_preserves_registration_and_demand_order() -> VortexResult<()> {
        let cache = MokaSegmentCache::new(1024, SegmentEviction::Lru).for_file("file");
        let hit = SegmentId::from(0);
        cache.put(hit, ByteBuffer::copy_from(b"cached")).await?;
        let source = Arc::new(CountingSource::default());
        let cached =
            SegmentCacheSourceAdapter::new(Arc::new(cache), Arc::<CountingSource>::clone(&source));

        assert_eq!(
            cached.request(hit).await?.unwrap_host(),
            ByteBuffer::copy_from(b"cached")
        );
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        let miss = cached.request(SegmentId::from(1));
        assert_eq!(source.0.load(Ordering::SeqCst), 1);
        assert_eq!(source.1.load(Ordering::SeqCst), 0);
        assert_eq!(miss.await?.unwrap_host(), ByteBuffer::copy_from(b"source"));
        assert_eq!(source.1.load(Ordering::SeqCst), 1);
        Ok(())
    }

    struct DelayedCache(Mutex<Option<oneshot::Receiver<Option<ByteBuffer>>>>);

    #[async_trait]
    impl SegmentCache for DelayedCache {
        async fn get(&self, _id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
            let lookup = self
                .0
                .lock()
                .take()
                .vortex_expect("lookup is not restarted");
            Ok(lookup.await.expect("test supplies lookup result"))
        }

        async fn put(&self, _id: SegmentId, _buffer: ByteBuffer) -> VortexResult<()> {
            Ok(())
        }
    }

    #[rstest]
    #[case::hit(true)]
    #[case::miss(false)]
    #[tokio::test]
    async fn pending_lookup_finishes_before_registering_reads(
        #[case] hit: bool,
    ) -> VortexResult<()> {
        let (sender, receiver) = oneshot::channel();
        let cache = Arc::new(DelayedCache(Mutex::new(Some(receiver))));
        let source = Arc::new(CountingSource::default());
        let cached = SegmentCacheSourceAdapter::new(cache, Arc::<CountingSource>::clone(&source));
        let mut request = cached.request(SegmentId::from(0));
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        assert!(futures::poll!(request.as_mut()).is_pending());
        assert_eq!(source.0.load(Ordering::SeqCst), 0);
        sender
            .send(hit.then(|| ByteBuffer::copy_from(b"cached")))
            .unwrap();
        let expected: &[u8] = if hit { b"cached" } else { b"source" };
        assert_eq!(request.await?.unwrap_host().as_ref(), expected);
        assert_eq!(source.0.load(Ordering::SeqCst), usize::from(!hit));
        Ok(())
    }
}
