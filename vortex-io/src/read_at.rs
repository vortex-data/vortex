// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem::discriminant;
use std::sync::Arc;
#[cfg(feature = "object_store")]
use std::sync::Weak;
use std::time::Instant;

use futures::FutureExt;
use futures::StreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::stream;
use futures::stream::BoxStream;
#[cfg(feature = "object_store")]
use object_store::ObjectStore;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_metrics::Counter;
use vortex_metrics::Histogram;
use vortex_metrics::Label;
use vortex_metrics::MetricBuilder;
use vortex_metrics::MetricsRegistry;
use vortex_metrics::Timer;

use crate::filesystem::FileGeneration;

/// Configuration for coalescing nearby I/O requests into single operations.
#[derive(Clone, Copy, Debug)]
pub struct CoalesceConfig {
    /// The maximum "empty" distance between two requests to consider them for coalescing.
    pub distance: u64,
    /// The maximum total size spanned by a coalesced request.
    pub max_size: u64,
}

/// A positional read request used by [`VortexReadAt::read_ranges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadAtRequest {
    /// The byte offset at which to start reading.
    pub offset: u64,
    /// The exact number of bytes to read.
    pub length: usize,
    /// The required alignment of the returned buffer.
    pub alignment: Alignment,
}

impl ReadAtRequest {
    /// Creates a positional read request.
    pub const fn new(offset: u64, length: usize, alignment: Alignment) -> Self {
        Self {
            offset,
            length,
            alignment,
        }
    }
}

/// A coalesced physical read request together with its target sub-ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoalescedReadAtRequest {
    /// Physical read request covering all `sub_ranges`.
    pub request: ReadAtRequest,
    /// Target sub-ranges within `request`, ordered by `offset`.
    pub sub_ranges: Arc<[ReadAtRequest]>,
}

impl CoalescedReadAtRequest {
    /// Creates an uncoalesced request for a single range.
    pub fn single(request: ReadAtRequest) -> Self {
        Self {
            request,
            sub_ranges: Arc::from([]),
        }
    }

    /// Creates a coalesced request spanning `request` with the given target `sub_ranges`.
    pub fn coalesced(request: ReadAtRequest, sub_ranges: Arc<[ReadAtRequest]>) -> Self {
        Self {
            request,
            sub_ranges,
        }
    }
}

/// Result of a single physical request in [`VortexReadAt::read_coalesced`].
pub enum CoalescedReadResult {
    /// A single contiguous buffer covering the full physical `request`, to be sliced by the caller.
    Single(BufferHandle),
    /// Results in `sub_ranges` order and the bytes read from the source, including any gaps read.
    Scattered(Vec<VortexResult<BufferHandle>>, u64),
}

/// A stream of positional read results, yielded as each request completes.
pub type ReadAtStream = BoxStream<'static, (ReadAtRequest, VortexResult<BufferHandle>)>;

/// Coalesced read results paired with their zero-based index in the submitted batch.
pub type CoalescedReadAtStream = BoxStream<'static, (usize, VortexResult<CoalescedReadResult>)>;

impl CoalesceConfig {
    /// Creates a new coalesce configuration.
    pub const fn new(distance: u64, max_size: u64) -> Self {
        Self { distance, max_size }
    }

    /// Configuration appropriate for in-memory / low-latency sources.
    pub const fn in_memory() -> Self {
        Self::new(8 * 1024, 8 * 1024) // 8KB
    }

    /// Configuration appropriate for local filesystem access.
    pub const fn file() -> Self {
        Self::new(1 << 20, 4 << 20) // 1MB distance, 4MB max
    }

    /// Configuration appropriate for object storage (S3, GCS, etc.).
    pub const fn object_storage() -> Self {
        Self::new(1 << 20, 16 << 20) // 1MB distance, 16MB max
    }
}

/// Identifies the backing storage scope of a [`VortexReadAt`] source for cross-file caches.
///
/// Two sources with the same relative path (for example `"data/part-0.vortex"` in two different
/// buckets or `InMemory` object stores) receive distinct [`CacheScope`] values so they never
/// collide in a session-wide cache.
#[derive(Clone)]
pub enum CacheScope {
    /// The process's local OS filesystem.
    LocalFileSystem,
    /// A specific [`ObjectStore`] instance, identified by its heap allocation.
    ///
    /// Holding a [`Weak`] reference keeps the allocation's address reserved until the cache entry
    /// is evicted, so a newly created store cannot reuse the address of a dropped store's entry.
    #[cfg(feature = "object_store")]
    ObjectStore(Weak<dyn ObjectStore>),
    /// Caller-scoped named namespace (for example in-memory buffers or custom readables whose
    /// caller-supplied keys already distinguish distinct files).
    Named,
}

impl CacheScope {
    /// Returns a [`CacheScope`] scoped to `store`.
    #[cfg(feature = "object_store")]
    pub fn object_store(store: &Arc<dyn ObjectStore>) -> Self {
        Self::ObjectStore(Arc::downgrade(store))
    }

    #[cfg(feature = "object_store")]
    fn object_store_addr(store: &Weak<dyn ObjectStore>) -> usize {
        store.as_ptr().cast::<()>().addr()
    }
}

impl fmt::Debug for CacheScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalFileSystem => f.write_str("LocalFileSystem"),
            #[cfg(feature = "object_store")]
            Self::ObjectStore(store) => f
                .debug_tuple("ObjectStore")
                .field(&Self::object_store_addr(store))
                .finish(),
            Self::Named => f.write_str("Named"),
        }
    }
}

impl PartialEq for CacheScope {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::LocalFileSystem, Self::LocalFileSystem) | (Self::Named, Self::Named) => true,
            #[cfg(feature = "object_store")]
            (Self::ObjectStore(a), Self::ObjectStore(b)) => {
                Self::object_store_addr(a) == Self::object_store_addr(b)
            }
            _ => false,
        }
    }
}

impl Eq for CacheScope {}

impl Hash for CacheScope {
    fn hash<H: Hasher>(&self, state: &mut H) {
        discriminant(self).hash(state);
        #[cfg(feature = "object_store")]
        if let Self::ObjectStore(store) = self {
            Self::object_store_addr(store).hash(state);
        }
    }
}

/// The unified read trait for Vortex I/O sources.
///
/// This trait provides async positional reads to underlying storage and is used by the vortex-file
/// crate to read data from files or object stores.
pub trait VortexReadAt: Send + Sync + 'static {
    /// URI for debugging/logging. Returns `None` for anonymous sources.
    fn uri(&self) -> Option<&Arc<str>> {
        None
    }

    /// Storage scope for cross-file caches (such as the session footer cache).
    ///
    /// Defaults to [`CacheScope::Named`]. Implementations backed by a shared storage system
    /// override this so identical relative paths in different stores never collide.
    fn cache_scope(&self) -> CacheScope {
        CacheScope::Named
    }

    /// Configuration for merging nearby I/O requests into fewer, larger reads.
    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        None
    }

    /// Maximum number of concurrent I/O requests for that should be pulled from this source.
    ///
    /// This value is used to control how many [`VortexReadAt::read_at`] calls can
    /// be in-flight simultaneously. Higher values allow more parallelism but consume
    /// more resources (memory, file descriptors, network connections).
    ///
    /// Implementations should choose a value appropriate for their underlying storage
    /// characteristics. Low-latency sources benefit less from high concurrency, while
    /// high-latency sources (like remote storage) benefit significantly from issuing
    /// many requests in parallel.
    fn concurrency(&self) -> usize;

    /// Asynchronously get the number of bytes of the underlying source.
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>>;

    /// Asynchronously get the [`FileGeneration`] of the underlying source, which cross-file
    /// caches use to detect a file that was replaced at the same path.
    ///
    /// Defaults to `None`, for sources that cannot change or whose callers supply a key that
    /// already identifies their contents. A generation that holds a size lets the caller skip a
    /// separate [`VortexReadAt::size`] request.
    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        future::ready(Ok(None)).boxed()
    }

    /// Request an asynchronous positional read. Results will be returned as a [`BufferHandle`].
    ///
    /// If the reader does not have the requested number of bytes, the returned Future will complete
    /// with an [`UnexpectedEof`][std::io::ErrorKind::UnexpectedEof] error.
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>>;

    /// Request multiple asynchronous positional reads.
    ///
    /// Each item includes its request and result, and is yielded as soon as that read completes.
    /// A failed request does not prevent other results from being yielded. Callers should submit
    /// batches no larger than [`VortexReadAt::concurrency`].
    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let reads = requests
            .iter()
            .copied()
            .map(|request| {
                let read = self.read_at(request.offset, request.length, request.alignment);
                async move { (request, read.await) }
            })
            .collect::<Vec<_>>();
        stream::iter(reads)
            .buffer_unordered(self.concurrency().max(1))
            .boxed()
    }

    /// Request multiple physical reads that may each scatter into target sub-ranges.
    ///
    /// Yield each request's index exactly once, as the read completes. Requests with the same
    /// physical range can have different targets.
    ///
    /// Defaults to [`VortexReadAt::read_ranges`], returning [`CoalescedReadResult::Single`].
    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        let flat: Arc<[ReadAtRequest]> = requests.iter().map(|r| r.request).collect();
        // read_ranges returns the physical range without its batch index. A full buffer works
        // for any matching set of targets, so each completion can take any unused matching index.
        let mut pending = (0..flat.len()).collect::<Vec<_>>();
        self.read_ranges(Arc::clone(&flat))
            .filter_map(move |(request, result)| {
                let Some(index) = take_range_index(&flat, &mut pending, request) else {
                    tracing::warn!(?request, "reader returned an unknown range");
                    return future::ready(None);
                };
                future::ready(Some((index, result.map(CoalescedReadResult::Single))))
            })
            .boxed()
    }
}

fn take_range_index(
    ranges: &[ReadAtRequest],
    pending: &mut Vec<usize>,
    request: ReadAtRequest,
) -> Option<usize> {
    let pos = pending.iter().position(|&i| ranges[i] == request)?;
    Some(pending.swap_remove(pos))
}

impl VortexReadAt for Arc<dyn VortexReadAt> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.as_ref().uri()
    }

    fn cache_scope(&self) -> CacheScope {
        self.as_ref().cache_scope()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.as_ref().coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.as_ref().concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.as_ref().size()
    }

    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        self.as_ref().generation()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.as_ref().read_at(offset, length, alignment)
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        self.as_ref().read_ranges(requests)
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        self.as_ref().read_coalesced(requests)
    }
}

impl<R: VortexReadAt> VortexReadAt for Arc<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.as_ref().uri()
    }

    fn cache_scope(&self) -> CacheScope {
        self.as_ref().cache_scope()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.as_ref().coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.as_ref().concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.as_ref().size()
    }

    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        self.as_ref().generation()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.as_ref().read_at(offset, length, alignment)
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        self.as_ref().read_ranges(requests)
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        self.as_ref().read_coalesced(requests)
    }
}

impl VortexReadAt for ByteBuffer {
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let length = self.len() as u64;
        async move { Ok(length) }.boxed()
    }

    fn concurrency(&self) -> usize {
        16
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let buffer = self.clone();
        async move {
            let start = usize::try_from(offset).vortex_expect("start too big for usize");
            let end =
                usize::try_from(offset + length as u64).vortex_expect("end too big for usize");
            if end > buffer.len() {
                vortex_bail!(
                    "Requested range {}..{} out of bounds for buffer of length {}",
                    start,
                    end,
                    buffer.len()
                );
            }
            Ok(BufferHandle::new_host(
                buffer.slice_unaligned(start..end).aligned(alignment),
            ))
        }
        .boxed()
    }
}

/// A wrapper that instruments a [`VortexReadAt`] with metrics.
#[derive(Clone)]
pub struct InstrumentedReadAt<T: VortexReadAt + Clone> {
    read: T,
    // We use `Arc` to take care of all the complexity that's potentially associated with reference counting
    // and dropping
    metrics: Arc<InnerMetrics>,
}

struct InnerMetrics {
    sizes: Histogram,
    total_size: Counter,
    durations: Timer,
}

impl<T: VortexReadAt + Clone> InstrumentedReadAt<T> {
    pub fn new(read: T, metrics_registry: &dyn MetricsRegistry) -> Self {
        Self::new_with_labels(read, metrics_registry, Vec::<Label>::default())
    }

    pub fn new_with_labels<I, L>(read: T, metrics_registry: &dyn MetricsRegistry, labels: I) -> Self
    where
        I: IntoIterator<Item = L>,
        L: Into<Label>,
    {
        let labels = labels.into_iter().map(|l| l.into()).collect::<Vec<Label>>();
        let sizes = MetricBuilder::new(metrics_registry)
            .add_labels(labels.clone())
            .histogram("vortex.io.read.size");
        let total_size = MetricBuilder::new(metrics_registry)
            .add_labels(labels.clone())
            .counter("vortex.io.read.total_size");
        let durations = MetricBuilder::new(metrics_registry)
            .add_labels(labels)
            .timer("vortex.io.read.duration");

        Self {
            read,
            metrics: Arc::new(InnerMetrics {
                sizes,
                total_size,
                durations,
            }),
        }
    }
}

impl InnerMetrics {
    fn log_sizes(&self) {
        tracing::debug!("Reads: {}", self.sizes.count());
        if !self.sizes.is_empty() {
            tracing::debug!(
                "Read size: p50={} p95={} p99={} p999={}",
                self.sizes.quantile(0.5).vortex_expect("must not be empty"),
                self.sizes.quantile(0.95).vortex_expect("must not be empty"),
                self.sizes.quantile(0.99).vortex_expect("must not be empty"),
                self.sizes
                    .quantile(0.999)
                    .vortex_expect("must not be empty"),
            );
        }
        tracing::debug!("Total read size: {}", self.total_size.value());
    }

    fn log_durations(&self) {
        if !self.durations.is_empty() {
            tracing::debug!(
                "Read duration: p50={}ms p95={}ms p99={}ms p999={}ms",
                self.durations
                    .quantile(0.5)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.95)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.99)
                    .vortex_expect("must not be empty")
                    .as_millis(),
                self.durations
                    .quantile(0.999)
                    .vortex_expect("must not be empty")
                    .as_millis(),
            );
        }
    }
}

// We implement drop for `InnerMetrics` so this will be logged only when we eventually drop the final instance of `InstrumentedRead`
impl Drop for InnerMetrics {
    fn drop(&mut self) {
        self.log_sizes();
        self.log_durations();
    }
}

impl<T: VortexReadAt + Clone> VortexReadAt for InstrumentedReadAt<T> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.read.uri()
    }

    fn cache_scope(&self) -> CacheScope {
        self.read.cache_scope()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.read.coalesce_config()
    }

    fn concurrency(&self) -> usize {
        self.read.concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.read.size()
    }

    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        self.read.generation()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let durations = self.metrics.durations.clone();
        let sizes = self.metrics.sizes.clone();
        let total_size = self.metrics.total_size.clone();

        let read_fut = self.read.read_at(offset, length, alignment);
        async move {
            let _timer = durations.time();
            let buf = read_fut.await;
            sizes.update(length as f64);
            total_size.add(length as u64);
            buf
        }
        .boxed()
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let durations = self.metrics.durations.clone();
        let sizes = self.metrics.sizes.clone();
        let total_size = self.metrics.total_size.clone();
        let start = Instant::now();
        self.read
            .read_ranges(requests)
            .map(move |(request, result)| {
                durations.update(start.elapsed());
                sizes.update(request.length as f64);
                total_size.add(request.length as u64);
                (request, result)
            })
            .boxed()
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        let durations = self.metrics.durations.clone();
        let sizes = self.metrics.sizes.clone();
        let total_size = self.metrics.total_size.clone();
        let start = Instant::now();
        self.read
            .read_coalesced(requests)
            .inspect(move |(_, result)| {
                durations.update(start.elapsed());
                let bytes = match result {
                    Ok(CoalescedReadResult::Single(buf)) => buf.len() as u64,
                    Ok(CoalescedReadResult::Scattered(_, bytes)) => *bytes,
                    Err(_) => return,
                };
                sizes.update(bytes as f64);
                total_size.add(bytes);
            })
            .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBuffer;

    use super::*;

    struct DelayedReadAt;

    impl VortexReadAt for DelayedReadAt {
        fn concurrency(&self) -> usize {
            2
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            async { Ok(2) }.boxed()
        }

        fn read_at(
            &self,
            offset: u64,
            _length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            async move {
                if offset == 0 {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Ok(BufferHandle::new_host(ByteBuffer::from(vec![
                    u8::try_from(offset).vortex_expect("test offset fits in u8"),
                ])))
            }
            .boxed()
        }
    }

    #[test]
    fn test_coalesce_config_in_memory() {
        let config = CoalesceConfig::in_memory();
        assert_eq!(config.distance, 8 * 1024);
        assert_eq!(config.max_size, 8 * 1024);
    }

    #[test]
    fn test_coalesce_config_file() {
        let config = CoalesceConfig::file();
        assert_eq!(config.distance, 1 << 20); // 1MB
        assert_eq!(config.max_size, 4 << 20); // 4MB
    }

    #[test]
    fn test_coalesce_config_object_storage() {
        let config = CoalesceConfig::object_storage();
        assert_eq!(config.distance, 1 << 20); // 1MB
        assert_eq!(config.max_size, 16 << 20); // 16MB
    }

    #[tokio::test]
    async fn test_byte_buffer_read_at() {
        let data = ByteBuffer::from(vec![1, 2, 3, 4, 5]);

        let result = data.read_at(1, 3, Alignment::none()).await.unwrap();
        assert_eq!(result.to_host().await.as_ref(), &[2, 3, 4]);
    }

    #[tokio::test]
    async fn test_byte_buffer_read_ranges() -> VortexResult<()> {
        let data = ByteBuffer::from(vec![1, 2, 3, 4, 5, 6]);
        let requests = Arc::from([
            ReadAtRequest::new(4, 2, Alignment::none()),
            ReadAtRequest::new(0, 1, Alignment::none()),
            ReadAtRequest::new(2, 3, Alignment::none()),
        ]);

        let results = data.read_ranges(requests).collect::<Vec<_>>().await;
        let mut offsets = Vec::new();
        for (request, result) in results {
            offsets.push(request.offset);
            let expected: &[u8] = match request.offset {
                0 => &[1],
                2 => &[3, 4, 5],
                4 => &[5, 6],
                offset => panic!("unexpected offset: {offset}"),
            };
            assert_eq!(result?.to_host().await.as_ref(), expected);
        }
        offsets.sort_unstable();
        assert_eq!(offsets, [0, 2, 4]);
        Ok(())
    }

    #[tokio::test]
    async fn test_read_ranges_keeps_streaming_after_an_error() -> VortexResult<()> {
        let data = ByteBuffer::from(vec![1, 2, 3]);
        let requests = Arc::from([
            ReadAtRequest::new(100, 1, Alignment::none()),
            ReadAtRequest::new(1, 2, Alignment::none()),
        ]);

        let results = data.read_ranges(requests).collect::<Vec<_>>().await;

        assert_eq!(results.len(), 2);
        assert!(results.iter().any(|(_, result)| result.is_err()));
        let (_, valid) = results
            .into_iter()
            .find(|(request, _)| request.offset == 1)
            .vortex_expect("valid request result is present");
        assert_eq!(valid?.to_host().await.as_ref(), &[2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn test_read_ranges_yields_in_completion_order() -> VortexResult<()> {
        let requests = Arc::from([
            ReadAtRequest::new(0, 1, Alignment::none()),
            ReadAtRequest::new(1, 1, Alignment::none()),
        ]);
        let mut results = DelayedReadAt.read_ranges(requests);

        let (first_request, first_result) = results
            .next()
            .await
            .vortex_expect("first result is present");

        assert_eq!(first_request.offset, 1);
        assert_eq!(first_result?.to_host().await.as_ref(), &[1]);
        assert_eq!(results.count().await, 1);
        Ok(())
    }

    #[test]
    fn test_take_range_index_consumes_each_duplicate_once() {
        let first = ReadAtRequest::new(0, 4, Alignment::none());
        let duplicate = ReadAtRequest::new(4, 4, Alignment::none());
        let ranges = [first, duplicate, duplicate];
        let mut pending = vec![0, 1, 2];

        assert_eq!(take_range_index(&ranges, &mut pending, duplicate), Some(1));
        assert_eq!(pending, [0, 2]);
        assert_eq!(take_range_index(&ranges, &mut pending, duplicate), Some(2));
        assert_eq!(take_range_index(&ranges, &mut pending, duplicate), None);
        assert_eq!(take_range_index(&ranges, &mut pending, first), Some(0));
        assert!(pending.is_empty());
    }

    #[tokio::test]
    async fn test_byte_buffer_read_out_of_bounds() {
        let data = ByteBuffer::from(vec![1, 2, 3]);

        let result = data.read_at(1, 9, Alignment::none()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_arc_read_at() {
        let data = Arc::new(ByteBuffer::from(vec![1, 2, 3, 4, 5]));

        let result = data.read_at(2, 3, Alignment::none()).await.unwrap();
        assert_eq!(result.to_host().await.as_ref(), &[3, 4, 5]);

        let size = data.size().await.unwrap();
        assert_eq!(size, 5);
    }
}
