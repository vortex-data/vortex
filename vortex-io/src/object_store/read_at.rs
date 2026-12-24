// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

use futures::FutureExt;
use futures::SinkExt;
use futures::StreamExt;
use futures::channel::mpsc;
use futures::future::BoxFuture;
use futures::stream;
use object_store::GetOptions;
use object_store::GetRange;
use object_store::GetResultPayload;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use vortex_array::buffer::BufferHandle;
use vortex_array::memory::BufferAllocatorRef;
use vortex_buffer::Alignment;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::CacheScope;
use crate::CoalesceConfig;
use crate::CoalescedReadAtRequest;
use crate::CoalescedReadAtStream;
use crate::CoalescedReadResult;
use crate::ReadAtRequest;
use crate::ReadAtStream;
use crate::VortexReadAt;
use crate::filesystem::FileGeneration;
use crate::runtime::Handle;
#[cfg(not(target_arch = "wasm32"))]
use crate::std_file::read_file_range;
#[cfg(not(target_arch = "wasm32"))]
use crate::std_file::read_file_scattered;

/// Default number of concurrent requests to allow.
pub const DEFAULT_CONCURRENCY: usize = 192;

/// An object store backed I/O source.
///
/// The object must remain unchanged while the source is in use. Local file payloads retain
/// their opened file for subsequent reads, including when the path is renamed or replaced.
pub struct ObjectStoreReadAt {
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    uri: Arc<str>,
    handle: Handle,
    allocator: BufferAllocatorRef,
    concurrency: usize,
    coalesce_config: Option<CoalesceConfig>,
    /// Keep the opened local object for subsequent ranges, as with `FileReadAt`.
    #[cfg(not(target_arch = "wasm32"))]
    local_file: Arc<OnceLock<Arc<File>>>,
}

impl ObjectStoreReadAt {
    /// Create a new object store source.
    pub fn new(store: Arc<dyn ObjectStore>, path: ObjectPath, handle: Handle) -> Self {
        Self::new_with_allocator(
            store,
            path,
            handle,
            BufferAllocatorRef::statically_allocated(),
        )
    }

    /// Create a new object store source with a custom writable buffer allocator.
    pub fn new_with_allocator(
        store: Arc<dyn ObjectStore>,
        path: ObjectPath,
        handle: Handle,
        allocator: BufferAllocatorRef,
    ) -> Self {
        let uri = Arc::from(path.to_string());
        Self {
            store,
            path,
            uri,
            handle,
            allocator,
            concurrency: DEFAULT_CONCURRENCY,
            coalesce_config: Some(CoalesceConfig::object_storage()),
            #[cfg(not(target_arch = "wasm32"))]
            local_file: Arc::new(OnceLock::new()),
        }
    }

    /// Set the concurrency for this source.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Set the coalesce config for this source.
    pub fn with_coalesce_config(mut self, config: CoalesceConfig) -> Self {
        self.coalesce_config = Some(config);
        self
    }
}

async fn read_object_store_range(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    io_handle: Handle,
    allocator: BufferAllocatorRef,
    request: ReadAtRequest,
    #[cfg(not(target_arch = "wasm32"))] local_file: Arc<OnceLock<Arc<File>>>,
) -> VortexResult<BufferHandle> {
    let ReadAtRequest {
        offset,
        length,
        alignment,
    } = request;
    let end = offset
        .checked_add(length as u64)
        .ok_or_else(|| vortex_err!("Read range overflow: offset {offset} length {length}"))?;
    let range = offset..end;

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(file) = local_file.get() {
        return read_file_range(Arc::clone(file), io_handle, allocator, request).await;
    }

    let response = store
        .get_opts(
            &path,
            GetOptions {
                range: Some(GetRange::Bounded(range.clone())),
                ..Default::default()
            },
        )
        .await?;

    match response.payload {
        #[cfg(not(target_arch = "wasm32"))]
        GetResultPayload::File(file, _) => {
            // Resolve the path through the store once, preserving prefixed/custom stores.
            // Concurrent first reads all use the same opened file once it is published.
            let file = local_file.get_or_init(|| Arc::new(file));
            read_file_range(Arc::clone(file), io_handle, allocator, request).await
        }
        #[cfg(target_arch = "wasm32")]
        GetResultPayload::File(..) => {
            unreachable!("File payload not supported on wasm32")
        }
        GetResultPayload::Stream(mut byte_stream) => {
            let mut buffer = allocator.with_capacity_aligned::<u8>(length, alignment);
            while let Some(bytes) = byte_stream.next().await {
                let bytes = bytes?;
                vortex_ensure!(
                    bytes.len() <= length - buffer.len(),
                    "Object store stream returned too many bytes (range: {:?})",
                    range
                );
                buffer.extend_from_slice(&bytes);
            }

            vortex_ensure_eq!(
                buffer.len(),
                length,
                "Object store stream returned too few bytes (range: {:?})",
                range
            );

            Ok(BufferHandle::new_host(buffer.freeze()))
        }
    }
}

async fn read_object_store_coalesced(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    io_handle: Handle,
    allocator: BufferAllocatorRef,
    coalesced: CoalescedReadAtRequest,
    #[cfg(not(target_arch = "wasm32"))] local_file: Arc<OnceLock<Arc<File>>>,
) -> VortexResult<CoalescedReadResult> {
    if coalesced.sub_ranges.is_empty() {
        let buffer = read_object_store_range(
            store,
            path,
            io_handle,
            allocator,
            coalesced.request,
            #[cfg(not(target_arch = "wasm32"))]
            local_file,
        )
        .await?;
        return Ok(CoalescedReadResult::Single(buffer));
    }

    if coalesced.sub_ranges.len() == 1 {
        let buffer = read_object_store_range(
            store,
            path,
            io_handle,
            allocator,
            coalesced.sub_ranges[0],
            #[cfg(not(target_arch = "wasm32"))]
            local_file,
        )
        .await?;
        let bytes = buffer.len() as u64;
        return Ok(CoalescedReadResult::Scattered(vec![Ok(buffer)], bytes));
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(file) = local_file.get() {
        return read_file_scattered(Arc::clone(file), io_handle, allocator, coalesced.sub_ranges)
            .await;
    }

    let sub_ranges = coalesced.sub_ranges;
    let mut wire_start = u64::MAX;
    let mut wire_end = 0u64;
    for sub in sub_ranges.iter() {
        if sub.length == 0 {
            continue;
        }
        wire_start = wire_start.min(sub.offset);
        let sub_end = sub.offset.checked_add(sub.length as u64).ok_or_else(|| {
            vortex_err!(
                "Sub-range end overflow: offset {} length {}",
                sub.offset,
                sub.length
            )
        })?;
        wire_end = wire_end.max(sub_end);
    }

    if wire_start >= wire_end {
        let buffers = sub_ranges
            .iter()
            .map(|sub| {
                Ok(BufferHandle::new_host(ByteBuffer::empty_aligned(
                    sub.alignment,
                )))
            })
            .collect();
        return Ok(CoalescedReadResult::Scattered(buffers, 0));
    }

    let wire_len = usize::try_from(wire_end - wire_start).map_err(|_| {
        vortex_err!(
            "Coalesced range length exceeds usize: {}..{}",
            wire_start,
            wire_end
        )
    })?;
    let range = wire_start..wire_end;

    let response = store
        .get_opts(
            &path,
            GetOptions {
                range: Some(GetRange::Bounded(range.clone())),
                ..Default::default()
            },
        )
        .await?;

    match response.payload {
        #[cfg(not(target_arch = "wasm32"))]
        GetResultPayload::File(file, _) => {
            let file = local_file.get_or_init(|| Arc::new(file));
            read_file_scattered(Arc::clone(file), io_handle, allocator, sub_ranges).await
        }
        #[cfg(target_arch = "wasm32")]
        GetResultPayload::File(..) => {
            unreachable!("File payload not supported on wasm32")
        }
        GetResultPayload::Stream(mut byte_stream) => {
            let mut entries: Vec<(usize, u64, u64, BufferMut<u8>)> = sub_ranges
                .iter()
                .enumerate()
                .map(|(idx, sub)| {
                    let end = sub.offset + sub.length as u64;
                    let buf = allocator.with_capacity_aligned::<u8>(sub.length, sub.alignment);
                    (idx, sub.offset, end, buf)
                })
                .collect();

            if !entries.is_sorted_by_key(|(_, offset, ..)| *offset) {
                entries.sort_unstable_by_key(|(_, offset, ..)| *offset);
            }

            let mut written = 0usize;
            let mut first_active = 0usize;

            while let Some(bytes) = byte_stream.next().await {
                let bytes = bytes?;
                let chunk_len = bytes.len();
                vortex_ensure!(
                    chunk_len <= wire_len - written,
                    "Object store stream returned too many bytes (range: {:?})",
                    range
                );

                let chunk_start = wire_start + written as u64;
                let chunk_end = chunk_start + chunk_len as u64;

                while first_active < entries.len() && entries[first_active].2 <= chunk_start {
                    first_active += 1;
                }

                for (_, sub_start, sub_end, buf) in &mut entries[first_active..] {
                    let sub_start = *sub_start;
                    let sub_end = *sub_end;
                    if sub_start >= chunk_end {
                        break;
                    }
                    if sub_end <= chunk_start {
                        continue;
                    }
                    let copy_start = chunk_start.max(sub_start);
                    let copy_end = chunk_end.min(sub_end);
                    let src_start = usize::try_from(copy_start - chunk_start)
                        .vortex_expect("chunk offset fits in usize");
                    let src_end = usize::try_from(copy_end - chunk_start)
                        .vortex_expect("chunk end fits in usize");
                    buf.extend_from_slice(&bytes[src_start..src_end]);
                }

                written += chunk_len;
            }

            vortex_ensure_eq!(
                written,
                wire_len,
                "Object store stream returned too few bytes (range: {:?})",
                range
            );

            let mut results: Vec<Option<VortexResult<BufferHandle>>> =
                (0..entries.len()).map(|_| None).collect();
            for (orig_idx, _, _, buf) in entries {
                results[orig_idx] = Some(Ok(BufferHandle::new_host(buf.freeze())));
            }
            Ok(CoalescedReadResult::Scattered(
                results
                    .into_iter()
                    .map(|res| res.vortex_expect("every sub-range was initialized"))
                    .collect(),
                written as u64,
            ))
        }
    }
}

impl VortexReadAt for ObjectStoreReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn cache_scope(&self) -> CacheScope {
        CacheScope::object_store(&self.store)
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.coalesce_config
    }

    fn concurrency(&self) -> usize {
        self.concurrency
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        async move {
            store
                .head(&path)
                .await
                .map(|h| h.size)
                .map_err(VortexError::from)
        }
        .boxed()
    }

    fn generation(&self) -> BoxFuture<'static, VortexResult<Option<FileGeneration>>> {
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        async move {
            let meta = store.head(&path).await.map_err(VortexError::from)?;
            Ok(Some(FileGeneration::from_object_meta(&meta)))
        }
        .boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        let handle = self.handle.clone();
        let allocator = self.allocator.clone();
        let io_handle = handle.clone();
        handle
            .spawn_io(read_object_store_range(
                store,
                path,
                io_handle,
                allocator,
                ReadAtRequest::new(offset, length, alignment),
                #[cfg(not(target_arch = "wasm32"))]
                Arc::clone(&self.local_file),
            ))
            .boxed()
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        if requests.is_empty() {
            return stream::empty().boxed();
        }

        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        let handle = self.handle.clone();
        let allocator = self.allocator.clone();
        let concurrency = self.concurrency.max(1);
        let (mut send, recv) = mpsc::channel(concurrency);
        let io_handle = handle.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let local_file = Arc::clone(&self.local_file);

        // A single runtime task drives all GETs, avoiding one spawn per range. Do not use
        // ObjectStore::get_ranges here: it returns one Vec after every range completes, whereas
        // VortexReadAt::read_ranges must expose each result as soon as it is ready.
        let task = handle.spawn_io(async move {
            let reads = requests.iter().copied().map(|request| {
                let store = Arc::clone(&store);
                let path = path.clone();
                let io_handle = io_handle.clone();
                let allocator = allocator.clone();
                #[cfg(not(target_arch = "wasm32"))]
                let local_file = Arc::clone(&local_file);
                async move {
                    let result = read_object_store_range(
                        store,
                        path,
                        io_handle,
                        allocator,
                        request,
                        #[cfg(not(target_arch = "wasm32"))]
                        local_file,
                    )
                    .await;
                    (request, result)
                }
            });

            let mut reads = stream::iter(reads).buffer_unordered(concurrency);
            while let Some(result) = reads.next().await {
                if send.send(result).await.is_err() {
                    break;
                }
            }
        });

        async_stream::stream! {
            let mut recv = recv;
            while let Some(result) = recv.next().await {
                yield result;
            }
            task.await;
        }
        .boxed()
    }

    fn read_coalesced(&self, requests: Arc<[CoalescedReadAtRequest]>) -> CoalescedReadAtStream {
        if requests.is_empty() {
            return stream::empty().boxed();
        }

        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        let handle = self.handle.clone();
        let allocator = self.allocator.clone();
        let concurrency = self.concurrency.max(1);
        let (mut send, recv) = mpsc::channel(concurrency);
        let io_handle = handle.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let local_file = Arc::clone(&self.local_file);

        let task = handle.spawn_io(async move {
            let reads = requests.iter().cloned().enumerate().map(|(index, req)| {
                let store = Arc::clone(&store);
                let path = path.clone();
                let io_handle = io_handle.clone();
                let allocator = allocator.clone();
                #[cfg(not(target_arch = "wasm32"))]
                let local_file = Arc::clone(&local_file);
                async move {
                    let result = read_object_store_coalesced(
                        store,
                        path,
                        io_handle,
                        allocator,
                        req,
                        #[cfg(not(target_arch = "wasm32"))]
                        local_file,
                    )
                    .await;
                    (index, result)
                }
            });

            let mut reads = stream::iter(reads).buffer_unordered(concurrency);
            while let Some(result) = reads.next().await {
                if send.send(result).await.is_err() {
                    break;
                }
            }
        });

        async_stream::stream! {
            let mut recv = recv;
            while let Some(result) = recv.next().await {
                yield result;
            }
            task.await;
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {

    #[cfg(unix)]
    use std::fs;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use object_store::PutPayload;
    #[cfg(unix)]
    use object_store::local::LocalFileSystem;
    use object_store::memory::InMemory;
    #[cfg(unix)]
    use tempfile::tempdir;

    use super::*;
    use crate::runtime::AbortHandle;
    use crate::runtime::AbortHandleRef;
    use crate::runtime::Executor;

    const TEST_DATA: &[u8] = b"object store test data";

    #[derive(Default)]
    struct CountingExecutor {
        spawn_count: AtomicUsize,
        spawn_io_count: AtomicUsize,
    }

    impl Executor for CountingExecutor {
        fn spawn(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.spawn_count.fetch_add(1, Ordering::SeqCst);
            TokioAbortHandle::new_handle(tokio::spawn(fut).abort_handle())
        }

        fn spawn_io(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.spawn_io_count.fetch_add(1, Ordering::SeqCst);
            TokioAbortHandle::new_handle(tokio::spawn(fut).abort_handle())
        }

        fn spawn_cpu(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            TokioAbortHandle::new_handle(tokio::spawn(async move { task() }).abort_handle())
        }

        fn spawn_blocking_io(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            TokioAbortHandle::new_handle(tokio::task::spawn_blocking(task).abort_handle())
        }
    }

    struct TokioAbortHandle(tokio::task::AbortHandle);

    impl TokioAbortHandle {
        fn new_handle(handle: tokio::task::AbortHandle) -> AbortHandleRef {
            Box::new(Self(handle))
        }
    }

    impl AbortHandle for TokioAbortHandle {
        fn abort(self: Box<Self>) {
            self.0.abort();
        }
    }

    #[tokio::test]
    async fn read_at_uses_spawn_io() -> anyhow::Result<()> {
        let executor = Arc::new(CountingExecutor::default());
        let runtime = Arc::clone(&executor) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&runtime));

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let path = ObjectPath::from("test.bin");
        store.put(&path, PutPayload::from_static(TEST_DATA)).await?;

        let reader = ObjectStoreReadAt::new(store, path, handle);
        let buffer = reader.read_at(7, 5, Alignment::new(1)).await?;

        assert_eq!(buffer.to_host().await.as_slice(), b"store");
        assert_eq!(executor.spawn_io_count.load(Ordering::SeqCst), 1);
        assert_eq!(executor.spawn_count.load(Ordering::SeqCst), 0);

        Ok(())
    }

    #[tokio::test]
    async fn read_ranges_uses_one_io_task() -> anyhow::Result<()> {
        let executor = Arc::new(CountingExecutor::default());
        let runtime = Arc::clone(&executor) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&runtime));

        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        let path = ObjectPath::from("test.bin");
        store.put(&path, PutPayload::from_static(TEST_DATA)).await?;

        let reader = ObjectStoreReadAt::new(store, path, handle);
        let requests: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(0, 6, Alignment::new(1)),
            ReadAtRequest::new(7, 5, Alignment::new(1)),
            ReadAtRequest::new(18, 4, Alignment::new(1)),
        ]);
        let results = reader.read_ranges(requests).collect::<Vec<_>>().await;

        assert_eq!(results.len(), 3);
        let mut ranges = Vec::new();
        for (request, result) in results {
            ranges.push((request.offset, request.length));
            let buffer = result?;
            let offset = usize::try_from(request.offset)?;
            assert_eq!(buffer.len(), request.length);
            assert_eq!(
                buffer.to_host().await.as_slice(),
                &TEST_DATA[offset..offset + request.length]
            );
        }
        ranges.sort_unstable();
        assert_eq!(ranges, [(0, 6), (7, 5), (18, 4)]);
        assert_eq!(executor.spawn_io_count.load(Ordering::SeqCst), 1);
        assert_eq!(executor.spawn_count.load(Ordering::SeqCst), 0);

        Ok(())
    }

    #[tokio::test]
    async fn read_coalesced_rejects_short_streams() -> VortexResult<()> {
        let executor = Arc::new(CountingExecutor::default()) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&executor));
        let store = Arc::new(InMemory::new());
        let path = ObjectPath::from("test.bin");
        store.put(&path, PutPayload::from_static(TEST_DATA)).await?;
        let reader = ObjectStoreReadAt::new(store, path, handle);

        // InMemory truncates bounded reads at EOF, leaving the final target partially filled.
        let alignment = Alignment::new(64);
        let tail = ReadAtRequest::new(20, 4, alignment);
        let requests = Arc::from([
            CoalescedReadAtRequest::single(tail),
            CoalescedReadAtRequest::coalesced(
                ReadAtRequest::new(0, 24, alignment),
                Arc::from([ReadAtRequest::new(0, 6, alignment), tail]),
            ),
        ]);
        let results = reader.read_coalesced(requests).collect::<Vec<_>>().await;
        assert_eq!(results.len(), 2);
        for (_, result) in results {
            let Err(err) = result else {
                panic!("expected a short read");
            };
            assert!(err.to_string().contains("too few bytes"));
        }
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_ranges_keep_the_opened_file() -> VortexResult<()> {
        let directory = tempdir()?;
        let file_path = directory.path().join("test.bin");
        fs::write(&file_path, TEST_DATA)?;
        let store = Arc::new(LocalFileSystem::new_with_prefix(directory.path())?);
        let executor = Arc::new(CountingExecutor::default()) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&executor));
        let reader = ObjectStoreReadAt::new(store, ObjectPath::from("test.bin"), handle);

        let buffer = reader.read_at(7, 5, Alignment::new(64)).await?;
        assert_eq!(buffer.to_host().await.as_slice(), b"store");
        fs::rename(&file_path, directory.path().join("old.bin"))?;
        fs::write(&file_path, b"replacement")?;

        let requests: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(18, 4, Alignment::new(64)),
            ReadAtRequest::new(0, 6, Alignment::new(64)),
            ReadAtRequest::new(7, 5, Alignment::new(64)),
        ]);
        let results = reader.read_ranges(requests).collect::<Vec<_>>().await;
        assert_eq!(results.len(), 3);
        for (request, result) in results {
            let buffer = result?.to_host().await;
            let offset = usize::try_from(request.offset)?;
            assert_eq!(
                buffer.as_slice(),
                &TEST_DATA[offset..offset + request.length]
            );
            assert_eq!(buffer.as_ptr() as usize % 64, 0);
        }

        // A retained descriptor must still report a short read rather than return uninitialized data.
        assert!(reader.read_at(20, 4, Alignment::new(64)).await.is_err());
        let buffer = reader.read_at(18, 4, Alignment::new(64)).await?;
        assert_eq!(buffer.to_host().await.as_slice(), b"data");
        Ok(())
    }

    #[derive(Debug)]
    struct ChunkedStore {
        data: bytes::Bytes,
        chunk_size: usize,
        gets: Arc<AtomicUsize>,
        requested_ranges: Arc<parking_lot::Mutex<Vec<std::ops::Range<u64>>>>,
    }

    impl std::fmt::Display for ChunkedStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("ChunkedStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ChunkedStore {
        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: PutPayload,
            _opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            Err(object_store::Error::NotImplemented {
                operation: "put_opts".into(),
                implementer: "ChunkedStore".into(),
            })
        }

        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            Err(object_store::Error::NotImplemented {
                operation: "put_multipart_opts".into(),
                implementer: "ChunkedStore".into(),
            })
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let range = match options.range {
                Some(GetRange::Bounded(r)) => r,
                _ => 0..self.data.len() as u64,
            };
            self.requested_ranges.lock().push(range.clone());
            let start = usize::try_from(range.start).unwrap();
            let end = usize::try_from(range.end).unwrap();
            let slice = self.data.slice(start..end);
            let chunk_size = self.chunk_size;
            let chunks: Vec<object_store::Result<bytes::Bytes>> = (0..slice.len())
                .step_by(chunk_size)
                .map(|off| Ok(slice.slice(off..(off + chunk_size).min(slice.len()))))
                .collect();
            let meta = object_store::ObjectMeta {
                location: location.clone(),
                last_modified: Default::default(),
                size: self.data.len() as u64,
                e_tag: None,
                version: None,
            };
            Ok(object_store::GetResult {
                payload: GetResultPayload::Stream(stream::iter(chunks).boxed()),
                meta,
                range,
                attributes: Default::default(),
                extensions: Default::default(),
            })
        }

        fn delete_stream(
            &self,
            _locations: stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            stream::empty().boxed()
        }

        fn list(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
            stream::empty().boxed()
        }

        async fn list_with_delimiter(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            Err(object_store::Error::NotImplemented {
                operation: "list_with_delimiter".into(),
                implementer: "ChunkedStore".into(),
            })
        }

        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            Err(object_store::Error::NotImplemented {
                operation: "copy_opts".into(),
                implementer: "ChunkedStore".into(),
            })
        }
    }

    #[tokio::test]
    async fn read_coalesced_stream_scatters_across_chunks_and_gaps() -> VortexResult<()> {
        let executor = Arc::new(CountingExecutor::default()) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&executor));

        let data: Vec<u8> = (0..4096usize)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let gets = Arc::new(AtomicUsize::new(0));
        let requested_ranges = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let store = Arc::new(ChunkedStore {
            data: bytes::Bytes::from(data.clone()),
            chunk_size: 7,
            gets: Arc::clone(&gets),
            requested_ranges: Arc::clone(&requested_ranges),
        }) as Arc<dyn ObjectStore>;

        let reader = ObjectStoreReadAt::new(store, ObjectPath::from("test.bin"), handle);
        let sub_ranges: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(37, 25, Alignment::new(8)),
            ReadAtRequest::new(62, 19, Alignment::new(64)),
            ReadAtRequest::new(200, 0, Alignment::new(64)),
            ReadAtRequest::new(500, 100, Alignment::new(4096)),
            ReadAtRequest::new(540, 80, Alignment::new(64)),
            ReadAtRequest::new(3000, 64, Alignment::new(64)),
        ]);
        let coalesced = CoalescedReadAtRequest::coalesced(
            ReadAtRequest::new(0, 3064, Alignment::new(4096)),
            Arc::clone(&sub_ranges),
        );

        let mut results = reader
            .read_coalesced(Arc::from([coalesced]))
            .collect::<Vec<_>>()
            .await;
        assert_eq!(results.len(), 1);
        assert_eq!(gets.load(Ordering::SeqCst), 1);
        {
            let ranges = requested_ranges.lock();
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0], 37..3064);
        }

        let (index, res) = results.pop().unwrap();
        assert_eq!(index, 0);
        let CoalescedReadResult::Scattered(buffers, bytes) = res? else {
            panic!("expected scattered result");
        };
        assert_eq!(bytes, 3064 - 37);
        assert_eq!(buffers.len(), sub_ranges.len());

        for (sub, buf_res) in sub_ranges.iter().zip(buffers) {
            let buf = buf_res?.to_host().await;
            let start = usize::try_from(sub.offset).unwrap();
            assert_eq!(buf.as_slice(), &data[start..start + sub.length]);
            assert!(sub.alignment.is_ptr_aligned(buf.as_ptr()));
            let slack = sub
                .alignment
                .as_usize()
                .max(Alignment::DEFAULT_ALIGNMENT.as_usize());
            assert!(
                buf.backing_capacity() <= buf.len() + slack,
                "len={}, backing_capacity={}",
                buf.len(),
                buf.backing_capacity()
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_coalesced_local_file_scatters_into_tight_buffers() -> VortexResult<()> {
        let directory = tempdir()?;
        let file_path = directory.path().join("local.bin");
        let data: Vec<u8> = (0..8192usize)
            .map(|i| u8::try_from(i % 199).unwrap())
            .collect();
        fs::write(&file_path, &data)?;

        let store = Arc::new(LocalFileSystem::new_with_prefix(directory.path())?);
        let executor = Arc::new(CountingExecutor::default()) as Arc<dyn Executor>;
        let handle = Handle::new(Arc::downgrade(&executor));
        let reader = ObjectStoreReadAt::new(store, ObjectPath::from("local.bin"), handle);

        let sub_ranges: Arc<[ReadAtRequest]> = Arc::from([
            ReadAtRequest::new(16, 40, Alignment::new(64)),
            ReadAtRequest::new(1024, 128, Alignment::new(4096)),
            ReadAtRequest::new(7000, 64, Alignment::new(64)),
        ]);
        let coalesced = CoalescedReadAtRequest::coalesced(
            ReadAtRequest::new(0, 7064, Alignment::new(4096)),
            Arc::clone(&sub_ranges),
        );

        for _ in 0..2 {
            let mut results = reader
                .read_coalesced(Arc::from([coalesced.clone()]))
                .collect::<Vec<_>>()
                .await;
            let CoalescedReadResult::Scattered(buffers, _) = results.pop().unwrap().1? else {
                panic!("expected scattered result");
            };
            for (sub, buf_res) in sub_ranges.iter().zip(buffers) {
                let buf = buf_res?.to_host().await;
                let start = usize::try_from(sub.offset).unwrap();
                assert_eq!(buf.as_slice(), &data[start..start + sub.length]);
                assert!(sub.alignment.is_ptr_aligned(buf.as_ptr()));
                let slack = sub
                    .alignment
                    .as_usize()
                    .max(Alignment::DEFAULT_ALIGNMENT.as_usize());
                assert!(buf.backing_capacity() <= buf.len() + slack);
            }
        }
        Ok(())
    }
}
