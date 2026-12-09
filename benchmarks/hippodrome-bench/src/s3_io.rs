// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{
    ClientOptions, CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload, ListResult,
    MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions,
    PutPayload, PutResult,
};
use serde::{Deserialize, Serialize};
use url::Url;

#[derive(Default, Debug)]
pub struct IoStats {
    pub get_requests: AtomicU64,
    pub get_bytes: AtomicU64,
    pub head_requests: AtomicU64,
    pub list_requests: AtomicU64,
    pub put_requests: AtomicU64,
    pub put_bytes: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct IoSnapshot {
    pub get_requests: u64,
    pub get_bytes: u64,
    pub head_requests: u64,
    pub list_requests: u64,
}

impl IoStats {
    pub fn reset(&self) {
        self.get_requests.store(0, Ordering::Relaxed);
        self.get_bytes.store(0, Ordering::Relaxed);
        self.head_requests.store(0, Ordering::Relaxed);
        self.list_requests.store(0, Ordering::Relaxed);
        self.put_requests.store(0, Ordering::Relaxed);
        self.put_bytes.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> IoSnapshot {
        IoSnapshot {
            get_requests: self.get_requests.load(Ordering::Relaxed),
            get_bytes: self.get_bytes.load(Ordering::Relaxed),
            head_requests: self.head_requests.load(Ordering::Relaxed),
            list_requests: self.list_requests.load(Ordering::Relaxed),
        }
    }
}

/// Wrapper around any `ObjectStore` that counts every GET/HEAD/LIST request and exact bytes read.
pub struct CountingObjectStore {
    inner: Arc<dyn ObjectStore>,
    stats: Arc<IoStats>,
}

impl CountingObjectStore {
    pub fn new(inner: Arc<dyn ObjectStore>, stats: Arc<IoStats>) -> Self {
        Self { inner, stats }
    }

    /// Perform a single bounded range GET, returning raw `Bytes`, always counted accurately.
    #[allow(dead_code)]
    pub async fn fetch_range(&self, location: &ObjectPath, range: Range<u64>) -> Result<Bytes> {
        let res = self
            .get_opts(
                location,
                GetOptions {
                    range: Some(GetRange::Bounded(range)),
                    ..Default::default()
                },
            )
            .await
            .with_context(|| format!("S3 GET range failed for {location}"))?;
        let bytes = res.bytes().await?;
        Ok(bytes)
    }
}

impl fmt::Display for CountingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingObjectStore({})", self.inner)
    }
}

impl fmt::Debug for CountingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingObjectStore")
            .field("inner", &self.inner)
            .finish()
    }
}

#[async_trait]
impl ObjectStore for CountingObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.stats.put_requests.fetch_add(1, Ordering::Relaxed);
        self.stats
            .put_bytes
            .fetch_add(payload.content_length() as u64, Ordering::Relaxed);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.stats.put_requests.fetch_add(1, Ordering::Relaxed);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let is_head = options.head;
        let mut res = self.inner.get_opts(location, options).await?;
        if is_head {
            self.stats.head_requests.fetch_add(1, Ordering::Relaxed);
        } else {
            let nbytes = res.range.end.saturating_sub(res.range.start);
            self.stats.get_requests.fetch_add(1, Ordering::Relaxed);
            self.stats.get_bytes.fetch_add(nbytes, Ordering::Relaxed);
            // For local filesystem testing, materialize `GetResultPayload::File` into a `Stream`
            // so `ObjectStoreReadAt` cannot cache the raw fd and bypass `CountingObjectStore`.
            if matches!(res.payload, GetResultPayload::File(..)) {
                let meta = res.meta.clone();
                let range = res.range.clone();
                let attributes = res.attributes.clone();
                let extensions = std::mem::take(&mut res.extensions);
                let bytes = res.bytes().await?;
                let stream = futures::stream::once(async move { Ok(bytes) }).boxed();
                res = GetResult {
                    payload: GetResultPayload::Stream(stream),
                    meta,
                    range,
                    attributes,
                    extensions,
                };
            }
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let out = self.inner.get_ranges(location, ranges).await?;
        self.stats
            .get_requests
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        let total: u64 = out.iter().map(|b| b.len() as u64).sum();
        self.stats.get_bytes.fetch_add(total, Ordering::Relaxed);
        Ok(out)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.stats.list_requests.fetch_add(1, Ordering::Relaxed);
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> object_store::Result<ListResult> {
        self.stats.list_requests.fetch_add(1, Ordering::Relaxed);
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Parse an `s3://bucket/prefix` or local directory path into `(ObjectStore, prefix)`.
pub fn build_object_store(uri: &str) -> Result<(Arc<dyn ObjectStore>, String)> {
    if uri.starts_with("s3://") {
        let url = Url::parse(uri).with_context(|| format!("invalid s3 uri: {uri}"))?;
        let bucket = url
            .host_str()
            .ok_or_else(|| anyhow::anyhow!("missing bucket in {uri}"))?;
        let prefix = url.path().trim_matches('/').to_string();
        let client_opts = ClientOptions::new()
            .with_pool_max_idle_per_host(128)
            .with_timeout(std::time::Duration::from_secs(60));
        let mut builder = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .with_client_options(client_opts);
        if std::env::var("AWS_REGION").is_err() && std::env::var("AWS_DEFAULT_REGION").is_err() {
            builder = builder.with_region("us-east-1");
        }
        let store = builder
            .build()
            .with_context(|| format!("build AmazonS3 store for bucket {bucket}"))?;
        Ok((Arc::new(store), prefix))
    } else {
        let path_str = uri.strip_prefix("file://").unwrap_or(uri);
        std::fs::create_dir_all(path_str)
            .with_context(|| format!("create local store dir {path_str}"))?;
        let store = LocalFileSystem::new_with_prefix(path_str)
            .with_context(|| format!("open LocalFileSystem at {path_str}"))?;
        Ok((Arc::new(store), String::new()))
    }
}

/// List all `part_*.vortex` files under `prefix`, sorted by filename, with exact byte sizes.
#[allow(dead_code)]
pub async fn list_vortex_parts(
    store: &Arc<dyn ObjectStore>,
    prefix: &str,
) -> Result<Vec<(ObjectPath, u64)>> {
    let prefix_path = if prefix.is_empty() {
        None
    } else {
        Some(ObjectPath::from(prefix))
    };
    let mut stream = store.list(prefix_path.as_ref());
    let mut parts: Vec<(ObjectPath, u64)> = Vec::new();
    while let Some(meta) = stream.next().await {
        let meta = meta?;
        let name = meta.location.filename().unwrap_or("");
        if name.starts_with("part_") && name.ends_with(".vortex") {
            parts.push((meta.location, meta.size));
        }
    }
    if parts.is_empty() {
        bail!("no part_*.vortex files found under prefix '{prefix}'");
    }
    parts.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
    Ok(parts)
}

/// Upload a local file to `ObjectStore` using concurrent multipart upload for large objects.
pub async fn upload_file_to_store(
    store: &Arc<dyn ObjectStore>,
    remote_path: &ObjectPath,
    local_path: &std::path::Path,
) -> Result<u64> {
    use futures::stream::FuturesUnordered;
    use tokio::io::AsyncReadExt;

    let file_size = std::fs::metadata(local_path)?.len();
    const PART_SIZE: usize = 32 * 1024 * 1024; // 32 MiB parts
    const MAX_IN_FLIGHT: usize = 8;

    if file_size <= PART_SIZE as u64 {
        let data = tokio::fs::read(local_path).await?;
        store.put(remote_path, PutPayload::from(data)).await?;
        return Ok(file_size);
    }

    let mut file = tokio::fs::File::open(local_path).await?;
    let mut upload = store.put_multipart(remote_path).await?;
    let mut in_flight = FuturesUnordered::new();

    loop {
        let mut buf = vec![0u8; PART_SIZE];
        let mut filled = 0;
        while filled < PART_SIZE {
            let n = file.read(&mut buf[filled..]).await?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        buf.truncate(filled);
        in_flight.push(upload.put_part(PutPayload::from(Bytes::from(buf))));
        if in_flight.len() >= MAX_IN_FLIGHT {
            in_flight.next().await.transpose()?;
        }
    }
    while let Some(res) = in_flight.next().await {
        res?;
    }
    upload.complete().await?;
    Ok(file_size)
}
