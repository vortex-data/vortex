// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Admission, accounting and response pacing for simulated requests.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use bytes::BytesMut;
use futures::Stream;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use object_store::CopyOptions;
use object_store::GetOptions;
use object_store::GetResult;
use object_store::GetResultPayload;
use object_store::ListResult;
use object_store::MultipartUpload;
use object_store::ObjectMeta;
use object_store::ObjectStore;
use object_store::PutMultipartOptions;
use object_store::PutOptions;
use object_store::PutPayload;
use object_store::PutResult;
use object_store::Result;
use object_store::path::Path;
use parking_lot::Mutex;
use serde::Serialize;
use tokio::time::Instant;

use crate::Config;
use crate::Mode;
use crate::network::Lease;
use crate::network::Router;
use crate::pacing::Pacing;
use crate::pacing::wait_until;

/// Simulated operations shared between clones. Local GET and HEAD bypass accounting. LIST counts pages, including empty listings.
#[derive(Debug, Default, Clone, Serialize)]
pub struct Metrics {
    /// GETs admitted, including failures.
    pub get: u64,
    /// HEADs admitted.
    pub head: u64,
    /// LIST pages admitted.
    pub list: u64,
    /// Body bytes yielded to the reader.
    pub bytes: u64,
    /// Active requests excluding queued work.
    pub active: u64,
    /// GETs whose response is still being served. Used for empirical load bands.
    pub active_gets: u64,
    /// Empirical draws by measured concurrency upper bound. Zero means size-only fallback.
    pub get_bands: BTreeMap<u64, u64>,
    /// Worst GET header deadline overshoot, including backing reads.
    pub max_get_late_us: u128,
    /// Body frames delivered, and those delivered later than the burst budget.
    pub frames: u64,
    /// Frame timer wakeups later than the burst budget, excluding delayed polling.
    pub late_frames: u64,
    /// Maximum simultaneous admitted requests.
    pub peak_inflight: u64,
    /// Total time queued for logical connections and shards.
    pub queue_us: u128,
    /// Total optional connection, jitter and cold penalties.
    pub extra_delay_us: u128,
    /// Number of distinct simulated slots opened.
    pub connections: u64,
}

#[derive(Debug)]
struct State {
    pacing: Pacing,
    router: Arc<Router>,
    page_size: usize,
    metrics: Mutex<Metrics>,
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(report) = self.pacing.config.on_finish {
            report(self.metrics.get_mut());
        }
    }
}

struct Request {
    state: Arc<State>,
    lease: Lease,
    start: Instant,
    load: u64,
}

impl Drop for Request {
    fn drop(&mut self) {
        let mut metrics = self.state.metrics.lock();
        metrics.active -= 1;
        if self.load > 0 {
            metrics.active_gets -= 1;
        }
    }
}

enum Operation {
    Get,
    Head,
    List,
}

impl State {
    async fn begin(self: &Arc<Self>, op: Operation, key: &str) -> Request {
        let operation = match op {
            Operation::Get => "GET",
            Operation::Head => "HEAD",
            Operation::List => "LIST",
        };
        let lease = self.router.acquire(key, operation).await;
        let mut m = self.metrics.lock();
        m.queue_us += lease.queued.as_micros();
        m.extra_delay_us += lease.delay.as_micros();
        m.connections = m.connections.max(lease.connection);
        match op {
            Operation::Get => {
                m.get += 1;
                m.active_gets += 1;
            }
            Operation::Head => m.head += 1,
            Operation::List => {}
        }
        // Admission count includes this GET. Steady-state profiles take
        // a second reading inside the header wait. Both exclude metadata.
        m.active += 1;
        m.peak_inflight = m.peak_inflight.max(m.active);
        Request {
            state: Arc::clone(self),
            start: Instant::now() + lease.delay,
            lease,
            load: if matches!(op, Operation::Get) {
                m.active_gets
            } else {
                0
            },
        }
    }

    async fn list_page(&self, key: &str, request: Request) {
        self.metrics.lock().list += 1;
        wait_until(request.start + self.pacing.metadata(key, true)).await;
    }
}

/// Read simulator over any object store. Writes are forwarded without delay.
/// Clones share one pool, link, sample sequence and counters.
#[derive(Clone, Debug)]
pub struct SimulatedStore<T> {
    inner: T,
    state: Arc<State>,
}

impl<T: ObjectStore> SimulatedStore<T> {
    /// Create a new, independent simulation.
    pub fn new(inner: T, config: Config) -> anyhow::Result<Self> {
        let page_size = config.network.list_page_size.map_or(1000, |v| v.get());
        let pacing = Pacing::new(config)?;
        let router = Arc::new(Router::new(&pacing.config, pacing.seed)?);
        Ok(Self {
            inner,
            state: Arc::new(State {
                pacing,
                router,
                page_size,
                metrics: Mutex::default(),
            }),
        })
    }

    /// Snapshot cumulative counts since creation.
    pub fn metrics(&self) -> Metrics {
        self.state.metrics.lock().clone()
    }

    fn pages(
        &self,
        source: BoxStream<'static, Result<ObjectMeta>>,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let key = prefix.map(ToString::to_string).unwrap_or_default();
        let state = Arc::clone(&self.state);
        try_stream! {
            let mut source = std::pin::pin!(source.peekable());
            loop {
                let request = state.begin(Operation::List, &key).await;
                let mut page = Vec::new();
                while page.len() < state.page_size {
                    let Some(item) = source.next().await else { break };
                    let failed = item.is_err();
                    page.push(item);
                    if failed { break; }
                }
                // A flat backing stream has no continuation token. Check for
                // EOF under the current lease so a final full page can end
                // even if a GET takes the last slot before the next poll.
                let last = page.len() < state.page_size
                    || page.last().is_some_and(Result::is_err)
                    || (source.size_hint().0 == 0 && source.as_mut().peek().await.is_none());
                state.list_page(&key, request).await;
                for item in page {
                    yield item?;
                }
                if last { break; }
            }
        }
        .boxed()
    }
}

impl<T: ObjectStore> fmt::Display for SimulatedStore<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SimulatedStore({})", self.inner)
    }
}

#[async_trait]
impl<T: ObjectStore> ObjectStore for SimulatedStore<T> {
    // Inherit get_ranges: the trait coalesces nearby ranges, then calls get_opts for each GET.
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if self.state.pacing.config.mode == Mode::Local {
            return self.inner.get_opts(location, options).await;
        }
        let key = location.as_ref();
        let head = options.head;
        let op = if head {
            Operation::Head
        } else {
            Operation::Get
        };
        let request = self.state.begin(op, key).await;
        let result = self.inner.get_opts(location, options).await;
        if head {
            wait_until(request.start + self.state.pacing.metadata(key, false)).await;
            return result;
        }
        let range = result.as_ref().map_or(0..0, |r| r.range.clone());
        // New steady-state profiles exclude the ramp-up wave. Let a burst
        // enter during the first millisecond of the sampled header delay.
        // Legacy profiles retain their original admission-time semantics.
        let window = self.state.pacing.load_window();
        let load = if window.is_zero() {
            request.load
        } else {
            wait_until(request.start + window).await;
            request.load.max(self.state.metrics.lock().active_gets)
        };
        let mut schedule = self
            .state
            .pacing
            .get(request.start, key, &range, load)
            .map_err(|err| object_store::Error::Generic {
                store: "s3-sim",
                source: err.into(),
            })?;
        // Count draws even if the consumer cancels during the header wait.
        if let Some(band) = schedule.load_band {
            *self.state.metrics.lock().get_bands.entry(band).or_default() += 1;
        }
        wait_until(schedule.header).await;
        {
            let mut metrics = self.state.metrics.lock();
            metrics.max_get_late_us = metrics
                .max_get_late_us
                .max(schedule.header.elapsed().as_micros());
        }
        let result = result?;
        let length = range.end - range.start;
        if length == 0 {
            return Ok(result);
        }
        let meta = result.meta.clone();
        let attributes = result.attributes.clone();
        let extensions = result.extensions.clone();
        let mut stream = result.into_stream();
        let body = try_stream! {
            let mut guard = Some(request);
            let mut offset = 0;
            let mut pending = BytesMut::new();
            while let Some(mut chunk) = stream.try_next().await? {
                while !chunk.is_empty() {
                    let needed = schedule.frame_size(offset, length);
                    if needed == 0 {
                        Err(object_store::Error::Generic {
                            store: "s3-sim", source: "Backing returned excess data".into()
                        })?;
                    }
                    let frame = if pending.is_empty() && chunk.len() >= needed {
                        chunk.split_to(needed)
                    } else {
                        let take = chunk.len().min(needed - pending.len());
                        pending.extend_from_slice(&chunk.split_to(take));
                        if pending.len() < needed {
                            break;
                        }
                        pending.split().freeze()
                    };
                    let end = offset + frame.len() as u64;
                    if let Some(req) = &guard {
                        let late = req.state.pacing.pace(
                            &mut schedule, req.lease.shard, offset, end, length,
                        ).await;
                        let mut metrics = req.state.metrics.lock();
                        metrics.bytes += end - offset;
                        metrics.frames += 1;
                        metrics.late_frames += u64::from(late);
                    }
                    offset = end;
                    if offset == length {
                        drop(guard.take());
                    }
                    yield frame;
                }
            }
            if offset != length {
                Err(object_store::Error::Generic {
                    store: "s3-sim", source: "Incomplete backing read".into()
                })?;
            }
        };
        Ok(GetResult {
            payload: GetResultPayload::Stream(body.boxed()),
            meta,
            range,
            attributes,
            extensions,
        })
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.pages(self.inner.list(prefix), prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.pages(self.inner.list_with_offset(prefix, offset), prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let key = prefix.map_or("", |p| p.as_ref());
        let request = self.state.begin(Operation::List, key).await;
        let result = self.inner.list_with_delimiter(prefix).await;
        self.state.list_page(key, request).await;
        let result = result?;
        for _ in
            1..(result.objects.len() + result.common_prefixes.len()).div_ceil(self.state.page_size)
        {
            let request = self.state.begin(Operation::List, key).await;
            self.state.list_page(key, request).await;
        }
        Ok(result)
    }

    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}
