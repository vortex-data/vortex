// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Benchmark-only segment cache that every file opened by the process shares.
//!
//! `VORTEX_BENCH_SEGMENT_CACHE_BYTES` sets its capacity and enables it.

use std::io::Write;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use async_trait::async_trait;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_layout::segments::FileSegmentCache;
use vortex_layout::segments::MokaSegmentCache;
use vortex_layout::segments::SegmentCache;
use vortex_layout::segments::SegmentEviction;
use vortex_layout::segments::SegmentId;

static CACHE: LazyLock<Option<MokaSegmentCache>> = LazyLock::new(|| {
    let bytes = std::env::var("VORTEX_BENCH_SEGMENT_CACHE_BYTES").ok()?;
    let bytes = bytes.parse::<u64>().ok().filter(|bytes| *bytes > 0)?;
    Some(MokaSegmentCache::new(bytes, SegmentEviction::Lru))
});
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

struct CountingCache(FileSegmentCache);

#[async_trait]
impl SegmentCache for CountingCache {
    async fn get(&self, id: SegmentId) -> VortexResult<Option<ByteBuffer>> {
        let buffer = self.0.get(id).await?;
        let counter = if buffer.is_some() { &HITS } else { &MISSES };
        counter.fetch_add(1, Ordering::Relaxed);
        Ok(buffer)
    }

    async fn put(&self, id: SegmentId, buffer: ByteBuffer) -> VortexResult<()> {
        self.0.put(id, buffer).await
    }
}

/// The shared cache's view of the file at `uri`, if the benchmark enabled the cache.
pub(crate) fn bench_segment_cache(uri: Option<&Arc<str>>) -> Option<Arc<dyn SegmentCache>> {
    let cache = CACHE.as_ref()?;
    Some(Arc::new(CountingCache(cache.for_file(Arc::clone(uri?)))))
}

/// The number of segment requests that missed the cache so far.
pub fn bench_segment_cache_misses() -> u64 {
    MISSES.load(Ordering::Relaxed)
}

/// Appends `label`, the hits, the misses and the misses after the first iteration to the file
/// named by `VORTEX_BENCH_SEGMENT_CACHE_STATS`.
pub fn write_bench_segment_cache_stats(label: &str, hot_misses: u64) -> std::io::Result<()> {
    let Ok(path) = std::env::var("VORTEX_BENCH_SEGMENT_CACHE_STATS") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(
        file,
        "{label}\t{}\t{}\t{hot_misses}",
        HITS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}
