// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod legacy;

use std::borrow::Borrow;
use std::hash::{BuildHasher, Hash};
use std::sync::Arc;

use futures::executor::block_on;
use hashbrown::{DefaultHashBuilder, HashMap, HashTable};
use moka::policy::EvictionPolicy as MokaPolicy;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxBuildHasher;
use vortex_buffer::{Alignment, ByteBuffer};
use vortex_utils::aliases::hash_map::Equivalent;
use vortex_utils::cache::{EvictionPolicy, ShardedWeightedCache};

use legacy::WeightedCache as LegacyWeightedCache;

/// Which cache backend to benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Impl {
    /// `moka 0.12.16` configured identically to `vortex-data/vortex` base commit `36207014d`.
    Moka,
    /// Single `parking_lot::Mutex<WeightedCache>` (intrusive LRU) from PR #13610 `5ef1313e7`.
    Mutex,
    /// `parking_lot::RwLock` with shared `read()` lookup (FIFO eviction, no promotion on hit).
    RwLock,
    /// 16-shard `parking_lot::RwLock` CLOCK cache (`ShardedWeightedCache`) from updated PR #13610.
    Sharded,
}

impl Impl {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Moka => "moka",
            Self::Mutex => "mutex",
            Self::RwLock => "rwlock",
            Self::Sharded => "sharded",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "moka" => Some(Self::Moka),
            "mutex" => Some(Self::Mutex),
            "rwlock" => Some(Self::RwLock),
            "sharded" => Some(Self::Sharded),
            _ => None,
        }
    }
}

/// Deterministic SplitMix64 PRNG for workload generation.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 53 bits of uniform precision in [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Pre-generated Zipfian trace (s = 1.0) in `0..universe`.
pub fn make_zipf_trace(universe: usize, len: usize, seed: u64) -> Vec<usize> {
    let mut cdf = Vec::with_capacity(universe);
    let mut sum = 0.0f64;
    for rank in 1..=universe {
        sum += 1.0 / (rank as f64);
        cdf.push(sum);
    }
    let inv_sum = 1.0 / sum;
    for v in &mut cdf {
        *v *= inv_sum;
    }

    let mut rng = SplitMix64::new(seed);
    let mut trace = Vec::with_capacity(len);
    for _ in 0..len {
        let u = rng.next_f64();
        let idx = cdf.partition_point(|&p| p < u).min(universe - 1);
        trace.push(idx);
    }
    trace
}

// ---------------------------------------------------------------------------
// RwLock-friendly byte-weighted FIFO cache (same storage layout as WeightedCache,
// without per-hit LRU/TinyLFU mutation so `get` can take `RwLock::read()`).
// ---------------------------------------------------------------------------

struct FifoEntry<K, V> {
    key: K,
    value: V,
    weight: u64,
    hash: u64,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct WeightedFifoCache<K, V> {
    hasher: DefaultHashBuilder,
    table: HashTable<usize>,
    entries: Vec<Option<FifoEntry<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    weighted_size: u64,
    max_capacity: u64,
}

impl<K, V> WeightedFifoCache<K, V> {
    pub fn new(max_capacity: u64) -> Self {
        Self {
            hasher: DefaultHashBuilder::default(),
            table: HashTable::new(),
            entries: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            weighted_size: 0,
            max_capacity,
        }
    }

    fn detach(&mut self, idx: usize) {
        let Some(entry) = self.entries.get_mut(idx).and_then(Option::as_mut) else {
            return;
        };
        let prev = entry.prev.take();
        let next = entry.next.take();
        if let Some(p) = prev {
            if let Some(pe) = self.entries.get_mut(p).and_then(Option::as_mut) {
                pe.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(ne) = self.entries.get_mut(n).and_then(Option::as_mut) {
                ne.prev = prev;
            }
        } else {
            self.tail = prev;
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        if let Some(entry) = self.entries.get_mut(idx).and_then(Option::as_mut) {
            entry.prev = None;
            entry.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(he) = self.entries.get_mut(h).and_then(Option::as_mut) {
                he.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn remove_slot(&mut self, idx: usize) -> Option<FifoEntry<K, V>> {
        self.detach(idx);
        let entry = self.entries.get_mut(idx).and_then(Option::take)?;
        self.weighted_size = self.weighted_size.saturating_sub(entry.weight);
        self.free.push(idx);
        Some(entry)
    }

    fn evict_until_within(&mut self, incoming_weight: u64, displaced: &mut Vec<V>) {
        while self.weighted_size.saturating_add(incoming_weight) > self.max_capacity {
            let Some(tail_idx) = self.tail else { break };
            let Some(entry) = self.remove_slot(tail_idx) else {
                break;
            };
            if let Ok(occ) = self.table.find_entry(entry.hash, |&slot| slot == tail_idx) {
                let _ = occ.remove();
            }
            displaced.push(entry.value);
        }
    }
}

impl<K: Eq + Hash, V> WeightedFifoCache<K, V> {
    fn find_slot<Q>(&self, hash: u64, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.table
            .find(hash, |&idx| {
                self.entries
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.key.borrow() == key)
            })
            .copied()
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hasher.hash_one(key);
        let idx = self.find_slot(hash, key)?;
        self.entries
            .get(idx)
            .and_then(Option::as_ref)
            .map(|e| &e.value)
    }

    pub fn insert(&mut self, key: K, value: V, weight: u64) -> Vec<V> {
        let hash = self.hasher.hash_one(&key);
        let existing_idx = self.find_slot(hash, &key);
        let mut displaced = Vec::new();
        if self.max_capacity == 0 || weight > self.max_capacity {
            if let Some(old_idx) = existing_idx {
                if let Ok(occ) = self.table.find_entry(hash, |&slot| slot == old_idx) {
                    let _ = occ.remove();
                }
                if let Some(old) = self.remove_slot(old_idx) {
                    displaced.push(old.value);
                }
            }
            displaced.push(value);
            return displaced;
        }
        if let Some(idx) = existing_idx {
            if let Some(entry) = self.entries.get_mut(idx).and_then(Option::as_mut) {
                let old_value = std::mem::replace(&mut entry.value, value);
                self.weighted_size = self
                    .weighted_size
                    .saturating_sub(entry.weight)
                    .saturating_add(weight);
                entry.weight = weight;
                displaced.push(old_value);
            }
            self.evict_until_within(0, &mut displaced);
            return displaced;
        }
        self.evict_until_within(weight, &mut displaced);
        let slot = if let Some(free_idx) = self.free.pop() {
            free_idx
        } else {
            self.entries.push(None);
            self.entries.len() - 1
        };
        if let Some(cell) = self.entries.get_mut(slot) {
            *cell = Some(FifoEntry {
                key,
                value,
                weight,
                hash,
                prev: None,
                next: None,
            });
        }
        let entries = &self.entries;
        self.table.insert_unique(hash, slot, |&idx| {
            entries
                .get(idx)
                .and_then(Option::as_ref)
                .map_or(0, |e| e.hash)
        });
        self.push_front(slot);
        self.weighted_size = self.weighted_size.saturating_add(weight);
        displaced
    }
}

// ---------------------------------------------------------------------------
// FooterCache model matching `vortex-file/src/multi/{session,cache}.rs`.
// ---------------------------------------------------------------------------

const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;
pub const FOOTER_BYTES: usize = 10 * 1024;

/// Mirrors `vortex_file::footer::Footer`'s 6 `Arc`-backed fields and cached byte size so `Clone`
/// performs the same number of atomic refcount updates without compiling `vortex-file`.
#[derive(Clone)]
pub struct FooterStub {
    _root_layout: Arc<u64>,
    _segments: Arc<[u8]>,
    _statistics: Option<Arc<[u8]>>,
    _metadata: Arc<[u8]>,
    _segments_with_metadata: Arc<[u8]>,
    _array_read_ctx: Arc<u64>,
    _segments_end: Option<u64>,
    approx_byte_size: Option<usize>,
}

impl FooterStub {
    pub fn new(id: u64, approx_bytes: usize) -> Self {
        Self {
            _root_layout: Arc::new(id),
            _segments: Arc::from([0u8; 32]),
            _statistics: Some(Arc::from([1u8; 16])),
            _metadata: Arc::from([]),
            _segments_with_metadata: Arc::from([0u8; 32]),
            _array_read_ctx: Arc::new(id),
            _segments_end: Some(1_048_576),
            approx_byte_size: Some(approx_bytes),
        }
    }
}

#[derive(Clone)]
pub struct CachedFile {
    pub footer: FooterStub,
    pub metadata: Option<Arc<HashMap<String, ByteBuffer>>>,
}

impl CachedFile {
    pub fn new(id: u64, with_metadata: bool) -> Self {
        let metadata = with_metadata.then(|| {
            let mut map = HashMap::new();
            map.insert(
                "org.apache.spark.sql.parquet.row.metadata".to_owned(),
                ByteBuffer::copy_from(vec![b'm'; 128]),
            );
            Arc::new(map)
        });
        Self {
            footer: FooterStub::new(id, FOOTER_BYTES),
            metadata,
        }
    }

    #[inline]
    fn metadata_byte_size(&self) -> usize {
        self.metadata
            .as_deref()
            .map_or(0, |m| m.iter().map(|(k, v)| k.len() + v.len()).sum())
    }

    #[inline]
    fn approx_byte_size(&self) -> usize {
        self.footer
            .approx_byte_size
            .unwrap_or(FOOTER_BYTES)
            .saturating_add(self.metadata_byte_size())
    }

    #[inline]
    fn moka_weight_kib(&self) -> u32 {
        let footer_bytes = self.footer.approx_byte_size.unwrap_or(FOOTER_BYTES);
        let metadata_bytes = self.metadata_byte_size();
        u32::try_from((footer_bytes + metadata_bytes) / 1024).unwrap_or(u32::MAX)
    }
}

#[derive(Clone)]
pub enum FooterCacheBench {
    /// Exact configuration of `MultiFileSession` at `36207014d`:
    /// `moka::sync::Cache`, default TinyLFU policy, default `RandomState` hasher, KiB weigher,
    /// `and_upsert_with` on put.
    Moka(moka::sync::Cache<String, CachedFile>),
    /// Exact configuration of `InMemoryFooterCache` at `5ef1313e7`:
    /// `parking_lot::Mutex<WeightedCache>`, LRU policy, byte weigher, drop displaced outside lock.
    Mutex(Arc<Mutex<LegacyWeightedCache<String, CachedFile>>>),
    /// Shared-read `parking_lot::RwLock<WeightedFifoCache>` variant (FIFO eviction, no promotion).
    RwLock(Arc<RwLock<WeightedFifoCache<String, CachedFile>>>),
    /// Updated `InMemoryFooterCache`: 16-shard `ShardedWeightedCache` (CLOCK, zero-alloc update).
    Sharded(Arc<ShardedWeightedCache<String, CachedFile>>),
}

impl FooterCacheBench {
    pub fn new(imp: Impl, max_capacity_bytes: u64) -> Self {
        match imp {
            Impl::Moka => Self::Moka(
                moka::sync::Cache::builder()
                    .max_capacity(max_capacity_bytes / 1024)
                    .weigher(|_k, file: &CachedFile| file.moka_weight_kib())
                    .build(),
            ),
            Impl::Mutex => Self::Mutex(Arc::new(Mutex::new(LegacyWeightedCache::new(
                max_capacity_bytes,
                EvictionPolicy::Lru,
            )))),
            Impl::RwLock => Self::RwLock(Arc::new(RwLock::new(WeightedFifoCache::new(
                max_capacity_bytes,
            )))),
            Impl::Sharded => Self::Sharded(Arc::new(ShardedWeightedCache::new(
                max_capacity_bytes,
                EvictionPolicy::Lru,
            ))),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<CachedFile> {
        match self {
            Self::Moka(c) => c.get(key),
            Self::Mutex(c) => c.lock().get(key).cloned(),
            Self::RwLock(c) => c.read().get(key).cloned(),
            Self::Sharded(c) => c.get_cloned(key),
        }
    }

    #[inline]
    pub fn put(&self, key: &str, mut file: CachedFile) {
        if file.metadata_byte_size() > MAX_CACHED_METADATA_BYTES {
            file.metadata = None;
        }
        match self {
            Self::Moka(c) => {
                c.entry(key.to_string())
                    .and_upsert_with(|existing| match existing {
                        Some(existing) if file.metadata.is_none() => CachedFile {
                            footer: file.footer,
                            metadata: existing.into_value().metadata,
                        },
                        _ => file,
                    });
            }
            Self::Mutex(c) => {
                let displaced = {
                    let mut cache = c.lock();
                    if file.metadata.is_none()
                        && let Some(existing) = cache.get(key)
                        && existing.metadata.is_some()
                    {
                        file.metadata = existing.metadata.clone();
                    }
                    let weight = file.approx_byte_size() as u64;
                    cache.insert(key.to_owned(), file, weight)
                };
                drop(displaced);
            }
            Self::RwLock(c) => {
                let displaced = {
                    let mut cache = c.write();
                    if file.metadata.is_none()
                        && let Some(existing) = cache.get(key)
                        && existing.metadata.is_some()
                    {
                        file.metadata = existing.metadata.clone();
                    }
                    let weight = file.approx_byte_size() as u64;
                    cache.insert(key.to_owned(), file, weight)
                };
                drop(displaced);
            }
            Self::Sharded(c) => {
                c.upsert_with(
                    key,
                    || key.to_owned(),
                    |existing| {
                        if file.metadata.is_none()
                            && let Some(existing) = existing
                            && let Some(metadata) = &existing.metadata
                        {
                            file.metadata = Some(Arc::clone(metadata));
                        }
                        let weight = file.approx_byte_size() as u64;
                        (file, weight)
                    },
                );
            }
        }
    }

    pub fn run_pending_tasks(&self) {
        if let Self::Moka(c) = self {
            c.run_pending_tasks();
        }
    }
}

// ---------------------------------------------------------------------------
// SegmentCache model matching `vortex-layout/src/segments/cache.rs`.
// ---------------------------------------------------------------------------

pub const SEGMENT_BYTES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegmentSourceId(pub Arc<str>);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SegmentId(pub u32);

#[derive(Hash)]
struct SegmentKeyRef<'a>(&'a str, SegmentId);

impl Equivalent<(SegmentSourceId, SegmentId)> for SegmentKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &(SegmentSourceId, SegmentId)) -> bool {
        self.1 == key.1 && self.0 == key.0.0.as_ref()
    }
}

#[derive(Clone)]
pub enum SegmentCacheBench {
    /// Exact configuration of `MokaSegmentCache` at `36207014d`:
    /// `moka::future::Cache` with `FxBuildHasher`, `backing_capacity()` weigher.
    Moka(moka::future::Cache<(SegmentSourceId, SegmentId), ByteBuffer, FxBuildHasher>),
    /// Exact configuration of `InMemorySegmentCache` at `5ef1313e7`:
    /// `parking_lot::Mutex<WeightedCache>` with frozen `5ef1313e7` `WeightedCache`.
    Mutex(Arc<Mutex<LegacyWeightedCache<(SegmentSourceId, SegmentId), ByteBuffer>>>),
    /// Shared-read `parking_lot::RwLock<WeightedFifoCache>` variant (FIFO eviction, no promotion).
    RwLock(Arc<RwLock<WeightedFifoCache<(SegmentSourceId, SegmentId), ByteBuffer>>>),
    /// Updated `InMemorySegmentCache`: 16-shard `ShardedWeightedCache` + zero-clone `SegmentKeyRef`.
    Sharded(Arc<ShardedWeightedCache<(SegmentSourceId, SegmentId), ByteBuffer>>),
}

impl SegmentCacheBench {
    pub fn new(imp: Impl, max_capacity_bytes: u64, policy: EvictionPolicy) -> Self {
        match imp {
            Impl::Moka => {
                let moka_policy = match policy {
                    EvictionPolicy::Lru => MokaPolicy::lru(),
                    EvictionPolicy::TinyLfu => MokaPolicy::tiny_lfu(),
                };
                Self::Moka(
                    moka::future::Cache::builder()
                        .name("vortex-segment-cache")
                        .max_capacity(max_capacity_bytes)
                        .weigher(|_, buf: &ByteBuffer| {
                            u32::try_from(buf.backing_capacity().min(u32::MAX as usize))
                                .expect("must fit")
                        })
                        .eviction_policy(moka_policy)
                        .build_with_hasher(FxBuildHasher),
                )
            }
            Impl::Mutex => Self::Mutex(Arc::new(Mutex::new(LegacyWeightedCache::new(
                max_capacity_bytes,
                policy,
            )))),
            Impl::RwLock => Self::RwLock(Arc::new(RwLock::new(WeightedFifoCache::new(
                max_capacity_bytes,
            )))),
            Impl::Sharded => Self::Sharded(Arc::new(ShardedWeightedCache::new(
                max_capacity_bytes,
                policy,
            ))),
        }
    }

    #[inline]
    pub fn get(&self, source_id: &SegmentSourceId, id: SegmentId) -> Option<ByteBuffer> {
        match self {
            Self::Moka(c) => block_on(c.get(&(source_id.clone(), id))),
            Self::Mutex(c) => c.lock().get(&(source_id.clone(), id)).cloned(),
            Self::RwLock(c) => c.read().get(&(source_id.clone(), id)).cloned(),
            Self::Sharded(c) => c.get_cloned(&SegmentKeyRef(source_id.0.as_ref(), id)),
        }
    }

    #[inline]
    pub fn put(&self, source_id: &SegmentSourceId, id: SegmentId, buffer: ByteBuffer) {
        let buffer = detach_if_oversized(buffer);
        match self {
            Self::Moka(c) => block_on(c.insert((source_id.clone(), id), buffer)),
            Self::Mutex(c) => {
                let weight = buffer.backing_capacity() as u64;
                let displaced = c.lock().insert((source_id.clone(), id), buffer, weight);
                drop(displaced);
            }
            Self::RwLock(c) => {
                let weight = buffer.backing_capacity() as u64;
                let displaced = c.write().insert((source_id.clone(), id), buffer, weight);
                drop(displaced);
            }
            Self::Sharded(c) => {
                let weight = buffer.backing_capacity() as u64;
                let key = SegmentKeyRef(source_id.0.as_ref(), id);
                c.upsert_with(&key, || (source_id.clone(), id), |_| (buffer, weight));
            }
        }
    }

    pub fn run_pending_tasks(&self) {
        if let Self::Moka(c) = self {
            block_on(c.run_pending_tasks());
        }
    }

    pub fn weighted_size(&self) -> u64 {
        match self {
            Self::Moka(c) => c.weighted_size(),
            Self::Mutex(c) => c.lock().weighted_size(),
            Self::RwLock(c) => c.read().weighted_size,
            Self::Sharded(c) => c.weighted_size(),
        }
    }
}

const MAX_BACKING_SLACK_DIVISOR: usize = 4;

#[inline]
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

// ---------------------------------------------------------------------------
// Fixture builders.
// ---------------------------------------------------------------------------

pub fn make_footer_keys(count: usize, prefix: &str) -> Vec<String> {
    (0..count)
        .map(|i| format!("s3://my-bucket/warehouse/{prefix}/dt=2026-12-21/part-{i:06}.vortex"))
        .collect()
}

pub fn make_footer_values(count: usize, with_metadata: bool) -> Vec<CachedFile> {
    (0..count)
        .map(|i| CachedFile::new(i as u64, with_metadata))
        .collect()
}

pub fn make_segment_keys(
    num_files: usize,
    segs_per_file: usize,
) -> Vec<(SegmentSourceId, SegmentId)> {
    let files: Vec<SegmentSourceId> = (0..num_files)
        .map(|f| {
            SegmentSourceId(Arc::from(format!(
                "s3://my-bucket/warehouse/file-{f:04}.vortex"
            )))
        })
        .collect();
    let mut keys = Vec::with_capacity(num_files * segs_per_file);
    for s in 0..segs_per_file {
        for f in &files {
            keys.push((f.clone(), SegmentId(s as u32)));
        }
    }
    keys
}

pub fn make_segment_buffers(count: usize) -> Vec<ByteBuffer> {
    (0..count)
        .map(|i| {
            ByteBuffer::copy_from_aligned(vec![(i & 0xff) as u8; SEGMENT_BYTES], Alignment::new(64))
        })
        .collect()
}
