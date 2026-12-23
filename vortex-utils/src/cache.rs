// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded, byte-weighted in-memory caches supporting CLOCK (approximate LRU) and TinyLFU eviction.

use std::array;
use std::fmt;
use std::hash::BuildHasher;
use std::hash::Hash;
use std::mem;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use parking_lot::RwLock;

use crate::aliases::hash_map::DefaultHashBuilder;
use crate::aliases::hash_map::Equivalent;
use crate::aliases::hash_map::HashTable;

const SKETCH_ROWS: usize = 4;
const STANDALONE_SKETCH_WIDTH: usize = 1024;
const SHARD_SKETCH_WIDTH: usize = 256;
const SKETCH_MAX_COUNT: u8 = 15;
const SKETCH_RESET_MULTIPLIER: usize = 3;
const SKETCH_MIN_RESET_ENTRIES: usize = 16;
const READ_SAMPLE_SHIFT: usize = 4;
const SHARD_COUNT: usize = 16;

/// Eviction policy for [`WeightedCache`] and [`ShardedWeightedCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Admit every new entry and approximate LRU with a CLOCK (second-chance) sweep.
    ///
    /// Using an atomic reference bit lets concurrent lookups take a shared read lock instead of
    /// mutating an intrusive linked list.
    #[default]
    Lru,
    /// Admit a new entry on eviction only when its estimated access frequency exceeds that of the
    /// entries it would displace, protecting a hot working set against oversized sequential scans.
    TinyLfu,
}

/// Values displaced by a single cache insert, replacement, eviction, or rejection.
///
/// Stores zero or one value inline so the common single-eviction path performs no heap allocation
/// while still letting callers drop values outside any lock.
#[derive(Debug, Default, PartialEq, Eq)]
pub enum Displaced<V> {
    /// No value was displaced.
    #[default]
    None,
    /// One value was displaced.
    One(V),
    /// Two or more values were displaced.
    Many(Vec<V>),
}

impl<V> Displaced<V> {
    /// Returns `true` if no values were displaced.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Append a displaced value without allocating for the first item.
    pub fn push(&mut self, value: V) {
        match mem::replace(self, Self::None) {
            Self::None => *self = Self::One(value),
            Self::One(first) => *self = Self::Many(vec![first, value]),
            Self::Many(mut values) => {
                values.push(value);
                *self = Self::Many(values);
            }
        }
    }

    /// Convert the displaced values into a `Vec` (primarily for assertions and inspection).
    pub fn into_vec(self) -> Vec<V> {
        match self {
            Self::None => Vec::new(),
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

/// Atomic 4-bit Count-Min Sketch used for TinyLFU admission filtering.
///
/// Concurrent reads update counters with relaxed loads/stores (avoiding read-modify-write
/// contention and keeping [`WeightedCache::get`] `&self`), while halving runs only under `&mut`.
struct CountMinSketch {
    counters: Box<[AtomicU8]>,
    width: usize,
    mask: u16,
    increments: AtomicUsize,
}

impl CountMinSketch {
    fn new(width: usize) -> Self {
        debug_assert!(width.is_power_of_two() && width <= usize::from(u16::MAX) + 1);
        let mask = u16::try_from(width.saturating_sub(1)).unwrap_or(u16::MAX);
        let counters = (0..SKETCH_ROWS.saturating_mul(width))
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            counters,
            width,
            mask,
            increments: AtomicUsize::new(0),
        }
    }

    fn clear(&mut self) {
        for slot in &mut self.counters {
            *slot.get_mut() = 0;
        }
        *self.increments.get_mut() = 0;
    }

    fn record_shared(&self, hash: u64) {
        for (row, col) in row_indices(hash, self.mask).into_iter().enumerate() {
            if let Some(slot) = self.counters.get(row * self.width + col) {
                let current = slot.load(Ordering::Relaxed);
                if current < SKETCH_MAX_COUNT {
                    slot.store(current + 1, Ordering::Relaxed);
                }
            }
        }
        // Sample increment accounting so concurrent reads do not bounce one shared counter line.
        if (hash & ((1u64 << READ_SAMPLE_SHIFT) - 1)) == 0 {
            self.increments
                .fetch_add(1 << READ_SAMPLE_SHIFT, Ordering::Relaxed);
        }
    }

    fn record_mut(&mut self, hash: u64, reset_threshold: usize) {
        for (row, col) in row_indices(hash, self.mask).into_iter().enumerate() {
            if let Some(slot) = self.counters.get_mut(row * self.width + col) {
                let current = *slot.get_mut();
                if current < SKETCH_MAX_COUNT {
                    *slot.get_mut() = current + 1;
                }
            }
        }
        let increments = self.increments.get_mut();
        *increments = increments.saturating_add(1);
        if *increments >= reset_threshold {
            for slot in &mut self.counters {
                *slot.get_mut() >>= 1;
            }
            *increments >>= 1;
        }
    }

    fn estimate(&self, hash: u64) -> u8 {
        let mut min_count = SKETCH_MAX_COUNT;
        for (row, col) in row_indices(hash, self.mask).into_iter().enumerate() {
            if let Some(slot) = self.counters.get(row * self.width + col) {
                min_count = min_count.min(slot.load(Ordering::Relaxed));
            }
        }
        min_count
    }
}

/// Mix a 64-bit hash with SplitMix64 finalizer and extract four column indices masked to `mask`.
fn row_indices(hash: u64, mask: u16) -> [usize; SKETCH_ROWS] {
    let mut mixed = hash.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^= mixed >> 31;

    let bytes = mixed.to_le_bytes();
    [
        usize::from(u16::from_le_bytes([bytes[0], bytes[1]]) & mask),
        usize::from(u16::from_le_bytes([bytes[2], bytes[3]]) & mask),
        usize::from(u16::from_le_bytes([bytes[4], bytes[5]]) & mask),
        usize::from(u16::from_le_bytes([bytes[6], bytes[7]]) & mask),
    ]
}

struct Entry<K, V> {
    key: K,
    value: V,
    weight: u64,
    hash: u64,
    referenced: AtomicBool,
}

/// A byte-weighted cache bounded by total entry weight, using a dense CLOCK array and hash table.
///
/// [`Self::get`] takes `&self` so callers can wrap this type in an `RwLock` (or use
/// [`ShardedWeightedCache`] for striped concurrency). [`Self::insert`], [`Self::upsert_with`], and
/// [`Self::clear`] return displaced values so callers can drop them after releasing any lock.
pub struct WeightedCache<K, V> {
    hasher: DefaultHashBuilder,
    table: HashTable<usize>,
    entries: Vec<Entry<K, V>>,
    hand: usize,
    weighted_size: u64,
    max_capacity: u64,
    policy: EvictionPolicy,
    sketch_width: usize,
    sketch: Option<CountMinSketch>,
}

impl<K, V> fmt::Debug for WeightedCache<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedCache")
            .field("len", &self.entries.len())
            .field("weighted_size", &self.weighted_size)
            .field("max_capacity", &self.max_capacity)
            .finish()
    }
}

impl<K, V> WeightedCache<K, V> {
    /// Construct an empty cache capped at `max_capacity` weight units.
    ///
    /// No heap memory (including the TinyLFU sketch) is allocated until the first insert.
    pub fn new(max_capacity: u64, policy: EvictionPolicy) -> Self {
        Self::with_sketch_width(max_capacity, policy, STANDALONE_SKETCH_WIDTH)
    }

    fn with_sketch_width(max_capacity: u64, policy: EvictionPolicy, sketch_width: usize) -> Self {
        Self {
            hasher: DefaultHashBuilder::default(),
            table: HashTable::new(),
            entries: Vec::new(),
            hand: 0,
            weighted_size: 0,
            max_capacity,
            policy,
            sketch_width,
            sketch: None,
        }
    }

    /// Total weight of all entries currently in the cache.
    pub fn weighted_size(&self) -> u64 {
        self.weighted_size
    }

    /// Number of entries currently in the cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all entries from the cache and return their values so callers can drop them outside
    /// any lock.
    pub fn clear(&mut self) -> Vec<V> {
        self.table.clear();
        let drained = self.entries.drain(..).map(|entry| entry.value).collect();
        self.hand = 0;
        self.weighted_size = 0;
        if let Some(sketch) = &mut self.sketch {
            sketch.clear();
        }
        drained
    }

    fn reset_threshold(&self) -> usize {
        self.entries
            .len()
            .max(SKETCH_MIN_RESET_ENTRIES)
            .saturating_mul(SKETCH_RESET_MULTIPLIER)
    }

    fn record_write_sketch(&mut self, hash: u64) {
        if self.policy != EvictionPolicy::TinyLfu || self.max_capacity == 0 {
            return;
        }
        let threshold = self.reset_threshold();
        let width = self.sketch_width;
        let sketch = self
            .sketch
            .get_or_insert_with(|| CountMinSketch::new(width));
        sketch.record_mut(hash, threshold);
    }

    fn remove_at(&mut self, idx: usize) -> Option<Entry<K, V>> {
        if idx >= self.entries.len() {
            return None;
        }
        let entry = self.entries.swap_remove(idx);
        let moved_from = self.entries.len();
        if let Ok(occupied) = self.table.find_entry(entry.hash, |&slot| slot == idx) {
            let _ = occupied.remove();
        }
        if let Some(moved) = self.entries.get(idx)
            && let Some(slot) = self
                .table
                .find_mut(moved.hash, |&candidate| candidate == moved_from)
        {
            *slot = idx;
        }
        if self.entries.is_empty() || self.hand > moved_from {
            self.hand = 0;
        } else if self.hand == moved_from {
            self.hand = idx;
        }
        self.weighted_size = self.weighted_size.saturating_sub(entry.weight);
        Some(entry)
    }

    /// Evict a single entry chosen by the CLOCK hand.
    fn evict_one(&mut self) -> Option<Entry<K, V>> {
        while !self.entries.is_empty() {
            let len = self.entries.len();
            if self.hand >= len {
                self.hand = 0;
            }
            let idx = self.hand;
            self.hand = if idx + 1 == len { 0 } else { idx + 1 };
            let Some(entry) = self.entries.get_mut(idx) else {
                break;
            };
            if *entry.referenced.get_mut() {
                *entry.referenced.get_mut() = false;
            } else {
                return self.remove_at(idx);
            }
        }
        None
    }

    fn should_admit_tinylfu(&self, candidate_hash: u64, needed_free: u64) -> bool {
        let Some(sketch) = &self.sketch else {
            return true;
        };
        let len = self.entries.len();
        if len == 0 {
            return true;
        }
        let candidate_freq = sketch.estimate(candidate_hash);
        let mut freed = 0u64;
        let mut max_victim_freq = 0u8;
        // Inspect unreferenced entries first to mirror CLOCK eviction order without mutating bits.
        for want_referenced in [false, true] {
            for offset in 0..len {
                if freed >= needed_free {
                    return candidate_freq > max_victim_freq;
                }
                if let Some(entry) = self.entries.get((self.hand + offset) % len)
                    && entry.referenced.load(Ordering::Relaxed) == want_referenced
                {
                    max_victim_freq = max_victim_freq.max(sketch.estimate(entry.hash));
                    freed = freed.saturating_add(entry.weight);
                }
            }
        }
        candidate_freq > max_victim_freq
    }

    fn evict_until_within(&mut self, incoming_weight: u64, displaced: &mut Displaced<V>) {
        while self.weighted_size.saturating_add(incoming_weight) > self.max_capacity {
            let Some(entry) = self.evict_one() else {
                break;
            };
            displaced.push(entry.value);
        }
    }

    fn push_new_entry(&mut self, hash: u64, key: K, value: V, weight: u64) {
        let slot = self.entries.len();
        self.entries.push(Entry {
            key,
            value,
            weight,
            hash,
            referenced: AtomicBool::new(false),
        });
        let entries = &self.entries;
        self.table.insert_unique(hash, slot, |&idx| {
            entries.get(idx).map_or(0, |entry| entry.hash)
        });
        self.weighted_size = self.weighted_size.saturating_add(weight);
    }

    fn replace_existing(
        &mut self,
        idx: usize,
        value: V,
        weight: u64,
        displaced: &mut Displaced<V>,
    ) {
        if let Some(entry) = self.entries.get_mut(idx) {
            let old_value = mem::replace(&mut entry.value, value);
            self.weighted_size = self
                .weighted_size
                .saturating_sub(entry.weight)
                .saturating_add(weight);
            entry.weight = weight;
            *entry.referenced.get_mut() = true;
            displaced.push(old_value);
        }
    }
}

impl<K: Eq + Hash, V> WeightedCache<K, V> {
    fn find_slot<Q>(&self, hash: u64, key: &Q) -> Option<usize>
    where
        Q: Equivalent<K> + ?Sized,
    {
        self.table
            .find(hash, |&idx| {
                self.entries
                    .get(idx)
                    .is_some_and(|entry| key.equivalent(&entry.key))
            })
            .copied()
    }

    #[inline]
    fn get_with_hash<Q>(&self, hash: u64, key: &Q) -> Option<&V>
    where
        Q: Equivalent<K> + ?Sized,
    {
        let idx = self.find_slot(hash, key)?;
        let entry = self.entries.get(idx)?;
        // Check before writing so repeated hits leave the cache line in shared state.
        if !entry.referenced.load(Ordering::Relaxed) {
            entry.referenced.store(true, Ordering::Relaxed);
        }
        if let Some(sketch) = &self.sketch {
            sketch.record_shared(hash);
        }
        Some(&entry.value)
    }

    /// Look up `key`, marking it referenced on hit.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let hash = self.hasher.hash_one(key);
        self.get_with_hash(hash, key)
    }

    /// Insert `key` and `value` with the given `weight`.
    ///
    /// Returns any values displaced by eviction or replacement, or the rejected `value` itself if
    /// it exceeds `max_capacity` or fails TinyLFU admission.
    pub fn insert(&mut self, key: K, value: V, weight: u64) -> Displaced<V> {
        let hash = self.hasher.hash_one(&key);
        let existing_idx = self.find_slot(hash, &key);
        self.apply_upsert(hash, existing_idx, || key, value, weight)
    }

    /// Insert or update an entry matching `key` without constructing an owned key on update.
    pub fn upsert_with<Q, FK, FV>(&mut self, key: &Q, make_key: FK, make_value: FV) -> Displaced<V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
        FK: FnOnce() -> K,
        FV: FnOnce(Option<&V>) -> (V, u64),
    {
        let hash = self.hasher.hash_one(key);
        let existing_idx = self.find_slot(hash, key);
        let existing_val = existing_idx.and_then(|idx| self.entries.get(idx).map(|e| &e.value));
        let (value, weight) = make_value(existing_val);
        self.apply_upsert(hash, existing_idx, make_key, value, weight)
    }

    fn apply_upsert<FK>(
        &mut self,
        hash: u64,
        existing_idx: Option<usize>,
        make_key: FK,
        value: V,
        weight: u64,
    ) -> Displaced<V>
    where
        FK: FnOnce() -> K,
    {
        self.record_write_sketch(hash);
        let mut displaced = Displaced::None;

        if self.max_capacity == 0 || weight > self.max_capacity {
            if let Some(old_idx) = existing_idx
                && let Some(old_entry) = self.remove_at(old_idx)
            {
                displaced.push(old_entry.value);
            }
            displaced.push(value);
            return displaced;
        }

        if let Some(idx) = existing_idx {
            self.replace_existing(idx, value, weight, &mut displaced);
            self.evict_until_within(0, &mut displaced);
            return displaced;
        }

        let needed = self
            .weighted_size
            .saturating_add(weight)
            .saturating_sub(self.max_capacity);
        if needed > 0 {
            if !self.should_admit_tinylfu(hash, needed) {
                displaced.push(value);
                return displaced;
            }
            self.evict_until_within(weight, &mut displaced);
        }

        self.push_new_entry(hash, make_key(), value, weight);
        displaced
    }
}

#[repr(align(128))]
struct PaddedShard<T>(T);

/// A concurrent, byte-weighted cache striped across 16 cache-line-padded `RwLock` shards.
///
/// Capacity is enforced globally via `total_weight` so a single entry larger than
/// `max_capacity / 16` still fits; eviction runs inside the target shard first and spills to other
/// shards one lock at a time only when needed.
pub struct ShardedWeightedCache<K, V> {
    hasher: DefaultHashBuilder,
    shards: [PaddedShard<RwLock<WeightedCache<K, V>>>; SHARD_COUNT],
    total_weight: AtomicU64,
    max_capacity: u64,
}

impl<K, V> fmt::Debug for ShardedWeightedCache<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardedWeightedCache")
            .field("len", &self.len())
            .field("weighted_size", &self.weighted_size())
            .field("max_capacity", &self.max_capacity)
            .finish()
    }
}

impl<K, V> ShardedWeightedCache<K, V> {
    /// Construct an empty sharded cache capped at `max_capacity` total weight units.
    pub fn new(max_capacity: u64, policy: EvictionPolicy) -> Self {
        Self {
            hasher: DefaultHashBuilder::default(),
            shards: array::from_fn(|_| {
                PaddedShard(RwLock::new(WeightedCache::with_sketch_width(
                    u64::MAX,
                    policy,
                    SHARD_SKETCH_WIDTH,
                )))
            }),
            total_weight: AtomicU64::new(0),
            max_capacity,
        }
    }

    /// Approximate total weight of all entries currently in the cache.
    pub fn weighted_size(&self) -> u64 {
        self.total_weight.load(Ordering::Relaxed)
    }

    /// Total number of entries across all shards.
    pub fn len(&self) -> usize {
        self.shards.iter().map(|shard| shard.0.read().len()).sum()
    }

    /// Returns `true` if all shards are empty.
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|shard| shard.0.read().is_empty())
    }

    /// Remove all entries across all shards, dropping values after releasing every lock.
    pub fn clear(&self) {
        let mut drained = Vec::new();
        for padded in &self.shards {
            let mut shard = padded.0.write();
            let before = shard.weighted_size();
            if before > 0 || !shard.is_empty() {
                drained.extend(shard.clear());
                self.total_weight.fetch_sub(before, Ordering::Relaxed);
            }
        }
        drop(drained);
    }

    #[inline]
    fn shard_index(hash: u64) -> usize {
        // High bits avoid correlating with hashbrown's low-bit bucket selection.
        ((hash >> 32) as usize) & (SHARD_COUNT - 1)
    }

    fn apply_weight_delta(&self, before: u64, after: u64) -> u64 {
        if after >= before {
            let delta = after - before;
            self.total_weight
                .fetch_add(delta, Ordering::Relaxed)
                .saturating_add(delta)
        } else {
            let delta = before - after;
            self.total_weight
                .fetch_sub(delta, Ordering::Relaxed)
                .saturating_sub(delta)
        }
    }

    fn evict_overflow(&self, origin: usize, displaced: &mut Displaced<V>) {
        // Start at `origin + 1` so a freshly inserted entry is not evicted before older shards.
        for offset in 1..=SHARD_COUNT {
            let current = self.total_weight.load(Ordering::Relaxed);
            if current <= self.max_capacity {
                break;
            }
            let mut remaining = current - self.max_capacity;
            let Some(padded) = self.shards.get((origin + offset) & (SHARD_COUNT - 1)) else {
                break;
            };
            let mut shard = padded.0.write();
            let mut freed = 0u64;
            while remaining > 0 {
                let Some(entry) = shard.evict_one() else {
                    break;
                };
                freed = freed.saturating_add(entry.weight);
                remaining = remaining.saturating_sub(entry.weight);
                displaced.push(entry.value);
            }
            if freed > 0 {
                self.total_weight.fetch_sub(freed, Ordering::Relaxed);
            }
        }
    }
}

impl<K: Eq + Hash, V> ShardedWeightedCache<K, V> {
    /// Look up `key` under a shared shard read lock and project its value with `project`.
    #[inline]
    pub fn get_with<Q, R>(&self, key: &Q, project: impl FnOnce(&V) -> R) -> Option<R>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let hash = self.hasher.hash_one(key);
        let padded = self.shards.get(Self::shard_index(hash))?;
        let shard = padded.0.read();
        shard.get_with_hash(hash, key).map(project)
    }

    /// Look up `key` under a shared shard read lock and return a cloned value.
    #[inline]
    pub fn get_cloned<Q>(&self, key: &Q) -> Option<V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
        V: Clone,
    {
        self.get_with(key, Clone::clone)
    }

    /// Insert or update an entry matching `key`, avoiding owned key allocation on updates and
    /// dropping displaced values after releasing the shard lock.
    pub fn upsert_with<Q, FK, FV>(&self, key: &Q, make_key: FK, make_value: FV)
    where
        Q: Hash + Equivalent<K> + ?Sized,
        FK: FnOnce() -> K,
        FV: FnOnce(Option<&V>) -> (V, u64),
    {
        let hash = self.hasher.hash_one(key);
        let shard_idx = Self::shard_index(hash);
        let Some(padded) = self.shards.get(shard_idx) else {
            return;
        };
        let mut displaced = Displaced::None;
        let overflow = {
            let mut shard = padded.0.write();
            let before = shard.weighted_size();
            if self.max_capacity > 0 {
                shard.record_write_sketch(hash);
            }
            let existing_idx = shard.find_slot(hash, key);
            let existing_val =
                existing_idx.and_then(|idx| shard.entries.get(idx).map(|e| &e.value));
            let (value, weight) = make_value(existing_val);

            if self.max_capacity == 0 || weight > self.max_capacity {
                if let Some(old_idx) = existing_idx
                    && let Some(old_entry) = shard.remove_at(old_idx)
                {
                    displaced.push(old_entry.value);
                }
                displaced.push(value);
                self.apply_weight_delta(before, shard.weighted_size());
                0
            } else if let Some(idx) = existing_idx {
                shard.replace_existing(idx, value, weight, &mut displaced);
                let current = self.apply_weight_delta(before, shard.weighted_size());
                current.saturating_sub(self.max_capacity)
            } else {
                let current_total = self.total_weight.load(Ordering::Relaxed);
                let needed = current_total
                    .saturating_add(weight)
                    .saturating_sub(self.max_capacity);
                if needed > 0 && !shard.is_empty() && !shard.should_admit_tinylfu(hash, needed) {
                    displaced.push(value);
                    0
                } else {
                    let mut to_free = needed;
                    while to_free > 0 {
                        let Some(entry) = shard.evict_one() else {
                            break;
                        };
                        to_free = to_free.saturating_sub(entry.weight);
                        displaced.push(entry.value);
                    }
                    shard.push_new_entry(hash, make_key(), value, weight);
                    let current = self.apply_weight_delta(before, shard.weighted_size());
                    current.saturating_sub(self.max_capacity)
                }
            }
        };

        if overflow > 0 {
            self.evict_overflow(shard_idx, &mut displaced);
        }
        drop(displaced);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<WeightedCache<String, u64>>();
        assert_send_sync::<ShardedWeightedCache<String, u64>>();
    }

    #[test]
    fn lru_evicts_unreferenced_entry() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::Lru);
        assert!(cache.insert("a", 1, 40).is_empty());
        assert!(cache.insert("b", 2, 40).is_empty());
        // Touch "a" so "b" is evicted first on the CLOCK sweep.
        assert_eq!(cache.get("a"), Some(&1));

        let evicted = cache.insert("c", 3, 40);
        assert_eq!(evicted, Displaced::One(2));
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("a"), Some(&1));
        assert_eq!(cache.get("c"), Some(&3));
        assert_eq!(cache.weighted_size(), 80);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn update_in_place_replaces_weight_and_evicts_excess() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::Lru);
        cache.insert("a", 1, 30);
        cache.insert("b", 2, 30);
        cache.insert("c", 3, 30);

        let displaced = cache.insert("a", 10, 65).into_vec();
        assert_eq!(displaced, vec![1, 2]);
        assert_eq!(cache.get("a"), Some(&10));
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("c"), Some(&3));
        assert_eq!(cache.weighted_size(), 95);
    }

    #[test]
    fn upsert_with_skips_key_allocation_on_update() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::Lru);
        let mut created = 0usize;
        let first = cache.upsert_with(
            "a",
            || {
                created += 1;
                "a".to_owned()
            },
            |_| (1u32, 40),
        );
        assert!(first.is_empty());
        let second = cache.upsert_with(
            "a",
            || {
                created += 1;
                "a".to_owned()
            },
            |existing| (existing.copied().unwrap_or(0) + 1, 40),
        );
        assert_eq!(second, Displaced::One(1));
        assert_eq!(created, 1);
        assert_eq!(cache.get("a"), Some(&2));
    }

    #[test]
    fn oversized_entry_is_rejected_and_drops_stale_value() {
        let mut cache = WeightedCache::new(50, EvictionPolicy::Lru);
        cache.insert("a", 1, 30);
        let displaced = cache.insert("a", 2, 60).into_vec();
        assert_eq!(displaced, vec![1, 2]);
        assert!(cache.is_empty());
        assert_eq!(cache.weighted_size(), 0);
    }

    #[test]
    fn zero_capacity_rejects_all_entries() {
        let mut cache = WeightedCache::new(0, EvictionPolicy::Lru);
        assert_eq!(cache.insert("a", 1, 0), Displaced::One(1));
        assert!(cache.is_empty());
    }

    #[test]
    fn tinylfu_keeps_hot_set_during_scan_and_admits_repeated_newcomer() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::TinyLfu);
        cache.insert(0u32, "hot0", 50);
        cache.insert(1u32, "hot1", 50);
        assert_eq!(cache.get(&0), Some(&"hot0"));
        assert_eq!(cache.get(&1), Some(&"hot1"));

        for key in 10u32..25 {
            let displaced = cache.insert(key, "cold", 50);
            assert_eq!(displaced, Displaced::One("cold"));
        }
        assert_eq!(cache.get(&0), Some(&"hot0"));
        assert_eq!(cache.get(&1), Some(&"hot1"));

        for _ in 0..8 {
            cache.insert(99u32, "rising", 50);
        }
        assert_eq!(cache.get(&99), Some(&"rising"));
        assert!(cache.weighted_size() <= 100);
    }

    #[test]
    fn clear_empties_cache_and_returns_values() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::Lru);
        cache.insert("a", 1, 40);
        cache.insert("b", 2, 40);
        let mut drained = cache.clear();
        drained.sort_unstable();
        assert_eq!(drained, vec![1, 2]);
        assert!(cache.is_empty());
        assert_eq!(cache.weighted_size(), 0);
        assert_eq!(cache.get("a"), None);
    }

    #[test]
    fn sharded_cache_enforces_global_capacity_and_admits_large_entries() {
        let cache = ShardedWeightedCache::new(1000, EvictionPolicy::Lru);
        // Each entry exceeds `1000 / 16` but must still fit under the global cap.
        for key in 0u32..10 {
            cache.upsert_with(&key, || key, |_| (key, 400));
        }
        assert!(cache.weighted_size() <= 1000);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get_cloned(&9), Some(9));

        // Oversized entry is rejected and removes any stale value for that key.
        cache.upsert_with(&9, || 9, |_| (99, 1001));
        assert_eq!(cache.get_cloned(&9), None);
        assert!(cache.weighted_size() <= 1000);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.weighted_size(), 0);
    }

    #[test]
    fn sharded_cache_handles_concurrent_reads_and_writes() {
        let cache = Arc::new(ShardedWeightedCache::<u32, u32>::new(
            256,
            EvictionPolicy::Lru,
        ));
        let handles: Vec<_> = (0..8u32)
            .map(|tid| {
                let cache = Arc::clone(&cache);
                thread::spawn(move || {
                    for step in 0..500u32 {
                        let key = (tid * 17 + step) % 64;
                        if step.is_multiple_of(5) {
                            cache.upsert_with(&key, || key, |_| (key, 16));
                        } else {
                            let _ = cache.get_cloned(&key);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().ok();
        }
        assert!(cache.weighted_size() <= 256);
    }
}
