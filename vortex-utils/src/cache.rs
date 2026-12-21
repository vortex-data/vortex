// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded, byte-weighted in-memory cache supporting LRU and TinyLFU eviction.

use std::borrow::Borrow;
use std::fmt;
use std::hash::BuildHasher;
use std::hash::Hash;

use crate::aliases::hash_map::DefaultHashBuilder;
use crate::aliases::hash_map::HashTable;

const SKETCH_ROWS: usize = 4;
const SKETCH_WIDTH: usize = 1024;
const SKETCH_MASK: u16 = 1023;
const SKETCH_MAX_COUNT: u8 = 15;
const SKETCH_RESET_THRESHOLD: usize = SKETCH_WIDTH * 10;

/// Eviction policy for [`WeightedCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Admit every new entry and evict the least recently used entries first.
    #[default]
    Lru,
    /// Admit a new entry on eviction only when its estimated access frequency exceeds that of the
    /// entries it would displace, protecting a hot working set against sequential scans.
    TinyLfu,
}

/// 4-bit Count-Min Sketch used for TinyLFU admission filtering.
struct CountMinSketch {
    counters: Box<[u8]>,
    increments: usize,
}

impl CountMinSketch {
    fn new() -> Self {
        Self {
            counters: vec![0u8; SKETCH_ROWS * SKETCH_WIDTH].into_boxed_slice(),
            increments: 0,
        }
    }

    fn clear(&mut self) {
        self.counters.fill(0);
        self.increments = 0;
    }

    fn increment(&mut self, hash: u64) {
        for (row, col) in row_indices(hash).into_iter().enumerate() {
            if let Some(slot) = self.counters.get_mut(row * SKETCH_WIDTH + col) {
                *slot = slot.saturating_add(1).min(SKETCH_MAX_COUNT);
            }
        }
        self.increments += 1;
        if self.increments >= SKETCH_RESET_THRESHOLD {
            for slot in &mut self.counters {
                *slot >>= 1;
            }
            self.increments >>= 1;
        }
    }

    fn estimate(&self, hash: u64) -> u8 {
        let mut min_count = SKETCH_MAX_COUNT;
        for (row, col) in row_indices(hash).into_iter().enumerate() {
            if let Some(&count) = self.counters.get(row * SKETCH_WIDTH + col) {
                min_count = min_count.min(count);
            }
        }
        min_count
    }
}

/// Mix a 64-bit hash with SplitMix64 finalizer and extract four 10-bit column indices.
fn row_indices(hash: u64) -> [usize; SKETCH_ROWS] {
    let mut mixed = hash.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^= mixed >> 31;

    let bytes = mixed.to_le_bytes();
    [
        usize::from(u16::from_le_bytes([bytes[0], bytes[1]]) & SKETCH_MASK),
        usize::from(u16::from_le_bytes([bytes[2], bytes[3]]) & SKETCH_MASK),
        usize::from(u16::from_le_bytes([bytes[4], bytes[5]]) & SKETCH_MASK),
        usize::from(u16::from_le_bytes([bytes[6], bytes[7]]) & SKETCH_MASK),
    ]
}

struct Entry<K, V> {
    key: K,
    value: V,
    weight: u64,
    hash: u64,
    prev: Option<usize>,
    next: Option<usize>,
}

/// A single-threaded, byte-weighted cache bounded by total entry weight.
///
/// Keys are stored once in an intrusive slot arena indexed by a hash table. Wrap this type in a
/// mutex when sharing across threads; [`Self::insert`] and [`Self::clear`] return displaced values
/// so callers can drop them after releasing the lock.
pub struct WeightedCache<K, V> {
    hasher: DefaultHashBuilder,
    table: HashTable<usize>,
    entries: Vec<Option<Entry<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    weighted_size: u64,
    max_capacity: u64,
    sketch: Option<CountMinSketch>,
}

impl<K, V> fmt::Debug for WeightedCache<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedCache")
            .field("len", &self.table.len())
            .field("weighted_size", &self.weighted_size)
            .field("max_capacity", &self.max_capacity)
            .finish()
    }
}

impl<K, V> WeightedCache<K, V> {
    /// Construct an empty cache capped at `max_capacity` weight units.
    pub fn new(max_capacity: u64, policy: EvictionPolicy) -> Self {
        let sketch = match policy {
            EvictionPolicy::Lru => None,
            EvictionPolicy::TinyLfu if max_capacity > 0 => Some(CountMinSketch::new()),
            EvictionPolicy::TinyLfu => None,
        };
        Self {
            hasher: DefaultHashBuilder::default(),
            table: HashTable::new(),
            entries: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            weighted_size: 0,
            max_capacity,
            sketch,
        }
    }

    /// Total weight of all entries currently in the cache.
    pub fn weighted_size(&self) -> u64 {
        self.weighted_size
    }

    /// Number of entries currently in the cache.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Returns `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Remove all entries from the cache and return their values so callers can drop them outside
    /// any lock.
    pub fn clear(&mut self) -> Vec<V> {
        self.table.clear();
        let drained = self
            .entries
            .drain(..)
            .filter_map(|slot| slot.map(|entry| entry.value))
            .collect();
        self.free.clear();
        self.head = None;
        self.tail = None;
        self.weighted_size = 0;
        if let Some(sketch) = &mut self.sketch {
            sketch.clear();
        }
        drained
    }

    fn detach(&mut self, idx: usize) {
        let Some(entry) = self.entries.get_mut(idx).and_then(Option::as_mut) else {
            return;
        };
        let prev = entry.prev.take();
        let next = entry.next.take();

        if let Some(prev_idx) = prev {
            if let Some(prev_entry) = self.entries.get_mut(prev_idx).and_then(Option::as_mut) {
                prev_entry.next = next;
            }
        } else {
            self.head = next;
        }

        if let Some(next_idx) = next {
            if let Some(next_entry) = self.entries.get_mut(next_idx).and_then(Option::as_mut) {
                next_entry.prev = prev;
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
        if let Some(head_idx) = old_head {
            if let Some(head_entry) = self.entries.get_mut(head_idx).and_then(Option::as_mut) {
                head_entry.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.detach(idx);
        self.push_front(idx);
    }

    fn remove_slot(&mut self, idx: usize) -> Option<Entry<K, V>> {
        self.detach(idx);
        let entry = self.entries.get_mut(idx).and_then(Option::take)?;
        self.weighted_size = self.weighted_size.saturating_sub(entry.weight);
        self.free.push(idx);
        Some(entry)
    }

    fn should_admit_tinylfu(&self, candidate_hash: u64, weight: u64) -> bool {
        let Some(sketch) = &self.sketch else {
            return true;
        };
        let candidate_freq = sketch.estimate(candidate_hash);
        let mut freed = 0u64;
        let mut max_victim_freq = 0u8;
        let mut cursor = self.tail;

        while self
            .weighted_size
            .saturating_sub(freed)
            .saturating_add(weight)
            > self.max_capacity
        {
            let Some(idx) = cursor else {
                break;
            };
            let Some(entry) = self.entries.get(idx).and_then(Option::as_ref) else {
                break;
            };
            max_victim_freq = max_victim_freq.max(sketch.estimate(entry.hash));
            freed = freed.saturating_add(entry.weight);
            cursor = entry.prev;
        }

        candidate_freq > max_victim_freq
    }

    fn evict_until_within(&mut self, incoming_weight: u64, displaced: &mut Vec<V>) {
        while self.weighted_size.saturating_add(incoming_weight) > self.max_capacity {
            let Some(tail_idx) = self.tail else {
                break;
            };
            let Some(entry) = self.remove_slot(tail_idx) else {
                break;
            };
            if let Ok(occupied) = self.table.find_entry(entry.hash, |&slot| slot == tail_idx) {
                let _ = occupied.remove();
            }
            displaced.push(entry.value);
        }
    }
}

impl<K: Eq + Hash, V> WeightedCache<K, V> {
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
                    .is_some_and(|entry| entry.key.borrow() == key)
            })
            .copied()
    }

    /// Look up `key`, promoting it to most-recently-used on hit.
    pub fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hasher.hash_one(key);
        let idx = self.find_slot(hash, key)?;
        if let Some(sketch) = &mut self.sketch {
            sketch.increment(hash);
        }
        self.move_to_front(idx);
        self.entries
            .get(idx)
            .and_then(Option::as_ref)
            .map(|entry| &entry.value)
    }

    /// Insert `key` and `value` with the given `weight`.
    ///
    /// Returns any values displaced by eviction or replacement, or the rejected `value` itself if
    /// it exceeds `max_capacity` or fails TinyLFU admission.
    pub fn insert(&mut self, key: K, value: V, weight: u64) -> Vec<V> {
        let hash = self.hasher.hash_one(&key);
        if let Some(sketch) = &mut self.sketch {
            sketch.increment(hash);
        }

        let existing_idx = self.find_slot(hash, &key);

        if self.max_capacity == 0 || weight > self.max_capacity {
            let mut displaced = Vec::new();
            if let Some(old_idx) = existing_idx {
                if let Ok(occupied) = self.table.find_entry(hash, |&slot| slot == old_idx) {
                    let _ = occupied.remove();
                }
                if let Some(old_entry) = self.remove_slot(old_idx) {
                    displaced.push(old_entry.value);
                }
            }
            displaced.push(value);
            return displaced;
        }

        let mut displaced = Vec::new();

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
            self.move_to_front(idx);
            self.evict_until_within(0, &mut displaced);
            return displaced;
        }

        if self.weighted_size.saturating_add(weight) > self.max_capacity {
            if !self.should_admit_tinylfu(hash, weight) {
                displaced.push(value);
                return displaced;
            }
            self.evict_until_within(weight, &mut displaced);
        }

        let slot = if let Some(free_idx) = self.free.pop() {
            free_idx
        } else {
            self.entries.push(None);
            self.entries.len() - 1
        };

        if let Some(cell) = self.entries.get_mut(slot) {
            *cell = Some(Entry {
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
                .map_or(0, |entry| entry.hash)
        });
        self.push_front(slot);
        self.weighted_size = self.weighted_size.saturating_add(weight);
        displaced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_least_recently_used() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::Lru);
        assert!(cache.insert("a", 1, 40).is_empty());
        assert!(cache.insert("b", 2, 40).is_empty());
        // Touch "a" so "b" becomes the LRU victim.
        assert_eq!(cache.get("a"), Some(&1));

        let evicted = cache.insert("c", 3, 40);
        assert_eq!(evicted, vec![2]);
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

        let displaced = cache.insert("a", 10, 65);
        assert_eq!(displaced, vec![1, 2]);
        assert_eq!(cache.get("a"), Some(&10));
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("c"), Some(&3));
        assert_eq!(cache.weighted_size(), 95);
    }

    #[test]
    fn oversized_entry_is_rejected_and_drops_stale_value() {
        let mut cache = WeightedCache::new(50, EvictionPolicy::Lru);
        cache.insert("a", 1, 30);
        let displaced = cache.insert("a", 2, 60);
        assert_eq!(displaced, vec![1, 2]);
        assert!(cache.is_empty());
        assert_eq!(cache.weighted_size(), 0);
    }

    #[test]
    fn zero_capacity_rejects_all_entries() {
        let mut cache = WeightedCache::new(0, EvictionPolicy::Lru);
        assert_eq!(cache.insert("a", 1, 0), vec![1]);
        assert!(cache.is_empty());
    }

    #[test]
    fn tinylfu_keeps_hot_set_during_scan_and_admits_repeated_newcomer() {
        let mut cache = WeightedCache::new(100, EvictionPolicy::TinyLfu);
        cache.insert(0u32, "hot0", 50);
        cache.insert(1u32, "hot1", 50);
        // Warm up the hot set.
        assert_eq!(cache.get(&0), Some(&"hot0"));
        assert_eq!(cache.get(&1), Some(&"hot1"));

        // One-shot scan entries should not displace the hot set.
        for key in 10u32..30 {
            let displaced = cache.insert(key, "cold", 50);
            assert_eq!(displaced, vec!["cold"]);
        }
        assert_eq!(cache.get(&0), Some(&"hot0"));
        assert_eq!(cache.get(&1), Some(&"hot1"));

        // A repeatedly requested newcomer eventually surpasses the victim's frequency and gets
        // admitted.
        for _ in 0..6 {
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
}
