// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;
use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::BuildHasher;
use std::hash::Hash;
use std::iter;
use std::num::NonZeroU32;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering as AtomicOrdering;

use parking_lot::Mutex;
use parking_lot::RwLock;
use vortex_error::VortexExpect;
use vortex_utils::aliases::DefaultHashBuilder;
use vortex_utils::aliases::hash_set::HashSet;

const SHARDS: usize = 64;
const FIRST_BUCKET_SHIFT: u32 = 5;
const FIRST_BUCKET_LEN: usize = 1 << FIRST_BUCKET_SHIFT;
// 28 doubling buckets hold 32 * (2^28 - 1) slots, covering every u32 index.
const BUCKETS: usize = (u32::BITS - FIRST_BUCKET_SHIFT + 1) as usize;

const FIRST_LEVEL_SHIFT: u32 = 4;
const FIRST_LEVEL_LEN: usize = 1 << FIRST_LEVEL_SHIFT;
// 27 doubling levels hold up to 16 * 2^26 = 2^30 slots per shard (> u32::MAX across 64 shards).
const LEVELS: usize = 27;
const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;

#[inline]
const fn pack_entry(hash: u64, id: NonZeroU32) -> u64 {
    (hash & TAG_MASK) | (id.get() as u64)
}

#[inline]
fn unpack_id(entry: u64) -> NonZeroU32 {
    let raw = u32::try_from(entry & u64::from(u32::MAX)).vortex_expect("masked id fits in u32");
    NonZeroU32::new(raw).vortex_expect("non-zero interned id")
}

#[inline]
fn slot_index(hash: u64, mask: usize) -> usize {
    usize::try_from(hash & (mask as u64)).vortex_expect("masked slot index fits in usize")
}

/// Cap load at 75% so probe chains stay short and every published level keeps empty sentinel slots.
#[inline]
const fn max_load(cap: usize) -> usize {
    cap - (cap >> 2)
}

/// Align hot locks and counters to 128 bytes to avoid false sharing across cache-line pairs.
#[repr(align(128))]
struct CachePadded<T>(T);

/// Append-only, lock-free table mapping dense 0-based indices to interned strings.
struct StringTable {
    buckets: [OnceLock<Box<[OnceLock<&'static str>]>>; BUCKETS],
}

impl StringTable {
    const fn new() -> Self {
        Self {
            buckets: [const { OnceLock::new() }; BUCKETS],
        }
    }

    #[inline]
    fn locate(index: u32) -> (usize, usize) {
        let shifted = u64::from(index) + FIRST_BUCKET_LEN as u64;
        let bit = shifted.ilog2();
        let bucket = (bit - FIRST_BUCKET_SHIFT) as usize;
        let offset = usize::try_from(shifted - (1u64 << bit)).vortex_expect("offset fits in usize");
        (bucket, offset)
    }

    fn set(&self, index: u32, value: &'static str) {
        let (bucket, offset) = Self::locate(index);
        let entries = self.buckets[bucket].get_or_init(|| {
            iter::repeat_with(OnceLock::new)
                .take(FIRST_BUCKET_LEN << bucket)
                .collect()
        });
        entries[offset]
            .set(value)
            .ok()
            .vortex_expect("unique interner slot");
    }

    #[inline]
    fn get(&self, index: u32) -> &'static str {
        let (bucket, offset) = Self::locate(index);
        self.buckets[bucket]
            .get()
            .and_then(|entries| entries.get(offset))
            .and_then(OnceLock::get)
            .copied()
            .vortex_expect("valid interned id")
    }
}

/// Wait-free-read, append-only open-addressing shard backed by doubling levels.
///
/// Readers load `active_level` and probe only the current level with `Acquire` loads, so warm
/// lookups take no locks and never write to shared cache lines regardless of core count. Writers
/// serialize per shard under `write_len`, publishing in-place `Release` stores until 75% load and
/// then rehashing into the next doubled level. Older levels stay live for concurrent readers; their
/// geometric sum is strictly smaller than the active level (`< 16 B/slot` across all levels).
#[repr(align(128))]
struct ForwardShard {
    // 0 means empty; `k > 0` selects `levels[k - 1]`.
    active_level: AtomicU8,
    levels: [OnceLock<Box<[AtomicU64]>>; LEVELS],
    // Isolated on its own cache-line pair so write-lock acquisitions do not bounce reader lines.
    write_len: CachePadded<Mutex<usize>>,
}

impl ForwardShard {
    const fn new() -> Self {
        Self {
            active_level: AtomicU8::new(0),
            levels: [const { OnceLock::new() }; LEVELS],
            write_len: CachePadded(Mutex::new(0)),
        }
    }

    #[inline]
    fn active_slots(&self, ordering: AtomicOrdering) -> Option<(usize, &[AtomicU64])> {
        let level = usize::from(self.active_level.load(ordering));
        if level == 0 {
            return None;
        }
        let slots = self.levels[level - 1]
            .get()
            .vortex_expect("published interner level");
        Some((level, slots))
    }

    #[inline]
    fn probe_slot(
        slots: &[AtomicU64],
        hash: u64,
        s: &str,
        strings: &StringTable,
        ordering: AtomicOrdering,
    ) -> Result<NonZeroU32, usize> {
        let mask = slots.len() - 1;
        let expected_tag = hash & TAG_MASK;
        let mut idx = slot_index(hash, mask);
        loop {
            let entry = slots[idx].load(ordering);
            if entry == 0 {
                return Err(idx);
            }
            if (entry & TAG_MASK) == expected_tag {
                let id = unpack_id(entry);
                if strings.get(id.get() - 1) == s {
                    return Ok(id);
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn insert_unpublished(slots: &[AtomicU64], hash: u64, id: NonZeroU32) {
        let mask = slots.len() - 1;
        let mut idx = slot_index(hash, mask);
        while slots[idx].load(AtomicOrdering::Relaxed) != 0 {
            idx = (idx + 1) & mask;
        }
        slots[idx].store(pack_entry(hash, id), AtomicOrdering::Relaxed);
    }

    #[inline]
    fn get(&self, hash: u64, s: &str, strings: &StringTable) -> Option<NonZeroU32> {
        let (_, slots) = self.active_slots(AtomicOrdering::Acquire)?;
        Self::probe_slot(slots, hash, s, strings, AtomicOrdering::Acquire).ok()
    }

    fn get_or_insert(
        &self,
        hash: u64,
        s: &str,
        hasher: &DefaultHashBuilder,
        strings: &StringTable,
        alloc_entry: impl FnOnce() -> NonZeroU32,
    ) -> NonZeroU32 {
        let mut len = self.write_len.0.lock();
        let existing = self.active_slots(AtomicOrdering::Relaxed);
        let empty_slot = if let Some((_, slots)) = existing {
            match Self::probe_slot(slots, hash, s, strings, AtomicOrdering::Relaxed) {
                Ok(id) => return id,
                Err(slot) => Some(slot),
            }
        } else {
            None
        };

        if let Some((_, slots)) = existing
            && *len < max_load(slots.len())
        {
            // `alloc_entry` publishes the string into `strings` before `id` becomes visible here.
            let id = alloc_entry();
            let slot = empty_slot.vortex_expect("probe found empty slot");
            slots[slot].store(pack_entry(hash, id), AtomicOrdering::Release);
            *len += 1;
            return id;
        }

        let next_idx = existing.map_or(0, |(level, _)| level);
        assert!(next_idx < LEVELS, "interner shard capacity exceeded");
        let next_cap = FIRST_LEVEL_LEN
            .checked_shl(u32::try_from(next_idx).vortex_expect("interner level fits in u32"))
            .vortex_expect("interner shard capacity exceeded");
        let id = alloc_entry();

        let new_slots: Box<[AtomicU64]> = iter::repeat_with(|| AtomicU64::new(0))
            .take(next_cap)
            .collect();
        if let Some((_, old_slots)) = existing {
            for slot in old_slots {
                let entry = slot.load(AtomicOrdering::Relaxed);
                if entry != 0 {
                    let old_id = unpack_id(entry);
                    let old_hash = hasher.hash_one(strings.get(old_id.get() - 1));
                    Self::insert_unpublished(&new_slots, old_hash, old_id);
                }
            }
        }
        Self::insert_unpublished(&new_slots, hash, id);
        self.levels[next_idx]
            .set(new_slots)
            .ok()
            .vortex_expect("unique interner shard level");
        let next_level = u8::try_from(next_idx + 1).vortex_expect("level fits in u8");
        self.active_level.store(next_level, AtomicOrdering::Release);
        *len += 1;
        id
    }
}

struct StringInterner {
    shards: [ForwardShard; SHARDS],
    next_id: CachePadded<AtomicU32>,
    hasher: OnceLock<DefaultHashBuilder>,
    strings: StringTable,
}

impl StringInterner {
    const fn new() -> Self {
        Self {
            shards: [const { ForwardShard::new() }; SHARDS],
            next_id: CachePadded(AtomicU32::new(0)),
            hasher: OnceLock::new(),
            strings: StringTable::new(),
        }
    }

    fn alloc_id(&self) -> (u32, NonZeroU32) {
        let mut cur = self.next_id.0.load(AtomicOrdering::Relaxed);
        loop {
            let next = cur
                .checked_add(1)
                .and_then(NonZeroU32::new)
                .vortex_expect("interner capacity exceeded");
            match self.next_id.0.compare_exchange_weak(
                cur,
                next.get(),
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            ) {
                Ok(_) => return (cur, next),
                Err(observed) => cur = observed,
            }
        }
    }

    fn intern(&self, s: &str, to_static: impl FnOnce() -> &'static str) -> NonZeroU32 {
        let hasher = self.hasher.get_or_init(DefaultHashBuilder::default);
        let hash = hasher.hash_one(s);
        // Use bits 26..32 for sharding so low probe-index bits and upper 32-bit tags stay independent.
        let shard_idx = usize::try_from((hash >> 26) & (SHARDS as u64 - 1))
            .vortex_expect("shard index fits in usize");
        let shard = &self.shards[shard_idx];

        if let Some(id) = shard.get(hash, s, &self.strings) {
            return id;
        }

        shard.get_or_insert(hash, s, hasher, &self.strings, || {
            let value = to_static();
            let (index, id) = self.alloc_id();
            // Publish the string before inserting into the shard so any reader observing `id`
            // sees the populated slot in `as_str` and forward probe comparisons.
            self.strings.set(index, value);
            id
        })
    }
}

/// Global string interner for [`Id`] values.
static INTERNER: StringInterner = StringInterner::new();

/// A lightweight, copyable identifier backed by a global string interner.
///
/// Used for array encoding IDs, scalar function IDs, layout IDs, and similar
/// globally-unique string identifiers throughout Vortex. Equality and hashing
/// are O(1) symbol comparisons.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id(NonZeroU32);

impl Id {
    /// Intern a string and return its `Id`.
    pub fn new(s: &str) -> Self {
        Self(INTERNER.intern(s, || Box::leak(Box::from(s))))
    }

    /// Intern a string and return its `Id`.
    pub fn new_static(s: &'static str) -> Self {
        Self(INTERNER.intern(s, || s))
    }

    /// Returns the id's index in the global interner.
    ///
    /// Ids are interned densely from zero, so the index can address a `Vec` with one slot per id.
    /// An implementation detail of session registries, not part of the public API.
    #[doc(hidden)]
    #[inline]
    pub fn index(&self) -> usize {
        (self.0.get() - 1) as usize
    }

    /// Returns the interned string.
    #[inline]
    pub fn as_str(&self) -> &str {
        INTERNER.strings.get(self.0.get() - 1)
    }
}

impl From<&str> for Id {
    #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl Display for Id {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Debug for Id {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Id(\"{}\")", self.as_str())
    }
}

impl PartialOrd for Id {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Id {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl AsRef<str> for Id {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq<&Id> for Id {
    fn eq(&self, other: &&Id) -> bool {
        self == *other
    }
}

impl PartialEq<Id> for &Id {
    fn eq(&self, other: &Id) -> bool {
        *self == other
    }
}

/// A lazily-initialized, cached [`Id`] for use as a `static`.
///
/// Avoids repeated interner write-lock acquisition by storing the interned [`Id`]
/// on first access and returning the cached copy on all subsequent calls.
///
/// # Example
///
/// ```
/// use vortex_session::registry::{CachedId, Id};
///
/// static MY_ID: CachedId = CachedId::new("my.encoding");
///
/// fn get_id() -> Id {
///     *MY_ID
/// }
/// ```
pub struct CachedId {
    s: &'static str,
    cached: OnceLock<Id>,
}

impl CachedId {
    /// Create a new `CachedId` that will intern `s` on first access.
    pub const fn new(s: &'static str) -> Self {
        Self {
            s,
            cached: OnceLock::new(),
        }
    }
}

impl Deref for CachedId {
    type Target = Id;

    // Inlining keeps an interned read to one acquire load in callers in other crates.
    #[inline]
    #[expect(
        clippy::disallowed_methods,
        reason = "CachedId interns its static id once here"
    )]
    fn deref(&self) -> &Id {
        self.cached.get_or_init(|| Id::new_static(self.s))
    }
}

/// A [`ReadContext`] holds a set of interned IDs for use during deserialization, mapping
/// u16 indices to IDs.
#[derive(Clone, Debug)]
pub struct ReadContext {
    ids: Arc<[Id]>,
}

impl ReadContext {
    /// Create a context with the given initial IDs.
    pub fn new(ids: impl Into<Arc<[Id]>>) -> Self {
        Self { ids: ids.into() }
    }

    /// Resolve an interned ID by its index.
    pub fn resolve(&self, idx: u16) -> Option<Id> {
        self.ids.get(idx as usize).cloned()
    }

    pub fn ids(&self) -> &[Id] {
        &self.ids
    }
}

/// An [`Interner`] holds a set of interned IDs for use during serialization/deserialization,
/// mapping IDs to u16 indices.
///
/// ## Upcoming Changes
///
/// This object holds an Arc of RwLock internally because we need concurrent access from the
/// layout writer code path. We should update SegmentSink to take an Array rather than
/// ByteBuffer such that serializing arrays is done sequentially.
#[derive(Clone, Debug, Default)]
pub struct Interner {
    // TODO(ngates): it's a long story, but if we make SegmentSink and SegmentSource take an
    //  enum of Segment { Array, DType, Buffer } then we don't actually need a mutable context
    //  in the LayoutWriter, therefore we don't need a RwLock here and everyone is happier.
    ids: Arc<RwLock<Vec<Id>>>,
    // Optional set of permissible IDs; when present, only these may be interned.
    allowed: Option<Arc<HashSet<Id>>>,
}

impl Interner {
    /// Create an interner with the given initial IDs.
    pub fn new(ids: Vec<Id>) -> Self {
        Self {
            ids: Arc::new(RwLock::new(ids)),
            allowed: None,
        }
    }

    /// Create an empty interner.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Restrict the permissible set of interned IDs to `allowed`.
    ///
    /// The set is snapshotted at this call: IDs registered elsewhere afterwards are not
    /// permitted.
    pub fn with_allowed_ids(mut self, allowed: HashSet<Id>) -> Self {
        self.allowed = Some(Arc::new(allowed));
        self
    }

    /// Return whether the context permits this ID without interning it.
    pub fn permits(&self, id: &Id) -> bool {
        self.allowed
            .as_ref()
            .is_none_or(|allowed| allowed.contains(id))
    }

    /// Intern an ID, returning its index.
    pub fn intern(&self, id: &Id) -> Option<u16> {
        if !self.permits(id) {
            // ID not permitted, cannot intern.
            return None;
        }

        let mut ids = self.ids.write();
        if let Some(idx) = ids.iter().position(|e| e == id) {
            return Some(u16::try_from(idx).vortex_expect("Cannot have more than u16::MAX items"));
        }

        let idx = ids.len();
        assert!(
            idx < u16::MAX as usize,
            "Cannot have more than u16::MAX items"
        );
        ids.push(*id);
        Some(u16::try_from(idx).vortex_expect("checked already"))
    }

    /// Get the list of interned IDs.
    pub fn to_ids(&self) -> Vec<Id> {
        self.ids.read().clone()
    }
}

#[cfg(test)]
mod tests {
    use std::hash::BuildHasher;
    use std::mem::size_of;
    use std::num::NonZeroU32;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::Ordering as AtomicOrdering;
    use std::thread;

    use vortex_error::VortexExpect;
    use vortex_utils::aliases::DefaultHashBuilder;
    use vortex_utils::aliases::hash_set::HashSet;

    use super::BUCKETS;
    use super::CachedId;
    use super::ForwardShard;
    use super::Id;
    use super::Interner;
    use super::StringTable;

    static VALID: CachedId = CachedId::new("vortex.test.valid");
    static INVALID: CachedId = CachedId::new("vortex.test.invalid");

    #[test]
    #[expect(clippy::disallowed_methods, reason = "testing interner directly")]
    fn id_interns_and_deduplicates_static_and_dynamic() {
        assert_eq!(size_of::<Id>(), 4);
        assert_eq!(size_of::<Option<Id>>(), 4);

        let static_id = Id::new_static("vortex.test.intern.shared");
        let dynamic_id = Id::new(&String::from("vortex.test.intern.shared"));
        assert_eq!(static_id, dynamic_id);
        assert_eq!(static_id.index(), dynamic_id.index());
        assert_eq!(static_id.as_str(), "vortex.test.intern.shared");

        let other = Id::new("vortex.test.intern.other");
        assert_ne!(static_id, other);
        assert_eq!(other.as_str(), "vortex.test.intern.other");
        assert!(other < static_id);
    }

    #[test]
    #[expect(clippy::disallowed_methods, reason = "testing interner directly")]
    fn id_concurrent_interning_returns_same_id() {
        let handles: Vec<_> = (0..8)
            .map(|_| thread::spawn(|| Id::new("vortex.test.intern.concurrent")))
            .collect();
        let ids: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| unreachable!()))
            .collect();
        for id in &ids[1..] {
            assert_eq!(*id, ids[0]);
        }
        assert_eq!(ids[0].as_str(), "vortex.test.intern.concurrent");
    }

    #[test]
    fn string_table_locate_boundaries() {
        assert_eq!(StringTable::locate(0), (0, 0));
        assert_eq!(StringTable::locate(31), (0, 31));
        assert_eq!(StringTable::locate(32), (1, 0));
        assert_eq!(StringTable::locate(95), (1, 63));
        assert_eq!(StringTable::locate(96), (2, 0));
        let (last_bucket, last_offset) = StringTable::locate(u32::MAX - 1);
        assert_eq!(last_bucket, BUCKETS - 1);
        assert_eq!(last_offset, 30);
    }

    #[test]
    #[expect(clippy::disallowed_methods, reason = "testing interner directly")]
    fn id_interns_across_multiple_buckets_concurrently() {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                thread::spawn(|| {
                    (0..256)
                        .map(|i| {
                            let s = format!("vortex.test.bucket.{i}");
                            let id = Id::new(&s);
                            assert_eq!(id.as_str(), s);
                            id
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let all: Vec<Vec<Id>> = handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| unreachable!()))
            .collect();
        for ids in &all[1..] {
            assert_eq!(ids, &all[0]);
        }
    }

    #[test]
    fn context_filters_interned_ids() {
        let valid = *VALID;
        let invalid = *INVALID;
        let context = Interner::empty().with_allowed_ids(HashSet::from([valid]));

        assert!(context.permits(&valid));
        assert!(!context.permits(&invalid));
        assert!(context.to_ids().is_empty());

        assert_eq!(context.intern(&valid), Some(0));
        assert_eq!(context.intern(&valid), Some(0));
        assert_eq!(context.intern(&invalid), None);
        assert_eq!(context.to_ids(), [valid]);
    }

    #[test]
    fn forward_shard_handles_hash_collisions() {
        let shard = ForwardShard::new();
        let strings = StringTable::new();
        let hasher = DefaultHashBuilder::default();
        let next = AtomicU32::new(0);

        // Force distinct strings onto the same 64-bit hash to exercise tag-collision probing.
        let collision_hash = 0xdead_beef_0000_0007u64;
        let alloc = |value: &'static str| {
            let idx = next.fetch_add(1, AtomicOrdering::Relaxed);
            let id = NonZeroU32::new(idx + 1).vortex_expect("non-zero");
            strings.set(idx, value);
            id
        };
        let a = shard.get_or_insert(collision_hash, "alpha", &hasher, &strings, || {
            alloc("alpha")
        });
        let b = shard.get_or_insert(collision_hash, "beta", &hasher, &strings, || alloc("beta"));
        assert_ne!(a, b);
        assert_eq!(shard.get(collision_hash, "alpha", &strings), Some(a));
        assert_eq!(shard.get(collision_hash, "beta", &strings), Some(b));
        assert_eq!(shard.get(collision_hash, "gamma", &strings), None);
    }

    #[test]
    fn forward_shard_grows_levels_under_concurrent_reads() {
        let shard = Arc::new(ForwardShard::new());
        let strings = Arc::new(StringTable::new());
        let hasher = DefaultHashBuilder::default();
        let next = AtomicU32::new(0);

        let names: Arc<Vec<&'static str>> = Arc::new(
            (0..200)
                .map(|i| -> &'static str {
                    Box::leak(format!("vortex.shard.grow.{i}").into_boxed_str())
                })
                .collect(),
        );
        let hashes: Arc<Vec<u64>> = Arc::new(names.iter().map(|s| hasher.hash_one(s)).collect());

        let expected: Vec<NonZeroU32> = thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let shard = Arc::clone(&shard);
                let strings = Arc::clone(&strings);
                let names = Arc::clone(&names);
                let hashes = Arc::clone(&hashes);
                readers.push(scope.spawn(move || {
                    for _ in 0..8 {
                        for (&name, &h) in names.iter().zip(hashes.iter()) {
                            if let Some(id) = shard.get(h, name, &strings) {
                                assert_eq!(strings.get(id.get() - 1), name);
                            }
                        }
                    }
                }));
            }

            let ids: Vec<NonZeroU32> = names
                .iter()
                .zip(hashes.iter())
                .map(|(&name, &h)| {
                    shard.get_or_insert(h, name, &hasher, &strings, || {
                        let idx = next.fetch_add(1, AtomicOrdering::Relaxed);
                        let id = NonZeroU32::new(idx + 1).vortex_expect("non-zero");
                        strings.set(idx, name);
                        id
                    })
                })
                .collect();

            for reader in readers {
                reader.join().unwrap_or_else(|_| unreachable!());
            }
            ids
        });

        for ((&name, &h), &id) in names.iter().zip(hashes.iter()).zip(expected.iter()) {
            assert_eq!(shard.get(h, name, &strings), Some(id));
            assert_eq!(strings.get(id.get() - 1), name);
        }
    }
}
