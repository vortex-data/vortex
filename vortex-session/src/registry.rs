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
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering as AtomicOrdering;

use parking_lot::RwLock;
use vortex_error::VortexExpect;
use vortex_utils::aliases::DefaultHashBuilder;
use vortex_utils::aliases::hash_map::HashTable;
use vortex_utils::aliases::hash_set::HashSet;

const SHARDS: usize = 64;
const FIRST_BUCKET_SHIFT: u32 = 5;
const FIRST_BUCKET_LEN: usize = 1 << FIRST_BUCKET_SHIFT;
// 28 doubling buckets hold 32 * (2^28 - 1) slots, covering every u32 index.
const BUCKETS: usize = (u32::BITS - FIRST_BUCKET_SHIFT + 1) as usize;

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

type Shard = CachePadded<RwLock<HashTable<(&'static str, NonZeroU32)>>>;

struct StringInterner {
    shards: [Shard; SHARDS],
    next_id: CachePadded<AtomicU32>,
    hasher: OnceLock<DefaultHashBuilder>,
    strings: StringTable,
}

impl StringInterner {
    const fn new() -> Self {
        Self {
            shards: [const { CachePadded(RwLock::new(HashTable::new())) }; SHARDS],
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
        // Use middle hash bits so hashbrown keeps independent low bits (bucket index) and
        // top 7 bits (h2 control tag).
        let shard_idx = ((hash >> 32) & (SHARDS as u64 - 1)) as usize;
        let shard = &self.shards[shard_idx].0;

        if let Some(&(_, id)) = shard.read().find(hash, |&(existing, _)| existing == s) {
            return id;
        }

        let mut map = shard.write();
        if let Some(&(_, id)) = map.find(hash, |&(existing, _)| existing == s) {
            return id;
        }

        let value = to_static();
        let (index, id) = self.alloc_id();
        // Publish the string before inserting into the map so any reader observing `id`
        // sees the populated slot in `as_str`.
        self.strings.set(index, value);
        map.insert_unique(hash, (value, id), |&(existing, _)| {
            hasher.hash_one(existing)
        });
        id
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
    use std::mem::size_of;
    use std::thread;

    use vortex_utils::aliases::hash_set::HashSet;

    use super::BUCKETS;
    use super::CachedId;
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
}
