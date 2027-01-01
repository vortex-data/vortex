// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The global, append-only string interner behind [`Id`](crate::registry::Id).

use std::hash::BuildHasher;
use std::iter;
use std::num::NonZeroU32;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use vortex_error::VortexExpect;
use vortex_utils::aliases::DefaultHashBuilder;

/// Hash bits that select a root slot. The few hundred ids of a typical process stay within a
/// node or two of a root.
const ROOT_BITS: u32 = 8;
/// Hash bits that select a child at each level below the roots.
const CHILD_BITS: u32 = 2;

const FIRST_BUCKET_SHIFT: u32 = 5;
const FIRST_BUCKET_LEN: usize = 1 << FIRST_BUCKET_SHIFT;
// 28 doubling buckets hold 32 * (2^28 - 1) slots, covering every u32 index.
const BUCKETS: usize = (u32::BITS - FIRST_BUCKET_SHIFT + 1) as usize;

/// Isolate the insertion counter from fields read on every lookup. Adjacent cache lines
/// may be prefetched in pairs.
#[repr(align(128))]
struct CachePadded<T>(T);

/// A slot in the trie, written at most once.
type Link = OnceLock<&'static Node>;

/// An interned string, and the subtree of strings whose hashes share its prefix.
struct Node {
    value: &'static str,
    id: NonZeroU32,
    children: [Link; 1 << CHILD_BITS],
}

/// Interns strings to dense ids.
///
/// Strings live in an insert-only hash trie. Nodes are immutable apart from their child links,
/// which are each set once, so looking up a string that is already interned performs only atomic
/// loads. Readers of the same string never contend on a shared reader count. Inserts reserve
/// an id from a shared counter and populate the reverse lookup table before publishing the
/// node through its link.
///
/// Nodes and strings are leaked, as ids are valid for the lifetime of the program.
pub(crate) struct StringInterner {
    roots: [Link; 1 << ROOT_BITS],
    hasher: OnceLock<DefaultHashBuilder>,
    strings: StringTable,
    len: CachePadded<AtomicU32>,
}

impl StringInterner {
    pub(crate) const fn new() -> Self {
        Self {
            roots: [const { OnceLock::new() }; 1 << ROOT_BITS],
            hasher: OnceLock::new(),
            strings: StringTable::new(),
            len: CachePadded(AtomicU32::new(0)),
        }
    }

    /// Returns the id of `s`, calling `to_static` only if `s` is not interned yet.
    pub(crate) fn intern(&self, s: &str, to_static: impl Fn() -> &'static str) -> NonZeroU32 {
        let hash = self
            .hasher
            .get_or_init(DefaultHashBuilder::default)
            .hash_one(s);
        self.intern_hashed(hash, s, to_static)
    }

    fn intern_hashed(
        &self,
        hash: u64,
        s: &str,
        to_static: impl Fn() -> &'static str,
    ) -> NonZeroU32 {
        let mut link = &self.roots[low_bits(hash, ROOT_BITS)];
        let mut rest = hash >> ROOT_BITS;
        loop {
            // Threads racing to fill a link wait for the winner, then compare against its node.
            let node = link.get_or_init(|| self.new_node(to_static()));
            if node.value == s {
                return node.id;
            }
            // Strings whose hashes collide entirely run out of bits and chain through child 0.
            link = &node.children[low_bits(rest, CHILD_BITS)];
            rest >>= CHILD_BITS;
        }
    }

    /// Returns the string interned as `id`.
    #[inline]
    pub(crate) fn resolve(&self, id: NonZeroU32) -> &'static str {
        self.strings.get(id.get() - 1)
    }

    /// Allocates the next id. The string is resolvable before the caller publishes the node.
    #[cold]
    fn new_node(&self, value: &'static str) -> &'static Node {
        let index = self.len.0.fetch_add(1, Ordering::Relaxed);
        let id = index
            .checked_add(1)
            .and_then(NonZeroU32::new)
            .vortex_expect("interner capacity exceeded");
        self.strings.set(index, value);
        Box::leak(Box::new(Node {
            value,
            id,
            children: [const { OnceLock::new() }; 1 << CHILD_BITS],
        }))
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the mask keeps at most ROOT_BITS bits"
)]
fn low_bits(hash: u64, bits: u32) -> usize {
    (hash & ((1 << bits) - 1)) as usize
}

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

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use super::BUCKETS;
    use super::StringInterner;
    use super::StringTable;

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

    /// Strings with identical hashes exhaust the hash bits and must still get distinct ids.
    #[test]
    fn colliding_hashes_get_distinct_ids() {
        let interner = StringInterner::new();
        let strings: Vec<String> = (0..100).map(|i| format!("collision.{i}")).collect();
        for _ in 0..2 {
            for (index, s) in strings.iter().enumerate() {
                let id = interner.intern_hashed(u64::MAX, s, || Box::leak(Box::from(s.as_str())));
                assert_eq!(id.get() as usize, index + 1);
                assert_eq!(interner.resolve(id), s);
            }
        }
    }

    #[test]
    fn concurrent_collisions_preserve_shared_and_distinct_ids() {
        let interner = &StringInterner::new();
        let names = ["alpha", "beta", "gamma", "delta"];
        let start = Barrier::new(names.len());
        let intern = |name: &'static str| interner.intern_hashed(0, name, || name);

        thread::scope(|scope| {
            for name in names {
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    let shared = intern("shared");
                    let own = intern(name);
                    assert_eq!(interner.resolve(own), name);
                    assert_eq!(interner.resolve(shared), "shared");
                    assert_eq!(intern("shared"), shared);
                    assert_eq!(intern(name), own);
                });
            }
        });

        // Every worker interns the shared string first, so it occupies just the first slot.
        assert_eq!(intern("shared").get(), 1);
        let mut ids = names.map(|name| intern(name).get());
        ids.sort_unstable();
        assert_eq!(ids, [2, 3, 4, 5]);
    }
}
