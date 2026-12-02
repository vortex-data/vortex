// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Canonical forms memoized across executions.

use std::fmt;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayRef;
use crate::array::WeakArrayRef;

/// The fewest entries at which inserting prunes the entries of dropped arrays.
const MIN_PRUNE_LEN: usize = 64;

/// The canonical forms of shared arrays that executions with one
/// [`ExecutionCtx`](crate::ExecutionCtx), or with contexts given the same cache, computed.
///
/// Execution reuses the canonical form of an array it reaches that another owner also holds, such
/// as one array under several references of an expression, or values a caller keeps for several
/// executions, and stores it after computing it. Arrays are matched by identity. An array held
/// once is never stored, since nothing else can reach it again. Execute-parent kernels still see
/// a shared array in its own encoding before it is canonicalized, so a kernel that works on that
/// encoding runs instead.
///
/// An entry does not keep its array alive, only its canonical form, and ends when the array is
/// dropped. Inserting prunes ended entries once the cache has doubled since it last pruned, so
/// ended entries hold at most as many canonical forms as live ones, plus a small constant.
///
/// Execution does not hold the cache's lock while it computes an entry, so two executions that
/// reach the same uncomputed array at once both compute it, and the first result stored is kept.
#[derive(Clone, Default)]
pub struct CanonicalCache(Arc<Mutex<Entries>>);

#[derive(Default)]
struct Entries {
    /// By the address of the array, which the entry's weak reference reserves.
    entries: HashMap<usize, Entry>,
    /// The number of entries at which inserting prunes the ended ones.
    prune_at: usize,
}

struct Entry {
    array: WeakArrayRef,
    canonical: ArrayRef,
}

impl CanonicalCache {
    /// The canonical form of `array`, if an execution with this cache computed it.
    pub fn get(&self, array: &ArrayRef) -> Option<ArrayRef> {
        self.0
            .lock()
            .entries
            .get(&array.addr())
            .map(|entry| entry.canonical.clone())
    }

    /// Stores `canonical` as the canonical form of `array`, unless one is stored.
    pub(crate) fn insert(&self, array: &ArrayRef, canonical: ArrayRef) {
        let mut entries = self.0.lock();
        if entries.entries.len() >= entries.prune_at.max(MIN_PRUNE_LEN) {
            entries.entries.retain(|_, entry| entry.array.is_alive());
            entries.prune_at = entries.entries.len() * 2;
        }
        entries
            .entries
            .entry(array.addr())
            .or_insert_with(|| Entry {
                array: array.downgrade(),
                canonical,
            });
    }

    /// The number of entries, including those whose array was dropped and that are not yet
    /// pruned.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.lock().entries.len()
    }
}

impl fmt::Debug for CanonicalCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanonicalCache")
            .field("entries", &self.0.lock().entries.len())
            .finish()
    }
}
