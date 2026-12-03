// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Canonical forms of explicitly registered arrays, shared between execution contexts.

use std::fmt;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayRef;
use crate::array::WeakArrayRef;

/// The fewest entries at which registering prunes the entries of dropped arrays.
const MIN_PRUNE_LEN: usize = 64;

/// A slot for the canonical form of each array registered with it, filled by the first execution
/// that canonicalizes the array with an [`ExecutionCtx`](crate::ExecutionCtx) carrying these
/// slots.
///
/// An owner that hands one array to many executions, such as a scan handing dictionary values to
/// every batch of every split, registers it so those executions decode it once between them.
/// Only registered arrays have a slot: execution never admits an array on its own.
///
/// Execution reuses a filled slot only once the parent waiting for the array has had its
/// execute-parent kernels offered the array in its own encoding, so a kernel over that encoding
/// still runs instead.
///
/// Arrays are matched by identity. A slot does not keep its array alive, only its canonical form,
/// and its entry is pruned once the array is dropped. Execution holds no lock while it decodes, so
/// two executions that reach an empty slot at once both decode it and the first to finish fills
/// it.
#[derive(Clone, Default)]
pub struct CanonicalSlots(Arc<Mutex<Entries>>);

#[derive(Default)]
struct Entries {
    /// By the address of the array, which the entry's weak reference reserves.
    entries: HashMap<usize, Entry>,
    /// The number of entries at which registering prunes those of dropped arrays.
    prune_at: usize,
}

struct Entry {
    array: WeakArrayRef,
    canonical: Option<ArrayRef>,
}

/// What a [`CanonicalSlots`] holds for one array.
pub(crate) enum Slot {
    /// The array was not registered.
    Unregistered,
    /// The array was registered, and no execution has canonicalized it yet.
    Empty,
    /// The canonical form of the array.
    Filled(ArrayRef),
}

impl CanonicalSlots {
    /// Gives `array` a slot, so executions with contexts carrying these slots canonicalize it
    /// once between them. Registering an array again keeps its slot.
    pub fn register(&self, array: &ArrayRef) {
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
                canonical: None,
            });
    }

    /// Whether `array` has a slot.
    pub fn is_registered(&self, array: &ArrayRef) -> bool {
        array.has_weak_refs() && self.0.lock().entries.contains_key(&array.addr())
    }

    /// The canonical form of `array`, once an execution filled its slot.
    pub fn get(&self, array: &ArrayRef) -> Option<ArrayRef> {
        match self.slot(array) {
            Slot::Filled(canonical) => Some(canonical),
            Slot::Unregistered | Slot::Empty => None,
        }
    }

    /// The slot of `array`.
    pub(crate) fn slot(&self, array: &ArrayRef) -> Slot {
        // Registering takes a weak reference, so an array without one has no slot here.
        if !array.has_weak_refs() {
            return Slot::Unregistered;
        }
        match self.0.lock().entries.get(&array.addr()) {
            None => Slot::Unregistered,
            Some(Entry {
                canonical: None, ..
            }) => Slot::Empty,
            Some(Entry {
                canonical: Some(canonical),
                ..
            }) => Slot::Filled(canonical.clone()),
        }
    }

    /// Fills the slot of `array` with `canonical`, unless it is filled already or `array` is not
    /// registered.
    pub(crate) fn fill(&self, array: &ArrayRef, canonical: ArrayRef) {
        if let Some(entry) = self.0.lock().entries.get_mut(&array.addr()) {
            entry.canonical.get_or_insert(canonical);
        }
    }

    /// The number of entries, including those whose array was dropped and that are not yet
    /// pruned.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.lock().entries.len()
    }
}

impl fmt::Debug for CanonicalSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanonicalSlots")
            .field("entries", &self.0.lock().entries.len())
            .finish()
    }
}
