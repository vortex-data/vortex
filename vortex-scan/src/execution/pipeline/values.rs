// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole values, such as dictionary values, kept between the scans that share them.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vortex_array::ArrayRef;
use vortex_array::CanonicalSlots;

use crate::plan::PlanByPtr;
use crate::plan::PlanRef;

/// Values a plan produces over its whole domain whatever rows it is compiled for, kept for the
/// later scans that share this cache.
///
/// A dictionary's values are read whole by every reader of its codes, so readers sharing this
/// cache can reuse them across filters, projections, and splits. The caller controls its lifetime;
/// only whole values that a reader requested are retained.
///
/// Kept values stay in their own encoding and are registered with the cache's
/// [`CanonicalSlots`]. Every execution context of the scans sharing this cache, and of the engines
/// executing their batches, carries those slots, so a kernel over the values' encoding still runs
/// on them, and whatever needs them canonical decodes them once between all of them.
#[derive(Clone, Default)]
pub struct ValueCache {
    values: Arc<Mutex<FxHashMap<PlanByPtr, ArrayRef>>>,
    slots: CanonicalSlots,
}

impl ValueCache {
    /// The values `plan` produced earlier.
    pub(crate) fn get(&self, plan: &PlanRef) -> Option<ArrayRef> {
        self.values.lock().get(&PlanByPtr(plan.clone())).cloned()
    }

    /// Records the values of `plan`, keeping the first when two race, and returns the kept
    /// values, registered with [`canonical_slots`](Self::canonical_slots).
    pub(crate) fn insert(&self, plan: &PlanRef, values: ArrayRef) -> ArrayRef {
        let kept = self
            .values
            .lock()
            .entry(PlanByPtr(plan.clone()))
            .or_insert(values)
            .clone();
        self.slots.register(&kept);
        kept
    }

    /// The slots that canonicalize each kept value once.
    pub fn canonical_slots(&self) -> &CanonicalSlots {
        &self.slots
    }
}
