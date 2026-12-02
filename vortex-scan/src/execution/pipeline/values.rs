// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole values, such as dictionary values, kept between the scans that share them.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vortex_array::ArrayRef;
use vortex_array::CanonicalCache;

use crate::plan::PlanByPtr;
use crate::plan::PlanRef;

/// Values a plan produces over its whole domain whatever rows it is compiled for, kept for the
/// later scans that share this cache.
///
/// A dictionary's values are read whole by every reader of its codes, so readers sharing this
/// cache can reuse them across filters, projections, and splits. The caller controls its lifetime;
/// only whole values that a reader requested are retained.
///
/// The execution contexts of those scans share the cache's [`CanonicalCache`], so a kept value,
/// which the cache holds and so is shared, is canonicalized at most once however many of them need
/// it canonical, while kernels over its encoding still see it encoded.
#[derive(Clone, Default)]
pub struct ValueCache {
    values: Arc<Mutex<FxHashMap<PlanByPtr, ArrayRef>>>,
    canonical: CanonicalCache,
}

impl ValueCache {
    /// The values `plan` produced earlier.
    pub(crate) fn get(&self, plan: &PlanRef) -> Option<ArrayRef> {
        self.values.lock().get(&PlanByPtr(plan.clone())).cloned()
    }

    /// Records the values of `plan`, keeping the first when two race, and returns the kept values.
    pub(crate) fn insert(&self, plan: &PlanRef, values: ArrayRef) -> ArrayRef {
        self.values
            .lock()
            .entry(PlanByPtr(plan.clone()))
            .or_insert(values)
            .clone()
    }

    /// The canonical forms that the execution contexts of the scans sharing this cache share.
    pub(crate) fn canonical(&self) -> &CanonicalCache {
        &self.canonical
    }
}
