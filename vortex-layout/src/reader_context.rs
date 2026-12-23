// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;

use vortex_session::registry::CachedId;
use vortex_session::registry::Id;
use vortex_utils::aliases::hash_map::HashMap;

static PASS_RELEASE: CachedId = CachedId::new("vortex.layout.pass_release");

/// Lets the readers of a reader tree free what they decode for a pass over their rows, such as
/// the values of a dictionary, once the pass is done.
///
/// Readers keep that state for later reads through the same tree until the release is enabled.
/// Clones share one state, so a scan can enable it for a tree that was built with a clone.
#[derive(Clone, Debug, Default)]
pub struct PassRelease(Arc<AtomicU8>);

/// How the passes of a scan build their splits, which decides how long a reader keeps what it
/// decoded for a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassSplits {
    /// Every split of a pass is built before any of them runs.
    UpFront,
    /// Splits are built one after another, while earlier ones run.
    InRowOrder,
}

impl PassRelease {
    /// Enables the release for every reader built with this handle.
    pub fn enable(&self, splits: PassSplits) {
        let state = match splits {
            PassSplits::UpFront => 1,
            PassSplits::InRowOrder => 2,
        };
        self.0.store(state, Ordering::Relaxed);
    }

    /// How the passes build their splits, once [`Self::enable`] was called on this handle or a
    /// clone of it.
    pub fn enabled(&self) -> Option<PassSplits> {
        match self.0.load(Ordering::Relaxed) {
            0 => None,
            1 => Some(PassSplits::UpFront),
            _ => Some(PassSplits::InRowOrder),
        }
    }
}

thread_local! {
    static BUILDING_SPLITS: Cell<bool> = const { Cell::new(false) };
}

/// While alive, marks the evaluations that readers build on this thread as built with their
/// splits, before any of the splits runs.
pub(crate) struct BuildingSplits {
    outer: bool,
}

impl BuildingSplits {
    pub(crate) fn enter() -> Self {
        Self {
            outer: BUILDING_SPLITS.replace(true),
        }
    }

    /// Whether this thread is building splits.
    pub(crate) fn active() -> bool {
        BUILDING_SPLITS.get()
    }
}

impl Drop for BuildingSplits {
    fn drop(&mut self) {
        BUILDING_SPLITS.set(self.outer);
    }
}

/// Per-reader-tree dependency context, threaded through [`crate::VTable::new_reader`].
///
/// Holds an [`Id`]-keyed registry of `Arc<dyn Any>` values. Ancestors publish via
/// [`Self::with`]; descendants retrieve via [`Self::get`]. This is a *read-only* channel
/// from the descendant's perspective — they can only consume what an ancestor chose to
/// publish.
///
/// [`Self::with`] returns a derived context that copies the existing map and inserts or
/// replaces one entry — original unchanged, so concurrent reader-tree constructions each
/// derive their own context without races. Contexts are cheap to clone via internal `Arc`
/// and can be captured by lazy children helpers.
#[derive(Clone, Default)]
pub struct LayoutReaderContext {
    values: Arc<HashMap<Id, Arc<dyn Any + Send + Sync>>>,
}

impl std::fmt::Debug for LayoutReaderContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutReaderContext")
            .field("ids", &self.values.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl LayoutReaderContext {
    /// Creates a new, empty context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a new context that publishes `value` under `id`.
    ///
    /// The original context is unchanged. If a value was already published under the
    /// same `id`, the new one replaces it in the returned context — so two ancestors
    /// using the same well-known static id give descendants "nearest ancestor wins".
    pub fn with<T: Any + Send + Sync>(&self, id: Id, value: Arc<T>) -> Self {
        let mut values = HashMap::clone(&self.values);
        values.insert(id, value);
        Self {
            values: Arc::new(values),
        }
    }

    /// Returns a context whose readers free their per-pass state once `release` is enabled.
    pub fn with_pass_release(&self, release: PassRelease) -> Self {
        self.with(*PASS_RELEASE, Arc::new(release))
    }

    /// The release handle published by [`Self::with_pass_release`], if any.
    pub fn pass_release(&self) -> Option<PassRelease> {
        self.get::<PassRelease>(*PASS_RELEASE)
            .map(|release| PassRelease::clone(&release))
    }

    /// Returns the value published under `id`, downcast to `T`. Returns `None` if no
    /// ancestor published under that id, or if the published value is not a `T`.
    pub fn get<T: Any + Send + Sync>(&self, id: Id) -> Option<Arc<T>> {
        self.values
            .get(&id)
            .and_then(|v| Arc::clone(v).downcast::<T>().ok())
    }
}
