// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression context for recursive compression.

use std::fmt;
use std::sync::Arc;

use vortex_error::VortexExpect;

use crate::compressor::NodeState;
use crate::compressor::ROOT_SCHEME_ID;
use crate::compressor::SharedState;
use crate::scheme::SchemeId;
use crate::scheme::SchemeState;
use crate::scheme::StateUpdate;
use crate::stats::GenerateStatsOptions;

// TODO(connor): Why is this 3??? This doesn't seem smart or adaptive.
/// Maximum cascade depth for compression.
pub const MAX_CASCADE: usize = 3;

/// Context passed through recursive compression calls.
///
/// Tracks the cascade history (which schemes and child indices have been applied in the current
/// chain) so the compressor can enforce exclusion rules and prevent cycles.
#[derive(Debug, Clone)]
pub struct CompressorContext {
    /// Whether the array being compressed is a subsample of the array the estimate is for.
    is_sample: bool,

    /// Whether we're compressing only to measure a ratio, with the output discarded.
    is_trial: bool,

    /// Whether this call is running inside speculative estimation (including whole-input trials
    /// whose output may still lose to another scheme).
    is_estimating: bool,

    /// Whether this call is replaying the node's previously winning scheme.
    is_replay: bool,

    /// Zero-based chunk index observed at the current node.
    chunk_index: u64,

    /// Identifier of the scheme currently being evaluated, if any.
    scheme_id: Option<SchemeId>,

    /// Per-node state previously committed by the scheme currently being evaluated, if any.
    scheme_state: Option<SchemeState>,

    /// Write-scoped global state previously committed for the scheme currently being evaluated.
    global_scheme_state: Option<SchemeState>,

    /// Write-scoped shared state handle for stateful compression, absent in stateless mode.
    shared: Option<Arc<SharedState>>,

    /// Per-node state handle for stateful compression, absent during trials or stateless mode.
    node: Option<Arc<NodeState>>,

    /// Remaining cascade depth allowed.
    allowed_cascading: usize,

    /// Merged stats options from all eligible schemes at this compression site.
    merged_stats_options: GenerateStatsOptions,

    // TODO(connor): Replace this with an `im::Vector`
    /// The cascade chain: `(scheme_id, child_index)` pairs from root to current depth.
    /// Used for self-exclusion, push rules ([`descendant_exclusions`]), and pull rules
    /// ([`ancestor_exclusions`]).
    ///
    /// [`descendant_exclusions`]: crate::scheme::Scheme::descendant_exclusions
    /// [`ancestor_exclusions`]: crate::scheme::Scheme::ancestor_exclusions
    cascade_history: Vec<(SchemeId, usize)>,
}

impl CompressorContext {
    /// Creates a new `CompressorContext`.
    ///
    /// This should **only** be created by the compressor.
    pub(crate) fn new() -> Self {
        Self {
            is_sample: false,
            is_trial: false,
            is_estimating: false,
            is_replay: false,
            chunk_index: 0,
            scheme_id: None,
            scheme_state: None,
            global_scheme_state: None,
            shared: None,
            node: None,
            allowed_cascading: MAX_CASCADE,
            merged_stats_options: GenerateStatsOptions::default(),
            cascade_history: Vec::new(),
        }
    }
}

impl CompressorContext {
    /// Whether the array being compressed is a subsample of the array the estimate is for.
    ///
    /// Schemes check this before drawing conclusions that hold only for a whole array, such as
    /// that it is constant or a sequence.
    pub fn is_sample(&self) -> bool {
        self.is_sample
    }

    /// Whether this compression only measures a ratio and its output is discarded.
    ///
    /// This holds for every subsample, and also for a whole array that is compressed to score a
    /// candidate whose output is not kept. Schemes check this to skip work that only pays off in
    /// the output that is kept, such as trying a candidate that itself runs nested trials.
    pub fn is_trial(&self) -> bool {
        self.is_trial
    }

    /// Whether this call is running inside speculative estimation (either a discarded trial or a
    /// whole-input estimate that has not yet won selection).
    pub(crate) fn is_estimating(&self) -> bool {
        self.is_trial || self.is_estimating
    }

    /// Whether this call is replaying the node's previously winning scheme.
    ///
    /// Stateful schemes (such as FSST) reuse their cached state when `is_replay()` is `true` and
    /// train fresh when challenged with `is_replay() == false`.
    pub fn is_replay(&self) -> bool {
        self.is_replay
    }

    /// Zero-based chunk index at this cascade node (`0` for stateless one-shot compression).
    ///
    /// Schemes that evaluate periodically (for example once every 60 chunks) can check this in
    /// [`Scheme::expected_compression_ratio`](crate::scheme::Scheme::expected_compression_ratio).
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
    }

    /// Borrows the per-node state previously committed by the current scheme via
    /// [`Encoded::with_state`](crate::scheme::Encoded::with_state), if present and of type `T`.
    pub fn state<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.scheme_state
            .as_ref()
            .and_then(|state| state.downcast_ref::<T>())
    }

    /// Borrows the write-scoped global state previously stored for the current scheme via
    /// [`Encoded::with_global_state`](crate::scheme::Encoded::with_global_state) or
    /// [`Self::get_or_init_global_state`], if present and of type `T`.
    ///
    /// Unlike [`Self::state`], which is isolated per column and cascade node, global state is
    /// shared across all columns within the same write scope and reset when a new write starts.
    pub fn global_state<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.global_scheme_state
            .as_ref()
            .and_then(|state| state.downcast_ref::<T>())
    }

    /// Returns the write-scoped global state for the current scheme as an [`Arc<T>`],
    /// initializing it once per write with `init` if absent.
    ///
    /// Use this for concurrent write-scoped resources shared across columns (such as a shared
    /// dictionary pool, memory/sampling budget, or cross-column counters). Returns `None` when
    /// running in stateless mode (no write scope attached) or when an incompatible type is already
    /// stored for this scheme.
    pub fn get_or_init_global_state<T: Send + Sync + 'static>(
        &self,
        init: impl FnOnce() -> T,
    ) -> Option<Arc<T>> {
        let shared = self.shared.as_ref()?;
        let scheme_id = self.scheme_id?;
        shared.get_or_init_scheme_state(scheme_id, init)
    }

    /// Returns the merged stats generation options for this compression site.
    pub fn merged_stats_options(&self) -> GenerateStatsOptions {
        self.merged_stats_options
    }

    /// Returns the cascade chain of `(scheme_id, child_index)` pairs.
    pub fn cascade_history(&self) -> &[(SchemeId, usize)] {
        &self.cascade_history
    }

    /// Returns a display wrapper for the current cascade ancestry.
    pub(crate) fn cascade_path(&self) -> impl fmt::Display + '_ {
        CascadePath(&self.cascade_history)
    }

    /// Returns the current cascade ancestry depth.
    pub(crate) fn cascade_depth(&self) -> usize {
        self.cascade_history.len()
    }

    /// Whether cascading is exhausted (no further cascade levels allowed).
    ///
    /// This should only be used in the implementation of a [`Scheme`](crate::scheme::Scheme) if the
    /// scheme knows that it's child _must_ be compressed for it to make any sense being chosen.
    pub fn finished_cascading(&self) -> bool {
        self.allowed_cascading == 0
    }

    /// Returns a context that disallows further cascading.
    pub fn as_leaf(mut self) -> Self {
        self.allowed_cascading = 0;
        self
    }

    /// Returns a context with the given stats options.
    pub(crate) fn with_merged_stats_options(mut self, opts: GenerateStatsOptions) -> Self {
        self.merged_stats_options = opts;
        self
    }

    /// Attaches a per-node state handle for stateful compression.
    pub(crate) fn with_node(mut self, node: Arc<NodeState>) -> Self {
        self.node = Some(node);
        self
    }

    /// Borrows the per-node state handle at this cascade position, if any.
    pub(crate) fn node(&self) -> Option<&Arc<NodeState>> {
        self.node.as_ref()
    }

    /// Attaches the write-scoped shared state handle.
    pub(crate) fn with_shared(mut self, shared: Arc<SharedState>) -> Self {
        self.shared = Some(shared);
        self
    }

    /// Borrows the write-scoped shared state handle, if any.
    pub(crate) fn shared(&self) -> Option<&Arc<SharedState>> {
        self.shared.as_ref()
    }

    /// Returns a context marked as replaying a scheme without fresh selection.
    pub(crate) fn with_replay(mut self) -> Self {
        self.is_replay = true;
        self
    }

    /// Sets the chunk index for this cascade node.
    pub(crate) fn with_chunk_index(mut self, chunk_index: u64) -> Self {
        self.chunk_index = chunk_index;
        self
    }

    /// Attaches the scheme being evaluated, with the per-node and write-scoped global state it
    /// committed earlier.
    pub(crate) fn with_scheme(mut self, scheme_id: SchemeId) -> Self {
        self.scheme_id = Some(scheme_id);
        self.scheme_state = self
            .node
            .as_ref()
            .and_then(|node| node.scheme_state(scheme_id));
        self.global_scheme_state = self
            .shared
            .as_ref()
            .and_then(|shared| shared.scheme_state(scheme_id));
        self
    }

    /// Commits the state updates of the winning `scheme_id` to this node and write scope.
    pub(crate) fn commit_state(&self, scheme_id: SchemeId, state: StateUpdate) {
        if let (Some(node), Some(state)) = (&self.node, state.node) {
            node.set_scheme_state(scheme_id, state);
        }

        if let (Some(shared), Some(state)) = (&self.shared, state.global) {
            shared.set_scheme_state(scheme_id, state);
        }
    }

    /// Returns a context marked as compressing a subsample, which is also a trial.
    pub fn with_sampling(mut self) -> Self {
        self.is_sample = true;
        self.with_trial()
    }

    /// Returns a context marked as a trial whose output is discarded.
    pub fn with_trial(mut self) -> Self {
        self.is_trial = true;
        self.is_estimating = true;
        self.is_replay = false;
        self.node = None;
        self
    }

    /// Marks this context as speculative estimation without setting `is_trial` or `is_sample`.
    pub(crate) fn with_estimating(mut self) -> Self {
        // The parent can retain its own state update. Its children must not
        // record winners or advance live plans before that choice is made.
        self.node = None;
        self.is_estimating = true;
        self
    }

    /// Returns a fresh root context for a structural child (such as a struct field or list
    /// element), preserving sampling/trial mode and write-scoped shared state while descending
    /// into the child's [`NodeState`].
    pub(crate) fn structural_child(&self, owner: SchemeId, index: usize) -> Self {
        Self {
            is_sample: self.is_sample,
            is_trial: self.is_trial,
            is_estimating: self.is_estimating,
            chunk_index: self.chunk_index,
            shared: self.shared.clone(),
            node: self.node.as_ref().map(|node| node.child(owner, index)),
            ..Self::new()
        }
    }

    /// Structural root context for list/listview metadata (offsets or sizes), preserving root
    /// exclusions while tracking state under its own child node.
    pub(crate) fn list_metadata(&self, index: usize) -> Self {
        let mut child = self.structural_child(ROOT_SCHEME_ID, index);
        child.cascade_history.push((ROOT_SCHEME_ID, index));
        child.allowed_cascading -= 1;
        child
    }

    /// Descends one level in the cascade, recording the current scheme and which child is
    /// being compressed.
    ///
    /// The `child_index` identifies which child of the scheme is being compressed (e.g. for
    /// Dict: values=0, codes=1).
    pub(crate) fn descend_with_scheme(mut self, id: SchemeId, child_index: usize) -> Self {
        self.allowed_cascading = self
            .allowed_cascading
            .checked_sub(1)
            .vortex_expect("cannot descend: cascade depth exhausted");
        self.is_replay = false;
        self.scheme_id = None;
        self.scheme_state = None;
        self.global_scheme_state = None;
        self.node = self.node.as_ref().map(|node| node.child(id, child_index));
        self.cascade_history.push((id, child_index));
        self
    }
}

/// Display wrapper for a cascade ancestry path.
struct CascadePath<'a>(&'a [(SchemeId, usize)]);

impl fmt::Display for CascadePath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("root");
        }

        for (index, (scheme_id, child_index)) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str(" > ")?;
            }

            if *scheme_id == ROOT_SCHEME_ID {
                write!(f, "root[{child_index}]")?;
            } else {
                write!(f, "{scheme_id}[{child_index}]")?;
            }
        }

        Ok(())
    }
}
