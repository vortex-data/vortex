// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression context for recursive compression.

use std::fmt;
use std::sync::Arc;

use vortex_error::VortexExpect;

use crate::SelectionPolicy;
use crate::compressor::InitialStates;
use crate::compressor::ROOT_SCHEME_ID;
use crate::compressor::plan::NodeRecorder;
use crate::scheme::SchemeId;
use crate::stats::GenerateStatsOptions;

/// Controls whether a scheme attempt may read its previously committed state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayMode {
    /// Fresh selection or training: [`CompressorContext::previous_state`] returns `None`.
    Fresh,
    /// Replaying `scheme`: [`CompressorContext::previous_state`] borrows `scheme`'s saved state.
    Replay(SchemeId),
}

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

    /// Recording node for the current cascade position, if compressing inside a
    /// [`StatefulCompressor`](crate::StatefulCompressor).
    node: Option<Arc<NodeRecorder>>,

    /// Whether the current attempt may consult saved scheme state.
    replay_mode: ReplayMode,

    /// Deterministic zero-based chunk index within the stateful compressor (0 for one-shot).
    chunk_index: u64,

    /// Caller-provided configuration, also available during estimation.
    initial_states: Option<InitialStates>,

    /// Scheme whose configured initial state is suppressed during a fresh challenge so it trains
    /// anew against drifted data.
    skip_initial_for: Option<SchemeId>,

    /// Optional per-child [`SelectionPolicy`] attached by the parent scheme's [`Child`].
    ///
    /// [`Child`]: crate::scheme::Child
    selection_policy: Option<Arc<dyn SelectionPolicy>>,
}

impl CompressorContext {
    /// Creates a new `CompressorContext`.
    ///
    /// This should **only** be created by the compressor.
    pub(crate) fn new() -> Self {
        Self {
            is_sample: false,
            is_trial: false,
            allowed_cascading: MAX_CASCADE,
            merged_stats_options: GenerateStatsOptions::default(),
            cascade_history: Vec::new(),
            node: None,
            replay_mode: ReplayMode::Fresh,
            chunk_index: 0,
            initial_states: None,
            skip_initial_for: None,
            selection_policy: None,
        }
    }

    /// Attaches a root recording node and deterministic `chunk_index` for stateful compression.
    pub(crate) fn with_node(mut self, node: Arc<NodeRecorder>, chunk_index: u64) -> Self {
        self.node = Some(node);
        self.chunk_index = chunk_index;
        self.replay_mode = ReplayMode::Fresh;
        self
    }

    /// Configures a context for one isolated candidate attempt.
    pub(crate) fn for_attempt(
        mut self,
        node: Option<Arc<NodeRecorder>>,
        replay_mode: ReplayMode,
    ) -> Self {
        self.node = node;
        self.replay_mode = replay_mode;
        self.selection_policy = None;
        self
    }

    /// Attaches the current compressor's immutable configuration to this selection.
    pub(crate) fn with_initial_states(mut self, states: Option<InitialStates>) -> Self {
        self.initial_states = states;
        self
    }

    /// Suppresses [`Self::initial_state`] for `scheme` while running a fresh challenge so the
    /// active scheme retrains against drifted data instead of repeating its seed.
    pub(crate) fn with_skip_initial_for(mut self, scheme: Option<SchemeId>) -> Self {
        self.skip_initial_for = scheme;
        self
    }

    /// Attaches an optional child-level [`SelectionPolicy`] override.
    pub(crate) fn with_selection_policy(
        mut self,
        policy: Option<Arc<dyn SelectionPolicy>>,
    ) -> Self {
        self.selection_policy = policy;
        self
    }

    /// Returns the child-level [`SelectionPolicy`] override at this node, if any.
    pub(crate) fn selection_policy(&self) -> Option<&Arc<dyn SelectionPolicy>> {
        self.selection_policy.as_ref()
    }

    /// Returns the recording node at this cascade position, if any.
    pub(crate) fn node(&self) -> Option<&NodeRecorder> {
        self.node.as_deref()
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

    /// Borrows the value configured by
    /// [`CascadingCompressor::with_initial_state`](crate::CascadingCompressor::with_initial_state).
    ///
    /// Returns `None` when absent or when suppressed during a fresh drift challenge for the
    /// active scheme. In debug builds, panics if state was configured for `scheme` under a
    /// different type `T`.
    pub fn initial_state<T: Send + Sync + 'static>(&self, scheme: SchemeId) -> Option<&T> {
        if self.skip_initial_for == Some(scheme) {
            return None;
        }
        let state = self.initial_states.as_ref()?.get(&scheme)?;
        debug_assert!(
            state.is::<T>(),
            "scheme {scheme} configured initial state of a different type than requested ({})",
            std::any::type_name::<T>()
        );
        state.downcast_ref()
    }

    /// Borrows this scheme's last committed state at the current cascade node.
    ///
    /// Returns `None` during fresh training, trials, sampling, stateless compression, or when no
    /// state has been saved. Concurrent chunks in one snapshot window observe the same immutable
    /// snapshot.
    /// In debug builds, panics if state was saved for this scheme under a different type `T`.
    pub fn previous_state<T: Send + Sync + 'static>(&self) -> Option<&T> {
        let ReplayMode::Replay(scheme) = self.replay_mode else {
            return None;
        };
        self.node()?.state(scheme)
    }

    /// Whether the compressor may retain state attached to [`Encoded::with_state`].
    ///
    /// Schemes can check this to skip preparing extra state during one-shot compression, trials,
    /// or subsampling.
    ///
    /// [`Encoded::with_state`]: crate::scheme::Encoded::with_state
    pub fn is_recording(&self) -> bool {
        self.node.is_some()
    }

    /// Whether this call is replaying a scheme with access to its saved state.
    pub fn is_replay(&self) -> bool {
        matches!(self.replay_mode, ReplayMode::Replay(_))
    }

    /// Deterministic zero-based chunk index within the [`StatefulCompressor`](crate::StatefulCompressor),
    /// or `0` for stateless one-shot compression.
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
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

    /// Returns a context marked as compressing a subsample, which is also a trial.
    pub fn with_sampling(mut self) -> Self {
        self.is_sample = true;
        self.with_trial()
    }

    /// Returns a context marked as a trial whose output is discarded.
    pub fn with_trial(mut self) -> Self {
        self.is_trial = true;
        self.node = None;
        self.replay_mode = ReplayMode::Fresh;
        self.selection_policy = None;
        self
    }

    /// Returns a fresh cascade root context for a structural child (e.g. a struct field or list
    /// element), keeping its own recording node, chunk index, and configured initial states.
    pub(crate) fn structural_child(&self, owner: SchemeId, index: usize) -> Self {
        let mut child = Self {
            is_sample: self.is_sample,
            is_trial: self.is_trial,
            chunk_index: self.chunk_index,
            initial_states: self.initial_states.clone(),
            ..Self::new()
        };
        if let Some(node) = self.node() {
            child.node = Some(node.child(owner, index));
        }
        child
    }

    /// Structural root context for list/listview metadata (offsets or sizes), preserving root
    /// exclusions while recording under a dedicated child node.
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
        self.skip_initial_for = None;
        self.replay_mode = ReplayMode::Fresh;
        self.selection_policy = None;
        self.node = self
            .node
            .as_ref()
            .map(|parent| parent.child(id, child_index));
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
