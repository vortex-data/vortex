// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-node compression plan tree, history snapshots, and isolated attempt recording.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::ROOT_SCHEME_ID;
use crate::scheme::SchemeId;
use crate::scheme::SchemeState;
use crate::scheme::StateUpdate;

/// The decision recorded at one cascade node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// The node was encoded with this scheme.
    Scheme(SchemeId),
    /// No scheme beat the canonical array.
    Unchanged,
}

/// A recorded decision, its measured compression ratio, and state/baseline merge flags.
#[derive(Debug, Clone)]
pub(crate) struct Planned {
    /// Winning decision at this node.
    pub(crate) decision: Decision,
    /// Compression ratio achieved by `decision`.
    pub(crate) ratio: f64,
    /// If `true`, preserve the previously committed scheme state rather than overwriting it.
    pub(crate) state_inherited: bool,
    /// This node chose a replacement relative to its snapshot. Keep this flag on each
    /// decision so later replacements in a batch survive earlier changes to the same field.
    replanned: bool,
    /// If `true`, refresh the node's baseline ratio and reset its replay counter to zero.
    pub(crate) reset_baseline: bool,
}

/// Per-scheme state and child plans retained at a single cascade node.
#[derive(Debug, Clone, Default)]
struct SchemeMemory {
    /// Immutable state supplied by the scheme via [`Encoded::with_state`].
    ///
    /// [`Encoded::with_state`]: crate::scheme::Encoded::with_state
    state: Option<SchemeState>,
    /// Learned child plans keyed by child slot index.
    children: FxHashMap<usize, Arc<CompressionPlan>>,
}

/// A node in the stateful compressor's learned decision and state tree.
#[derive(Debug, Clone, Default)]
pub(crate) struct CompressionPlan {
    /// Monotonic local generation incremented whenever a node replans.
    revision: u64,
    /// Most recently committed decision at this node.
    pub(crate) selected: Option<Planned>,
    /// Number of consecutive replays since the baseline at this node was set or challenged.
    replays: usize,
    /// Per-scheme state and child trees retained at this node.
    schemes: FxHashMap<SchemeId, SchemeMemory>,
}

impl CompressionPlan {
    /// Returns the active decision at this node, if any.
    pub(crate) fn root_decision(&self) -> Option<Decision> {
        self.selected.as_ref().map(|p| p.decision)
    }

    /// Returns the active winning scheme at this node, if any.
    pub(crate) fn root_scheme(&self) -> Option<SchemeId> {
        match self.root_decision()? {
            Decision::Scheme(id) if id != ROOT_SCHEME_ID => Some(id),
            _ => None,
        }
    }

    /// Returns the number of replays since the last baseline update at this node.
    pub(crate) fn replays(&self) -> usize {
        self.replays
    }

    /// Merges a recorded subtree into this committed plan in chunk reservation order.
    pub(crate) fn merge(&mut self, incoming: Self, parent_replanned: bool) {
        let Some(selected) = incoming.selected else {
            return;
        };
        // Only replays can be stale. Apply independent replacements in reservation order.
        let replaced = parent_replanned || selected.replanned;
        if !replaced && incoming.revision < self.revision {
            return;
        }
        let is_replan = replaced
            || incoming.revision != self.revision
            || self.root_decision() != Some(selected.decision);

        if is_replan {
            self.revision = incoming.revision.max(self.revision.saturating_add(1));
            self.selected = Some(selected.clone());
            self.replays = 0;
        } else if selected.reset_baseline {
            if let Some(current) = &mut self.selected {
                current.ratio = selected.ratio;
            }
            self.replays = 0;
        } else if self.root_scheme().is_some() {
            self.replays = self.replays.saturating_add(1);
        }

        for (id, update) in incoming.schemes {
            let memory = self.schemes.entry(id).or_default();
            if !selected.state_inherited {
                memory.state = update.state;
            }
            for (index, child) in update.children {
                if let Some(previous) = memory.children.get_mut(&index) {
                    Arc::make_mut(previous).merge(Arc::unwrap_or_clone(child), is_replan);
                } else {
                    memory.children.insert(index, child);
                }
            }
        }
    }
}

/// Returns `true` if `ratio` lies within `[baseline * (1 - max_deviation), baseline / (1 - max_deviation)]`.
pub(crate) fn ratio_within(ratio: f64, baseline: f64, max_deviation: f64) -> bool {
    let keep = 1.0 - max_deviation;
    ratio >= baseline * keep && ratio * keep <= baseline
}

/// Read-only view of committed history at the current cascade node.
///
/// Exposed to [`SelectionPolicy::select`](crate::SelectionPolicy::select) via
/// [`SchemeSelector::history`](crate::SchemeSelector::history).
#[derive(Debug, Clone)]
pub struct NodeHistory {
    /// Zero-based deterministic chunk index within the [`StatefulCompressor`](crate::StatefulCompressor).
    chunk_index: u64,
    /// Committed plan snapshot at this node, if any.
    snapshot: Option<Arc<CompressionPlan>>,
    /// Deterministic offset within a parallel batch so `replays()` advances per job.
    replays_offset: usize,
}

impl NodeHistory {
    /// Returns an empty history for stateless one-shot compression.
    pub(crate) fn empty(chunk_index: u64) -> Self {
        Self {
            chunk_index,
            snapshot: None,
            replays_offset: 0,
        }
    }

    /// Returns the deterministic zero-based chunk index within the stateful compressor.
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
    }

    /// Returns the scheme that last won at this cascade node, if any.
    pub fn last_winner(&self) -> Option<SchemeId> {
        self.snapshot.as_deref()?.root_scheme()
    }

    /// Returns the baseline compression ratio recorded at this node, if any.
    pub fn baseline_ratio(&self) -> Option<f64> {
        self.snapshot.as_deref()?.selected.as_ref().map(|p| p.ratio)
    }

    /// Returns the number of replays since the last baseline update at this node.
    pub fn replays(&self) -> usize {
        self.snapshot
            .as_deref()
            .filter(|node| node.root_scheme().is_some())
            .map_or(0, |node| node.replays.saturating_add(self.replays_offset))
    }

    /// Returns whether `scheme` currently has saved state at this node.
    pub fn has_state(&self, scheme: SchemeId) -> bool {
        self.snapshot
            .as_deref()
            .and_then(|node| node.schemes.get(&scheme))
            .is_some_and(|memory| memory.state.is_some())
    }

    /// Returns `true` if `ratio` is within `max_deviation` of [`Self::baseline_ratio`].
    ///
    /// Returns `false` when no baseline ratio has been recorded yet.
    pub fn ratio_within(&self, ratio: f64, max_deviation: f64) -> bool {
        self.baseline_ratio()
            .is_some_and(|baseline| ratio_within(ratio, baseline, max_deviation))
    }
}

/// Read-only summary of a [`StatefulCompressor`](crate::StatefulCompressor)'s committed progress.
///
/// Used to size the next snapshot window independently of worker count.
#[derive(Debug, Clone, Copy)]
pub struct StreamHistory {
    /// Total chunks committed so far.
    chunks_committed: u64,
    /// Whether any reusable plan has been established.
    has_plan: bool,
    /// Current root-level winning scheme, if any.
    root_winner: Option<SchemeId>,
    /// Replays since the last baseline update at the root node.
    replays: usize,
}

impl StreamHistory {
    /// Creates a summary from committed stream state.
    pub(crate) fn new(chunks_committed: u64, plan: Option<&CompressionPlan>) -> Self {
        Self {
            chunks_committed,
            has_plan: plan.is_some(),
            root_winner: plan.and_then(CompressionPlan::root_scheme),
            replays: plan.map_or(0, CompressionPlan::replays),
        }
    }

    /// Total chunks committed to the compressor so far.
    pub fn chunks_committed(&self) -> u64 {
        self.chunks_committed
    }

    /// Whether a previous chunk established a reusable plan.
    pub fn has_plan(&self) -> bool {
        self.has_plan
    }

    /// Current root-level winning scheme, if any.
    pub fn root_winner(&self) -> Option<SchemeId> {
        self.root_winner
    }

    /// Replays since the last baseline update at the root node.
    pub fn replays(&self) -> usize {
        self.replays
    }
}

/// Mutable tentative recording attached to a [`NodeRecorder`].
#[derive(Debug, Default)]
struct NodeRecording {
    /// Explicitly accepted leaf recording from [`SchemeSelector`](crate::SchemeSelector).
    explicit: Option<CompressionPlan>,
    /// Child recorders created while descending into structural containers or scheme children.
    children: FxHashMap<(SchemeId, usize), Arc<NodeRecorder>>,
}

/// Recording handle for a single cascade position during one chunk compression.
#[derive(Debug)]
pub(crate) struct NodeRecorder {
    /// Committed plan snapshot at this position, if any.
    replay: Option<Arc<CompressionPlan>>,
    /// Batch job offset for deterministic `replays()` during parallel batches.
    replays_offset: usize,
    /// Whether this recorder is at the root of the compressed chunk.
    is_root: bool,
    /// Recorded winner or structural children.
    recorded: Mutex<NodeRecording>,
}

impl NodeRecorder {
    /// Creates a root recorder for one chunk compression.
    pub(crate) fn new_root(replay: Option<Arc<CompressionPlan>>, replays_offset: usize) -> Self {
        Self {
            replay,
            replays_offset,
            is_root: true,
            recorded: Mutex::default(),
        }
    }

    /// Creates an isolated recorder for a single candidate attempt at this position.
    pub(crate) fn for_attempt(&self) -> Arc<Self> {
        Arc::new(Self {
            replay: self.replay.clone(),
            replays_offset: self.replays_offset,
            is_root: self.is_root,
            recorded: Mutex::default(),
        })
    }

    /// Whether this node is the chunk root.
    pub(crate) fn is_root(&self) -> bool {
        self.is_root
    }

    /// Returns a read-only [`NodeHistory`] for `chunk_index`.
    pub(crate) fn history(&self, chunk_index: u64) -> NodeHistory {
        NodeHistory {
            chunk_index,
            snapshot: self.replay.clone(),
            replays_offset: self.replays_offset,
        }
    }

    /// Borrows `scheme`'s saved state at this node.
    ///
    /// In debug builds, asserts that a stored state matches the requested type `T`.
    pub(crate) fn state<T: Send + Sync + 'static>(&self, scheme: SchemeId) -> Option<&T> {
        let state = self.replay.as_ref()?.schemes.get(&scheme)?.state.as_ref()?;
        debug_assert!(
            state.is::<T>(),
            "scheme {scheme} stored state of a different type than requested ({})",
            std::any::type_name::<T>()
        );
        state.downcast_ref()
    }

    /// Descends into child `(scheme, index)`, attaching a child recorder to `self`.
    pub(crate) fn child(&self, scheme: SchemeId, index: usize) -> Arc<Self> {
        let replay = self
            .replay
            .as_ref()
            .and_then(|node| node.schemes.get(&scheme))
            .and_then(|memory| memory.children.get(&index))
            .cloned();
        let child = Arc::new(Self {
            replay,
            replays_offset: self.replays_offset,
            is_root: false,
            recorded: Mutex::default(),
        });
        self.recorded
            .lock()
            .children
            .insert((scheme, index), Arc::clone(&child));
        child
    }

    /// Records the winning leaf decision chosen by a [`SelectionPolicy`](crate::SelectionPolicy).
    pub(crate) fn set_explicit(&self, plan: CompressionPlan) {
        self.recorded.lock().explicit = Some(plan);
    }

    /// Consumes an isolated attempt recorder and builds its [`CompressionPlan`].
    pub(crate) fn into_attempt_recorded(
        self,
        decision: Decision,
        ratio: f64,
        used_state: bool,
        state_update: StateUpdate,
        reset_baseline: bool,
        replanned: bool,
    ) -> CompressionPlan {
        let recording = self.recorded.into_inner();
        let state_inherited = used_state && matches!(state_update, StateUpdate::Keep);
        let state = match state_update {
            StateUpdate::Keep if state_inherited => match decision {
                Decision::Scheme(id) => self
                    .replay
                    .as_ref()
                    .and_then(|plan| plan.schemes.get(&id))
                    .and_then(|memory| memory.state.clone()),
                Decision::Unchanged => None,
            },
            StateUpdate::Set(state) => Some(state),
            StateUpdate::Keep => None,
        };

        let mut plan = CompressionPlan::default();
        if let Decision::Scheme(id) = decision {
            let mut memory = SchemeMemory {
                state,
                children: FxHashMap::default(),
            };
            for ((owner, index), child) in recording.children {
                if owner != id {
                    continue;
                }
                if let Some(child) = Arc::into_inner(child) {
                    let child = child.into_recorded();
                    if child.selected.is_some() {
                        memory.children.insert(index, Arc::new(child));
                    }
                }
            }
            plan.schemes.insert(id, memory);
        }

        let previous_revision = self.replay.as_ref().map_or(0, |node| node.revision);
        plan.revision = previous_revision.saturating_add(u64::from(replanned));
        plan.selected = Some(Planned {
            decision,
            ratio,
            state_inherited,
            replanned,
            reset_baseline,
        });

        plan
    }

    /// Consumes this recorder after traversal completes.
    pub(crate) fn into_recorded(self) -> CompressionPlan {
        let recording = self.recorded.into_inner();
        if let Some(explicit) = recording.explicit {
            return explicit;
        }

        let mut memory = SchemeMemory::default();
        for ((owner, index), child) in recording.children {
            if owner != ROOT_SCHEME_ID {
                continue;
            }
            if let Some(child) = Arc::into_inner(child) {
                let child = child.into_recorded();
                if child.selected.is_some() {
                    memory.children.insert(index, Arc::new(child));
                }
            }
        }
        if memory.children.is_empty() {
            return CompressionPlan::default();
        }

        let mut plan = CompressionPlan {
            revision: self.replay.as_ref().map_or(0, |node| node.revision),
            selected: Some(Planned {
                decision: Decision::Scheme(ROOT_SCHEME_ID),
                ratio: 1.0,
                state_inherited: true,
                // A structural node never chooses a scheme. Each field's revision
                // rejects its own stale replays without invalidating sibling updates.
                replanned: false,
                reset_baseline: false,
            }),
            replays: 0,
            schemes: FxHashMap::default(),
        };
        plan.schemes.insert(ROOT_SCHEME_ID, memory);
        plan
    }
}
