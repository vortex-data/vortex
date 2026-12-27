// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Configuration options for adaptive cross-chunk plan reuse.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::scheme::SchemeId;
use crate::scheme::SchemeState;

/// Options controlling cross-chunk plan reuse in [`CascadingCompressor`](crate::CascadingCompressor).
///
/// When enabled, each cascade node remembers its winning scheme and baseline compression ratio,
/// replaying that scheme directly on subsequent chunks until the achieved ratio drifts beyond
/// `max_ratio_deviation` or `challenge_after` replays have elapsed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanReuseOptions {
    /// Allowed reciprocal ratio deviation in `[0.0, 1.0)`.
    max_ratio_deviation: f64,
    /// Number of replays before challenging with a fresh selection, or `None` to challenge only on
    /// ratio drift.
    challenge_after: Option<usize>,
}

impl Default for PlanReuseOptions {
    fn default() -> Self {
        Self {
            max_ratio_deviation: 0.1,
            challenge_after: Some(8),
        }
    }
}

impl PlanReuseOptions {
    /// Sets the largest allowed reciprocal ratio deviation between a replayed ratio and the
    /// baseline ratio, in `[0.0, 1.0)`.
    ///
    /// A replayed ratio is accepted when it lies within `[baseline * (1 - d), baseline / (1 - d)]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `deviation` is outside `[0.0, 1.0)` (including `NaN`).
    pub fn with_max_ratio_deviation(mut self, deviation: f64) -> VortexResult<Self> {
        vortex_ensure!(
            (0.0..1.0).contains(&deviation),
            "max_ratio_deviation must be in [0, 1), got {deviation}"
        );
        self.max_ratio_deviation = deviation;
        Ok(self)
    }

    /// Sets the number of replays before challenging the active plan with a fresh selection, or
    /// `None` to challenge only on ratio drift. `Some(0)` challenges on every chunk while still
    /// attempting replay.
    pub fn with_challenge_after(mut self, replays: Option<usize>) -> Self {
        self.challenge_after = replays;
        self
    }

    /// Returns the configured maximum reciprocal ratio deviation.
    pub fn max_ratio_deviation(&self) -> f64 {
        self.max_ratio_deviation
    }

    /// Returns the configured challenge cadence, if any.
    pub fn challenge_after(&self) -> Option<usize> {
        self.challenge_after
    }
}

/// Returns `true` if `ratio` lies within `[baseline * (1 - max_deviation), baseline / (1 - max_deviation)]`.
pub(crate) fn ratio_within(ratio: f64, baseline: f64, max_deviation: f64) -> bool {
    let keep = 1.0 - max_deviation;
    ratio >= baseline * keep && ratio * keep <= baseline
}

/// Returns the compression ratio, which is infinite for an empty output.
pub(crate) fn compression_ratio(before_nbytes: u64, after_nbytes: u64) -> f64 {
    if after_nbytes == 0 {
        f64::INFINITY
    } else {
        before_nbytes as f64 / after_nbytes as f64
    }
}

/// Last winning scheme and baseline ratio recorded at a single cascade node.
#[derive(Debug, Clone)]
pub(crate) struct CachedPlan {
    /// Logical dtype this plan was selected for.
    pub(crate) dtype: DType,
    /// Scheme that last won at this node.
    pub(crate) winner: SchemeId,
    /// Baseline compression ratio (`before_nbytes / after_nbytes`).
    pub(crate) baseline_ratio: f64,
    /// State the winner was encoded with, if it [trains](crate::scheme::Scheme::train).
    pub(crate) state: Option<SchemeState>,
    /// Position of the first chunk that challenges the plan, or `None` to never challenge it.
    challenge_at: Option<u64>,
}

/// Identifies a child node by the scheme that owns it and the child's index.
type NodeKey = (SchemeId, usize);

/// What a column learned at one cascade node, with the nodes below it.
///
/// A chunk reads an immutable snapshot of this tree and reports [`NodeEvent`]s. Only
/// [`ColumnState::observe`] changes the tree, so the choices for a chunk depend on which outcomes
/// were observed before it was planned, and never on how chunks were scheduled.
#[derive(Debug, Clone, Default)]
pub(crate) struct NodeState {
    /// Cached winning scheme and ratio baseline, if any.
    plan: Option<CachedPlan>,
    /// Child node states.
    children: FxHashMap<NodeKey, Arc<NodeState>>,
}

impl NodeState {
    /// Returns the winning plan, if any.
    #[cfg(test)]
    pub(crate) fn plan(&self) -> Option<&CachedPlan> {
        self.plan.as_ref()
    }

    /// Returns the child state for `(owner, index)`, if a chunk has reported one.
    #[cfg(test)]
    pub(crate) fn child(&self, owner: SchemeId, index: usize) -> Option<&Arc<NodeState>> {
        self.children.get(&(owner, index))
    }

    /// Applies what one chunk reported at this node and below it. `next` is the position of the
    /// next chunk to plan.
    fn observe(self: &mut Arc<Self>, visit: &NodeVisit, next: u64, options: PlanReuseOptions) {
        let events = std::mem::take(&mut *visit.events.lock());
        let children = std::mem::take(&mut *visit.children.lock());
        if events.is_empty() && children.is_empty() {
            return;
        }

        let node = Arc::make_mut(self);
        for event in events {
            node.apply(event, visit.clock.position, next, options);
        }

        for (key, child) in children {
            node.children
                .entry(key)
                .or_default()
                .observe(&child, next, options);
        }
    }

    /// Applies one event of the chunk at `position`.
    fn apply(&mut self, event: NodeEvent, position: u64, next: u64, options: PlanReuseOptions) {
        match event {
            NodeEvent::Retrained {
                dtype,
                winner,
                state,
            } => {
                if let Some(plan) = &mut self.plan
                    && plan.winner == winner
                    && plan.dtype == dtype
                {
                    plan.state = Some(state);
                }
            }
            NodeEvent::Selected {
                dtype,
                winner,
                ratio,
                state,
            } => {
                // Chunks before `next` are already planned, so none of them can run the challenge.
                let challenge_at = options
                    .challenge_after
                    .map(|replays| (position + replays as u64 + 1).max(next));

                self.plan = Some(CachedPlan {
                    dtype,
                    winner,
                    baseline_ratio: ratio,
                    state,
                    challenge_at,
                });
            }
            NodeEvent::Cleared => self.plan = None,
        }
    }
}

/// What a chunk decided at a node, reported for later chunks of the column.
#[derive(Debug)]
pub(crate) enum NodeEvent {
    /// A replay of `winner` had to train again, because the saved state did not cover the chunk.
    Retrained {
        /// Dtype the node compressed.
        dtype: DType,
        /// The replayed scheme.
        winner: SchemeId,
        /// The state that replaces the saved one.
        state: SchemeState,
    },
    /// A selection picked `winner`, which may be the scheme that was replayed before.
    Selected {
        /// Dtype the node compressed.
        dtype: DType,
        /// The scheme that produced the accepted output.
        winner: SchemeId,
        /// The ratio that `winner` achieved on the whole chunk.
        ratio: f64,
        /// The state that `winner` encoded with, if it trains.
        state: Option<SchemeState>,
    },
    /// No scheme beat the input, so later chunks select without a replay attempt.
    Cleared,
}

/// Where a chunk stands in its column.
#[derive(Debug, Clone, Copy)]
struct ChunkClock {
    /// The position of the chunk among the chunks of its column.
    position: u64,
    /// The outcome of a chunk is visible to the chunk this many positions later.
    lag: u64,
}

/// One chunk's view of a node: the state it reads, and the events it reports.
///
/// The locks are private to one chunk, so they are never contended.
#[derive(Debug)]
pub(crate) struct NodeVisit {
    /// The state when the chunk was planned.
    state: Arc<NodeState>,
    /// The position of the chunk.
    clock: ChunkClock,
    /// What the chunk decided at this node.
    events: Mutex<Vec<NodeEvent>>,
    /// The visits of the nodes below this one.
    children: Mutex<FxHashMap<NodeKey, Arc<NodeVisit>>>,
}

impl NodeVisit {
    /// Creates a visit that has reported nothing.
    fn new(state: Arc<NodeState>, clock: ChunkClock) -> Arc<Self> {
        Arc::new(Self {
            state,
            clock,
            events: Mutex::new(Vec::new()),
            children: Mutex::new(FxHashMap::default()),
        })
    }

    /// Returns the plan that was active when the chunk was planned, if any.
    pub(crate) fn plan(&self) -> Option<&CachedPlan> {
        self.state.plan.as_ref()
    }

    /// Returns whether this chunk has to challenge `plan`.
    ///
    /// The chunks after a challenge are planned before its outcome is visible. They keep replaying,
    /// and only one chunk in each lag window runs the challenge.
    pub(crate) fn is_challenge_due(&self, plan: &CachedPlan) -> bool {
        plan.challenge_at.is_some_and(|at| {
            self.clock.position >= at && (self.clock.position - at).is_multiple_of(self.clock.lag)
        })
    }

    /// Reports `event` to later chunks.
    pub(crate) fn report(&self, event: NodeEvent) {
        self.events.lock().push(event);
    }

    /// Returns the visit of the child node `(owner, index)`, creating it lazily.
    pub(crate) fn child(&self, owner: SchemeId, index: usize) -> Arc<NodeVisit> {
        let key = (owner, index);
        Arc::clone(self.children.lock().entry(key).or_insert_with(|| {
            let state = self.state.children.get(&key).cloned().unwrap_or_default();
            NodeVisit::new(state, self.clock)
        }))
    }
}

/// The state of one column: the root node, and how many of its chunks were planned.
#[derive(Debug, Clone, Default)]
pub(crate) struct ColumnState {
    /// The state at the root of the cascade.
    root: Arc<NodeState>,
    /// The position of the next chunk to plan.
    next: u64,
}

impl ColumnState {
    /// Returns the state at the root of the cascade.
    #[cfg(test)]
    pub(crate) fn root(&self) -> &Arc<NodeState> {
        &self.root
    }

    /// Returns how many chunks were planned.
    pub(super) fn planned(&self) -> u64 {
        self.next
    }

    /// Plans the next chunk against a snapshot of the current state.
    pub(crate) fn plan(&mut self, lag: u64) -> Arc<NodeVisit> {
        let clock = ChunkClock {
            position: self.next,
            lag,
        };
        self.next += 1;
        NodeVisit::new(Arc::clone(&self.root), clock)
    }

    /// Applies what the chunk of `visit` reported.
    pub(crate) fn observe(&mut self, visit: &NodeVisit, options: PlanReuseOptions) {
        self.root.observe(visit, self.next, options);
    }
}

#[cfg(test)]
#[path = "plan_reuse_tests.rs"]
mod tests;
