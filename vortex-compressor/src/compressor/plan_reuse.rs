// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Configuration options for adaptive cross-chunk plan reuse.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::contest::Contest;
use super::contest::ContestRound;
use super::profile::SampleShape;
use super::select::Quote;
use crate::scheme::SchemeId;
use crate::scheme::SchemeState;

/// Options controlling cross-chunk plan reuse in [`CascadingCompressor`](crate::CascadingCompressor).
///
/// When enabled, each cascade node remembers its winning scheme and baseline compression ratio,
/// replaying that scheme directly on subsequent chunks until the achieved ratio drifts beyond
/// `max_ratio_deviation` or the data in a sample looks different.
///
/// A scheme that lost rests for `challenge_after` chunks. It then competes with the winner again,
/// and rests twice as long each time it loses, up to `max_rest`. A narrow loss does not lengthen the
/// rest. A scheme can ask for a longer rest with [`EstimateVerdict::SkipFor`]. When the data changes,
/// every scheme competes again.
///
/// [`EstimateVerdict::SkipFor`]: crate::scheme::EstimateVerdict::SkipFor
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanReuseOptions {
    /// Allowed reciprocal ratio deviation in `[0.0, 1.0)`.
    max_ratio_deviation: f64,
    /// Number of chunks that a scheme rests after its first loss, or `None` to try it again only
    /// when the data changes.
    challenge_after: Option<usize>,
    /// The longest rest that repeated losses lead to, in chunks.
    max_rest: usize,
}

impl Default for PlanReuseOptions {
    fn default() -> Self {
        Self {
            max_ratio_deviation: 0.1,
            challenge_after: Some(8),
            max_rest: 64,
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

    /// Sets the number of chunks that a scheme rests after its first loss, or `None` to try it again
    /// only when the data changes. `Some(0)` tries every scheme on every chunk while still
    /// attempting replay.
    pub fn with_challenge_after(mut self, replays: Option<usize>) -> Self {
        self.challenge_after = replays;
        self
    }

    /// Sets the longest rest that repeated losses lead to, in chunks.
    pub fn with_max_rest(mut self, chunks: usize) -> Self {
        self.max_rest = chunks;
        self
    }

    /// Returns the longest rest that repeated losses lead to, in chunks.
    pub fn max_rest(&self) -> usize {
        self.max_rest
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

/// A scheme that achieves at least this share of the winner's ratio lost narrowly.
const NARROW_LOSS: f64 = 0.9;

/// Last winning scheme and baseline ratio recorded at a single cascade node.
#[derive(Debug, Clone)]
pub(crate) struct CachedPlan {
    /// Logical dtype this plan was selected for.
    pub(crate) dtype: DType,
    /// Scheme that last won at this node, or `None` if no scheme beat the input.
    pub(crate) winner: Option<SchemeId>,
    /// Baseline compression ratio (`before_nbytes / after_nbytes`).
    pub(crate) baseline_ratio: f64,
    /// State the winner was encoded with, if it [trains](crate::scheme::Scheme::train).
    pub(crate) state: Option<SchemeState>,
    /// The ratio at which `state` encodes a sample of the chunk it was selected for.
    pub(crate) trained_ratio: Option<f64>,
    /// The shape of the chunk that the plan was selected for.
    pub(crate) shape: SampleShape,
}

/// A scheme that lost and is left out of selection for a while.
#[derive(Debug, Clone, Copy)]
struct Rest {
    /// Position of the first chunk that tries the scheme again, or `None` to wait for a change of
    /// the data.
    until: Option<u64>,
    /// The length of the rest in chunks.
    chunks: u64,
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
    /// The schemes that lost.
    resting: FxHashMap<SchemeId, Rest>,
    /// The contests that had a round here, by their index in the compressor.
    contests: FxHashMap<usize, Contest>,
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
        if visit.is_silent() {
            return;
        }

        let events = std::mem::take(&mut *visit.events.lock());
        let children = std::mem::take(&mut *visit.children.lock());

        let node = Arc::make_mut(self);
        for event in events {
            node.apply(event, visit.clock.position, next, options);
        }

        for (key, child) in children.into_iter().filter(|(_, child)| !child.is_silent()) {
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
                trained_ratio,
            } => {
                if let Some(plan) = &mut self.plan
                    && plan.winner == Some(winner)
                    && plan.dtype == dtype
                {
                    plan.state = Some(state);
                    plan.trained_ratio = trained_ratio;
                }
            }
            NodeEvent::Contested { index, round } => {
                self.contests.entry(index).or_default().observe(&round);
            }
            NodeEvent::Selected {
                plan,
                quotes,
                is_full,
            } => {
                let replaced = self.plan.as_ref().and_then(|plan| plan.winner);
                if is_full
                    && replaced.is_some()
                    && replaced == plan.winner
                    && self.contests.values().any(|c| c.winner() == replaced)
                {
                    tracing::debug!(
                        winner = ?replaced,
                        position,
                        "the data changed after a contest was settled",
                    );
                }

                if is_full {
                    self.resting.clear();
                }
                for quote in quotes {
                    self.rest(quote, &plan, position, next, options);
                }
                if let Some(winner) = plan.winner {
                    self.resting.remove(&winner);
                }

                // Without rechecks, nothing would ever replace a plan that keeps the input.
                let is_kept = plan.winner.is_some() || options.challenge_after.is_some();
                self.plan = is_kept.then_some(plan);
            }
        }
    }

    /// Lets the scheme of `quote` rest after `plan` won against it on the chunk at `position`.
    fn rest(
        &mut self,
        quote: Quote,
        plan: &CachedPlan,
        position: u64,
        next: u64,
        options: PlanReuseOptions,
    ) {
        let requested = quote.skip_for.map(|chunks| u64::from(chunks.get()));
        let base = requested.or_else(|| options.challenge_after.map(|chunks| chunks as u64));
        let Some(base) = base else {
            let rest = Rest {
                until: None,
                chunks: 0,
            };
            self.resting.insert(quote.scheme, rest);
            return;
        };

        let is_narrow = quote
            .ratio
            .is_some_and(|ratio| ratio >= plan.baseline_ratio * NARROW_LOSS);
        let chunks = match self.resting.get(&quote.scheme) {
            Some(previous) if !is_narrow => {
                let longest = base.max(options.max_rest as u64);
                (previous.chunks * 2).clamp(base, longest)
            }
            _ => base,
        };

        // Chunks before `next` are already planned, so none of them can try the scheme again.
        let until = Some((position + chunks + 1).max(next));
        self.resting.insert(quote.scheme, Rest { until, chunks });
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
        /// The ratio at which `state` encodes a sample of the chunk.
        trained_ratio: Option<f64>,
    },
    /// The entrants of the contest `index` competed.
    Contested {
        /// The index of the contest in the compressor.
        index: usize,
        /// How they did.
        round: ContestRound,
    },
    /// A selection picked `plan`, whose winner may be the scheme that was replayed before.
    Selected {
        /// The plan for later chunks.
        plan: CachedPlan,
        /// What the candidates answered, including the winner.
        quotes: Vec<Quote>,
        /// Whether every eligible scheme competed, instead of only those whose rest was over.
        is_full: bool,
    },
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

    /// Returns the winner of the contest `index`, if it was settled when the chunk was planned.
    pub(crate) fn contest_winner(&self, index: usize) -> Option<SchemeId> {
        self.state.contests.get(&index).and_then(Contest::winner)
    }

    /// Returns whether this chunk has to try `scheme`, which lost before, again.
    ///
    /// The chunks after such a chunk are planned before its outcome is visible. They keep replaying,
    /// and only one chunk in each lag window tries the scheme.
    pub(crate) fn is_due(&self, scheme: SchemeId) -> bool {
        let rest = self.state.resting.get(&scheme);
        rest.and_then(|rest| rest.until).is_some_and(|until| {
            self.clock.position >= until
                && (self.clock.position - until).is_multiple_of(self.clock.lag)
        })
    }

    /// Returns whether nothing was reported at this node or below it. Trials only read.
    fn is_silent(&self) -> bool {
        self.events.lock().is_empty() && self.children.lock().values().all(|c| c.is_silent())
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
