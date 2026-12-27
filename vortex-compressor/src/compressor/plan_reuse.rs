// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Configuration options for adaptive cross-chunk plan reuse.

use std::sync::Arc;

use parking_lot::RwLock;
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
    /// Consecutive replays accepted since the last baseline update.
    pub(crate) replays: usize,
}

/// Interior-mutable per-node state inside a stateful [`CascadingCompressor`](crate::CascadingCompressor).
///
/// Each node owns its cached winning plan, per-scheme learned state (such as trained FSST symbol
/// tables), and lazily-created child nodes, so sibling columns, struct fields, and cascade children
/// stay isolated while sharing [`Scheme`](crate::scheme::Scheme) instances. All locks are held only for brief metadata reads and swaps — never across encoding
/// or estimation.
#[derive(Debug)]
pub(crate) struct NodeState {
    /// Cached winning scheme and ratio baseline, if any.
    plan: RwLock<Option<CachedPlan>>,
    /// Per-scheme state committed by winning encodes at this node.
    scheme_states: RwLock<FxHashMap<SchemeId, SchemeState>>,
    /// Child node states keyed by `(owner_scheme_id, child_index)`.
    children: RwLock<FxHashMap<(SchemeId, usize), Arc<NodeState>>>,
}

impl NodeState {
    /// Creates an empty per-node state container.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            plan: RwLock::new(None),
            scheme_states: RwLock::new(FxHashMap::default()),
            children: RwLock::new(FxHashMap::default()),
        })
    }

    /// Snapshots the currently cached winning plan, if any.
    pub(crate) fn plan(&self) -> Option<CachedPlan> {
        self.plan.read().clone()
    }

    /// Returns the per-node state previously committed by `scheme`, if any.
    pub(crate) fn scheme_state(&self, scheme: SchemeId) -> Option<SchemeState> {
        self.scheme_states.read().get(&scheme).cloned()
    }

    /// Commits updated per-node state for `scheme`.
    pub(crate) fn set_scheme_state(&self, scheme: SchemeId, state: SchemeState) {
        self.scheme_states.write().insert(scheme, state);
    }

    /// Records an accepted replay of `winner`, incrementing its consecutive replay count if
    /// `winner` is still the active plan for `dtype`.
    pub(crate) fn record_replay(&self, dtype: &DType, winner: SchemeId) {
        let mut guard = self.plan.write();
        if let Some(plan) = guard.as_mut()
            && plan.winner == winner
            && plan.dtype == *dtype
        {
            plan.replays = plan.replays.saturating_add(1);
        }
    }

    /// Returns `true` if `winner` is due for a challenge after `limit` replays, and restarts its
    /// replay count so that concurrent chunks keep replaying while the caller runs the challenge.
    pub(crate) fn claim_challenge(
        &self,
        dtype: &DType,
        winner: SchemeId,
        limit: Option<usize>,
    ) -> bool {
        let Some(limit) = limit else {
            return false;
        };

        let mut guard = self.plan.write();
        match guard.as_mut() {
            Some(plan)
                if plan.winner == winner && plan.dtype == *dtype && plan.replays >= limit =>
            {
                plan.replays = 0;
                true
            }
            _ => false,
        }
    }

    /// Drops the cached plan, so that later chunks run fresh selection without a replay attempt.
    pub(crate) fn clear_plan(&self) {
        *self.plan.write() = None;
    }

    /// Publishes a newly selected (or re-baselined) winning plan at this node.
    pub(crate) fn record_winner(&self, dtype: DType, winner: SchemeId, baseline_ratio: f64) {
        *self.plan.write() = Some(CachedPlan {
            dtype,
            winner,
            baseline_ratio,
            replays: 0,
        });
    }

    /// Returns the child [`NodeState`] for `(owner, index)`, creating it lazily.
    pub(crate) fn child(&self, owner: SchemeId, index: usize) -> Arc<NodeState> {
        let key = (owner, index);
        if let Some(existing) = self.children.read().get(&key) {
            return Arc::clone(existing);
        }
        let mut guard = self.children.write();
        Arc::clone(guard.entry(key).or_insert_with(NodeState::new))
    }
}

#[cfg(test)]
#[path = "plan_reuse_tests.rs"]
mod tests;
