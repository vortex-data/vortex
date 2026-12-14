// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Recording and replaying the scheme decisions that the compressor makes for one array.
//!
//! A [`CompressionPlan`] maps each cascade position to a decision and the ratio it gave. A replay
//! skips scheme estimation at the positions that the plan covers. A replayed child whose ratio
//! deviates too much also gets a new selection, and the smaller result wins.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::scheme::SchemeId;

/// A cascade position: the `(scheme, child index)` chain from the root.
type CascadePosition = Vec<(SchemeId, usize)>;

/// The decision that the compressor made at one cascade position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// The compressor encoded the array with this scheme.
    Scheme(SchemeId),
    /// No scheme was better than the canonical array.
    Unchanged,
}

/// A decision and the compression ratio that it gave.
#[derive(Debug, Clone)]
pub(crate) struct Planned {
    /// The decision at the position.
    pub(crate) decision: Decision,
    /// The compression ratio that the decision gave.
    pub(crate) ratio: f64,
    /// Immutable, in-memory state shared by replays of this scheme.
    state: Option<Arc<dyn Any + Send + Sync>>,
}

/// The decisions that the compressor made for one array.
#[derive(Debug, Clone, Default)]
pub(crate) struct CompressionPlan {
    /// The decision at each cascade position.
    decisions: FxHashMap<CascadePosition, Planned>,
}

impl CompressionPlan {
    /// Returns the decision at the root position, if any.
    pub(crate) fn root_decision(&self) -> Option<Decision> {
        self.decision(&[])
    }

    /// Returns the decision at a cascade position.
    pub(crate) fn decision(&self, position: &[(SchemeId, usize)]) -> Option<Decision> {
        self.decisions.get(position).map(|planned| planned.decision)
    }
}

/// Returns `true` if `ratio` is between `baseline * (1 - max_deviation)` and
/// `baseline / (1 - max_deviation)`.
pub(crate) fn ratio_within(ratio: f64, baseline: f64, max_deviation: f64) -> bool {
    let keep = 1.0 - max_deviation;
    ratio >= baseline * keep && ratio * keep <= baseline
}

/// Outcome of recording a compression pass through [`PlanState`].
#[derive(Debug, Default)]
pub(crate) struct RecordedPlan {
    /// Recorded scheme decisions.
    pub(crate) plan: CompressionPlan,
    /// `true` if any non-root child fell back from the replayed plan.
    pub(crate) child_replanned: bool,
    /// `true` if the root fell through from replay to full selection.
    pub(crate) root_selected: bool,
}

/// Full-input estimates can produce reusable outputs for several competing schemes.
/// Keep their state separate until the compressor knows which output it kept.
#[derive(Debug, Default)]
struct Recording {
    /// Decisions of completed selections.
    plan: CompressionPlan,
    /// State staged by candidate schemes, keyed by cascade position and scheme ID.
    candidates: FxHashMap<(CascadePosition, SchemeId), Arc<dyn Any + Send + Sync>>,
}

/// The plan to replay and the recorder for the current call, carried by a
/// [`CompressorContext`](crate::scheme::CompressorContext).
#[derive(Debug)]
pub(crate) struct PlanState {
    /// The plan to replay, if any.
    replay: Option<Arc<CompressionPlan>>,
    /// Maximum deviation allowed when replaying a child decision.
    max_ratio_deviation: f64,
    /// The decisions of the current call.
    recorded: Mutex<Recording>,
    /// Set when any child fell back from `replay` to full selection.
    child_replanned: AtomicBool,
    /// Set when the root fell through from `replay` to full selection.
    root_selected: AtomicBool,
}

impl PlanState {
    /// Creates a state that replays `replay`, if given, and records all decisions.
    pub(crate) fn new(replay: Option<Arc<CompressionPlan>>, max_ratio_deviation: f64) -> Self {
        Self {
            replay,
            max_ratio_deviation,
            recorded: Mutex::default(),
            child_replanned: AtomicBool::new(false),
            root_selected: AtomicBool::new(false),
        }
    }

    /// Returns `true` if this state is replaying a cached plan.
    pub(crate) fn has_replay(&self) -> bool {
        self.replay.is_some()
    }

    /// Marks that a child position fell back from the replayed plan.
    pub(crate) fn mark_child_replanned(&self) {
        self.child_replanned.store(true, Ordering::Relaxed);
    }

    /// Marks that the root position fell through from replay to full selection.
    pub(crate) fn mark_root_selected(&self) {
        self.root_selected.store(true, Ordering::Relaxed);
    }

    /// Returns the replayed decision at `position`, if any.
    pub(crate) fn planned(&self, position: &[(SchemeId, usize)]) -> Option<&Planned> {
        self.replay
            .as_ref()
            .and_then(|plan| plan.decisions.get(position))
    }

    /// Returns `true` if a replayed `ratio` is close enough to the `planned` ratio.
    pub(crate) fn accepts(&self, ratio: f64, planned: &Planned) -> bool {
        ratio_within(ratio, planned.ratio, self.max_ratio_deviation)
    }

    /// Looks up state only for the scheme that won at this position.
    pub(crate) fn state<T: Send + Sync + 'static>(
        &self,
        position: &[(SchemeId, usize)],
        scheme: SchemeId,
    ) -> Option<&T> {
        let planned = self.planned(position)?;
        if planned.decision != Decision::Scheme(scheme) {
            return None;
        }
        planned.state.as_ref()?.downcast_ref()
    }

    /// Stages a candidate's state until the winning output is known.
    pub(crate) fn record_state(
        &self,
        position: &[(SchemeId, usize)],
        scheme: SchemeId,
        state: Arc<dyn Any + Send + Sync>,
    ) {
        self.recorded
            .lock()
            .candidates
            .insert((position.to_vec(), scheme), state);
    }

    /// Records the winner, carrying its state forward when replaying a cached subtree.
    pub(crate) fn record(
        &self,
        position: &[(SchemeId, usize)],
        decision: Decision,
        ratio: f64,
        replaying: bool,
    ) {
        let mut recorded = self.recorded.lock();
        let state = match decision {
            Decision::Scheme(id) if !recorded.candidates.is_empty() => {
                recorded.candidates.remove(&(position.to_vec(), id))
            }
            _ => None,
        };
        let state = state.or_else(|| {
            self.planned(position)
                .filter(|p| replaying && p.decision == decision)
                .and_then(|p| p.state.clone())
        });
        recorded.plan.decisions.insert(
            position.to_vec(),
            Planned {
                decision,
                ratio,
                state,
            },
        );
    }

    /// Removes and returns all recorded decisions at or beneath `prefix`.
    pub(crate) fn take_subtree(
        &self,
        prefix: &[(SchemeId, usize)],
    ) -> FxHashMap<CascadePosition, Planned> {
        let mut recorded = self.recorded.lock();
        recorded
            .candidates
            .retain(|(pos, _), _| !pos.starts_with(prefix));
        recorded
            .plan
            .decisions
            .extract_if(|pos, _| pos.starts_with(prefix))
            .collect()
    }

    /// Replaces all recorded decisions at or beneath `prefix` with `snapshot`.
    pub(crate) fn restore_subtree(
        &self,
        prefix: &[(SchemeId, usize)],
        snapshot: FxHashMap<CascadePosition, Planned>,
    ) {
        let mut recorded = self.recorded.lock();
        recorded
            .plan
            .decisions
            .retain(|pos, _| !pos.starts_with(prefix));
        recorded.plan.decisions.extend(snapshot);
    }

    /// Consumes the state and returns the recorded plan and fallback flags.
    pub(crate) fn into_recorded(self) -> RecordedPlan {
        let mut plan = self.recorded.into_inner().plan;
        // Discard descendants produced by losing full-input trials, including their state.
        let unused: Vec<_> = plan
            .decisions
            .keys()
            .filter(|path| {
                path.iter().enumerate().any(|(depth, (scheme, _))| {
                    plan.decision(&path[..depth]) != Some(Decision::Scheme(*scheme))
                })
            })
            .cloned()
            .collect();
        for path in unused {
            plan.decisions.remove(&path);
        }
        RecordedPlan {
            plan,
            child_replanned: self.child_replanned.into_inner(),
            root_selected: self.root_selected.into_inner(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;

    use super::Decision;
    use super::PlanState;
    use super::ratio_within;
    use crate::builtins::FloatDictScheme;
    use crate::builtins::IntDictScheme;
    use crate::scheme::CompressorContext;
    use crate::scheme::SchemeExt;

    #[test]
    fn replay_state_belongs_to_the_winning_scheme_and_position() {
        struct Table(usize);

        let root = IntDictScheme.id();
        let child = FloatDictScheme.id();
        let state = Arc::new(PlanState::new(None, 0.1));
        let ctx = CompressorContext::new().with_plan(Arc::clone(&state));
        ctx.record_plan_state(root, Table(1));
        ctx.record_plan_state(child, Table(2));
        ctx.clone()
            .with_sampling()
            .record_plan_state(root, Table(3));
        ctx.clone().with_trial().record_plan_state(root, Table(4));
        for index in 0..2 {
            let nested = ctx.clone().descend_with_scheme(root, index);
            nested.record_plan_state(child, Table(10 + index));
            state.record(
                nested.cascade_history(),
                Decision::Scheme(child),
                2.0,
                false,
            );
        }
        state.record(&[], Decision::Scheme(root), 2.0, false);
        drop(ctx);

        let plan = Arc::into_inner(state).unwrap().into_recorded().plan;
        let replay = Arc::new(PlanState::new(Some(Arc::new(plan)), 0.1));
        let ctx = CompressorContext::new().with_plan(replay);
        assert!(ctx.replay_state::<Table>(root).is_none());
        let ctx = ctx.for_replay();
        assert_eq!(ctx.replay_state::<Table>(root).unwrap().0, 1);
        assert!(ctx.replay_state::<u32>(root).is_none());
        assert!(ctx.replay_state::<Table>(child).is_none());
        for index in 0..2 {
            let nested = ctx.clone().descend_with_scheme(root, index).for_replay();
            let table = nested.replay_state::<Table>(child).unwrap();
            assert_eq!(table.0, 10 + index);
        }
    }

    #[rstest]
    #[case::inside_lower_bound(9.01, 10.0, true)]
    #[case::below_lower_bound(8.99, 10.0, false)]
    #[case::inside_upper_bound(11.1, 10.0, true)]
    #[case::above_upper_bound(11.12, 10.0, false)]
    #[case::infinite_ratio_and_baseline(f64::INFINITY, f64::INFINITY, true)]
    #[case::infinite_ratio_finite_baseline(f64::INFINITY, 10.0, false)]
    #[case::finite_ratio_infinite_baseline(10.0, f64::INFINITY, false)]
    fn ratio_within_uses_reciprocal_bounds(
        #[case] ratio: f64,
        #[case] baseline: f64,
        #[case] expected: bool,
    ) {
        assert_eq!(ratio_within(ratio, baseline, 0.1), expected);
    }
}
