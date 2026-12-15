// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression context for recursive compression.

use std::fmt;
use std::sync::Arc;

use vortex_error::VortexExpect;

use crate::compressor::ROOT_SCHEME_ID;
use crate::compressor::plan::PlanState;
use crate::scheme::SchemeId;
use crate::stats::GenerateStatsOptions;

// TODO(connor): Why is this 3??? This doesn't seem smart or adaptive.
/// Maximum cascade depth for compression.
pub const MAX_CASCADE: usize = 3;

/// Replay mode at the current cascade position.
#[derive(Debug, Clone, Copy)]
enum Replay {
    /// Look up the recorded decision at this position.
    Pending,
    /// Only the matching scheme may read its state.
    Scheme(SchemeId),
    /// A fresh challenger must also select its descendants from scratch.
    Fresh,
}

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

    /// The plan to replay and record into. Discarded trials never carry one.
    plan: Option<Arc<PlanState>>,
    /// Only the replay attempt may consult cached state. A fresh challenger trains anew.
    replay: Replay,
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
            plan: None,
            replay: Replay::Fresh,
        }
    }

    /// Returns a context that replays and records decisions through `plan`.
    #[allow(dead_code)]
    pub(crate) fn with_plan(mut self, plan: Arc<PlanState>) -> Self {
        self.replay = Replay::Pending;
        self.plan = Some(plan);
        self
    }

    /// Enables state lookup for the current replay attempt.
    pub(crate) fn for_replay(mut self, scheme: SchemeId) -> Self {
        self.replay = Replay::Scheme(scheme);
        self
    }

    /// Whether the current scheme is replaying its recorded decision.
    pub(crate) fn is_replaying(&self) -> bool {
        matches!(self.replay, Replay::Scheme(_))
    }

    /// Whether to consult the plan before selecting a scheme at this position.
    pub(crate) fn can_replay(&self) -> bool {
        matches!(self.replay, Replay::Pending)
    }

    /// Returns the plan state of this context, if any.
    pub(crate) fn plan(&self) -> Option<&PlanState> {
        self.plan.as_deref()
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

    /// Borrows the last committed state of the scheme being replayed at this cascade position.
    ///
    /// Returns `None` on fresh selection, during discarded trials, or for a different type.
    /// Concurrent chunks in one wave see the same snapshot. Treat the value as immutable
    /// and check any data-dependent assumptions against the current array.
    pub fn previous_state<T: Send + Sync + 'static>(&self) -> Option<&T> {
        let Replay::Scheme(scheme) = self.replay else {
            return None;
        };
        self.plan()?.state(self.cascade_history(), scheme)
    }

    /// Whether the compressor can retain state from this encoding. Schemes can use this
    /// to skip preparing state when reuse is disabled or the output will be discarded.
    pub fn is_recording(&self) -> bool {
        self.plan.is_some()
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
        self.plan = None;
        self.replay = Replay::Fresh;
        self
    }

    /// Returns a fresh root context, preserving sampling and trial mode from `self`.
    pub(crate) fn fresh_root(&self) -> Self {
        Self {
            is_sample: self.is_sample,
            is_trial: self.is_trial,
            ..Self::new()
        }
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
        self.replay = if self.is_replaying() {
            Replay::Pending
        } else {
            Replay::Fresh
        };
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
