// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pluggable scheme selection policies and built-in implementations.

use std::fmt::Debug;
use std::marker::PhantomData;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::cascade::Selection;
use super::plan::CompressionPlan;
use super::plan::Decision;
use super::plan::NodeHistory;
use super::plan::NodeRecorder;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateVerdict;
use crate::scheme::ReplayMode;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::scheme::StateUpdate;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

/// Policy knobs for [`PlanReusePolicy`].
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
    /// Creates options with default thresholds (`max_ratio_deviation = 0.1`,
    /// `challenge_after = Some(8)`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the largest allowed reciprocal ratio deviation between a replayed ratio and the
    /// baseline ratio, in `[0.0, 1.0)`.
    ///
    /// A replayed ratio is accepted when it lies within `[baseline * (1 - d), baseline / (1 - d)]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `deviation` is outside `[0.0, 1.0)` (including `NaN`).
    pub fn with_max_ratio_deviation(mut self, deviation: f64) -> VortexResult<Self> {
        Self::validate_ratio_deviation(deviation)?;
        self.max_ratio_deviation = deviation;
        Ok(self)
    }

    /// Validates both global and scheme-specific ratio tolerances.
    pub(crate) fn validate_ratio_deviation(deviation: f64) -> VortexResult<()> {
        vortex_ensure!(
            (0.0..1.0).contains(&deviation),
            "max_ratio_deviation must be in [0, 1), got {deviation}"
        );
        Ok(())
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

/// Invariant lifetime brand tying [`Candidate`], [`Selected`], and [`SchemeSelector`] to a single
/// [`SelectionPolicy::select`] invocation so candidates cannot escape or be smuggled across nested
/// child calls.
type ScopeBrand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// An isolated compressed candidate produced by [`SchemeSelector::try_scheme`] or
/// [`SchemeSelector::estimate_and_compress`].
///
/// Dropping a `Candidate` without passing it to [`SchemeSelector::accept`] discards its tentative
/// scheme state and child plan recordings automatically.
#[derive(Debug)]
pub struct Candidate<'a> {
    /// Invariant lifetime brand tying this output to one `select` invocation.
    scope: ScopeBrand<'a>,
    /// Compressed output array.
    array: ArrayRef,
    /// Scheme that produced `array`.
    scheme: SchemeId,
    /// Exact uncompressed size of the input array.
    before_nbytes: u64,
    /// Whether this candidate was encoded using previously committed scheme state.
    used_state: bool,
    /// Isolated plan recording produced while encoding this candidate.
    recorded: Option<CompressionPlan>,
}

impl Candidate<'_> {
    /// Returns the scheme that produced this candidate.
    pub fn scheme(&self) -> SchemeId {
        self.scheme
    }

    /// Returns the compressed size in bytes.
    pub fn nbytes(&self) -> u64 {
        self.array.nbytes()
    }

    /// Returns the achieved compression ratio (`before_nbytes / after_nbytes`).
    pub fn ratio(&self) -> f64 {
        compression_ratio(self.before_nbytes, self.array.nbytes())
    }

    /// Whether this candidate was produced with `use_state = true`.
    pub fn used_state(&self) -> bool {
        self.used_state
    }

    /// Returns whichever of `self` and `other` is smaller in bytes (preferring `self` on ties).
    pub fn smaller(self, other: Self) -> Self {
        if other.nbytes() < self.nbytes() {
            other
        } else {
            self
        }
    }

    /// Marks this candidate as refreshing the node's baseline ratio and resetting its replay count
    /// if accepted (for example, when a replayed plan beats a fresh challenger).
    pub fn with_baseline_reset(mut self) -> Self {
        if let Some(recorded) = &mut self.recorded
            && let Some(selected) = &mut recorded.selected
        {
            selected.reset_baseline = true;
        }
        self
    }
}

/// Opaque result returned by [`SchemeSelector::accept`] or [`SchemeSelector::unchanged`].
pub struct Selected<'a>(pub(super) Selection, ScopeBrand<'a>);

/// Engine handle passed to [`SelectionPolicy::select`] at a single cascade node.
pub struct SchemeSelector<'a> {
    /// Invariant brand matching [`Candidate`] and [`Selected`].
    scope: ScopeBrand<'a>,
    /// Owning compressor.
    compressor: &'a CascadingCompressor,
    /// Eligible schemes matching the canonical array and exclusion rules.
    eligible_schemes: Vec<&'static dyn Scheme>,
    /// Cached [`SchemeId`]s corresponding 1:1 with `eligible_schemes`.
    eligible_ids: Vec<SchemeId>,
    /// Optional default scheme that is accepted even when not strictly smaller.
    default_scheme: Option<&'static dyn Scheme>,
    /// Canonical input array.
    array: ArrayRef,
    /// Exact uncompressed byte size of `array`.
    before_nbytes: u64,
    /// Compression context at this cascade node.
    compress_ctx: CompressorContext,
    /// Read-only history snapshot at this cascade node.
    history: NodeHistory,
    /// Whether this node is the root of the chunk.
    is_root: bool,
    /// Execution context for array operations.
    exec_ctx: &'a mut ExecutionCtx,
    /// Null count cached if stats were computed during selection.
    cached_null_count: Option<u32>,
}

impl<'a> SchemeSelector<'a> {
    /// Creates a selector for `choose_and_compress`.
    pub(super) fn new(
        compressor: &'a CascadingCompressor,
        eligible_schemes: Vec<&'static dyn Scheme>,
        default_scheme: Option<&'static dyn Scheme>,
        array: ArrayRef,
        before_nbytes: u64,
        compress_ctx: CompressorContext,
        exec_ctx: &'a mut ExecutionCtx,
    ) -> Self {
        let eligible_ids = eligible_schemes.iter().map(|s| s.id()).collect();
        let (history, is_root) = match compress_ctx.node() {
            Some(node) => (node.history(compress_ctx.chunk_index()), node.is_root()),
            None => (
                NodeHistory::empty(compress_ctx.chunk_index()),
                compress_ctx.cascade_history().is_empty(),
            ),
        };
        Self {
            scope: PhantomData,
            compressor,
            eligible_schemes,
            eligible_ids,
            default_scheme,
            array,
            before_nbytes,
            compress_ctx,
            history,
            is_root,
            exec_ctx,
            cached_null_count: None,
        }
    }

    /// Returns the IDs of all schemes eligible at this node.
    pub fn eligible(&self) -> &[SchemeId] {
        &self.eligible_ids
    }

    /// Returns the eligible scheme references (e.g. to inspect [`Scheme::reuse_policy`]).
    pub fn eligible_schemes(&self) -> &[&'static dyn Scheme] {
        &self.eligible_schemes
    }

    /// Returns the read-only history at this cascade node.
    pub fn history(&self) -> &NodeHistory {
        &self.history
    }

    /// Returns whether this node is the root of the chunk.
    pub fn is_root(&self) -> bool {
        self.is_root
    }

    /// Returns the logical [`DType`] of the array being compressed at this node.
    pub fn dtype(&self) -> &DType {
        self.array.dtype()
    }

    /// Attempts to encode directly with `scheme`, skipping ratio estimation and sampling.
    ///
    /// Set `use_state = true` to expose [`CompressorContext::previous_state`] to the scheme, or
    /// `false` to train fresh. Returns `Ok(None)` if `scheme` is not eligible, returns
    /// [`EstimateVerdict::Skip`], or fails to shrink the array (unless it is the default scheme).
    ///
    /// # Errors
    ///
    /// Returns an error if precondition evaluation or scheme encoding fails.
    pub fn try_scheme(
        &mut self,
        scheme_id: SchemeId,
        use_state: bool,
    ) -> VortexResult<Option<Candidate<'a>>> {
        let Some(&scheme) = self.eligible_schemes.iter().find(|s| s.id() == scheme_id) else {
            return Ok(None);
        };

        let opts = scheme.stats_options();
        let data = ArrayAndStats::new(self.array.clone(), opts);
        let skip_initial_for =
            (!use_state && self.history.last_winner() == Some(scheme_id)).then_some(scheme_id);
        let attempt_node = self.new_attempt_node();
        let replay_mode = if use_state {
            ReplayMode::Replay(scheme_id)
        } else {
            ReplayMode::Fresh
        };
        let attempt_ctx = self
            .compress_ctx
            .clone()
            .with_merged_stats_options(opts)
            .with_skip_initial_for(skip_initial_for)
            .for_attempt(attempt_node.clone(), replay_mode);

        let usable =
            match scheme.expected_compression_ratio(&data, attempt_ctx.clone(), self.exec_ctx) {
                CompressionEstimate::Verdict(EstimateVerdict::Skip) => false,
                CompressionEstimate::Verdict(_)
                | CompressionEstimate::Deferred(DeferredEstimate::Sample) => true,
                CompressionEstimate::Deferred(DeferredEstimate::Callback(callback)) => !matches!(
                    callback(
                        self.compressor,
                        &data,
                        None,
                        attempt_ctx.clone(),
                        self.exec_ctx
                    )?,
                    EstimateVerdict::Skip
                ),
            };
        if let Some(nc) = data.cached_null_count() {
            self.cached_null_count = Some(nc);
        }
        if !usable {
            return Ok(None);
        }

        let (compressed, state_update) = self.compressor.compress_with_scheme_state(
            scheme,
            &data,
            &attempt_ctx,
            self.exec_ctx,
        )?;
        let accepted = compressed.nbytes() < self.before_nbytes
            || self
                .default_scheme
                .is_some_and(|default| default.id() == scheme_id);
        if !accepted {
            return Ok(None);
        }

        let ratio = compression_ratio(self.before_nbytes, compressed.nbytes());
        let replanned = !use_state || self.history.last_winner() != Some(scheme_id);
        let reset_baseline = replanned;
        drop(attempt_ctx);
        let recorded = attempt_node.and_then(Arc::into_inner).map(|node| {
            node.into_attempt_recorded(
                Decision::Scheme(scheme_id),
                ratio,
                use_state,
                state_update,
                reset_baseline,
                replanned,
            )
        });

        Ok(Some(Candidate {
            scope: PhantomData,
            array: compressed,
            scheme: scheme_id,
            before_nbytes: self.before_nbytes,
            used_state: use_state,
            recorded,
        }))
    }

    /// Runs standard ratio estimation and sampling across `schemes` and encodes with the best one
    /// freshly (`use_state = false`).
    ///
    /// # Errors
    ///
    /// Returns an error if estimation or encoding fails.
    pub fn estimate_and_compress(
        &mut self,
        schemes: &[SchemeId],
    ) -> VortexResult<Option<Candidate<'a>>> {
        let candidates: Vec<&'static dyn Scheme> = self
            .eligible_schemes
            .iter()
            .copied()
            .filter(|s| schemes.contains(&s.id()))
            .collect();
        if candidates.is_empty() {
            return Ok(None);
        }

        let merged_opts = candidates
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let data = ArrayAndStats::new(self.array.clone(), merged_opts);
        let attempt_node = self.new_attempt_node();
        let attempt_ctx = self
            .compress_ctx
            .clone()
            .with_merged_stats_options(merged_opts)
            .with_skip_initial_for(self.history.last_winner())
            .for_attempt(attempt_node.clone(), ReplayMode::Fresh);

        let selected = self.compressor.choose_best_scheme_with_output(
            &candidates,
            &data,
            attempt_ctx.clone(),
            self.exec_ctx,
        )?;
        if let Some(nc) = data.cached_null_count() {
            self.cached_null_count = Some(nc);
        }
        let Some(selected) = selected else {
            return Ok(None);
        };

        let winner = selected.scheme;
        let winner_estimate = selected.estimate;
        let Some((compressed, winner_id, state_update)) =
            self.compressor.compress_selected_winner(
                winner,
                self.default_scheme,
                &data,
                self.before_nbytes,
                winner_estimate,
                selected.output,
                &attempt_ctx,
                self.exec_ctx,
            )?
        else {
            return Ok(None);
        };

        let ratio = compression_ratio(self.before_nbytes, compressed.nbytes());
        drop(attempt_ctx);
        let recorded = attempt_node.and_then(Arc::into_inner).map(|node| {
            node.into_attempt_recorded(
                Decision::Scheme(winner_id),
                ratio,
                false,
                state_update,
                true,
                true,
            )
        });

        Ok(Some(Candidate {
            scope: PhantomData,
            array: compressed,
            scheme: winner_id,
            before_nbytes: self.before_nbytes,
            used_state: false,
            recorded,
        }))
    }

    /// Commits `candidate` as the winner at this cascade node.
    pub fn accept(self, candidate: Candidate<'a>) -> Selected<'a> {
        if let (Some(node), Some(recorded)) = (self.compress_ctx.node(), candidate.recorded) {
            node.set_explicit(recorded);
        }
        Selected(Selection::Compressed(candidate.array), PhantomData)
    }

    /// Leaves the input array uncompressed at this cascade node.
    pub fn unchanged(self) -> Selected<'a> {
        if let Some(node) = self.compress_ctx.node() {
            let attempt = node.for_attempt();
            if let Some(attempt) = Arc::into_inner(attempt) {
                let recorded = attempt.into_attempt_recorded(
                    Decision::Unchanged,
                    1.0,
                    false,
                    StateUpdate::Keep,
                    false,
                    false,
                );
                node.set_explicit(recorded);
            }
        }
        Selected(
            Selection::Unchanged(self.array, self.cached_null_count),
            PhantomData,
        )
    }

    /// Allocates an isolated attempt recorder when this compression is recording into a plan.
    fn new_attempt_node(&self) -> Option<Arc<NodeRecorder>> {
        self.compress_ctx.node().map(NodeRecorder::for_attempt)
    }
}

/// Chooses a scheme at one cascade node. Child nodes can use a separate policy.
///
/// Candidates and results belong to one invocation. A policy can retain a scheme ID
/// across calls, but cannot return an earlier chunk's data.
///
/// ```compile_fail
/// use vortex_compressor::{Candidate, SchemeSelector};
/// fn save(mut selector: SchemeSelector<'_>) -> Candidate<'static> {
///     let id = selector.eligible()[0];
///     selector.try_scheme(id, true).unwrap().unwrap()
/// }
/// ```
///
/// The lifetime brand is invariant, so an outer node's candidate cannot be passed to a nested
/// child's [`SchemeSelector::accept`]:
///
/// ```compile_fail
/// use vortex_compressor::{Candidate, SchemeSelector, Selected};
/// fn smuggle<'outer, 'inner>(
///     outer: Candidate<'outer>,
///     child: SchemeSelector<'inner>,
/// ) -> Selected<'inner>
/// where
///     'outer: 'inner,
/// {
///     child.accept(outer)
/// }
/// ```
pub trait SelectionPolicy: Debug + Send + Sync {
    /// Number of replays before the active scheme is due for a fresh comparison.
    /// The compressor uses this hint to cap the snapshot window at the comparison.
    fn challenge_after(&self, _winner: &dyn Scheme) -> Option<usize> {
        None
    }

    /// Selects and compresses an array at the current cascade node.
    ///
    /// # Errors
    ///
    /// Returns an error if scheme estimation or encoding fails.
    fn select<'a>(&self, sel: SchemeSelector<'a>) -> VortexResult<Selected<'a>>;
}

/// Adaptive plan-reuse policy (the default for [`CascadingCompressor`]).
///
/// Replays the last winning scheme and its saved state across chunks, challenging with a fresh
/// selection when the ratio drifts beyond `max_ratio_deviation`, after `challenge_after` replays,
/// or when an eligible scheme's [`Scheme::reuse_policy`] cadence (`evaluate_every`) is due.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlanReusePolicy {
    /// Default thresholds applied when a scheme does not override them via
    /// [`Scheme::reuse_policy`].
    options: PlanReuseOptions,
}

impl PlanReusePolicy {
    /// Creates a policy with the given validated [`PlanReuseOptions`].
    pub fn new(options: PlanReuseOptions) -> Self {
        Self { options }
    }

    /// Returns the policy's [`PlanReuseOptions`].
    pub fn options(&self) -> PlanReuseOptions {
        self.options
    }
}

impl SelectionPolicy for PlanReusePolicy {
    fn challenge_after(&self, winner: &dyn Scheme) -> Option<usize> {
        winner
            .reuse_policy()
            .challenge_after
            .or(self.options.challenge_after)
    }

    fn select<'a>(&self, mut sel: SchemeSelector<'a>) -> VortexResult<Selected<'a>> {
        let chunk_index = sel.history().chunk_index();

        let mut periodic_due = false;
        let fresh_candidates: Vec<SchemeId> = sel
            .eligible_schemes()
            .iter()
            .filter_map(|scheme| {
                let every = scheme.reuse_policy().evaluate_every;
                match every {
                    Some(n) => chunk_index.is_multiple_of(n.get()).then(|| {
                        if chunk_index > 0 {
                            periodic_due = true;
                        }
                        scheme.id()
                    }),
                    None => Some(scheme.id()),
                }
            })
            .collect();

        if let Some(winner) = sel.history().last_winner()
            && let Some(&scheme) = sel.eligible_schemes().iter().find(|s| s.id() == winner)
        {
            let challenge_after = self.challenge_after(scheme);
            let max_deviation = scheme
                .reuse_policy()
                .max_ratio_deviation()
                .unwrap_or(self.options.max_ratio_deviation);

            // A replay failure falls back to fresh selection.
            if let Ok(Some(replayed)) = sel.try_scheme(winner, true) {
                let scheduled_challenge = periodic_due
                    || challenge_after.is_some_and(|limit| sel.history().replays() >= limit);

                if !scheduled_challenge
                    && sel.history().ratio_within(replayed.ratio(), max_deviation)
                {
                    return Ok(sel.accept(replayed));
                }

                if let Some(fresh) = sel.estimate_and_compress(&fresh_candidates)? {
                    return Ok(if fresh.nbytes() < replayed.nbytes() {
                        sel.accept(fresh)
                    } else {
                        sel.accept(replayed.with_baseline_reset())
                    });
                }
                return Ok(sel.accept(replayed.with_baseline_reset()));
            }
        }

        match sel.estimate_and_compress(&fresh_candidates)? {
            Some(best) => Ok(sel.accept(best)),
            None => Ok(sel.unchanged()),
        }
    }
}

/// Estimates all eligible schemes afresh at this node. A child policy can still reuse state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FreshSelectionPolicy;

impl SelectionPolicy for FreshSelectionPolicy {
    fn select<'a>(&self, mut sel: SchemeSelector<'a>) -> VortexResult<Selected<'a>> {
        let all: Vec<SchemeId> = sel.eligible().to_vec();
        match sel.estimate_and_compress(&all)? {
            Some(best) => Ok(sel.accept(best)),
            None => Ok(sel.unchanged()),
        }
    }
}

/// Tries a fixed list of schemes in exact order on every chunk, stopping at the first that
/// shrinks the array.
///
/// By default, schemes reuse their own committed state (`use_state = true`) and no other schemes
/// are estimated if all listed schemes skip or fail to shrink. Call
/// [`Self::with_fallback_estimate`] to fall back to estimating any remaining eligible schemes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderedPolicy {
    /// Schemes tried in priority order.
    schemes: Vec<SchemeId>,
    /// Whether to estimate remaining eligible schemes if none in `schemes` succeed.
    fallback_estimate: bool,
    /// Whether to pass previously committed scheme state to each scheme when tried.
    use_state: bool,
}

impl OrderedPolicy {
    /// Creates an ordered policy that tries `schemes` in order and never falls back to estimation.
    pub fn new(schemes: impl IntoIterator<Item = SchemeId>) -> Self {
        Self {
            schemes: schemes.into_iter().collect(),
            fallback_estimate: false,
            use_state: true,
        }
    }

    /// Configures whether remaining eligible schemes are estimated if none of the ordered schemes
    /// compress the array.
    pub fn with_fallback_estimate(mut self, fallback: bool) -> Self {
        self.fallback_estimate = fallback;
        self
    }

    /// Configures whether schemes receive their previously committed state when tried.
    pub fn with_state_reuse(mut self, use_state: bool) -> Self {
        self.use_state = use_state;
        self
    }
}

impl SelectionPolicy for OrderedPolicy {
    fn select<'a>(&self, mut sel: SchemeSelector<'a>) -> VortexResult<Selected<'a>> {
        for &id in &self.schemes {
            if let Some(candidate) = sel.try_scheme(id, self.use_state)? {
                return Ok(sel.accept(candidate));
            }
        }
        if self.fallback_estimate {
            let remaining: Vec<SchemeId> = sel
                .eligible()
                .iter()
                .copied()
                .filter(|id| !self.schemes.contains(id))
                .collect();
            if let Some(candidate) = sel.estimate_and_compress(&remaining)? {
                return Ok(sel.accept(candidate));
            }
        }
        Ok(sel.unchanged())
    }
}

/// Returns the compression ratio, which is infinite for an empty output.
pub(super) fn compression_ratio(before_nbytes: u64, after_nbytes: u64) -> f64 {
    if after_nbytes == 0 {
        f64::INFINITY
    } else {
        before_nbytes as f64 / after_nbytes as f64
    }
}
