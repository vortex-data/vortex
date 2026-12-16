// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pluggable scheme selection policies and built-in implementations.

use std::fmt::Debug;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::cascade::Selection;
use super::plan::NodeHistory;
use super::plan::StreamHistory;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;

/// Default maximum batch size for stateful parallel compression.
pub(crate) const MAX_BATCH_SIZE: usize = 16;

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

/// An isolated compressed candidate produced by [`SchemeSelector::try_scheme`] or
/// [`SchemeSelector::estimate_and_compress`].
#[derive(Debug)]
pub struct Candidate {
    /// Compressed output array.
    array: ArrayRef,
    /// Scheme that produced `array`.
    scheme: SchemeId,
    /// Exact uncompressed size of the input array.
    before_nbytes: u64,
    /// Whether this candidate was encoded using previously committed scheme state.
    used_state: bool,
}

impl Candidate {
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
    pub fn with_baseline_reset(self) -> Self {
        self
    }
}

/// Opaque result returned by [`SchemeSelector::accept`] or [`SchemeSelector::unchanged`].
pub struct Selected(pub(super) Selection);

/// Engine handle passed to [`SelectionPolicy::select`] at a single cascade node.
pub struct SchemeSelector<'a> {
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
        let history = NodeHistory::empty(compress_ctx.chunk_index());
        let is_root = compress_ctx.cascade_history().is_empty();
        Self {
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
    ) -> VortexResult<Option<Candidate>> {
        let Some(&scheme) = self.eligible_schemes.iter().find(|s| s.id() == scheme_id) else {
            return Ok(None);
        };

        let opts = scheme.stats_options();
        let data = ArrayAndStats::new(self.array.clone(), opts);
        let attempt_ctx = self
            .compress_ctx
            .clone()
            .with_merged_stats_options(opts)
            .with_selection_policy(None);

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

        let (compressed, _state_update) = self.compressor.compress_with_scheme_state(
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

        Ok(Some(Candidate {
            array: compressed,
            scheme: scheme_id,
            before_nbytes: self.before_nbytes,
            used_state: use_state,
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
    ) -> VortexResult<Option<Candidate>> {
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
        let attempt_ctx = self
            .compress_ctx
            .clone()
            .with_merged_stats_options(merged_opts)
            .with_selection_policy(None);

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
        let Some((compressed, winner_id, _state_update)) =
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

        Ok(Some(Candidate {
            array: compressed,
            scheme: winner_id,
            before_nbytes: self.before_nbytes,
            used_state: false,
        }))
    }

    /// Commits `candidate` as the winner at this cascade node.
    pub fn accept(self, candidate: Candidate) -> Selected {
        Selected(Selection::Compressed(candidate.array))
    }

    /// Leaves the input array uncompressed at this cascade node.
    pub fn unchanged(self) -> Selected {
        Selected(Selection::Unchanged(self.array, self.cached_null_count))
    }
}

/// Controls how [`CascadingCompressor`] and [`StatefulCompressor`](crate::StatefulCompressor)
/// choose schemes at each cascade node and schedule parallel batches.
pub trait SelectionPolicy: Debug + Send + Sync {
    /// Whether this policy retains cross-chunk state.
    ///
    /// Returning `false` lets callers such as `CompressingStrategy` skip batch synchronization
    /// and compress every chunk independently.
    fn is_stateful(&self) -> bool {
        true
    }

    /// Recommended maximum number of chunks to schedule concurrently in the next batch before
    /// committing updates.
    fn batch_limit(&self, stream: &StreamHistory, _schemes: &[&'static dyn Scheme]) -> usize {
        if stream.chunks_committed() == 0 {
            1
        } else {
            MAX_BATCH_SIZE
        }
    }

    /// Selects and compresses an array at the current cascade node.
    ///
    /// # Errors
    ///
    /// Returns an error if scheme estimation or encoding fails.
    fn select(&self, sel: SchemeSelector<'_>) -> VortexResult<Selected>;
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
    fn batch_limit(&self, stream: &StreamHistory, schemes: &[&'static dyn Scheme]) -> usize {
        if stream.chunks_committed() == 0 {
            return 1;
        }

        let mut limit = MAX_BATCH_SIZE;

        let winner_challenge = stream
            .root_winner()
            .and_then(|id| schemes.iter().find(|s| s.id() == id))
            .and_then(|s| s.reuse_policy().challenge_after)
            .or(self.options.challenge_after);
        if let Some(challenge_after) = winner_challenge
            && challenge_after > 0
            && stream.has_plan()
        {
            limit = limit.min(
                challenge_after
                    .saturating_sub(stream.replays())
                    .saturating_add(1),
            );
        }

        for scheme in schemes {
            if let Some(every) = scheme.reuse_policy().evaluate_every
                && every > 0
            {
                let rem = stream.chunks_committed() % every;
                let until_inclusive = if rem == 0 {
                    1
                } else {
                    usize::try_from(every - rem + 1).unwrap_or(MAX_BATCH_SIZE)
                };
                limit = limit.min(until_inclusive);
            }
        }

        limit.max(1)
    }

    fn select(&self, mut sel: SchemeSelector<'_>) -> VortexResult<Selected> {
        let chunk_index = sel.history().chunk_index();

        let mut periodic_due = false;
        let fresh_candidates: Vec<SchemeId> = sel
            .eligible_schemes()
            .iter()
            .filter_map(|scheme| {
                let every = scheme.reuse_policy().evaluate_every;
                match every {
                    Some(0) => None,
                    Some(n) => chunk_index.is_multiple_of(n).then(|| {
                        if chunk_index > 0 {
                            periodic_due = true;
                        }
                        scheme.id()
                    }),
                    None => Some(scheme.id()),
                }
            })
            .collect();

        if let Some(winner) = sel.history().last_winner() {
            let winner_policy = sel
                .eligible_schemes()
                .iter()
                .find(|s| s.id() == winner)
                .map(|s| s.reuse_policy())
                .unwrap_or_default();

            // A replay failure falls back to fresh selection rather than aborting the chunk.
            if let Ok(Some(replayed)) = sel.try_scheme(winner, true) {
                let challenge_after = winner_policy
                    .challenge_after
                    .or(self.options.challenge_after);
                let max_deviation = winner_policy
                    .max_ratio_deviation
                    .unwrap_or(self.options.max_ratio_deviation);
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

/// Stateless policy that always estimates all eligible schemes afresh for every chunk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FreshSelectionPolicy;

impl SelectionPolicy for FreshSelectionPolicy {
    fn is_stateful(&self) -> bool {
        false
    }

    fn select(&self, mut sel: SchemeSelector<'_>) -> VortexResult<Selected> {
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
    fn is_stateful(&self) -> bool {
        self.use_state
    }

    fn select(&self, mut sel: SchemeSelector<'_>) -> VortexResult<Selected> {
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
