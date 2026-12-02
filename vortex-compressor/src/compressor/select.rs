// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scheme selection: estimating each eligible scheme and choosing the winner.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use super::ROOT_SCHEME_ID;
use super::sample::estimate_with_sampling;
use crate::CascadingCompressor;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;
use crate::trace;

/// Winner estimate carried from scheme selection into result tracing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum WinnerEstimate {
    /// The scheme must be used immediately.
    AlwaysUse,
    /// The scheme won by a ranked estimate.
    Score(EstimateScore),
}

impl WinnerEstimate {
    /// Returns the traceable numeric ratio for the winning estimate.
    pub(super) fn trace_ratio(self) -> Option<f64> {
        match self {
            Self::AlwaysUse => None,
            Self::Score(score) => score.finite_ratio(),
        }
    }
}

/// The scheme chosen by [`CascadingCompressor::choose_best_scheme_with_output`].
pub(super) struct SelectedScheme {
    /// Winning scheme selected for the array.
    pub(super) scheme: &'static dyn Scheme,
    /// Estimate that justified selecting `scheme`.
    pub(super) estimate: WinnerEstimate,
    /// Compressed output already produced during a nested sample trial over the full `data`,
    /// which `choose_and_compress` can reuse instead of running the scheme a second time.
    pub(super) output: Option<ArrayRef>,
    /// Top-2 highest-scoring eligible runner-up schemes with finite ratios `> 1.0` and their
    /// estimated scores, used for bounded runner-up verification when a measured trial wins
    /// selection.
    ///
    /// Keeping two runner-up slots prevents one slightly over-estimated rival (such as `IntRLE` on
    /// a small sample) from displacing a genuinely stronger rival (such as `RunEnd` or `Delta`)
    /// from runner-up verification.
    pub(super) runner_ups: [Option<(&'static dyn Scheme, EstimateScore)>; 2],
}

impl CascadingCompressor {
    /// Inserts `(cand, cand_score)` into the sorted top-2 `runner_ups` array, keeping distinct
    /// schemes ordered by descending score.
    fn insert_runner_up(
        runner_ups: &mut [Option<(&'static dyn Scheme, EstimateScore)>; 2],
        cand: &'static dyn Scheme,
        cand_score: EstimateScore,
    ) {
        // Remove any prior entry for the same scheme before re-inserting.
        if runner_ups[0].is_some_and(|(s, _)| s.id() == cand.id()) {
            runner_ups[0] = runner_ups[1].take();
        } else if runner_ups[1].is_some_and(|(s, _)| s.id() == cand.id()) {
            runner_ups[1] = None;
        }
        if runner_ups[0]
            .as_ref()
            .is_none_or(|(_, s)| cand_score.beats(*s))
        {
            runner_ups[1] = runner_ups[0].replace((cand, cand_score));
        } else if runner_ups[1]
            .as_ref()
            .is_none_or(|(_, s)| cand_score.beats(*s))
        {
            runner_ups[1] = Some((cand, cand_score));
        }
    }

    /// Updates `best` and top-2 `runner_ups` with a candidate scheme's estimate.
    ///
    /// Runner-up slots track only eligible non-default schemes (`verify_as_runner_up() == true`)
    /// with a valid [`EstimateScore::FiniteCompression`] ratio (`> 1.0`), so `AlwaysUse` defaults
    /// (like `DecimalScheme`), entropy coders (like `PcoScheme`), and sampled float-transform
    /// cascades (`ALP`/`ALPRD`) neither trigger speculative full-chunk re-encodes nor displace
    /// flat/run/delta rivals.
    fn record_candidate(
        scheme: &'static dyn Scheme,
        score: EstimateScore,
        output: Option<ArrayRef>,
        default: Option<&'static dyn Scheme>,
        best: &mut Option<(&'static dyn Scheme, EstimateScore, Option<ArrayRef>)>,
        runner_ups: &mut [Option<(&'static dyn Scheme, EstimateScore)>; 2],
    ) {
        if !score.is_valid() {
            return;
        }
        let is_runner_up_eligible = |cand: &'static dyn Scheme, cand_score: EstimateScore| {
            matches!(cand_score, EstimateScore::FiniteCompression(_))
                && cand_score.is_valid()
                && cand.verify_as_runner_up()
                && default.is_none_or(|d| d.id() != cand.id())
        };

        if best
            .as_ref()
            .is_none_or(|(_, best_score, _)| score.beats(*best_score))
        {
            if runner_ups[0].is_some_and(|(ru, _)| ru.id() == scheme.id()) {
                runner_ups[0] = runner_ups[1].take();
            } else if runner_ups[1].is_some_and(|(ru, _)| ru.id() == scheme.id()) {
                runner_ups[1] = None;
            }
            if let Some((prev_scheme, prev_score, _)) = best.replace((scheme, score, output))
                && prev_scheme.id() != scheme.id()
                && is_runner_up_eligible(prev_scheme, prev_score)
            {
                Self::insert_runner_up(runner_ups, prev_scheme, prev_score);
            }
        } else if best
            .as_ref()
            .is_some_and(|(best_scheme, ..)| best_scheme.id() != scheme.id())
            && is_runner_up_eligible(scheme, score)
        {
            Self::insert_runner_up(runner_ups, scheme, score);
        }
    }

    #[cfg(test)]
    pub(super) fn choose_best_scheme(
        &self,
        schemes: &[&'static dyn Scheme],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(&'static dyn Scheme, WinnerEstimate)>> {
        Ok(self
            .choose_best_scheme_with_output(schemes, data, compress_ctx, exec_ctx)?
            .map(|selected| (selected.scheme, selected.estimate)))
    }

    /// Calls [`expected_compression_ratio`] on each candidate and returns the winning scheme, its
    /// resolved winner estimate, and—when already in sample mode—the compressed output produced
    /// during the winning sample trial so the caller can reuse it.
    ///
    /// Selection runs in two passes. Pass 1 evaluates every immediate
    /// [`CompressionEstimate::Verdict`] and tracks the running best. [`Scheme`]s returning
    /// [`CompressionEstimate::Deferred`] are stashed for pass 2 so that we do not make any
    /// expensive computations if we don't have to.
    ///
    /// The first scheme returning [`EstimateVerdict::AlwaysUse`] in pass 1 is the default. It wins
    /// at once when every other candidate skips. Otherwise it is sampled in pass 2 like a
    /// [`DeferredEstimate::Sample`], and it is also chosen when no candidate has a valid estimate.
    ///
    /// Pass 2 evaluates the deferred work. Every [`DeferredEstimate::Sample`] runs before any
    /// [`DeferredEstimate::Callback`], and each callback receives the current best
    /// [`EstimateScore`] as an early-exit hint so it can return [`EstimateVerdict::Skip`] without
    /// doing expensive work when it cannot beat the threshold.
    ///
    /// Ties are broken by evaluation order: immediate verdicts, then samples, then the default, then
    /// callbacks, each in registration order.
    ///
    /// [`expected_compression_ratio`]: Scheme::expected_compression_ratio
    pub(super) fn choose_best_scheme_with_output(
        &self,
        schemes: &[&'static dyn Scheme],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SelectedScheme>> {
        let mut best: Option<(&'static dyn Scheme, EstimateScore, Option<ArrayRef>)> = None;
        let mut runner_ups: [Option<(&'static dyn Scheme, EstimateScore)>; 2] = [None, None];
        let mut deferred: Vec<(&'static dyn Scheme, DeferredEstimate)> = Vec::new();
        // The first `AlwaysUse` scheme is the default, which the other candidates have to beat.
        let mut default: Option<&'static dyn Scheme> = None;
        let mut default_output: Option<ArrayRef> = None;

        // Pass 1: evaluate every immediate verdict. Stash deferred work for pass 2.
        {
            let _verdict_pass = trace::verdict_pass_span().entered();
            for &scheme in schemes {
                match scheme.expected_compression_ratio(data, compress_ctx.clone(), exec_ctx) {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip) => {}
                    CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse) => {
                        default.get_or_insert(scheme);
                    }
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(ratio)) => {
                        let score = EstimateScore::FiniteCompression(ratio);
                        Self::record_candidate(
                            scheme,
                            score,
                            None,
                            default,
                            &mut best,
                            &mut runner_ups,
                        );
                    }
                    CompressionEstimate::Deferred(deferred_estimate) => {
                        deferred.push((scheme, deferred_estimate));
                    }
                }
            }
        }

        if let Some(default) = default {
            // Without other candidates, the default wins without being estimated.
            if best.is_none() && deferred.is_empty() {
                return Ok(Some(SelectedScheme {
                    scheme: default,
                    estimate: WinnerEstimate::AlwaysUse,
                    output: None,
                    runner_ups: [None, None],
                }));
            }
            // Otherwise it competes on a sample, after the candidates that already have scores, so
            // that it has to beat them.
            deferred.push((default, DeferredEstimate::Sample));
        }

        // Pass 2: run deferred work. Callbacks receive the current best as a threshold so they can
        // short-circuit with `Skip` when they cannot beat it, so samples run first to tighten it.
        deferred.sort_by_key(|(_, estimate)| matches!(estimate, DeferredEstimate::Callback(_)));
        for (scheme, deferred_estimate) in deferred {
            let _span = trace::scheme_eval_span(scheme.id()).entered();
            let threshold: Option<EstimateScore> = best.as_ref().map(|(_, score, _)| *score);
            match deferred_estimate {
                DeferredEstimate::Sample => {
                    let (score, output) =
                        estimate_with_sampling(self, scheme, data, compress_ctx.clone(), exec_ctx)?;
                    if default.is_some_and(|d| d.id() == scheme.id()) {
                        default_output = output.clone();
                    }

                    Self::record_candidate(
                        scheme,
                        score,
                        output,
                        default,
                        &mut best,
                        &mut runner_ups,
                    );
                }
                DeferredEstimate::Callback(callback) => {
                    match callback(self, data, threshold, compress_ctx.clone(), exec_ctx)? {
                        EstimateVerdict::Skip => {}
                        EstimateVerdict::AlwaysUse => {
                            return Ok(Some(SelectedScheme {
                                scheme,
                                estimate: WinnerEstimate::AlwaysUse,
                                output: None,
                                runner_ups: [None, None],
                            }));
                        }
                        EstimateVerdict::Ratio(ratio) => {
                            let score = EstimateScore::FiniteCompression(ratio);
                            Self::record_candidate(
                                scheme,
                                score,
                                None,
                                default,
                                &mut best,
                                &mut runner_ups,
                            );
                        }
                    }
                }
            }
        }

        // The default is used when no candidate has a valid estimate, e.g. when every sample holds
        // only nulls.
        Ok(match best {
            Some((scheme, score, output)) => Some(SelectedScheme {
                scheme,
                estimate: WinnerEstimate::Score(score),
                output,
                runner_ups,
            }),
            None => default.map(|scheme| SelectedScheme {
                scheme,
                estimate: WinnerEstimate::AlwaysUse,
                output: default_output,
                runner_ups: [None, None],
            }),
        })
    }

    // TODO(connor): Lots of room for optimization here.
    /// Returns `true` if the candidate scheme should be excluded based on the cascade history and
    /// exclusion rules.
    pub(super) fn is_excluded(&self, candidate: &dyn Scheme, ctx: &CompressorContext) -> bool {
        let id = candidate.id();
        let history = ctx.cascade_history();

        // Self-exclusion: no scheme appears twice in any chain.
        if history.iter().any(|&(sid, _)| sid == id) {
            return true;
        }

        let mut iter = history.iter().copied().peekable();

        // The root entry is always first in the history (if present). Check if the root has
        // excluded us.
        if let Some((_, child_idx)) = iter.next_if(|&(sid, _)| sid == ROOT_SCHEME_ID)
            && self
                .root_exclusions
                .iter()
                .any(|rule| rule.excluded == id && rule.children.contains(child_idx))
        {
            return true;
        }

        // Push rules: Check if any of our ancestors have excluded us.
        for (ancestor_id, child_idx) in iter {
            if let Some(ancestor) = self.schemes.iter().find(|s| s.id() == ancestor_id)
                && ancestor
                    .descendant_exclusions()
                    .iter()
                    .any(|rule| rule.excluded == id && rule.children.contains(child_idx))
            {
                return true;
            }
        }

        // Pull rules: Check if we have excluded ourselves because of our ancestors.
        for rule in candidate.ancestor_exclusions() {
            if history
                .iter()
                .any(|(sid, cidx)| *sid == rule.ancestor && rule.children.contains(*cidx))
            {
                return true;
            }
        }

        false
    }
}
