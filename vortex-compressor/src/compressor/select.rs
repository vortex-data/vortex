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
    /// Whether the winning estimate came from sampling rather than an analytical verdict.
    pub(super) from_sample: bool,
    /// Compressed output already produced during a full-input trial over `data`, which
    /// `choose_and_compress` can reuse instead of running the scheme a second time.
    pub(super) output: Option<ArrayRef>,
    /// Second-best candidate scheme and its score, used as a fallback if a sampled winner's
    /// actual full-array compression ratio collapses below it.
    pub(super) runner_up: Option<(&'static dyn Scheme, EstimateScore, Option<ArrayRef>)>,
}

/// Candidate tracked during scheme selection.
type Candidate = (&'static dyn Scheme, EstimateScore, Option<ArrayRef>, bool);

/// Updates `best` and `runner_up` with a newly evaluated candidate.
fn record_candidate(
    candidate: Candidate,
    best: &mut Option<Candidate>,
    runner_up: &mut Option<Candidate>,
) {
    if !candidate.1.is_valid() {
        return;
    }
    if best
        .as_ref()
        .is_none_or(|(_, best_score, ..)| candidate.1.beats(*best_score))
    {
        *runner_up = best.replace(candidate);
    } else if runner_up
        .as_ref()
        .is_none_or(|(_, runner_score, ..)| candidate.1.beats(*runner_score))
    {
        *runner_up = Some(candidate);
    }
}

impl CascadingCompressor {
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
    /// resolved winner estimate, and, when the winning trial compressed the whole of `data` in
    /// this context, the output of that trial so the caller can reuse it.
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
        let mut best: Option<Candidate> = None;
        let mut runner_up: Option<Candidate> = None;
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
                        record_candidate((scheme, score, None, false), &mut best, &mut runner_up);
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
                    from_sample: false,
                    output: None,
                    runner_up: None,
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
            let threshold: Option<EstimateScore> = best.as_ref().map(|(_, score, ..)| *score);
            match deferred_estimate {
                DeferredEstimate::Sample => {
                    // The default wraps children that run their own scheme selection. Estimate it
                    // as a trial, like the callbacks it competes with, so that every candidate is
                    // scored with the same nested work and the loser's is cheap to discard. Its
                    // output is then only the real one when this selection is itself a trial.
                    let is_default = default.is_some_and(|d| d.id() == scheme.id());
                    let trial_ctx = if is_default {
                        compress_ctx.clone().with_trial()
                    } else {
                        compress_ctx.clone()
                    };
                    let (score, output) =
                        estimate_with_sampling(self, scheme, data, trial_ctx, exec_ctx)?;
                    let output = output.filter(|_| !is_default || compress_ctx.is_trial());
                    if is_default {
                        default_output = output.clone();
                    }

                    record_candidate((scheme, score, output, true), &mut best, &mut runner_up);
                }
                DeferredEstimate::Callback(callback) => {
                    match callback(self, data, threshold, compress_ctx.clone(), exec_ctx)? {
                        EstimateVerdict::Skip => {}
                        EstimateVerdict::AlwaysUse => {
                            return Ok(Some(SelectedScheme {
                                scheme,
                                estimate: WinnerEstimate::AlwaysUse,
                                from_sample: false,
                                output: None,
                                runner_up: None,
                            }));
                        }
                        EstimateVerdict::Ratio(ratio) => {
                            let score = EstimateScore::FiniteCompression(ratio);
                            record_candidate(
                                (scheme, score, None, false),
                                &mut best,
                                &mut runner_up,
                            );
                        }
                    }
                }
            }
        }

        // The default is used when no candidate has a valid estimate, e.g. when every sample holds
        // only nulls.
        Ok(match best {
            Some((scheme, score, output, from_sample)) => Some(SelectedScheme {
                scheme,
                estimate: WinnerEstimate::Score(score),
                from_sample,
                output,
                runner_up: runner_up.map(|(s, sc, out, _)| (s, sc, out)),
            }),
            None => default.map(|scheme| SelectedScheme {
                scheme,
                estimate: WinnerEstimate::AlwaysUse,
                from_sample: false,
                output: default_output,
                runner_up: None,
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
            if rule.matches(history) {
                return true;
            }
        }

        false
    }
}
