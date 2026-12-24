// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scheme selection: estimating each eligible scheme and choosing the winner.

use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use super::ROOT_SCHEME_ID;
use super::TrialOutput;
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
pub(super) struct SelectedScheme<'a> {
    /// Winning scheme selected for the array.
    pub(super) scheme: &'a (dyn Scheme + 'static),
    /// Estimate that justified selecting `scheme`.
    pub(super) estimate: WinnerEstimate,
    /// Compressed output already produced during a full-input trial over `data`, which
    /// `choose_and_compress` can reuse instead of running the scheme a second time.
    pub(super) output: Option<TrialOutput>,
}

/// Returns `true` if `score` beats the current best estimate.
fn is_better_score(
    score: EstimateScore,
    best: Option<&(&(dyn Scheme + 'static), EstimateScore, Option<TrialOutput>)>,
) -> bool {
    score.is_valid() && best.is_none_or(|(_, best_score, _)| score.beats(*best_score))
}

impl CascadingCompressor {
    #[cfg(test)]
    pub(super) fn choose_best_scheme<'a>(
        &self,
        schemes: &[&'a (dyn Scheme + 'static)],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(&'a (dyn Scheme + 'static), WinnerEstimate)>> {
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
    pub(super) fn choose_best_scheme_with_output<'a>(
        &self,
        schemes: &[&'a (dyn Scheme + 'static)],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SelectedScheme<'a>>> {
        let mut best: Option<(
            &'a (dyn Scheme + 'static),
            EstimateScore,
            Option<TrialOutput>,
        )> = None;
        let mut deferred: Vec<(&'a (dyn Scheme + 'static), DeferredEstimate)> = Vec::new();
        // The first `AlwaysUse` scheme is the default, which the other candidates have to beat.
        let mut default: Option<&'a (dyn Scheme + 'static)> = None;
        let mut default_output: Option<TrialOutput> = None;

        let scheme_ctx = |scheme: &dyn Scheme| {
            let node_state = compress_ctx
                .node()
                .and_then(|node| node.scheme_state(scheme.id()));
            let global_state = compress_ctx
                .shared()
                .and_then(|shared| shared.scheme_state(scheme.id()));
            compress_ctx
                .clone()
                .with_scheme_states(scheme.id(), node_state, global_state)
        };

        // Pass 1: evaluate every immediate verdict. Stash deferred work for pass 2.
        {
            let _verdict_pass = trace::verdict_pass_span().entered();
            for &scheme in schemes {
                match scheme.expected_compression_ratio(data, scheme_ctx(scheme), exec_ctx) {
                    CompressionEstimate::Verdict(EstimateVerdict::Skip) => {}
                    CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse) => {
                        default.get_or_insert(scheme);
                    }
                    CompressionEstimate::Verdict(EstimateVerdict::Ratio(ratio)) => {
                        let score = EstimateScore::FiniteCompression(ratio);

                        if is_better_score(score, best.as_ref()) {
                            best = Some((scheme, score, None));
                        }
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
                    // The default wraps children that run their own scheme selection. Estimate it
                    // as a trial, like the callbacks it competes with, so that every candidate is
                    // scored with the same nested work and the loser's is cheap to discard. Its
                    // output is then only the real one when this selection is itself a trial.
                    let is_default = default.is_some_and(|d| d.id() == scheme.id());
                    let trial_ctx = if is_default {
                        scheme_ctx(scheme).with_trial()
                    } else {
                        scheme_ctx(scheme)
                    };
                    let (score, output) =
                        estimate_with_sampling(self, scheme, data, trial_ctx, exec_ctx)?;
                    let output = output.filter(|_| !is_default || compress_ctx.is_trial());
                    if is_default {
                        default_output = output.clone();
                    }

                    if is_better_score(score, best.as_ref()) {
                        best = Some((scheme, score, output));
                    }
                }
                DeferredEstimate::Callback(callback) => {
                    match callback(self, data, threshold, scheme_ctx(scheme), exec_ctx)? {
                        EstimateVerdict::Skip => {}
                        EstimateVerdict::AlwaysUse => {
                            return Ok(Some(SelectedScheme {
                                scheme,
                                estimate: WinnerEstimate::AlwaysUse,
                                output: None,
                            }));
                        }
                        EstimateVerdict::Ratio(ratio) => {
                            let score = EstimateScore::FiniteCompression(ratio);

                            if is_better_score(score, best.as_ref()) {
                                best = Some((scheme, score, None));
                            }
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
            }),
            None => default.map(|scheme| SelectedScheme {
                scheme,
                estimate: WinnerEstimate::AlwaysUse,
                output: default_output,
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
