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

/// A candidate ranked by [`CascadingCompressor::rank_schemes_with_output`].
pub(super) struct SelectedScheme {
    /// Scheme ranked for the array.
    pub(super) scheme: &'static dyn Scheme,
    /// Estimate that ranked `scheme`.
    pub(super) estimate: WinnerEstimate,
    /// Compressed output already produced during a full-input trial over `data`, which
    /// `choose_and_compress` can reuse instead of running the scheme a second time.
    pub(super) output: Option<ArrayRef>,
}

/// A candidate with a valid estimate, and the output its sample trial produced, if any.
type Ranked = (&'static dyn Scheme, EstimateScore, Option<ArrayRef>);

/// Records a valid `score` as a candidate and as the running best if it beats it.
fn push_score(
    best: &mut Option<EstimateScore>,
    ranked: &mut Vec<Ranked>,
    scheme: &'static dyn Scheme,
    score: EstimateScore,
    output: Option<ArrayRef>,
) {
    if !score.is_valid() {
        return;
    }
    if best.is_none_or(|best| score.beats(best)) {
        *best = Some(score);
    }
    ranked.push((scheme, score, output));
}

/// Orders `ranked` best first, keeping evaluation order among equal scores, and resolves each
/// entry into a [`SelectedScheme`].
fn into_selected(mut ranked: Vec<Ranked>) -> Vec<SelectedScheme> {
    // Every ranked score is valid, so it has a finite ratio greater than one.
    ranked.sort_by(|(_, a, _), (_, b, _)| {
        let a = a.finite_ratio().unwrap_or(f64::NEG_INFINITY);
        let b = b.finite_ratio().unwrap_or(f64::NEG_INFINITY);
        b.total_cmp(&a)
    });
    ranked
        .into_iter()
        .map(|(scheme, score, output)| SelectedScheme {
            scheme,
            estimate: WinnerEstimate::Score(score),
            output,
        })
        .collect()
}

/// Puts an [`EstimateVerdict::AlwaysUse`] scheme ahead of the candidates ranked before it.
fn always_use_first(scheme: &'static dyn Scheme, ranked: Vec<Ranked>) -> Vec<SelectedScheme> {
    std::iter::once(SelectedScheme {
        scheme,
        estimate: WinnerEstimate::AlwaysUse,
        output: None,
    })
    .chain(into_selected(ranked))
    .collect()
}

impl CascadingCompressor {
    #[cfg(test)]
    pub(super) fn rank_schemes(
        &self,
        schemes: &[&'static dyn Scheme],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<(&'static dyn Scheme, WinnerEstimate)>> {
        Ok(self
            .rank_schemes_with_output(schemes, data, compress_ctx, exec_ctx)?
            .into_iter()
            .map(|selected| (selected.scheme, selected.estimate))
            .collect())
    }

    /// Calls [`expected_compression_ratio`] on each candidate and returns every scheme expected
    /// to beat the canonical encoding, best first, with its resolved winner estimate and—when
    /// already in sample mode—the compressed output produced during its sample trial so the
    /// caller can reuse it. The list is empty if no scheme is expected to beat it.
    ///
    /// The caller compresses with the first scheme and falls back to the next one when an
    /// estimate turns out to be too optimistic, so the order matters beyond the first entry.
    ///
    /// Selection runs in two passes. Pass 1 evaluates every immediate
    /// [`CompressionEstimate::Verdict`] and tracks the running best. [`Scheme`]s returning
    /// [`CompressionEstimate::Deferred`] are stashed for pass 2 so that we do not make any
    /// expensive computations if we don't have to.
    ///
    /// The first scheme returning [`EstimateVerdict::AlwaysUse`] in pass 1 is the default. It wins
    /// at once when every other candidate skips. Otherwise it is sampled in pass 2 like a
    /// [`DeferredEstimate::Sample`] and ranked by that estimate. If its sample is not a valid
    /// estimate, it is ranked last, so it is still tried when every other candidate fails.
    ///
    /// Pass 2 evaluates the deferred work. Every [`DeferredEstimate::Sample`] runs before any
    /// [`DeferredEstimate::Callback`], and each callback receives the current best
    /// [`EstimateScore`] as an early-exit hint so it can return [`EstimateVerdict::Skip`] without
    /// doing expensive work when it cannot beat the threshold. A callback that skips is not
    /// ranked, so it is never a fallback.
    ///
    /// A callback returning [`EstimateVerdict::AlwaysUse`] stops evaluation: that scheme comes
    /// first, followed by the schemes ranked before it. Remaining schemes are not evaluated.
    ///
    /// Ties are broken by evaluation order: immediate verdicts, then samples, then the default, then
    /// callbacks, each in registration order.
    ///
    /// [`expected_compression_ratio`]: Scheme::expected_compression_ratio
    pub(super) fn rank_schemes_with_output(
        &self,
        schemes: &[&'static dyn Scheme],
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<SelectedScheme>> {
        let mut best: Option<EstimateScore> = None;
        let mut ranked: Vec<Ranked> = Vec::new();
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
                        push_score(
                            &mut best,
                            &mut ranked,
                            scheme,
                            EstimateScore::FiniteCompression(ratio),
                            None,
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
            if ranked.is_empty() && deferred.is_empty() {
                return Ok(vec![SelectedScheme {
                    scheme: default,
                    estimate: WinnerEstimate::AlwaysUse,
                    output: None,
                }]);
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
                    push_score(&mut best, &mut ranked, scheme, score, output);
                }
                DeferredEstimate::Callback(callback) => {
                    let threshold = best;
                    match callback(self, data, threshold, compress_ctx.clone(), exec_ctx)? {
                        EstimateVerdict::Skip => {}
                        EstimateVerdict::AlwaysUse => {
                            return Ok(always_use_first(scheme, ranked));
                        }
                        EstimateVerdict::Ratio(ratio) => {
                            push_score(
                                &mut best,
                                &mut ranked,
                                scheme,
                                EstimateScore::FiniteCompression(ratio),
                                None,
                            );
                        }
                    }
                }
            }
        }

        let mut selected = into_selected(ranked);
        // A default without a valid estimate, e.g. because every sample holds only nulls, is the
        // last resort, and the only candidate when nothing else has a valid estimate.
        if let Some(default) = default
            && !selected.iter().any(|s| s.scheme.id() == default.id())
        {
            selected.push(SelectedScheme {
                scheme: default,
                estimate: WinnerEstimate::AlwaysUse,
                output: default_output,
            });
        }
        Ok(selected)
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
