// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reuse of scheme decisions across the chunks of one stream.

use std::sync::Arc;

use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::cascade::exact_uncompressed_size;
use super::plan::CompressionPlan;
use super::plan::Decision;
use super::plan::PlanState;
use super::plan::RecordedPlan;
use super::plan::ratio_within;
use crate::CascadingCompressor;

/// Configures when [`PlanReuse`] replays a plan and when it compares the plan with a new selection.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanReuseOptions {
    /// The largest deviation, between 0 and 1, of a replayed ratio from the plan's baseline ratio.
    /// A replayed ratio is accepted when it is between `baseline * (1 - max_ratio_deviation)` and
    /// `baseline / (1 - max_ratio_deviation)` — measured against the plan's baseline, not the best
    /// result for the current chunk. Outside this range, the compressor also selects schemes again
    /// and keeps the smaller result. The same limit applies to each child position of the plan
    /// that selected a scheme; a child planned as unchanged replays without a ratio check.
    ///
    /// Both directions count: a ratio that rises can mean that a different scheme is now better.
    /// The two bounds are reciprocal factors, so a ratio that falls by a factor and a ratio that
    /// rises by the same factor get the same result. For example, with `0.1` and a baseline of
    /// `10.0`, the accepted range is `9.0` to approximately `11.11`.
    pub max_ratio_deviation: f64,

    /// The number of replays before the next chunk also compares the plan with a new selection,
    /// or `None` to compare only when the ratio deviates from the plan's baseline. This catches a
    /// plan that sampling noise made a poor choice from the start.
    pub challenge_after: Option<usize>,
}

impl Default for PlanReuseOptions {
    fn default() -> Self {
        Self {
            max_ratio_deviation: 0.1,
            challenge_after: Some(8),
        }
    }
}

/// The scheme decisions that one stream of chunks shares.
///
/// The first chunk uses the full scheme selection and records its decisions as a plan. Later chunks
/// replay the plan. When the replayed ratio deviates from the plan's baseline, and periodically, a
/// chunk also gets a new selection, and the smaller result decides which plan to keep. See
/// [`PlanReuseOptions`].
///
/// Use one `PlanReuse` for each stream of chunks with the same dtype and similar data, for
/// example the chunks of one column. It is safe to share between threads. Within a wave
/// each scheme sees the same immutable snapshot. The last explicit state update in stream
/// order wins at each position, unless a replacement invalidates the snapshot.
#[derive(Debug)]
pub struct PlanReuse {
    /// The limits for a plan.
    options: PlanReuseOptions,
    /// Either the shared cached plan or a detached single-chunk reservation.
    state: Mutex<PlanReuseMode>,
}

impl Default for PlanReuse {
    fn default() -> Self {
        Self {
            options: PlanReuseOptions::default(),
            state: Mutex::new(PlanReuseMode::Shared(None)),
        }
    }
}

/// Internal mode of a [`PlanReuse`].
#[derive(Debug)]
enum PlanReuseMode {
    /// Shared mode: `next_step` and `replace`/`keep` mutate the cached plan directly.
    Shared(Option<CachedPlan>),
    /// Detached single-chunk mode created by [`PlanReuseWave::next_chunk`]: replays a pre-decided
    /// [`Step`] without mutating the parent and records any [`PlanUpdate`] for
    /// [`PlanReuseWave::commit`] to apply in chunk order.
    Detached {
        /// The pre-decided step reserved for this chunk.
        step: Option<Step>,
        /// Any plan update recorded while compressing this chunk.
        update: Option<PlanUpdate>,
    },
}

/// Pending state transition recorded by a detached [`PlanReuse`].
#[derive(Debug)]
enum PlanUpdate {
    /// Replace the cached plan with a newly selected plan and its ratio.
    Replace {
        /// The newly selected compression plan.
        plan: CompressionPlan,
        /// The achieved compression ratio for the newly selected plan.
        ratio: f64,
    },
    /// A successful replay may update scheme state independently of a ratio comparison.
    Replay {
        /// Snapshot used by this chunk, for rejecting stale updates after replacement.
        expected: Arc<CompressionPlan>,
        /// Winning decisions and scheme state recorded during replay.
        recorded: RecordedPlan,
        /// New root baseline when replay won a comparison with a fresh selection.
        ratio: Option<f64>,
    },
}

/// A plan and the data to check it against.
#[derive(Debug, Clone)]
struct CachedPlan {
    /// The decisions to replay.
    plan: Arc<CompressionPlan>,
    /// The ratio of the plan on the last chunk where it was compared with a new selection.
    ratio: f64,
    /// The number of replays since the last comparison.
    replays: usize,
}

/// What the compressor does with the next chunk.
#[derive(Debug)]
enum Step {
    /// Select schemes, because there is no plan.
    Select,
    /// Replay the plan, and compare with a new selection only if the ratio deviates.
    Replay(CachedPlan),
    /// Replay the plan and compare with a new selection.
    Challenge(CachedPlan),
}

/// A reserved wave of chunks sharing a single [`PlanReuse`] snapshot.
///
/// Reserving every chunk in a wave through [`next_chunk`](Self::next_chunk) before calling
/// [`commit`](Self::commit) guarantees that concurrent compression within the wave never observes
/// partial updates from earlier chunks in the same wave, and committing the wave's chunks in
/// stream order applies plan updates deterministically before the next wave begins.
#[doc(hidden)]
#[derive(Debug)]
pub struct PlanReuseWave {
    options: PlanReuseOptions,
    snapshot: Option<CachedPlan>,
}

impl PlanReuseWave {
    /// Bound a wave by the next periodic comparison, including the chunk that owes it.
    /// Until commit we cannot tell whether that chunk will skip selection. Ending the wave
    /// there avoids scheduling redundant comparisons on later chunks. If every chunk
    /// challenges, there is no benefit to splitting the wave.
    pub fn chunk_limit(&self, maximum: usize) -> usize {
        match (&self.snapshot, self.options.challenge_after) {
            (Some(entry), Some(limit)) if limit > 0 => {
                maximum.min(limit.saturating_sub(entry.replays).saturating_add(1))
            }
            _ => maximum,
        }
    }

    /// Reserves the step for the next chunk in stream order within this wave and returns a
    /// detached [`PlanReuse`] for compressing that chunk concurrently. A due comparison stays
    /// due for every further reservation until a completed comparison or replacement commits.
    pub fn next_chunk(&mut self) -> PlanReuse {
        let step = step_from_cached(&mut self.snapshot, self.options);
        PlanReuse {
            options: self.options,
            state: Mutex::new(PlanReuseMode::Detached {
                step: Some(step),
                update: None,
            }),
        }
    }

    /// Commits all detached chunks from this wave onto `reuse` in stream order.
    ///
    /// Consuming `self` ensures no further chunks can be reserved in this wave after its updates
    /// become visible.
    pub fn commit(self, reuse: &PlanReuse, chunks: impl IntoIterator<Item = PlanReuse>) {
        let mut state = reuse.state.lock();
        let PlanReuseMode::Shared(cached) = &mut *state else {
            return;
        };
        // State writes can copy the plan. Check against the original snapshot until
        // a replacement invalidates the remaining replays in this wave.
        let mut base = cached.as_ref().map(|entry| Arc::clone(&entry.plan));
        for chunk in chunks {
            let PlanReuseMode::Detached { update, .. } = chunk.state.into_inner() else {
                continue;
            };
            // Account in stream order, independently of the steps reserved for this wave.
            if let Some(entry) = cached.as_mut() {
                entry.replays = entry.replays.saturating_add(1);
            }
            match update {
                Some(PlanUpdate::Replace { plan, ratio }) => {
                    if matches!(plan.root_decision(), Some(Decision::Scheme(_))) {
                        base = None;
                        *cached = Some(CachedPlan {
                            plan: Arc::new(plan),
                            ratio,
                            replays: 0,
                        });
                    }
                }
                Some(PlanUpdate::Replay {
                    expected,
                    recorded,
                    ratio,
                }) => {
                    if let Some(entry) = cached.as_mut()
                        && base
                            .as_ref()
                            .is_some_and(|plan| Arc::ptr_eq(plan, &expected))
                    {
                        if recorded.child_replanned {
                            base = None;
                        }
                        CompressionPlan::commit_replay(&mut entry.plan, recorded);
                        if let Some(ratio) = ratio {
                            entry.ratio = ratio;
                            entry.replays = 0;
                        }
                    }
                }
                None => {}
            }
        }
    }
}

/// Computes the next [`Step`] from `cached` and advances its replay counter.
fn step_from_cached(cached: &mut Option<CachedPlan>, options: PlanReuseOptions) -> Step {
    let Some(entry) = cached.as_mut() else {
        return Step::Select;
    };

    if options
        .challenge_after
        .is_some_and(|limit| entry.replays >= limit)
    {
        return Step::Challenge(entry.clone());
    }

    entry.replays = entry.replays.saturating_add(1);
    Step::Replay(entry.clone())
}

impl PlanReuse {
    /// Creates an empty plan cache with the given options.
    ///
    /// # Errors
    ///
    /// Returns an error if [`PlanReuseOptions::max_ratio_deviation`] is outside `[0, 1)`.
    pub fn try_new(options: PlanReuseOptions) -> VortexResult<Self> {
        vortex_ensure!(
            (0.0..1.0).contains(&options.max_ratio_deviation),
            "ratio deviation must be in [0, 1)"
        );
        Ok(Self {
            options,
            ..Self::default()
        })
    }

    /// Returns `true` if a plan has been recorded for replay.
    #[doc(hidden)]
    pub fn has_plan(&self) -> bool {
        match &*self.state.lock() {
            PlanReuseMode::Shared(cached) => cached.is_some(),
            PlanReuseMode::Detached { step, .. } => {
                matches!(step, Some(Step::Replay(_) | Step::Challenge(_)))
            }
        }
    }

    /// Snapshots the current plan to begin a wave of concurrent chunk compressions.
    ///
    /// Choose the wave size with [`PlanReuseWave::chunk_limit`]. Reserve each chunk with
    /// [`PlanReuseWave::next_chunk`] and apply all updates in chunk order with
    /// [`PlanReuseWave::commit`] before beginning the next wave.
    #[doc(hidden)]
    pub fn begin_wave(&self) -> PlanReuseWave {
        let snapshot = match &*self.state.lock() {
            PlanReuseMode::Shared(cached) => cached.clone(),
            PlanReuseMode::Detached { .. } => None,
        };
        PlanReuseWave {
            options: self.options,
            snapshot,
        }
    }

    /// Returns what to do with the next chunk, and counts the replay.
    fn next_step(&self) -> Step {
        let mut state = self.state.lock();
        match &mut *state {
            PlanReuseMode::Shared(cached) => step_from_cached(cached, self.options),
            PlanReuseMode::Detached { step, .. } => step.take().unwrap_or(Step::Select),
        }
    }

    /// Replaces the cached plan. A plan without a scheme at the root, such as the plan of a
    /// constant chunk, tells nothing about the next chunk, so it is ignored.
    fn replace(&self, plan: CompressionPlan, ratio: f64) {
        if !matches!(plan.root_decision(), Some(Decision::Scheme(_))) {
            return;
        }

        let mut state = self.state.lock();
        match &mut *state {
            PlanReuseMode::Shared(cached) => {
                *cached = Some(CachedPlan {
                    plan: Arc::new(plan),
                    ratio,
                    replays: 0,
                });
            }
            PlanReuseMode::Detached { update, .. } => {
                *update = Some(PlanUpdate::Replace { plan, ratio });
            }
        }
    }

    /// Publish the winning replay. Only a comparison refreshes the root ratio and counter.
    fn keep(&self, expected: &Arc<CompressionPlan>, recorded: RecordedPlan, ratio: Option<f64>) {
        if ratio.is_none() && !recorded.child_replanned && !recorded.plan.has_state_updates() {
            return;
        }

        let mut state = self.state.lock();
        match &mut *state {
            PlanReuseMode::Shared(cached) => {
                if let Some(entry) = cached.as_mut()
                    && Arc::ptr_eq(&entry.plan, expected)
                {
                    CompressionPlan::commit_replay(&mut entry.plan, recorded);
                    if let Some(ratio) = ratio {
                        entry.ratio = ratio;
                        entry.replays = 0;
                    }
                }
            }
            PlanReuseMode::Detached { update, .. } => {
                *update = Some(PlanUpdate::Replay {
                    expected: Arc::clone(expected),
                    recorded,
                    ratio,
                });
            }
        }
    }

    /// Returns `true` if a replayed `ratio` is close enough to the baseline of `plan`.
    fn accepts(&self, ratio: f64, plan: &CachedPlan) -> bool {
        ratio_within(ratio, plan.ratio, self.options.max_ratio_deviation)
    }
}

impl CascadingCompressor {
    /// Compresses an array, reusing the scheme decisions that `reuse` holds from earlier arrays.
    ///
    /// The first array compresses like [`compress`](Self::compress). See [`PlanReuse`] for how
    /// later arrays replay the decisions.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress_reusing(
        &self,
        array: &ArrayRef,
        reuse: &PlanReuse,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let before_nbytes = exact_uncompressed_size(array, exec_ctx)?;
        let ratio_of =
            |compressed: &ArrayRef| compression_ratio(before_nbytes, compressed.nbytes());

        let (cached, always_challenge) = match reuse.next_step() {
            Step::Select => {
                let (selected, recorded) = self.compress_with_plan(array, None, reuse, exec_ctx)?;
                reuse.replace(recorded.plan, ratio_of(&selected));
                return Ok(selected);
            }
            Step::Replay(cached) => (cached, false),
            Step::Challenge(cached) => (cached, true),
        };

        let (replayed, recorded) =
            self.compress_with_plan(array, Some(Arc::clone(&cached.plan)), reuse, exec_ctx)?;
        let replayed_ratio = ratio_of(&replayed);

        let root_decision = recorded.plan.root_decision();
        if root_decision.is_none() {
            // Chunks short-circuited before scheme selection (e.g. constant or all-null) do not
            // exercise the cached plan and must not trigger re-selection or overwrite its baseline.
            return Ok(replayed);
        }

        if recorded.root_selected {
            // Replay already fell through to full root selection (e.g. the cached root scheme
            // rejected the chunk), so avoid repeating the same selection.
            if matches!(root_decision, Some(Decision::Scheme(_))) {
                reuse.replace(recorded.plan, replayed_ratio);
            }
            return Ok(replayed);
        }

        if matches!(root_decision, Some(Decision::Scheme(_)))
            && root_decision != cached.plan.root_decision()
        {
            reuse.replace(recorded.plan, replayed_ratio);
            return Ok(replayed);
        }

        if !always_challenge && reuse.accepts(replayed_ratio, &cached) {
            if matches!(root_decision, Some(Decision::Scheme(_))) {
                reuse.keep(&cached.plan, recorded, None);
            }
            return Ok(replayed);
        }

        let (selected, selected_recorded) =
            self.compress_with_plan(array, None, reuse, exec_ctx)?;
        if selected.nbytes() < replayed.nbytes() {
            reuse.replace(selected_recorded.plan, ratio_of(&selected));
            return Ok(selected);
        }

        if matches!(root_decision, Some(Decision::Scheme(_))) {
            reuse.keep(&cached.plan, recorded, Some(replayed_ratio));
        }
        Ok(replayed)
    }

    /// Compresses an array, replaying `replay` if given, and returns the recorded decisions and
    /// fallback flags.
    fn compress_with_plan(
        &self,
        array: &ArrayRef,
        replay: Option<Arc<CompressionPlan>>,
        reuse: &PlanReuse,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, RecordedPlan)> {
        let state = Arc::new(PlanState::new(replay, reuse.options.max_ratio_deviation));
        let compressed = self.compress_in_plan(array, Arc::clone(&state), exec_ctx)?;

        // All contexts that held the state are gone after the compression returns.
        let recorded = Arc::into_inner(state)
            .map(PlanState::into_recorded)
            .unwrap_or_default();

        Ok((compressed, recorded))
    }
}

/// Returns the compression ratio, which is infinite for an empty output.
fn compression_ratio(before_nbytes: u64, after_nbytes: u64) -> f64 {
    if after_nbytes == 0 {
        f64::INFINITY
    } else {
        before_nbytes as f64 / after_nbytes as f64
    }
}

#[cfg(test)]
mod tests;
