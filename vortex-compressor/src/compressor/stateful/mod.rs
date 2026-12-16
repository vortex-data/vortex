// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stateful per-column compression with deterministic batched concurrency.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::OnceLock;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::CascadingCompressor;
use super::plan::CompressionPlan;
use super::plan::Decision;
use super::plan::NodeRecorder;
use super::plan::RecordedPlan;
use super::plan::StreamHistory;
use super::policy::SelectionPolicy;
use crate::scheme::SchemeExt;

/// Upper bound on concurrently reserved chunks, independent of worker count.
const MAX_BATCH_SIZE: usize = 16;

/// A stateful compressor for a single independent sequence of chunks (such as one column).
///
/// Create a separate `StatefulCompressor` for each independent sequence of chunks. It owns its
/// compressor configuration, active [`SelectionPolicy`], learned cascade plans, and per-scheme
/// state (such as trained FSST symbol tables).
///
/// Call [`Self::compress`] for sequential compression, or [`Self::begin_batch`] to run chunks in
/// parallel against a shared snapshot while committing updates deterministically in input order.
#[derive(Debug)]
pub struct StatefulCompressor {
    /// Fixed compressor configuration shared by this instance and its batch jobs.
    compressor: Arc<CascadingCompressor>,
    /// Number of chunks committed so far.
    chunks_committed: u64,
    /// Last committed plan and per-scheme state tree, if any chunk established one.
    plan: Option<Arc<CompressionPlan>>,
}

impl CascadingCompressor {
    /// Creates a compressor for an independent column unless reuse was explicitly disabled
    /// with [`Self::with_plan_reuse(None)`](Self::with_plan_reuse).
    pub fn stateful(&self) -> Option<StatefulCompressor> {
        if !self.stateful {
            return None;
        }
        Some(StatefulCompressor {
            compressor: Arc::new(self.clone()),
            chunks_committed: 0,
            plan: None,
        })
    }

    /// Creates a [`StatefulCompressor`] with an explicit [`SelectionPolicy`], overriding this
    /// compressor's default policy for the returned instance.
    pub fn stateful_with(&self, policy: Arc<dyn SelectionPolicy>) -> StatefulCompressor {
        StatefulCompressor {
            compressor: Arc::new(self.clone().with_selection_policy(policy)),
            chunks_committed: 0,
            plan: None,
        }
    }
}

impl StatefulCompressor {
    /// Compresses the next chunk sequentially.
    ///
    /// A failed compression leaves the compressor unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(&mut self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let (output, recorded) = self.compressor.compress_recording(
            array,
            self.plan.clone(),
            self.chunks_committed,
            0,
            ctx,
        )?;
        self.apply([recorded]);
        Ok(output)
    }

    /// Starts a batch of chunks that read the same plan and scheme-state snapshot and can run in
    /// parallel.
    ///
    /// Dropping the batch without calling [`CompressionBatch::commit`] leaves the compressor
    /// unchanged.
    pub fn begin_batch(&mut self) -> CompressionBatch<'_> {
        CompressionBatch {
            compressor: self,
            updates: Vec::new(),
        }
    }

    /// Returns a read-only summary of committed progress.
    pub fn history(&self) -> StreamHistory {
        StreamHistory::new(self.chunks_committed, self.plan.as_deref())
    }

    /// Whether a chunk has established a reusable plan.
    #[cfg(test)]
    pub(crate) fn has_plan(&self) -> bool {
        self.plan.is_some()
    }

    /// Applies committed recordings from one or more chunks in reservation order.
    fn apply(&mut self, updates: impl IntoIterator<Item = RecordedPlan>) {
        for recorded in updates {
            self.chunks_committed = self.chunks_committed.saturating_add(1);
            if !matches!(recorded.plan.root_decision(), Some(Decision::Scheme(_))) {
                continue;
            }
            if let Some(current) = &mut self.plan {
                Arc::make_mut(current).merge(recorded.plan, recorded.replanned);
            } else {
                self.plan = Some(Arc::new(recorded.plan));
            }
        }
    }
}

/// A batch of chunks compressed concurrently against one snapshot of a [`StatefulCompressor`].
///
/// Reserve one job per chunk in input order with [`Self::next_job`]. Jobs can run on worker
/// threads in any order. Once all succeed, [`Self::commit`] applies their updates in reservation
/// order. Dropping the batch without committing discards all staged updates.
/// Each update replaces a value from the same snapshot. For example, two jobs that
/// increment a saved counter from 1 both propose 2. Use sequential compression for
/// state that must accumulate every chunk.
pub struct CompressionBatch<'a> {
    /// Exclusive borrow prevents interleaved batches.
    compressor: &'a mut StatefulCompressor,
    /// Staged recordings, one per reserved job in input order.
    updates: Vec<Arc<OnceLock<RecordedPlan>>>,
}

impl CompressionBatch<'_> {
    /// Recommended maximum number of jobs to reserve before committing this batch.
    pub fn max_jobs(&self) -> NonZeroUsize {
        let history = self.compressor.history();
        if history.chunks_committed() == 0 {
            return NonZeroUsize::MIN;
        }

        let compressor = &self.compressor.compressor;
        let mut limit = MAX_BATCH_SIZE;
        // Structural roots never run selection themselves. Only a real winner
        // can have a pending comparison that should end this batch.
        if let Some(id) = history.root_winner()
            && let Some(&winner) = compressor.schemes.iter().find(|s| s.id() == id)
            && let Some(after) = compressor.selection_policy.challenge_after(winner)
            && after > 0
        {
            limit = limit.min(after.saturating_sub(history.replays()).saturating_add(1));
        }

        for scheme in &compressor.schemes {
            if let Some(every) = scheme.reuse_policy().evaluate_every {
                let n = every.get();
                let remaining = (n - history.chunks_committed() % n) % n;
                limit = limit.min(usize::try_from(remaining + 1).unwrap_or(MAX_BATCH_SIZE));
            }
        }
        NonZeroUsize::new(limit).unwrap_or(NonZeroUsize::MIN)
    }

    /// Reserves a single-use, `Send` job for the next chunk in input order.
    ///
    /// Every job in the batch observes the same committed snapshot, while receiving its own
    /// deterministic `chunk_index` and replay offset.
    pub fn next_job(&mut self) -> CompressionJob {
        let offset = self.updates.len();
        let chunk_index = self
            .compressor
            .chunks_committed
            .saturating_add(u64::try_from(offset).unwrap_or(u64::MAX));
        let update = Arc::new(OnceLock::new());
        self.updates.push(Arc::clone(&update));
        CompressionJob {
            compressor: Arc::clone(&self.compressor.compressor),
            snapshot: self.compressor.plan.clone(),
            chunk_index,
            replays_offset: offset,
            update,
        }
    }

    /// Applies all completed jobs in reservation order.
    ///
    /// # Errors
    ///
    /// Returns an error without mutating the [`StatefulCompressor`] if any reserved job failed or
    /// has not finished yet.
    pub fn commit(self) -> VortexResult<()> {
        let updates = self
            .updates
            .into_iter()
            .map(|slot| {
                Arc::into_inner(slot)
                    .and_then(OnceLock::into_inner)
                    .ok_or_else(|| vortex_err!("cannot commit an incomplete compression batch"))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        self.compressor.apply(updates);
        Ok(())
    }
}

/// A single-use compression job reserved from a [`CompressionBatch`]. Can be moved across threads.
#[derive(Debug)]
pub struct CompressionJob {
    /// Fixed compressor configuration shared by the batch.
    compressor: Arc<CascadingCompressor>,
    /// Committed plan snapshot shared read-only by all jobs in the batch.
    snapshot: Option<Arc<CompressionPlan>>,
    /// Deterministic zero-based chunk index for this job.
    chunk_index: u64,
    /// Deterministic replay offset within the batch.
    replays_offset: usize,
    /// Slot where this job stages its recorded plan upon completion.
    update: Arc<OnceLock<RecordedPlan>>,
}

impl CompressionJob {
    /// Compresses one chunk and stages its plan and scheme-state updates for the owning batch.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let (output, recorded) = self.compressor.compress_recording(
            array,
            self.snapshot,
            self.chunk_index,
            self.replays_offset,
            ctx,
        )?;
        vortex_ensure!(
            self.update.set(recorded).is_ok(),
            "compression job already finished"
        );
        Ok(output)
    }
}

impl CascadingCompressor {
    /// Compresses `array` while recording decisions and scheme state into an isolated root
    /// [`NodeRecorder`].
    pub(super) fn compress_recording(
        &self,
        array: &ArrayRef,
        snapshot: Option<Arc<CompressionPlan>>,
        chunk_index: u64,
        replays_offset: usize,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, RecordedPlan)> {
        let root = Arc::new(NodeRecorder::new_root(snapshot, replays_offset));
        let compressed = self.compress_in_node(array, Arc::clone(&root), chunk_index, exec_ctx)?;
        let recorded = Arc::into_inner(root)
            .map(NodeRecorder::into_recorded)
            .unwrap_or_default();
        Ok((compressed, recorded))
    }
}

#[cfg(test)]
mod tests;
