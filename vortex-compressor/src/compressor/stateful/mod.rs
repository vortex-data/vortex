// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stateful per-column compression API with deterministic batched concurrency.

use std::sync::Arc;
use std::sync::OnceLock;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::plan::StreamHistory;
use super::policy::SelectionPolicy;

/// A stateful compressor for a single independent sequence of chunks (such as one column).
///
/// Create a separate `StatefulCompressor` for each independent sequence of chunks. This initial
/// API layer delegates to fresh selection for every chunk without retaining plans or scheme state
/// yet.
#[derive(Debug)]
pub struct StatefulCompressor {
    /// Fixed compressor configuration shared by this instance and its batch jobs.
    compressor: Arc<CascadingCompressor>,
    /// Number of chunks committed so far.
    chunks_committed: u64,
}

impl CascadingCompressor {
    /// Creates a [`StatefulCompressor`] using this compressor's configured [`SelectionPolicy`], or
    /// returns `None` when the policy is stateless (for example after `with_plan_reuse(None)` or
    /// [`FreshSelectionPolicy`](crate::FreshSelectionPolicy)).
    pub fn stateful(&self) -> Option<StatefulCompressor> {
        if !self.selection_policy.is_stateful() {
            return None;
        }
        Some(StatefulCompressor {
            compressor: Arc::new(self.clone()),
            chunks_committed: 0,
        })
    }

    /// Creates a [`StatefulCompressor`] with an explicit [`SelectionPolicy`], overriding this
    /// compressor's default policy for the returned instance.
    pub fn stateful_with(&self, policy: Arc<dyn SelectionPolicy>) -> StatefulCompressor {
        StatefulCompressor {
            compressor: Arc::new(self.clone().with_selection_policy(policy)),
            chunks_committed: 0,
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
        let output = self.compressor.compress(array, ctx)?;
        self.chunks_committed = self.chunks_committed.saturating_add(1);
        Ok(output)
    }

    /// Starts a batch of chunks that read the same snapshot and can run in parallel.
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
        StreamHistory::new(self.chunks_committed)
    }
}

/// A batch of chunks compressed concurrently against one snapshot of a [`StatefulCompressor`].
///
/// Reserve one job per chunk in input order with [`Self::next_job`]. Jobs can run on worker
/// threads in any order. Once all succeed, [`Self::commit`] applies their updates in reservation
/// order. Dropping the batch without committing discards all staged updates.
pub struct CompressionBatch<'a> {
    /// Exclusive borrow prevents interleaved batches.
    compressor: &'a mut StatefulCompressor,
    /// Staged completion markers, one per reserved job in input order.
    updates: Vec<Arc<OnceLock<()>>>,
}

impl CompressionBatch<'_> {
    /// Recommended maximum number of jobs to reserve before committing this batch.
    pub fn max_jobs(&self) -> usize {
        let history = self.compressor.history();
        self.compressor
            .compressor
            .selection_policy
            .batch_limit(&history, &self.compressor.compressor.schemes)
            .max(1)
    }

    /// Reserves a single-use, `Send` job for the next chunk in input order.
    pub fn next_job(&mut self) -> CompressionJob {
        let update = Arc::new(OnceLock::new());
        self.updates.push(Arc::clone(&update));
        CompressionJob {
            compressor: Arc::clone(&self.compressor.compressor),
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
        for slot in &self.updates {
            vortex_ensure!(
                slot.get().is_some(),
                "cannot commit an incomplete compression batch"
            );
        }
        self.compressor.chunks_committed = self
            .compressor
            .chunks_committed
            .saturating_add(u64::try_from(self.updates.len()).unwrap_or(u64::MAX));
        Ok(())
    }
}

/// A single-use compression job reserved from a [`CompressionBatch`]. Can be moved across threads.
#[derive(Debug)]
pub struct CompressionJob {
    /// Fixed compressor configuration shared by the batch.
    compressor: Arc<CascadingCompressor>,
    /// Slot where this job records completion.
    update: Arc<OnceLock<()>>,
}

impl CompressionJob {
    /// Compresses one chunk and stages its update for the owning batch.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let output = self.compressor.compress(array, ctx)?;
        vortex_ensure!(
            self.update.set(()).is_ok(),
            "compression job already finished"
        );
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
