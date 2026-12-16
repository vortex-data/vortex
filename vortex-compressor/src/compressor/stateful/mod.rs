// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stateful per-column compression API with deterministic batched concurrency.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::OnceLock;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::plan::StreamHistory;
use super::policy::SelectionPolicy;
use crate::scheme::SchemeExt;

/// Upper bound on concurrently reserved chunks, independent of worker count.
const MAX_BATCH_SIZE: usize = 16;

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
    /// Creates a compressor for an independent column unless reuse was explicitly disabled
    /// with [`Self::with_plan_reuse(None)`](Self::with_plan_reuse).
    pub fn stateful(&self) -> Option<StatefulCompressor> {
        if !self.stateful {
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
/// Each update replaces a value from the same snapshot. For example, two jobs that
/// increment a saved counter from 1 both propose 2. Use sequential compression for
/// state that must accumulate every chunk.
pub struct CompressionBatch<'a> {
    /// Exclusive borrow prevents interleaved batches.
    compressor: &'a mut StatefulCompressor,
    /// Staged completion markers, one per reserved job in input order.
    updates: Vec<Arc<OnceLock<()>>>,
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
