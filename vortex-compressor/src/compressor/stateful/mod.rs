// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stateful per-column compression with deterministic concurrent snapshots.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::plan::CompressionPlan;
use super::plan::Decision;
use super::plan::NodeRecorder;
use super::plan::RecordedPlan;
use super::plan::StreamHistory;
use super::policy::SelectionPolicy;
use crate::scheme::SchemeExt;

/// Upper bound on chunks compressed against one snapshot, independent of worker count.
const MAX_SNAPSHOT_CHUNKS: usize = 16;

/// Monotonic instance ID generator so updates from one [`StatefulCompressor`] cannot be
/// accidentally committed to another.
static NEXT_COMPRESSOR_ID: AtomicU64 = AtomicU64::new(1);

/// A stateful compressor for a single independent sequence of chunks (such as one column).
///
/// Create a separate `StatefulCompressor` for each independent sequence of chunks. It owns its
/// compressor configuration, active [`SelectionPolicy`], learned cascade plans, and per-scheme
/// state (such as trained FSST symbol tables).
///
/// Call [`Self::compress`] for sequential compression, or [`Self::snapshot`] and [`Self::commit`]
/// to compress a window of chunks concurrently against one immutable snapshot and apply their
/// updates deterministically in input order.
#[derive(Debug)]
pub struct StatefulCompressor {
    /// Unique ID for validating that committed updates belong to this instance.
    id: u64,
    /// Fixed compressor configuration shared by this instance and its snapshots.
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
            id: NEXT_COMPRESSOR_ID.fetch_add(1, Ordering::Relaxed),
            compressor: Arc::new(self.clone()),
            chunks_committed: 0,
            plan: None,
        })
    }

    /// Creates a [`StatefulCompressor`] with an explicit [`SelectionPolicy`], overriding this
    /// compressor's default policy for the returned instance.
    pub fn stateful_with(&self, policy: Arc<dyn SelectionPolicy>) -> StatefulCompressor {
        StatefulCompressor {
            id: NEXT_COMPRESSOR_ID.fetch_add(1, Ordering::Relaxed),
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

    /// Freezes an immutable snapshot for compressing chunks concurrently.
    ///
    /// Compress chunks at offsets `0..n` (up to [`CompressorSnapshot::max_chunks`]) on any threads
    /// and pass the resulting [`CompressionUpdate`]s in offset order to [`Self::commit`].
    /// Dropping a snapshot or its updates without calling [`Self::commit`] leaves the compressor
    /// unchanged.
    pub fn snapshot(&self) -> CompressorSnapshot {
        CompressorSnapshot {
            compressor_id: self.id,
            compressor: Arc::clone(&self.compressor),
            plan: self.plan.clone(),
            base_chunk_index: self.chunks_committed,
            max_chunks: self.max_snapshot_chunks(),
        }
    }

    /// Applies updates produced by the latest [`Self::snapshot`] in contiguous offset order
    /// (`0..updates.len()`).
    ///
    /// Each update replaces values from the same snapshot. For example, two concurrent chunks
    /// that increment a saved counter from 1 both propose 2. Use [`Self::compress`] for state
    /// that must accumulate every chunk.
    ///
    /// # Errors
    ///
    /// Returns an error without mutating the [`StatefulCompressor`] if any update came from a
    /// different compressor, came from a stale snapshot, or is out of contiguous `0..n` offset
    /// order.
    pub fn commit(
        &mut self,
        updates: impl IntoIterator<Item = CompressionUpdate>,
    ) -> VortexResult<()> {
        let updates: Vec<CompressionUpdate> = updates.into_iter().collect();
        for (expected_offset, update) in updates.iter().enumerate() {
            vortex_ensure!(
                update.compressor_id == self.id,
                "cannot commit update from a different stateful compressor"
            );
            vortex_ensure!(
                update.base_chunk_index == self.chunks_committed,
                "cannot commit update from a stale snapshot (expected chunk {}, got {})",
                self.chunks_committed,
                update.base_chunk_index,
            );
            vortex_ensure!(
                update.offset == expected_offset,
                "cannot commit out-of-order snapshot update (expected offset {}, got {})",
                expected_offset,
                update.offset,
            );
        }

        self.apply(updates.into_iter().map(|update| update.recorded));
        Ok(())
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

    /// Applies committed recordings from one or more chunks in offset order.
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

    /// Computes the recommended chunk limit for the next snapshot window.
    fn max_snapshot_chunks(&self) -> NonZeroUsize {
        let history = self.history();
        if history.chunks_committed() == 0 {
            return NonZeroUsize::MIN;
        }

        let compressor = &self.compressor;
        let mut limit = MAX_SNAPSHOT_CHUNKS;
        // Structural roots never run selection themselves. Only a real winner
        // can have a pending comparison that should end this snapshot window.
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
                limit = limit.min(usize::try_from(remaining + 1).unwrap_or(MAX_SNAPSHOT_CHUNKS));
            }
        }
        NonZeroUsize::new(limit).unwrap_or(NonZeroUsize::MIN)
    }
}

/// Immutable snapshot of a [`StatefulCompressor`] for compressing chunks concurrently.
///
/// Clone and share across worker threads, compress chunks at deterministic offsets `0..n` via
/// [`Self::compress`], and pass the returned [`CompressionUpdate`]s in offset order to
/// [`StatefulCompressor::commit`].
#[derive(Debug, Clone)]
pub struct CompressorSnapshot {
    /// Owning compressor ID.
    compressor_id: u64,
    /// Fixed compressor configuration shared by this snapshot.
    compressor: Arc<CascadingCompressor>,
    /// Committed plan snapshot shared read-only by all chunks in this window.
    plan: Option<Arc<CompressionPlan>>,
    /// Committed chunk count when this snapshot was taken.
    base_chunk_index: u64,
    /// Recommended maximum number of chunks to compress against this snapshot.
    max_chunks: NonZeroUsize,
}

impl CompressorSnapshot {
    /// Recommended maximum number of chunks to compress against this snapshot before committing.
    pub fn max_chunks(&self) -> NonZeroUsize {
        self.max_chunks
    }

    /// Compresses the chunk at zero-based `offset` within this snapshot window.
    ///
    /// Returns the compressed array and an opaque [`CompressionUpdate`] to pass to
    /// [`StatefulCompressor::commit`] in offset order.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        &self,
        offset: usize,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressionUpdate)> {
        let chunk_index = self
            .base_chunk_index
            .saturating_add(u64::try_from(offset).unwrap_or(u64::MAX));
        let (output, recorded) = self.compressor.compress_recording(
            array,
            self.plan.clone(),
            chunk_index,
            offset,
            ctx,
        )?;
        let update = CompressionUpdate {
            compressor_id: self.compressor_id,
            base_chunk_index: self.base_chunk_index,
            offset,
            recorded,
        };
        Ok((output, update))
    }
}

/// Opaque per-chunk update produced by [`CompressorSnapshot::compress`] and committed via
/// [`StatefulCompressor::commit`].
#[derive(Debug)]
pub struct CompressionUpdate {
    /// Owning compressor ID.
    compressor_id: u64,
    /// Committed chunk count when the originating snapshot was taken.
    base_chunk_index: u64,
    /// Zero-based chunk offset within the snapshot window.
    offset: usize,
    /// Recorded cascade plan and scheme-state updates for this chunk.
    recorded: RecordedPlan,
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
