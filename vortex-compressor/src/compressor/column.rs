// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A stateful compressor for the chunks of one column.

use std::num::NonZeroU64;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use super::CascadingCompressor;
use super::ColumnState;
use super::NodeVisit;
use super::PlanReuseOptions;
use crate::scheme::CompressorContext;

/// Compresses the chunks of one column, carrying what it learned from chunk to chunk.
///
/// The work on a chunk has three steps:
///
/// 1. [`plan`](Self::plan) takes a snapshot of the state. It is cheap and runs in chunk order.
/// 2. [`ChunkPlan::compress`] compresses the chunk against the snapshot. It changes no shared
///    state, so chunks can run concurrently.
/// 3. [`observe`](Self::observe) applies the outcome to the state. It is cheap and runs in chunk
///    order.
///
/// # Determinism
///
/// The output for a chunk depends on the chunk and on the outcomes that were observed before it was
/// planned. A caller that observes exactly [`required_outcomes`](Self::required_outcomes) outcomes
/// before each plan gets the same output whatever its concurrency.
#[derive(Debug, Clone)]
pub struct ColumnCompressor {
    /// The configuration, whose own state is not used.
    compressor: Arc<CascadingCompressor>,
    /// How the column reuses plans.
    options: PlanReuseOptions,
    /// What the column learned.
    state: ColumnState,
    /// The number of outcomes that were observed.
    observed: u64,
    /// The outcome of a chunk is visible to the chunk this many positions later.
    lag: NonZeroU64,
}

impl ColumnCompressor {
    /// Creates a column compressor with empty state.
    pub(super) fn new(
        compressor: Arc<CascadingCompressor>,
        options: PlanReuseOptions,
        lag: NonZeroU64,
    ) -> Self {
        Self {
            compressor,
            options,
            state: ColumnState::default(),
            observed: 0,
            lag,
        }
    }

    /// Returns how many outcomes, from the first chunk on, have to be observed before the next
    /// [`plan`](Self::plan).
    ///
    /// Each chunk waits for the chunk `lag` positions before it. Every chunk also waits for the
    /// first one, so that a column does not start with `lag` independent selections.
    pub fn required_outcomes(&self) -> u64 {
        let planned = self.state.planned();
        (planned + 1)
            .saturating_sub(self.lag.get())
            .max(planned.min(1))
    }

    /// Returns how many outcomes were observed.
    pub fn observed_outcomes(&self) -> u64 {
        self.observed
    }

    /// Plans the next chunk of the column.
    pub fn plan(&mut self) -> ChunkPlan {
        ChunkPlan {
            compressor: Arc::clone(&self.compressor),
            visit: self.state.plan(self.lag.get()),
        }
    }

    /// Applies the outcome of the first chunk that was not observed yet.
    pub fn observe(&mut self, outcome: ChunkOutcome) {
        self.state.observe(&outcome.0, self.options);
        self.observed += 1;
    }
}

/// An immutable plan for one chunk. See [`ColumnCompressor`].
#[derive(Debug)]
pub struct ChunkPlan {
    /// The configuration.
    compressor: Arc<CascadingCompressor>,
    /// The snapshot that the chunk reads.
    visit: Arc<NodeVisit>,
}

impl ChunkPlan {
    /// Compresses the chunk, and returns what later chunks can learn from it.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        self,
        chunk: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, ChunkOutcome)> {
        let compress_ctx = CompressorContext::new().with_node(Arc::clone(&self.visit));
        let compressed = self
            .compressor
            .compress_with_ctx(chunk, compress_ctx, exec_ctx)?;
        Ok((compressed, ChunkOutcome(self.visit)))
    }
}

/// What a column can learn from one compressed chunk. See [`ColumnCompressor::observe`].
#[derive(Debug)]
pub struct ChunkOutcome(Arc<NodeVisit>);
