// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Read-only history views exposed to [`SelectionPolicy`](crate::SelectionPolicy).

use crate::scheme::SchemeId;

/// Returns `true` if `ratio` lies within `[baseline * (1 - max_deviation), baseline / (1 - max_deviation)]`.
#[allow(dead_code)]
pub(crate) fn ratio_within(ratio: f64, baseline: f64, max_deviation: f64) -> bool {
    let keep = 1.0 - max_deviation;
    ratio >= baseline * keep && ratio * keep <= baseline
}

/// Read-only view of committed history at the current cascade node.
///
/// Exposed to [`SelectionPolicy::select`](crate::SelectionPolicy::select) via
/// [`SchemeSelector::history`](crate::SchemeSelector::history).
#[derive(Debug, Clone)]
pub struct NodeHistory {
    /// Zero-based deterministic chunk index within the [`StatefulCompressor`](crate::StatefulCompressor).
    chunk_index: u64,
}

impl NodeHistory {
    /// Returns an empty history for stateless or unrecorded compression.
    pub(crate) fn empty(chunk_index: u64) -> Self {
        Self { chunk_index }
    }

    /// Returns the deterministic zero-based chunk index within the stateful compressor.
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
    }

    /// Returns the scheme that last won at this cascade node, if any.
    pub fn last_winner(&self) -> Option<SchemeId> {
        None
    }

    /// Returns the baseline compression ratio recorded at this node, if any.
    pub fn baseline_ratio(&self) -> Option<f64> {
        None
    }

    /// Returns the number of replays since the last baseline update at this node.
    pub fn replays(&self) -> usize {
        0
    }

    /// Returns whether `scheme` currently has saved state at this node.
    pub fn has_state(&self, _scheme: SchemeId) -> bool {
        false
    }

    /// Returns `true` if `ratio` is within `max_deviation` of [`Self::baseline_ratio`].
    ///
    /// Returns `false` when no baseline ratio has been recorded yet.
    pub fn ratio_within(&self, ratio: f64, max_deviation: f64) -> bool {
        self.baseline_ratio()
            .is_some_and(|baseline| ratio_within(ratio, baseline, max_deviation))
    }
}

/// Read-only summary of a [`StatefulCompressor`](crate::StatefulCompressor)'s committed progress.
///
/// Passed to [`SelectionPolicy::batch_limit`](crate::SelectionPolicy::batch_limit).
#[derive(Debug, Clone, Copy)]
pub struct StreamHistory {
    /// Total chunks committed so far.
    chunks_committed: u64,
}

impl StreamHistory {
    /// Creates a summary from committed stream progress.
    pub(crate) fn new(chunks_committed: u64) -> Self {
        Self { chunks_committed }
    }

    /// Total chunks committed to the compressor so far.
    pub fn chunks_committed(&self) -> u64 {
        self.chunks_committed
    }

    /// Whether a previous chunk established a reusable plan.
    pub fn has_plan(&self) -> bool {
        false
    }

    /// Current root-level winning scheme, if any.
    pub fn root_winner(&self) -> Option<SchemeId> {
        None
    }

    /// Replays since the last baseline update at the root node.
    pub fn replays(&self) -> usize {
        0
    }
}
