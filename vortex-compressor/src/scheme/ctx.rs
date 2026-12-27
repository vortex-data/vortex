// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression context for recursive compression.

use std::fmt;
use std::sync::Arc;

use vortex_error::VortexExpect;

use crate::compressor::NodeVisit;
use crate::compressor::ROOT_SCHEME_ID;
use crate::scheme::SchemeId;
use crate::stats::GenerateStatsOptions;

// TODO(connor): Why is this 3??? This doesn't seem smart or adaptive.
/// Maximum cascade depth for compression.
pub const MAX_CASCADE: usize = 3;

/// Context passed through recursive compression calls.
///
/// Tracks the cascade history (which schemes and child indices have been applied in the current
/// chain) so the compressor can enforce exclusion rules and prevent cycles.
#[derive(Debug, Clone)]
pub struct CompressorContext {
    /// Whether the array being compressed is a subsample of the array the estimate is for.
    is_sample: bool,

    /// Whether we're compressing only to measure a ratio, with the output discarded.
    is_trial: bool,

    /// Whether this call is running inside speculative estimation (including whole-input trials
    /// whose output may still lose to another scheme).
    is_estimating: bool,

    /// This chunk's visit of the current node for stateful compression, absent in stateless mode.
    ///
    /// Speculative estimation only reads the results of contests from it.
    node: Option<Arc<NodeVisit>>,

    /// Remaining cascade depth allowed.
    allowed_cascading: usize,

    /// Merged stats options from all eligible schemes at this compression site.
    merged_stats_options: GenerateStatsOptions,

    // TODO(connor): Replace this with an `im::Vector`
    /// The cascade chain: `(scheme_id, child_index)` pairs from root to current depth.
    /// Used for self-exclusion, push rules ([`descendant_exclusions`]), and pull rules
    /// ([`ancestor_exclusions`]).
    ///
    /// [`descendant_exclusions`]: crate::scheme::Scheme::descendant_exclusions
    /// [`ancestor_exclusions`]: crate::scheme::Scheme::ancestor_exclusions
    cascade_history: Vec<(SchemeId, usize)>,
}

impl CompressorContext {
    /// Creates a new `CompressorContext`.
    ///
    /// This should **only** be created by the compressor.
    pub(crate) fn new() -> Self {
        Self {
            is_sample: false,
            is_trial: false,
            is_estimating: false,
            node: None,
            allowed_cascading: MAX_CASCADE,
            merged_stats_options: GenerateStatsOptions::default(),
            cascade_history: Vec::new(),
        }
    }
}

impl CompressorContext {
    /// Whether the array being compressed is a subsample of the array the estimate is for.
    ///
    /// Schemes check this before drawing conclusions that hold only for a whole array, such as
    /// that it is constant or a sequence.
    pub fn is_sample(&self) -> bool {
        self.is_sample
    }

    /// Whether this compression only measures a ratio and its output is discarded.
    ///
    /// This holds for every subsample, and also for a whole array that is compressed to score a
    /// candidate whose output is not kept. Schemes check this to skip work that only pays off in
    /// the output that is kept, such as trying a candidate that itself runs nested trials.
    pub fn is_trial(&self) -> bool {
        self.is_trial
    }

    /// Returns the merged stats generation options for this compression site.
    pub fn merged_stats_options(&self) -> GenerateStatsOptions {
        self.merged_stats_options
    }

    /// Returns the cascade chain of `(scheme_id, child_index)` pairs.
    pub fn cascade_history(&self) -> &[(SchemeId, usize)] {
        &self.cascade_history
    }

    /// Returns a display wrapper for the current cascade ancestry.
    pub(crate) fn cascade_path(&self) -> impl fmt::Display + '_ {
        CascadePath(&self.cascade_history)
    }

    /// Returns the current cascade ancestry depth.
    pub(crate) fn cascade_depth(&self) -> usize {
        self.cascade_history.len()
    }

    /// Whether cascading is exhausted (no further cascade levels allowed).
    ///
    /// This should only be used in the implementation of a [`Scheme`](crate::scheme::Scheme) if the
    /// scheme knows that it's child _must_ be compressed for it to make any sense being chosen.
    pub fn finished_cascading(&self) -> bool {
        self.allowed_cascading == 0
    }

    /// Returns a context that disallows further cascading.
    pub fn as_leaf(mut self) -> Self {
        self.allowed_cascading = 0;
        self
    }

    /// Returns a context with the given stats options.
    pub(crate) fn with_merged_stats_options(mut self, opts: GenerateStatsOptions) -> Self {
        self.merged_stats_options = opts;
        self
    }

    /// Attaches the chunk's visit of a node for stateful compression.
    pub(crate) fn with_node(mut self, node: Arc<NodeVisit>) -> Self {
        self.node = Some(node);
        self
    }

    /// Borrows the chunk's visit of the node at this cascade position, if this compression can
    /// replay and record plans there.
    ///
    /// Speculative estimation cannot: the scheme can still lose, so its children must not record
    /// winners before that choice is made.
    pub(crate) fn node(&self) -> Option<&Arc<NodeVisit>> {
        self.node.as_ref().filter(|_| !self.is_estimating)
    }

    /// Returns the winner of the contest `index` at this cascade position, if it is settled.
    pub(crate) fn contest_winner(&self, index: usize) -> Option<SchemeId> {
        self.node.as_ref()?.contest_winner(index)
    }

    /// Returns a context marked as compressing a subsample, which is also a trial.
    pub fn with_sampling(mut self) -> Self {
        self.is_sample = true;
        self.with_trial()
    }

    /// Returns a context marked as a trial whose output is discarded.
    pub fn with_trial(mut self) -> Self {
        self.is_trial = true;
        self.is_estimating = true;
        self
    }

    /// Marks this context as speculative estimation without setting `is_trial` or `is_sample`.
    pub(crate) fn with_estimating(mut self) -> Self {
        self.is_estimating = true;
        self
    }

    /// Returns a fresh root context for a structural child (such as a struct field or list
    /// element), preserving sampling/trial mode while descending into the child's [`NodeVisit`].
    pub(crate) fn structural_child(&self, owner: SchemeId, index: usize) -> Self {
        Self {
            is_sample: self.is_sample,
            is_trial: self.is_trial,
            is_estimating: self.is_estimating,
            node: self.node.as_ref().map(|node| node.child(owner, index)),
            ..Self::new()
        }
    }

    /// Structural root context for list/listview metadata (offsets or sizes), preserving root
    /// exclusions while tracking state under its own child node.
    pub(crate) fn list_metadata(&self, index: usize) -> Self {
        let mut child = self.structural_child(ROOT_SCHEME_ID, index);
        child.cascade_history.push((ROOT_SCHEME_ID, index));
        child.allowed_cascading -= 1;
        child
    }

    /// Descends one level in the cascade, recording the current scheme and which child is
    /// being compressed.
    ///
    /// The `child_index` identifies which child of the scheme is being compressed (e.g. for
    /// Dict: values=0, codes=1).
    pub(crate) fn descend_with_scheme(mut self, id: SchemeId, child_index: usize) -> Self {
        self.allowed_cascading = self
            .allowed_cascading
            .checked_sub(1)
            .vortex_expect("cannot descend: cascade depth exhausted");
        self.node = self.node.as_ref().map(|node| node.child(id, child_index));
        self.cascade_history.push((id, child_index));
        self
    }
}

/// Display wrapper for a cascade ancestry path.
struct CascadePath<'a>(&'a [(SchemeId, usize)]);

impl fmt::Display for CascadePath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("root");
        }

        for (index, (scheme_id, child_index)) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str(" > ")?;
            }

            if *scheme_id == ROOT_SCHEME_ID {
                write!(f, "root[{child_index}]")?;
            } else {
                write!(f, "{scheme_id}[{child_index}]")?;
            }
        }

        Ok(())
    }
}
