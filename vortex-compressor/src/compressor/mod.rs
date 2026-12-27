// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cascading array compression implementation.

mod cascade;
mod column;
mod constant;
mod contest;
mod encoded;
mod plan_reuse;
mod profile;
mod sample;
mod select;
mod structural;

use std::num::NonZeroU64;
use std::sync::Arc;

pub(crate) use cascade::TrialOutput;
pub(crate) use cascade::exact_uncompressed_size;
pub use column::ChunkOutcome;
pub use column::ChunkPlan;
pub use column::ColumnCompressor;
use parking_lot::Mutex;
pub(crate) use plan_reuse::CachedPlan;
pub(crate) use plan_reuse::ColumnState;
pub(crate) use plan_reuse::NodeEvent;
pub(crate) use plan_reuse::NodeVisit;
pub use plan_reuse::PlanReuseOptions;
pub(crate) use plan_reuse::compression_ratio;
pub(crate) use plan_reuse::ratio_within;
pub use sample::aligned_chunk_slices;
pub(crate) use sample::estimate_compression_ratio_with_sampling;
pub use sample::sample_aligned_chunks;
pub(crate) use sample::sample_slices;
pub(crate) use structural::leaf_validity_slot;

use crate::builtins::IntDictScheme;
use crate::scheme::ChildPolicy;
use crate::scheme::ChildSelection;
use crate::scheme::DescendantExclusion;
use crate::scheme::IntoScheme;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;

/// Synthetic scheme ID used for the compressor's own root-level cascading.
pub(crate) const ROOT_SCHEME_ID: SchemeId = SchemeId {
    name: "vortex.compressor.root",
};

/// Synthetic scheme ID used to isolate validity-bitmap state from its parent node.
pub(crate) const VALIDITY_SCHEME_ID: SchemeId = SchemeId {
    name: "vortex.compressor.validity",
};

/// The main compressor type implementing cascading adaptive compression.
///
/// This compressor applies adaptive compression [`Scheme`]s to arrays based on their data types and
/// characteristics. It recursively compresses nested structures like structs and lists, and chooses
/// optimal compression schemes for leaf types.
///
/// The compressor works by:
/// 1. Canonicalizing input arrays to a standard representation.
/// 2. Pre-filtering schemes by [`Scheme::matches`] and exclusion rules.
/// 3. Evaluating each matching scheme's compression estimate and resolving deferred work.
/// 4. Encoding with the best scheme, compressing the children it registers, and verifying the
///    result is smaller.
///
/// No scheme may appear twice in a cascade chain. The compressor enforces this automatically
/// along with push/pull exclusion rules declared by each scheme.
///
/// Downstream crates usually wrap this type with a preconfigured scheme set. Use it directly when
/// embedding a custom fixed scheme list or testing scheme interactions.
#[derive(Debug, Clone)]
pub struct CascadingCompressor {
    /// Shared global scheme templates used across all columns and cascade nodes.
    schemes: Vec<Arc<dyn Scheme>>,

    /// What [`Self::compress`] learned, shared by the clones of this compressor.
    column: Arc<Mutex<ColumnState>>,

    /// Descendant exclusion rules for the compressor's own cascading (e.g. excluding Dict from
    /// list offsets).
    root_exclusions: Vec<DescendantExclusion>,

    /// Overrides schemes' decisions about which children to compress.
    child_policy: Option<Arc<dyn ChildPolicy>>,

    /// Cross-chunk plan reuse configuration, or `None` to select schemes independently per chunk.
    plan_reuse: Option<PlanReuseOptions>,

    /// Groups of schemes of which a column keeps only one.
    contests: Vec<Arc<[SchemeId]>>,

    /// Whether built-in constant encoding (`vortex.constant`) is allowed.
    allow_constant: bool,

    /// Whether built-in masked-constant encoding (`vortex.masked`) is allowed.
    allow_masked: bool,

    /// Compresses the storage children of Variant arrays in place of this compressor, if set.
    variant_storage: Option<Arc<CascadingCompressor>>,
}

impl CascadingCompressor {
    /// Creates a new compressor with no leaf schemes.
    ///
    /// Built-in constant detection and structural recursion still apply. Add schemes with
    /// [`Self::with_scheme`].
    pub fn empty() -> Self {
        Self::new(std::iter::empty::<Arc<dyn Scheme>>())
    }

    /// Creates a new compressor with the given schemes.
    ///
    /// Root-level exclusion rules (e.g. excluding Dict from list offsets) are built automatically.
    /// Cross-chunk plan reuse is enabled by default with [`PlanReuseOptions::default`].
    pub fn new(schemes: impl IntoIterator<Item = impl IntoScheme>) -> Self {
        // Root exclusion: exclude IntDict from list/listview offsets (monotonically
        // increasing data where dictionary encoding is wasteful).
        let root_exclusions = vec![DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(structural::root_list_children::OFFSETS),
        }];
        let schemes: Vec<Arc<dyn Scheme>> =
            schemes.into_iter().map(IntoScheme::into_scheme).collect();

        Self {
            schemes,
            column: Arc::default(),
            root_exclusions,
            child_policy: None,
            plan_reuse: Some(PlanReuseOptions::default()),
            contests: Vec::new(),
            allow_constant: true,
            allow_masked: true,
            variant_storage: None,
        }
    }

    /// Appends a scheme to this compressor.
    pub fn with_scheme(mut self, scheme: impl IntoScheme) -> Self {
        self.schemes.push(scheme.into_scheme());
        self
    }

    /// Configures cross-chunk plan reuse, or disables plan reuse and stateful scheme commits when
    /// `None` is passed.
    pub fn with_plan_reuse(mut self, options: Option<PlanReuseOptions>) -> Self {
        self.plan_reuse = options;
        self
    }

    /// Lets a column keep only one of `entrants`.
    ///
    /// The entrants compete on the first chunks. Once the samples hold enough data, the one with
    /// the smallest output wins, and the others are not used for the rest of the column, even if the
    /// data changes. Other schemes compete with the winner as usual.
    ///
    /// Each stream of a column, such as the values of its dictionary, has its own contest. Chunks
    /// that are compressed before the contest is settled can use any entrant. Without
    /// [plan reuse](Self::with_plan_reuse), contests have no effect.
    pub fn with_contest(mut self, entrants: impl IntoIterator<Item = SchemeId>) -> Self {
        self.contests.push(entrants.into_iter().collect());
        self
    }

    /// Returns the configured [`PlanReuseOptions`], or `None` when plan reuse is disabled.
    pub fn plan_reuse(&self) -> Option<PlanReuseOptions> {
        self.plan_reuse
    }

    /// Creates a compressor with the same configuration and empty learned state, for another column
    /// or another write.
    pub fn fork_column(&self) -> Self {
        Self {
            column: Arc::default(),
            variant_storage: self
                .variant_storage
                .as_ref()
                .map(|storage| Arc::new(storage.fork_column())),
            ..self.clone()
        }
    }

    /// Creates a compressor for the chunks of one column, or returns `None` when plan reuse is
    /// disabled.
    ///
    /// It has this compressor's configuration and empty state. The outcome of a chunk is visible to
    /// the chunk `lag` positions later, which bounds how many chunks can run concurrently. The
    /// output depends on `lag`, so do not derive it from the number of cores.
    pub fn column(&self, lag: NonZeroU64) -> Option<ColumnCompressor> {
        self.plan_reuse
            .map(|options| ColumnCompressor::new(Arc::new(self.fork_column()), options, lag))
    }

    /// Sets a policy that decides, child by child, whether to compress what schemes register,
    /// overriding the schemes' own decisions.
    pub fn with_child_policy(mut self, policy: Arc<dyn ChildPolicy>) -> Self {
        self.child_policy = Some(policy);
        self
    }

    /// Configures whether the compressor may emit built-in constant arrays (`vortex.constant`).
    pub fn with_allow_constant(mut self, allow: bool) -> Self {
        self.allow_constant = allow;
        self
    }

    /// Configures whether the compressor may wrap nullable constants in `vortex.masked`.
    pub fn with_allow_masked(mut self, allow: bool) -> Self {
        self.allow_masked = allow;
        self
    }

    /// Compresses the storage children of Variant arrays with `compressor` instead of this one.
    ///
    /// The storage of a Variant holds opaque binary values, such as its unshredded value, which
    /// can warrant other schemes than the binary columns of a table. Shredded children are still
    /// compressed by this compressor.
    pub fn with_variant_storage_compressor(mut self, compressor: CascadingCompressor) -> Self {
        self.variant_storage = Some(Arc::new(compressor));
        self
    }
}

// NB: Cascading compression logic is located in `vortex-compressor/src/compressor/cascade.rs`.

#[cfg(test)]
mod tests;
