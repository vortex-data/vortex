// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cascading array compression implementation.

mod cascade;
mod constant;
mod encoded;
mod ordered;
mod plan_reuse;
mod sample;
mod select;
mod structural;

use std::fmt::Debug;
use std::sync::Arc;

pub(crate) use cascade::TrialOutput;
pub(crate) use cascade::exact_uncompressed_size;
pub use ordered::OrderedCompressor;
pub(crate) use plan_reuse::NodeState;
pub use plan_reuse::PlanReuseOptions;
pub(crate) use plan_reuse::compression_ratio;
pub(crate) use plan_reuse::ratio_within;
pub use sample::aligned_chunk_slices;
pub(crate) use sample::estimate_compression_ratio_with_sampling;
pub use sample::sample_aligned_chunks;
pub(crate) use sample::sample_slices;
pub(crate) use structural::leaf_validity_slot;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use crate::builtins::IntDictScheme;
use crate::scheme::ChildPolicy;
use crate::scheme::ChildSelection;
use crate::scheme::DescendantExclusion;
use crate::scheme::IntoScheme;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::scheme::fork_scheme;

/// A (potentially stateful) array compressor.
///
/// One instance may compress multiple chunks of a single logical column, including concurrently
/// across threads. Call [`Self::fork`] to obtain an independent instance with fresh mutable state
/// for another column or child slot.
pub trait Compressor: Debug + Send + Sync + 'static {
    /// Compresses `array`, optionally reusing and updating internal state.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates an independent compressor with fresh mutable state and the same configuration.
    ///
    /// Stateless compressors inherit the default (`None`), allowing callers to share one [`Arc`].
    fn fork(&self) -> Option<Arc<dyn Compressor>> {
        None
    }
}

impl Compressor for Arc<dyn Compressor> {
    fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress(array, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn Compressor>> {
        self.as_ref().fork()
    }
}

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
    /// Template schemes cloned/forked for each cascade node.
    schemes: Vec<Arc<dyn Scheme>>,

    /// Root node state tree shared by clones of this compressor instance.
    root: Arc<NodeState>,

    /// Descendant exclusion rules for the compressor's own cascading (e.g. excluding Dict from
    /// list offsets).
    root_exclusions: Vec<DescendantExclusion>,

    /// Overrides schemes' decisions about which children to compress.
    child_policy: Option<Arc<dyn ChildPolicy>>,

    /// Cross-chunk plan reuse configuration, or `None` to select schemes independently per chunk.
    plan_reuse: Option<PlanReuseOptions>,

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
    /// [`Self::with_scheme`] or [`Self::with_schemes`].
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
        let root = NodeState::new(&schemes);

        Self {
            schemes,
            root,
            root_exclusions,
            child_policy: None,
            plan_reuse: Some(PlanReuseOptions::default()),
            allow_constant: true,
            allow_masked: true,
            variant_storage: None,
        }
    }

    /// Appends a scheme to this compressor.
    pub fn with_scheme(mut self, scheme: impl IntoScheme) -> Self {
        self.schemes.push(scheme.into_scheme());
        self.root = NodeState::new(&self.schemes);
        self
    }

    /// Appends multiple schemes to this compressor.
    pub fn with_schemes(mut self, schemes: impl IntoIterator<Item = impl IntoScheme>) -> Self {
        self.schemes
            .extend(schemes.into_iter().map(IntoScheme::into_scheme));
        self.root = NodeState::new(&self.schemes);
        self
    }

    /// Configures cross-chunk plan reuse, or disables plan reuse and stateful scheme commits when
    /// `None` is passed.
    pub fn with_plan_reuse(mut self, options: Option<PlanReuseOptions>) -> Self {
        self.plan_reuse = options;
        self
    }

    /// Returns the configured [`PlanReuseOptions`], or `None` when plan reuse is disabled.
    pub fn plan_reuse(&self) -> Option<PlanReuseOptions> {
        self.plan_reuse
    }

    /// Creates an independent compressor with the same configuration and freshly forked stateful
    /// schemes and empty node state.
    pub fn fork_fresh(&self) -> Self {
        let schemes: Vec<Arc<dyn Scheme>> = self.schemes.iter().map(fork_scheme).collect();
        let root = NodeState::new(&schemes);
        Self {
            schemes,
            root,
            root_exclusions: self.root_exclusions.clone(),
            child_policy: self.child_policy.clone(),
            plan_reuse: self.plan_reuse,
            allow_constant: self.allow_constant,
            allow_masked: self.allow_masked,
            variant_storage: self
                .variant_storage
                .as_ref()
                .map(|storage| Arc::new(storage.fork_fresh())),
        }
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

impl Compressor for CascadingCompressor {
    fn compress(&self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        CascadingCompressor::compress(self, array, ctx)
    }

    fn fork(&self) -> Option<Arc<dyn Compressor>> {
        self.plan_reuse
            .is_some()
            .then(|| Arc::new(self.fork_fresh()) as Arc<dyn Compressor>)
    }
}

// NB: Cascading compression logic is located in `vortex-compressor/src/compressor/cascade.rs`.

#[cfg(test)]
mod tests;
