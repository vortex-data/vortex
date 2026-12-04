// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cascading array compression implementation.

mod cascade;
mod constant;
mod encoded;
mod sample;
mod select;
mod structural;

use std::sync::Arc;

pub(crate) use cascade::TrialOutput;
pub(crate) use cascade::TrialOutputs;
pub(crate) use cascade::exact_uncompressed_size;
pub(crate) use sample::estimate_compression_ratio_with_sampling;
pub use sample::sample_aligned_chunks;
pub(crate) use sample::sample_slices;
pub(crate) use structural::leaf_validity_slot;
use vortex_array::ArrayRef;
use vortex_array::arrays::Masked;
use vortex_array::arrays::masked::MaskedArraySlotsExt;

use crate::builtins::IntDictScheme;
use crate::scheme::ChildPolicy;
use crate::scheme::ChildSelection;
use crate::scheme::CompressorContext;
use crate::scheme::DescendantExclusion;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;

/// Synthetic scheme ID used for the compressor's own root-level cascading.
pub(crate) const ROOT_SCHEME_ID: SchemeId = SchemeId {
    name: "vortex.compressor.root",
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
    /// The enabled compression schemes.
    schemes: Vec<&'static dyn Scheme>,

    /// Descendant exclusion rules for the compressor's own cascading (e.g. excluding Dict from
    /// list offsets).
    root_exclusions: Vec<DescendantExclusion>,

    /// Overrides schemes' decisions about which children to compress.
    child_policy: Option<Arc<dyn ChildPolicy>>,

    /// Whether built-in constant encoding (`vortex.constant`) is allowed.
    allow_constant: bool,

    /// Whether built-in masked-constant encoding (`vortex.masked`) is allowed.
    allow_masked: bool,

    /// Compresses the storage children of Variant arrays in place of this compressor, if set.
    variant_storage: Option<Arc<CascadingCompressor>>,

    /// Whether an integer entropy-coding scheme (such as `vortex.int.pco`) is enabled in `schemes`.
    has_int_entropy_scheme: bool,
}

impl CascadingCompressor {
    /// Creates a new compressor with the given schemes.
    ///
    /// Root-level exclusion rules (e.g. excluding Dict from list offsets) are built automatically.
    pub fn new(schemes: Vec<&'static dyn Scheme>) -> Self {
        // Root exclusion: exclude IntDict from list/listview offsets (monotonically
        // increasing data where dictionary encoding is wasteful).
        let root_exclusions = vec![DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(structural::root_list_children::OFFSETS),
        }];
        let has_int_entropy_scheme = schemes.iter().any(|s| s.is_int_entropy_coder());

        Self {
            schemes,
            root_exclusions,
            child_policy: None,
            allow_constant: true,
            allow_masked: true,
            variant_storage: None,
            has_int_entropy_scheme,
        }
    }

    /// Returns whether `schemes` includes an integer entropy coder (such as `vortex.int.pco`).
    pub(crate) fn has_int_entropy_scheme(&self) -> bool {
        self.has_int_entropy_scheme
    }

    /// Returns whether `array` (unwrapping `Masked`) is directly encoded by a registered integer
    /// entropy coder (`Scheme::is_int_entropy_coder`).
    pub(crate) fn is_int_entropy_encoded(&self, array: &ArrayRef) -> bool {
        let inner = match array.as_opt::<Masked>() {
            Some(masked) => masked.child(),
            None => array,
        };
        let id = inner.encoding_id();
        self.schemes
            .iter()
            .any(|s| s.is_int_entropy_coder() && s.produced_encodings().contains(&id))
    }

    /// Returns whether `array` (unwrapping `Masked`) is directly encoded by a registered
    /// run-encoding scheme (`Scheme::is_run_encoding`).
    pub(crate) fn is_run_encoded(&self, array: &ArrayRef) -> bool {
        let inner = match array.as_opt::<Masked>() {
            Some(masked) => masked.child(),
            None => array,
        };
        let id = inner.encoding_id();
        self.schemes
            .iter()
            .any(|s| s.is_run_encoding() && s.produced_encodings().contains(&id))
    }

    /// Returns whether an eligible peer scheme in `compress_ctx` is a run-encoding scheme
    /// (`Scheme::is_run_encoding`) that directly produces `array`'s encoding (unwrapping `Masked`).
    pub(crate) fn has_matching_peer_run_encoding(
        &self,
        array: &ArrayRef,
        compress_ctx: &CompressorContext,
    ) -> bool {
        let inner = match array.as_opt::<Masked>() {
            Some(masked) => masked.child(),
            None => array,
        };
        let id = inner.encoding_id();
        self.schemes.iter().any(|s| {
            s.is_run_encoding()
                && compress_ctx.has_peer_scheme(s.id())
                && s.produced_encodings().contains(&id)
        })
    }

    /// Sums fixed-overhead bytes reported by registered schemes' [`Scheme::fixed_nbytes`] hooks
    /// across `array`'s tree, returning `(raw_fixed_bytes, scaled_fixed_bytes)` for
    /// `full_valid_rows`.
    pub(crate) fn scaled_tree_fixed_nbytes(
        &self,
        array: &ArrayRef,
        full_valid_rows: usize,
    ) -> (u64, f64) {
        let mut raw_fixed = 0u64;
        let mut scaled_fixed = 0.0f64;
        for node in array.depth_first_traversal() {
            let node_id = node.encoding_id();
            for scheme in &self.schemes {
                if !scheme.produced_encodings().contains(&node_id) {
                    continue;
                }
                let fixed = scheme.fixed_nbytes(&node);
                if fixed > 0 {
                    raw_fixed = raw_fixed.saturating_add(fixed);
                    let chunks = scheme
                        .fixed_nbytes_chunk_rows()
                        .map_or(1, |chunk_rows| full_valid_rows.div_ceil(chunk_rows).max(1))
                        as f64;
                    scaled_fixed += (fixed as f64) * chunks;
                    break;
                }
            }
        }
        (raw_fixed, scaled_fixed)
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
