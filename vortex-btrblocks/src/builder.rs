// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Builder for configuring `BtrBlocksCompressor` instances.

use std::sync::Arc;

use vortex_array::ArrayId;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Masked;
use vortex_array::arrays::patched::bool_patches_id;
use vortex_array::arrays::patched::float_patches_id;
use vortex_array::arrays::patched::integer_patches_id;
use vortex_bit_split::bit_split_id;
use vortex_decimal_byte_parts::decimal_byte_parts_v2_id;
use vortex_fastlanes::bitpacked_v2_id;
use vortex_fastlanes::for_v2_id;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_set::HashSet;

use crate::BtrBlocksCompressor;
use crate::CascadingCompressor;
use crate::ChildPolicy;
use crate::CompressionSessionExt;
use crate::Scheme;
use crate::SchemeExt;
use crate::SchemeId;
use crate::allowed_ids::AllowedIds;
use crate::schemes::binary;
use crate::schemes::boolean;
use crate::schemes::fixed_size_list;
use crate::schemes::float;
use crate::schemes::integer;
use crate::schemes::string;

/// The preset a [`BtrBlocksCompressorBuilder`] builds with.
///
/// Every mode except [`All`](Self::All) excludes some schemes in
/// [`build`](BtrBlocksCompressorBuilder::build).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompressionMode {
    /// Excludes nothing. Set by [`empty`](BtrBlocksCompressorBuilder::empty).
    All,
    /// Excludes Zstd and Pco, except that Zstd stays for the binary storage of Variant arrays.
    /// Set by [`from_session`](BtrBlocksCompressorBuilder::from_session).
    Default,
    /// Excludes buffer-level Zstd, keeping Zstd for strings and binary and Pco for numerics.
    /// Set by [`with_compact`](BtrBlocksCompressorBuilder::with_compact).
    Compact,
    /// Excludes schemes without CUDA kernel support, keeping FSST for strings and both Zstd
    /// schemes for binary. Set by
    /// [`only_cuda_compatible`](BtrBlocksCompressorBuilder::only_cuda_compatible).
    Cuda,
}

impl CompressionMode {
    /// Returns the schemes [`build`](BtrBlocksCompressorBuilder::build) drops in this mode.
    fn excluded_schemes(self) -> Vec<SchemeId> {
        let mut excluded = Vec::new();
        match self {
            Self::All => {}
            Self::Default => {
                // `BoolPivcoScheme` trades CPU decode time on validity bitmaps for space; keep it
                // in `CompressionMode::Compact` alongside `Zstd` and `Pco`.
                excluded.push(boolean::BoolPivcoScheme.id());
                #[cfg(feature = "zstd")]
                excluded.extend([
                    string::ZstdScheme.id(),
                    binary::ZstdScheme.id(),
                    binary::ZstdBuffersScheme.id(),
                ]);
                #[cfg(feature = "pco")]
                excluded.extend([integer::PcoScheme.id(), float::PcoScheme.id()]);
            }
            Self::Compact => {
                #[cfg(feature = "zstd")]
                excluded.push(binary::ZstdBuffersScheme.id());
                #[cfg(feature = "pco")]
                excluded.extend([integer::BinnedIntScheme.id(), float::BinnedFloatScheme.id()]);
            }
            Self::Cuda => {
                // Keep ALP-RD, which has a CUDA decoder; FSST, which has a CUDA decoder and direct
                // Arrow offset-based export; and string dictionaries, which the CUDA dictionary
                // gather decodes into views over the decoded values. Other string fragmentation
                // schemes, binary dictionaries, and standalone VarBin still require unsupported
                // decode paths.
                excluded.extend([
                    boolean::BoolRunEndScheme.id(),
                    boolean::BoolSparseScheme.id(),
                    boolean::BoolPivcoScheme.id(),
                    integer::IntRLEScheme.id(),
                    integer::PiecewiseSequenceScheme.id(),
                    float::FloatRLEScheme.id(),
                    string::NullDominatedSparseScheme.id(),
                    fixed_size_list::FixedSizeListSparseScheme.id(),
                    binary::BinaryDictScheme.id(),
                    binary::VarBinScheme.id(),
                    // No CUDA decoder for PIVCO wavelet trees yet.
                    integer::PivcoScheme.id(),
                    integer::BinnedIntScheme.id(),
                    float::BinnedFloatScheme.id(),
                ]);
                // Both binary Zstd schemes are kept. Buffer-level compression preserves binary
                // arrays' buffer layout for zero-conversion GPU decompression, but belongs to the
                // opt-in `zstd` edition, so the session's enabled editions decide which of the
                // two is kept.
                #[cfg(feature = "zstd")]
                excluded.push(string::ZstdScheme.id());
                #[cfg(feature = "pco")]
                excluded.extend([integer::PcoScheme.id(), float::PcoScheme.id()]);
            }
        }
        excluded
    }

    /// Returns the mode-specific implementation of `scheme`, if any, or `scheme` itself.
    fn scheme_for_mode(self, scheme: &'static dyn Scheme) -> &'static dyn Scheme {
        if self == Self::Cuda {
            if scheme.id() == integer::SparseScheme.id() {
                return &integer::CudaSparseScheme;
            }
            if scheme.id() == float::ALPRDScheme.id() {
                return &float::CudaALPRDScheme;
            }
        }
        scheme
    }

    /// Returns the schemes of [`excluded_schemes`](Self::excluded_schemes) that
    /// [`build`](BtrBlocksCompressorBuilder::build) keeps for the storage children of Variant
    /// arrays.
    ///
    /// An unshredded Variant value is an opaque binary blob that the lightweight schemes cannot
    /// compress, so the default preset would otherwise store it raw.
    fn variant_storage_schemes(self) -> Vec<SchemeId> {
        match self {
            #[cfg(feature = "zstd")]
            Self::Default => vec![binary::ZstdScheme.id()],
            _ => Vec::new(),
        }
    }

    /// Returns the serialized IDs [`build`](BtrBlocksCompressorBuilder::build) disallows in this
    /// mode, on top of the session's restrictions.
    fn excluded_encodings(self) -> Vec<ArrayId> {
        match self {
            Self::All | Self::Default | Self::Compact => Vec::new(),
            // Multi-part DecimalByteParts arrays, BitSplit arrays, FoR arrays with per-chunk
            // references, BitPacked arrays with per-block bit widths and Patched arrays have no
            // CUDA decode kernel. Without BitSplit and Patched, ALP-RD and patches stay in the
            // legacy encodings, which CUDA decodes.
            Self::Cuda => vec![
                bit_split_id(),
                decimal_byte_parts_v2_id(),
                for_v2_id(),
                bitpacked_v2_id(),
                bool_patches_id(),
                integer_patches_id(),
                float_patches_id(),
            ],
        }
    }
}

/// Builder for creating configured [`BtrBlocksCompressor`] instances.
///
/// [`from_session`](Self::from_session) starts from the schemes registered in the session's
/// [`CompressionSession`](crate::CompressionSession), in registration order, and
/// [`build`](Self::build) excludes some of them: by default Zstd and Pco.
/// [`with_compact`](Self::with_compact) and [`only_cuda_compatible`](Self::only_cuda_compatible)
/// switch to a different preset.
///
/// The builder also tracks which serialized array IDs its schemes may produce, taken from the
/// session's registered arrays and enabled editions. [`build`](Self::build) drops every scheme
/// that produces a disallowed ID.
///
/// # Examples
///
/// ```rust
/// use vortex_btrblocks::{BtrBlocksCompressorBuilder, CompressionSession, Scheme, SchemeExt};
/// use vortex_btrblocks::schemes::integer::IntDictScheme;
/// use vortex_session::VortexSession;
///
/// let session = VortexSession::empty().with::<CompressionSession>();
///
/// // Compressor with the session's schemes, restricted to the encodings it allows. This session
/// // enables no editions, so every scheme is dropped.
/// let compressor = BtrBlocksCompressorBuilder::from_session(&session).build();
///
/// // Remove specific schemes.
/// let compressor = BtrBlocksCompressorBuilder::from_session(&session)
///     .exclude_schemes([IntDictScheme.id()])
///     .build();
/// ```
#[derive(Debug, Clone)]
pub struct BtrBlocksCompressorBuilder {
    schemes: Vec<&'static dyn Scheme>,
    pub(crate) allowed: AllowedIds,
    mode: CompressionMode,
    child_policy: Option<Arc<dyn ChildPolicy>>,
}

impl BtrBlocksCompressorBuilder {
    /// Creates a builder with every scheme registered in the session's
    /// [`CompressionSession`](crate::CompressionSession), allowing the serialized IDs registered
    /// in the session and permitted by its enabled editions.
    pub fn from_session(session: &VortexSession) -> Self {
        Self {
            schemes: session.compression().schemes(),
            allowed: AllowedIds::from_session(session),
            mode: CompressionMode::Default,
            child_policy: None,
        }
    }

    /// Creates a builder with no schemes registered.
    ///
    /// Useful when the caller wants explicit, scheme-by-scheme control over the compressor.
    /// Every added scheme and every serialized ID is allowed.
    pub fn empty() -> Self {
        Self {
            schemes: Vec::new(),
            allowed: AllowedIds::all(),
            mode: CompressionMode::All,
            child_policy: None,
        }
    }

    /// Adds a compression scheme not registered on the session.
    ///
    /// This allows encoding crates outside of `vortex-btrblocks` to register their own schemes
    /// with the compressor.
    ///
    /// # Panics
    ///
    /// Panics if a scheme with the same [`SchemeId`] is already present.
    pub fn with_new_scheme(mut self, scheme: &'static dyn Scheme) -> Self {
        assert!(
            !self.schemes.iter().any(|s| s.id() == scheme.id()),
            "scheme {:?} is already present in the builder",
            scheme.id(),
        );

        self.schemes.push(scheme);
        self
    }

    /// Switches to the compact preset, keeping Zstd for strings and binary and Pco for numerics.
    ///
    /// This provides better compression ratios than the default, especially for floating-point
    /// heavy datasets. The Zstd and Pco schemes are only registered with the `zstd` and `pco`
    /// features.
    pub fn with_compact(mut self) -> Self {
        self.mode = CompressionMode::Compact;
        self
    }

    /// Switches to the CUDA preset, excluding schemes without CUDA kernel support, keeping FSST
    /// for string compression and Zstd for binary compression.
    ///
    /// This preset is intended for files that will be decoded by CUDA kernels. It may choose a
    /// larger encoded representation than the default compressor.
    pub fn only_cuda_compatible(mut self) -> Self {
        self.mode = CompressionMode::Cuda;
        self
    }

    /// Removes the specified compression schemes by their [`SchemeId`].
    pub fn exclude_schemes(mut self, ids: impl IntoIterator<Item = SchemeId>) -> Self {
        let ids: HashSet<_> = ids.into_iter().collect();
        self.schemes.retain(|s| !ids.contains(&s.id()));
        self
    }

    /// Allows serialized IDs the session's enabled editions do not permit, still requiring them
    /// to be registered in the session.
    pub fn disable_editions(mut self) -> Self {
        self.allowed.editions = None;
        self
    }

    /// Allows serialized IDs regardless of the session's registered arrays and enabled editions.
    ///
    /// Serialized IDs excluded by a preset stay excluded.
    pub fn unrestricted(mut self) -> Self {
        self.allowed.registered = None;
        self.allowed.editions = None;
        self
    }

    /// Sets a policy that decides, child by child, whether to compress the children schemes
    /// register, overriding the schemes' own decisions.
    pub fn with_child_policy(mut self, policy: Arc<dyn ChildPolicy>) -> Self {
        self.child_policy = Some(policy);
        self
    }

    /// Builds the configured [`BtrBlocksCompressor`] from the schemes that its preset does not
    /// exclude and whose produced serialized IDs are all allowed.
    pub fn build(self) -> BtrBlocksCompressor {
        let allowed = self.encoding_allowed();
        let allow_constant = allowed(&Constant.id());
        let allow_masked = allowed(&Masked.id());

        // The child policy and built-in allowlist apply to the Variant storage compressor too.
        let configure = |compressor: CascadingCompressor| {
            let compressor = compressor
                .with_allow_constant(allow_constant)
                .with_allow_masked(allow_masked);
            match &self.child_policy {
                Some(policy) => compressor.with_child_policy(Arc::clone(policy)),
                None => compressor,
            }
        };

        let compressor = configure(CascadingCompressor::new(
            self.schemes_without(self.mode.excluded_schemes(), &allowed),
        ));

        // A second compressor is only needed when the storage keeps a scheme the preset drops.
        let compressor = if self.mode.variant_storage_schemes().is_empty() {
            compressor
        } else {
            compressor.with_variant_storage_compressor(configure(CascadingCompressor::new(
                self.variant_storage_schemes_with(&allowed),
            )))
        };

        BtrBlocksCompressor(compressor)
    }

    fn encoding_allowed(&self) -> impl Fn(&ArrayId) -> bool + '_ {
        let excluded_ids: HashSet<ArrayId> = self.mode.excluded_encodings().into_iter().collect();
        move |id: &ArrayId| self.allowed.is_allowed(id) && !excluded_ids.contains(id)
    }

    #[cfg(test)]
    fn allowed_schemes(&self) -> Vec<&'static dyn Scheme> {
        let allowed = self.encoding_allowed();
        self.schemes_without(self.mode.excluded_schemes(), &allowed)
    }

    /// The schemes that compress the storage children of Variant arrays.
    fn variant_storage_schemes_with(
        &self,
        allowed: &impl Fn(&ArrayId) -> bool,
    ) -> Vec<&'static dyn Scheme> {
        let kept = self.mode.variant_storage_schemes();
        let mut excluded = self.mode.excluded_schemes();
        excluded.retain(|id| !kept.contains(id));
        self.schemes_without(excluded, allowed)
    }

    fn schemes_without(
        &self,
        excluded: Vec<SchemeId>,
        allowed: &impl Fn(&ArrayId) -> bool,
    ) -> Vec<&'static dyn Scheme> {
        let excluded: HashSet<SchemeId> = excluded.into_iter().collect();
        self.schemes
            .iter()
            .copied()
            .filter(|s| !excluded.contains(&s.id()))
            .map(|s| self.mode.scheme_for_mode(s))
            .map(|s| s.refine(allowed))
            .filter(|s| s.produced_encodings().iter().all(allowed))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;
    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VTable;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::Masked;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PiecewiseSequence;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBin;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::patched::float_patches_id;
    use vortex_array::arrays::patched::integer_patches_id;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::FieldNames;
    use vortex_array::session::ArraySessionExt;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_decimal_byte_parts::DecimalByteParts;
    use vortex_decimal_byte_parts::decimal_byte_parts_v1_id;
    use vortex_edition::EDITION_DECLARATIONS;
    use vortex_edition::EDITION_FAMILIES;
    use vortex_edition::EditionSessionExt;
    use vortex_edition::PREVIEW;
    use vortex_edition::UNSTABLE;
    use vortex_edition::declarations::core::CORE_2026_08_3;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_fastlanes::bitpacked_v1_id;
    use vortex_fastlanes::bitpacked_v2_id;
    use vortex_fastlanes::for_v1_id;
    use vortex_fsst::FSST;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt;

    use super::*;
    use crate::CompressionSession;
    use crate::schemes::decimal::DECIMAL_V1;
    use crate::schemes::decimal::DECIMAL_V2;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<CompressionSession>());

    #[rstest]
    #[case::fsst_missing_codes(&string::FSSTScheme, vec![FSST.id()], false)]
    #[case::fsst_with_codes(&string::FSSTScheme, vec![FSST.id(), VarBin.id()], true)]
    #[case::decimal_v1_id(&DECIMAL_V1, vec![decimal_byte_parts_v1_id()], true)]
    #[case::decimal_both_ids(&DECIMAL_V2, vec![decimal_byte_parts_v1_id(), DecimalByteParts.id()], true)]
    #[case::bitpacking_without_patches(&integer::BITPACKING_V1, vec![bitpacked_v1_id()], false)]
    #[case::bitpacking_patched_without_constant(
        &integer::BITPACKING_V1,
        vec![bitpacked_v1_id(), integer_patches_id()],
        true
    )]
    #[case::bitpacking_v1_id(
        &integer::BITPACKING_V1,
        vec![bitpacked_v1_id(), Constant.id(), integer_patches_id()],
        true
    )]
    #[case::bitpacking_with_only_float_patches(
        &integer::BITPACKING_V1,
        vec![bitpacked_v1_id(), Constant.id(), float_patches_id()],
        true
    )]
    #[case::bitpacking_both_ids(
        &integer::BITPACKING_V1,
        vec![bitpacked_v1_id(), bitpacked_v2_id(), Constant.id(), integer_patches_id()],
        true
    )]
    #[case::bitpacking_v2_only(
        &integer::BITPACKING_V1,
        vec![bitpacked_v2_id(), Constant.id(), integer_patches_id()],
        false
    )]
    #[case::for_without_bitpacked(&integer::FOR_V1, vec![for_v1_id()], false)]
    #[case::for_with_patched_bitpacked(
        &integer::FOR_V1,
        vec![for_v1_id(), bitpacked_v1_id(), integer_patches_id()],
        true
    )]
    #[case::for_with_bitpacked(
        &integer::FOR_V1,
        vec![for_v1_id(), bitpacked_v1_id(), Constant.id(), integer_patches_id()],
        true
    )]
    #[case::alp_without_constant(
        &float::ALPScheme,
        vec![vortex_alp::ALP.id()],
        false
    )]
    #[case::alp_with_constant(
        &float::ALPScheme,
        vec![vortex_alp::ALP.id(), Constant.id(), float_patches_id()],
        true
    )]
    #[case::alp_with_only_integer_patches(
        &float::ALPScheme,
        vec![vortex_alp::ALP.id(), Constant.id(), integer_patches_id()],
        true
    )]
    #[case::alp_patched_without_constant(
        &float::ALPScheme,
        vec![vortex_alp::ALP.id(), float_patches_id()],
        true
    )]
    #[case::alprd_without_bitpacked(
        &float::ALPRDScheme,
        vec![vortex_alp::ALPRD.id(), Constant.id()],
        false
    )]
    #[case::alprd_without_constant(
        &float::ALPRDScheme,
        vec![vortex_alp::ALPRD.id(), bitpacked_v1_id()],
        false
    )]
    #[case::alprd_with_dependencies(
        &float::ALPRDScheme,
        vec![vortex_alp::ALPRD.id(), bitpacked_v1_id(), Constant.id()],
        true
    )]
    fn test_allowed_schemes(
        #[case] scheme: &'static dyn Scheme,
        #[case] allowed: Vec<ArrayId>,
        #[case] retained: bool,
    ) {
        let mut builder = BtrBlocksCompressorBuilder::empty().with_new_scheme(scheme);
        builder.allowed.editions = Some(allowed.into_iter().collect());

        assert_eq!(!builder.allowed_schemes().is_empty(), retained);
    }

    #[cfg(feature = "zstd")]
    mod variant_storage {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        use vortex_array::ArrayRef;
        use vortex_array::IntoArray;
        use vortex_array::VortexSessionExecute;
        use vortex_array::arrays::Constant;
        use vortex_array::arrays::Masked;
        use vortex_array::arrays::VarBinViewArray;
        use vortex_array::arrays::Variant;
        use vortex_array::arrays::variant::VariantArraySlotsExt;
        use vortex_array::assert_arrays_eq;
        use vortex_array::validity::Validity;
        use vortex_error::VortexResult;
        use vortex_error::vortex_err;
        use vortex_parquet_variant::ParquetVariant;
        use vortex_parquet_variant::ParquetVariantArraySlotsExt;
        use vortex_zstd::Zstd;

        use super::SESSION;
        use crate::BtrBlocksCompressorBuilder;
        use crate::ChildDecision;
        use crate::ChildPolicy;
        use crate::ChildRequest;

        /// Builds an unshredded Variant column and returns it with its value child.
        fn unshredded_variant() -> VortexResult<(ArrayRef, ArrayRef)> {
            // Each value is a Variant short string: a header byte with the length, then the bytes.
            let values: Vec<Vec<u8>> = (0..4096)
                .map(|row| {
                    let text = format!("user-{row:05}-the quick brown fox jumps over");
                    let mut value = vec![u8::try_from(text.len() << 2 | 1)?];
                    value.extend_from_slice(text.as_bytes());
                    Ok(value)
                })
                .collect::<VortexResult<_>>()?;

            let metadata =
                VarBinViewArray::from_iter_bin(vec![[1u8, 0]; values.len()]).into_array();
            let value = VarBinViewArray::from_iter_bin(&values).into_array();
            let variant = ParquetVariant::try_new(
                Validity::NonNullable,
                metadata,
                Some(value.clone()),
                None,
            )?
            .into_array();

            Ok((variant, value))
        }

        /// The default preset compresses the unshredded value of a Variant with Zstd, but it does
        /// not compress a plain Binary column with the same bytes with Zstd.
        #[test]
        fn default_uses_zstd_only_for_variant_storage() -> VortexResult<()> {
            let (variant, value) = unshredded_variant()?;

            // The test session registers no arrays, so the registry must not restrict the schemes.
            let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
                .unrestricted()
                .build();
            let mut ctx = SESSION.create_execution_ctx();

            let compressed = compressor.compress(&variant, &mut ctx)?;
            let core_storage = compressed
                .as_opt::<Variant>()
                .ok_or_else(|| vortex_err!("expected a Variant array"))?
                .core_storage()
                .clone();
            let compressed_value = core_storage
                .as_opt::<ParquetVariant>()
                .ok_or_else(|| vortex_err!("expected Parquet Variant storage"))?
                .value()
                .cloned()
                .ok_or_else(|| vortex_err!("expected a value child"))?;
            assert!(
                compressed_value.is::<Zstd>(),
                "expected Zstd, got {}",
                compressed_value.encoding_id()
            );

            let compressed_binary = compressor.compress(&value, &mut ctx)?;
            assert!(
                !compressed_binary.is::<Zstd>(),
                "expected no Zstd, got {}",
                compressed_binary.encoding_id()
            );
            Ok(())
        }

        /// Counts the children it is asked about, and keeps the decisions of the schemes.
        #[derive(Debug, Default)]
        struct CountRequests(AtomicUsize);

        impl ChildPolicy for CountRequests {
            fn decide(&self, request: &ChildRequest<'_>) -> ChildDecision {
                self.0.fetch_add(1, Ordering::Relaxed);
                request.requested
            }
        }

        /// The child policy is also asked about the children in the storage of a Variant, which a
        /// different compressor compresses in the default preset.
        #[test]
        fn child_policy_applies_to_variant_storage() -> VortexResult<()> {
            let (variant, _) = unshredded_variant()?;

            let policy = Arc::new(CountRequests::default());
            let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
                .unrestricted()
                .with_child_policy(Arc::clone(&policy) as Arc<dyn ChildPolicy>)
                .build();
            let mut ctx = SESSION.create_execution_ctx();

            compressor.compress(&variant, &mut ctx)?;

            assert!(policy.0.load(Ordering::Relaxed) > 0);
            Ok(())
        }

        /// The session allowlist and built-in gates also apply to the Variant storage compressor.
        #[test]
        fn test_allowlist_applies_to_variant_storage() -> VortexResult<()> {
            let (variant, value) = unshredded_variant()?;

            // `SESSION` registers no encodings, so Variant storage must not emit Zstd, Constant,
            // or Masked.
            let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION).build();
            let mut ctx = SESSION.create_execution_ctx();

            let compressed = compressor.compress(&variant, &mut ctx)?;
            let core_storage = compressed
                .as_opt::<Variant>()
                .ok_or_else(|| vortex_err!("expected a Variant array"))?
                .core_storage()
                .clone();
            let compressed_value = core_storage
                .as_opt::<ParquetVariant>()
                .ok_or_else(|| vortex_err!("expected Parquet Variant storage"))?
                .value()
                .cloned()
                .ok_or_else(|| vortex_err!("expected a value child"))?;
            assert_arrays_eq!(compressed_value, value, &mut ctx);
            for node in compressed.depth_first_traversal() {
                assert!(
                    !node.is::<Zstd>() && !node.is::<Constant>() && !node.is::<Masked>(),
                    "disallowed encoding emitted in Variant storage: {}",
                    node.encoding_id()
                );
            }
            Ok(())
        }
    }

    #[rstest]
    #[case::preview(false, true)]
    #[case::unregistered(true, false)]
    #[case::unstable(true, true)]
    fn piecewise_sequence_requires_an_enabled_writer(
        #[case] unstable: bool,
        #[case] registered: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        if registered {
            session.arrays().register(PiecewiseSequence);
        }
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        session.enable_edition(PREVIEW)?;
        if unstable {
            session.enable_edition(UNSTABLE)?;
        }

        let builder = BtrBlocksCompressorBuilder::from_session(&session);
        let id = integer::PiecewiseSequenceScheme.id();
        let has = |preset: &BtrBlocksCompressorBuilder| {
            preset.allowed_schemes().iter().any(|s| s.id() == id)
        };
        assert_eq!(has(&builder), unstable && registered);
        assert_eq!(has(&builder.clone().with_compact()), unstable && registered);
        assert!(!has(&builder.only_cuda_compatible()));
        Ok(())
    }

    #[rstest]
    #[case::core(false)]
    #[case::preview(true)]
    fn delta_follows_editions_in_all_writer_presets(#[case] preview: bool) -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        if preview {
            session.enable_edition(PREVIEW)?;
        }

        let builder = BtrBlocksCompressorBuilder::from_session(&session);
        let delta = integer::DeltaScheme::default().id();
        for preset in [
            builder.clone(),
            builder.clone().with_compact(),
            builder.only_cuda_compatible(),
        ] {
            assert_eq!(
                preset.allowed_schemes().iter().any(|s| s.id() == delta),
                preview
            );
        }
        Ok(())
    }

    /// Binned writes a Pivco child, so both plugins must be registered and permitted.
    #[rstest]
    #[case::stable(false, true, true)]
    #[case::unstable(true, true, true)]
    #[case::missing_pivco(true, false, true)]
    #[case::missing_binned(true, true, false)]
    fn pivco_and_binned_follow_the_unstable_edition(
        #[case] unstable: bool,
        #[case] register_pivco: bool,
        #[case] register_binned: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        if register_pivco {
            vortex_pivco::initialize(&session);
        }
        if register_binned {
            vortex_binned::initialize(&session);
        }
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        session.enable_edition(PREVIEW)?;
        if unstable {
            session.enable_edition(UNSTABLE)?;
        }

        let builder = BtrBlocksCompressorBuilder::from_session(&session);
        let compact = builder.clone().with_compact();
        let cuda = builder.clone().only_cuda_compatible();
        let pivco = integer::PivcoScheme.id();
        for id in [
            pivco,
            integer::BinnedIntScheme.id(),
            float::BinnedFloatScheme.id(),
        ] {
            let has = |preset: &BtrBlocksCompressorBuilder| {
                preset.allowed_schemes().iter().any(|s| s.id() == id)
            };
            let enabled = unstable && register_pivco && (id == pivco || register_binned);
            assert_eq!(has(&builder), enabled);
            assert_eq!(
                has(&compact),
                enabled && (id == pivco || !cfg!(feature = "pco"))
            );
            assert!(!has(&cuda));
        }
        Ok(())
    }

    /// BitPacking, FoR, ALP and Sparse store their patches in Patched arrays exactly when the
    /// enabled editions allow the Patched IDs.
    #[rstest]
    #[case::core(false)]
    #[case::unstable(true)]
    fn patched_follows_editions(#[case] unstable: bool) -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_alp::initialize(&session);
        session.arrays().register(Sparse);
        session.arrays().register(Patched);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        if unstable {
            session.enable_edition(UNSTABLE)?;
        }

        let schemes = BtrBlocksCompressorBuilder::from_session(&session).allowed_schemes();
        for (scheme, patches_id) in [
            (
                integer::BitPackingScheme::default().id(),
                integer_patches_id(),
            ),
            (integer::FoRScheme::default().id(), integer_patches_id()),
            (integer::SparseScheme.id(), integer_patches_id()),
            (float::ALPScheme.id(), float_patches_id()),
            (float::NullDominatedSparseScheme.id(), float_patches_id()),
        ] {
            let refined = schemes
                .iter()
                .find(|s| s.id() == scheme)
                .ok_or_else(|| vortex_err!("{scheme:?} was dropped"))?;
            assert_eq!(
                refined.produced_encodings().contains(&patches_id),
                unstable,
                "{scheme:?}"
            );
        }
        Ok(())
    }

    /// ALP-RD and wide decimals refine to `vortex.bit_split` when `UNSTABLE` is enabled, keep
    /// `vortex.alprd` / `v1` / `v2` under `CORE` and `PREVIEW`, and stay off `vortex.bit_split` in
    /// the CUDA preset.
    #[rstest]
    #[case::core(false, false)]
    #[case::preview(true, false)]
    #[case::unstable(false, true)]
    #[case::preview_and_unstable(true, true)]
    fn bit_split_schemes_follow_editions(
        #[case] preview: bool,
        #[case] unstable: bool,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_alp::initialize(&session);
        vortex_decimal_byte_parts::initialize(&session);
        vortex_bit_split::initialize(&session);
        session.arrays().register(Patched);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        if preview {
            session.enable_edition(PREVIEW)?;
        }
        if unstable {
            session.enable_edition(UNSTABLE)?;
        }

        let builder = BtrBlocksCompressorBuilder::from_session(&session);
        let schemes = builder.allowed_schemes();

        let alprd = schemes
            .iter()
            .find(|s| s.id() == float::ALPRDScheme.id())
            .ok_or_else(|| vortex_err!("ALPRDScheme was dropped"))?;
        assert_eq!(
            alprd.produced_encodings().contains(&bit_split_id()),
            unstable
        );
        assert_eq!(
            alprd.produced_encodings().contains(&vortex_alp::ALPRD.id()),
            !unstable
        );

        let decimal = schemes
            .iter()
            .find(|s| s.id() == DECIMAL_V1.id())
            .ok_or_else(|| vortex_err!("DecimalScheme was dropped"))?;
        assert_eq!(
            decimal.produced_encodings().contains(&bit_split_id()),
            unstable
        );
        assert_eq!(
            decimal
                .produced_encodings()
                .contains(&decimal_byte_parts_v2_id()),
            preview && !unstable
        );

        let cuda_schemes = builder.only_cuda_compatible().allowed_schemes();
        for id in [float::ALPRDScheme.id(), DECIMAL_V1.id()] {
            let scheme = cuda_schemes
                .iter()
                .find(|s| s.id() == id)
                .ok_or_else(|| vortex_err!("{id:?} was dropped in CUDA preset"))?;
            assert!(
                !scheme.produced_encodings().contains(&bit_split_id()),
                "CUDA preset must not emit bit_split for {id:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_keeps_string_dictionaries_but_not_binary_ones() {
        let cuda = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .only_cuda_compatible();
        let has = |id: SchemeId| cuda.allowed_schemes().iter().any(|s| s.id() == id);
        assert!(has(string::StringDictScheme.id()));
        assert!(!has(binary::BinaryDictScheme.id()));
    }

    #[test]
    fn test_only_cuda_skips_alprd_on_sparse_patches() -> VortexResult<()> {
        let input = PrimitiveArray::from_option_iter(
            (0..131_072u32).map(|row| (row % 20 == 0).then(|| f64::from(row).sqrt())),
        )
        .into_array();
        let mut builder = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&float::ALPRDScheme)
            .with_new_scheme(&float::NullDominatedSparseScheme);
        // Compare interior Sparse patches: the CUDA preset never writes Patched arrays.
        builder
            .allowed
            .excluded
            .extend([float_patches_id(), integer_patches_id()]);
        let mut ctx = SESSION.create_execution_ctx();
        let control = builder.clone().build().compress(&input, &mut ctx)?;
        let cuda = builder
            .only_cuda_compatible()
            .build()
            .compress(&input, &mut ctx)?;
        let patches = |a: &ArrayRef| {
            a.as_opt::<Sparse>()
                .expect("expected sparse floats")
                .patches()
        };
        assert!(patches(&control).values().is::<vortex_alp::ALPRD>());
        assert!(!patches(&cuda).values().is::<vortex_alp::ALPRD>());
        assert_arrays_eq!(cuda, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_cuda_applies_alp_to_sparse_patches() -> VortexResult<()> {
        let input = PrimitiveArray::from_option_iter(
            (0..16_384u32).map(|row| (row % 20 == 0).then(|| f64::from(row % 10_000) / 100.0)),
        )
        .into_array();
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&float::ALPScheme)
            .with_new_scheme(&integer::SparseScheme)
            .with_new_scheme(&float::NullDominatedSparseScheme)
            .with_new_scheme(&integer::BITPACKING_V1)
            .only_cuda_compatible()
            .build();
        let mut ctx = SESSION.create_execution_ctx();
        let compressed = compressor.compress(&input, &mut ctx)?;
        let sparse = compressed
            .as_opt::<Sparse>()
            .expect("expected sparse prices");
        assert!(sparse.patches().values().is::<vortex_alp::ALP>());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_cuda_keeps_sparse_off_string_dictionary_codes() -> VortexResult<()> {
        let words: Vec<String> = (0..200).map(|word| format!("word-{word}")).collect();
        let input = VarBinViewArray::from_iter_nullable_str(
            (0..65_536usize).map(|row| (row % 20 == 0).then(|| words[row / 20 % 200].as_str())),
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let cuda = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .only_cuda_compatible();
        let has_sparse = |compressed: &ArrayRef| {
            compressed
                .depth_first_traversal()
                .any(|node| node.is::<Sparse>())
        };

        // Positive control: the plain sparse scheme does pick these codes.
        let control_schemes = cuda
            .allowed_schemes()
            .into_iter()
            .map(|scheme| {
                if scheme.id() == integer::SparseScheme.id() {
                    &integer::SparseScheme
                } else {
                    scheme
                }
            })
            .collect();
        let control = BtrBlocksCompressor(CascadingCompressor::new(control_schemes))
            .compress(&input, &mut ctx)?;
        assert!(control.is::<Dict>() && has_sparse(&control));

        let compressed = cuda.build().compress(&input, &mut ctx)?;
        assert!(compressed.is::<Dict>() && !has_sparse(&compressed));
        Ok(())
    }

    #[test]
    fn test_cuda_excludes_binary_varbin_scheme() -> VortexResult<()> {
        let cuda = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .only_cuda_compatible();
        let has = |id: SchemeId| cuda.allowed_schemes().iter().any(|s| s.id() == id);
        assert!(!has(binary::VarBinScheme.id()));
        assert!(has(string::FSSTScheme.id()));

        // 1,023 fixed-width random binary values fit in one compression sample and yield 1,024
        // offsets so `DeltaScheme` compresses them during sampling (whereas `SequenceScheme` skips
        // samples), letting `binary::VarBinScheme` beat Zstd on the positive control.
        let mut rng = StdRng::seed_from_u64(42);
        let values: Vec<[u8; 16]> = (0..1_023)
            .map(|_| {
                let mut buf = [0u8; 16];
                rng.fill_bytes(&mut buf);
                buf
            })
            .collect();
        let input = VarBinViewArray::from_iter_bin(&values).into_array();
        let mut ctx = SESSION.create_execution_ctx();

        // Positive control: with `binary::VarBinScheme` present alongside the CUDA schemes,
        // this fixture selects `VarBin`.
        let mut with_varbin_schemes = cuda.allowed_schemes();
        with_varbin_schemes.push(&binary::VarBinScheme);
        let with_varbin = BtrBlocksCompressor(CascadingCompressor::new(with_varbin_schemes))
            .compress(&input, &mut ctx)?;
        assert!(
            with_varbin
                .depth_first_traversal()
                .any(|n| n.is::<VarBin>()),
            "control with VarBinScheme enabled should emit VarBin, got {}",
            with_varbin.display_tree()
        );

        let compressor = cuda.build();
        let compressed = compressor.compress(&input, &mut ctx)?;

        for node in compressed.depth_first_traversal() {
            assert!(
                !node.is::<VarBin>(),
                "CUDA compressor must not emit VarBin, got {}",
                compressed.display_tree()
            );
        }
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::constant(
        PrimitiveArray::new(buffer![42u64; 1024], Validity::NonNullable).into_array()
    )]
    #[case::all_null(
        PrimitiveArray::new(
            buffer![0u64; 1024],
            Validity::Array(BoolArray::from_iter([false; 1024]).into_array()),
        )
        .into_array()
    )]
    #[case::all_invalid(
        PrimitiveArray::new(buffer![0u64; 1024], Validity::AllInvalid).into_array()
    )]
    #[case::all_invalid_struct(
        StructArray::try_new(
            FieldNames::from(["a"]),
            vec![PrimitiveArray::new(buffer![42u64; 1024], Validity::NonNullable).into_array()],
            1024,
            Validity::AllInvalid,
        )?
        .into_array()
    )]
    #[case::nullable_constant(
        PrimitiveArray::new(
            buffer![42u64; 1024],
            Validity::Array(BoolArray::from_iter((0..1024).map(|i| i % 8 != 0)).into_array()),
        )
        .into_array()
    )]
    #[case::all_valid_bitmap(
        PrimitiveArray::new(
            Buffer::from_iter(0..1024u64),
            Validity::Array(BoolArray::from_iter([true; 1024]).into_array()),
        )
        .into_array()
    )]
    fn test_empty_session_never_emits_constant_or_masked(
        #[case] array: ArrayRef,
    ) -> VortexResult<()> {
        let session = VortexSession::empty();
        let compressor = BtrBlocksCompressor::from_session(&session);
        let mut ctx = session.create_execution_ctx();
        let compressed = compressor.compress(&array, &mut ctx)?;

        assert!(!compressed.is::<Constant>());
        assert!(!compressed.is::<Masked>());
        for slot in compressed.slots().iter().flatten() {
            assert!(!slot.is::<Constant>());
            assert!(!slot.is::<Masked>());
        }
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_constant_without_masked_avoids_masked_for_nullable_constant() -> VortexResult<()> {
        let mut builder = BtrBlocksCompressorBuilder::empty();
        builder.allowed.editions = Some([Constant.id()].into_iter().collect());
        let compressor = builder.build();
        let mut ctx = SESSION.create_execution_ctx();

        let non_null =
            PrimitiveArray::new(buffer![42u64; 1024], Validity::NonNullable).into_array();
        let compressed_non_null = compressor.compress(&non_null, &mut ctx)?;
        assert!(compressed_non_null.is::<Constant>());

        let nullable = PrimitiveArray::new(
            buffer![42u64; 1024],
            Validity::Array(BoolArray::from_iter((0..1024).map(|i| i % 8 != 0)).into_array()),
        )
        .into_array();
        let compressed_nullable = compressor.compress(&nullable, &mut ctx)?;
        assert!(!compressed_nullable.is::<Masked>());
        assert_arrays_eq!(compressed_nullable, nullable, &mut ctx);
        Ok(())
    }
}
