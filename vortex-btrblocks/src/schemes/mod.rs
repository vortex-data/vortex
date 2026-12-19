// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression scheme implementations.

pub mod binary;
pub mod boolean;
pub mod float;
pub mod integer;
pub mod string;

pub mod decimal;
pub mod fixed_size_list;
pub mod temporal;

pub(crate) mod patches;

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
#[cfg(feature = "zstd")]
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::ValidityVTable;
use vortex_binned::Binned;
use vortex_binned::BinnedArray;
use vortex_binned::BinnedArraySlotsExt;
use vortex_binned::IntBinnedEstimate;
use vortex_binned::estimate_int_binned_bpv;
use vortex_compressor::builtins::BinaryDictScheme;
use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::builtins::FloatDictScheme;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::builtins::StringDictScheme;
use vortex_compressor::scheme::AncestorExclusion;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_compressor::scheme::Scheme;
use vortex_compressor::scheme::SchemeExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme;

/// Selection and encoding share the estimate. Execute validity only on a cache miss
/// so looking up the chosen strategy never decodes the bitmap again.
fn int_binned_estimate(
    data: &ArrayAndStats,
    mask: impl FnOnce() -> VortexResult<Mask>,
) -> VortexResult<Option<IntBinnedEstimate>> {
    struct CachedEstimate(VortexResult<Option<IntBinnedEstimate>>);

    let cached = data.get_or_insert_with(|| {
        let prim = data.array_as_primitive();
        CachedEstimate(mask().map(|mask| estimate_int_binned_bpv(prim, &mask)))
    });
    cached.0.clone()
}

/// Hand a binned array to the compressor. The `raw_bits` child is kept as it is for now,
/// registered so a [`ChildPolicy`](vortex_compressor::scheme::ChildPolicy) can compress it, and
/// the validity bitmap is compressed like any other.
fn binned_encoded(scheme: &(impl Scheme + ?Sized), encoded: BinnedArray) -> VortexResult<Encoded> {
    let dtype = encoded.dtype().clone();
    let len = encoded.len();
    let data = encoded.data().clone();
    let bin_ids = encoded.bin_ids().clone();
    let raw_bits = encoded.raw_bits().clone();
    let validity = Binned::validity(encoded.as_view())?;
    Ok(Encoded::new(
        Vec::new(),
        vec![Child::new(scheme, BINNED_RAW_BITS, raw_bits)],
        move |children, _| {
            let [raw_bits] = children.kept()?;
            let validity = children.validity()?;
            Ok(Binned::try_new(dtype, len, data, bin_ids, raw_bits, validity)?.into_array())
        },
    )
    .with_validity(validity))
}

/// The slot of the `raw_bits` child in a [`BinnedArray`].
const BINNED_RAW_BITS: usize = 1;

/// Account for the validity bitmap and leave room for estimation error before
/// picking a more expensive codec. Skip learning during discarded parent trials.
fn binned_estimate(data: &ArrayAndStats, ctx: CompressorContext) -> CompressionEstimate {
    // Table learning is a per-array cost, independent of the decode block size.
    const MIN_ROWS: usize = 16_384;
    if ctx.is_trial() || ctx.is_sample() || data.array_len() < MIN_ROWS {
        return CompressionEstimate::Verdict(EstimateVerdict::Skip);
    }
    CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
        |_compressor, data, best_so_far, _ctx, exec_ctx| {
            if matches!(best_so_far, Some(EstimateScore::ZeroBytes)) {
                return Ok(EstimateVerdict::Skip);
            }
            let prim = data.array_as_primitive();
            let width = prim.ptype().bit_width() as f64;
            let validity = prim.validity()?;
            let overhead = if matches!(validity, vortex_array::validity::Validity::Array(_)) {
                1.0
            } else {
                0.0
            };
            let best_bpv = best_so_far
                .and_then(EstimateScore::finite_ratio)
                .map(|ratio| (width + overhead) / ratio);
            if best_bpv.is_some_and(|bits| bits <= overhead + 1.0) {
                return Ok(EstimateVerdict::Skip);
            }
            let mut mask = || validity.execute_mask(prim.len(), exec_ctx);
            let estimate = match prim.ptype() {
                PType::F64 => {
                    vortex_binned::estimate_learned_f64_bpv(prim.as_slice::<f64>(), &mask()?)
                }
                PType::F32 => {
                    vortex_binned::estimate_learned_f32_bpv(prim.as_slice::<f32>(), &mask()?)
                }
                _ => int_binned_estimate(data, mask)?
                    .filter(|e| {
                        !e.dict_bpv
                            .is_some_and(|dict| dict - e.bpv < 1.0 || e.bpv > dict * 0.80)
                    })
                    .map(|e| e.bpv),
            };
            let Some(bpv) = estimate else {
                return Ok(EstimateVerdict::Skip);
            };
            let total = bpv + overhead;
            let fraction = if prim.ptype().is_int() { 0.80 } else { 0.85 };
            if bpv >= width * 0.85
                || best_bpv.is_some_and(|best| best - total < 1.0 || total > best * fraction)
            {
                return Ok(EstimateVerdict::Skip);
            }
            Ok(EstimateVerdict::Ratio((width + overhead) / total.max(0.05)))
        },
    )))
}

/// Shared descendant exclusion rules for RLE schemes.
///
/// Dict is excluded on all children so dictionary encoding stays at the root for filter/compute
/// pushdown rather than getting inverted under RLE (values, child 0), and because RLE indices
/// (child 1) and offsets (child 2) are monotonically increasing positions with all unique values.
/// Sparse is also pointless on indices and offsets. Self-exclusion already prevents RLE on RLE
/// children.
fn rle_descendant_exclusions() -> Vec<DescendantExclusion> {
    vec![
        DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::All,
        },
        DescendantExclusion {
            excluded: FloatDictScheme.id(),
            children: ChildSelection::All,
        },
        // RLE indices count up within each chunk, so Delta packs them into a few bits. RunEnd
        // over them would run-length encode already run-length encoded data, which every RLE
        // decode and filter then has to expand twice.
        DescendantExclusion {
            excluded: RunEndScheme.id(),
            children: ChildSelection::One(1),
        },
        DescendantExclusion {
            excluded: SparseScheme.id(),
            children: ChildSelection::Many(&[1, 2]),
        },
    ]
}

/// Shared ancestor exclusion rules for RLE schemes.
///
/// Dict values (child 0) are all unique by definition, so RLE is pointless on them.
fn rle_ancestor_exclusions() -> Vec<AncestorExclusion> {
    vec![
        AncestorExclusion::any_ancestor(IntDictScheme.id(), ChildSelection::One(0)),
        AncestorExclusion::any_ancestor(FloatDictScheme.id(), ChildSelection::One(0)),
        AncestorExclusion::any_ancestor(StringDictScheme.id(), ChildSelection::One(0)),
        AncestorExclusion::any_ancestor(BinaryDictScheme.id(), ChildSelection::One(0)),
        AncestorExclusion::any_ancestor(DecimalDictScheme.id(), ChildSelection::One(0)),
    ]
}

#[cfg(feature = "pco")]
pub(crate) fn pco_fixed_nbytes_chunks(
    data: &ArrayAndStats,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    if data.array().len() <= pco::DEFAULT_MAX_PAGE_N {
        return Ok(1);
    }
    let valid_count = data.array().valid_count(exec_ctx)?;
    Ok(valid_count.div_ceil(pco::DEFAULT_MAX_PAGE_N).max(1))
}

#[cfg(feature = "zstd")]
const ZSTD_VAR_BIN_VIEW_TARGET_FRAME_BYTES: u64 = 1 << 20;

#[cfg(feature = "zstd")]
const ZSTD_VAR_BIN_VIEW_MAX_VALUES_PER_FRAME: usize = 8192;

/// Chooses the Zstd frame row count for a [`VarBinViewArray`] so wide values stay near 1 MiB
/// uncompressed per frame while narrow values keep 8,192 values per frame.
///
/// The average is taken over the bytes of the valid values, which are the bytes Zstd compresses.
/// The data buffers can also hold bytes that no row references, even after compaction, which
/// keeps buffers that are mostly referenced.
#[cfg(feature = "zstd")]
pub(crate) fn zstd_var_bin_view_values_per_frame(
    input: &VarBinViewArray,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<usize> {
    let mask = input.validity()?.execute_mask(input.len(), exec_ctx)?;
    let valid_count = mask.true_count();
    if valid_count == 0 {
        return Ok(ZSTD_VAR_BIN_VIEW_MAX_VALUES_PER_FRAME);
    }
    let value_bytes: u64 = input
        .views()
        .iter()
        .enumerate()
        .filter(|&(i, _)| mask.value(i))
        .map(|(_, view)| u64::from(view.len()))
        .sum();
    let avg_value_bytes = value_bytes.div_ceil(valid_count as u64).max(1);
    Ok(
        usize::try_from(ZSTD_VAR_BIN_VIEW_TARGET_FRAME_BYTES / avg_value_bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, ZSTD_VAR_BIN_VIEW_MAX_VALUES_PER_FRAME),
    )
}

/// Byte width of narrowed 0-based patch indices (`0..len`).
pub(crate) fn sparse_index_width(len: usize) -> usize {
    PType::min_unsigned_ptype_for_value(len.saturating_sub(1) as u64).byte_width()
}

/// Closed-form compression ratio for `Sparse` on a primitive array, pricing each patch at
/// `elem_bytes + idx_width` plus any patch validity bitmap against the input's uncompressed bytes.
pub(crate) fn sparse_byte_ratio(
    len: usize,
    elem_bytes: usize,
    has_nulls: bool,
    patch_count: usize,
    patch_has_validity: bool,
) -> EstimateVerdict {
    let validity_bytes = if has_nulls { len.div_ceil(8) } else { 0 };
    let uncompressed_bytes = len * elem_bytes + validity_bytes;
    let idx_width = sparse_index_width(len);
    let patch_validity = if patch_has_validity {
        patch_count.div_ceil(8)
    } else {
        0
    };
    let compressed_bytes = patch_count * (elem_bytes + idx_width) + patch_validity;
    if compressed_bytes == 0 || compressed_bytes >= uncompressed_bytes {
        return EstimateVerdict::Skip;
    }
    EstimateVerdict::Ratio(uncompressed_bytes as f64 / compressed_bytes as f64)
}

/// Encodes a null-dominated primitive array as `Sparse` with an explicit null fill, cascading both
/// patch values (child 0) and narrowed patch indices (child 1).
///
/// When `min_idx_ptype` is `Some`, narrowed sample indices are widened to at least that `PType`
/// so sample estimates for `> 65,536`-row arrays are not under-priced as `u16`.
pub(crate) fn encode_null_dominated_sparse(
    scheme: &dyn Scheme,
    array: &ArrayRef,
    min_idx_ptype: Option<PType>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Encoded> {
    let sparse_encoded =
        Sparse::encode(array, Some(Scalar::null(array.dtype().clone())), exec_ctx)?;
    let Some(sparse) = sparse_encoded.as_opt::<Sparse>() else {
        return Ok(Encoded::leaf(sparse_encoded));
    };

    let values = sparse.patches().values().clone();
    let indices = sparse
        .patches()
        .indices()
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)?
        .narrow(exec_ctx)?;
    let indices = match min_idx_ptype {
        Some(min_ptype) if indices.ptype().byte_width() < min_ptype.byte_width() => indices
            .into_array()
            .cast(DType::Primitive(min_ptype, Nullability::NonNullable))?
            .execute::<PrimitiveArray>(exec_ctx)?,
        _ => indices,
    };
    let len = sparse.len();
    let fill = sparse.fill_scalar().clone();
    Ok(Encoded::new(
        vec![
            Child::new(scheme, 0, values),
            Child::new(scheme, 1, indices.into_array()),
        ],
        Vec::new(),
        move |children, exec_ctx| {
            let [values, indices] = children.compressed()?;
            Sparse::try_new(indices, values, len, fill, exec_ctx).map(IntoArray::into_array)
        },
    ))
}

/// Private sampling wrapper for null-dominated `Sparse` schemes (`integer::SparseScheme` and
/// `float::NullDominatedSparseScheme`).
///
/// Must never be registered as a compressor scheme: `expected_compression_ratio` is
/// `unimplemented!`, and this type is only evaluated via `estimate_with_sample`.
///
/// Forces explicit null-fill encoding on the sample for `integer::SparseScheme` (which otherwise
/// picks a value fill if a sample has more repeats of one value than nulls; float `encode` already
/// always uses a null fill) and keeps sample patch indices at least as wide as the full array's
/// narrowed index `PType` (so `> 65,536`-row arrays are not under-priced as `u16`).
#[derive(Debug)]
struct NullDominatedSparseSampleScheme {
    scheme: &'static dyn Scheme,
    full_idx_ptype: PType,
}

impl Scheme for NullDominatedSparseSampleScheme {
    fn scheme_name(&self) -> &'static str {
        self.scheme.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        self.scheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        self.scheme.produced_encodings()
    }

    fn num_children(&self) -> usize {
        self.scheme.num_children()
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        self.scheme.descendant_exclusions()
    }

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        self.scheme.ancestor_exclusions()
    }

    #[expect(clippy::unimplemented, reason = "only used via estimate_with_sample")]
    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        unimplemented!("sample wrapper is only evaluated through estimate_with_sample")
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        encode_null_dominated_sparse(self, data.array(), Some(self.full_idx_ptype), exec_ctx)
    }
}

/// Estimates a null-dominated `Sparse` candidate on the shared compression sample so it competes
/// directly with `Pco` and reflects child compression, falling back to [`sparse_byte_ratio`] when
/// all valid values fall outside the sample.
pub(crate) fn null_dominated_sparse_estimate(
    scheme: &'static dyn Scheme,
    len: usize,
    elem_bytes: usize,
    value_count: usize,
) -> CompressionEstimate {
    let full_idx_ptype = PType::min_unsigned_ptype_for_value(len.saturating_sub(1) as u64);
    CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
        move |compressor, data, _, compress_ctx, exec_ctx| {
            let sample_scheme = NullDominatedSparseSampleScheme {
                scheme,
                full_idx_ptype,
            };
            match compressor.estimate_with_sample(&sample_scheme, data, compress_ctx, exec_ctx)? {
                EstimateScore::FiniteCompression(ratio) => Ok(EstimateVerdict::Ratio(ratio)),
                EstimateScore::ZeroBytes => {
                    Ok(sparse_byte_ratio(len, elem_bytes, true, value_count, false))
                }
            }
        },
    )))
}

#[cfg(all(test, feature = "pco"))]
pub(crate) mod test_utils {
    use std::sync::LazyLock;

    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayAndStats;
    use crate::CompressorContext;
    use crate::Encoded;
    use crate::Scheme;

    pub(crate) static PCO_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_pco::initialize(&session);
        vortex_sparse::initialize(&session);
        session
    });

    /// Delegates [`Scheme`] to `S` with default `fixed_nbytes` (`0`) and `fixed_nbytes_chunks` (`1`).
    #[derive(Debug, Copy, Clone)]
    pub(crate) struct UnamortizedScheme<S>(pub(crate) S);

    impl<S: Scheme> Scheme for UnamortizedScheme<S> {
        fn scheme_name(&self) -> &'static str {
            self.0.scheme_name()
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            self.0.matches(canonical)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            self.0.produced_encodings()
        }

        fn expected_compression_ratio(
            &self,
            data: &ArrayAndStats,
            compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            self.0
                .expected_compression_ratio(data, compress_ctx, exec_ctx)
        }

        fn encode(
            &self,
            data: &ArrayAndStats,
            compress_ctx: &CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<Encoded> {
            self.0.encode(data, compress_ctx, exec_ctx)
        }

        fn compress(
            &self,
            compressor: &CascadingCompressor,
            data: &ArrayAndStats,
            compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            #[expect(deprecated, reason = "forwards to wrapped schemes not yet on `encode`")]
            self.0.compress(compressor, data, compress_ctx, exec_ctx)
        }
    }

    /// Reports a fixed ratio verdict and returns the input unchanged on `compress`.
    #[derive(Debug, Copy, Clone)]
    pub(crate) struct TargetRatioScheme {
        pub(crate) ratio: f64,
    }

    impl Scheme for TargetRatioScheme {
        fn scheme_name(&self) -> &'static str {
            "test.target_ratio"
        }

        fn matches(&self, _canonical: &Canonical) -> bool {
            true
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            Vec::new()
        }

        fn expected_compression_ratio(
            &self,
            _data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(self.ratio))
        }

        fn compress(
            &self,
            _compressor: &CascadingCompressor,
            data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            _exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            Ok(data.array().clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::ArrayId;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    #[cfg(feature = "zstd")]
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;
    #[cfg(feature = "zstd")]
    use vortex_zstd::Zstd;

    #[cfg(feature = "zstd")]
    use super::ZSTD_VAR_BIN_VIEW_MAX_VALUES_PER_FRAME;
    use super::encode_null_dominated_sparse;
    use super::sparse_byte_ratio;
    use super::sparse_index_width;
    #[cfg(feature = "zstd")]
    use super::zstd_var_bin_view_values_per_frame;
    use crate::ArrayAndStats;
    use crate::CascadingCompressor;
    use crate::CompressorContext;
    use crate::Encoded;
    use crate::SESSION;
    use crate::Scheme;
    #[cfg(feature = "zstd")]
    use crate::schemes::string;

    #[test]
    fn test_null_dominated_sparse_sample_keeps_null_fill_and_full_index_width() -> VortexResult<()>
    {
        #[derive(Debug)]
        struct SampleEncodeScheme;
        impl Scheme for SampleEncodeScheme {
            fn scheme_name(&self) -> &'static str {
                "vortex.test.sample_sparse"
            }
            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_int()
            }
            fn produced_encodings(&self) -> Vec<ArrayId> {
                Vec::new()
            }
            fn expected_compression_ratio(
                &self,
                _: &ArrayAndStats,
                _: CompressorContext,
                _: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                CompressionEstimate::Verdict(EstimateVerdict::Ratio(100.0))
            }
            fn encode(
                &self,
                data: &ArrayAndStats,
                _: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                encode_null_dominated_sparse(self, data.array(), Some(PType::U32), exec_ctx)
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        let sample = PrimitiveArray::from_option_iter((0..1_000).map(|i| {
            if i < 400 {
                None
            } else if i == 999 {
                Some(99i64)
            } else {
                Some(42i64)
            }
        }))
        .into_array();
        let built =
            CascadingCompressor::new(vec![&SampleEncodeScheme]).compress(&sample, &mut ctx)?;
        let sparse = built.as_opt::<Sparse>().expect("expected Sparse");
        assert!(sparse.fill_scalar().is_null());
        assert_eq!(sparse.patches().num_patches(), 600);
        assert_eq!(sparse.patches().indices().dtype().as_ptype(), PType::U32);
        assert_arrays_eq!(&built, &sample, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_byte_ratio_and_index_width() {
        assert_eq!(sparse_index_width(256), 1);
        assert_eq!(sparse_index_width(257), 2);
        assert_eq!(sparse_index_width(65_536), 2);
        assert_eq!(sparse_index_width(65_537), 4);
        assert!(matches!(
            sparse_byte_ratio(1_000, 1, false, 0, false),
            EstimateVerdict::Skip
        ));
        assert!(matches!(
            sparse_byte_ratio(1_000, 1, false, 500, false),
            EstimateVerdict::Skip
        ));
        match sparse_byte_ratio(100_000, 4, true, 8_000, false) {
            EstimateVerdict::Ratio(ratio) => assert!((ratio - 412_500.0 / 64_000.0).abs() < 1e-12),
            other => panic!("expected Ratio, got {other:?}"),
        }
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_zstd_var_bin_view_values_per_frame() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();

        // Narrow strings keep the 8,192-row maximum.
        let narrow = VarBinViewArray::from_iter_str((0..1_024).map(|i| format!("short-val-{i}")));
        assert_eq!(
            zstd_var_bin_view_values_per_frame(&narrow, &mut ctx)?,
            ZSTD_VAR_BIN_VIEW_MAX_VALUES_PER_FRAME
        );

        // Wide strings (~4 KiB each, 4 MiB total) target ~1 MiB per frame (~256 values/frame).
        let pad = "a".repeat(4092);
        let wide = VarBinViewArray::from_iter_str((0..1_024).map(|i| format!("{i:04}{pad}")));
        assert_eq!(zstd_var_bin_view_values_per_frame(&wide, &mut ctx)?, 256);

        let compressed = CascadingCompressor::new(vec![&string::ZstdScheme])
            .compress(&wide.clone().into_array(), &mut ctx)?;
        assert!(compressed.is::<Zstd>(), "expected Zstd");
        assert_eq!(compressed.nbuffers(), 4);
        assert_arrays_eq!(&compressed, &wide.into_array(), &mut ctx);

        // Sparse nulls do not dilute the per-valid-value average.
        let sparse_wide_val = "b".repeat(128 << 10);
        let mostly_null = VarBinViewArray::from_iter_nullable_str(
            (0..1_024).map(|i| (i < 16).then_some(sparse_wide_val.as_str())),
        );
        assert_eq!(
            zstd_var_bin_view_values_per_frame(&mostly_null, &mut ctx)?,
            8
        );

        // Bytes that no row references do not count. The slice keeps the buffers of all 1,024
        // rows, and 64 values of 16 KiB fill a frame however many of them the buffers hold.
        let sliced_val = "d".repeat(16 << 10);
        let sliced = VarBinViewArray::from_iter_str((0..1_024).map(|_| sliced_val.as_str()))
            .into_array()
            .slice(0..128)?
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(zstd_var_bin_view_values_per_frame(&sliced, &mut ctx)?, 64);

        // Values larger than the frame target clamp to 1 value per frame.
        let huge_val = "c".repeat(2 << 20);
        let huge = VarBinViewArray::from_iter_str([huge_val.as_str(), huge_val.as_str()]);
        assert_eq!(zstd_var_bin_view_values_per_frame(&huge, &mut ctx)?, 1);

        Ok(())
    }
}
