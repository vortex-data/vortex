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
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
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
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme;

/// Shared descendant exclusion rules for RLE schemes.
///
/// RLE indices (child 1) and offsets (child 2) are monotonically increasing positions with all
/// unique values. Dict and Sparse are pointless on such data. Self-exclusion already prevents
/// RLE on RLE children.
fn rle_descendant_exclusions() -> Vec<DescendantExclusion> {
    vec![
        DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::Many(&[1, 2]),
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
        AncestorExclusion {
            ancestor: IntDictScheme.id(),
            children: ChildSelection::One(0),
        },
        AncestorExclusion {
            ancestor: FloatDictScheme.id(),
            children: ChildSelection::One(0),
        },
        AncestorExclusion {
            ancestor: StringDictScheme.id(),
            children: ChildSelection::One(0),
        },
        AncestorExclusion {
            ancestor: BinaryDictScheme.id(),
            children: ChildSelection::One(0),
        },
        AncestorExclusion {
            ancestor: DecimalDictScheme.id(),
            children: ChildSelection::One(0),
        },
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
/// Must never be registered as a compressor scheme: `expected_compression_ratio` and `compress`
/// are `unimplemented!`, and this type is only evaluated via `estimate_with_sample`.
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

    #[expect(clippy::unimplemented, reason = "replaced by `encode`")]
    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unimplemented!("{} compresses through Scheme::encode", self.scheme_name())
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
    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;

    use crate::ArrayAndStats;
    use crate::CompressorContext;
    use crate::Encoded;
    use crate::Scheme;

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
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::DeferredEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;

    use super::NullDominatedSparseSampleScheme;
    use super::sparse_byte_ratio;
    use crate::ArrayAndStats;
    use crate::CascadingCompressor;
    use crate::CompressorContext;
    use crate::SESSION;
    use crate::Scheme;
    use crate::SchemeExt;
    use crate::schemes::integer::SparseScheme;

    #[test]
    fn test_null_dominated_sparse_sample_keeps_null_fill_and_full_index_width() -> VortexResult<()>
    {
        static VERIFIED: AtomicBool = AtomicBool::new(false);

        #[derive(Debug)]
        struct ProbeScheme;

        impl Scheme for ProbeScheme {
            fn scheme_name(&self) -> &'static str {
                "vortex.test.null_dominated_sparse_sample_probe"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_int()
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                Vec::new()
            }

            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                if compress_ctx.is_sample() {
                    return CompressionEstimate::Verdict(EstimateVerdict::Skip);
                }
                CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
                    move |compressor, data, _, compress_ctx, exec_ctx| {
                        let wrapper = NullDominatedSparseSampleScheme {
                            scheme: &SparseScheme,
                            full_idx_ptype: PType::U32,
                        };
                        let sample_ctx = compress_ctx.with_sampling();
                        let encoded = wrapper.encode(data, &sample_ctx, exec_ctx)?;
                        let built = compressor.compress_encoded(
                            wrapper.id(),
                            encoded,
                            &sample_ctx,
                            exec_ctx,
                        )?;
                        let sparse = built.as_opt::<Sparse>().expect("expected Sparse");
                        assert!(sparse.fill_scalar().is_null());
                        assert_eq!(sparse.patches().num_patches(), 600);
                        assert_eq!(sparse.patches().indices().dtype().as_ptype(), PType::U32);
                        assert_arrays_eq!(&built, data.array(), exec_ctx);
                        VERIFIED.store(true, Ordering::Relaxed);
                        Ok(EstimateVerdict::Skip)
                    },
                )))
            }

            #[expect(clippy::unimplemented, reason = "never selected")]
            fn compress(
                &self,
                _compressor: &CascadingCompressor,
                _data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                unimplemented!()
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        VERIFIED.store(false, Ordering::Relaxed);
        // Sample slice where valid values cluster (40% null, 59.9% repeated 42i64, 0.1% 99i64)
        // from a >65,536-row >90%-null integer array: sample encoding must keep the null fill
        // (600 patches) rather than flipping to fill 42, and must keep u32 patch indices matching
        // the full array.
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
        let compressed =
            CascadingCompressor::new(vec![&ProbeScheme]).compress(&sample, &mut ctx)?;
        assert!(VERIFIED.load(Ordering::Relaxed));
        assert_arrays_eq!(compressed, &sample, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_sparse_byte_ratio_skips_non_shrinking_and_empty_patches() {
        assert!(matches!(
            sparse_byte_ratio(1_000, 1, false, 0, false),
            EstimateVerdict::Skip
        ));
        // 1,000 u8 values with 500 patches: 500 * (1 + 2) = 1,500 B >= 1,000 B.
        assert!(matches!(
            sparse_byte_ratio(1_000, 1, false, 500, false),
            EstimateVerdict::Skip
        ));
        // 100,000 f32? values with 8,000 patches (null fill, no patch validity):
        // uncompressed = 412,500 B, compressed = 8,000 * (4 + 4) = 64,000 B.
        match sparse_byte_ratio(100_000, 4, true, 8_000, false) {
            EstimateVerdict::Ratio(ratio) => {
                let expected = 412_500.0 / 64_000.0;
                assert!((ratio - expected).abs() < 1e-12);
            }
            other => panic!("expected Ratio, got {other:?}"),
        }
    }
}
