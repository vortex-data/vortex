// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse integer encoding for single-value-dominated arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::BitmapIndices;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::integer_patches_id;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::patches::PATCH_CHUNK_SIZE;
use vortex_array::scalar::Scalar;
use vortex_compressor::builtins::DecimalDictScheme;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::builtins::StringDictScheme;
use vortex_compressor::scheme::AncestorExclusion;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

use super::IntRLEScheme;
use super::RunEndScheme;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::GenerateStatsOptions;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::float::ALPScheme;
use crate::schemes::patches::encode_patched_constant;

/// Sparse encoding for single-value-dominated arrays.
///
/// The array is stored as its most frequent value with the other rows as patches: a Sparse array,
/// or a `vortex.patched.integer` array around a constant, which [`refine`](Scheme::refine) picks
/// when that ID is allowed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SparseScheme;

#[derive(Debug)]
struct PatchedSparseScheme;

#[derive(Debug)]
struct BitmapPatchedSparseScheme;

impl Scheme for SparseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.sparse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Sparse.id(), Constant.id()]
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&integer_patches_id()) {
            if allowed(&BitmapIndices.id()) {
                &BitmapPatchedSparseScheme
            } else {
                &PatchedSparseScheme
            }
        } else {
            self
        }
    }

    fn stats_options(&self) -> GenerateStatsOptions {
        GenerateStatsOptions {
            count_distinct_values: true,
        }
    }

    /// Children: values=0, indices=1.
    fn num_children(&self) -> usize {
        2
    }

    /// Sparse indices (child 1) are monotonically increasing positions with all unique values.
    /// Dict, RunEnd, RLE, and Sparse are all pointless on such data.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![
            DescendantExclusion {
                excluded: IntDictScheme.id(),
                children: ChildSelection::One(1),
            },
            DescendantExclusion {
                excluded: RunEndScheme.id(),
                children: ChildSelection::One(1),
            },
            DescendantExclusion {
                excluded: IntRLEScheme.id(),
                children: ChildSelection::One(1),
            },
            DescendantExclusion {
                excluded: SparseScheme.id(),
                children: ChildSelection::One(1),
            },
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let len = data.array_len();
        let stats = data.integer_stats(exec_ctx);
        let value_count = stats.value_count();

        // All-null arrays should be compressed as constant instead anyways.
        if value_count == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let elem_bytes = data.array_as_primitive().ptype().byte_width();

        // If more than 90% of values are null, sample so Sparse competes on the same sample as
        // Pco and reflects child compression of patch values and indices.
        if stats.null_count() as f64 / len as f64 > 0.9 {
            return crate::schemes::null_dominated_sparse_estimate(
                &SparseScheme,
                len,
                elem_bytes,
                value_count as usize,
            );
        }

        let (_, most_frequent_count) = stats
            .erased()
            .most_frequent_value_and_count()
            .vortex_expect(
                "this must be present since `SparseScheme` declared that we need distinct values",
            );

        // If the most frequent value is the only value, we should compress as constant instead.
        if most_frequent_count == value_count {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        debug_assert!(value_count > most_frequent_count);

        // See if the most frequent value accounts for >= 90% of the set values.
        let freq = most_frequent_count as f64 / value_count as f64;
        if freq < 0.9 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // When nulls outnumber the most frequent non-null value, `encode` uses a null fill and
        // stores only the valid values as patches (with no patch validity bitmap); otherwise it
        // uses the top non-null value as fill and stores every non-fill value and null as a patch.
        let has_nulls = stats.null_count() > 0;
        let (patch_count, patch_has_validity) = if stats.null_count() > most_frequent_count {
            (value_count as usize, false)
        } else {
            (len - most_frequent_count as usize, has_nulls)
        };
        CompressionEstimate::Verdict(crate::schemes::sparse_byte_ratio(
            len,
            elem_bytes,
            has_nulls,
            patch_count,
            patch_has_validity,
        ))
    }

    /// Children: values=0, indices=1. The values carry the validity of the patched rows.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        self.encode_patches(data, exec_ctx, false, false)
    }
}

impl SparseScheme {
    fn encode_patches(
        &self,
        data: &ArrayAndStats,
        exec_ctx: &mut ExecutionCtx,
        patched: bool,
        allow_bitmap_indices: bool,
    ) -> VortexResult<Encoded> {
        let len = data.array_len();
        let stats = data.integer_stats(exec_ctx);
        let array = data.array();

        let (most_frequent_value, most_frequent_count) = stats
            .erased()
            .most_frequent_value_and_count()
            .vortex_expect(
                "this must be present since `SparseScheme` declared that we need distinct values",
            );
        let fill = if stats.null_count() > most_frequent_count {
            Scalar::null(array.dtype().clone())
        } else {
            Scalar::primitive_value(
                most_frequent_value,
                most_frequent_value.ptype(),
                array.dtype().nullability(),
            )
        };

        if most_frequent_count as usize == len {
            // If the most frequent value is the only value, we should compress as constant instead.
            return Ok(Encoded::leaf(ConstantArray::new(fill, len).into_array()));
        }

        let sparse_encoded = Sparse::encode(array, Some(fill), exec_ctx)?;
        let Some(sparse) = sparse_encoded.as_opt::<Sparse>() else {
            return Ok(Encoded::leaf(sparse_encoded));
        };

        if patched {
            return encode_patched_constant(
                self,
                sparse.fill_scalar().clone(),
                len,
                &sparse.patches(),
                allow_bitmap_indices,
                exec_ctx,
            );
        }

        let values = sparse
            .patches()
            .values()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?;
        let indices = sparse
            .patches()
            .indices()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;

        let fill = sparse.fill_scalar().clone();
        Ok(Encoded::new(
            vec![
                Child::new(self, 0, values.into_array()),
                Child::new(self, 1, indices.into_array()),
            ],
            Vec::new(),
            move |children, exec_ctx| {
                let [values, indices] = children.compressed()?;
                Sparse::try_new(indices, values, len, fill, exec_ctx).map(IntoArray::into_array)
            },
        ))
    }
}

impl Scheme for PatchedSparseScheme {
    fn scheme_name(&self) -> &'static str {
        SparseScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        SparseScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        SparseScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![integer_patches_id(), Constant.id()]
    }
    fn num_children(&self) -> usize {
        SparseScheme.num_children()
    }
    fn stats_options(&self) -> GenerateStatsOptions {
        SparseScheme.stats_options()
    }
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        SparseScheme.descendant_exclusions()
    }
    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        SparseScheme.expected_compression_ratio(data, ctx, exec_ctx)
    }
    fn encode(
        &self,
        data: &ArrayAndStats,
        _ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        SparseScheme.encode_patches(data, exec_ctx, true, false)
    }
}

impl Scheme for BitmapPatchedSparseScheme {
    fn scheme_name(&self) -> &'static str {
        SparseScheme.scheme_name()
    }
    fn matches(&self, canonical: &Canonical) -> bool {
        SparseScheme.matches(canonical)
    }
    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        SparseScheme.refine(allowed)
    }
    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![integer_patches_id(), Constant.id(), BitmapIndices.id()]
    }
    fn num_children(&self) -> usize {
        SparseScheme.num_children()
    }
    fn stats_options(&self) -> GenerateStatsOptions {
        SparseScheme.stats_options()
    }
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        SparseScheme.descendant_exclusions()
    }
    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let len = data.array_len();
        let stats = data.integer_stats(exec_ctx);
        let value_count = stats.value_count();
        if value_count == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let null_frac = stats.null_count() as f64 / len as f64;
        let (_, most_frequent_count) = stats
            .erased()
            .most_frequent_value_and_count()
            .vortex_expect(
                "this must be present since `SparseScheme` declared that we need distinct values",
            );
        if most_frequent_count == value_count {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let freq = most_frequent_count as f64 / value_count as f64;
        if null_frac > 0.9 || freq >= 0.9 {
            return SparseScheme.expected_compression_ratio(data, ctx, exec_ctx);
        }
        if null_frac < 0.25 && freq < 0.25 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let elem_bytes = data.array_as_primitive().ptype().byte_width();
        let has_nulls = stats.null_count() > 0;
        let (patch_count, patch_has_validity) = if stats.null_count() > most_frequent_count {
            (value_count as usize, false)
        } else {
            (len - most_frequent_count as usize, has_nulls)
        };
        let validity_bytes = if has_nulls { len.div_ceil(8) } else { 0 };
        let uncompressed_bytes = len * elem_bytes + validity_bytes;
        let bitmap_bytes = len.div_ceil(8) + len.div_ceil(PATCH_CHUNK_SIZE) * 4;
        let patch_validity = if patch_has_validity {
            patch_count.div_ceil(8)
        } else {
            0
        };
        let compressed_bytes = patch_count * elem_bytes + bitmap_bytes + patch_validity;
        if compressed_bytes == 0 || compressed_bytes * 10 >= uncompressed_bytes * 9 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(
            uncompressed_bytes as f64 / compressed_bytes as f64,
        ))
    }
    fn encode(
        &self,
        data: &ArrayAndStats,
        _ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        SparseScheme.encode_patches(data, exec_ctx, true, true)
    }
}

/// [`SparseScheme`] for the CUDA preset. It stays off string and decimal dictionary codes, which
/// would become sparse strings or decimals that the GPU can't decode.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct CudaSparseScheme;

impl Scheme for CudaSparseScheme {
    fn scheme_name(&self) -> &'static str {
        SparseScheme.scheme_name()
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        SparseScheme.matches(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        SparseScheme.produced_encodings()
    }

    fn stats_options(&self) -> GenerateStatsOptions {
        SparseScheme.stats_options()
    }

    fn num_children(&self) -> usize {
        SparseScheme.num_children()
    }

    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        SparseScheme.descendant_exclusions()
    }

    fn ancestor_exclusions(&self) -> Vec<AncestorExclusion> {
        vec![
            // Prefer ALP on just the patches over decoding a dense integer array before ALP.
            AncestorExclusion::direct_parent(ALPScheme.id(), ChildSelection::One(0)),
            // Dictionary children: values=0, codes=1.
            AncestorExclusion::direct_parent(StringDictScheme.id(), ChildSelection::One(1)),
            AncestorExclusion::direct_parent(DecimalDictScheme.id(), ChildSelection::One(1)),
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        SparseScheme.expected_compression_ratio(data, compress_ctx, exec_ctx)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        SparseScheme.encode(data, compress_ctx, exec_ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    #[cfg(feature = "pco")]
    use rand::RngExt;
    #[cfg(feature = "pco")]
    use rand::SeedableRng;
    #[cfg(feature = "pco")]
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BitmapIndices;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::patched::PatchedArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::session::ArraySessionExt;
    use vortex_compressor::CascadingCompressor;
    use vortex_edition::EDITION_DECLARATIONS;
    use vortex_edition::EDITION_FAMILIES;
    use vortex_edition::EditionSessionExt;
    use vortex_edition::PREVIEW;
    use vortex_edition::UNSTABLE;
    use vortex_edition::declarations::core::CORE_2026_08_3;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_session::VortexSession;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;

    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    use crate::schemes::integer::BitPackingScheme;
    #[cfg(feature = "pco")]
    use crate::schemes::integer::PcoScheme;
    use crate::schemes::integer::SparseScheme;
    #[cfg(feature = "pco")]
    use crate::schemes::test_utils::PCO_SESSION;

    #[test]
    fn test_integer_sparse_prices_index_bytes_so_bitpacking_wins_on_u8() -> VortexResult<()> {
        static BITPACKING: LazyLock<BitPackingScheme> = LazyLock::new(BitPackingScheme::default);
        let mut ctx = SESSION.create_execution_ctx();
        // 10,000 u8 values (90% 0, 10% 1): 1,000 patches cost 1,000 * (1 + 2) = 3,000 B (~3.33x),
        // whereas 1-bit BitPacking costs ~1,280 B (~7.8x). Without pricing patch indices, Sparse
        // claimed 10.0x and beat BitPacking while writing ~40% more bytes.
        let input =
            PrimitiveArray::from_iter((0..10_000).map(|i| u8::from(i % 10 == 0))).into_array();

        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&*BITPACKING)
            .with_new_scheme(&SparseScheme)
            .build();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<BitPacked>(),
            "expected BitPacked over Sparse, got {}",
            compressed.encoding_id()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_majority_null_below_ninety_percent_uses_null_fill() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let n = 1_000usize;
        // 70% null, 28.5% zeros, 1.5% ones -> `null_count > most_frequent_count` and
        // `most_frequent_count / value_count >= 0.9`, so Sparse chooses a null fill with
        // `value_count` patches.
        let array = PrimitiveArray::from_option_iter((0..n).map(|i| {
            if i < 700 {
                None
            } else if i < 985 {
                Some(0i64)
            } else {
                Some(1i64)
            }
        }))
        .into_array();

        let compressed =
            CascadingCompressor::new(vec![&SparseScheme]).compress(&array, &mut ctx)?;
        let sparse = compressed.as_opt::<Sparse>().expect("expected Sparse");
        assert!(sparse.fill_scalar().is_null());
        assert_eq!(sparse.patches().num_patches(), 300);
        assert_arrays_eq!(&compressed, &array, &mut ctx);
        Ok(())
    }

    #[cfg(feature = "pco")]
    #[test]
    fn test_mostly_null_i64_prefers_sparse_over_pco() -> VortexResult<()> {
        let mut ctx = PCO_SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(111);
        let sparse_i64 =
            PrimitiveArray::from_option_iter((0..16_384).map(|_| {
                (rng.random_range(0..100) < 5).then(|| rng.random_range(0..10_i64.pow(16)))
            }))
            .into_array();
        let tail_only = PrimitiveArray::from_option_iter((0..16_384).map(|i| match i {
            16_382 => Some(10i64),
            16_383 => Some(20i64),
            _ => None,
        }))
        .into_array();

        let compressor = CascadingCompressor::new(vec![&SparseScheme, &PcoScheme]);
        let pco_only =
            CascadingCompressor::new(vec![&PcoScheme]).compress(&sparse_i64, &mut ctx)?;
        for array in [&sparse_i64, &tail_only] {
            let compressed = compressor.compress(array, &mut ctx)?;
            assert!(compressed.is::<Sparse>());
            assert_arrays_eq!(&compressed, array, &mut ctx);
        }
        assert!(compressor.compress(&sparse_i64, &mut ctx)?.nbytes() < pco_only.nbytes());
        Ok(())
    }

    #[test]
    fn test_medium_sparse_uses_patched_constant_with_bitmap_indices() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_sparse::initialize(&session);
        session.arrays().register(Patched);
        session.arrays().register(BitmapIndices);
        for family in EDITION_FAMILIES {
            session.editions().declare_family(family)?;
        }
        for declaration in EDITION_DECLARATIONS {
            session.register_edition(declaration)?;
        }
        session.enable_edition(CORE_2026_08_3)?;
        session.enable_edition(PREVIEW)?;
        session.enable_edition(UNSTABLE)?;

        let mut ctx = session.create_execution_ctx();
        let compressor = BtrBlocksCompressorBuilder::from_session(&session).build();

        // 50% zeros with wide non-zero u16 values (e.g. 2:4 pruned BF16 bit patterns).
        let pruned_u16 = PrimitiveArray::from_iter((0u16..16_384).map(|i| {
            if i % 2 == 0 {
                0
            } else {
                0x3C00u16 ^ i.wrapping_mul(251)
            }
        }))
        .into_array();
        let compressed = compressor.compress(&pruned_u16, &mut ctx)?;
        let patched = compressed
            .as_opt::<Patched>()
            .expect("expected Patched(Constant, BitmapIndices) on 50% sparse u16");
        assert!(patched.inner().is::<Constant>());
        assert!(patched.patch_indices().is::<BitmapIndices>());
        assert!(compressed.nbytes() * 3 < pruned_u16.nbytes() * 2);
        assert_arrays_eq!(compressed, pruned_u16, &mut ctx);

        Ok(())
    }
}
