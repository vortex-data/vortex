// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse encoding for null-dominated float arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::encode_null_dominated_sparse;
use crate::schemes::integer::IntRLEScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme as IntSparseScheme;

/// Sparse encoding for null-dominated float arrays.
///
/// This is the same as the integer `SparseScheme`, but we only use this for null-dominated arrays.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct NullDominatedSparseScheme;

impl Scheme for NullDominatedSparseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.sparse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Sparse.id()]
    }

    /// Children: values=0, indices=1.
    fn num_children(&self) -> usize {
        2
    }

    /// Patch values (child 0) are already non-null, so null-dominated Sparse is pointless on them.
    /// Sparse indices (child 1) are strictly increasing unique positions, so Dict, RunEnd, RLE,
    /// and Sparse are all pointless on them.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![
            DescendantExclusion {
                excluded: NullDominatedSparseScheme.id(),
                children: ChildSelection::One(0),
            },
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
                excluded: IntSparseScheme.id(),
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
        let stats = data.float_stats(exec_ctx);
        let value_count = stats.value_count() as usize;

        // All-null arrays should be compressed as constant instead anyways.
        if value_count == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // Only null-dominated arrays (> 90% null) go this route. Sample so Sparse competes on the
        // same sample as Pco and reflects child compression of patch values and indices.
        if stats.null_count() as f64 / len as f64 <= 0.9 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let elem_bytes = data.array_as_primitive().ptype().byte_width();
        crate::schemes::null_dominated_sparse_estimate(
            &NullDominatedSparseScheme,
            len,
            elem_bytes,
            value_count,
        )
    }

    /// Children: values=0, indices=1. The values carry no nulls, so the indices define validity
    /// and the float schemes can compress the values directly.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        encode_null_dominated_sparse(self, data.array(), None, exec_ctx)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_1_PI;

    #[cfg(feature = "pco")]
    use rand::RngExt;
    #[cfg(feature = "pco")]
    use rand::SeedableRng;
    #[cfg(feature = "pco")]
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    #[cfg(feature = "pco")]
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;

    #[cfg(feature = "pco")]
    use super::NullDominatedSparseScheme;
    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    #[cfg(feature = "pco")]
    use crate::schemes::float::PcoScheme as FloatPcoScheme;
    #[cfg(feature = "pco")]
    use crate::schemes::integer::PcoScheme as IntPcoScheme;
    #[cfg(feature = "pco")]
    use crate::schemes::test_utils::PCO_SESSION;

    #[test]
    fn test_float_sparse_compresses_patch_values() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 95%-null non-ALP-encodable floats sharing upper mantissa bits: Sparse beats dense float
        // schemes and cascades its non-null patch values (e.g. via ALP-RD).
        let input = PrimitiveArray::from_option_iter(
            (0..65_536usize)
                .map(|i| (i % 20 == 0).then_some(1.0 + (i / 20) as f64 * FRAC_1_PI * 1e-12)),
        )
        .into_array();

        let compressed = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build()
            .compress(&input, &mut ctx)?;
        let patches = compressed
            .as_opt::<Sparse>()
            .expect("expected Sparse")
            .patches();
        let patch_values = patches.values();
        assert!(!patch_values.is_canonical());
        assert!(patch_values.nbytes() < (patch_values.len() * size_of::<f64>() / 2) as u64);
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_float_sparse_prices_indices_against_uncompressed_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 92%-null f32 with 100k rows (u32 indices) and 2 distinct values: Dict/ALP beats Sparse.
        let input =
            PrimitiveArray::from_option_iter((0..100_000usize).map(|i| {
                (i % 13 == 0).then_some(if (i / 13) % 2 == 0 { 1.25f32 } else { 2.5f32 })
            }))
            .into_array();

        let compressed = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build()
            .compress(&input, &mut ctx)?;
        assert!(!compressed.is::<Sparse>());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[cfg(feature = "pco")]
    #[test]
    fn test_mostly_null_f64_prefers_sparse_over_pco() -> VortexResult<()> {
        let mut ctx = PCO_SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(111);
        let sparse_f64 = PrimitiveArray::from_option_iter(
            (0..16_384)
                .map(|_| (rng.random_range(0..100) < 5).then(|| rng.random::<f64>() * 100.0)),
        )
        .into_array();
        let tail_only = PrimitiveArray::from_option_iter((0..16_384).map(|i| match i {
            16_382 => Some(1.5f64),
            16_383 => Some(2.5f64),
            _ => None,
        }))
        .into_array();

        let compressor = CascadingCompressor::new(vec![
            &NullDominatedSparseScheme,
            &FloatPcoScheme,
            &IntPcoScheme,
        ]);
        let pco_only =
            CascadingCompressor::new(vec![&FloatPcoScheme]).compress(&sparse_f64, &mut ctx)?;
        for array in [&sparse_f64, &tail_only] {
            let compressed = compressor.compress(array, &mut ctx)?;
            assert!(compressed.is::<Sparse>());
            assert_arrays_eq!(&compressed, array, &mut ctx);
        }
        assert!(compressor.compress(&sparse_f64, &mut ctx)?.nbytes() < pco_only.nbytes());
        Ok(())
    }
}
