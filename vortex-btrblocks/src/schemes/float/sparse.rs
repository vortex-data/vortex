// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse encoding for null-dominated float arrays.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::scalar::Scalar;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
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

    /// Children: indices=0.
    fn num_children(&self) -> usize {
        1
    }

    /// The indices of a null-dominated sparse array should not be sparse-encoded again.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: IntSparseScheme.id(),
            children: ChildSelection::All,
        }]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let len = data.array_len() as f64;
        let stats = data.float_stats(exec_ctx);
        let value_count = stats.value_count();

        // All-null arrays should be compressed as constant instead anyways.
        if value_count == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // If the majority (90%) of values is null, sample so Sparse competes on the same sample
        // as Pco and reflects index compression.
        if stats.null_count() as f64 / len > 0.9 {
            return crate::schemes::null_dominated_sparse_estimate(
                &NullDominatedSparseScheme,
                len,
                value_count,
            );
        }

        // Otherwise we don't go this route.
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    /// Children: indices=0, and the values, kept. The values carry no nulls, so the indices
    /// define the validity.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        // Always encode with a null fill so samples that dip below 90% null keep the null-fill branch.
        let sparse_encoded = Sparse::encode(
            data.array(),
            Some(Scalar::null(data.array().dtype().clone())),
            exec_ctx,
        )?;
        let Some(sparse) = sparse_encoded.as_opt::<Sparse>() else {
            return Ok(Encoded::leaf(sparse_encoded));
        };

        let indices = sparse
            .patches()
            .indices()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let len = sparse.len();
        let fill = sparse.fill_scalar().clone();
        Ok(Encoded::new(
            vec![Child::new(self, 0, indices.into_array())],
            // The few valid values of a null-dominated array are not worth compressing.
            vec![Child::new(self, 1, sparse.patches().values().clone())],
            move |children, exec_ctx| {
                let [indices] = children.compressed()?;
                let [values] = children.kept()?;
                Sparse::try_new(indices, values, len, fill, exec_ctx).map(|a| a.into_array())
            },
        ))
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

#[cfg(test)]
#[cfg(feature = "pco")]
mod tests {
    use std::sync::LazyLock;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_sparse::Sparse;

    use crate::schemes::float::NullDominatedSparseScheme;
    use crate::schemes::float::PcoScheme as FloatPcoScheme;
    use crate::schemes::integer::PcoScheme as IntPcoScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_pco::initialize(&session);
        vortex_sparse::initialize(&session);
        session
    });

    #[test]
    fn test_mostly_null_f64_prefers_sparse_over_pco() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut rng = StdRng::seed_from_u64(111);
        let n = 16_384usize;
        let mut validity = Vec::with_capacity(n);
        let values: Buffer<f64> = (0..n)
            .map(|_| {
                let valid = rng.random_range(0..100) < 5;
                validity.push(valid);
                if valid {
                    rng.random::<f64>() * 100.0
                } else {
                    0.0
                }
            })
            .collect();
        let array = PrimitiveArray::new(
            values,
            Validity::Array(BoolArray::from_iter(validity).into_array()),
        )
        .into_array();

        let pco_only =
            CascadingCompressor::new(vec![&FloatPcoScheme]).compress(&array, &mut ctx)?;
        let compressed = CascadingCompressor::new(vec![
            &NullDominatedSparseScheme,
            &FloatPcoScheme,
            &IntPcoScheme,
        ])
        .compress(&array, &mut ctx)?;

        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse over Pco on 95%-null f64, got {} ({} B vs Pco {} B)",
            compressed.encoding_id(),
            compressed.nbytes(),
            pco_only.nbytes(),
        );
        assert!(compressed.nbytes() < pco_only.nbytes());
        assert_arrays_eq!(&compressed, &array, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_all_null_sample_still_selects_sparse() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let n = 16_384usize;
        // Put two distinct valid values near the end so the deterministic sample is all null.
        let mut validity = vec![false; n];
        let mut values = vec![0.0f64; n];
        validity[n - 2] = true;
        values[n - 2] = 1.5;
        validity[n - 1] = true;
        values[n - 1] = 2.5;
        let array = PrimitiveArray::new(
            Buffer::from(values),
            Validity::Array(BoolArray::from_iter(validity).into_array()),
        )
        .into_array();

        let compressed = CascadingCompressor::new(vec![
            &NullDominatedSparseScheme,
            &FloatPcoScheme,
            &IntPcoScheme,
        ])
        .compress(&array, &mut ctx)?;
        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse when valid rows fall outside sample, got {}",
            compressed.encoding_id(),
        );
        assert_arrays_eq!(&compressed, &array, &mut ctx);
        Ok(())
    }
}
