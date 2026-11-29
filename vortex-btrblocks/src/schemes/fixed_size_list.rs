// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse encoding for fixed-size lists with many null rows.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_sparse::Sparse;

use crate::ArrayAndStats;
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::integer::IntDictScheme;
use crate::schemes::integer::IntRLEScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme as IntSparseScheme;

/// Sparse encoding of a fixed-size list that stores only its valid rows.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FixedSizeListSparseScheme;

impl Scheme for FixedSizeListSparseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.fixed_size_list.sparse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::FixedSizeList(_)) && canonical.dtype().is_nullable()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Sparse.id()]
    }

    /// Children: values=0, indices=1.
    fn num_children(&self) -> usize {
        2
    }

    /// Sparse indices (child 1) are monotonically increasing positions with all unique values.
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
                excluded: IntSparseScheme.id(),
                children: ChildSelection::One(1),
            },
        ]
    }

    /// Competes against dense element compression on the shared sample. When the sample hits only
    /// nulls (such as very sparse lists), falls back to the validity-based ratio so sparse
    /// encoding can still be chosen. Skips when already compressing a sample so nested nullable
    /// fixed-size lists do not branch exponentially during outer sample trials.
    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if compress_ctx.is_sample() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let array = data.array();
        let len = array.len();
        let Ok(mask) = validity_mask(array, exec_ctx) else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };
        let valid = mask.true_count();
        if valid == 0 || valid == len {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, best_so_far, compress_ctx, exec_ctx| {
                let score = compressor.estimate_with_sample(
                    &FixedSizeListSparseScheme,
                    data,
                    compress_ctx,
                    exec_ctx,
                )?;
                if let Some(ratio) = score.finite_ratio() {
                    return Ok(EstimateVerdict::Ratio(ratio));
                }
                if best_so_far.is_some() {
                    return Ok(EstimateVerdict::Skip);
                }

                // Every sampled row was null, so neither sparse nor dense produced a sample
                // estimate. Fall back to the validity-based ratio so very sparse lists can still
                // pick sparse.
                let dense_bytes = data.array().nbytes() as f64;
                let row_bytes = dense_bytes / len as f64;
                let index_width =
                    PType::min_unsigned_ptype_for_value(len as u64).byte_width() as f64;
                let sparse_bytes = valid as f64 * (row_bytes + index_width);
                if sparse_bytes >= dense_bytes {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(dense_bytes / sparse_bytes))
            },
        )))
    }

    /// Children: values=0, the valid rows, and indices=1, their positions.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let array = data.array();
        let mask = validity_mask(array, exec_ctx)?;
        let AllOr::Some(valid_indices) = mask.indices() else {
            // The estimate skips lists without both valid and null rows.
            return Ok(Encoded::leaf(array.clone()));
        };

        let indices = PrimitiveArray::new(
            valid_indices
                .iter()
                .map(|&idx| idx as u64)
                .collect::<Buffer<u64>>(),
            Validity::NonNullable,
        )
        .narrow(exec_ctx)?;
        let values = array.filter(mask)?;

        let len = array.len();
        let fill = Scalar::null(array.dtype().clone());
        Ok(Encoded::new(
            vec![
                Child::new(self, 0, values),
                Child::new(self, 1, indices.into_array()),
            ],
            Vec::new(),
            move |children, exec_ctx| {
                let [values, indices] = children.compressed()?;
                Ok(Sparse::try_new(indices, values, len, fill, exec_ctx)?.into_array())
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

/// Returns which rows of `array` are valid.
fn validity_mask(array: &ArrayRef, exec_ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
    array.validity()?.execute_mask(array.len(), exec_ctx)
}
