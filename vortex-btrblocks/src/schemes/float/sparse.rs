// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse encoding for null-dominated float arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::float_patches_id;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt as _;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::integer::SparseScheme as IntSparseScheme;
use crate::schemes::patches::encode_patched_constant;

/// Sparse encoding for null-dominated float arrays.
///
/// This is the same as the integer `SparseScheme`, but we only use this for null-dominated arrays.
/// It produces a Sparse array, or a `vortex.patched.float` array around a null constant, which
/// [`refine`](Scheme::refine) picks when that ID is allowed.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct NullDominatedSparseScheme {
    patched: bool,
}

/// The null-dominated Sparse scheme that produces Sparse arrays, the default.
// A constant named like the type keeps the scheme usable as a value, as for a unit struct.
#[allow(non_upper_case_globals)]
pub const NullDominatedSparseScheme: NullDominatedSparseScheme =
    NullDominatedSparseScheme { patched: false };

/// The null-dominated Sparse scheme that produces `Patched` arrays around a null constant.
static NULL_DOMINATED_SPARSE_PATCHED: NullDominatedSparseScheme =
    NullDominatedSparseScheme { patched: true };

impl Scheme for NullDominatedSparseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.float.sparse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_float()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        if self.patched {
            vec![float_patches_id(), Constant.id()]
        } else {
            vec![Sparse.id()]
        }
    }

    fn refine(&self, allowed: &dyn Fn(&ArrayId) -> bool) -> &dyn Scheme {
        if allowed(&float_patches_id()) {
            &NULL_DOMINATED_SPARSE_PATCHED
        } else {
            &NullDominatedSparseScheme
        }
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

        // If the majority (90%) of values is null, this will compress well.
        if stats.null_count() as f64 / len > 0.9 {
            return CompressionEstimate::Verdict(EstimateVerdict::Ratio(len / value_count as f64));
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
        // We pass None as we only run this pathway for NULL-dominated float arrays.
        let sparse_encoded = Sparse::encode(data.array(), None, exec_ctx)?;
        let Some(sparse) = sparse_encoded.as_opt::<Sparse>() else {
            return Ok(Encoded::leaf(sparse_encoded));
        };

        if self.patched {
            // The few valid values of a null-dominated array are not worth compressing.
            return encode_patched_constant(
                self,
                sparse.fill_scalar().clone(),
                sparse.len(),
                &sparse.patches(),
                false,
                exec_ctx,
            );
        }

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
}
