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

    /// Defers to sampling when the list has both valid and null rows so sparse competes against
    /// dense element compression on the same sample. Skips when already compressing a sample so
    /// nested nullable fixed-size lists do not branch exponentially during outer sample trials.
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

        CompressionEstimate::Deferred(DeferredEstimate::Sample)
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

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use vortex_array::ArrayId;
    use vortex_array::ArrayRef;
    use vortex_array::ArrayVTable;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::FixedSizeList;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::CompressorContext;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_compressor::scheme::Scheme;
    use vortex_compressor::stats::ArrayAndStats;
    use vortex_error::VortexResult;

    use super::FixedSizeListSparseScheme;
    use crate::SESSION;

    static NESTED_LEAF_CALLS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug)]
    struct CountingConstantU64Scheme;

    impl Scheme for CountingConstantU64Scheme {
        fn scheme_name(&self) -> &'static str {
            "test.btrblocks_counting_constant_u64"
        }

        fn matches(&self, canonical: &Canonical) -> bool {
            matches!(canonical, Canonical::Primitive(p) if p.ptype() == PType::U64)
        }

        fn produced_encodings(&self) -> Vec<ArrayId> {
            vec![Constant.id()]
        }

        fn expected_compression_ratio(
            &self,
            data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> CompressionEstimate {
            NESTED_LEAF_CALLS.fetch_add(1, Ordering::Relaxed);
            let Ok(prim) = data.array().clone().execute::<PrimitiveArray>(exec_ctx) else {
                return CompressionEstimate::Verdict(EstimateVerdict::Skip);
            };
            let slice = prim.as_slice::<u64>();
            if slice.is_empty() || slice.iter().any(|&v| v != slice[0]) {
                return CompressionEstimate::Verdict(EstimateVerdict::Skip);
            }
            CompressionEstimate::Verdict(EstimateVerdict::Ratio(slice.len() as f64))
        }

        fn compress(
            &self,
            _compressor: &CascadingCompressor,
            data: &ArrayAndStats,
            _compress_ctx: CompressorContext,
            exec_ctx: &mut ExecutionCtx,
        ) -> VortexResult<ArrayRef> {
            let prim = data.array().clone().execute::<PrimitiveArray>(exec_ctx)?;
            let first = prim.as_slice::<u64>()[0];
            Ok(ConstantArray::new(first, prim.len()).into_array())
        }
    }

    #[test]
    fn test_nested_nullable_fsl_bounds_recursive_trials() -> VortexResult<()> {
        let mut exec_ctx = SESSION.create_execution_ctx();
        NESTED_LEAF_CALLS.store(0, Ordering::Relaxed);
        let comp =
            CascadingCompressor::new(vec![&FixedSizeListSparseScheme, &CountingConstantU64Scheme]);

        // Six nested levels of width-1 nullable fixed-size lists. Skipping
        // `FixedSizeListSparseScheme` inside sample mode keeps leaf evaluations linear in depth
        // (at most 2 sample probes per level plus the final full leaf) instead of exponential.
        let depth = 6usize;
        let rows = 4_096usize;
        let mut current = PrimitiveArray::from_iter(iter::repeat_n(7u64, rows)).into_array();
        for level in 0..depth {
            let validity = Validity::Array(
                BoolArray::from_iter((0..rows).map(|i| ((i >> level) & 1) == 0)).into_array(),
            );
            current = FixedSizeListArray::new(current, 1, validity, rows).into_array();
        }

        let result = comp.compress(&current, &mut exec_ctx)?;
        assert!(
            result.is::<FixedSizeList>(),
            "dense FixedSizeList should beat sparse for constant elements, got {}",
            result.encoding_id()
        );
        assert_arrays_eq!(&result, &current, &mut exec_ctx);

        let leaf_calls = NESTED_LEAF_CALLS.load(Ordering::Relaxed);
        assert!(
            leaf_calls <= 2 * depth + 1,
            "expected linear leaf evaluations (<= {}) across {depth} nested FSL levels, saw {leaf_calls}",
            2 * depth + 1
        );
        Ok(())
    }
}
