// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse integer encoding for single-value-dominated arrays.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::scalar::Scalar;
use vortex_compressor::builtins::IntDictScheme;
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
use crate::CascadingCompressor;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::GenerateStatsOptions;
use crate::Scheme;
use crate::SchemeExt;

/// Sparse encoding for single-value-dominated arrays.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SparseScheme;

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
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;

    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::SparseScheme;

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
    mod pco_tests {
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

        use crate::schemes::integer::PcoScheme;
        use crate::schemes::integer::SparseScheme;

        static PCO_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
            let session = VortexSession::empty();
            vortex_pco::initialize(&session);
            vortex_sparse::initialize(&session);
            session
        });

        #[test]
        fn test_mostly_null_i64_prefers_sparse_over_pco() -> VortexResult<()> {
            let mut ctx = PCO_SESSION.create_execution_ctx();
            let mut rng = StdRng::seed_from_u64(111);
            let n = 16_384usize;
            let mut validity = Vec::with_capacity(n);
            let values: Buffer<i64> = (0..n)
                .map(|_| {
                    let valid = rng.random_range(0..100) < 5;
                    validity.push(valid);
                    if valid {
                        rng.random_range(0..10_i64.pow(16))
                    } else {
                        0
                    }
                })
                .collect();
            let array = PrimitiveArray::new(
                values,
                Validity::Array(BoolArray::from_iter(validity).into_array()),
            )
            .into_array();

            let pco_only = CascadingCompressor::new(vec![&PcoScheme]).compress(&array, &mut ctx)?;
            let compressed = CascadingCompressor::new(vec![&SparseScheme, &PcoScheme])
                .compress(&array, &mut ctx)?;

            assert!(
                compressed.is::<Sparse>(),
                "expected Sparse over Pco on 95%-null i64, got {} ({} B vs Pco {} B)",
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
            let mut ctx = PCO_SESSION.create_execution_ctx();
            let n = 16_384usize;
            // Put two distinct valid values near the end so the deterministic sample is all null.
            let mut validity = vec![false; n];
            let mut values = vec![0i64; n];
            validity[n - 2] = true;
            values[n - 2] = 10;
            validity[n - 1] = true;
            values[n - 1] = 20;
            let array = PrimitiveArray::new(
                Buffer::from(values),
                Validity::Array(BoolArray::from_iter(validity).into_array()),
            )
            .into_array();

            let compressed = CascadingCompressor::new(vec![&SparseScheme, &PcoScheme])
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
}
