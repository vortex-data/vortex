// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sparse integer encoding for single-value-dominated arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Constant;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::scalar::PValue;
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
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::GenerateStatsOptions;
use crate::IntegerStats;
use crate::Scheme;
use crate::SchemeExt;

/// Cached Boyer–Moore majority candidate and its exact valid occurrence count.
struct CachedMajority(Option<(PValue, u32)>);

/// Returns the majority valid value and its occurrence count for `data`, reusing precomputed
/// distinct stats when present or caching a vectorized Boyer–Moore vote otherwise.
fn majority_value_and_count(
    data: &ArrayAndStats,
    stats: &IntegerStats,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(PValue, u32)>> {
    if let Some(pair) = stats.most_frequent_value_and_count() {
        return Ok(Some(pair));
    }
    Ok(data
        .get_or_try_insert_with(|| {
            let prim = data.array_as_primitive().into_owned();
            let candidate = prim.majority_candidate(exec_ctx)?.map(|(pval, count)| {
                (
                    pval,
                    u32::try_from(count).vortex_expect("array length fits in u32"),
                )
            });
            VortexResult::Ok(CachedMajority(candidate))
        })?
        .0)
}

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
            count_distinct_values: false,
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

        // All-equal valid values (`min == max`) should be compressed as constant instead.
        if stats.erased().max_minus_min() == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        // Each of the `E = V - M` non-dominant valid values creates at most 2 run transitions, so
        // `run_count - 1 <= 2 * E`. When `5 * (run_count - 1) > value_count + 1`, `M / V < 0.9` is
        // guaranteed without scanning the values.
        if u64::from(stats.run_count().saturating_sub(1)) * 5 > u64::from(value_count) + 1 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let Ok(Some((_, most_frequent_count))) = majority_value_and_count(data, &stats, exec_ctx)
        else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };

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
        let array = data.array();
        let stats = data.integer_stats(exec_ctx);
        let fill = if len > 0 && stats.null_count() as f64 / len as f64 > 0.9 {
            Some(Scalar::null(array.dtype().clone()))
        } else {
            match majority_value_and_count(data, &stats, exec_ctx)? {
                Some((most_frequent_value, most_frequent_count)) => {
                    if stats.null_count() > most_frequent_count {
                        Some(Scalar::null(array.dtype().clone()))
                    } else {
                        Some(Scalar::primitive_value(
                            most_frequent_value,
                            most_frequent_value.ptype(),
                            array.dtype().nullability(),
                        ))
                    }
                }
                None => (stats.null_count() > 0).then(|| Scalar::null(array.dtype().clone())),
            }
        };

        let sparse_encoded = Sparse::encode(array, fill, exec_ctx)?;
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
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_fastlanes::BitPacked;
    use vortex_sparse::Sparse;
    use vortex_sparse::SparseExt as _;

    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    use crate::Scheme;
    use crate::schemes::integer::BITPACKING_V1;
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
    fn sparse_scheme_uses_majority_vote_without_distinct_stats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        assert!(!SparseScheme.stats_options().count_distinct_values);

        let value_dominated =
            PrimitiveArray::from_iter((0..4_096i64).map(|i| if i % 32 == 0 { i } else { -42 }))
                .into_array();
        let comp_val = CascadingCompressor::new(vec![&SparseScheme, &BITPACKING_V1])
            .compress(&value_dominated, &mut ctx)?;
        assert!(comp_val.is::<Sparse>(), "{}", comp_val.display_tree());
        assert_arrays_eq!(comp_val, value_dominated, &mut ctx);

        let null_dominated = PrimitiveArray::from_option_iter(
            (0..4_096i64).map(|i| (i % 32 == 0).then_some(i * 1_000)),
        )
        .into_array();
        let comp_null = CascadingCompressor::new(vec![&SparseScheme, &BITPACKING_V1])
            .compress(&null_dominated, &mut ctx)?;
        assert!(comp_null.is::<Sparse>(), "{}", comp_null.display_tree());
        assert_arrays_eq!(comp_null, null_dominated, &mut ctx);
        Ok(())
    }
}
