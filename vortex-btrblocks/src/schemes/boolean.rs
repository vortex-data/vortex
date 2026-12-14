// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression of booleans, including validity arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Bool;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::runend::compress::bool_run_count_nullable;
use vortex_array::arrays::runend::compress::runend_encode_bool;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;
use vortex_pivco::estimate_byte_compressed_bits;
use vortex_pivco::pivco_id;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt;

use crate::ArrayAndStats;
use crate::BoolStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::integer::IntRLEScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme as IntSparseScheme;

/// Estimated bytes per run for `BoolRunEndScheme`: narrowed 1-based end (`1..=len`) plus 1 value
/// bit, and 1 validity bit if the array has nulls.
fn runend_bytes_per_run(len: usize, has_nulls: bool) -> f64 {
    let bits = if has_nulls { 2.0 } else { 1.0 };
    PType::min_unsigned_ptype_for_value(len as u64).byte_width() as f64 + bits / 8.0
}

/// Byte width of narrowed 0-based patch indices (`0..=last_index`) for `BoolSparseScheme`.
fn sparse_index_width(last_index: usize) -> usize {
    PType::min_unsigned_ptype_for_value(last_index as u64).byte_width()
}

/// Whether `canonical` is a boolean array, of either nullability.
fn is_bool(canonical: &Canonical) -> bool {
    matches!(canonical.dtype(), DType::Bool(_))
}

/// Share the run count between the run-end and PIVCO estimates. Bits under nulls must
/// not affect whether PIVCO yields to run-end encoding.
fn run_count(data: &ArrayAndStats, ctx: &mut ExecutionCtx) -> usize {
    struct RunCount(usize);

    data.get_or_insert_with(|| {
        let array = data.array().as_opt::<Bool>().vortex_expect("boolean input");
        RunCount(bool_run_count_nullable(array, ctx).vortex_expect("boolean validity"))
    })
    .0
}

/// How `BoolSparseScheme` encodes an array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SparsePlan {
    /// The fill value, or `None` for a null fill.
    fill: Option<bool>,
    /// The number of patches: the positions that differ from the fill.
    patches: u32,
}

impl SparsePlan {
    /// Fills with the majority value, whose patches are the minority values and the nulls, unless
    /// filling with null takes fewer patches, the valid values.
    fn new(stats: &BoolStats) -> Self {
        let majority = stats.true_count() > stats.value_count() / 2;
        let minority = if majority {
            stats.value_count() - stats.true_count()
        } else {
            stats.true_count()
        };
        let value_fill_patches = minority + stats.null_count();
        if stats.null_count() > 0 && stats.value_count() < value_fill_patches {
            Self {
                fill: None,
                patches: stats.value_count(),
            }
        } else {
            Self {
                fill: Some(majority),
                patches: value_fill_patches,
            }
        }
    }

    /// Whether every patch value is the same non-null value, stored as a constant.
    fn constant_patches(&self, stats: &BoolStats) -> bool {
        self.fill.is_some() && stats.null_count() == 0
    }

    /// Bytes per patch for the patch values: none when they are a constant, otherwise a value bit,
    /// and a validity bit when some patches are null.
    fn value_bytes_per_patch(&self, stats: &BoolStats) -> f64 {
        match self.fill {
            _ if self.constant_patches(stats) => 0.0,
            // A null fill patches only the valid values.
            None => 0.125,
            Some(_) => 0.25,
        }
    }
}

/// Descendant exclusions for strictly increasing, unique position children at child index 0.
fn monotonic_index_exclusions() -> Vec<DescendantExclusion> {
    vec![
        DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: RunEndScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: IntRLEScheme.id(),
            children: ChildSelection::One(0),
        },
        DescendantExclusion {
            excluded: IntSparseScheme.id(),
            children: ChildSelection::One(0),
        },
    ]
}

/// Run-end encoding for boolean arrays with long runs.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BoolRunEndScheme;

impl Scheme for BoolRunEndScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bool.runend"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        is_bool(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![RunEnd.id()]
    }

    /// Children: ends=0.
    fn num_children(&self) -> usize {
        1
    }

    /// RunEnd ends (child 0) are strictly increasing positions with all unique values.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        monotonic_index_exclusions()
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // `runend_encode_bool` narrows 1-based ends (`1..=len`) to the tightest unsigned type and
        // stores one value bit per run, and one validity bit per run if there are nulls. A run
        // ends wherever the value or the validity changes.
        let runs = run_count(data, exec_ctx).max(1);
        let has_nulls = data.bool_stats(exec_ctx).null_count() > 0;
        let bytes_per_run = runend_bytes_per_run(data.array_len(), has_nulls);
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(
            data.array().nbytes() as f64 / (runs as f64 * bytes_per_run),
        ))
    }

    /// Children: ends=0, and the run values, kept at 1: one bit per run, and one validity bit per
    /// run if there are nulls.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let array = data.array().as_opt::<Bool>().vortex_expect("boolean input");
        let (ends, values) = runend_encode_bool(array, exec_ctx)?;
        Ok(Encoded::new(
            vec![Child::new(self, 0, ends.into_array())],
            vec![Child::new(self, 1, values)],
            |children, exec_ctx| {
                let [ends] = children.compressed()?;
                let [values] = children.kept()?;
                Ok(RunEnd::try_new(ends, values, exec_ctx)?.into_array())
            },
        ))
    }
}

/// Sparse encoding for boolean arrays dominated by either true or false.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BoolSparseScheme;

impl Scheme for BoolSparseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bool.sparse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        is_bool(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Sparse.id(), Constant.id()]
    }

    /// Children: indices=0.
    fn num_children(&self) -> usize {
        1
    }

    /// Sparse indices (child 0) are strictly increasing positions with all unique values.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        monotonic_index_exclusions()
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Fill scalar (2 B) + constant patch-value scalar (2 B).
        const SPARSE_SCALAR_OVERHEAD_BYTES: f64 = 4.0;

        let stats = data.bool_stats(exec_ctx);
        let plan = SparsePlan::new(&stats);
        let value_bytes = plan.value_bytes_per_patch(&stats);
        let nbytes = data.array().nbytes() as f64;
        let patches = f64::from(plan.patches);
        // Even with 1-byte indices, sparse cannot shrink the bitmap.
        if patches * (1.0 + value_bytes) + SPARSE_SCALAR_OVERHEAD_BYTES >= nbytes {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        // `encode` narrows 0-based indices (`0..=last_index`) to the tightest unsigned type.
        let last_index = match plan.fill {
            Some(fill) if plan.constant_patches(&stats) => plan
                .patches
                .checked_sub(1)
                .map(|nth| {
                    let bits = data
                        .array()
                        .as_opt::<Bool>()
                        .vortex_expect("boolean input")
                        .to_bit_buffer();
                    if fill {
                        bits.select_unset(nth as usize)
                    } else {
                        bits.last_set_index()
                    }
                    .vortex_expect("exception count matches bitmap")
                })
                .unwrap_or(0),
            // With nulls, price the indices from the length rather than finding the last patch.
            _ => data.array_len().saturating_sub(1),
        };
        let index_width = sparse_index_width(last_index) as f64;
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(
            nbytes / (patches * (index_width + value_bytes) + SPARSE_SCALAR_OVERHEAD_BYTES),
        ))
    }

    /// Children: indices=0. Without nulls every patch value is the exception, so the values are a
    /// constant. Otherwise the patch values are kept at 1: one bit per patch, and one validity bit
    /// per patch if some are null.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let stats = data.bool_stats(exec_ctx);
        let plan = SparsePlan::new(&stats);
        let dtype = data.array().dtype();
        let fill = plan.fill.map_or_else(
            || Scalar::null(dtype.as_nullable()),
            |fill| Scalar::bool(fill, dtype.nullability()),
        );
        let encoded = Sparse::encode(data.array(), Some(fill), exec_ctx)?;
        let Some(sparse) = encoded.as_opt::<Sparse>() else {
            return Ok(Encoded::leaf(encoded));
        };
        let indices = sparse
            .patches()
            .indices()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let len = sparse.len();
        let fill_scalar = sparse.fill_scalar().clone();
        let indices = vec![Child::new(self, 0, indices.into_array())];

        if let Some(fill) = plan.fill
            && plan.constant_patches(&stats)
        {
            let num_patches = sparse.patches().values().len();
            // The patch values must match the dtype of the fill, which has the input's
            // nullability.
            let patch_scalar = Scalar::bool(!fill, dtype.nullability());
            return Ok(Encoded::new(
                indices,
                Vec::new(),
                move |children, exec_ctx| {
                    let [indices] = children.compressed()?;
                    Sparse::try_new(
                        indices,
                        ConstantArray::new(patch_scalar, num_patches).into_array(),
                        len,
                        fill_scalar,
                        exec_ctx,
                    )
                    .map(IntoArray::into_array)
                },
            ));
        }

        let values = sparse
            .patches()
            .values()
            .clone()
            .execute::<BoolArray>(exec_ctx)?
            .into_array();
        Ok(Encoded::new(
            indices,
            vec![Child::new(self, 1, values)],
            move |children, exec_ctx| {
                let [indices] = children.compressed()?;
                let [values] = children.kept()?;
                Sparse::try_new(indices, values, len, fill_scalar, exec_ctx)
                    .map(IntoArray::into_array)
            },
        ))
    }
}

/// Block size for [`BoolPivcoScheme`] (`8,192` rows = `1,024` bitmap bytes = 32 rANS stripes),
/// matching DataFusion's default 8,192-row batch size so sliced scans never decode a block twice.
const PIVCO_BOOL_BLOCK_SIZE: usize = 8_192;
/// Minimum boolean length for [`BoolPivcoScheme`]; shorter bitmaps stay with lighter schemes.
const PIVCO_BOOL_MIN_LEN: usize = 1024;
/// Minimum compression ratio over raw 1-bit bitpacking (`>= 10%` savings) required for
/// [`BoolPivcoScheme`] to engage, avoiding framing overhead on near-balanced bitmaps.
const PIVCO_BOOL_MIN_RATIO: f64 = 1.10;
/// Fixed framing overhead (protobuf metadata + 2-leaf tree) per encoded boolean array.
const PIVCO_BOOL_METADATA_OVERHEAD_BYTES: usize = 24;

/// PIVCO-Huffman adaptive skewed-bitmap compression (`PHA`: sparse minority indices + 32-lane
/// static Bernoulli byte-rANS) for boolean arrays, including validity bitmaps.
///
/// Tracks Shannon binary entropy `H(p)` across the `1%–15%` density range where `BoolSparseScheme`
/// breaks even on `u16`/`u32` exception indices, while decoding straight into a packed `BitBuffer`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BoolPivcoScheme;

impl Scheme for BoolPivcoScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bool.pivco"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        is_bool(canonical)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![pivco_id()]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let len = data.array_len();
        if len < PIVCO_BOOL_MIN_LEN {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let stats = data.bool_stats(exec_ctx);
        let true_count = u64::from(stats.true_count());
        let false_count = u64::from(stats.value_count()).saturating_sub(true_count);
        if true_count == 0 || false_count == 0 {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        // `pivco` PHA is a memoryless byte-level Bernoulli model (no cross-byte run model).
        // When minority bits cluster into multi-row runs (`avg minority run >= 1.5`), yield to
        // `BoolRunEndScheme` whose `ends` child compresses recursively via Delta/Sequence/FoR.
        let n_minor = true_count.min(false_count);
        let runs = u64::try_from(run_count(data, exec_ctx)).unwrap_or(u64::MAX);
        if runs.saturating_mul(3) <= n_minor.saturating_mul(4) {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        let mut counts = [0u64; 256];
        counts[0] = false_count;
        counts[1] = true_count;
        // The encoder fills null slots with the majority valid bit, choosing false on ties.
        counts[usize::from(true_count > false_count)] += u64::from(stats.null_count());
        let opts = ByteOptions::pha().with_block_size(PIVCO_BOOL_BLOCK_SIZE);
        let Ok((bits, _)) =
            estimate_byte_compressed_bits(&counts, len, PIVCO_BOOL_BLOCK_SIZE, opts)
        else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };
        let num_blocks = len.div_ceil(PIVCO_BOOL_BLOCK_SIZE);
        let est_bytes =
            bits.div_ceil(8) + (num_blocks + 1) * 4 + PIVCO_BOOL_METADATA_OVERHEAD_BYTES;
        // Charge for the validity bitmap on both sides until its own compression is known.
        let bitmap_bytes = len.div_ceil(8);
        let validity_bytes = if stats.null_count() > 0 {
            bitmap_bytes
        } else {
            0
        };
        let ratio = (bitmap_bytes + validity_bytes) as f64 / (est_bytes + validity_bytes) as f64;
        if ratio < PIVCO_BOOL_MIN_RATIO {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(ratio))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        Encoded::of_leaf(data.array().clone(), |input, exec_ctx| {
            let array = input.as_opt::<Bool>().vortex_expect("boolean input");
            let opts = ByteOptions::pha().with_block_size(PIVCO_BOOL_BLOCK_SIZE);
            Ok(Pivco::encode_bool_with_options(array, opts, exec_ctx)?.into_array())
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::RunEnd;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::builtins::IntDictScheme;
    use vortex_compressor::scheme::ChildSelection;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;
    use vortex_pivco::Pivco;
    use vortex_sparse::Sparse;

    use super::BoolRunEndScheme;
    use super::BoolSparseScheme;
    use super::runend_bytes_per_run;
    use super::sparse_index_width;
    use crate::BtrBlocksCompressorBuilder;
    use crate::SESSION;
    use crate::Scheme;
    use crate::SchemeExt;
    use crate::schemes::integer::IntRLEScheme;
    use crate::schemes::integer::RunEndScheme;
    use crate::schemes::integer::SparseScheme as IntSparseScheme;

    #[test]
    fn test_bool_runend_compresses_medium_runs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..4_096).map(|i| (i / 24) % 2 == 0)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<RunEnd>(),
            "expected RunEnd, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_bool_sparse_prices_u16_indices_at_65536_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 2,979 scattered exceptions in 65,536 rows: 8,192 B raw vs ~5,962 B with u16 indices.
        // Hardcoding u32 (4 B/patch) priced this at ~11,918 B (< 1.0x) and left it uncompressed.
        let input = BoolArray::from_iter((0..65_536).map(|i| i % 22 == 0)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::false_fill(false)]
    #[case::true_fill(true)]
    fn test_bool_sparse_prices_clustered_prefix_by_last_patch(
        #[case] fill: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 192 exceptions all within 0..255 (u8 indices -> ~196 B) followed by a long fill tail.
        // Pricing from array_len (64,000 -> u16) ranked RunEnd (272 B) ahead of Sparse.
        let input =
            BoolArray::from_iter((0..64_000).map(|i| (i < 256 && i % 4 != 3) ^ fill)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < 250);
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_bool_sparse_overhead_does_not_block_runend() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 257 flags (33 B bitmap) with 29 true bits in 15 runs, all within 0..=255.
        // Sparse needs 29 * 1 + 4 = 33 B (no savings), whereas RunEnd compresses to 32 B.
        let input = BoolArray::from_iter((0..257).map(
            |i| matches!(i, 1..=4 | 6..=9 | 11..=14 | 16..=19 | 21..=24 | 26..=29 | 251..=255),
        ))
        .into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.nbytes() < input.nbytes(),
            "expected compression below {} B, got {} B ({})",
            input.nbytes(),
            compressed.nbytes(),
            compressed.encoding_id()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    /// Arrow fields are nullable by default, so a bool column read from Arrow is nullable even
    /// without nulls. Two long runs used to stay a raw bitmap (#13223).
    #[test]
    fn test_bool_runend_compresses_nullable_without_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..65_536).map(|i| Some(i < 21_845))).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<RunEnd>(),
            "expected RunEnd, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < 64);
        assert_eq!(compressed.dtype(), input.dtype());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_bool_sparse_compresses_nullable_without_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..65_536).map(|i| Some(i % 22 == 0))).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < input.nbytes());
        assert_eq!(compressed.dtype(), input.dtype());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    /// One null used to leave the whole bitmap uncompressed.
    #[rstest]
    #[case::one_null(|i: usize| (i != 100).then_some(i < 21_845))]
    #[case::null_run(|i: usize| (!(30_000..40_000).contains(&i)).then_some(i < 21_845))]
    #[case::leading_nulls(|i: usize| (i >= 10_000).then_some(i < 21_845))]
    fn test_bool_runend_compresses_long_runs_with_nulls(
        #[case] value: fn(usize) -> Option<bool>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..65_536).map(value)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<RunEnd>(),
            "expected RunEnd, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < 64, "{} B", compressed.nbytes());
        assert_eq!(compressed.dtype(), input.dtype());
        assert_arrays_eq!(compressed, input, &mut ctx);
        // Filtering runs on the runs, which keep their validity.
        let mask = Mask::from_iter((0..65_536).map(|i| i % 7 == 0 || (95..105).contains(&i)));
        assert_arrays_eq!(
            compressed.filter(mask.clone())?,
            input.filter(mask)?,
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    // Mostly false with scattered nulls: the nulls are patches of a `false` fill.
    #[case::value_fill(|i: usize| (!i.is_multiple_of(50)).then_some(i.is_multiple_of(97)))]
    // Mostly null with scattered values: the valid values are patches of a null fill.
    #[case::null_fill(|i: usize| i.is_multiple_of(50).then_some(i.is_multiple_of(100)))]
    fn test_bool_sparse_compresses_scattered_nulls(
        #[case] value: fn(usize) -> Option<bool>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..65_536).map(value)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<Sparse>(),
            "expected Sparse, got {}",
            compressed.display_tree()
        );
        // Below the values bitmap alone, which is half of the input.
        assert!(
            compressed.nbytes() < input.nbytes() / 2,
            "{} B of {} B",
            compressed.nbytes(),
            input.nbytes()
        );
        assert_eq!(compressed.dtype(), input.dtype());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::u8_max(255, 1.125, 1)]
    #[case::u8_to_u16(256, 2.125, 2)]
    #[case::u16_max(65_535, 2.125, 2)]
    #[case::u16_to_u32(65_536, 4.125, 4)]
    fn test_bool_index_width_boundaries(
        #[case] max_pos: usize,
        #[case] expected_runend_bytes: f64,
        #[case] expected_sparse_width: usize,
    ) {
        assert!((runend_bytes_per_run(max_pos, false) - expected_runend_bytes).abs() < 1e-12);
        // A validity bit per run on top of the value bit.
        let with_nulls = expected_runend_bytes + 0.125;
        assert!((runend_bytes_per_run(max_pos, true) - with_nulls).abs() < 1e-12);
        assert_eq!(sparse_index_width(max_pos), expected_sparse_width);
    }

    #[test]
    fn test_bool_schemes_exclude_pointless_index_schemes() {
        let expected = [
            IntDictScheme.id(),
            RunEndScheme.id(),
            IntRLEScheme.id(),
            IntSparseScheme.id(),
        ];

        for scheme in [&BoolRunEndScheme as &dyn Scheme, &BoolSparseScheme] {
            let exclusions = scheme.descendant_exclusions();
            for id in expected {
                assert!(
                    exclusions.iter().any(|rule| {
                        rule.excluded == id && matches!(rule.children, ChildSelection::One(0))
                    }),
                    "{} missing child-0 exclusion for {id}",
                    scheme.scheme_name()
                );
            }
        }
    }

    #[rstest]
    #[case::all_valid(|i: usize| Some(i.is_multiple_of(22)))]
    #[case::mostly_false(|i: usize| (!i.is_multiple_of(97)).then_some(i.is_multiple_of(10)))]
    #[case::mostly_true(|i: usize| (!i.is_multiple_of(97)).then_some(!i.is_multiple_of(10)))]
    fn test_bool_pivco_compresses_nullable(
        #[case] value: fn(usize) -> Option<bool>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = BoolArray::from_iter((0..65_536).map(value)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .with_compact()
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(compressed.is::<Pivco>(), "{}", compressed.display_tree());
        // Values and validity together should fit below one raw bitmap.
        assert!(compressed.nbytes() < 65_536 / 8);
        assert_eq!(compressed.dtype(), input.dtype());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_bool_pivco_skips_balanced_values_with_nulls() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Only the validity bitmap benefits from compression.
        let values = (0..65_536).map(|i| (i % 97 != 0).then_some(i % 2 == 0));
        let input = BoolArray::from_iter(values).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .with_compact()
            .unrestricted()
            .build();

        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(!compressed.is::<Pivco>());
        assert!(compressed.nbytes() < input.nbytes());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_bool_pivco_beats_sparse_on_scattered_and_skewed_bitmaps() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // 4.55% scattered exceptions: 8,192 B raw, ~5,962 B BoolSparse, ~2,720 B BoolPivco (PHA).
        let scattered = BoolArray::from_iter((0..65_536).map(|i| i % 22 == 0)).into_array();
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .with_compact()
            .unrestricted()
            .build();

        let compressed = compressor.compress(&scattered, &mut ctx)?;
        assert!(
            compressed.is::<Pivco>(),
            "expected Pivco to beat Sparse on 4.55% scattered bools, got {}",
            compressed.encoding_id()
        );
        assert!(compressed.nbytes() < 3_500);
        assert_arrays_eq!(compressed, scattered, &mut ctx);

        // 5% deterministic random validity bitmap (262,144 rows): Sparse skips (> 1.0 b/r),
        // BoolPivco compresses ~2.7x below raw bitpacking.
        let mut state = 0x1234_5678_9abc_def0u64;
        let thresh = u64::from(u32::MAX) / 20;
        let random_5pct = BoolArray::from_iter((0..262_144).map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) < thresh
        }))
        .into_array();
        let compressed_5pct = compressor.compress(&random_5pct, &mut ctx)?;
        assert!(
            compressed_5pct.is::<Pivco>(),
            "expected Pivco on 5% random bools, got {}",
            compressed_5pct.encoding_id()
        );
        assert!(compressed_5pct.nbytes() * 2 < random_5pct.nbytes());
        assert_arrays_eq!(compressed_5pct, random_5pct, &mut ctx);

        // 50/50 balanced random bitmap stays raw bitpacked (BoolPivco skips).
        let mut s2 = 0x9e37_79b9_7f4a_7c15u64;
        let balanced = BoolArray::from_iter((0..65_536).map(|_| {
            s2 = s2
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s2 >> 63) != 0
        }))
        .into_array();
        let compressed_bal = compressor.compress(&balanced, &mut ctx)?;
        assert!(!compressed_bal.is::<Pivco>());
        assert_arrays_eq!(compressed_bal, balanced, &mut ctx);

        // Periodic/run-heavy sparse bitmap (5% true in runs of 8, like Cartesian-product tables)
        // yields to BoolRunEndScheme rather than paying memoryless rANS overhead.
        let run_heavy = BoolArray::from_iter((0..65_536).map(|i| (i % 160) < 8)).into_array();
        let compressed_runs = compressor.compress(&run_heavy, &mut ctx)?;
        assert!(
            compressed_runs.is::<RunEnd>(),
            "expected RunEnd on run-heavy sparse bools, got {}",
            compressed_runs.encoding_id()
        );
        assert_arrays_eq!(compressed_runs, run_heavy, &mut ctx);
        Ok(())
    }
}
