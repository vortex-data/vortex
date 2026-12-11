// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression of non-nullable booleans, including validity arrays.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Bool;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::runend::compress::bool_run_count;
use vortex_array::arrays::runend::compress::runend_encode_bool;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_sparse::Sparse;
use vortex_sparse::SparseExt;
use vortex_strided::StridedXor;
use vortex_strided::StridedXorArraySlotsExt;
use vortex_strided::strided_xor_encode;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::integer::IntRLEScheme;
use crate::schemes::integer::RunEndScheme;
use crate::schemes::integer::SparseScheme as IntSparseScheme;

/// Estimated bytes per run for `BoolRunEndScheme`: narrowed 1-based end (`1..=len`) plus 1 bit.
fn runend_bytes_per_run(len: usize) -> f64 {
    PType::min_unsigned_ptype_for_value(len as u64).byte_width() as f64 + 0.125
}

/// Byte width of narrowed 0-based patch indices (`0..=last_index`) for `BoolSparseScheme`.
fn sparse_index_width(last_index: usize) -> usize {
    PType::min_unsigned_ptype_for_value(last_index as u64).byte_width()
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
        canonical.dtype() == &DType::Bool(Nullability::NonNullable)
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
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let bits = data
            .array()
            .as_opt::<Bool>()
            .vortex_expect("boolean input")
            .to_bit_buffer();
        // `runend_encode_bool` narrows 1-based ends (`1..=len`) to the tightest unsigned type and
        // stores one value bit per run.
        let runs = bool_run_count(&bits).max(1);
        let bytes_per_run = runend_bytes_per_run(data.array_len());
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(
            data.array().nbytes() as f64 / (runs as f64 * bytes_per_run),
        ))
    }

    /// Children: ends=0, and the run values, kept at 1: one bit per run.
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
        canonical.dtype() == &DType::Bool(Nullability::NonNullable)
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
        const SPARSE_SCALAR_OVERHEAD_BYTES: u64 = 4;

        let stats = data.bool_stats(exec_ctx);
        let fill = stats.true_count() > stats.value_count() / 2;
        let exceptions = if fill {
            stats.value_count() - stats.true_count()
        } else {
            stats.true_count()
        };
        let nbytes = data.array().nbytes();
        // Even with 1-byte indices, sparse cannot shrink the bitmap.
        if u64::from(exceptions).saturating_add(SPARSE_SCALAR_OVERHEAD_BYTES) >= nbytes {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        // `encode` narrows 0-based indices (`0..=last_index`) to the tightest unsigned type.
        let last_index = exceptions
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
            .unwrap_or(0);
        let index_width = sparse_index_width(last_index);
        CompressionEstimate::Verdict(EstimateVerdict::Ratio(
            nbytes as f64
                / (exceptions as f64 * index_width as f64 + SPARSE_SCALAR_OVERHEAD_BYTES as f64),
        ))
    }

    /// Children: indices=0. Every patch value is the exception, so the values are a constant.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let stats = data.bool_stats(exec_ctx);
        let fill = stats.true_count() > stats.value_count() / 2;
        let encoded = Sparse::encode(data.array(), Some(Scalar::from(fill)), exec_ctx)?;
        let Some(sparse) = encoded.as_opt::<Sparse>() else {
            return Ok(Encoded::leaf(encoded));
        };
        let indices = sparse
            .patches()
            .indices()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let num_patches = sparse.patches().values().len();
        let len = sparse.len();
        let fill_scalar = sparse.fill_scalar().clone();
        Ok(Encoded::new(
            vec![Child::new(self, 0, indices.into_array())],
            Vec::new(),
            move |children, exec_ctx| {
                let [indices] = children.compressed()?;
                Sparse::try_new(
                    indices,
                    ConstantArray::new(!fill, num_patches).into_array(),
                    len,
                    fill_scalar,
                    exec_ctx,
                )
                .map(IntoArray::into_array)
            },
        ))
    }
}

/// Common small periodic strides probed on flat 1D boolean arrays when no structural stride hint
/// is present.
const BOOL_PROBE_STRIDES: &[usize] = &[2, 3, 4, 7, 8, 12, 16, 24, 32, 60, 64];

/// Maximum number of leading bits inspected by the 1D boolean periodicity probe.
const BOOL_PROBE_WINDOW: usize = 512;

/// Target bit count for the stride-preserving contiguous trial sample.
const BOOL_TARGET_SAMPLE_BITS: usize = 32_768;

/// Maximum vertical flip rate for `StridedXorScheme` to run a trial compression.
const MAX_XOR_FLIP_RATE: f64 = 0.25;

/// Strided vertical XOR encoding for 2D / periodic boolean arrays and validity bitmaps.
///
/// Computes `xor[i] = bit[i] ^ bit[i - stride]` and cascades the sparse flip bitmap through
/// downstream boolean schemes (such as [`BoolSparseScheme`] or [`BoolRunEndScheme`]).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StridedXorScheme;

impl Scheme for StridedXorScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.bool.strided_xor"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Bool(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![StridedXor.id()]
    }

    /// Children: xors=0.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if compress_ctx.finished_cascading() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let bool_array = data.array().as_opt::<Bool>().vortex_expect("boolean input");
        let Some(stride) = resolve_bool_stride(&bool_array.into_owned(), &compress_ctx) else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };

        let scheme = *self;
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, _threshold, compress_ctx, exec_ctx| {
                let len = data.array_len();
                let sample_rows = (BOOL_TARGET_SAMPLE_BITS / stride).clamp(4, 32);
                let sample_len = (sample_rows * stride).min(len);

                let (sample_array, sample_ctx) = if sample_len < len {
                    let sliced = data
                        .array()
                        .slice(0..sample_len)?
                        .execute::<Canonical>(exec_ctx)?
                        .into_array();
                    (sliced, compress_ctx.with_sampling())
                } else {
                    (data.array().clone(), compress_ctx.with_trial())
                };

                let sample_before = sample_array.nbytes();
                if sample_before == 0 {
                    return Ok(EstimateVerdict::Skip);
                }

                let sample_bool = sample_array.as_::<Bool>().into_owned();
                let encoded = strided_xor_encode(&sample_bool, stride, 0, exec_ctx)?;
                let xors_bits = encoded.xors().as_::<Bool>().to_bit_buffer();
                // Check flip rate after the seed row; skip early if vertical flips are too dense.
                if xors_bits.len() > stride {
                    let residual_len = xors_bits.len() - stride;
                    let flips = xors_bits.count_range(stride, xors_bits.len());
                    if (flips as f64 / residual_len as f64) >= MAX_XOR_FLIP_RATE {
                        return Ok(EstimateVerdict::Skip);
                    }
                }

                let sample_encoded =
                    encode_xor_with_stride(&scheme, &sample_bool, stride, exec_ctx)?;
                let compressed = compressor.compress_encoded(
                    scheme.id(),
                    sample_encoded,
                    &sample_ctx,
                    exec_ctx,
                )?;
                let sample_after = compressed.nbytes();
                if sample_after == 0 || sample_after >= sample_before {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(
                    sample_before as f64 / sample_after as f64,
                ))
            },
        )))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let bool_array = data
            .array()
            .as_opt::<Bool>()
            .vortex_expect("boolean input")
            .into_owned();
        let Some(stride) = resolve_bool_stride(&bool_array, compress_ctx) else {
            return Ok(Encoded::leaf(data.array().clone()));
        };
        encode_xor_with_stride(self, &bool_array, stride, exec_ctx)
    }
}

fn encode_xor_with_stride(
    scheme: &StridedXorScheme,
    bool_array: &vortex_array::arrays::BoolArray,
    stride: usize,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Encoded> {
    let encoded = strided_xor_encode(bool_array, stride, 0, exec_ctx)?;
    let xors = encoded.xors().clone();
    let validity = bool_array.validity()?;
    let len = bool_array.len();
    Ok(Encoded::new(
        vec![Child::new(scheme, 0, xors)],
        Vec::new(),
        move |children, _exec_ctx| {
            let [xors] = children.compressed()?;
            let validity = children.validity()?;
            StridedXor::try_new(xors, stride, 0, 0, len, validity).map(IntoArray::into_array)
        },
    )
    .with_validity(validity))
}

fn resolve_bool_stride(
    bool_array: &vortex_array::arrays::BoolArray,
    compress_ctx: &CompressorContext,
) -> Option<usize> {
    let len = bool_array.len();
    if let Some(hint) = compress_ctx.stride_hint() {
        return (hint >= 2 && len >= hint.saturating_mul(2)).then_some(hint);
    }

    if compress_ctx.is_sample()
        || !compress_ctx.cascade_history().is_empty()
        || len < BOOL_PROBE_WINDOW * 2
    {
        return None;
    }

    let bits = bool_array.to_bit_buffer();
    let window = len.min(BOOL_PROBE_WINDOW);
    let ones = bits.count_range(0, window);
    let raw_minority = ones.min(window - ones) as f64 / window as f64;
    let stride1_rate = flip_rate(&bits, window, 1);
    let baseline = raw_minority.min(stride1_rate);

    let mut best_stride = None;
    let mut best_rate = (baseline * 0.5).min(0.20);
    for &stride in BOOL_PROBE_STRIDES {
        if window < stride * 3 {
            continue;
        }
        let rate = flip_rate(&bits, window, stride);
        if rate < best_rate {
            best_rate = rate;
            best_stride = Some(stride);
        }
    }
    best_stride
}

fn flip_rate(bits: &vortex_buffer::BitBuffer, window: usize, stride: usize) -> f64 {
    let count = window.saturating_sub(stride);
    if count == 0 {
        return 1.0;
    }
    let flips = (stride..window)
        .filter(|&i| bits.value(i) ^ bits.value(i - stride))
        .count();
    flips as f64 / count as f64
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
        assert!((runend_bytes_per_run(max_pos) - expected_runend_bytes).abs() < 1e-12);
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
}
