// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman wavelet-tree byte compression for `u8` columns (`vortex.pivco_bytes`).

use vortex_array::ArrayId;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_pivco_bytes::ByteOptions;
use vortex_pivco_bytes::DEFAULT_BLOCK_SIZE;
use vortex_pivco_bytes::PivcoBytes;
use vortex_pivco_bytes::estimate_byte_compressed_bits;
use vortex_pivco_bytes::pivco_bytes_id;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Arrays shorter than this stay with the lighter-weight schemes.
const MIN_LEN: usize = 1024;
/// Evenly spaced runs of [`SAMPLE_RUN_LEN`] values the estimate histograms.
const SAMPLE_RUNS: usize = 4;
const SAMPLE_RUN_LEN: usize = 4096;
/// Largest `bpv` cost of switching from a Huffman tree to an order-preserving one, which pushes
/// down `<`, `<=`, `>` and `>=` as well as `==` and `!=`.
const ORDER_PRESERVING_MAX_PENALTY_BPV: f64 = 0.02;
/// PIVCO decodes slower than bit-packing, so it must save at least this many bits per value, or
/// [`MIN_NARROW_BITS_SAVED`] while staying under [`MAX_NARROW_REL_RATIO`] of the baseline.
const MIN_ABSOLUTE_BITS_SAVED: f64 = 0.75;
const MIN_NARROW_BITS_SAVED: f64 = 0.35;
const MAX_NARROW_REL_RATIO: f64 = 0.80;
const MIN_RATIO_DENOMINATOR_BPV: f64 = 0.05;

/// The tree mode chosen while estimating, reused by [`Scheme::encode`].
#[derive(Clone, Copy, Debug)]
struct CachedChoice(ByteOptions);

/// PIVCO-Huffman wavelet-tree compression for `u8` columns (`vortex.pivco_bytes`).
///
/// The estimate codes a sampled byte histogram with adaptive skewed-bitmap coding (`PHA`), and
/// switches to an order-preserving tree (`OP-PHA`), which also pushes down range comparisons,
/// whenever it costs at most `0.02` bits per value more. The scheme is used only where it beats
/// both bit-packing and a bit-packed dictionary by a clear margin, since it decodes more slowly.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PivcoBytesScheme;

impl Scheme for PivcoBytesScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.pivco_bytes"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical.dtype(), DType::Primitive(PType::U8, _))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![pivco_bytes_id()]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if data.array_len() < MIN_LEN {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            |_compressor, data, best_so_far, _compress_ctx, exec_ctx| {
                if matches!(best_so_far, Some(EstimateScore::ZeroBytes)) {
                    return Ok(EstimateVerdict::Skip);
                }
                let Some(estimate) = estimate(data.array_as_primitive(), exec_ctx)? else {
                    return Ok(EstimateVerdict::Skip);
                };
                if !estimate.is_worthwhile() {
                    return Ok(EstimateVerdict::Skip);
                }
                let ratio = 8.0 / estimate.pivco_bpv.max(MIN_RATIO_DENOMINATOR_BPV);
                if best_so_far
                    .and_then(EstimateScore::finite_ratio)
                    .is_some_and(|best| ratio <= best)
                {
                    return Ok(EstimateVerdict::Skip);
                }
                drop(data.get_or_insert_with(|| CachedChoice(estimate.opts)));
                Ok(EstimateVerdict::Ratio(ratio))
            },
        )))
    }

    /// The array stores the input's validity, which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let mut estimate_err = None;
        let CachedChoice(opts) =
            *data.get_or_insert_with(|| match estimate(data.array_as_primitive(), exec_ctx) {
                Ok(estimate) => {
                    CachedChoice(estimate.map_or_else(ByteOptions::pha, |estimate| estimate.opts))
                }
                Err(err) => {
                    estimate_err = Some(err);
                    CachedChoice(ByteOptions::pha())
                }
            });
        if let Some(err) = estimate_err {
            return Err(err);
        }
        Encoded::of_leaf(data.array().clone(), move |input, exec_ctx| {
            let input = input
                .as_opt::<Primitive>()
                .vortex_expect("compressing the validity keeps a primitive leaf primitive");
            Ok(PivcoBytes::encode_with_options(input, opts, exec_ctx)?.into_array())
        })
    }
}

/// A sampled estimate of a `u8` column's PIVCO size against a bit-packing or dictionary baseline.
struct Estimate {
    opts: ByteOptions,
    pivco_bpv: f64,
    bitpacked_bpv: f64,
}

impl Estimate {
    fn is_worthwhile(&self) -> bool {
        let saved = self.bitpacked_bpv - self.pivco_bpv;
        saved >= MIN_ABSOLUTE_BITS_SAVED
            || (saved >= MIN_NARROW_BITS_SAVED
                && self.pivco_bpv <= MAX_NARROW_REL_RATIO * self.bitpacked_bpv)
    }
}

/// Histograms up to [`SAMPLE_RUNS`] evenly spaced runs of the column, counting each null as the
/// most common valid byte, which is how [`PivcoBytes`] codes nulls.
fn sampled_histogram(
    primitive: ArrayView<'_, Primitive>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<([u64; 256], usize)>> {
    let len = primitive.len();
    let values = primitive.as_slice::<u8>();
    let validity = primitive.validity()?;
    let num_runs = len.div_ceil(SAMPLE_RUN_LEN);
    let sampled_runs = num_runs.min(SAMPLE_RUNS);
    let mut counts = [0u64; 256];
    let mut sample_len = 0usize;
    for i in 0..sampled_runs {
        let run = i * num_runs / sampled_runs;
        let start = run * SAMPLE_RUN_LEN;
        let end = (start + SAMPLE_RUN_LEN).min(len);
        sample_len += end - start;
        let run_values = &values[start..end];
        match &validity {
            Validity::NonNullable | Validity::AllValid => accumulate(&mut counts, run_values),
            Validity::AllInvalid => {}
            Validity::Array(_) => {
                match validity
                    .slice(start..end)?
                    .execute_mask(end - start, exec_ctx)?
                {
                    Mask::AllTrue(_) => accumulate(&mut counts, run_values),
                    Mask::AllFalse(_) => {}
                    Mask::Values(mask) => {
                        for &(s, e) in mask.slices() {
                            accumulate(&mut counts, &run_values[s..e]);
                        }
                    }
                }
            }
        }
    }
    let valid: u64 = counts.iter().sum();
    if valid == 0 {
        return Ok(None);
    }
    let (fill, _) = counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .ok_or_else(|| vortex_err!("histogram has 256 entries"))?;
    counts[fill] += u64::try_from(sample_len)? - valid;
    Ok(Some((counts, sample_len)))
}

fn accumulate(counts: &mut [u64; 256], values: &[u8]) {
    for &v in values {
        counts[usize::from(v)] += 1;
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "bit and byte counts are far below 2^52"
)]
fn estimate(
    primitive: ArrayView<'_, Primitive>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<Estimate>> {
    let total_len = primitive.len();
    let Some((counts, sample_len)) = sampled_histogram(primitive, exec_ctx)? else {
        return Ok(None);
    };
    let block_len = DEFAULT_BLOCK_SIZE.min(sample_len);
    let bpv = |opts: ByteOptions| -> VortexResult<f64> {
        let (bits, _) = estimate_byte_compressed_bits(&counts, sample_len, block_len, opts)
            .map_err(|e| vortex_err!("PIVCO estimate: {e}"))?;
        Ok(bits as f64 / sample_len as f64)
    };
    let mut opts = ByteOptions::pha();
    let mut content_bpv = bpv(opts)?;
    let order_preserving = ByteOptions::op_pha();
    let order_preserving_bpv = bpv(order_preserving)?;
    if order_preserving_bpv <= content_bpv + ORDER_PRESERVING_MAX_PENALTY_BPV {
        opts = order_preserving;
        content_bpv = order_preserving_bpv;
    }

    // A `u32` offset and about one header byte per active symbol per block, plus the tree.
    let active = counts.iter().filter(|&&c| c > 0).count();
    let num_blocks = total_len.div_ceil(DEFAULT_BLOCK_SIZE);
    let overhead_bytes = num_blocks * (4 + active.min(32)) + 4 + 2 * active + 16;
    let pivco_bpv = content_bpv + (overhead_bytes * 8) as f64 / total_len as f64;

    // Bit-packing to the widest byte in the sample, or dictionary codes bit-packed to the number
    // of distinct bytes, so that low-cardinality columns stay dictionaries, which decode faster
    // and pass through the dictionary layout.
    let max_byte = counts.iter().rposition(|&c| c > 0).unwrap_or_default();
    let bitpacked_bpv = f64::from(usize::BITS - max_byte.leading_zeros());
    let dict_bpv = f64::from(usize::BITS - active.saturating_sub(1).leading_zeros())
        + (active * 8) as f64 / total_len as f64;
    let bitpacked_bpv = bitpacked_bpv.min(dict_bpv);

    Ok(Some(Estimate {
        opts,
        pivco_bpv,
        bitpacked_bpv,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_pivco_bytes::PivcoBytes;
    use vortex_session::VortexSession;

    use super::PivcoBytesScheme;
    use crate::CascadingCompressor;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::IntDictScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_pivco_bytes::initialize(&session);
        session
    });

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();

    fn skewed(len: usize) -> Vec<u8> {
        let mut rng = StdRng::seed_from_u64(7);
        (0..len)
            .map(|_| match rng.random_range(0..100u32) {
                0..75 => b'a',
                75..92 => b'b',
                92..98 => rng.random_range(b'0'..=b'9'),
                _ => rng.random::<u8>(),
            })
            .collect()
    }

    #[test]
    fn picks_pivco_bytes_for_a_skewed_column() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor =
            CascadingCompressor::new(vec![&BITPACKING, &IntDictScheme, &PivcoBytesScheme]);
        for validity in [
            Validity::NonNullable,
            Validity::from_iter((0..65_536).map(|i| i % 9 != 0)),
        ] {
            let input =
                PrimitiveArray::new(Buffer::copy_from(skewed(65_536)), validity).into_array();
            let compressed = compressor.compress(&input, &mut ctx)?;
            assert!(
                compressed.is::<PivcoBytes>(),
                "expected vortex.pivco_bytes, got {}",
                compressed.display_tree()
            );
            assert!(compressed.nbytes() * 3 < input.nbytes());
            assert_arrays_eq!(compressed, input, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn skips_short_uniform_and_non_u8_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoBytesScheme]);

        let short = PrimitiveArray::from_iter(skewed(1_000)).into_array();
        assert!(compressor.compress(&short, &mut ctx)?.is::<Primitive>());

        // Uniform bytes need all 8 bits: PIVCO cannot beat storing them.
        let mut rng = StdRng::seed_from_u64(3);
        let uniform =
            PrimitiveArray::from_iter((0..20_000).map(|_| rng.random::<u8>())).into_array();
        assert!(compressor.compress(&uniform, &mut ctx)?.is::<Primitive>());

        let wide =
            PrimitiveArray::from_iter(skewed(20_000).into_iter().map(u16::from)).into_array();
        assert!(!compressor.compress(&wide, &mut ctx)?.is::<PivcoBytes>());
        Ok(())
    }
}
