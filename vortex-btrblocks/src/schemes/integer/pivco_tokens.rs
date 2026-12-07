// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman coding of `u16` columns with large alphabets (`vortex.pivco_tokens`).

use vortex_array::ArrayId;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateScore;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_pivco_bytes::ByteOptions;
use vortex_pivco_bytes::PivcoBytes;
use vortex_pivco_bytes::PivcoTokens;
use vortex_pivco_bytes::pivco_bytes_id;
use vortex_pivco_bytes::pivco_tokens_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Arrays shorter than this stay with the lighter-weight schemes.
const MIN_LEN: usize = 1024;
/// Evenly spaced runs of [`SAMPLE_RUN_LEN`] values the estimate histograms.
const SAMPLE_RUNS: usize = 4;
const SAMPLE_RUN_LEN: usize = 16_384;
/// PIVCO's Huffman trees and block headers cost a few percent more than the order-0 entropy.
const ENTROPY_OVERHEAD: f64 = 1.04;
/// Estimated bytes of a byte child's tree and block header, per distinct byte and per child.
const TREE_BYTES_PER_SYMBOL: usize = 2;
const TREE_BYTES_PER_CHILD: usize = 24;
/// PIVCO decodes and filters slower than bit-packing, so it must save at least this fraction of
/// the bits: a saving of a few percent does not pay for the slower queries.
const MIN_SAVING: f64 = 0.20;
/// Decoding two byte streams costs far more per value than unpacking a few bits, so PIVCO must
/// also save at least this many bits per value: 20% of a 1-bit column is not worth decoding.
const MIN_SAVED_BITS: f64 = 1.0;

/// PIVCO-Huffman coding of `u16` columns (`vortex.pivco_tokens`).
///
/// The high and the low bytes are coded with one tree each, which approaches the entropy of the
/// high bytes plus that of the low bytes. It is meant for the token codes of substring
/// dictionaries such as OnPair, whose skewed 12- and 16-bit codes bit-pack to their full width.
///
/// The estimate histograms a larger sample than the compressor's own and compares the two byte
/// entropies, plus the trees, with bit-packing.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PivcoTokensScheme;

impl Scheme for PivcoTokensScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.pivco_tokens"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical.dtype(), DType::Primitive(PType::U16, _))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![pivco_tokens_id(), pivco_bytes_id()]
    }

    /// Both byte children are kept as they are coded.
    fn num_children(&self) -> usize {
        0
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
                let Some(bpv) = estimate_bpv(data.array_as_primitive(), exec_ctx)? else {
                    return Ok(EstimateVerdict::Skip);
                };
                let ratio = 16.0 / bpv;
                if ratio <= 1.0
                    || best_so_far
                        .and_then(EstimateScore::finite_ratio)
                        .is_some_and(|best| {
                            ratio * (1.0 - MIN_SAVING) <= best || 16.0 / best - bpv < MIN_SAVED_BITS
                        })
                {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(ratio))
            },
        )))
    }

    /// The high and low bytes are coded here. The input's validity is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let parts = PivcoTokens::split(data.array_as_primitive(), exec_ctx)?;
        let opts = ByteOptions::pha();
        let keep = vec![
            Child::new(
                self,
                0,
                PivcoBytes::encode_with_options(parts.hi.as_view(), opts, exec_ctx)?.into_array(),
            ),
            Child::new(
                self,
                0,
                PivcoBytes::encode_with_options(parts.lo.as_view(), opts, exec_ctx)?.into_array(),
            ),
        ];
        let nullability = parts.nullability;
        Ok(Encoded::new(Vec::new(), keep, move |children, _exec_ctx| {
            let [hi, lo] = children.kept()?;
            Ok(PivcoTokens::try_new(nullability, hi, lo, children.validity()?)?.into_array())
        })
        .with_validity(parts.validity))
    }
}

/// Estimated bits per value of [`PivcoTokens`] over up to [`SAMPLE_RUNS`] evenly spaced runs of
/// the column's valid values, or `None` when the sample holds none.
#[expect(
    clippy::cast_precision_loss,
    reason = "value and byte counts are far below 2^52"
)]
fn estimate_bpv(
    primitive: ArrayView<'_, Primitive>,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<f64>> {
    let len = primitive.len();
    let values = primitive.as_slice::<u16>();
    let mask = primitive.validity()?.execute_mask(len, exec_ctx)?;
    let num_runs = len.div_ceil(SAMPLE_RUN_LEN);
    let sampled_runs = num_runs.min(SAMPLE_RUNS);
    let mut his = [0u32; 256];
    let mut los = [0u32; 256];
    let mut sample_len = 0usize;
    for i in 0..sampled_runs {
        let start = (i * num_runs / sampled_runs) * SAMPLE_RUN_LEN;
        let end = (start + SAMPLE_RUN_LEN).min(len);
        for (offset, &value) in values[start..end].iter().enumerate() {
            if mask.value(start + offset) {
                let [lo, hi] = value.to_le_bytes();
                his[usize::from(hi)] += 1;
                los[usize::from(lo)] += 1;
                sample_len += 1;
            }
        }
    }
    if sample_len == 0 {
        return Ok(None);
    }
    let n = sample_len as f64;
    let entropy_bits = |counts: &[u32; 256]| -> f64 {
        counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| -f64::from(c) * (f64::from(c) / n).log2())
            .sum()
    };
    let distinct = |counts: &[u32; 256]| counts.iter().filter(|&&c| c > 0).count();
    let tree_bytes =
        (distinct(&his) + distinct(&los)) * TREE_BYTES_PER_SYMBOL + 2 * TREE_BYTES_PER_CHILD;
    Ok(Some(
        (entropy_bits(&his) + entropy_bits(&los)) / n * ENTROPY_OVERHEAD
            + (tree_bytes * 8) as f64 / len as f64,
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_pivco_bytes::PivcoTokens;
    use vortex_session::VortexSession;

    use super::PivcoTokensScheme;
    use crate::CascadingCompressor;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::FOR_V1;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_pivco_bytes::initialize(&session);
        session
    });

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();

    /// Skewed 12-bit token ids, as a substring dictionary produces.
    fn tokens(len: usize) -> PrimitiveArray {
        let mut rng = StdRng::seed_from_u64(3);
        let values: Buffer<u16> = (0..len)
            .map(|_| {
                // The sixth power of a uniform value piles the ids up near zero.
                let r: u128 = rng.random_range(0..4096);
                u16::try_from(r.pow(6) / 4096u128.pow(5)).unwrap_or(u16::MAX)
            })
            .collect();
        PrimitiveArray::new(values, Validity::NonNullable)
    }

    #[test]
    fn beats_bitpacking_on_skewed_tokens() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoTokensScheme, &FOR_V1, &BITPACKING]);
        let input = tokens(65_536).into_array();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            compressed.is::<PivcoTokens>(),
            "expected vortex.pivco_tokens, got {}",
            compressed.display_tree()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn skips_short_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoTokensScheme]);
        let short = tokens(100).into_array();
        assert!(!compressor.compress(&short, &mut ctx)?.is::<PivcoTokens>());
        Ok(())
    }
}
