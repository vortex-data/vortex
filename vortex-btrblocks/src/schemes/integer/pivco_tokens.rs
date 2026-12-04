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
use vortex_pivco_bytes::MIN_CODED_GROUP_LEN;
use vortex_pivco_bytes::PivcoBytes;
use vortex_pivco_bytes::PivcoTokens;
use vortex_pivco_bytes::pivco_bytes_id;
use vortex_pivco_bytes::pivco_tokens_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;
use crate::schemes::string::OnPairScheme;

/// Arrays shorter than this stay with the lighter-weight schemes.
const MIN_LEN: usize = 1024;
/// Evenly spaced runs of [`SAMPLE_RUN_LEN`] values the estimate histograms. The groups split the
/// sample 256 ways, so it is larger than the compressor's own samples.
const SAMPLE_RUNS: usize = 4;
const SAMPLE_RUN_LEN: usize = 16_384;
/// PIVCO's Huffman trees and block headers cost a few percent more than the order-0 entropy.
const ENTROPY_OVERHEAD: f64 = 1.04;
/// Estimated bytes of one group's tree and block header, per distinct low byte in the group.
const TREE_BYTES_PER_SYMBOL: usize = 2;
const TREE_BYTES_PER_GROUP: usize = 24;
/// OnPair's token codes are its child 1.
const ONPAIR_CODES_CHILD: usize = 1;
/// PIVCO decodes slower than bit-packing, so it must save at least this fraction of the bits.
const MIN_SAVING: f64 = 0.05;

/// PIVCO-Huffman coding of `u16` columns (`vortex.pivco_tokens`).
///
/// The high byte of every value is coded with one tree, and the low bytes with one tree per high
/// byte, which approaches the order-0 entropy of the values. It is meant for the token codes of
/// substring dictionaries such as OnPair, whose skewed 12- and 16-bit codes bit-pack to their full
/// width.
///
/// It is only tried on OnPair's codes. Other `u16` columns, such as narrowed integers and
/// dictionary codes, would often code smaller too, but decode several times slower than
/// bit-packed.
///
/// Splitting a small sample 256 ways would leave every group too short to code, so the estimate
/// histograms a larger sample instead and compares its entropy, plus the trees, with
/// bit-packing.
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

    /// Children: short low-byte groups=0, which are compressed further.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        let under_onpair_codes = compress_ctx.cascade_history().last()
            == Some(&(OnPairScheme::default().id(), ONPAIR_CODES_CHILD));
        if !under_onpair_codes || data.array_len() < MIN_LEN {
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
                if best_so_far
                    .and_then(EstimateScore::finite_ratio)
                    .is_some_and(|best| ratio * (1.0 - MIN_SAVING) <= best)
                {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(ratio))
            },
        )))
    }

    /// The high bytes and the longer groups are coded here; the short groups are compressed
    /// further. The input's validity is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let parts = PivcoTokens::split(data.array_as_primitive(), exec_ctx)?;
        let opts = ByteOptions::pha();
        let mut keep = vec![Child::new(
            self,
            0,
            PivcoBytes::encode_with_options(parts.hi.as_view(), opts, exec_ctx)?.into_array(),
        )];
        let mut compress = Vec::new();
        let mut coded = Vec::with_capacity(parts.groups.len());
        for group in parts.groups {
            if group.len() < MIN_CODED_GROUP_LEN {
                compress.push(Child::new(self, 0, group.into_array()));
                coded.push(false);
            } else {
                let group = PivcoBytes::encode_with_options(group.as_view(), opts, exec_ctx)?;
                keep.push(Child::new(self, 0, group.into_array()));
                coded.push(true);
            }
        }
        let nullability = parts.nullability;
        let group_his = parts.group_his;
        Ok(Encoded::new(compress, keep, move |children, _exec_ctx| {
            let [hi] = children.kept()?;
            let groups = coded
                .iter()
                .map(|&coded| {
                    let [group] = if coded {
                        children.kept()?
                    } else {
                        children.compressed()?
                    };
                    Ok(group)
                })
                .collect::<VortexResult<Vec<_>>>()?;
            Ok(
                PivcoTokens::try_new(nullability, hi, children.validity()?, group_his, groups)?
                    .into_array(),
            )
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
    let mut counts = vec![0u32; 1 << 16];
    let mut sample_len = 0usize;
    for i in 0..sampled_runs {
        let start = (i * num_runs / sampled_runs) * SAMPLE_RUN_LEN;
        let end = (start + SAMPLE_RUN_LEN).min(len);
        for (offset, &value) in values[start..end].iter().enumerate() {
            if mask.value(start + offset) {
                counts[usize::from(value)] += 1;
                sample_len += 1;
            }
        }
    }
    if sample_len == 0 {
        return Ok(None);
    }
    let n = sample_len as f64;
    let entropy_bits: f64 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| -f64::from(c) * (f64::from(c) / n).log2())
        .sum();
    let distinct = counts.iter().filter(|&&c| c > 0).count();
    let groups = counts
        .chunks(256)
        .filter(|group| group.iter().any(|&c| c > 0))
        .count();
    let tree_bytes = distinct * TREE_BYTES_PER_SYMBOL + (groups + 1) * TREE_BYTES_PER_GROUP;
    Ok(Some(
        entropy_bits / n * ENTROPY_OVERHEAD + (tree_bytes * 8) as f64 / len as f64,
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
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_onpair::OnPair;
    use vortex_onpair::OnPairArraySlotsExt;
    use vortex_pivco_bytes::PivcoTokens;
    use vortex_session::VortexSession;

    use super::PivcoTokensScheme;
    use crate::CascadingCompressor;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::string::OnPairScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_pivco_bytes::initialize(&session);
        vortex_onpair::initialize(&session);
        session
    });

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();
    static ONPAIR: LazyLock<OnPairScheme> = LazyLock::new(OnPairScheme::default);

    /// Skewed 12-bit token ids, as a substring dictionary produces.
    fn tokens(len: usize) -> PrimitiveArray {
        let mut rng = StdRng::seed_from_u64(3);
        let values: Buffer<u16> = (0..len)
            .map(|_| {
                let r: u64 = rng.random_range(0..4096);
                u16::try_from(r * r * r * r / (4096 * 4096 * 4096)).unwrap_or(u16::MAX)
            })
            .collect();
        PrimitiveArray::new(values, Validity::NonNullable)
    }

    /// Text drawn from a skewed vocabulary, so OnPair's token codes are skewed too.
    fn skewed_text(len: usize) -> VarBinViewArray {
        let mut rng = StdRng::seed_from_u64(3);
        let words: Vec<String> = (0..20_000).map(|i| format!("w{i:x}q")).collect();
        let rows = (0..len).map(|_| {
            let line: Vec<&str> = (0..6)
                .map(|_| {
                    let r: u64 = rng.random_range(0..20_000);
                    words[usize::try_from(r * r * r / (20_000 * 20_000)).unwrap_or(0)].as_str()
                })
                .collect();
            Some(line.join(" "))
        });
        VarBinViewArray::from_iter_nullable_str(rows)
    }

    #[test]
    fn codes_onpair_tokens() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor =
            CascadingCompressor::new(vec![&*ONPAIR, &PivcoTokensScheme, &FOR_V1, &BITPACKING]);
        let input = skewed_text(32_768).into_array();
        let compressed = compressor.compress(&input, &mut ctx)?;
        let onpair_array = compressed
            .as_opt::<OnPair>()
            .ok_or_else(|| vortex_err!("expected OnPair, got {}", compressed.display_tree()))?;
        assert!(
            onpair_array.codes().is::<PivcoTokens>(),
            "expected vortex.pivco_tokens codes, got {}",
            compressed.display_tree()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn skips_other_u16_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoTokensScheme, &FOR_V1, &BITPACKING]);
        let input = tokens(65_536).into_array();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(!compressed.is::<PivcoTokens>());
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
