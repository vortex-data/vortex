// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! OnPair short-string compression (dict-12 by default).

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_compressor::builtins::IntDictScheme;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::SchemeExt;
use vortex_error::VortexResult;
use vortex_onpair::Config;
use vortex_onpair::DEFAULT_CONFIG;
use vortex_onpair::MaxDictBits;
use vortex_onpair::OnPair;
use vortex_onpair::OnPairArrayExt;
use vortex_onpair::OnPairArraySlotsExt;
use vortex_onpair::Threshold;
use vortex_onpair::onpair_compress;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// The fraction of a sample's bytes that the trainer scans when estimating a compression ratio.
///
/// The default 15% suits a full chunk, but leaves a sample of about a thousand rows with some
/// 150 rows to learn from, far fewer than the full chunk trains on. The dictionary that comes
/// out is too poor to rank OnPair against FSST. Half of the sample trains a usable dictionary
/// and still leaves the other half unseen, as most rows of a full chunk are, so that the
/// estimate does not reward a dictionary fitted to the very rows it is measured on.
const SAMPLE_TRAINING_FRACTION: Threshold = match Threshold::new(0.5) {
    Ok(threshold) => threshold,
    Err(_) => unreachable!(),
};

/// OnPair short-string compression (dict-12 by default).
///
/// A default string-fragmentation scheme (alongside [`super::FSSTScheme`]) —
/// targets large columns of short-to-medium strings with high lexical
/// overlap, like URLs or log lines. Uses a learned dictionary of frequent
/// adjacent substrings (built by the OnPair trainer at compress time) and
/// token codes of up to `max_dict_bits` bits stored as a u16 child, with
/// offsets / uncompressed-lengths flowing through the cascading compressor
/// like any other primitive children.
///
/// Every dictionary budget shares one [`SchemeId`](crate::SchemeId), so a scheme built with
/// [`OnPairScheme::new`] replaces the default one rather than competing with it.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct OnPairScheme {
    max_dict_bits: MaxDictBits,
}

impl OnPairScheme {
    /// Creates an OnPair scheme whose dictionary holds up to `2^max_dict_bits` tokens, keeping
    /// every other [`DEFAULT_CONFIG`] setting. [`OnPairScheme::default`] uses 12 bits.
    pub const fn new(max_dict_bits: MaxDictBits) -> Self {
        Self { max_dict_bits }
    }

    /// The dictionary budget this scheme trains with.
    pub const fn max_dict_bits(&self) -> MaxDictBits {
        self.max_dict_bits
    }

    fn config(&self) -> Config {
        Config {
            max_dict_bits: self.max_dict_bits,
            ..DEFAULT_CONFIG
        }
    }
}

impl Default for OnPairScheme {
    fn default() -> Self {
        Self::new(DEFAULT_CONFIG.max_dict_bits)
    }
}

impl Scheme for OnPairScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.onpair"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![OnPair.id()]
    }

    /// 4 primitive slot children flow through the cascading compressor:
    /// `dict_offsets` (u32 → typically `FoR`/`BitPacked`), `codes` (u16 →
    /// usually `FastLanes::BitPacked` after scheme selection),
    /// `codes_offsets` (u32 → `FoR`), `uncompressed_lengths` (i32 → narrow
    /// + `FoR`).
    fn num_children(&self) -> usize {
        4
    }

    /// Exclude `IntDictScheme` on monotone `dict_offsets` (child 0), `codes` (child 1), and
    /// `codes_offsets` (child 2): excluding `IntDictScheme` on `codes` avoids a double dictionary
    /// gather per token, and offset children are monotonically increasing.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![DescendantExclusion {
            excluded: IntDictScheme.id(),
            children: ChildSelection::Many(&[0, 1, 2]),
        }]
    }

    /// The token dictionary: its bytes and the offsets into them.
    ///
    /// The dictionary is capped at `2^max_dict_bits` tokens however many rows it serves, yet on a
    /// sample it is a large part of the output.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed.as_opt::<OnPair>().map_or(0, |onpair| {
            onpair.dict_bytes().len() as u64 + onpair.dict_offsets().nbytes()
        })
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Children: dict offsets=0, codes=1, codes offsets=2, uncompressed lengths=3, each narrowed.
    /// OnPair stores the input's validity, which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let mut config = self.config();
        if compress_ctx.is_sample() {
            config.threshold = SAMPLE_TRAINING_FRACTION;
        }
        let encoded = onpair_compress(data.array(), config, exec_ctx)?;
        let Some(onpair_array) = encoded.as_opt::<OnPair>() else {
            return Ok(Encoded::leaf(encoded));
        };

        let children = [
            onpair_array.dict_offsets(),
            onpair_array.codes(),
            onpair_array.codes_offsets(),
            onpair_array.uncompressed_lengths(),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, child)| Ok(Child::new(self, index, narrow(child, exec_ctx)?)))
        .collect::<VortexResult<Vec<_>>>()?;

        let dtype = onpair_array.dtype().clone();
        let onpair_data = onpair_array.data().clone();
        Ok(Encoded::new(children, Vec::new(), move |children, _| {
            let [dict_offsets, codes, codes_offsets, uncompressed_lengths] =
                children.compressed()?;
            Ok(OnPair::try_new_with_data(
                dtype,
                onpair_data,
                dict_offsets,
                codes,
                codes_offsets,
                uncompressed_lengths,
                children.validity()?,
            )?
            .into_array())
        })
        .with_validity(onpair_array.array_validity()))
    }
}

/// Narrows a primitive child to its tightest int type.
fn narrow(child: &ArrayRef, exec_ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    Ok(child
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)?
        .narrow(exec_ctx)?
        .into_array())
}

// TODO(joe): re-apply Delta to the monotone `dict_offsets` / `codes_offsets` children once the
// compressor can say whether a scheme is eligible for a given child; applying it by hand
// bypassed the exclusion rules.

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_error::VortexResult;
    use vortex_onpair::DEFAULT_CONFIG;
    use vortex_onpair::OnPair;
    use vortex_onpair::OnPairArraySlotsExt;

    use super::OnPairScheme;
    use crate::CascadingCompressor;
    use crate::SESSION;
    use crate::schemes::integer::BITPACKING_V1;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::integer::IntDictScheme;

    static ONPAIR_SCHEME: OnPairScheme = OnPairScheme::new(DEFAULT_CONFIG.max_dict_bits);

    #[test]
    fn onpair_excludes_int_dict_on_codes_and_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let hosts = [
            "api.service.internal",
            "cdn.assets.internal",
            "auth.edge.internal",
            "metrics.collector.internal",
        ];
        let paths = [
            "/v1/users/profile/settings",
            "/v1/events/ingest/batch",
            "/v2/search/index/query",
            "/v2/billing/invoices/export",
        ];
        let strings: Vec<String> = (0..4_096usize)
            .map(|i| {
                format!(
                    "https://{}{}?req={:06}&shard={}",
                    hosts[i % hosts.len()],
                    paths[(i / 4) % paths.len()],
                    i,
                    i % 16
                )
            })
            .collect();
        let array = VarBinViewArray::from_iter_str(strings.iter().map(String::as_str)).into_array();

        let compressed = CascadingCompressor::new(vec![
            &ONPAIR_SCHEME,
            &IntDictScheme,
            &FOR_V1,
            &BITPACKING_V1,
        ])
        .compress(&array, &mut ctx)?;
        let onpair = compressed
            .as_opt::<OnPair>()
            .expect("expected OnPair at root");
        assert!(
            !onpair.dict_offsets().is::<Dict>()
                && !onpair.codes().is::<Dict>()
                && !onpair.codes_offsets().is::<Dict>(),
            "OnPair must exclude IntDict on dict_offsets, codes, and codes_offsets:\n{}",
            compressed.display_tree()
        );
        assert_arrays_eq!(compressed, array, &mut ctx);
        Ok(())
    }
}
