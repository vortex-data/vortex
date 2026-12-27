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
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_error::VortexResult;
use vortex_onpair::Config;
use vortex_onpair::DEFAULT_CONFIG;
use vortex_onpair::MaxDictBits;
use vortex_onpair::OnPair;
use vortex_onpair::OnPairArrayExt;
use vortex_onpair::OnPairArraySlotsExt;
use vortex_onpair::Parser;
use vortex_onpair::Threshold;
use vortex_onpair::onpair_compress_with_parser;
use vortex_onpair::onpair_train_parser;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeState;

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
/// The dictionary is trained once and reused on later chunks of a column.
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

    fn train(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        let mut config = self.config();
        if compress_ctx.is_sample() {
            config.threshold = SAMPLE_TRAINING_FRACTION;
        }
        let parser = onpair_train_parser(data.array(), config, exec_ctx)?;
        Ok(Some(SchemeState::new(parser)))
    }

    /// Children: dict offsets=0, codes=1, codes offsets=2, uncompressed lengths=3, each narrowed.
    /// OnPair stores the input's validity, which is registered.
    ///
    /// Any dictionary can encode any string.
    fn encode_with(
        &self,
        data: &ArrayAndStats,
        state: &SchemeState,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        let encoded = onpair_compress_with_parser(data.array(), state.get::<Parser>()?, exec_ctx)?;
        let Some(onpair_array) = encoded.as_opt::<OnPair>() else {
            return Ok(Some(Encoded::leaf(encoded)));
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
        let encoded = Encoded::new(children, Vec::new(), move |children, _| {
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
        .with_validity(onpair_array.array_validity());
        Ok(Some(encoded))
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
    use std::num::NonZeroU64;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_onpair::OnPair;
    use vortex_session::VortexSession;

    use super::OnPairScheme;

    #[test]
    fn chunks_reuse_the_dictionary_until_the_strings_change() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_onpair::initialize(&session);
        vortex_aggregates::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let urls = |chunk: u64| {
            VarBinViewArray::from_iter_str((0..4096).map(|row| {
                let item = (chunk * 4096 + row) * 7919 % 100_003;
                format!("https://shop.example.com/product/{item}?ref=home")
            }))
            .into_array()
        };
        let logs = VarBinViewArray::from_iter_str((0..4096u64).map(|row| {
            let shard = row * 104_729 % 9973;
            format!("WARN [replica {shard}] LAGGING BEHIND LEADER, RETRY SCHEDULED")
        }))
        .into_array();

        let mut column = CascadingCompressor::empty()
            .with_scheme(OnPairScheme::default())
            .column(NonZeroU64::MIN)
            .ok_or_else(|| vortex_err!("plan reuse is enabled"))?;
        let mut dictionaries = Vec::new();
        for chunk in [urls(0), urls(1), logs] {
            let (compressed, outcome) = column.plan().compress(&chunk, &mut ctx)?;
            column.observe(outcome);

            let onpair = compressed
                .as_opt::<OnPair>()
                .ok_or_else(|| vortex_err!("expected OnPair"))?;
            dictionaries.push(onpair.dict_bytes().to_vec());
            assert_arrays_eq!(compressed, chunk, &mut ctx);
        }

        assert_eq!(dictionaries[0], dictionaries[1]);
        assert_ne!(dictionaries[1], dictionaries[2]);
        Ok(())
    }
}
