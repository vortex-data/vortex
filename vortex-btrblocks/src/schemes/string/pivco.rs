// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PIVCO-Huffman wavelet-tree compression of string bytes (`vortex.varbin_adaptor`).

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinAdaptor;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::varbin_adaptor::VarBinAdaptorArraySlotsExt;
use vortex_array::arrays::varbin_adaptor::varbin_adaptor_id;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;
use vortex_pivco::encode_varbin_adaptor;
use vortex_pivco::pivco_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Arrays shorter than this stay with the lighter-weight schemes.
const MIN_LEN: usize = 1024;

/// PIVCO-Huffman compression of the bytes of `Utf8` and `Binary` values
/// (`vortex.varbin_adaptor`).
///
/// The rows' bytes are coded back to back with adaptive skewed-bitmap coding (`PHA`) in a
/// `vortex.pivco` child, and the row offsets are a child that is compressed further. Unlike
/// FSST and OnPair it codes single bytes rather than substrings, so it wins on columns whose bytes
/// are skewed but not repetitive, such as codes, digits and short identifiers. The sample-based
/// selector keeps whichever of them is smallest.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PivcoStringScheme;

impl PivcoStringScheme {
    /// Arrays shorter than this are never coded with this scheme: they stay with the
    /// lighter-weight schemes.
    pub const MIN_LEN: usize = MIN_LEN;
}

impl Scheme for PivcoStringScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.pivco"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8() || canonical.dtype().is_binary()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![varbin_adaptor_id(), pivco_id()]
    }

    /// Children: offsets=0.
    fn num_children(&self) -> usize {
        1
    }

    /// The tree the bytes are coded with, however many rows it serves.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed
            .as_opt::<VarBinAdaptor>()
            .and_then(|string| {
                string
                    .bytes()
                    .as_opt::<Pivco>()
                    .map(|b| b.data().tree_bytes().len())
            })
            .map_or(0, |n| n as u64)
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
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Children: offsets=0. The input's validity is registered; the coded bytes are kept as they
    /// are.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let input = data.array().clone().execute::<VarBinViewArray>(exec_ctx)?;
        let encoded = encode_varbin_adaptor(&input, ByteOptions::pha(), exec_ctx)?;
        let offsets = encoded
            .offsets()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let bytes = encoded.bytes().clone();
        let dtype = encoded.dtype().clone();
        Ok(Encoded::new(
            vec![Child::new(self, 0, offsets.into_array())],
            Vec::new(),
            move |children, _exec_ctx| {
                let [offsets] = children.compressed()?;
                Ok(
                    VarBinAdaptor::try_new(dtype, bytes, offsets, children.validity()?)?
                        .into_array(),
                )
            },
        )
        .with_validity(input.validity()?))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinAdaptor;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::PivcoStringScheme;
    use crate::CascadingCompressor;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::FOR_V1;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_pivco::initialize(&session);
        session
    });

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();

    /// Variable-length strings of skewed digits, which no substring dictionary captures.
    fn digit_strings(len: usize, nullable: bool) -> VarBinArray {
        let mut rng = StdRng::seed_from_u64(11);
        let rows = (0..len).map(|i| {
            let width = rng.random_range(1..12usize);
            let row: String = (0..width)
                .map(|_| match rng.random_range(0..100u32) {
                    0..60 => '0',
                    60..85 => '1',
                    _ => char::from(rng.random_range(b'2'..=b'9')),
                })
                .collect();
            (!nullable || i % 9 != 4).then_some(row)
        });
        VarBinArray::from_iter(rows, DType::Utf8(nullable.into()))
    }

    #[test]
    fn compresses_skewed_strings_and_their_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoStringScheme, &FOR_V1, &BITPACKING]);
        for nullable in [false, true] {
            let input = digit_strings(20_000, nullable).into_array();
            let compressed = compressor.compress(&input, &mut ctx)?;
            assert!(
                compressed.is::<VarBinAdaptor>(),
                "expected vortex.varbin_adaptor, got {}",
                compressed.display_tree()
            );
            assert!(compressed.nbytes() * 2 < input.nbytes());
            assert_arrays_eq!(compressed, input, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn skips_short_columns() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&PivcoStringScheme]);
        let short = digit_strings(100, false).into_array();
        assert!(!compressor.compress(&short, &mut ctx)?.is::<VarBinAdaptor>());
        Ok(())
    }
}
