// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FSST with PIVCO-Huffman coded code bytes (`vortex.pivco_fsst`).

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_pivco_bytes::ByteOptions;
use vortex_pivco_bytes::PivcoBytes;
use vortex_pivco_bytes::PivcoFsst;
use vortex_pivco_bytes::PivcoFsstArrayExt;
use vortex_pivco_bytes::pivco_bytes_id;
use vortex_pivco_bytes::pivco_fsst_id;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Arrays shorter than this stay with the lighter-weight schemes.
const MIN_LEN: usize = 1024;

/// FSST whose one-byte codes are coded with PIVCO-Huffman (`vortex.pivco_fsst`).
///
/// FSST leaves its codes as raw bytes, although some codes are far more common than others.
/// Coding them with adaptive skewed-bitmap coding (`PHA`) makes the column about a tenth smaller
/// than plain FSST on text, at the cost of decoding the codes before FSST decompresses them. The
/// sample-based selector keeps whichever of the string schemes is smallest.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PivcoFsstScheme;

impl Scheme for PivcoFsstScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.pivco_fsst"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8() || canonical.dtype().is_binary()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![pivco_fsst_id(), pivco_bytes_id()]
    }

    /// Children: code offsets=0, uncompressed lengths=1.
    fn num_children(&self) -> usize {
        2
    }

    /// The symbol table and the tree the code bytes are coded with, however many rows they serve.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed.as_opt::<PivcoFsst>().map_or(0, |fsst| {
            let symbols = fsst.data().symbols().len() * 9;
            let tree = fsst
                .codes_bytes()
                .as_opt::<PivcoBytes>()
                .map_or(0, |b| b.data().tree_bytes().len());
            (symbols + tree) as u64
        })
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

    /// Children: code offsets=0, uncompressed lengths=1. The code bytes are coded here, and the
    /// input's validity is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let parts = PivcoFsst::split(data.array(), exec_ctx)?;
        let codes_bytes = PivcoBytes::encode_with_options(
            parts.codes_bytes.as_view(),
            ByteOptions::pha(),
            exec_ctx,
        )?
        .into_array();
        let codes_offsets = parts
            .codes_offsets
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let uncompressed_lengths = parts
            .uncompressed_lengths
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let dtype = parts.dtype;
        let symbol_table = parts.data;
        Ok(Encoded::new(
            vec![
                Child::new(self, 0, codes_offsets.into_array()),
                Child::new(self, 1, uncompressed_lengths.into_array()),
            ],
            vec![Child::new(self, 0, codes_bytes)],
            move |children, _exec_ctx| {
                let [codes_offsets, uncompressed_lengths] = children.compressed()?;
                let [codes_bytes] = children.kept()?;
                Ok(PivcoFsst::try_new(
                    dtype,
                    symbol_table,
                    codes_bytes,
                    codes_offsets,
                    uncompressed_lengths,
                    children.validity()?,
                )?
                .into_array())
            },
        )
        .with_validity(parts.validity))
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
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_error::VortexResult;
    use vortex_pivco_bytes::PivcoFsst;
    use vortex_session::VortexSession;

    use super::PivcoFsstScheme;
    use crate::CascadingCompressor;
    use crate::schemes::integer::BitPackingScheme;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::string::FSSTScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_fsst::initialize(&session);
        vortex_pivco_bytes::initialize(&session);
        session
    });

    static BITPACKING: BitPackingScheme = BitPackingScheme::v1();

    const WORDS: [&str; 12] = [
        "the ",
        "quick ",
        "brown ",
        "fox ",
        "jumps ",
        "over ",
        "lazy ",
        "dog ",
        "carefully ",
        "final ",
        "deposits ",
        "requests ",
    ];

    fn sentences(len: usize, nullable: bool) -> VarBinArray {
        let mut rng = StdRng::seed_from_u64(9);
        let rows = (0..len).map(|i| {
            let words = rng.random_range(2..10usize);
            let row: String = (0..words)
                .map(|_| WORDS[rng.random_range(0..WORDS.len() * WORDS.len()).isqrt()])
                .collect();
            (!nullable || i % 13 != 2).then_some(row)
        });
        VarBinArray::from_iter(rows, DType::Utf8(nullable.into()))
    }

    #[test]
    fn beats_fsst_on_skewed_text() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for nullable in [false, true] {
            let input = sentences(20_000, nullable).into_array();
            let fsst = CascadingCompressor::new(vec![&FSSTScheme, &FOR_V1, &BITPACKING])
                .compress(&input, &mut ctx)?;
            let compressed = CascadingCompressor::new(vec![&PivcoFsstScheme, &FOR_V1, &BITPACKING])
                .compress(&input, &mut ctx)?;
            assert!(
                compressed.is::<PivcoFsst>(),
                "expected vortex.pivco_fsst, got {}",
                compressed.display_tree()
            );
            assert!(compressed.nbytes() < fsst.nbytes());
            assert_arrays_eq!(compressed, input, &mut ctx);
        }
        Ok(())
    }
}
