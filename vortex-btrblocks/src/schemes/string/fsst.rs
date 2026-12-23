// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FSST (Fast Static Symbol Table) string compression.

use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBin;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::varbin::VarBinArraySlotsExt;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_fsst::FSST;
use vortex_fsst::FSSTArrayExt;
use vortex_fsst::FSSTArraySlotsExt;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Minimum uncompressed array size in bytes before FSST is considered during scheme selection.
///
/// Below 2 KiB, a full FSST symbol table (up to 255 entries, 2,295 bytes) and its child arrays
/// leave little room to shrink the array, while `fsst-rs` allocates several MiB of scratch tables
/// per `Compressor::train` call. Direct [`Scheme::encode`] calls remain unrestricted.
const MIN_UNCOMPRESSED_BYTES: usize = 2048;

/// FSST (Fast Static Symbol Table) compression.
///
/// One of the two string-fragmentation schemes in the default
/// [`crate::CompressionSession`] (alongside `OnPairScheme`); the sample-based selector
/// keeps whichever is smaller per column. FSST compresses faster, OnPair
/// usually wins on ratio.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FSSTScheme;

impl Scheme for FSSTScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.fsst"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8() || canonical.dtype().is_binary()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![FSST.id(), VarBin.id()]
    }

    /// Children: lengths=0, code_offsets=1.
    fn num_children(&self) -> usize {
        2
    }

    /// The symbol table: at most 255 symbols, however many rows it serves.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed.as_opt::<FSST>().map_or(0, |fsst| {
            (size_of_val(fsst.symbols()) + size_of_val(fsst.symbol_lengths())) as u64
        })
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // `CascadingCompressor` caches `UncompressedSizeInBytes` before selection, so this is
        // normally a stat lookup and ignores unreferenced bytes in sliced `VarBinView` buffers.
        let Ok(before) = uncompressed_size_in_bytes(data.array(), exec_ctx) else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };
        if before < MIN_UNCOMPRESSED_BYTES {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    /// Children: uncompressed lengths=0, codes offsets=1. The codes store the input's validity,
    /// which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let array = data.array();
        let compressor_fsst = fsst_train_compressor(array, exec_ctx)?;
        let fsst = fsst_compress(array, &compressor_fsst, exec_ctx)?;

        let uncompressed_lengths = fsst
            .uncompressed_lengths()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;
        let codes = fsst.codes();
        let codes_offsets = codes
            .offsets()
            .clone()
            .execute::<PrimitiveArray>(exec_ctx)?
            .narrow(exec_ctx)?;

        // Share the trained symbol table; only the codes and lengths change here.
        let symbol_table = fsst.symbol_table();
        let dtype = fsst.dtype().clone();
        let codes_bytes = codes.bytes().clone();
        let codes_dtype = codes.dtype().clone();
        Ok(Encoded::new(
            vec![
                Child::new(self, 0, uncompressed_lengths.into_array()),
                Child::new(self, 1, codes_offsets.into_array()),
            ],
            Vec::new(),
            move |children, exec_ctx| {
                let [uncompressed_lengths, codes_offsets] = children.compressed()?;
                let codes = VarBinArray::try_new(
                    codes_offsets,
                    codes_bytes,
                    codes_dtype,
                    children.validity()?,
                    exec_ctx,
                )?;
                Ok(FSST::try_new_with_symbol_table(
                    dtype,
                    symbol_table,
                    codes,
                    uncompressed_lengths,
                    exec_ctx,
                )?
                .into_array())
            },
        )
        .with_validity(codes.validity()?))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::OnceLock;

    use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
    use vortex_array::ArrayId;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinView;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_compressor::CascadingCompressor;
    use vortex_compressor::scheme::CompressionEstimate;
    use vortex_compressor::scheme::DeferredEstimate;
    use vortex_compressor::scheme::EstimateVerdict;
    use vortex_error::VortexResult;
    use vortex_fsst::FSST;
    use vortex_session::VortexSession;

    use super::FSSTScheme;
    use super::MIN_UNCOMPRESSED_BYTES;
    use crate::ArrayAndStats;
    use crate::CompressorContext;
    use crate::GenerateStatsOptions;
    use crate::Scheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_aggregates::initialize(&session);
        vortex_fsst::initialize(&session);
        session
    });

    fn root_compress_ctx(exec_ctx: &mut ExecutionCtx) -> VortexResult<CompressorContext> {
        static CTX: OnceLock<CompressorContext> = OnceLock::new();
        #[derive(Debug)]
        struct CaptureCtx;
        impl Scheme for CaptureCtx {
            fn scheme_name(&self) -> &'static str {
                "vortex.test.capture_ctx"
            }
            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_utf8()
            }
            fn produced_encodings(&self) -> Vec<ArrayId> {
                Vec::new()
            }
            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                drop(CTX.set(compress_ctx));
                CompressionEstimate::Verdict(EstimateVerdict::Skip)
            }
        }
        let array = VarBinViewArray::from_iter_str(["a", "b"]).into_array();
        drop(CascadingCompressor::new(vec![&CaptureCtx]).compress(&array, exec_ctx)?);
        Ok(CTX.get().expect("compressor calls scheme").clone())
    }

    #[test]
    fn skips_below_min_uncompressed_bytes_and_engages_at_threshold() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compress_ctx = root_compress_ctx(&mut ctx)?;
        let below =
            VarBinViewArray::from_iter_str(["a".repeat(1007), "b".repeat(1008)]).into_array();
        assert_eq!(
            uncompressed_size_in_bytes(&below, &mut ctx)?,
            MIN_UNCOMPRESSED_BYTES - 1
        );
        let below_data = ArrayAndStats::new(below, GenerateStatsOptions::default());
        assert!(matches!(
            FSSTScheme.expected_compression_ratio(&below_data, compress_ctx.clone(), &mut ctx),
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        ));

        let at_threshold =
            VarBinViewArray::from_iter_str(["a".repeat(1008), "b".repeat(1008)]).into_array();
        assert_eq!(
            uncompressed_size_in_bytes(&at_threshold, &mut ctx)?,
            MIN_UNCOMPRESSED_BYTES
        );
        let at_data = ArrayAndStats::new(at_threshold, GenerateStatsOptions::default());
        assert!(matches!(
            FSSTScheme.expected_compression_ratio(&at_data, compress_ctx.clone(), &mut ctx),
            CompressionEstimate::Deferred(DeferredEstimate::Sample)
        ));

        let sliced = VarBinViewArray::from_iter_str(
            (0..256).map(|i| format!("https://example.com/path/segment/{i:04}")),
        )
        .into_array()
        .slice(0..2)?
        .execute::<VarBinViewArray>(&mut ctx)?
        .into_array();
        assert!(sliced.nbytes() >= MIN_UNCOMPRESSED_BYTES as u64);
        assert!(uncompressed_size_in_bytes(&sliced, &mut ctx)? < MIN_UNCOMPRESSED_BYTES);
        let sliced_data = ArrayAndStats::new(sliced, GenerateStatsOptions::default());
        assert!(matches!(
            FSSTScheme.expected_compression_ratio(&sliced_data, compress_ctx, &mut ctx),
            CompressionEstimate::Verdict(EstimateVerdict::Skip)
        ));
        Ok(())
    }

    #[test]
    fn compressor_skips_tiny_and_engages_above_threshold() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let compress_ctx = root_compress_ctx(&mut ctx)?;
        let compressor = CascadingCompressor::new(vec![&FSSTScheme]);

        let tiny = VarBinViewArray::from_iter_str([
            "https://example.com/api/v1/resource/0000/items/payload",
            "https://example.com/api/v1/resource/0001/items/payload",
        ])
        .into_array();
        assert!(compressor.compress(&tiny, &mut ctx)?.is::<VarBinView>());

        let tiny_data = ArrayAndStats::new(tiny, GenerateStatsOptions::default());
        drop(FSSTScheme.encode(&tiny_data, &compress_ctx, &mut ctx)?);

        let large = VarBinViewArray::from_iter_str(
            (0..64).map(|i| format!("https://example.com/api/v1/resource/{i:04}/items/payload")),
        )
        .into_array();
        let compressed = compressor.compress(&large, &mut ctx)?;
        assert!(compressed.is::<FSST>(), "got {}", compressed.encoding_id());
        assert_arrays_eq!(compressed, large, &mut ctx);
        Ok(())
    }
}
