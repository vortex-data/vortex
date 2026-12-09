// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zstd compression of `Utf8` and `Binary` bytes via [`VarBinAdaptor`].

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::VarBinAdaptor;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::arrays::varbin_adaptor::varbin_adaptor_id;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_error::VortexResult;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Target uncompressed byte count per Zstd frame (`1 MiB`).
const ZSTD_BYTES_PER_FRAME: usize = 1 << 20;

/// Zstd compression of concatenated `Utf8`/`Binary` bytes inside [`VarBinAdaptor`]
/// (`VarBinAdaptor(bytes: Zstd<u8>, offsets, validity)`).
///
/// Unlike [`super::ZstdScheme`], raw value bytes are compressed without interleaved `u32` length
/// prefixes, while row offsets cascade through the integer compressor so slicing and `ByteLength`
/// avoid scanning frames.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ZstdVarBinScheme;

impl Scheme for ZstdVarBinScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.zstd_varbin"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8() || canonical.dtype().is_binary()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![varbin_adaptor_id(), vortex_zstd::Zstd.id()]
    }

    /// Children: offsets=0.
    fn num_children(&self) -> usize {
        1
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let input = data.array().clone().execute::<VarBinViewArray>(exec_ctx)?;
        let dtype = input.dtype().clone();
        let (bytes, offsets, validity) = VarBinAdaptor::flatten_varbin_view(&input, exec_ctx)?;
        let offsets = offsets.narrow(exec_ctx)?;
        let zstd_bytes =
            vortex_zstd::Zstd::from_primitive(&bytes, 3, ZSTD_BYTES_PER_FRAME, exec_ctx)?
                .into_array();
        Ok(Encoded::new(
            vec![Child::new(self, 0, offsets.into_array())],
            Vec::new(),
            move |children, _exec_ctx| {
                let [offsets] = children.compressed()?;
                Ok(
                    VarBinAdaptor::try_new(dtype, zstd_bytes, offsets, children.validity()?)?
                        .into_array(),
                )
            },
        )
        .with_validity(validity))
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinAdaptor;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::varbin_adaptor::VarBinAdaptorArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::ZstdVarBinScheme;
    use crate::CascadingCompressor;

    #[test]
    fn roundtrip_utf8_via_zstd_varbin_adaptor() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_fastlanes::initialize(&session);
        vortex_zstd::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let input =
            VarBinViewArray::from_iter_nullable_str((0..2_048).map(|i| {
                (i % 11 != 0).then(|| format!("https://example.com/item/{}/detail", i % 64))
            }));
        let compressor = CascadingCompressor::new(vec![&ZstdVarBinScheme]);
        let compressed = compressor.compress(input.as_ref(), &mut ctx)?;
        let adaptor = compressed
            .as_opt::<VarBinAdaptor>()
            .expect("expected VarBinAdaptor");
        assert!(adaptor.bytes().as_opt::<vortex_zstd::Zstd>().is_some());
        assert_arrays_eq!(compressed, input.into_array(), &mut ctx);
        Ok(())
    }
}
