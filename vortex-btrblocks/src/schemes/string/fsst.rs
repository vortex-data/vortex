// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FSST (Fast Static Symbol Table) string compression.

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
use vortex_error::VortexResult;
use vortex_fsst::FSST;
use vortex_fsst::FSSTArrayExt;
use vortex_fsst::FSSTArraySlotsExt;
use vortex_fsst::FsstCompressor;
use vortex_fsst::fsst_compress;
use vortex_fsst::fsst_train_compressor;

use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeState;

/// FSST (Fast Static Symbol Table) compression.
///
/// One of the two string-fragmentation schemes in the default
/// [`crate::CompressionSession`] (alongside `OnPairScheme`); the sample-based selector
/// keeps whichever is smaller per column. FSST compresses faster, OnPair
/// usually wins on ratio.
///
/// The symbol table is trained once and reused on later chunks of a column.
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
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn train(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<SchemeState>> {
        let table = fsst_train_compressor(data.array(), exec_ctx)?;
        Ok(Some(SchemeState::new(table)))
    }

    /// Children: uncompressed lengths=0, codes offsets=1. The codes store the input's validity,
    /// which is registered.
    ///
    /// Any table can encode any string: FSST escapes the bytes that have no symbol.
    fn encode_with(
        &self,
        data: &ArrayAndStats,
        state: &SchemeState,
        _compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Encoded>> {
        let table = state.get::<FsstCompressor>()?;
        let fsst = fsst_compress(data.array(), table, exec_ctx)?;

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
        let encoded = Encoded::new(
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
        .with_validity(codes.validity()?);
        Ok(Some(encoded))
    }
}
