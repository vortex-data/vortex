// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FSST (Fast Static Symbol Table) string compression.

use std::fmt;
use std::sync::Arc;

use parking_lot::RwLock;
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

/// FSST (Fast Static Symbol Table) compression.
///
/// One of the two string-fragmentation schemes in the default
/// [`crate::CompressionSession`] (alongside `OnPairScheme`); the sample-based selector
/// keeps whichever is smaller per column. FSST compresses faster, OnPair
/// usually wins on ratio.
///
/// Use [`FSSTScheme::with_compressor`] to seed a pre-trained symbol table up front. Each forked
/// column/cascade node starts with its own mutable table slot and preserves any configured seed.
pub struct FSSTScheme {
    /// Optional caller-provided seed table used before a fresh table is learned.
    initial: Option<Arc<FsstCompressor>>,
    /// Learned symbol table committed by winning encodes at this cascade node.
    trained: Arc<RwLock<Option<Arc<FsstCompressor>>>>,
}

impl fmt::Debug for FSSTScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FSSTScheme")
            .field("has_initial", &self.initial.is_some())
            .field("has_trained", &self.trained.read().is_some())
            .finish()
    }
}

impl Default for FSSTScheme {
    fn default() -> Self {
        Self::new()
    }
}

impl FSSTScheme {
    /// Creates an FSST scheme with no pre-trained symbol table.
    pub fn new() -> Self {
        Self {
            initial: None,
            trained: Arc::new(RwLock::new(None)),
        }
    }

    /// Creates an FSST scheme seeded with a pre-trained symbol table from
    /// [`fsst_train_compressor`].
    pub fn with_compressor(compressor: FsstCompressor) -> Self {
        Self::with_shared_compressor(Arc::new(compressor))
    }

    /// Like [`Self::with_compressor`], sharing an existing [`Arc`] without re-boxing it.
    pub fn with_shared_compressor(compressor: Arc<FsstCompressor>) -> Self {
        Self {
            initial: Some(compressor),
            trained: Arc::new(RwLock::new(None)),
        }
    }
}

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

    fn fork(&self) -> Option<Arc<dyn Scheme>> {
        Some(Arc::new(Self {
            initial: self.initial.clone(),
            trained: Arc::new(RwLock::new(None)),
        }))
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

    /// Children: uncompressed lengths=0, codes offsets=1. The codes store the input's validity,
    /// which is registered.
    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let array = data.array();
        let existing_trained = self.trained.read().clone();

        // Reuse the trained table on replay. On fresh selection (chunk 0, sampling, or one-shot)
        // before any table has been learned, use the caller-configured initial seed if present.
        // During a fresh drift challenge (`!is_replay && existing_trained.is_some()`), train a
        // fresh table and only publish it if this encoding wins.
        let (fsst, commit_table) = if compress_ctx.is_replay() {
            if let Some(table) = existing_trained.or_else(|| self.initial.clone()) {
                (fsst_compress(array, &table, exec_ctx)?, None)
            } else {
                let trained = Arc::new(fsst_train_compressor(array, exec_ctx)?);
                let fsst = fsst_compress(array, &trained, exec_ctx)?;
                (fsst, Some(trained))
            }
        } else if existing_trained.is_none()
            && let Some(initial) = &self.initial
        {
            (
                fsst_compress(array, initial, exec_ctx)?,
                Some(Arc::clone(initial)),
            )
        } else {
            let trained = Arc::new(fsst_train_compressor(array, exec_ctx)?);
            let fsst = fsst_compress(array, &trained, exec_ctx)?;
            (fsst, Some(trained))
        };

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
        let mut encoded = Encoded::new(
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
        if !compress_ctx.is_trial()
            && let Some(table) = commit_table
        {
            let slot = Arc::clone(&self.trained);
            encoded = encoded.on_win(move || {
                *slot.write() = Some(Arc::clone(&table));
            });
        }
        Ok(encoded)
    }
}
