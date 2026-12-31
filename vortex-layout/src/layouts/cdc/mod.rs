// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Content-defined chunking (CDC) for the Vortex write path.
//!
//! **Unstable / experimental**: this module is a prototype and its API, defaults, and produced
//! chunk boundaries may change between releases.
//!
//! # Why content-defined chunk boundaries?
//!
//! Storage systems such as the Hugging Face Hub's Xet backend deduplicate files at the level of
//! ~64 KiB *byte* chunks whose boundaries are chosen by a rolling hash over the file's bytes
//! (GearHash, see [Xet chunking spec]). Byte-level CDC is robust to data being shifted around a
//! file, but it cannot see through re-encoded data: it only deduplicates ranges that are
//! byte-identical between two files.
//!
//! Compressing each chunk of a column independently lets unchanged chunks produce reusable bytes.
//! The default write strategy, however, cuts columns into fixed row-count blocks
//! (multiples of 8192 rows). Inserting or deleting a single row therefore shifts the contents of
//! every downstream block by one row, every block after the edit re-encodes differently, and
//! byte-level deduplication recovers only the data that precedes it.
//!
//! [`CdcRepartitionStrategy`] replaces fixed row-count repartitioning with boundaries chosen by
//! a rolling hash over the *logical values* of the column, the same trick Parquet's
//! `use_content_defined_chunking` writer option applies to data pages. After an insert, delete,
//! or localized edit, the boundary positions re-synchronize with the surrounding content within
//! roughly one chunk on typical data, so Xet can reuse encoded segments beyond the edit.
//!
//! # How boundaries are chosen
//!
//! Each incoming chunk is canonicalized and reduced to one digest per row, along with how many
//! bytes that row's content would occupy serialized. The eight bytes of each row's digest update
//! a 64-bit GEAR rolling hash `h = (h << 1) + table[byte]`, whose value depends only on the last
//! eight rows fed. The table is [`gearhash::DEFAULT_TABLE`], which the [Xet chunking spec]
//! references normatively; a test pins its contents, since cut positions (and therefore the
//! written bytes) are a function of it. A chunk ends after a row whose update leaves the top
//! [`boundary_mask_bits`](ContentDefinedChunkingOptions::boundary_mask_bits) bits of `h` zero,
//! once the chunk spans at least
//! [`min_chunk_bytes`](ContentDefinedChunkingOptions::min_chunk_bytes) of serialized values, or
//! after the first row that takes it to
//! [`max_chunk_bytes`](ContentDefinedChunkingOptions::max_chunk_bytes).
//!
//! Chunk size budgets use serialized value widths. Each row costs at least one byte so even
//! zero-width types reach the maximum.
//!
//! [Xet chunking spec]: https://huggingface.co/docs/xet/chunking

mod digest;

use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::pin_mut;
use gearhash::Hasher;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_panic;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use self::digest::RowDigest;
use self::digest::row_digests;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::layouts::repartition::exact_size;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Options controlling content-defined chunk boundary selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentDefinedChunkingOptions {
    /// The minimum serialized size of a chunk in bytes. Boundary candidates closer than this to
    /// the previous boundary are ignored.
    pub min_chunk_bytes: u64,
    /// The maximum serialized size of a chunk in bytes. A boundary is forced at the first row
    /// end at or beyond this size (so a chunk may overshoot by at most one row).
    pub max_chunk_bytes: u64,
    /// The number of leading bits of the rolling hash that must all be zero after a row for a
    /// chunk to end there, so candidates appear roughly every `2^boundary_mask_bits` rows; the
    /// byte budgets above limit which candidates are accepted.
    pub boundary_mask_bits: u32,
}

impl Default for ContentDefinedChunkingOptions {
    fn default() -> Self {
        // In the same range as the defaults of Parquet's content-defined chunking writer option
        // (min 256 KiB / max 1 MiB, applied to uncompressed values). The smaller minimum lets
        // boundaries re-synchronize faster after an edit shifts rows.
        Self {
            min_chunk_bytes: 128 * 1024,
            max_chunk_bytes: 1024 * 1024,
            boundary_mask_bits: 15,
        }
    }
}

impl ContentDefinedChunkingOptions {
    /// Validate that the chunking options are self-consistent.
    ///
    /// # Errors
    ///
    /// Returns an error if `min_chunk_bytes >= max_chunk_bytes` or if `boundary_mask_bits` is
    /// outside `1..=63`.
    pub fn validate(&self) -> VortexResult<()> {
        vortex_ensure!(
            self.min_chunk_bytes < self.max_chunk_bytes,
            "min_chunk_bytes ({}) must be smaller than max_chunk_bytes ({})",
            self.min_chunk_bytes,
            self.max_chunk_bytes
        );
        vortex_ensure!(
            (1..=63).contains(&self.boundary_mask_bits),
            "boundary_mask_bits must be in 1..=63, got {}",
            self.boundary_mask_bits
        );
        Ok(())
    }

    fn boundary_mask(&self) -> u64 {
        u64::MAX << (64 - self.boundary_mask_bits)
    }
}

/// Repartition a stream of arrays into blocks whose boundaries are content-defined.
///
/// **Unstable / experimental**: see the [module docs](self) for the motivation and algorithm.
///
/// Once the rolling hash and size limits select a common boundary after an edit, subsequent
/// unchanged rows produce the same cuts.
#[derive(Clone)]
pub struct CdcRepartitionStrategy {
    child: Arc<dyn LayoutStrategy>,
    options: ContentDefinedChunkingOptions,
}

impl CdcRepartitionStrategy {
    /// Create a new CDC repartitioning strategy wrapping `child`.
    ///
    /// # Panics
    ///
    /// If the options are inconsistent (`min_chunk_bytes >= max_chunk_bytes`, or
    /// `boundary_mask_bits` outside `1..=63`).
    pub fn new<S: LayoutStrategy>(child: S, options: ContentDefinedChunkingOptions) -> Self {
        options.validate().unwrap_or_else(|err| vortex_panic!(err));
        Self {
            child: Arc::new(child),
            options,
        }
    }
}

#[async_trait]
impl LayoutStrategy for CdcRepartitionStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let dtype_clone = dtype.clone();
        let options = self.options;
        let cdc_session = session.clone();
        let ctx = ctx.with_child_scope();
        let backpressure = ctx.backpressure().clone();

        let repartitioned_stream = try_stream! {
            let stream = stream.peekable();
            pin_mut!(stream);

            let mut exec_ctx = cdc_session.create_execution_ctx();
            let mut cutter = RollingCutter::new(&options);
            // Canonical slices accumulated since the previous emitted boundary.
            let mut pending: Vec<ArrayRef> = Vec::new();
            let mut pending_defined = Vec::new();
            let mut reservations = Vec::new();

            while let Some(chunk) = stream.as_mut().next().await {
                let (sequence_id, chunk, defined) = chunk?.into_parts();
                let mut sequence_pointer = sequence_id.descend();

                let canonical = chunk.execute::<Canonical>(&mut exec_ctx)?;
                let cuts = cutter.process_rows(&row_digests(&canonical, &mut exec_ctx)?);
                let canonical = canonical.into_array();

                let mut start = 0;
                for cut in cuts {
                    pending.push(canonical.slice(start..cut)?);
                    pending_defined.push(defined.slice(start..cut));
                    start = cut;
                    let block = take_block(&mut pending, &dtype_clone, &mut exec_ctx)?;
                    let block_defined = Definedness::concat(pending_defined.iter())?;
                    pending_defined.clear();
                    yield SequentialChunk::try_new(sequence_pointer.advance(), block, block_defined)?;
                    drop(std::mem::take(&mut reservations));
                }
                if start < canonical.len() {
                    let tail = canonical.slice(start..canonical.len())?;
                    // Keep retained tails in the file size estimate while awaiting more input.
                    let size = exact_size(&tail, &mut exec_ctx)?;
                    reservations.push(backpressure.reserve_pending(size));
                    pending_defined.push(defined.slice(start..canonical.len()));
                    pending.push(tail);
                }

                if stream.as_mut().peek().await.is_none() && !pending.is_empty() {
                    let block = take_block(&mut pending, &dtype_clone, &mut exec_ctx)?;
                    let block_defined = Definedness::concat(pending_defined.iter())?;
                    pending_defined.clear();
                    yield SequentialChunk::try_new(sequence_pointer.advance(), block, block_defined)?;
                    drop(std::mem::take(&mut reservations));
                }
            }
        };

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, repartitioned_stream).sendable(),
                eof,
                session,
            )
            .await
    }
}

/// Concatenate the slices accumulated since the previous boundary into one canonical block.
fn take_block(
    pending: &mut Vec<ArrayRef>,
    dtype: &DType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if matches!(dtype, DType::Binary(_) | DType::Utf8(_)) {
        // Views can point outside a cut or into several source batches. Pack the values in
        // row order so the compressor sees the same bytes for the same block in either case.
        let len = pending.iter().map(|part| part.len()).sum();
        let mut builder =
            VarBinViewBuilder::with_capacity_in(dtype.clone(), len, ctx.allocator().clone());
        for part in pending.drain(..) {
            let array = part.execute::<VarBinViewArray>(ctx)?;
            let views = array.resolved_views();
            match array.validity()?.execute_mask(array.len(), ctx)? {
                Mask::AllTrue(_) => {
                    for row in 0..array.len() {
                        builder.append_value(views.bytes(row));
                    }
                }
                Mask::AllFalse(len) => builder.append_nulls(len),
                Mask::Values(mask) => {
                    for (row, valid) in mask.bit_buffer().iter().enumerate() {
                        if valid {
                            builder.append_value(views.bytes(row));
                        } else {
                            builder.append_null();
                        }
                    }
                }
            }
        }
        return Ok(builder.finish_into_varbinview().into_array());
    }
    Ok(ChunkedArray::try_new(pending.drain(..), dtype.clone())?
        .into_array()
        .execute::<Canonical>(ctx)?
        .into_array())
}

/// Rolling GEAR hash state that survives across incoming chunks of a column stream.
struct RollingCutter {
    hasher: Hasher<'static>,
    serialized_bytes: u64,
    min_chunk_bytes: u64,
    max_chunk_bytes: u64,
    boundary_mask: u64,
}

impl RollingCutter {
    fn new(options: &ContentDefinedChunkingOptions) -> Self {
        Self {
            hasher: Hasher::default(),
            serialized_bytes: 0,
            min_chunk_bytes: options.min_chunk_bytes,
            max_chunk_bytes: options.max_chunk_bytes,
            boundary_mask: options.boundary_mask(),
        }
    }

    /// Feed a chunk's rows and return the ascending row ends (exclusive) after which a chunk
    /// boundary is placed.
    fn process_rows(&mut self, rows: &[RowDigest]) -> Vec<usize> {
        let mut cuts = Vec::new();
        for (row, digest) in rows.iter().enumerate() {
            self.hasher.update(&digest.hash.to_le_bytes());
            self.serialized_bytes = self.serialized_bytes.saturating_add(digest.width.max(1));
            if self.serialized_bytes >= self.max_chunk_bytes
                || (self.serialized_bytes >= self.min_chunk_bytes
                    && self.hasher.is_match(self.boundary_mask))
            {
                self.hasher.set_hash(0);
                self.serialized_bytes = 0;
                cuts.push(row + 1);
            }
        }
        cuts
    }
}

#[cfg(test)]
mod cutter_tests {
    use gearhash::DEFAULT_TABLE;
    use vortex_array::arrays::PrimitiveArray;

    use super::*;
    use crate::test::SESSION;

    #[test]
    fn cuts_survive_batch_boundaries_and_keep_the_partial_tail() -> VortexResult<()> {
        let options = ContentDefinedChunkingOptions {
            min_chunk_bytes: 1024,
            max_chunk_bytes: 8192,
            boundary_mask_bits: 7,
        };
        let array = Canonical::Primitive(PrimitiveArray::from_iter(0..1024_u64));
        let rows = row_digests(&array, &mut SESSION.create_execution_ctx())?;
        for size in [1, 113, 598, 1024] {
            let mut cutter = RollingCutter::new(&options);
            let mut cuts = Vec::new();
            for (i, batch) in rows.chunks(size).enumerate() {
                cuts.extend(
                    cutter
                        .process_rows(batch)
                        .into_iter()
                        .map(|end| i * size + end),
                );
            }
            assert_eq!(cuts, [598, 905]);
            assert_eq!(cutter.serialized_bytes, (1024 - 905) * 8);
        }
        Ok(())
    }

    #[test]
    fn writer_preserves_values_and_definedness_across_batches() -> VortexResult<()> {
        use futures::stream;
        use vortex_array::ArrayContext;
        use vortex_array::assert_arrays_eq;
        use vortex_io::runtime::single::block_on;
        use vortex_io::session::RuntimeSessionExt;

        use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
        use crate::layouts::flat::writer::FlatLayoutStrategy;
        use crate::segments::TestSegments;
        use crate::sequence::SequenceId;
        use crate::test::new_session;

        struct CheckBlocks(ArrayRef, Definedness);
        #[async_trait]
        impl LayoutStrategy for CheckBlocks {
            async fn write_stream(
                &self,
                ctx: LayoutWriterContext,
                sink: SegmentSinkRef,
                mut input: SendableSequentialStream,
                eof: SequencePointer,
                session: &VortexSession,
            ) -> VortexResult<LayoutRef> {
                let mut blocks = Vec::new();
                for range in [0..4, 4..8, 8..10] {
                    let block = input.next().await.expect("missing block")?;
                    assert_eq!(block.definedness(), &self.1.slice(range.clone()));
                    assert_arrays_eq!(
                        block.array().clone(),
                        self.0.slice(range)?,
                        &mut session.create_execution_ctx()
                    );
                    blocks.push(Ok(block));
                }
                assert!(input.next().await.is_none());
                let checked =
                    SequentialStreamAdapter::new(self.0.dtype().clone(), stream::iter(blocks));
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())
                    .write_stream(ctx, sink, checked.sendable(), eof, session)
                    .await
            }
        }
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let (mut ptr, eof) = SequenceId::root().split();
            let values = PrimitiveArray::from_iter(0..10i64).into_array();
            let masks = Definedness::try_new(
                Mask::from_iter((0..10).map(|i| i % 3 != 0)),
                Mask::from_iter((0..10).map(|i| i % 2 == 0)),
            )?;
            let batches = [0..3, 3..6, 6..10].map(|r| {
                SequentialChunk::try_new(ptr.advance(), values.slice(r.clone())?, masks.slice(r))
            });
            let stream =
                SequentialStreamAdapter::new(values.dtype().clone(), stream::iter(batches));
            let options = ContentDefinedChunkingOptions {
                min_chunk_bytes: 31,
                max_chunk_bytes: 32,
                boundary_mask_bits: 7,
            };
            CdcRepartitionStrategy::new(CheckBlocks(values, masks), options)
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::new(TestSegments::default()),
                    stream.sendable(),
                    eof,
                    &session,
                )
                .await?;
            Ok(())
        })
    }

    #[test]
    fn gearhash_default_table_is_the_xet_normative_table() {
        // Cut positions in the write path and the measured Xet chunk boundaries are both functions
        // of this table: an upstream change to it would silently stop new files deduplicating
        // against previously written ones, so pin the table's contents.
        assert_eq!(DEFAULT_TABLE[0], 0xb088_d3a9_e840_f559);
        assert_eq!(DEFAULT_TABLE[255], 0x63c7_a906_c1dd_187b);
        let fnv1a = DEFAULT_TABLE
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        assert_eq!(fnv1a, 0xa4c0_4d9d_bc7e_8bbd);
    }
}

#[cfg(test)]
mod tests;
