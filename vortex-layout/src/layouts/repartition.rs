// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::pin_mut;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::ChunkedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

#[derive(Clone)]
pub struct RepartitionWriterOptions {
    /// The minimum uncompressed size in bytes for a block.
    pub block_size_minimum: u64,
    /// The number of rows in each row block. Each block is a run of whole row blocks, or a piece
    /// of one row block.
    pub block_len_multiple: usize,
    /// Optional target uncompressed size in bytes for a block.
    ///
    /// A row block that holds at least twice the target is split into contiguous pieces of about
    /// the target. Each piece holds less than twice the target unless it is a single row, and no
    /// piece crosses the boundary of its row block, so zones of `block_len_multiple` rows still
    /// start and end on block boundaries. Row blocks of a dtype whose size cannot be measured,
    /// such as variant, are never split.
    pub block_size_target: Option<u64>,
    pub canonicalize: bool,
}

/// Repartition a stream of arrays into blocks.
///
/// The stream is divided into row blocks of `block_len_multiple` rows. Each emitted block is a run
/// of whole row blocks that holds at least `block_size_minimum` bytes, or one piece of a row block
/// that [`block_size_target`](RepartitionWriterOptions::block_size_target) splits. The last block,
/// and a run of whole row blocks just before a split one, can hold fewer bytes.
///
/// The strategy reserves the blocks that it holds as uncompressed bytes, because a repartition
/// comes before compression in the default strategy. It counts them in a new child of its
/// [backpressure](LayoutWriterContext::backpressure) scope, which it also gives to its child strategy. So
/// the blocks that it holds use the compression ratio that the strategies below it measure. It
/// releases the reservation of an emitted block after the child takes the block.
#[derive(Clone)]
pub struct RepartitionStrategy {
    child: Arc<dyn LayoutStrategy>,
    options: RepartitionWriterOptions,
}

impl RepartitionStrategy {
    pub fn new<S: LayoutStrategy>(child: S, options: RepartitionWriterOptions) -> Self {
        Self {
            child: Arc::new(child),
            options,
        }
    }
}

#[async_trait]
impl LayoutStrategy for RepartitionStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        // TODO(os): spawn stream below like:
        // canon_stream = stream.map(async {to_canonical}).map(spawn).buffered(parallelism)
        let dtype = stream.dtype().clone();
        let stream = if self.options.canonicalize {
            let canonicalize_session = session.clone();
            SequentialStreamAdapter::new(
                dtype.clone(),
                stream.map(move |chunk| {
                    let (sequence_id, chunk) = chunk?;
                    let mut ctx = canonicalize_session.create_execution_ctx();
                    let canonical = chunk.execute::<Canonical>(&mut ctx)?.into_array();
                    VortexResult::Ok((sequence_id, canonical))
                }),
            )
            .sendable()
        } else {
            stream
        };

        let dtype_clone = dtype.clone();
        let block_len = self.options.block_len_multiple;
        let block_size_minimum = self.options.block_size_minimum;
        // Row blocks are split by their measured bytes, which variant arrays cannot report.
        let split_target = self
            .options
            .block_size_target
            .filter(|_| UncompressedSizeInBytes::supports_dtype(&dtype));
        let repartition_session = session.clone();
        let ctx = ctx.with_child_scope();
        let backpressure = ctx.backpressure().clone();

        let repartitioned_stream = try_stream! {
            let canonical_stream = stream.peekable();
            pin_mut!(canonical_stream);

            let mut ctx = repartition_session.create_execution_ctx();
            let mut chunks = ChunksBuffer::new(block_size_minimum, block_len, backpressure)
                .with_split_target(split_target);
            while let Some(chunk) = canonical_stream.as_mut().next().await {
                let (sequence_id, chunk) = chunk?;
                let mut sequence_pointer = sequence_id.descend();
                let mut offset = 0;
                let mut finished = false;
                loop {
                    if offset < chunk.len() {
                        let end = (offset + block_len).min(chunk.len());
                        chunks.push_back(chunk.slice(offset..end)?, &mut ctx)?;
                        offset = end;
                    } else if !finished && canonical_stream.as_mut().peek().await.is_none() {
                        chunks.finish();
                        finished = true;
                    } else {
                        break;
                    }

                    while let Some((blocks, reservations)) = chunks.next_blocks(&mut ctx)? {
                        for block in blocks {
                            let chunked = ChunkedArray::try_new(block, dtype_clone.clone())?;
                            if !chunked.is_empty() {
                                let canonical = chunked.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                                yield (
                                    sequence_pointer.advance(),
                                    canonical,
                                )
                            }
                        }

                        // The stream resumes when the child asks for the next block, so the
                        // child counts the emitted blocks before these reservations release them.
                        drop(reservations);
                    }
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

/// The blocks to emit next, each as the chunks to concatenate, with the reservations of their
/// bytes, which the caller drops once it has emitted them all.
type NextBlocks = (Vec<Vec<ArrayRef>>, Vec<BackpressureReservation>);

/// Buffers row blocks until they hold enough bytes to emit.
///
/// Bytes are the exact uncompressed size of each block, not the buffers it holds: a view array
/// read from Arrow points into whole decompressed pages, which `nbytes()` would count in full.
struct ChunksBuffer {
    /// Row blocks of `block_len_multiple` rows, oldest first. Only the last can be partial.
    blocks: VecDeque<RowBlock>,
    /// The number of complete row blocks in `blocks` that are split.
    split_blocks: usize,
    nbytes: u64,
    block_size_minimum: u64,
    block_len_multiple: usize,
    /// When set, a complete row block of at least twice this many bytes is split into pieces.
    split_target: Option<u64>,
    /// Whether the stream has ended, which completes the last row block and lets runs of row
    /// blocks below `block_size_minimum` be emitted.
    finished: bool,
    backpressure: Backpressure,
}

/// A row block, or the start of one.
#[derive(Default)]
struct RowBlock {
    /// Each entry stores the chunk and a reservation of the size snapshot taken at push time.
    /// This avoids accounting mismatches when interior-mutable arrays (e.g. `SharedArray`)
    /// change their reported size after being pushed.
    chunks: Vec<(ArrayRef, BackpressureReservation)>,
    len: usize,
    nbytes: u64,
}

impl RowBlock {
    fn is_split(&self, split_target: Option<u64>) -> bool {
        self.len > 1 && split_target.is_some_and(|target| self.nbytes >= target.saturating_mul(2))
    }
}

impl ChunksBuffer {
    fn new(block_size_minimum: u64, block_len_multiple: usize, backpressure: Backpressure) -> Self {
        Self {
            blocks: VecDeque::new(),
            split_blocks: 0,
            nbytes: 0,
            block_size_minimum,
            block_len_multiple,
            split_target: None,
            finished: false,
            backpressure,
        }
    }

    fn with_split_target(mut self, split_target: Option<u64>) -> Self {
        self.split_target = split_target;
        self
    }

    /// Appends `chunk`, cut where it completes a row block, so that every buffered chunk lies in
    /// one row block.
    fn push_back(&mut self, chunk: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        let mut offset = 0;
        while offset < chunk.len() {
            let filled = self
                .blocks
                .back()
                .map_or(self.block_len_multiple, |block| block.len);
            if filled == self.block_len_multiple {
                self.blocks.push_back(RowBlock::default());
            }
            let room = self.block_len_multiple - filled % self.block_len_multiple;
            let end = chunk.len().min(offset + room);
            let piece = if offset == 0 && end == chunk.len() {
                chunk.clone()
            } else {
                chunk.slice(offset..end)?
            };
            offset = end;

            let nb = exact_size(&piece, ctx)?;
            self.nbytes += nb;
            let reservation = self.backpressure.reserve_pending(nb);
            let block = self.blocks.back_mut().vortex_expect("a row block to fill");
            block.len += piece.len();
            block.nbytes += nb;
            block.chunks.push((piece, reservation));
            if block.len == self.block_len_multiple && block.is_split(self.split_target) {
                self.split_blocks += 1;
            }
        }
        Ok(())
    }

    /// Marks the end of the stream, which completes the last row block with the rows it has.
    fn finish(&mut self) {
        if !self.finished
            && let Some(last) = self.blocks.back()
            && last.len < self.block_len_multiple
            && last.is_split(self.split_target)
        {
            self.split_blocks += 1;
        }
        self.finished = true;
    }

    /// Removes the blocks to emit next, if the buffer holds enough.
    ///
    /// These are the pieces of the first row block when it is split. Otherwise they are one block
    /// of the leading whole row blocks, once the buffer holds `block_size_minimum` bytes, a split
    /// row block follows them, or the stream has ended.
    fn next_blocks(&mut self, ctx: &mut ExecutionCtx) -> VortexResult<Option<NextBlocks>> {
        let complete = match self.blocks.back() {
            None => return Ok(None),
            Some(last) if !self.finished && last.len < self.block_len_multiple => {
                self.blocks.len() - 1
            }
            Some(_) => self.blocks.len(),
        };
        if complete == 0 {
            return Ok(None);
        }

        let run = if self.split_blocks == 0 {
            complete
        } else {
            self.blocks
                .iter()
                .take(complete)
                .position(|block| block.is_split(self.split_target))
                .unwrap_or(complete)
        };

        if run == 0 {
            let block = self.pop_block().vortex_expect("a complete row block");
            self.split_blocks -= 1;
            let target = self
                .split_target
                .vortex_expect("only a split target splits row blocks");
            let (chunks, reservations): (Vec<_>, Vec<_>) = block
                .chunks
                .into_iter()
                .map(|(chunk, reservation)| {
                    let nbytes = reservation.bytes();
                    ((chunk, nbytes), reservation)
                })
                .unzip();
            return Ok(Some((split_row_block(chunks, target, ctx)?, reservations)));
        }

        if run == complete && !self.finished && self.nbytes < self.block_size_minimum {
            return Ok(None);
        }
        let mut chunks = Vec::new();
        let mut reservations = Vec::new();
        for _ in 0..run {
            let block = self.pop_block().vortex_expect("a complete row block");
            for (chunk, reservation) in block.chunks {
                chunks.push(chunk);
                reservations.push(reservation);
            }
        }
        Ok(Some((vec![chunks], reservations)))
    }

    fn pop_block(&mut self) -> Option<RowBlock> {
        let block = self.blocks.pop_front()?;
        self.nbytes -= block.nbytes;
        Some(block)
    }
}

/// Splits the chunks of a row block into contiguous pieces of about `target` bytes, in order.
///
/// Each piece holds less than twice `target` bytes unless it is a single row. Each chunk is first
/// cut into pieces of equal rows, which is exact when its rows have equal sizes. Pieces that skewed
/// rows leave too large are then halved, and neighbouring pieces below `target` are merged.
fn split_row_block(
    chunks: Vec<(ArrayRef, u64)>,
    target: u64,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<Vec<ArrayRef>>> {
    let mut pieces = Vec::new();
    for (chunk, nbytes) in chunks {
        let len = chunk.len();
        let count = usize::try_from(nbytes / target)
            .unwrap_or(usize::MAX)
            .clamp(1, len.max(1));
        if count == 1 {
            halve_large_piece(chunk, nbytes, target, ctx, &mut pieces)?;
            continue;
        }
        let (rows, extra) = (len / count, len % count);
        let mut start = 0;
        for i in 0..count {
            let end = start + rows + usize::from(i < extra);
            let piece = chunk.slice(start..end)?;
            let piece_bytes = exact_size(&piece, ctx)?;
            halve_large_piece(piece, piece_bytes, target, ctx, &mut pieces)?;
            start = end;
        }
    }

    let limit = target.saturating_mul(2);
    let mut blocks: Vec<(Vec<ArrayRef>, u64)> = Vec::new();
    for (piece, nbytes) in pieces {
        match blocks.last_mut() {
            Some((block, block_bytes))
                if *block_bytes < target && block_bytes.saturating_add(nbytes) < limit =>
            {
                block.push(piece);
                *block_bytes += nbytes;
            }
            _ => blocks.push((vec![piece], nbytes)),
        }
    }
    Ok(blocks.into_iter().map(|(block, _)| block).collect())
}

/// Appends `piece` to `pieces`, halved by rows until each part holds less than twice `target`
/// bytes or is a single row.
fn halve_large_piece(
    piece: ArrayRef,
    nbytes: u64,
    target: u64,
    ctx: &mut ExecutionCtx,
    pieces: &mut Vec<(ArrayRef, u64)>,
) -> VortexResult<()> {
    if piece.len() <= 1 || nbytes < target.saturating_mul(2) {
        pieces.push((piece, nbytes));
        return Ok(());
    }
    let mid = piece.len() / 2;
    let left = piece.slice(0..mid)?;
    let right = piece.slice(mid..piece.len())?;
    let left_bytes = exact_size(&left, ctx)?;
    let right_bytes = exact_size(&right, ctx)?;
    halve_large_piece(left, left_bytes, target, ctx, pieces)?;
    halve_large_piece(right, right_bytes, target, ctx, pieces)
}

/// The bytes a block's rows reference, or the bytes it holds for a dtype that cannot be
/// measured, such as variant.
fn exact_size(chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<u64> {
    if !UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
        return Ok(chunk.nbytes());
    }
    let size = uncompressed_size_in_bytes(chunk, ctx)?;
    u64::try_from(size).map_err(|e| vortex_err!("block size does not fit in u64: {e}"))
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::varbinview::BinaryView;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::Backpressure;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_session::VortexSession;

    use super::*;
    use crate::LayoutStrategy;
    use crate::arrays::shared::Shared;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    const ONE_MEG: u64 = 1 << 20;

    #[test]
    fn repartition_large_element_type_produces_small_blocks() -> VortexResult<()> {
        // Create a FixedSizeList(f64, 1000) array with 1000 lists.
        // Each list is 8000 bytes, so the row block of 1000 lists holds 8_000_000 bytes, which
        // splits into 7 pieces of 142 or 143 rows, each between 1 and 2 MiB.
        let list_size: u32 = 1000;
        let num_lists: usize = 1000;
        let total_elements = list_size as usize * num_lists;

        let elements = PrimitiveArray::from_iter((0..total_elements).map(|i| i as f64));
        let fsl = FixedSizeListArray::new(
            elements.into_array(),
            list_size,
            Validity::NonNullable,
            num_lists,
        );

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();

        let child = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let strategy = RepartitionStrategy::new(
            child,
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: false,
            },
        );

        let stream = fsl.into_array().to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        assert_eq!(layout.row_count(), num_lists as u64);
        assert_eq!(layout.nchildren(), 7);
        for i in 0..7 {
            let rows = layout
                .slot(i)?
                .vortex_expect("chunk slot present")
                .row_count();
            let bytes = rows * 8 * u64::from(list_size);
            assert!(
                (ONE_MEG..2 * ONE_MEG).contains(&bytes),
                "chunk {i} has {rows} rows of {bytes} bytes"
            );
        }

        Ok(())
    }

    #[test]
    fn repartition_merges_differently_shredded_variants() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let core = ConstantArray::new(Scalar::variant(Scalar::from(0i32)), 1).into_array();
            let first = VariantArray::try_new(core.clone(), Some(buffer![10i32].into_array()))?;
            let second = VariantArray::try_new(core, Some(buffer![20i64].into_array()))?;
            let input = ChunkedArray::try_new(
                vec![first.into_array(), second.into_array()],
                DType::Variant(NonNullable),
            )?;
            // The flat writer accepts exactly one block, so these rows must be combined.
            let strategy = RepartitionStrategy::new(
                FlatLayoutStrategy::default(),
                RepartitionWriterOptions {
                    block_size_minimum: 0,
                    block_len_multiple: 2,
                    block_size_target: None,
                    canonicalize: false,
                },
            );
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    input.into_array().to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            assert_eq!(layout.row_count(), 2);

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?
                .await?;
            let mut ctx = session.create_execution_ctx();
            let expected = [Scalar::from(10i32), Scalar::from(20i64)];
            for (row, value) in expected.into_iter().enumerate() {
                assert_eq!(
                    result.execute_scalar(row, &mut ctx)?,
                    Scalar::variant(value)
                );
            }
            Ok(())
        })
    }

    #[test]
    fn repartition_small_element_type_unchanged() -> VortexResult<()> {
        // For f64 (8 bytes/element), effective block_len stays at 8192.
        // With 10000 elements and block_size_minimum=0, we get one block of 8192
        // and one remainder of 1808.
        let num_elements: usize = 10000;
        let elements = PrimitiveArray::from_iter((0..num_elements).map(|i| i as f64));

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();

        let child = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let strategy = RepartitionStrategy::new(
            child,
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: false,
            },
        );

        let stream = elements.into_array().to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        assert_eq!(layout.row_count(), num_elements as u64);
        assert_eq!(layout.nchildren(), 2);
        assert_eq!(
            layout
                .slot(0)?
                .vortex_expect("chunk slot present")
                .row_count(),
            8192
        );
        assert_eq!(
            layout
                .slot(1)?
                .vortex_expect("chunk slot present")
                .row_count(),
            1808
        );

        Ok(())
    }

    /// View blocks sharing a buffer far larger than the bytes they reference must still coalesce
    /// up to `block_size_minimum`. No row block holds twice the target, so a target leaves the
    /// blocks unchanged.
    #[rstest]
    #[case::no_target(None)]
    #[case::target(Some(ONE_MEG))]
    fn repartition_coalesces_view_blocks_sharing_a_large_buffer(
        #[case] block_size_target: Option<u64>,
    ) -> VortexResult<()> {
        const VALUE_LEN: usize = 27;
        const ROWS_PER_CHUNK: usize = 8192;
        const NUM_CHUNKS: usize = 10;

        // One 2 MiB buffer shared by every chunk, of which each row references 27 bytes.
        let page = ByteBuffer::from(vec![b'x'; 2 << 20]);
        let value = [b'x'; VALUE_LEN];
        let dtype = DType::Utf8(NonNullable);
        let chunks = (0..NUM_CHUNKS)
            .map(|_| {
                let views = (0..ROWS_PER_CHUNK)
                    .map(|row| {
                        BinaryView::make_view(&value, 0, u32::try_from(row * VALUE_LEN).unwrap())
                    })
                    .collect::<Buffer<BinaryView>>();
                // SAFETY: every view points at `VALUE_LEN` bytes inside the shared page.
                unsafe {
                    VarBinViewArray::new_unchecked(
                        views,
                        Arc::from([page.clone()]),
                        dtype.clone(),
                        Validity::NonNullable,
                    )
                }
                .into_array()
            })
            .collect::<Vec<_>>();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: ONE_MEG,
                block_len_multiple: ROWS_PER_CHUNK,
                block_size_target,
                canonicalize: false,
            },
        );

        let stream = chunked.to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        // Each chunk references 8192 * (16 + 27) bytes, about 344 KiB, so three chunks make the
        // 1 MiB minimum: blocks of 3, 3, 3 chunks and a 1-chunk tail.
        assert_eq!(layout.row_count(), (NUM_CHUNKS * ROWS_PER_CHUNK) as u64);
        assert_eq!(layout.nchildren(), 4);
        for i in 0..3 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(child.row_count(), (3 * ROWS_PER_CHUNK) as u64);
        }
        Ok(())
    }

    /// Regression test for <https://github.com/vortex-data/vortex/issues/3853>: a row block whose
    /// rows hold far more than the byte target must be split rather than written as one block.
    #[test]
    fn repartition_wide_binary_rows_meet_block_size_target() -> VortexResult<()> {
        const ROW_BYTES: usize = 64 << 10;
        const NUM_ROWS: usize = 64;

        let value = vec![b'x'; ROW_BYTES];
        let array = VarBinViewArray::from_iter_bin((0..NUM_ROWS).map(|_| &value)).into_array();

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: ONE_MEG,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: false,
            },
        );

        let stream = array.to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        // Each row references a 16-byte view plus 64 KiB, so the row block, which the end of the
        // stream completes at 64 rows, holds just over 4 MiB: four pieces of 16 rows.
        assert_eq!(layout.row_count(), NUM_ROWS as u64);
        assert_eq!(layout.nchildren(), 4);
        for i in 0..4 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(child.row_count(), 16);
        }
        Ok(())
    }

    /// The bytes of a non-nullable binary row: its view, plus its value unless the view inlines it.
    fn binary_row_bytes(len: usize) -> u64 {
        16 + if len > BinaryView::MAX_INLINED_SIZE {
            len as u64
        } else {
            0
        }
    }

    /// Pushes `rows` in chunks of `chunk_lens` rows, cycling through them, and drains the buffer
    /// as the stream does. Returns the row ranges of the emitted blocks.
    fn drain_blocks(
        rows: &ArrayRef,
        chunk_lens: &[usize],
        block_len: usize,
        block_size_minimum: u64,
        split_target: Option<u64>,
    ) -> VortexResult<Vec<Range<usize>>> {
        let mut ctx = SESSION.create_execution_ctx();
        let backpressure = Backpressure::new();
        let mut buf = ChunksBuffer::new(block_size_minimum, block_len, backpressure.clone())
            .with_split_target(split_target);
        let mut emitted = Vec::new();
        let mut chunk_lens = chunk_lens.iter().cycle();
        let mut offset = 0;
        loop {
            if offset < rows.len() {
                let len = *chunk_lens.next().vortex_expect("chunk lengths");
                let end = rows.len().min(offset + len);
                buf.push_back(rows.slice(offset..end)?, &mut ctx)?;
                offset = end;
            } else if !buf.finished {
                buf.finish();
            } else {
                break;
            }
            while let Some((blocks, reservations)) = buf.next_blocks(&mut ctx)? {
                for block in blocks {
                    let block = ChunkedArray::try_new(block, rows.dtype().clone())?.into_array();
                    assert!(!block.is_empty());
                    emitted.push(block);
                }
                drop(reservations);
            }
        }
        assert_eq!(backpressure.pending_bytes(), 0);

        let ranges = emitted
            .iter()
            .scan(0, |start, block| {
                let range = *start..*start + block.len();
                *start = range.end;
                Some(range)
            })
            .collect();
        let emitted = ChunkedArray::try_new(emitted, rows.dtype().clone())?;
        assert_arrays_eq!(emitted, rows, &mut ctx);
        Ok(ranges)
    }

    /// Every row block boundary is a block boundary. A row block that holds twice the target is
    /// split into pieces under twice the target, unless they are single rows, and a target
    /// changes nothing when no row block holds that much.
    #[vortex_hegel::test]
    fn chunks_buffer_splits_wide_row_blocks_within_their_bounds(tc: TestCase) {
        let block_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(40));
        let target_len = tc.draw(gs::integers::<usize>().min_value(32).max_value(1024));
        let target = target_len as u64;
        let minimum = tc.draw(gs::sampled_from(&[0, target, 4 * target]));
        let max_row = tc.draw(gs::sampled_from(&[12, 64, 4 * target_len]));
        let lens = tc.draw(gs::vecs(gs::integers::<usize>().max_value(max_row)).max_size(160));
        let chunk_lens = tc.draw(
            gs::vecs(
                gs::integers::<usize>()
                    .min_value(1)
                    .max_value(2 * block_len + 1),
            )
            .min_size(1)
            .max_size(8),
        );

        let rows = VarBinViewArray::from_iter_bin(lens.iter().map(|&len| vec![b'x'; len]))
            .into_array();
        let blocks = drain_blocks(&rows, &chunk_lens, block_len, minimum, Some(target)).unwrap();

        let prefix: Vec<u64> = std::iter::once(0)
            .chain(lens.iter().scan(0, |total, &len| {
                *total += binary_row_bytes(len);
                Some(*total)
            }))
            .collect();
        let bytes = |range: &Range<usize>| prefix[range.end] - prefix[range.start];
        let is_split = |row_block: usize| {
            let range = row_block * block_len..((row_block + 1) * block_len).min(lens.len());
            range.len() > 1 && bytes(&range) >= 2 * target
        };

        let ends: Vec<usize> = blocks.iter().map(|range| range.end).collect();
        for boundary in (block_len..lens.len()).step_by(block_len) {
            assert!(
                ends.binary_search(&boundary).is_ok(),
                "row {boundary} is inside a block"
            );
        }
        for range in &blocks {
            let first = range.start / block_len;
            let last = (range.end - 1) / block_len;
            let whole = range.start % block_len == 0
                && (range.end % block_len == 0 || range.end == lens.len());
            if whole && (first..=last).all(|row_block| !is_split(row_block)) {
                continue;
            }
            assert_eq!(first, last, "piece {range:?} crosses a row block boundary");
            assert!(
                range.len() == 1 || bytes(range) < 2 * target,
                "piece {range:?} holds {} bytes",
                bytes(range)
            );
        }

        if (0..lens.len().div_ceil(block_len)).all(|row_block| !is_split(row_block)) {
            let untargeted = drain_blocks(&rows, &chunk_lens, block_len, minimum, None).unwrap();
            assert_eq!(blocks, untargeted);
        }
    }

    #[test]
    fn chunks_buffer_reserves_held_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 6, tracker.clone());

        buf.push_back(buffer![1u64, 2, 3, 4].into_array(), &mut ctx)?;
        buf.push_back(buffer![5u64, 6, 7, 8].into_array(), &mut ctx)?;
        assert_eq!(tracker.pending_bytes(), 64);

        // The second chunk is cut where it completes the row block, so the emitted block's
        // reservations hold its bytes until the caller drops them, and the rest keeps its own.
        let (blocks, reservations) = buf
            .next_blocks(&mut ctx)?
            .vortex_expect("a complete row block");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].iter().map(|chunk| chunk.len()).sum::<usize>(), 6);
        assert_eq!(tracker.pending_bytes(), 64);

        drop(reservations);
        assert_eq!(tracker.pending_bytes(), 16);

        drop(buf);
        assert_eq!(tracker.pending_bytes(), 0);
        Ok(())
    }

    /// Regression test: `SharedArray` slices sharing an `Arc<Mutex<SharedState>>` can
    /// transition from Source to Cached when any one of them is canonicalized. This caused
    /// popping a chunk to panic with `attempt to subtract with overflow` because the buffer's
    /// running `nbytes` total was accumulated with the smaller Source-era values while the pop
    /// subtracted the larger Cached-era values.
    #[test]
    fn chunks_buffer_pop_block_no_panic_after_shared_execution() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let n = 20_000usize;
        let block_len = 10_000usize;

        let constant = ConstantArray::new(42i64, n);
        let shared = Shared::new(constant.into_array());
        let shared_handle = shared.clone();
        let arr = shared.into_array();

        let s1 = arr.slice(0..block_len)?;
        let s2 = arr.slice(block_len..n)?;

        let mut buf = ChunksBuffer::new(0, block_len, Backpressure::new());
        buf.push_back(s1, &mut ctx)?;
        buf.push_back(s2, &mut ctx)?;

        let _output = buf.pop_block().unwrap();

        // Transition SharedState from Source to Cached for ALL slices sharing this Arc.
        use crate::arrays::shared::SharedArrayExt;
        let _canonical =
            shared_handle.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

        // Before the fix this panicked with "attempt to subtract with overflow".
        let _s2 = buf.pop_block().unwrap();
        assert_eq!(buf.nbytes, 0);
        assert!(buf.blocks.is_empty());

        Ok(())
    }
}
