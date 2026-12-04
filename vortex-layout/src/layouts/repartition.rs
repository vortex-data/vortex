// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::ops::Range;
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
use vortex_array::dtype::DType;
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
    /// The multiple of the number of rows in each block.
    pub block_len_multiple: usize,
    /// Optional target uncompressed size in bytes for a block.
    ///
    /// A block that holds at least twice the target is halved by rows until each part holds less
    /// than twice the target or is a single row, so the parts of a block whose rows have similar
    /// sizes each hold between the target and twice the target. Blocks of fixed-width dtypes with
    /// wide elements are also shortened up front. Blocks of a dtype whose size cannot be measured,
    /// such as variant, are never split.
    pub block_size_target: Option<u64>,
    pub canonicalize: bool,
}

impl RepartitionWriterOptions {
    /// Compute the effective block length for a given [`DType`].
    ///
    /// For fixed-width types where [`DType::element_size`] is known and large enough that
    /// `element_size * block_len_multiple` would exceed `block_size_target`, this reduces the
    /// block length so each block stays close to the target byte size.
    fn effective_block_len(&self, dtype: &DType) -> usize {
        let Some(block_size_target) = self.block_size_target else {
            return self.block_len_multiple;
        };
        match dtype.element_size() {
            Some(elem_size) if elem_size > 0 => {
                // `div_ceil` ensures we overshoot the block_size_target; therefore preventing
                // `write_stream` from combining adjacent 0.9 MiB chunks into one 1.8 MiB chunk.
                let max_rows = usize::try_from(block_size_target.div_ceil(elem_size as u64))
                    .unwrap_or(usize::MAX);
                self.block_len_multiple.min(max_rows).max(1)
            }
            _ => self.block_len_multiple,
        }
    }
}

/// Repartition a stream of arrays into blocks.
///
/// Each emitted block (except the last) is at least `block_size_minimum` bytes and contains a
/// multiple of `block_len_multiple` rows, unless
/// [`block_size_target`](RepartitionWriterOptions::block_size_target) splits it into smaller parts.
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
        let options = self.options.clone();

        // For fixed-width types with large per-element sizes, reduce the block_len_multiple
        // so that each block targets block_size_target bytes rather than producing oversized
        // segments.
        let block_len = options.effective_block_len(&dtype);
        let block_size_minimum = options.block_size_minimum;
        // Oversized blocks are split by their measured bytes, which variant arrays cannot report.
        let split_target = options
            .block_size_target
            .filter(|_| UncompressedSizeInBytes::supports_dtype(&dtype));
        let repartition_session = session.clone();
        let ctx = ctx.with_child_scope();
        let backpressure = ctx.backpressure().clone();

        let repartitioned_stream = try_stream! {
            let canonical_stream = stream.peekable();
            pin_mut!(canonical_stream);

            let mut ctx = repartition_session.create_execution_ctx();
            let mut chunks = ChunksBuffer::new(block_size_minimum, block_len, backpressure);
            while let Some(chunk) = canonical_stream.as_mut().next().await {
                let (sequence_id, chunk) = chunk?;
                let mut sequence_pointer = sequence_id.descend();
                let mut offset = 0;
                while offset < chunk.len() {
                    let end = (offset + block_len).min(chunk.len());
                    let sliced = chunk.slice(offset..end)?;
                    chunks.push_back(sliced, &mut ctx)?;
                    offset = end;

                    if chunks.have_enough() {
                        let (output_chunks, nbytes, reservations) = chunks.collect_exact_blocks(&mut ctx)?;
                        assert!(!output_chunks.is_empty());
                        let chunked =
                            ChunkedArray::try_new(output_chunks, dtype_clone.clone())?;
                        if !chunked.is_empty() {
                            let canonical = chunked.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                            for part in split_oversized(canonical, nbytes, split_target, &mut ctx)? {
                                yield (
                                    sequence_pointer.advance(),
                                    part,
                                )
                            }
                        }

                        // The stream resumes when the child asks for the next block, so the
                        // child counts the emitted block before these reservations release it.
                        drop(reservations);
                    }
                }
                if canonical_stream.as_mut().peek().await.is_none() {
                    let (output_chunks, reservations): (Vec<_>, Vec<_>) =
                        chunks.data.drain(..).unzip();
                    let nbytes: u64 = reservations.iter().map(BackpressureReservation::bytes).sum();
                    let to_flush = ChunkedArray::try_new(output_chunks, dtype_clone.clone())?;
                    if !to_flush.is_empty() {
                        let canonical = to_flush.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                        for part in split_oversized(canonical, nbytes, split_target, &mut ctx)? {
                            yield (
                                sequence_pointer.advance(),
                                part,
                            )
                        }
                    }

                    drop(reservations);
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

/// Buffers blocks until they hold enough rows and bytes to emit.
///
/// Bytes are the exact uncompressed size of each block, not the buffers it holds: a view array
/// read from Arrow points into whole decompressed pages, which `nbytes()` would count in full.
struct ChunksBuffer {
    /// Each entry stores the chunk and a reservation of the size snapshot taken at push time.
    /// This avoids accounting mismatches when interior-mutable arrays (e.g. `SharedArray`)
    /// change their reported size after being pushed.
    data: VecDeque<(ArrayRef, BackpressureReservation)>,
    row_count: usize,
    nbytes: u64,
    block_size_minimum: u64,
    block_len_multiple: usize,
    backpressure: Backpressure,
}

impl ChunksBuffer {
    fn new(block_size_minimum: u64, block_len_multiple: usize, backpressure: Backpressure) -> Self {
        Self {
            data: Default::default(),
            row_count: 0,
            nbytes: 0,
            block_size_minimum,
            block_len_multiple,
            backpressure,
        }
    }

    fn have_enough(&self) -> bool {
        self.nbytes >= self.block_size_minimum && self.row_count >= self.block_len_multiple
    }

    /// Removes the leading whole blocks, and returns them with their bytes and the reservations
    /// of those bytes.
    ///
    /// A chunk that is split counts in full in the returned reservations, and its remainder gets
    /// a new reservation. So the bytes are counted twice until the caller drops the returned
    /// reservations, but they are never not counted.
    fn collect_exact_blocks(
        &mut self,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(Vec<ArrayRef>, u64, Vec<BackpressureReservation>)> {
        let nbytes_before = self.nbytes;
        let nblocks = self.row_count / self.block_len_multiple;
        let mut res = Vec::with_capacity(self.data.len());
        let mut reservations = Vec::with_capacity(self.data.len());
        let mut remaining = nblocks * self.block_len_multiple;
        while remaining > 0 {
            let (chunk, reservation) = self
                .pop_front()
                .vortex_expect("must have at least one chunk");
            reservations.push(reservation);
            let len = chunk.len();

            if len > remaining {
                let left = chunk.slice(0..remaining)?;
                let right = chunk.slice(remaining..len)?;
                self.push_front(right, ctx)?;
                res.push(left);
                remaining = 0;
            } else {
                res.push(chunk);
                remaining -= len;
            }
        }
        // The buffer lost the bytes of the popped chunks and regained those of the remainder.
        let nbytes = nbytes_before.saturating_sub(self.nbytes);
        Ok((res, nbytes, reservations))
    }

    fn push_back(&mut self, chunk: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_back((chunk, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    fn push_front(&mut self, chunk: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_front((chunk, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    fn pop_front(&mut self) -> Option<(ArrayRef, BackpressureReservation)> {
        let res = self.data.pop_front();
        if let Some((chunk, reservation)) = res.as_ref() {
            self.row_count -= chunk.len();
            self.nbytes -= reservation.bytes();
        }
        res
    }
}

/// Splits the canonical `block`, which holds `nbytes` bytes, into compacted canonical parts by
/// halving it by rows until each part holds less than twice `target` bytes or is a single row.
fn split_oversized(
    block: ArrayRef,
    nbytes: u64,
    target: Option<u64>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<ArrayRef>> {
    let Some(target) = target else {
        return Ok(vec![block]);
    };
    let mut ranges = Vec::new();
    halve_oversized(&block, 0..block.len(), nbytes, target, &mut ranges, ctx)?;
    if ranges.len() == 1 {
        return Ok(vec![block]);
    }
    // A slice still holds the buffers of the whole block, so compact each part to drop the bytes
    // that its rows do not reference.
    ranges
        .into_iter()
        .map(|range| {
            block
                .slice(range)?
                .execute::<Canonical>(ctx)?
                .compact(ctx)
                .map(IntoArray::into_array)
        })
        .collect()
}

/// Appends to `ranges` the parts that halving `rows` of `block`, which hold `nbytes` bytes,
/// leaves.
fn halve_oversized(
    block: &ArrayRef,
    rows: Range<usize>,
    nbytes: u64,
    target: u64,
    ranges: &mut Vec<Range<usize>>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if nbytes < target.saturating_mul(2) || rows.len() <= 1 {
        ranges.push(rows);
        return Ok(());
    }
    let mid = rows.start + rows.len() / 2;
    let left_bytes = exact_size(&block.slice(rows.start..mid)?, ctx)?;
    let right_bytes = nbytes.saturating_sub(left_bytes);
    halve_oversized(block, rows.start..mid, left_bytes, target, ranges, ctx)?;
    halve_oversized(block, mid..rows.end, right_bytes, target, ranges, ctx)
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
    use std::sync::Arc;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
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
    use vortex_array::dtype::PType;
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
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    const ONE_MEG: u64 = 1 << 20;

    #[test]
    fn effective_block_len_variable_width() {
        // Utf8 has no known element_size, so block_len_multiple is unchanged.
        let dtype = DType::Utf8(NonNullable);
        let options = RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: 8192,
            block_size_target: Some(ONE_MEG),
            canonicalize: false,
        };
        assert_eq!(options.effective_block_len(&dtype), 8192);
    }

    #[test]
    fn effective_block_len_very_large_elements() {
        // FixedSizeList(f64, 1_000_000) = 8_000_000 bytes/element.
        // 1 MiB / 8_000_000 = 0, clamped to max(1) = 1.
        let dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::F64, NonNullable)),
            1_000_000,
            NonNullable,
        );
        let options = RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: 8192,
            block_size_target: Some(ONE_MEG),
            canonicalize: false,
        };
        assert_eq!(options.effective_block_len(&dtype), 1);
    }

    #[test]
    fn repartition_large_element_type_produces_small_blocks() -> VortexResult<()> {
        // Create a FixedSizeList(f64, 1000) array with 1000 lists.
        // Each list is 8000 bytes, so 1000 lists = 8 MiB total.
        // With block_size_target = 1 MiB, effective block_len = 132.
        // We expect the repartition to produce blocks of 132 rows each.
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

        // The layout should be a ChunkedLayout with multiple children.
        // With 1000 rows and effective block_len = 132:
        //   - 7 full blocks of 132 rows = 924 rows
        //   - 1 remainder block of 76 rows
        //   - Total: 8 blocks, 1000 rows
        assert_eq!(layout.row_count(), num_lists as u64);

        // All non-last children should have 132 rows.
        let nchildren = layout.nchildren();
        assert!(nchildren > 1, "expected multiple chunks, got {nchildren}");

        for i in 0..nchildren - 1 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(
                child.row_count(),
                132,
                "chunk {i} has {} rows, expected 132",
                child.row_count()
            );
        }

        // Last child gets the remainder.
        let last = layout
            .slot(nchildren - 1)?
            .vortex_expect("chunk slot present");
        assert_eq!(last.row_count(), 1000 - 132 * (nchildren as u64 - 1));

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
    /// up to `block_size_minimum`.
    #[test]
    fn repartition_coalesces_view_blocks_sharing_a_large_buffer() -> VortexResult<()> {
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
                block_size_target: None,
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

    /// Regression test for <https://github.com/vortex-data/vortex/issues/3853>: a block whose rows
    /// hold far more than the byte target must be split rather than written whole.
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
        let sink = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx.into(), sink, stream, eof, &session)
                .await
        })?;

        // Each row references a 16-byte view plus 64 KiB, so the 64 rows hold just over 4 MiB and
        // halve twice: four parts of 16 rows. Each part writes only the bytes of its own rows,
        // rather than the buffers of the whole block.
        assert_eq!(layout.row_count(), NUM_ROWS as u64);
        assert_eq!(layout.nchildren(), 4);
        for i in 0..4 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(child.row_count(), 16);
            for id in child.segment_ids() {
                let segment = block_on(|_| segments.request(id))?;
                assert!(
                    segment.len() < 2 << 20,
                    "part {i} writes {} bytes",
                    segment.len()
                );
            }
        }
        Ok(())
    }

    /// Splitting keeps the rows in order, and leaves no part with twice the target unless it is
    /// a single row, whatever the row sizes.
    #[vortex_hegel::test]
    fn split_oversized_bounds_parts(tc: TestCase) {
        let target_len = tc.draw(gs::integers::<usize>().min_value(32).max_value(1024));
        let target = target_len as u64;
        let max_row = tc.draw(gs::sampled_from(&[12, 64, 4 * target_len]));
        let lens = tc.draw(gs::vecs(gs::integers::<usize>().max_value(max_row)).max_size(160));
        let rows =
            VarBinViewArray::from_iter_bin(lens.iter().map(|&len| vec![b'x'; len])).into_array();

        let mut ctx = SESSION.create_execution_ctx();
        let nbytes = exact_size(&rows, &mut ctx).unwrap();
        let parts = split_oversized(rows.clone(), nbytes, Some(target), &mut ctx).unwrap();
        for part in &parts {
            let part_bytes = exact_size(part, &mut ctx).unwrap();
            assert!(
                part.len() == 1 || part_bytes < 2 * target,
                "a part of {} rows holds {part_bytes} bytes",
                part.len()
            );
        }
        let joined = ChunkedArray::try_new(parts, rows.dtype().clone()).unwrap();
        assert_arrays_eq!(joined, rows, &mut ctx);
    }

    #[test]
    fn chunks_buffer_reserves_held_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 6, tracker.clone());

        buf.push_back(buffer![1u64, 2, 3, 4].into_array(), &mut ctx)?;
        buf.push_back(buffer![5u64, 6, 7, 8].into_array(), &mut ctx)?;
        assert_eq!(tracker.pending_bytes(), 64);

        // The split chunk counts in full until the caller drops the returned reservations, and
        // its remainder has its own reservation.
        let (blocks, nbytes, reservations) = buf.collect_exact_blocks(&mut ctx)?;
        assert_eq!(blocks.iter().map(|block| block.len()).sum::<usize>(), 6);
        assert_eq!(nbytes, 48);
        assert_eq!(tracker.pending_bytes(), 80);

        drop(reservations);
        assert_eq!(tracker.pending_bytes(), 16);

        drop(buf);
        assert_eq!(tracker.pending_bytes(), 0);
        Ok(())
    }

    /// Regression test: `SharedArray` slices sharing an `Arc<Mutex<SharedState>>` can
    /// transition from Source to Cached when any one of them is canonicalized. This caused
    /// `pop_front` to panic with `attempt to subtract with overflow` because the buffer's
    /// running `nbytes` total was accumulated with the smaller Source-era values while
    /// `pop_front` subtracted the larger Cached-era values.
    #[test]
    fn chunks_buffer_pop_front_no_panic_after_shared_execution() -> VortexResult<()> {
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

        let _output = buf.pop_front().unwrap();

        // Transition SharedState from Source to Cached for ALL slices sharing this Arc.
        use crate::arrays::shared::SharedArrayExt;
        let _canonical =
            shared_handle.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

        // Before the fix this panicked with "attempt to subtract with overflow".
        let _s2 = buf.pop_front().unwrap();
        assert_eq!(buf.nbytes, 0);
        assert_eq!(buf.row_count, 0);

        Ok(())
    }
}
