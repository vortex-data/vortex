// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::pin_mut;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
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
use crate::sequence::SequentialChunk;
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
    /// The repartition writer attempts to produce partitions with this uncompressed size. This is
    /// only a best effort attempt: the partitions may be arbitrarily larger or smaller. Reasons for
    /// this include:
    ///
    /// 1. The size of one element may not perfectly divide the target size, resulting in blocks
    ///    that are either too large or too small.
    ///
    /// 2. Variable length types are expensive to pack due to the need to read each element length.
    ///
    /// 3. View types are expensive to pack due to each view sharing an arbitrary slice of data.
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
/// [`with_compressed_block_size_target`](Self::with_compressed_block_size_target) splits an
/// oversized block into smaller parts.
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
    compressed_block_size_target: Option<u64>,
}

impl RepartitionStrategy {
    pub fn new<S: LayoutStrategy>(child: S, options: RepartitionWriterOptions) -> Self {
        Self {
            child: Arc::new(child),
            options,
            compressed_block_size_target: None,
        }
    }

    /// Sets the target compressed byte size for emitted blocks.
    ///
    /// A block whose estimated compressed bytes reach at least twice `target` (using this
    /// strategy's backpressure scope compression ratio), or whose uncompressed bytes reach the
    /// uncompressed safety cap (`16 * target`), is halved by rows until each part fits or is a
    /// single row. Blocks of dtypes whose size cannot be measured, such as variant, are not split.
    pub fn with_compressed_block_size_target(mut self, target: Option<u64>) -> Self {
        self.compressed_block_size_target = target;
        self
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
                    let (sequence_id, chunk, defined) = chunk?.into_parts();
                    let mut ctx = canonicalize_session.create_execution_ctx();
                    let canonical = chunk.execute::<Canonical>(&mut ctx)?.into_array();
                    SequentialChunk::try_new(sequence_id, canonical, defined)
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
        let split_target = self
            .compressed_block_size_target
            .filter(|&target| target > 0 && UncompressedSizeInBytes::supports_dtype(&dtype));
        let repartition_session = session.clone();
        let ctx = ctx.with_child_scope();
        let backpressure = ctx.backpressure().clone();

        let repartitioned_stream = try_stream! {
            let canonical_stream = stream.peekable();
            pin_mut!(canonical_stream);

            let mut ctx = repartition_session.create_execution_ctx();
            let mut chunks =
                ChunksBuffer::new(block_size_minimum, block_len, backpressure.clone());
            while let Some(chunk) = canonical_stream.as_mut().next().await {
                let (sequence_id, chunk, defined) = chunk?.into_parts();
                let mut sequence_pointer = sequence_id.descend();
                let mut offset = 0;
                while offset < chunk.len() {
                    let end = (offset + block_len).min(chunk.len());
                    let sliced = chunk.slice(offset..end)?;
                    chunks.push_back(sliced, defined.slice(offset..end), &mut ctx)?;
                    offset = end;

                    if chunks.have_enough() {
                        let (output, nbytes, reservations) = chunks.collect_exact_blocks(&mut ctx)?;
                        let (output_chunks, output_defined): (Vec<_>, Vec<_>) =
                            output.into_iter().unzip();
                        assert!(!output_chunks.is_empty());
                        let defined = Definedness::concat(output_defined.iter())?;
                        let split_limit = split_target.map(|target| {
                            uncompressed_split_limit(target, backpressure.scope_compression_ratio())
                        });
                        let mut start = 0;
                        for part in emit_blocks(
                            output_chunks,
                            &dtype_clone,
                            nbytes,
                            split_limit,
                            &mut ctx,
                        )? {
                            let end = start + part.len();
                            yield SequentialChunk::try_new(
                                sequence_pointer.advance(),
                                part,
                                defined.slice(start..end),
                            )?;
                            start = end;
                        }

                        // The stream resumes when the child asks for the next block, so the
                        // child counts the emitted block before these reservations release it.
                        drop(reservations);
                    }
                }
                if canonical_stream.as_mut().peek().await.is_none() {
                    let mut output_chunks = Vec::with_capacity(chunks.data.len());
                    let mut flush_defined = Vec::with_capacity(chunks.data.len());
                    let mut reservations = Vec::with_capacity(chunks.data.len());
                    for (arr, defined, reservation) in chunks.data.drain(..) {
                        output_chunks.push(arr);
                        flush_defined.push(defined);
                        reservations.push(reservation);
                    }
                    let nbytes = chunks.nbytes;
                    chunks.nbytes = 0;
                    chunks.row_count = 0;
                    if !output_chunks.is_empty() {
                        let defined = Definedness::concat(flush_defined.iter())?;
                        let split_limit = split_target.map(|target| {
                            uncompressed_split_limit(target, backpressure.scope_compression_ratio())
                        });
                        let mut start = 0;
                        for part in emit_blocks(
                            output_chunks,
                            &dtype_clone,
                            nbytes,
                            split_limit,
                            &mut ctx,
                        )? {
                            let end = start + part.len();
                            yield SequentialChunk::try_new(
                                sequence_pointer.advance(),
                                part,
                                defined.slice(start..end),
                            )?;
                            start = end;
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

/// Whole blocks removed from [`ChunksBuffer`], paired with their byte reservations.
type ExactBlocks = (
    Vec<(ArrayRef, Definedness)>,
    u64,
    Vec<BackpressureReservation>,
);

/// Buffers blocks until they hold enough rows and bytes to emit.
///
/// Bytes are the exact uncompressed size of each block, not the buffers it holds: a view array
/// read from Arrow points into whole decompressed pages, which `nbytes()` would count in full.
struct ChunksBuffer {
    /// Each entry stores the chunk, the definedness on its rows, and a reservation of the size
    /// snapshot taken at push time.
    /// This avoids accounting mismatches when interior-mutable arrays (e.g. `SharedArray`)
    /// change their reported size after being pushed.
    data: VecDeque<(ArrayRef, Definedness, BackpressureReservation)>,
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
    fn collect_exact_blocks(&mut self, ctx: &mut ExecutionCtx) -> VortexResult<ExactBlocks> {
        let nbytes_before = self.nbytes;
        let nblocks = self.row_count / self.block_len_multiple;
        let mut res = Vec::with_capacity(self.data.len());
        let mut reservations = Vec::with_capacity(self.data.len());
        let mut remaining = nblocks * self.block_len_multiple;
        while remaining > 0 {
            let (chunk, defined, reservation) = self
                .pop_front()
                .vortex_expect("must have at least one chunk");
            reservations.push(reservation);
            let len = chunk.len();

            if len > remaining {
                let left = chunk.slice(0..remaining)?;
                let right = chunk.slice(remaining..len)?;
                self.push_front(right, defined.slice(remaining..len), ctx)?;
                res.push((left, defined.slice(0..remaining)));
                remaining = 0;
            } else {
                res.push((chunk, defined));
                remaining -= len;
            }
        }
        let nbytes = nbytes_before.saturating_sub(self.nbytes);
        Ok((res, nbytes, reservations))
    }

    fn push_back(
        &mut self,
        chunk: ArrayRef,
        defined: Definedness,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_back((chunk, defined, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    fn push_front(
        &mut self,
        chunk: ArrayRef,
        defined: Definedness,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_front((chunk, defined, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    fn pop_front(&mut self) -> Option<(ArrayRef, Definedness, BackpressureReservation)> {
        let res = self.data.pop_front();
        if let Some((chunk, _, reservation)) = res.as_ref() {
            self.row_count -= chunk.len();
            self.nbytes -= reservation.bytes();
        }
        res
    }
}

/// Maximum multiplier over the compressed target allowed for an uncompressed block, capping peak
/// memory and preventing `u32` segment overflow even for very highly compressible data.
const MAX_UNCOMPRESSED_MULTIPLIER: u64 = 16;

/// Assumed compression ratio for a scope that has not recorded a compressed sample yet (e.g.
/// `List` columns that bypass dictionary probing on their first block). Avoids shattering highly
/// compressible first blocks into sub-1 MiB segments while still bounding incompressible blocks to
/// `8 * target` until the first measured ratio arrives.
const COLD_START_COMPRESSION_RATIO: f64 = 0.25;

/// Converts a compressed block byte target and measured compression ratio into the uncompressed
/// byte ceiling at which a block is halved.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the ratio is positive and finite before division, and the result is clamped to u64"
)]
fn uncompressed_split_limit(compressed_target: u64, compression_ratio: Option<f64>) -> u64 {
    let max_compressed = compressed_target.saturating_mul(2);
    let hard_cap = compressed_target.saturating_mul(MAX_UNCOMPRESSED_MULTIPLIER);
    let compression_ratio = compression_ratio.unwrap_or(COLD_START_COMPRESSION_RATIO);
    if !compression_ratio.is_finite() || compression_ratio <= 0.0 {
        return hard_cap;
    }
    let ratio = compression_ratio.clamp(0.01, 1.0);
    let scaled = (max_compressed as f64 / ratio).floor() as u64;
    scaled.clamp(max_compressed, hard_cap)
}

/// Converts `output_chunks` (holding `nbytes` uncompressed bytes) into one or more canonical
/// blocks, splitting before canonicalizing when `nbytes` reaches `split_limit`.
fn emit_blocks(
    mut output_chunks: Vec<ArrayRef>,
    dtype: &DType,
    nbytes: u64,
    split_limit: Option<u64>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Vec<ArrayRef>> {
    let block = if output_chunks.len() == 1 {
        output_chunks.pop().vortex_expect("single chunk")
    } else {
        ChunkedArray::try_new(output_chunks, dtype.clone())?.into_array()
    };
    if block.is_empty() {
        return Ok(Vec::new());
    }
    let Some(limit) = split_limit.filter(|&limit| nbytes >= limit && block.len() > 1) else {
        return Ok(vec![block.execute::<Canonical>(ctx)?.into_array()]);
    };

    let mut ranges = Vec::new();
    halve_oversized(&block, 0..block.len(), nbytes, limit, &mut ranges, ctx)?;
    if ranges.len() == 1 {
        return Ok(vec![block.execute::<Canonical>(ctx)?.into_array()]);
    }
    // Slice before canonicalizing and compacting so each part copies only its own bytes once and
    // drops any unreferenced buffers from the whole block.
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

/// Appends to `ranges` the parts produced by halving `rows` of `block` (`nbytes` uncompressed
/// bytes) until each part holds less than `limit` bytes or is a single row.
fn halve_oversized(
    block: &ArrayRef,
    rows: Range<usize>,
    nbytes: u64,
    limit: u64,
    ranges: &mut Vec<Range<usize>>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if nbytes < limit || rows.len() <= 1 {
        ranges.push(rows);
        return Ok(());
    }
    let mid = rows.start + rows.len() / 2;
    let left_bytes = exact_size(&block.slice(rows.start..mid)?, ctx)?;
    let right_bytes = nbytes.saturating_sub(left_bytes);
    halve_oversized(block, rows.start..mid, left_bytes, limit, ranges, ctx)?;
    halve_oversized(block, mid..rows.end, right_bytes, limit, ranges, ctx)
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
    use vortex_mask::Mask;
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

    #[test]
    fn chunks_buffer_reserves_held_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 6, tracker.clone());

        buf.push_back(
            buffer![1u64, 2, 3, 4].into_array(),
            Definedness::new_true(4),
            &mut ctx,
        )?;
        buf.push_back(
            buffer![5u64, 6, 7, 8].into_array(),
            Definedness::new_true(4),
            &mut ctx,
        )?;
        assert_eq!(tracker.pending_bytes(), 64);

        // The split chunk counts in full until the caller drops the returned reservations, and
        // its remainder has its own reservation.
        let (blocks, nbytes, reservations) = buf.collect_exact_blocks(&mut ctx)?;
        assert_eq!(
            blocks.iter().map(|(block, _)| block.len()).sum::<usize>(),
            6
        );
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
        let (d1, d2) = (
            Definedness::new_true(s1.len()),
            Definedness::new_true(s2.len()),
        );
        buf.push_back(s1, d1, &mut ctx)?;
        buf.push_back(s2, d2, &mut ctx)?;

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

    /// Blocks cut across input chunks keep the definedness on each of their rows.
    #[test]
    fn exact_blocks_carry_the_definedness_on_their_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut buf = ChunksBuffer::new(0, 3, Backpressure::new());
        buf.push_back(
            buffer![1i32, 2].into_array(),
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?,
            &mut ctx,
        )?;
        buf.push_back(
            buffer![3i32, 4, 5, 6].into_array(),
            Definedness::try_new(
                Mask::from_iter([false, true, true, false]),
                Mask::new_true(4),
            )?,
            &mut ctx,
        )?;

        let (blocks, _, _reservations) = buf.collect_exact_blocks(&mut ctx)?;
        let defined_masks: Vec<_> = blocks.iter().map(|(_, defined)| defined.clone()).collect();
        assert_eq!(
            Definedness::concat(defined_masks.iter())?,
            Definedness::try_new(
                Mask::from_iter([true, false, false, true, true, false]),
                Mask::new_true(6),
            )?
        );
        assert!(
            blocks
                .iter()
                .all(|(block, defined)| block.len() == defined.len())
        );
        Ok(())
    }

    /// A split chunk with mixed definedness gives each part the definedness of its rows, and the
    /// remainder that stays in the buffer holds its own reservation.
    #[test]
    fn split_chunk_keeps_definedness_and_reserves_remainder() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 4, tracker.clone());
        buf.push_back(
            buffer![1i32, 2].into_array(),
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?,
            &mut ctx,
        )?;
        buf.push_back(
            buffer![3i32, 4, 5, 6].into_array(),
            Definedness::try_new(
                Mask::from_iter([false, true, true, false]),
                Mask::new_true(4),
            )?,
            &mut ctx,
        )?;
        assert_eq!(tracker.pending_bytes(), 24);

        let (blocks, _, reservations) = buf.collect_exact_blocks(&mut ctx)?;
        let defined_masks: Vec<_> = blocks.iter().map(|(_, defined)| defined.clone()).collect();
        assert_eq!(
            Definedness::concat(defined_masks.iter())?,
            Definedness::try_new(
                Mask::from_iter([true, false, false, true]),
                Mask::new_true(4),
            )?
        );
        assert_eq!(tracker.pending_bytes(), 32);

        drop(reservations);
        assert_eq!(tracker.pending_bytes(), 8);

        let (remainder, defined, reservation) = buf
            .pop_front()
            .vortex_expect("remainder stays in the buffer");
        assert_arrays_eq!(remainder, buffer![5i32, 6].into_array(), &mut ctx);
        assert_eq!(
            defined,
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?
        );

        drop(reservation);
        assert_eq!(tracker.pending_bytes(), 0);
        Ok(())
    }

    #[test]
    fn repartition_wide_binary_rows_meet_compressed_block_size_target() -> VortexResult<()> {
        const ROW_BYTES: usize = 64 << 10;
        const NUM_ROWS: usize = 64;

        let value = vec![b'x'; ROW_BYTES];
        let array = VarBinViewArray::from_iter_bin((0..NUM_ROWS).map(|_| &value)).into_array();

        let writer_ctx = LayoutWriterContext::new(ArrayContext::empty());
        // Record a 1.0 ratio (incompressible) so the split ceiling is 2 MiB for a 1 MiB target.
        writer_ctx.backpressure().record_ratio(ONE_MEG, ONE_MEG);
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
        )
        .with_compressed_block_size_target(Some(ONE_MEG));

        let stream = array.to_array_stream().sequenced(ptr);
        let sink = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(writer_ctx, sink, stream, eof, &session)
                .await
        })?;

        // With measured ratio 1.0 and compressed target 1 MiB, the split ceiling is 2 MiB:
        // 64 rows * 64 KiB (~4 MiB) halves twice into four 16-row parts (~1 MiB each), each
        // compacted so it writes only its own bytes.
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

    #[test]
    fn repartition_scales_split_ceiling_by_scope_compression_ratio() -> VortexResult<()> {
        const ROW_BYTES: usize = 64 << 10;
        const NUM_ROWS: usize = 64;

        let value = vec![b'x'; ROW_BYTES];
        let array = VarBinViewArray::from_iter_bin((0..NUM_ROWS).map(|_| &value)).into_array();

        // A 0.25 compression ratio raises the uncompressed split ceiling from 2 MiB to 8 MiB,
        // so a 4 MiB uncompressed block (~1 MiB compressed) stays intact as 1 chunk.
        let writer_ctx = LayoutWriterContext::new(ArrayContext::empty());
        writer_ctx.backpressure().record_ratio(4 << 20, ONE_MEG);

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
        )
        .with_compressed_block_size_target(Some(ONE_MEG));

        let stream = array.to_array_stream().sequenced(ptr);
        let sink = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(writer_ctx, sink, stream, eof, &session)
                .await
        })?;

        // ChunkedLayoutStrategy emits a single FlatLayout directly when only one chunk arrives.
        assert_eq!(layout.row_count(), NUM_ROWS as u64);
        assert_eq!(layout.nchildren(), 0);
        assert_eq!(layout.segment_ids().len(), 1);
        Ok(())
    }

    #[test]
    fn emit_blocks_handles_skewed_and_giant_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Mix tiny rows with a few oversized rows, including one larger than the split limit.
        let lens = [8, 8, 8, 4096, 16, 16, 1024, 1024, 8, 8];
        let rows =
            VarBinViewArray::from_iter_bin(lens.iter().map(|&len| vec![b'z'; len])).into_array();
        let nbytes = exact_size(&rows, &mut ctx)?;
        let limit = 1024u64;

        let parts = emit_blocks(
            vec![rows.clone()],
            rows.dtype(),
            nbytes,
            Some(limit),
            &mut ctx,
        )?;
        for part in &parts {
            let part_bytes = exact_size(part, &mut ctx)?;
            assert!(
                part.len() == 1 || part_bytes < limit,
                "part of {} rows holds {part_bytes} bytes >= {limit}",
                part.len()
            );
        }
        let joined = ChunkedArray::try_new(parts, rows.dtype().clone())?.into_array();
        assert_arrays_eq!(joined, rows, &mut ctx);
        Ok(())
    }
}
