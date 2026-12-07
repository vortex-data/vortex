// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Detect columns whose values are all the same and write them as one constant chunk.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use futures::stream;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::aggregate_fn::fns::is_constant::is_constant;
use vortex_array::aggregate_fn::fns::is_constant::supports_is_constant;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use self::representative::Representative;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::layouts::compressed::CompressorPlugin;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

mod representative;

/// A strategy that writes a column with one value in all rows as a single constant chunk.
///
/// Downstream strategies split a stream into blocks by row count and by uncompressed size. For a
/// constant column, each block compresses to the same constant, so these splits only add chunks,
/// segments and zone maps that have no use.
///
/// This strategy reads chunks while they all hold the same value. If the stream ends in this
/// state, it writes one chunk with the `constant` strategy. A dictionary can repeat one nested
/// row while preserving the encodings of its children. If a different value appears, the `child` strategy
/// receives the accumulated prefix followed by the remaining rows.
///
/// While it reads, the strategy keeps only the sequence ID of the most recent chunk. It drops the
/// earlier IDs, so that other columns can continue to write their segments.
#[derive(Clone)]
pub struct ConstantStrategy {
    child: Arc<dyn LayoutStrategy>,
    constant: Arc<dyn LayoutStrategy>,
    compressor: Option<Arc<dyn CompressorPlugin>>,
}

impl ConstantStrategy {
    /// Create a strategy that writes constant columns with `constant` and all other columns with
    /// `child`.
    pub fn new<C: LayoutStrategy, K: LayoutStrategy>(child: C, constant: K) -> Self {
        Self {
            child: Arc::new(child),
            constant: Arc::new(constant),
            compressor: None,
        }
    }

    /// Compress the children of a nested representative using the file writer's compressor.
    pub fn with_compressor(mut self, compressor: Arc<dyn CompressorPlugin>) -> Self {
        self.compressor = Some(compressor);
        self
    }
}

/// The rows read so far, which all hold the same value.
struct ConstantRun {
    /// The sequence ID of the most recent chunk in the run.
    sequence_id: SequenceId,
    value: Representative,
    len: usize,
}

impl ConstantRun {
    fn matches(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        let row = self.value.row();
        if !chunk.dtype().is_nested()
            && let Some(scalar) = row.as_constant()
        {
            return match chunk.as_constant() {
                Some(other) => Ok(scalar == other),
                None => Ok(scalar == &chunk.execute_scalar(0, ctx)?),
            };
        }
        all_non_distinct(row, &chunk.slice(0..1)?, ctx)
    }

    fn into_item(self) -> VortexResult<(SequenceId, ArrayRef)> {
        Ok((self.sequence_id, self.value.repeat(self.len)?))
    }
}

#[async_trait]
impl LayoutStrategy for ConstantStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        mut stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();

        if !supports_is_constant(&dtype) {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let mut exec_ctx = session.create_execution_ctx();
        let mut run: Option<ConstantRun> = None;
        let mut mismatch = None;

        while let Some(item) = stream.next().await {
            let (sequence_id, chunk) = item?;

            // An empty chunk adds no rows. Drop its sequence ID now.
            if chunk.is_empty() {
                continue;
            }

            if !is_constant(&chunk, &mut exec_ctx)? {
                mismatch = Some((sequence_id, chunk));
                break;
            }

            if let Some(current) = run.as_mut() {
                if !current.matches(&chunk, &mut exec_ctx)? {
                    mismatch = Some((sequence_id, chunk));
                    break;
                }
                // Dropping the previous ID lets other columns write through this prefix.
                current.sequence_id = sequence_id;
                current.len = current
                    .len
                    .checked_add(chunk.len())
                    .ok_or_else(|| vortex_err!("constant column length exceeds usize"))?;
            } else {
                run = Some(ConstantRun {
                    sequence_id,
                    value: Representative::from_chunk(
                        &chunk,
                        self.compressor.as_deref(),
                        &mut exec_ctx,
                        ctx.array_ctx(),
                    )?,
                    len: chunk.len(),
                });
            }
            ctx.backpressure()
                .record_constant(input_buffer_bytes(&chunk));
        }

        let prefix = run.map(ConstantRun::into_item).transpose()?;
        if mismatch.is_none()
            && let Some(item) = prefix
        {
            let stream = SequentialStreamAdapter::new(dtype, stream::iter([Ok(item)])).sendable();
            return self
                .constant
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let replay = prefix.into_iter().chain(mismatch).map(Ok);
        let replayed =
            SequentialStreamAdapter::new(dtype, stream::iter(replay).chain(stream)).sendable();
        self.child
            .write_stream(ctx, segment_sink, replayed, eof, session)
            .await
    }
}

// Constant scalars synthesize their protobuf buffer on demand. Only count buffers already
// present in the input when estimating how many bytes the writer eliminated.
fn input_buffer_bytes(chunk: &ArrayRef) -> u64 {
    chunk
        .depth_first_traversal()
        .filter(|array| array.as_constant().is_none())
        .flat_map(|array| array.buffer_handles())
        .map(|buffer| buffer.len() as u64)
        .sum()
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::Arc;

    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;

    use super::*;
    use crate::layouts::chunked::Chunked;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::segments::TestSegments;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::SESSION;
    use crate::test::new_session;

    const BLOCK_LEN: usize = 8192;

    /// Writes `chunks` with a [`ConstantStrategy`] in front of an 8K row repartition, reads the
    /// layout back, and checks that it holds the same rows.
    fn round_trip(chunks: Vec<ArrayRef>, dtype: DType) -> VortexResult<LayoutRef> {
        let array = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let child = RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: BLOCK_LEN,
                block_size_target: None,
                canonicalize: false,
            },
        );
        let strategy = ConstantStrategy::new(child, FlatLayoutStrategy::default());

        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.clone().to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(usize::try_from(layout.row_count())?),
                )?
                .await?;

            let mut exec_ctx = SESSION.create_execution_ctx();
            assert_arrays_eq!(result, array, &mut exec_ctx);

            Ok(layout)
        })
    }

    fn i64_dtype() -> DType {
        DType::Primitive(PType::I64, NonNullable)
    }

    fn repeated(value: i64, len: usize) -> ArrayRef {
        PrimitiveArray::from_iter(iter::repeat_n(value, len)).into_array()
    }

    #[test]
    fn constant_chunks_become_one_flat_layout() -> VortexResult<()> {
        let chunks = (0..10).map(|_| repeated(7, BLOCK_LEN)).collect();

        let layout = round_trip(chunks, i64_dtype())?;

        assert!(layout.is::<Flat>());
        assert_eq!(layout.row_count(), 10 * BLOCK_LEN as u64);
        Ok(())
    }

    #[test]
    fn constant_array_is_not_split() -> VortexResult<()> {
        let chunks = vec![ConstantArray::new(42i64, 100 * BLOCK_LEN).into_array()];

        let layout = round_trip(chunks, i64_dtype())?;

        assert!(layout.is::<Flat>());
        Ok(())
    }

    #[test]
    fn all_null_column_becomes_one_flat_layout() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I64, Nullable);
        let chunks = (0..3)
            .map(|_| ConstantArray::new(Scalar::null(dtype.clone()), BLOCK_LEN).into_array())
            .collect();

        let layout = round_trip(chunks, dtype)?;

        assert!(layout.is::<Flat>());
        Ok(())
    }

    #[test]
    fn empty_chunks_do_not_break_a_constant_run() -> VortexResult<()> {
        let chunks = vec![
            repeated(5, BLOCK_LEN),
            repeated(5, 0),
            ConstantArray::new(5i64, BLOCK_LEN).into_array(),
        ];

        let layout = round_trip(chunks, i64_dtype())?;

        assert!(layout.is::<Flat>());
        Ok(())
    }

    #[test]
    fn non_constant_chunk_replays_constant_prefix() -> VortexResult<()> {
        let chunks = vec![
            ConstantArray::new(1i64, BLOCK_LEN).into_array(),
            repeated(1, BLOCK_LEN),
            PrimitiveArray::from_iter((0..BLOCK_LEN as i64).map(|i| i % 3)).into_array(),
            ConstantArray::new(1i64, BLOCK_LEN).into_array(),
        ];

        let layout = round_trip(chunks, i64_dtype())?;

        assert!(layout.is::<Chunked>());
        assert_eq!(layout.nchildren(), 4);
        Ok(())
    }

    #[test]
    fn different_constant_values_use_child() -> VortexResult<()> {
        let chunks = vec![
            ConstantArray::new(1i64, BLOCK_LEN).into_array(),
            ConstantArray::new(2i64, BLOCK_LEN).into_array(),
        ];

        let layout = round_trip(chunks, i64_dtype())?;

        assert!(layout.is::<Chunked>());
        assert_eq!(layout.nchildren(), 2);
        Ok(())
    }

    #[test]
    fn empty_stream_uses_child() -> VortexResult<()> {
        let layout = round_trip(vec![], i64_dtype())?;

        assert_eq!(layout.row_count(), 0);
        Ok(())
    }

    /// Struct fields are checked with [`is_constant`] on each field, which supports fixed-size
    /// binary even though list elements of that type cannot be compared yet.
    #[test]
    fn constant_struct_of_fixed_size_binary_becomes_one_flat_layout() -> VortexResult<()> {
        let chunk = || -> VortexResult<ArrayRef> {
            let ids = FixedSizeBinaryArray::from_iter(iter::repeat_n([7u8; 16], BLOCK_LEN), 16);
            Ok(StructArray::from_fields(&[("id", ids.into_array())])?.into_array())
        };
        let dtype = chunk()?.dtype().clone();

        let layout = round_trip(vec![chunk()?, chunk()?], dtype)?;

        assert!(layout.is::<Flat>());
        Ok(())
    }

    #[test]
    fn nested_variant_skips_constant_detection() -> VortexResult<()> {
        let elements = ConstantArray::new(Scalar::variant(Scalar::primitive(1i32, NonNullable)), 2)
            .into_array();
        let fsl = FixedSizeListArray::try_new(elements, 1, Validity::NonNullable, 2)?.into_array();
        let dtype = fsl.dtype().clone();
        let array = ChunkedArray::try_new(vec![fsl.clone(), fsl], dtype.clone())?.into_array();

        let strategy = ConstantStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
        );

        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments,
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
        })?;

        assert!(layout.is::<Chunked>());
        assert_eq!(layout.dtype(), &dtype);
        assert_eq!(layout.row_count(), 4);
        Ok(())
    }
}
