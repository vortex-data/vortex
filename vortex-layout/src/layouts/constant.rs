// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Detects whole-column constants before repartitioning can split them across blocks.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use futures::stream;
use smallvec::SmallVec;
use vortex_aggregates::is_constant::constant_row;
use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::is_constant::supports_is_constant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::RepeatedArray;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::layouts::compressed::CompressorPlugin;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Writes a constant column as a single chunk.
///
/// Splitting a constant column into blocks would store the same value and zone map in each block.
/// For a wide list, even reading that value as a scalar can allocate thousands of child scalars.
///
/// The strategy keeps one non-null nested row in array form. If every chunk matches, it writes
/// the row as the only value of a [`DictArray`]. On a mismatch, the child strategy gets the
/// matching prefix as a [`RepeatedArray`], then the mismatched chunk and the rest of the stream.
/// Flat values and nulls use a [`ConstantArray`] in both cases. If the required encoding is
/// disallowed, the child strategy writes the column instead.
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

    /// Compresses the one non-null nested row before writing a constant column. By default the
    /// strategy stores that row as is. The child strategy handles compression on a mismatch.
    pub fn with_compressor(mut self, compressor: Arc<dyn CompressorPlugin>) -> Self {
        self.compressor = Some(compressor);
        self
    }

    fn allows_nested_dict(&self, ctx: &LayoutWriterContext) -> bool {
        ctx.array_ctx().permits(&Dict.id())
            && self
                .compressor
                .as_deref()
                .is_none_or(CompressorPlugin::allows_nested_dict)
    }
}

/// The constant prefix of the stream. Each chunk can have a different definedness mask even
/// when the stored values match.
struct ConstantRun {
    /// The sequence ID of the most recent chunk in the run.
    sequence_id: SequenceId,
    value: RunValue,
    defined: SmallVec<[Definedness; 1]>,
}

enum RunValue {
    Scalar(Scalar),
    /// One non-null nested row, which may share buffers with its source chunk.
    Row(ArrayRef),
}

impl RunValue {
    fn from_chunk(
        chunk: &ArrayRef,
        allow_nested_dict: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Self>> {
        if chunk.dtype().is_nested() {
            if !allow_nested_dict {
                return Ok(chunk
                    .all_invalid(ctx)?
                    .then(|| Self::Scalar(Scalar::null(chunk.dtype().clone()))));
            }

            let Some(row) = constant_row(chunk, ctx)? else {
                return Ok(None);
            };

            if row.is_invalid(0, ctx)? {
                return Ok(Some(Self::Scalar(Scalar::null(chunk.dtype().clone()))));
            }

            return Ok(Some(Self::Row(row)));
        }

        if !is_constant(chunk, ctx)? {
            return Ok(None);
        }

        let value = match chunk.as_constant() {
            Some(scalar) => scalar.clone(),
            None => chunk.execute_scalar(0, ctx)?,
        };
        Ok(Some(Self::Scalar(value)))
    }

    fn matches(&self, other: &Self, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => Ok(a == b),
            (Self::Row(a), Self::Row(b)) => all_non_distinct(a, b, ctx),
            _ => Ok(false),
        }
    }
}

impl ConstantRun {
    fn extend(&mut self, sequence_id: SequenceId, defined: Definedness) {
        self.sequence_id = sequence_id;

        // Coalesce fully defined chunks so a long run needs only one row count.
        match self.defined.last_mut() {
            Some(last) if last.all_true() && defined.all_true() => {
                *last = Definedness::new_true(last.len() + defined.len());
            }
            _ => self.defined.push(defined),
        }
    }

    fn replay(self) -> VortexResult<SequentialChunk> {
        self.into_item(|row, len| Ok(RepeatedArray::try_new(row, len)?.into_array()))
    }

    fn into_item(
        self,
        repeat_row: impl FnOnce(ArrayRef, usize) -> VortexResult<ArrayRef>,
    ) -> VortexResult<SequentialChunk> {
        let defined = match self.defined.as_slice() {
            [defined] => defined.clone(),
            _ => Definedness::concat(self.defined.iter())?,
        };
        let array = match self.value {
            RunValue::Scalar(value) => ConstantArray::new(value, defined.len()).into_array(),
            RunValue::Row(row) => repeat_row(row, defined.len())?,
        };

        SequentialChunk::try_new(self.sequence_id, array, defined)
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

        if !supports_is_constant(&dtype) || !ctx.array_ctx().permits(&Constant.id()) {
            return self
                .child
                .write_stream(ctx, segment_sink, stream, eof, session)
                .await;
        }

        let allow_nested_dict = dtype.is_nested() && self.allows_nested_dict(&ctx);
        let mut exec_ctx = session.create_execution_ctx();
        let mut run: Option<ConstantRun> = None;
        let mut mismatch = None;

        while let Some(item) = stream.next().await {
            let (sequence_id, chunk, defined) = item?.into_parts();

            if chunk.is_empty() {
                continue;
            }

            let Some(value) = RunValue::from_chunk(&chunk, allow_nested_dict, &mut exec_ctx)?
            else {
                mismatch = Some((sequence_id, chunk, defined));
                break;
            };

            match run.as_mut() {
                None => {
                    run = Some(ConstantRun {
                        sequence_id,
                        value,
                        defined: SmallVec::from_buf([defined]),
                    });
                }
                Some(current) if current.value.matches(&value, &mut exec_ctx)? => {
                    current.extend(sequence_id, defined);
                }
                Some(_) => {
                    mismatch = Some((sequence_id, chunk, defined));
                    break;
                }
            }

            ctx.backpressure().record_constant(chunk.nbytes());
        }

        let Some((sequence_id, chunk, defined)) = mismatch else {
            let Some(run) = run else {
                return self
                    .child
                    .write_stream(ctx, segment_sink, stream, eof, session)
                    .await;
            };

            let item = run.into_item(|row, len| {
                let row = match &self.compressor {
                    Some(compressor) => compressor.compress_chunk(&row, &mut exec_ctx)?,
                    None => row,
                };
                Ok(DictArray::repeat(row, len)?.into_array())
            })?;
            let constant_stream =
                SequentialStreamAdapter::new(dtype, stream::iter([Ok(item)])).sendable();

            return self
                .constant
                .write_stream(ctx, segment_sink, constant_stream, eof, session)
                .await;
        };

        // The loop consumed the mismatched chunk too. Put it back after the constant prefix.
        let prefix = run
            .map(ConstantRun::replay)
            .into_iter()
            .chain([SequentialChunk::try_new(sequence_id, chunk, defined)]);
        let replayed =
            SequentialStreamAdapter::new(dtype, stream::iter(prefix).chain(stream)).sendable();

        self.child
            .write_stream(ctx, segment_sink, replayed, eof, session)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::Arc;

    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::Primitive;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Repeated;
    use vortex_array::arrays::Struct;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::repeated::RepeatedArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::registry::CachedId;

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

    #[test]
    fn nested_prefix_replays_one_repeated_row() -> VortexResult<()> {
        let mut sequence = SequenceId::root();
        let row = FixedSizeListArray::try_new(repeated(42, 2), 2, Validity::NonNullable, 1)?;
        let mut run = ConstantRun {
            sequence_id: sequence.advance(),
            value: RunValue::Row(row.into_array()),
            defined: SmallVec::from_buf([Definedness::new_true(BLOCK_LEN)]),
        };
        run.extend(sequence.advance(), Definedness::new_true(2));

        let (id, array, defined) = run.replay()?.into_parts();
        let mut expected = SequenceId::root();
        drop(expected.advance());
        assert_eq!(id, expected.advance());
        assert_eq!(defined, Definedness::new_true(BLOCK_LEN + 2));
        assert_eq!(array.len(), BLOCK_LEN + 2);
        assert_eq!(array.as_::<Repeated>().child().len(), 1);
        Ok(())
    }

    #[test]
    fn constant_run_preserves_definedness_across_chunks() -> VortexResult<()> {
        let mut sequence = SequenceId::root();
        let mut run = ConstantRun {
            sequence_id: sequence.advance(),
            value: RunValue::Scalar(Scalar::from(42i64)),
            defined: SmallVec::from_buf([Definedness::new_true(2)]),
        };
        run.extend(sequence.advance(), Definedness::new_true(1));
        run.extend(
            sequence.advance(),
            Definedness::try_new(Mask::new_true(1), Mask::new_false(1))?,
        );
        run.extend(
            sequence.advance(),
            Definedness::try_new(Mask::new_false(2), Mask::new_true(2))?,
        );
        run.extend(
            sequence.advance(),
            Definedness::try_new(Mask::new_true(2), Mask::from_iter([true, false]))?,
        );

        let (_, array, defined) = run.replay()?.into_parts();
        assert_eq!(array.len(), 8);
        assert_eq!(
            defined,
            Definedness::try_new(
                Mask::from_iter([true, true, true, true, false, false, true, true]),
                Mask::from_iter([true, true, true, false, true, true, true, false]),
            )?
        );
        Ok(())
    }

    /// Writes `chunks` with a [`ConstantStrategy`] in front of an 8K row repartition, reads the
    /// layout back, and checks that it holds the same rows.
    fn round_trip(chunks: Vec<ArrayRef>, dtype: DType) -> VortexResult<LayoutRef> {
        round_trip_with(chunks, dtype, ArrayContext::empty(), None)
    }

    fn round_trip_with(
        chunks: Vec<ArrayRef>,
        dtype: DType,
        array_ctx: ArrayContext,
        compressor: Option<Arc<dyn CompressorPlugin>>,
    ) -> VortexResult<LayoutRef> {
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
        let mut strategy = ConstantStrategy::new(child, FlatLayoutStrategy::default());
        if let Some(compressor) = compressor {
            strategy = strategy.with_compressor(compressor);
        }

        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let layout = strategy
                .write_stream(
                    array_ctx.into(),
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

    #[test]
    fn nested_constants_respect_writer_and_compressor_restrictions() -> VortexResult<()> {
        let chunk = StructArray::from_fields(&[("x", repeated(7, BLOCK_LEN))])?.into_array();
        let chunks = vec![chunk.clone(), chunk.clone()];
        let dtype = chunk.dtype().clone();
        let allowed = [Constant.id(), Struct.id(), Primitive.id()];
        let ctx = ArrayContext::empty().with_allowed_ids(allowed.into_iter().collect());

        let layout = round_trip_with(chunks.clone(), dtype.clone(), ctx, None)?;
        assert!(layout.is::<Chunked>());

        let cuda = BtrBlocksCompressorBuilder::empty()
            .only_cuda_compatible()
            .build();
        let layout = round_trip_with(chunks, dtype, ArrayContext::empty(), Some(Arc::new(cuda)))?;
        assert!(layout.is::<Chunked>());

        Ok(())
    }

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
    fn test_lists_of_opaque_values_round_trip() -> VortexResult<()> {
        static ID: CachedId = CachedId::new("test.opaque");
        let dtype = ForeignExtDType::from_parts(*ID, vec![], i64_dtype())?;
        let elements = ExtensionArray::new(dtype, buffer![1i64, 2].into_array());
        let lists = ListArray::try_new(
            elements.into_array(),
            buffer![0u32, 1, 2].into_array(),
            Validity::NonNullable,
            &mut SESSION.create_execution_ctx(),
        )?
        .into_array();
        let dtype = lists.dtype().clone();

        round_trip(vec![lists], dtype)?;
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
