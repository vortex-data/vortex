// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Detect columns whose values are all the same and write them as one constant chunk.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt as _;
use futures::stream;
use smallvec::SmallVec;
use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::is_constant::supports_is_constant;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_mask::Mask;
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

/// A strategy that writes a column with one value in all rows as a single constant chunk.
///
/// Downstream strategies split a stream into blocks by row count and by uncompressed size. For a
/// constant column, each block compresses to the same constant, so these splits only add chunks,
/// segments and zone maps that have no use.
///
/// This strategy reads chunks while they all hold the same value. If the stream ends in this
/// state, it writes one chunk with the `constant` strategy: a [`ConstantArray`] for non-nested or
/// null values, or a [`DictArray`] with constant `0u64` codes wrapping one (optionally compressed)
/// row for valid nested values. If a chunk holds a different value, it gives the stream to the
/// `child` strategy, with the constant prefix first.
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

    /// Compress a constant nested column's single repeated row with `compressor` before passing it
    /// to the `constant` strategy.
    pub fn with_compressor<C: CompressorPlugin>(mut self, compressor: C) -> Self {
        self.compressor = Some(Arc::new(compressor));
        self
    }
}

/// The repeated value of a constant run.
enum ConstantValue {
    /// A non-nested constant scalar value.
    Scalar(Scalar),
    /// An all-null nested value of the given data type.
    NullNested(DType),
    /// A valid, compacted single-row nested array (`row.len() == 1`, row 0 is valid).
    NestedRow(ArrayRef),
}

impl ConstantValue {
    fn from_chunk(chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        if !chunk.dtype().is_nested() {
            let scalar = match chunk.as_constant() {
                Some(scalar) => scalar.clone(),
                None => chunk.execute_scalar(0, ctx)?,
            };

            return Ok(Self::Scalar(scalar));
        }

        if !chunk.is_valid(0, ctx)? {
            return Ok(Self::NullNested(chunk.dtype().clone()));
        }

        // Compact and detach row 0's buffers so the first input chunk's backing allocations are
        // not pinned while streaming.
        let row = compact_and_detach(chunk.slice(0..1)?, ctx)?;

        Ok(Self::NestedRow(row))
    }

    fn matches(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        match self {
            Self::Scalar(scalar) => {
                let other = match chunk.as_constant() {
                    Some(other) => other.clone(),
                    None => chunk.execute_scalar(0, ctx)?,
                };

                Ok(*scalar == other)
            }
            Self::NullNested(_) => Ok(!chunk.is_valid(0, ctx)?),
            Self::NestedRow(row) => {
                if !chunk.is_valid(0, ctx)? {
                    return Ok(false);
                }

                all_non_distinct(row, &chunk.slice(0..1)?, ctx)
            }
        }
    }

    fn repeat(
        self,
        len: usize,
        compressor: Option<&dyn CompressorPlugin>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        debug_assert!(len > 0);

        let row = match self {
            Self::Scalar(scalar) => return Ok(ConstantArray::new(scalar, len).into_array()),
            Self::NullNested(dtype) => {
                return Ok(ConstantArray::new(Scalar::null(dtype), len).into_array());
            }
            Self::NestedRow(row) => row,
        };

        let row = match compressor {
            Some(compressor) => compress_single_row(row, compressor, ctx)?,
            None => row,
        };

        if len == 1 {
            return Ok(row);
        }

        if let Some(constant) = row.as_constant() {
            return Ok(ConstantArray::new(constant.clone(), len).into_array());
        }

        let codes =
            ConstantArray::new(Scalar::primitive(0u64, Nullability::NonNullable), len).into_array();
        Ok(DictArray::try_new(codes, row)?.into_array())
    }
}

/// Controls whether `compact_and_detach_inner` filters hidden child positions under partially
/// valid `Struct` and `FixedSizeList` parents before evaluating them.
#[derive(Clone, Copy)]
enum HiddenChildren {
    /// Filter out hidden child positions before evaluating so lazy expressions under null slots
    /// are never executed.
    Filter,
    /// Children have already been filtered and materialized; skip re-filtering to avoid redundant
    /// work and infinite recursion on scattered arrays.
    AlreadyDefined,
}

/// Recursively canonicalizes, compacts, and copies host buffers into fresh allocations so a
/// retained representative does not pin the first input chunk's backing buffers.
///
/// All-invalid subtrees collapse to a null [`ConstantArray`] before canonicalizing, and partially
/// valid `Struct` and `FixedSizeList` parents filter out hidden child entries before recursing, so
/// lazy expressions under null slots are not evaluated.
fn compact_and_detach(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    compact_and_detach_inner(array, HiddenChildren::Filter, ctx)
}

fn compact_and_detach_inner(
    array: ArrayRef,
    hidden_children: HiddenChildren,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if !array.is_empty() && array.dtype().is_nullable() && array.all_invalid(ctx)? {
        return Ok(
            ConstantArray::new(Scalar::null(array.dtype().clone()), array.len()).into_array(),
        );
    }

    let canonical = match array.execute::<Canonical>(ctx)? {
        // `MakeExactWithEmptyNulls` trims leading and trailing excess even on sliced views that
        // are already zero-copy-to-list, drops interior gaps, and empties elements under nulls.
        // Skip re-compacting on `AlreadyDefined` arrays (for example, after scattering row 0 into
        // undefined slots) so views keep sharing their already-detached buffers without amplifying
        // elements across null parent positions.
        Canonical::List(list_view) if matches!(hidden_children, HiddenChildren::Filter) => {
            list_view
                .rebuild(ListViewRebuildMode::MakeExactWithEmptyNulls, ctx)?
                .into_array()
        }
        // `MapArray` stores its entries as a `ListView` slot; recursing below rebuilds it with
        // `MakeExactWithEmptyNulls` when filtering.
        Canonical::Map(map) => map.into_array(),
        Canonical::Struct(struct_array) if matches!(hidden_children, HiddenChildren::Filter) => {
            if let Some(detached) = detach_partially_valid_struct(&struct_array, ctx)? {
                return Ok(detached);
            }

            struct_array.into_array()
        }
        Canonical::FixedSizeList(fsl_array)
            if matches!(hidden_children, HiddenChildren::Filter) =>
        {
            if let Some(detached) = detach_partially_valid_fsl(&fsl_array, ctx)? {
                return Ok(detached);
            }

            fsl_array.into_array()
        }
        other if matches!(hidden_children, HiddenChildren::Filter) => {
            other.compact(ctx)?.into_array()
        }
        other => other.into_array(),
    };

    let slots = canonical
        .slots()
        .iter()
        .map(|slot| {
            slot.as_ref()
                .map(|child| compact_and_detach_inner(child.clone(), hidden_children, ctx))
                .transpose()
        })
        .collect::<VortexResult<Vec<_>>>()?;

    let buffers = canonical
        .buffer_handles()
        .into_iter()
        .map(|handle| {
            let alignment = handle.alignment();
            let host = handle.try_into_host_sync()?;
            Ok(BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                host.as_slice(),
                alignment,
            )))
        })
        .collect::<VortexResult<Vec<_>>>()?;

    // SAFETY: `slots` preserves each slot's presence, dtype, and length because
    // `compact_and_detach_inner` returns a logically equivalent array for every present slot.
    let with_slots = unsafe { canonical.with_slots(slots.into())? };

    // SAFETY: `buffers` preserves each buffer's exact byte contents and alignment via
    // `ByteBuffer::copy_from_aligned`.
    unsafe { with_slots.with_buffers(buffers) }
}

/// Detaches a partially valid `StructArray` by filtering each field to the struct's valid rows
/// before evaluation. Returns `None` when the struct has no nulls.
fn detach_partially_valid_struct(
    struct_array: &StructArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let validity = struct_array.struct_validity();
    let valid = validity.execute_mask(struct_array.len(), ctx)?;
    if valid.all_true() {
        return Ok(None);
    }

    let fields = struct_array
        .iter_unmasked_fields()
        .map(|field| compact_and_detach_defined(field.clone(), &valid, ctx))
        .collect::<VortexResult<Vec<_>>>()?;
    let validity = detach_validity(&validity, ctx)?;

    Ok(Some(
        StructArray::try_new_with_dtype(
            fields,
            struct_array.struct_fields().clone(),
            struct_array.len(),
            validity,
        )?
        .into_array(),
    ))
}

/// Detaches a partially valid `FixedSizeListArray` by filtering its elements to valid list slots
/// before evaluation. Returns `None` when the list has no nulls.
fn detach_partially_valid_fsl(
    fsl_array: &FixedSizeListArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let validity = fsl_array.validity()?;
    let valid = validity.execute_mask(fsl_array.len(), ctx)?;
    if valid.all_true() {
        return Ok(None);
    }

    let list_size = fsl_array.list_size();
    let elements = if list_size == 0 {
        compact_and_detach_inner(
            fsl_array.elements().clone(),
            HiddenChildren::AlreadyDefined,
            ctx,
        )?
    } else {
        let elem_valid = expand_mask(&valid, list_size as usize);
        compact_and_detach_defined(fsl_array.elements().clone(), &elem_valid, ctx)?
    };
    let validity = detach_validity(&validity, ctx)?;

    Ok(Some(
        FixedSizeListArray::try_new(elements, list_size, validity, fsl_array.len())?.into_array(),
    ))
}

/// Evaluates and detaches only `defined` positions of `child`, then scatters them back to
/// `defined.len()`. Undefined positions take `None` for nullable children and index `0` for
/// non-nullable children so the child's physical dtype (including `NonNullable`) is preserved.
fn compact_and_detach_defined(
    child: ArrayRef,
    defined: &Mask,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let filtered = child.filter(defined.clone())?;
    let detached = compact_and_detach_inner(filtered, HiddenChildren::Filter, ctx)?;

    let mut next_valid = 0u64;
    let indices = if child.dtype().is_nullable() {
        PrimitiveArray::from_option_iter((0..defined.len()).map(|i| {
            defined.value(i).then(|| {
                let idx = next_valid;
                next_valid += 1;
                idx
            })
        }))
        .into_array()
    } else {
        PrimitiveArray::from_iter((0..defined.len()).map(|i| {
            if defined.value(i) {
                let idx = next_valid;
                next_valid += 1;
                idx
            } else {
                0
            }
        }))
        .into_array()
    };

    let restored = detached.take(indices)?;

    compact_and_detach_inner(restored, HiddenChildren::AlreadyDefined, ctx)
}

/// Detaches any backing buffer owned by `validity`.
fn detach_validity(validity: &Validity, ctx: &mut ExecutionCtx) -> VortexResult<Validity> {
    match validity {
        Validity::Array(array) => Ok(Validity::Array(compact_and_detach_inner(
            array.clone(),
            HiddenChildren::AlreadyDefined,
            ctx,
        )?)),
        other => Ok(other.clone()),
    }
}

/// Repeats each bit of `mask` `factor` times to expand a list-level mask to element positions.
fn expand_mask(mask: &Mask, factor: usize) -> Mask {
    Mask::from_iter((0..mask.len()).flat_map(|i| std::iter::repeat_n(mask.value(i), factor)))
}

/// Compresses a single nested row with `compressor` and checks that dtype and length are
/// preserved.
fn compress_single_row(
    row: ArrayRef,
    compressor: &dyn CompressorPlugin,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let compressed = compressor.compress_chunk(&row, ctx)?;
    vortex_ensure_eq!(
        compressed.dtype(),
        row.dtype(),
        "Compression changed the data type."
    );
    vortex_ensure_eq!(
        compressed.len(),
        row.len(),
        "Compression changed the number of values."
    );

    Ok(compressed)
}

/// The rows read so far, which all hold the same value.
struct ConstantRun {
    /// The sequence ID of the most recent chunk in the run.
    sequence_id: SequenceId,
    value: ConstantValue,
    defined: SmallVec<[Definedness; 1]>,
}

impl ConstantRun {
    fn extend(&mut self, sequence_id: SequenceId, defined: Definedness) {
        self.sequence_id = sequence_id;
        // Adjacent fully defined chunks need only a row count.
        match self.defined.last_mut() {
            Some(last) if last.all_true() && defined.all_true() => {
                *last = Definedness::new_true(last.len() + defined.len());
            }
            _ => self.defined.push(defined),
        }
    }

    fn into_item(
        self,
        compressor: Option<&dyn CompressorPlugin>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<SequentialChunk> {
        let defined = match self.defined.as_slice() {
            [defined] => defined.clone(),
            _ => Definedness::concat(self.defined.iter())?,
        };
        let array = self.value.repeat(defined.len(), compressor, ctx)?;
        SequentialChunk::try_new(self.sequence_id, array, defined)
    }
}

/// Returns the payload bytes of `chunk` without triggering Protobuf serialization on nested
/// [`Constant`] scalars.
fn input_buffer_bytes(chunk: &ArrayRef) -> u64 {
    chunk
        .depth_first_traversal()
        .map(|node| {
            if node.is::<Constant>() {
                if node.dtype().is_nested() {
                    0
                } else {
                    node.nbytes()
                }
            } else {
                node.buffer_handles()
                    .iter()
                    .map(|buf| buf.len() as u64)
                    .sum::<u64>()
            }
        })
        .sum()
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
            let (sequence_id, chunk, defined) = item?.into_parts();

            // An empty chunk adds no rows. Drop its sequence ID now.
            if chunk.is_empty() {
                continue;
            }

            if !is_constant(&chunk, &mut exec_ctx)? {
                mismatch = Some((sequence_id, chunk, defined));
                break;
            }

            match run.as_mut() {
                None => {
                    let value = ConstantValue::from_chunk(&chunk, &mut exec_ctx)?;
                    ctx.backpressure()
                        .record_constant(input_buffer_bytes(&chunk));
                    run = Some(ConstantRun {
                        sequence_id,
                        value,
                        defined: SmallVec::from_buf([defined]),
                    });
                }
                Some(current) if current.value.matches(&chunk, &mut exec_ctx)? => {
                    ctx.backpressure()
                        .record_constant(input_buffer_bytes(&chunk));
                    // Replacing the sequence ID drops the earlier one.
                    current.extend(sequence_id, defined);
                }
                Some(_) => {
                    mismatch = Some((sequence_id, chunk, defined));
                    break;
                }
            }
        }

        let Some((sequence_id, chunk, defined)) = mismatch else {
            // The stream ended, and all of its rows hold the same value.
            let Some(run) = run else {
                return self
                    .child
                    .write_stream(ctx, segment_sink, stream, eof, session)
                    .await;
            };

            let item = run.into_item(self.compressor.as_deref(), &mut exec_ctx);
            let constant_stream =
                SequentialStreamAdapter::new(dtype, stream::iter([item])).sendable();

            return self
                .constant
                .write_stream(ctx, segment_sink, constant_stream, eof, session)
                .await;
        };

        // The column is not constant. The child gets the rows read so far, then the rest of the
        // stream.
        let prefix = run
            .map(|run| run.into_item(None, &mut exec_ctx))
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
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::arrays::FixedSizeList;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListView;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
    use vortex_array::arrays::listview::ListViewArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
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
    use vortex_mask::Mask;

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
    fn constant_run_preserves_definedness_across_chunks() -> VortexResult<()> {
        let mut sequence = SequenceId::root();
        let mut exec_ctx = SESSION.create_execution_ctx();
        let mut run = ConstantRun {
            sequence_id: sequence.advance(),
            value: ConstantValue::Scalar(Scalar::from(42i64)),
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

        let (_, array, defined) = run.into_item(None, &mut exec_ctx)?.into_parts();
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

    #[test]
    fn constant_value_nested_row_matches_and_repeats() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let make_fsl = |vals: [u32; 2], validity: Validity| -> VortexResult<ArrayRef> {
            let elements = PrimitiveArray::from_iter([vals[0], vals[1], vals[0], vals[1]]);
            Ok(FixedSizeListArray::try_new(elements.into_array(), 2, validity, 2)?.into_array())
        };

        let chunk = make_fsl([1, 2], Validity::AllValid)?;
        let same = make_fsl([1, 2], Validity::AllValid)?;
        let different = make_fsl([1, 3], Validity::AllValid)?;
        let null_chunk = make_fsl([1, 2], Validity::AllInvalid)?;

        let value = ConstantValue::from_chunk(&chunk, &mut ctx)?;
        assert!(matches!(value, ConstantValue::NestedRow(_)));
        if let ConstantValue::NestedRow(row) = &value {
            let chunk_ptr = chunk.as_::<FixedSizeList>().elements().buffer_handles()[0]
                .as_host()
                .as_ptr();
            let row_ptr = row.as_::<FixedSizeList>().elements().buffer_handles()[0]
                .as_host()
                .as_ptr();
            assert_ne!(row_ptr, chunk_ptr);
        }
        assert!(value.matches(&same, &mut ctx)?);
        assert!(!value.matches(&different, &mut ctx)?);
        assert!(!value.matches(&null_chunk, &mut ctx)?);

        let repeated = value.repeat(5, None, &mut ctx)?;
        assert!(repeated.is::<Dict>());
        assert_eq!(repeated.len(), 5);

        let single = ConstantValue::from_chunk(&chunk, &mut ctx)?.repeat(1, None, &mut ctx)?;
        assert!(!single.is::<Dict>());
        assert_eq!(single.len(), 1);

        let null_value = ConstantValue::from_chunk(&null_chunk, &mut ctx)?;
        assert!(matches!(null_value, ConstantValue::NullNested(_)));
        assert!(null_value.matches(&null_chunk, &mut ctx)?);
        assert!(!null_value.matches(&chunk, &mut ctx)?);

        let repeated_null = null_value.repeat(4, None, &mut ctx)?;
        assert!(repeated_null.is::<Constant>());
        assert_eq!(repeated_null.len(), 4);

        let empty_elements = FixedSizeListArray::try_new(
            PrimitiveArray::empty::<u32>(NonNullable).into_array(),
            0,
            Validity::AllValid,
            2,
        )?
        .into_array();
        assert!(matches!(
            ConstantValue::from_chunk(&empty_elements, &mut ctx)?,
            ConstantValue::NestedRow(_)
        ));

        let constant_bytes =
            ConstantArray::new(Scalar::binary(vec![7u8; 256], NonNullable), 10).into_array();
        assert_eq!(input_buffer_bytes(&constant_bytes), constant_bytes.nbytes());
        assert_eq!(input_buffer_bytes(&repeated_null), 0);

        Ok(())
    }

    #[test]
    fn compact_and_detach_trims_sliced_packed_list_view() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_lists = 1_000u32;
        let elements = PrimitiveArray::from_iter(vec![7u32; num_lists as usize]).into_array();
        let offsets = PrimitiveArray::from_iter(0..num_lists).into_array();
        let sizes = PrimitiveArray::from_iter(vec![1u32; num_lists as usize]).into_array();
        let packed =
            ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx)?
                .rebuild(ListViewRebuildMode::MakeZeroCopyToList, &mut ctx)?;
        assert!(packed.is_zero_copy_to_list());

        let sliced = packed.into_array().slice(0..1)?;
        let detached = compact_and_detach(sliced.clone(), &mut ctx)?;
        assert_eq!(detached.as_::<ListView>().elements().len(), 1);
        assert_arrays_eq!(detached, sliced, &mut ctx);

        Ok(())
    }

    #[test]
    fn compact_and_detach_skips_lazy_cast_under_null_struct_in_fsl() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let lazy_field = PrimitiveArray::from_iter([1i64, 1000i64])
            .into_array()
            .cast(DType::Primitive(PType::I8, NonNullable))?;
        let struct_validity = Validity::Array(BoolArray::from_iter([true, false]).into_array());
        let structs =
            StructArray::try_new(["x"].into(), vec![lazy_field], 2, struct_validity)?.into_array();
        let fsl = FixedSizeListArray::try_new(structs, 2, Validity::NonNullable, 1)?.into_array();

        let detached = compact_and_detach(fsl, &mut ctx)?;

        let expected_structs = StructArray::try_new(
            ["x"].into(),
            vec![PrimitiveArray::from_iter([1i8, 0i8]).into_array()],
            2,
            Validity::Array(BoolArray::from_iter([true, false]).into_array()),
        )?
        .into_array();
        let expected = FixedSizeListArray::try_new(expected_structs, 2, Validity::NonNullable, 1)?
            .into_array();
        assert_eq!(detached.dtype(), expected.dtype());
        assert_arrays_eq!(detached, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn compact_and_detach_does_not_amplify_list_view_under_null_structs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_slots = 100usize;
        let list_len = 1_000u32;
        let elements = PrimitiveArray::from_iter(0u32..list_len).into_array();
        let mut offsets = vec![0u32; num_slots];
        let mut sizes = vec![0u32; num_slots];
        offsets[0] = 0;
        sizes[0] = list_len;
        let items = ListViewArray::try_new(
            elements,
            PrimitiveArray::from_iter(offsets).into_array(),
            PrimitiveArray::from_iter(sizes).into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?
        .into_array();

        let validity =
            Validity::Array(BoolArray::from_iter((0..num_slots).map(|i| i == 0)).into_array());
        let structs =
            StructArray::try_new(["items"].into(), vec![items], num_slots, validity)?.into_array();
        let fsl = FixedSizeListArray::try_new(
            structs,
            u32::try_from(num_slots)?,
            Validity::NonNullable,
            1,
        )?
        .into_array();

        let detached = compact_and_detach(fsl.clone(), &mut ctx)?;
        let detached_fsl = detached.as_::<FixedSizeList>();
        let detached_structs = detached_fsl
            .elements()
            .as_::<vortex_array::arrays::Struct>();
        let detached_items = detached_structs.unmasked_field(0);
        assert_eq!(
            detached_items.as_::<ListView>().elements().len(),
            list_len as usize
        );
        assert_arrays_eq!(detached, fsl, &mut ctx);

        Ok(())
    }

    #[test]
    fn constant_strategy_skips_lazy_cast_under_null_struct_in_fsl() -> VortexResult<()> {
        let make_chunk = || -> VortexResult<ArrayRef> {
            let lazy_field = PrimitiveArray::from_iter([1i64, 1000i64, 1i64, 1000i64])
                .into_array()
                .cast(DType::Primitive(PType::I8, NonNullable))?;
            let struct_validity =
                Validity::Array(BoolArray::from_iter([true, false, true, false]).into_array());
            let structs = StructArray::try_new(["x"].into(), vec![lazy_field], 4, struct_validity)?
                .into_array();
            Ok(FixedSizeListArray::try_new(structs, 2, Validity::NonNullable, 2)?.into_array())
        };

        let chunk1 = make_chunk()?;
        let chunk2 = make_chunk()?;
        let dtype = chunk1.dtype().clone();
        let input = ChunkedArray::try_new(vec![chunk1, chunk2], dtype)?.into_array();

        let strategy = ConstantStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
        );

        let result = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    input.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            assert!(layout.is::<Flat>());

            let reader = layout.new_reader("".into(), segments, &SESSION, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(usize::try_from(layout.row_count())?),
                )?
                .await
        })?;

        let expected_structs = StructArray::try_new(
            ["x"].into(),
            vec![PrimitiveArray::from_iter([1i8, 0, 1, 0, 1, 0, 1, 0]).into_array()],
            8,
            Validity::Array(
                BoolArray::from_iter([true, false, true, false, true, false, true, false])
                    .into_array(),
            ),
        )?
        .into_array();
        let expected = FixedSizeListArray::try_new(expected_structs, 2, Validity::NonNullable, 4)?
            .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        assert_arrays_eq!(result, expected, &mut ctx);

        Ok(())
    }
}
