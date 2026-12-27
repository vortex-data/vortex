// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Merge all-null runs before the struct writer splits each batch into fields.
//!
//! The parent validity hides every child value, so batches can share a representative row
//! even when their physical fields differ. For visible rows we'd have to prove equality
//! across every field and batch before discarding any values.
//!
//! The default writer applies [`ConstantStrategy`] to individual columns after the split.
//! It stops looking for a constant at the first mismatch. A null run can start anywhere
//! in the stream, and merging it here saves work for the entire subtree.
//!
//! [`ConstantStrategy`]: crate::layouts::constant::ConstantStrategy

use std::future::poll_fn;

use async_stream::try_stream;
use futures::StreamExt;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_io::Backpressure;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::normalize::normalize_field;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

// Bound the rows a downstream writer might materialize at once, even for an all-null stream.
const MAX_NULL_RUN_ROWS: usize = 1024 * 1024;

fn supports_null_runs(dtype: &DType) -> bool {
    match dtype {
        DType::Struct(fields, _) => fields.fields().all(|field| supports_null_runs(&field)),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_) => true,
        _ => false,
    }
}

fn is_absent(chunk: &SequentialChunk) -> bool {
    // Merging needs the physical struct fields, including values hidden by the parent validity.
    // Keep ancestor masks intact, in particular for elements of null lists.
    chunk.definedness().all_true()
        && !chunk.array().is_empty()
        && chunk
            .array()
            .as_opt::<Struct>()
            .is_some_and(|array| array.struct_validity().definitely_all_null())
}

// Every row is hidden. Repeat a representative row after applying the same field normalization
// as the struct writer, so its choices for sparse integers, constants and nested validity survive.
fn merged_run(
    chunk: ArrayView<'_, Struct>,
    len: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let hidden = Mask::new_false(chunk.len());
    let children = chunk
        .iter_unmasked_fields()
        .map(|field| {
            let scalar = if field.is_host() {
                normalize_field(field.clone(), &hidden, ctx)?.execute_scalar(0, ctx)?
            } else {
                // The null parent hides every value, so we can skip reading device memory.
                Scalar::default_value(field.dtype())
            };
            Ok(ConstantArray::new(scalar, len).into_array())
        })
        .collect::<VortexResult<Vec<_>>>()?;
    StructArray::try_new_with_dtype(
        children,
        chunk.struct_fields().clone(),
        len,
        Validity::AllInvalid,
    )
    .map(IntoArray::into_array)
}

/// Combine consecutive absent batches before they are fanned out to the struct's descendants.
/// The most recent sequence orders the whole run, so earlier batches can release their positions.
pub(super) fn coalesce_null_structs(
    stream: SendableSequentialStream,
    backpressure: &Backpressure,
    session: &VortexSession,
) -> SendableSequentialStream {
    let dtype = stream.dtype();
    if !matches!(dtype, DType::Struct(_, Nullability::Nullable)) {
        return stream;
    }
    let dtype = dtype.clone();
    let session = session.clone();
    let backpressure = backpressure.clone();
    let chunks = try_stream! {
        let mut stream = stream.fuse();
        let mut supported = None;
        let mut lookahead = stream.next().await;
        while let Some(item) = lookahead.take() {
            let mut chunk = item?;
            let mut len = chunk.array().len();
            if len < MAX_NULL_RUN_ROWS
                && is_absent(&chunk)
                && *supported.get_or_insert_with(|| supports_null_runs(chunk.array().dtype()))
            {
                while len < MAX_NULL_RUN_ROWS {
                    // Walk the retained batch only if we actually suspend waiting for input.
                    let mut pending = None;
                    let next = poll_fn(|cx| {
                        let next = stream.poll_next_unpin(cx);
                        if next.is_pending() && pending.is_none() {
                            pending = Some(backpressure.reserve_pending(chunk.array().nbytes()));
                        }
                        next
                    }).await;
                    match next {
                        Some(Ok(next))
                            if next.array().len() <= MAX_NULL_RUN_ROWS - len && is_absent(&next) =>
                        {
                            len += next.array().len();
                            chunk = next;
                        }
                        other => {
                            lookahead = other;
                            break;
                        }
                    }
                }
                if len > chunk.array().len() {
                    let (id, array, _) = chunk.into_parts();
                    let array = merged_run(array.as_::<Struct>(), len, &mut session.create_execution_ctx())?;
                    chunk = SequentialChunk::fully_defined(id, array);
                }
            }
            // The first batch outside the run remains buffered until the next poll.
            let _pending = lookahead.as_ref().and_then(|item| item.as_ref().ok())
                .map(|next| backpressure.reserve_pending(next.array().nbytes()));
            yield chunk;
            if lookahead.is_none() {
                lookahead = stream.next().await;
            }
        }
    };
    SequentialStreamAdapter::new(dtype, chunks).sendable()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::FutureExt;
    use futures::StreamExt;
    use futures::TryStreamExt;
    use futures::stream;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::aggregate_fn::definedness::Definedness;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::buffer::BufferHandle;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::test_harness::DeviceBytes;
    use vortex_array::validity::Validity;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_io::Backpressure;
    use vortex_mask::Mask;

    use super::MAX_NULL_RUN_ROWS;
    use super::coalesce_null_structs;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::SESSION;

    #[tokio::test]
    async fn null_runs_preserve_absent_list_elements() -> VortexResult<()> {
        let array = StructArray::new(Default::default(), [], 2, Validity::AllInvalid).into_array();
        let mut ptr = SequenceId::root();
        let masks = Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?;
        let chunks = [
            Ok(SequentialChunk::fully_defined(ptr.advance(), array.clone())),
            SequentialChunk::try_new(ptr.advance(), array.clone(), masks.clone()),
            Ok(SequentialChunk::fully_defined(ptr.advance(), array.clone())),
        ];
        let input = SequentialStreamAdapter::new(array.dtype().clone(), stream::iter(chunks));
        let actual = coalesce_null_structs(input.sendable(), &Backpressure::new(), &SESSION)
            .map_ok(|chunk| chunk.into_parts().2)
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(
            actual,
            [Definedness::new_true(2), masks, Definedness::new_true(2)]
        );
        Ok(())
    }

    fn null_struct_with_device_field() -> VortexResult<ArrayRef> {
        let device = BufferHandle::new_device(Arc::new(DeviceBytes {
            bytes: ByteBuffer::copy_from([1u8, 2, 3]),
            fail_copy: true,
        }));
        let values = PrimitiveArray::from_buffer_handle(device, PType::U8, Validity::NonNullable);
        StructArray::try_from_iter_with_validity(
            [("value", values.into_array())],
            Validity::AllInvalid,
        )
        .map(IntoArray::into_array)
    }

    #[tokio::test]
    async fn flushes_null_run_at_eof_without_reading_device_fields() -> VortexResult<()> {
        let batch = null_struct_with_device_field()?;
        let dtype = batch.dtype().clone();
        let mut ptr = SequenceId::root();
        let chunks = [batch.clone(), batch]
            .map(|array| Ok(SequentialChunk::fully_defined(ptr.advance(), array)));
        let input = SequentialStreamAdapter::new(dtype.clone(), stream::iter(chunks)).sendable();
        let mut output = coalesce_null_structs(input, &Backpressure::new(), &SESSION);
        let merged = output.try_next().await?.expect("one merged batch");
        assert_eq!(merged.array().dtype(), &dtype);
        assert_eq!(merged.array().len(), 6);
        assert!(merged.array().validity()?.definitely_all_null());
        assert!(output.try_next().await?.is_none());
        Ok(())
    }

    #[test]
    fn ready_batches_need_no_reservation_and_pending_uses_device_lengths() -> VortexResult<()> {
        let batch = null_struct_with_device_field()?;
        let budget = Backpressure::new();
        let observed = budget.clone();
        let mut ptr = SequenceId::root();
        let chunks = [batch.clone(), batch.clone()]
            .map(|array| Ok(SequentialChunk::fully_defined(ptr.advance(), array)));
        let input = stream::iter(chunks)
            .inspect(move |_| assert_eq!(observed.pending_bytes(), 0))
            .chain(stream::pending());
        let input = SequentialStreamAdapter::new(batch.dtype().clone(), input).sendable();
        let mut output = coalesce_null_structs(input, &budget, &SESSION);
        for _ in 0..2 {
            assert!(output.next().now_or_never().is_none());
            assert_eq!(budget.pending_bytes(), batch.nbytes());
        }
        drop(output);
        assert_eq!(budget.pending_bytes(), 0);
        Ok(())
    }

    #[test]
    fn lookahead_counts_only_the_retained_batch() -> VortexResult<()> {
        let batch = |len: i32, validity| {
            let values = PrimitiveArray::from_iter(0..len).into_array();
            StructArray::try_from_iter_with_validity([("value", values)], validity)
                .map(IntoArray::into_array)
        };
        let first = batch(2, Validity::AllInvalid)?;
        let second = batch(3, Validity::AllInvalid)?;
        let visible = batch(4, Validity::AllValid)?;
        let mut ptr = SequenceId::root();
        let (tx, rx) = async_channel::unbounded();
        let mut push = |array| {
            let chunk = SequentialChunk::fully_defined(ptr.advance(), array);
            assert!(tx.try_send(Ok(chunk)).is_ok());
        };
        let input = SequentialStreamAdapter::new(first.dtype().clone(), rx).sendable();
        let budget = Backpressure::new();
        let mut output =
            coalesce_null_structs(input, &budget, &SESSION).map_ok(|chunk| chunk.array().len());

        for array in [first, second] {
            let bytes = array.nbytes();
            assert!(bytes > 0);
            push(array);
            assert!(output.next().now_or_never().is_none());
            assert_eq!(budget.pending_bytes(), bytes);
        }

        let bytes = visible.nbytes();
        push(visible);
        let merged = output
            .try_next()
            .now_or_never()
            .expect("run ends at a visible batch")?;
        assert_eq!(merged, Some(5));
        assert_eq!(budget.pending_bytes(), bytes);
        let next = output
            .try_next()
            .now_or_never()
            .expect("visible batch is ready")?;
        assert_eq!(next, Some(4));
        assert_eq!(budget.pending_bytes(), 0);
        Ok(())
    }

    #[test]
    fn unsupported_null_struct_does_not_wait_for_lookahead() -> VortexResult<()> {
        let list = Scalar::list(DType::Null, vec![], Nullability::NonNullable);
        let batch = StructArray::try_from_iter_with_validity(
            [("items", ConstantArray::new(list, 2).into_array())],
            Validity::AllInvalid,
        )?
        .into_array();
        let dtype = batch.dtype().clone();
        let chunk = SequentialChunk::fully_defined(SequenceId::root().advance(), batch.clone());
        let input = stream::iter([Ok(chunk)]).chain(stream::pending());
        let input = SequentialStreamAdapter::new(dtype, input).sendable();
        let output = coalesce_null_structs(input, &Backpressure::new(), &SESSION)
            .try_next()
            .now_or_never()
            .expect("unsupported batches must pass through immediately")?
            .expect("expected the first batch");
        assert_eq!(output.array().len(), batch.len());
        Ok(())
    }

    #[test]
    fn null_runs_flush_at_the_row_limit_while_input_is_pending() -> VortexResult<()> {
        let limit = MAX_NULL_RUN_ROWS;
        let batches = [limit - 1, 2, limit - 2].map(|len| {
            StructArray::new(Default::default(), [], len, Validity::AllInvalid).into_array()
        });
        let dtype = batches[0].dtype().clone();
        let mut ptr = SequenceId::root();
        let input = stream::iter(
            batches.map(|batch| Ok(SequentialChunk::fully_defined(ptr.advance(), batch))),
        );
        let input = SequentialStreamAdapter::new(dtype, input.chain(stream::pending())).sendable();
        let lengths = coalesce_null_structs(input, &Backpressure::new(), &SESSION)
            .map_ok(|chunk| chunk.array().len())
            .take(2)
            .try_collect::<Vec<_>>()
            .now_or_never()
            .expect("a full run must not wait for another batch")?;
        assert_eq!(lengths, [limit - 1, limit]);
        Ok(())
    }
}
