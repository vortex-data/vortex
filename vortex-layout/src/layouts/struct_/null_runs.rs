// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use async_stream::try_stream;
use futures::StreamExt;
use futures::pin_mut;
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
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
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
            let field = normalize_field(field.clone(), &hidden, ctx)?;
            let scalar = field.execute_scalar(0, ctx)?;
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
    session: &VortexSession,
) -> SendableSequentialStream {
    let dtype = stream.dtype();
    if !matches!(dtype, DType::Struct(_, Nullability::Nullable)) {
        return stream;
    }
    let dtype = dtype.clone();
    let session = session.clone();
    let chunks = try_stream! {
        let stream = stream.peekable();
        pin_mut!(stream);
        let mut supported = None;
        while let Some(item) = stream.next().await {
            let mut chunk = item?;
            let mut len = chunk.array().len();
            if len < MAX_NULL_RUN_ROWS
                && is_absent(&chunk)
                && *supported.get_or_insert_with(|| supports_null_runs(chunk.array().dtype()))
            {
                while len < MAX_NULL_RUN_ROWS
                    && let Some(next) = stream.as_mut().next_if(|item| {
                        item.as_ref().is_ok_and(|next| {
                            next.array().len() <= MAX_NULL_RUN_ROWS - len && is_absent(next)
                        })
                    }).await
                {
                    chunk = next?;
                    len += chunk.array().len();
                }
                if len > chunk.array().len() {
                    let (id, array, _) = chunk.into_parts();
                    let array = merged_run(array.as_::<Struct>(), len, &mut session.create_execution_ctx())?;
                    chunk = SequentialChunk::fully_defined(id, array);
                }
            }
            yield chunk;
        }
    };
    SequentialStreamAdapter::new(dtype, chunks).sendable()
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;
    use futures::StreamExt;
    use futures::TryStreamExt;
    use futures::stream;
    use vortex_array::IntoArray;
    use vortex_array::aggregate_fn::definedness::Definedness;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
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
        let actual = coalesce_null_structs(input.sendable(), &SESSION)
            .map_ok(|chunk| chunk.into_parts().2)
            .try_collect::<Vec<_>>()
            .await?;
        assert_eq!(
            actual,
            [Definedness::new_true(2), masks, Definedness::new_true(2)]
        );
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
        let output = coalesce_null_structs(input, &SESSION)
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
        let lengths = coalesce_null_structs(input, &SESSION)
            .map_ok(|chunk| chunk.array().len())
            .take(2)
            .try_collect::<Vec<_>>()
            .now_or_never()
            .expect("a full run must not wait for another batch")?;
        assert_eq!(lengths, [limit - 1, limit]);
        Ok(())
    }
}
