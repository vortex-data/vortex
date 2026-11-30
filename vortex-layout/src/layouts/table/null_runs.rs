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

use crate::layouts::struct_::normalize_field;
use crate::sequence::SendableSequentialStream;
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

fn is_absent(chunk: &ArrayRef) -> bool {
    // Merging needs the physical struct fields, including values hidden by the parent validity.
    !chunk.is_empty()
        && chunk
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
    if !matches!(dtype, DType::Struct(_, Nullability::Nullable)) || !supports_null_runs(dtype) {
        return stream;
    }
    let dtype = dtype.clone();
    let session = session.clone();
    let chunks = try_stream! {
        let stream = stream.peekable();
        pin_mut!(stream);
        while let Some(item) = stream.next().await {
            let (mut id, mut chunk) = item?;
            let mut len = chunk.len();
            if is_absent(&chunk) {
                while len < MAX_NULL_RUN_ROWS
                    && let Some(next) = stream.as_mut().next_if(|item| {
                        item.as_ref().is_ok_and(|(_, next)| {
                            next.len() <= MAX_NULL_RUN_ROWS - len && is_absent(next)
                        })
                    }).await
                {
                    (id, chunk) = next?;
                    len += chunk.len();
                }
                if len > chunk.len() {
                    chunk = merged_run(chunk.as_::<Struct>(), len, &mut session.create_execution_ctx())?;
                }
            }
            yield (id, chunk);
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
    use vortex_array::arrays::StructArray;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;

    use super::MAX_NULL_RUN_ROWS;
    use super::coalesce_null_structs;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::SESSION;

    #[test]
    fn null_runs_flush_at_the_row_limit_while_input_is_pending() -> VortexResult<()> {
        let limit = MAX_NULL_RUN_ROWS;
        let batches = [limit - 1, 2, limit - 2].map(|len| {
            StructArray::new(Default::default(), [], len, Validity::AllInvalid).into_array()
        });
        let dtype = batches[0].dtype().clone();
        let mut ptr = SequenceId::root();
        let input = stream::iter(batches.map(|batch| Ok((ptr.advance(), batch))));
        let input = SequentialStreamAdapter::new(dtype, input.chain(stream::pending())).sendable();
        let lengths = coalesce_null_structs(input, &SESSION)
            .map_ok(|(_, batch)| batch.len())
            .take(2)
            .try_collect::<Vec<_>>()
            .now_or_never()
            .expect("a full run must not wait for another batch")?;
        assert_eq!(lengths, [limit - 1, limit]);
        Ok(())
    }
}
