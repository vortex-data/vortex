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
pub(super) const MAX_NULL_RUN_ROWS: usize = 1024 * 1024;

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
    use futures::stream;
    use vortex_array::IntoArray;
    use vortex_array::arrays::ConstantArray;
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
    fn full_null_run_is_ready_while_input_is_pending() -> VortexResult<()> {
        let absent = |len| {
            StructArray::try_from_iter_with_validity(
                [("value", ConstantArray::new(0i32, len))],
                Validity::AllInvalid,
            )
            .map(IntoArray::into_array)
        };
        let first = absent(MAX_NULL_RUN_ROWS - 1)?;
        let dtype = first.dtype().clone();
        let mut ptr = SequenceId::root();
        let input = [first, absent(1)?].map(|batch| Ok((ptr.advance(), batch)));
        let input = stream::iter(input).chain(stream::pending());
        let mut output = coalesce_null_structs(
            SequentialStreamAdapter::new(dtype, input).sendable(),
            &SESSION,
        );
        let (_, full) = output
            .next()
            .now_or_never()
            .expect("full run should be ready")
            .expect("expected a batch")?;
        assert_eq!(full.len(), MAX_NULL_RUN_ROWS);
        Ok(())
    }
}
