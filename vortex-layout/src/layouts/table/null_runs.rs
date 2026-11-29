// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use async_stream::try_stream;
use futures::StreamExt;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;

use crate::sequence::SendableSequentialStream;
use crate::sequence::SequenceId;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

// Bound the rows a downstream writer might materialize at once, even for an all-null stream.
pub(super) const MAX_NULL_RUN_ROWS: usize = 1024 * 1024;

// Keep nested structs valid behind a missing parent. Their validity then compresses to a
// constant when the same descendants are always present in visible rows.
fn hidden_value(dtype: &DType) -> Option<Scalar> {
    match dtype {
        DType::Struct(fields, _) => {
            let children = fields
                .fields()
                .map(|d| hidden_value(&d))
                .collect::<Option<Vec<_>>>()?;
            Some(Scalar::struct_(dtype.clone(), children))
        }
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_) => Some(Scalar::default_value(dtype)),
        _ => None,
    }
}

/// Combine consecutive absent batches before they are fanned out to the struct's descendants.
/// The most recent sequence orders the whole run, so earlier batches can release their positions.
pub(super) fn coalesce_null_structs(
    mut stream: SendableSequentialStream,
) -> SendableSequentialStream {
    let DType::Struct(fields, Nullability::Nullable) = stream.dtype() else {
        return stream;
    };
    let fields = fields.clone();
    let dtype = stream.dtype().clone();
    let Some(fillers) = fields
        .fields()
        .map(|d| hidden_value(&d))
        .collect::<Option<Vec<_>>>()
    else {
        return stream;
    };
    let nulls = move |len| {
        let children = fillers
            .iter()
            .cloned()
            .map(|scalar| ConstantArray::new(scalar, len).into_array());
        StructArray::try_new_with_dtype(children, fields.clone(), len, Validity::AllInvalid)
            .map(IntoArray::into_array)
    };
    let chunks = try_stream! {
        let mut pending: Option<(SequenceId, usize)> = None;
        while let Some(item) = stream.next().await {
            let (id, chunk) = item?;
            let absent = chunk.len() < MAX_NULL_RUN_ROWS
                && chunk.as_opt::<Struct>().is_some_and(|array| array.struct_validity().definitely_all_null());
            if let Some((last, len)) = pending.take() {
                if absent && chunk.len() <= MAX_NULL_RUN_ROWS - len {
                    pending = Some((id, len + chunk.len()));
                    continue;
                }
                yield (last, nulls(len)?);
            }
            if absent {
                pending = Some((id, chunk.len()));
            } else {
                yield (id, chunk);
            }
        }
        if let Some((id, len)) = pending {
            yield (id, nulls(len)?);
        }
    };
    SequentialStreamAdapter::new(dtype, chunks).sendable()
}
