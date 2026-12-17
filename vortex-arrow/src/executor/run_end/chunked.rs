// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Run-end export of chunked arrays, one chunk at a time.

use std::sync::Arc;

use arrow_array::Array as _;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::ArrowNativeTypeOp;
use arrow_array::PrimitiveArray;
use arrow_array::RunArray;
use arrow_array::cast::AsArray;
use arrow_array::types::Int16Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_array::types::RunEndIndexType;
use arrow_buffer::ArrowNativeType;
use arrow_schema::ArrowError;
use arrow_schema::DataType;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;

use super::finish_run_end;
use super::ree_parts;
use crate::ArrowExport;
use crate::ArrowExportOptions;
use crate::executor::execute_arrow_naive;

/// Export a chunked array to a run-end type by exporting each chunk and concatenating the runs.
///
/// Arrays whose chunks are all canonical are handed back, since the flat export is no worse.
pub(super) fn export_chunked(
    array: ArrayRef,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowExport> {
    let exported = match array.as_opt::<Chunked>() {
        Some(chunked) => export_chunks(chunked, data_type, options, ctx)?,
        None => None,
    };
    Ok(match exported {
        Some(arrow) => ArrowExport::Exported(arrow),
        None => ArrowExport::Unsupported(array),
    })
}

fn export_chunks(
    chunked: ArrayView<'_, Chunked>,
    data_type: &DataType,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrowArrayRef>> {
    if chunked
        .iter_chunks()
        .all(|chunk| chunk.is::<AnyCanonical>())
    {
        return Ok(None);
    }
    let (ends_type, values_field) = ree_parts(data_type)?;

    let mut parts = chunked
        .non_empty_chunks()
        .map(|chunk| {
            let arrow = execute_arrow_naive(chunk.clone(), Some(data_type), options, ctx)?;
            finish_run_end(arrow, ends_type, values_field)
        })
        .collect::<VortexResult<Vec<_>>>()?;

    if parts.len() == 1 {
        return Ok(parts.pop());
    }
    let joined = match ends_type {
        DataType::Int16 => concat_runs::<Int16Type>(&parts, chunked.len()),
        DataType::Int32 => concat_runs::<Int32Type>(&parts, chunked.len()),
        DataType::Int64 => concat_runs::<Int64Type>(&parts, chunked.len()),
        _ => vortex_bail!("Unsupported run-end index type: {ends_type:?}"),
    }?;
    finish_run_end(joined, ends_type, values_field).map(Some)
}

fn concat_runs<R: RunEndIndexType>(
    parts: &[ArrowArrayRef],
    len: usize,
) -> VortexResult<ArrowArrayRef> {
    if R::Native::from_usize(len).is_none() {
        return Err(ArrowError::RunEndIndexOverflowError.into());
    }
    let runs: Vec<_> = parts.iter().map(|part| part.as_run::<R>()).collect();
    let capacity = runs
        .iter()
        .map(|run| {
            run.run_ends().get_end_physical_index() - run.run_ends().get_start_physical_index() + 1
        })
        .sum();
    let mut ends = BufferMut::<R::Native>::with_capacity(capacity);
    let mut values = Vec::with_capacity(runs.len());
    let mut base = 0;
    for run in runs {
        let buffer = run.run_ends();
        let physical =
            &buffer.values()[buffer.get_start_physical_index()..=buffer.get_end_physical_index()];
        let shift = R::Native::usize_as(base).sub_wrapping(R::Native::usize_as(buffer.offset()));
        // Only the final physical run can extend beyond the logical slice.
        ends.extend_trusted(
            physical[..physical.len() - 1]
                .iter()
                .map(|&end| end.add_wrapping(shift)),
        );
        ends.push(R::Native::usize_as(base + run.len()));
        values.push(run.values_slice());
        base += run.len();
    }
    let refs: Vec<_> = values.iter().map(|value| value.as_ref()).collect();
    let values = arrow_select::concat::concat(&refs)?;
    let ends = PrimitiveArray::<R>::new(ends.freeze().into_arrow_scalar_buffer(), None);
    Ok(Arc::new(RunArray::<R>::try_new(&ends, &values)?))
}
