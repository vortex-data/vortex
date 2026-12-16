// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Run-end export of chunked arrays, one chunk at a time.

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_schema::DataType;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_error::VortexResult;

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
    let refs: Vec<_> = parts.iter().map(|part| part.as_ref()).collect();
    Ok(Some(arrow_select::concat::concat(&refs)?))
}
