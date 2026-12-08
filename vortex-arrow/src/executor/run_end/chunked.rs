// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::TryFromIntError;
use std::sync::Arc;

use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::RunArray;
use arrow_array::types::Int16Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_array::types::RunEndIndexType;
use arrow_buffer::ArrowNativeType;
use arrow_schema::DataType;
use arrow_schema::Field;
use num_traits::AsPrimitive;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Masked;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::runend::RunEndArrayExt;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::Alignment;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;

use super::execute_preserving_runs;
use super::run_end_range;
use super::without_slices;
use crate::ArrowExportOptions;
use crate::ExecuteArrowExt;

#[cfg(test)]
mod tests;

pub(super) fn combine_runs(
    chunks: ChunkedArray,
    ends_type: &DataType,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    match ends_type {
        DataType::Int16 => combine_runs_with_index::<Int16Type>(chunks, values_field, options, ctx),
        DataType::Int32 => combine_runs_with_index::<Int32Type>(chunks, values_field, options, ctx),
        DataType::Int64 => combine_runs_with_index::<Int64Type>(chunks, values_field, options, ctx),
        _ => vortex_bail!("Unsupported run-end index type: {:?}", ends_type),
    }
}

fn combine_runs_with_index<R: RunEndIndexType>(
    chunks: ChunkedArray,
    values_field: &Field,
    options: &ArrowExportOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrowArrayRef> {
    R::Native::from_usize(chunks.len()).ok_or_else(|| {
        vortex_err!(
            "Array length {} exceeds run-end index capacity",
            chunks.len()
        )
    })?;
    let mut pending: Vec<_> = (0..chunks.nchunks())
        .rev()
        .map(|i| chunks.chunk(i).clone())
        .collect();
    let mut ends = BufferMut::<R::Native>::empty_aligned_in(
        Alignment::of::<R::Native>(),
        ctx.allocator().clone(),
    );
    let mut values = builder_with_capacity_in(chunks.dtype(), 0, ctx.allocator());
    while let Some(chunk) = pending.pop() {
        if chunk.is_empty() {
            continue;
        }
        let chunk = execute_preserving_runs(chunk, ctx)?;
        if let Some(nested) = chunk.as_opt::<Chunked>() {
            pending.extend((0..nested.nchunks()).rev().map(|i| nested.chunk(i).clone()));
            continue;
        }
        let base = ends.last().map_or(0, |end| end.as_usize());
        if let Some(constant) = chunk.as_opt::<Constant>() {
            ends.push(R::Native::usize_as(base + constant.len()));
            values.reserve_exact(1);
            values.append_scalar(constant.scalar())?;
        } else if let Some(runs) = chunk.as_opt::<RunEnd>() {
            let physical_ends = runs.ends().clone().execute::<PrimitiveArray>(ctx)?;
            let range = match_each_unsigned_integer_ptype!(physical_ends.ptype(), |E| {
                append_ends::<E, R>(&physical_ends, runs.offset(), runs.len(), base, &mut ends)?
            });
            values.reserve_exact(range.len());
            runs.values()
                .slice(range)?
                .append_to_builder(values.as_mut(), ctx)?;
        } else {
            // Single-row runs retain arbitrary values without comparing or expanding neighboring runs.
            ends.extend_trusted((1..=chunk.len()).map(|end| R::Native::usize_as(base + end)));
            values.reserve_exact(chunk.len());
            chunk.append_to_builder(values.as_mut(), ctx)?;
        }
    }
    let ends =
        arrow_array::PrimitiveArray::<R>::new(ends.freeze().into_arrow_scalar_buffer(), None);
    let values = values
        .finish()
        .execute_arrow_with_options(Some(values_field), options, ctx)?;
    Ok(Arc::new(RunArray::<R>::try_new(&ends, &values)?))
}

pub(super) fn has_multirow_encoded_chunks(chunks: &ChunkedArray) -> bool {
    let mut pending = Vec::new();
    let mut current = chunks.clone();
    loop {
        for chunk in current.non_empty_chunks() {
            if chunk.len() == 1 {
                continue;
            }
            let chunk = without_slices(chunk);
            if let Some(nested) = chunk.as_opt::<Chunked>() {
                pending.push(nested.into_owned());
            } else if chunk.is::<RunEnd>() || chunk.is::<Constant>() {
                return true;
            } else if let Some(masked) = chunk.as_opt::<Masked>()
                && masked.child().is::<Constant>()
                && masked
                    .validity_child()
                    .is_some_and(|validity| without_slices(validity).is::<RunEnd>())
            {
                return true;
            }
        }
        match pending.pop() {
            Some(next) => current = next,
            None => return false,
        }
    }
}

fn append_ends<E, R>(
    physical: &PrimitiveArray,
    offset: usize,
    len: usize,
    base: usize,
    ends: &mut BufferMut<R::Native>,
) -> VortexResult<std::ops::Range<usize>>
where
    E: UnsignedPType + TryFrom<usize, Error = TryFromIntError> + AsPrimitive<usize>,
    R: RunEndIndexType,
{
    let length = E::try_from(len)?;
    let offset = E::try_from(offset)?;
    base.checked_add(len)
        .ok_or_else(|| vortex_err!("Combined run end overflow"))?;
    let physical = physical.as_slice::<E>();
    let range = run_end_range(physical, offset, length);
    // The combined logical length fits R; narrow only after rebasing and clipping source ends.
    ends.extend_trusted(physical[range.clone()].iter().map(|&end| {
        let relative: usize = (end - offset).min(length).as_();
        R::Native::usize_as(relative + base)
    }));
    Ok(range)
}
