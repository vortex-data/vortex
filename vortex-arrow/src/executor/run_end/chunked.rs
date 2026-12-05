// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::TryFromIntError;

use arrow_schema::DataType;
use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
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
use vortex_array::validity::Validity;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::ArrowRunEndExportable;
use super::execute_preserving_runs;
use super::run_end_range;
use super::without_slices;

#[cfg(test)]
mod tests;

pub(super) fn combine_runs(
    chunks: ChunkedArray,
    ends_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if !has_multirow_encoded_chunks(&chunks) {
        return chunks
            .into_array()
            .execute_until::<ArrowRunEndExportable>(ctx);
    }

    let max_end = match ends_type {
        DataType::Int16 => i16::MAX as u64,
        DataType::Int32 => i32::MAX as u64,
        DataType::Int64 => i64::MAX as u64,
        _ => vortex_bail!("Unsupported run-end index type: {:?}", ends_type),
    };
    vortex_ensure!(
        u64::try_from(chunks.len())? <= max_end,
        "Array length {} exceeds run-end index capacity",
        chunks.len()
    );

    let mut pending: Vec<_> = (0..chunks.nchunks())
        .rev()
        .map(|i| chunks.chunk(i).clone())
        .collect();
    let mut ends = BufferMut::<u64>::with_capacity_in(0, ctx.allocator().clone());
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
        let base = ends.last().copied().unwrap_or(0);
        if let Some(constant) = chunk.as_opt::<Constant>() {
            ends.push(base + u64::try_from(constant.len())?);
            values.reserve_exact(1);
            values.append_scalar(constant.scalar())?;
        } else if let Some(runs) = chunk.as_opt::<RunEnd>() {
            let physical_ends = runs.ends().clone().execute::<PrimitiveArray>(ctx)?;
            let range = match_each_unsigned_integer_ptype!(physical_ends.ptype(), |E| {
                append_ends::<E>(&physical_ends, runs.offset(), runs.len(), base, &mut ends)?
            });
            values.reserve_exact(range.len());
            runs.values()
                .slice(range)?
                .append_to_builder(values.as_mut(), ctx)?;
        } else {
            // Single-row runs retain arbitrary values without comparing or expanding neighboring runs.
            ends.extend_trusted((1..=u64::try_from(chunk.len())?).map(|end| base + end));
            values.reserve_exact(chunk.len());
            chunk.append_to_builder(values.as_mut(), ctx)?;
        }
    }
    Ok(RunEnd::try_new(
        PrimitiveArray::new(ends.freeze(), Validity::NonNullable).into_array(),
        values.finish(),
        ctx,
    )?
    .into_array())
}

fn has_multirow_encoded_chunks(chunks: &ChunkedArray) -> bool {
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

fn append_ends<E>(
    physical: &PrimitiveArray,
    offset: usize,
    len: usize,
    base: u64,
    ends: &mut BufferMut<u64>,
) -> VortexResult<std::ops::Range<usize>>
where
    E: UnsignedPType + TryFrom<usize, Error = TryFromIntError> + AsPrimitive<u64>,
{
    let length = E::try_from(len)?;
    let offset = E::try_from(offset)?;
    base.checked_add(length.as_())
        .ok_or_else(|| vortex_err!("Combined run end overflow"))?;
    let physical = physical.as_slice::<E>();
    let range = run_end_range(physical, offset, length);
    ends.extend_trusted(physical[range.clone()].iter().map(|&end| {
        let relative: u64 = (end - offset).min(length).as_();
        relative + base
    }));
    Ok(range)
}
