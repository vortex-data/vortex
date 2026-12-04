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
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::Slice;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
use vortex_array::arrays::runend::RunEndArrayExt;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::arrays::slice::SliceArraySlotsExt;
use vortex_array::builders::builder_with_capacity_in;
use vortex_array::dtype::UnsignedPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::ArrowRunEndChunks;
use super::ArrowRunEndExportable;
use super::relative_run_ends;

#[cfg(test)]
mod tests;

pub(super) fn combine_runs(
    chunks: ChunkedArray,
    ends_type: &DataType,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // Check encodings before execution so a late flat chunk cannot trigger speculative decoding.
    if !all_chunks_preserve_runs(&chunks) {
        return chunks
            .into_array()
            .execute_until::<ArrowRunEndExportable>(ctx);
    }

    let mut pending: Vec<_> = (0..chunks.nchunks())
        .rev()
        .map(|i| chunks.chunk(i).clone())
        .collect();
    let mut resolved = Vec::with_capacity(chunks.nchunks());
    while let Some(chunk) = pending.pop() {
        if chunk.is_empty() {
            continue;
        }
        let chunk = chunk.execute_until::<ArrowRunEndChunks>(ctx)?;
        if let Some(nested) = chunk.as_opt::<Chunked>() {
            pending.extend((0..nested.nchunks()).rev().map(|i| nested.chunk(i).clone()));
        } else {
            let encoded = chunk.is::<RunEnd>() || chunk.is::<Constant>();
            resolved.push(chunk);
            if !encoded {
                // Reuse executed chunks on fallback; do not decode them again or discard a builder.
                resolved.extend(pending.into_iter().rev());
                return ChunkedArray::try_new(resolved, chunks.dtype().clone())?
                    .into_array()
                    .execute_until::<ArrowRunEndExportable>(ctx);
            }
        }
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

    let mut ends = Vec::with_capacity(resolved.len());
    let mut values = builder_with_capacity_in(chunks.dtype(), resolved.len(), ctx.allocator());
    for chunk in resolved {
        let base = ends.last().copied().unwrap_or(0);
        if let Some(constant) = chunk.as_opt::<Constant>() {
            ends.push(base + u64::try_from(constant.len())?);
            values.append_scalar(constant.scalar())?;
        } else {
            let runs = chunk.as_::<RunEnd>();
            let physical_ends = runs.ends().clone().execute::<PrimitiveArray>(ctx)?;
            let range = match_each_unsigned_integer_ptype!(physical_ends.ptype(), |E| {
                append_ends::<E>(&physical_ends, runs.offset(), runs.len(), base, &mut ends)?
            });
            runs.values()
                .slice(range)?
                .append_to_builder(values.as_mut(), ctx)?;
        }
    }
    Ok(RunEnd::try_new(
        PrimitiveArray::from_iter(ends).into_array(),
        values.finish(),
        ctx,
    )?
    .into_array())
}

fn all_chunks_preserve_runs(chunks: &ChunkedArray) -> bool {
    let mut pending = Vec::new();
    let mut current = chunks.clone();
    loop {
        for chunk in current.non_empty_chunks() {
            let chunk = without_slices(chunk);
            if let Some(nested) = chunk.as_opt::<Chunked>() {
                pending.push(nested.into_owned());
            } else if !chunk.is::<RunEnd>() && !chunk.is::<Constant>() {
                let Some(masked) = chunk.as_opt::<Masked>() else {
                    return false;
                };
                if !masked.child().is::<Constant>()
                    || !masked
                        .validity_child()
                        .is_some_and(|validity| without_slices(validity).is::<RunEnd>())
                {
                    return false;
                }
            }
        }
        match pending.pop() {
            Some(next) => current = next,
            None => return true,
        }
    }
}

fn without_slices(mut array: &ArrayRef) -> &ArrayRef {
    while let Some(slice) = array.as_opt::<Slice>() {
        array = slice.child();
    }
    array
}

fn append_ends<E>(
    physical: &PrimitiveArray,
    offset: usize,
    len: usize,
    base: u64,
    ends: &mut Vec<u64>,
) -> VortexResult<std::ops::Range<usize>>
where
    E: UnsignedPType + TryFrom<usize, Error = TryFromIntError> + AsPrimitive<u64>,
{
    let (range, relative) = relative_run_ends::<E>(physical, offset, len)?;
    for &end in relative.as_::<Primitive>().as_slice::<E>() {
        ends.push(
            base.checked_add(end.as_())
                .ok_or_else(|| vortex_err!("Combined run end overflow"))?,
        );
    }
    Ok(range)
}
