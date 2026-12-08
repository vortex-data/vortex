// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execute arrays into run-end form without decoding runs that their encodings already hold.

use std::ops::Range;

use num_traits::AsPrimitive;
use num_traits::WrappingAdd;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Masked;
use crate::arrays::PrimitiveArray;
use crate::arrays::RunEnd;
use crate::arrays::Slice;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::arrays::runend::RunEndArrayExt;
use crate::arrays::runend::RunEndArraySlotsExt;
use crate::arrays::runend::kernel::slice;
use crate::arrays::slice::SliceArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::NativePType;
use crate::dtype::UnsignedPType;
use crate::match_each_unsigned_integer_ptype;
use crate::matcher::Matcher;

/// Run-end and constant arrays, plus the encodings [`execute_runs`] can turn into them.
struct RunsInput;

impl Matcher for RunsInput {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<RunEnd>()
            || array.is::<Constant>()
            || array.is::<Chunked>()
            || array.is::<Masked>())
        .then_some(array)
    }
}

/// Executes `array` for a consumer that wants runs, such as a run-end encoded Arrow export.
///
/// Returns a [`RunEnd`] or [`Constant`] array when the encoding holds runs, and otherwise the
/// array executed as usual. Unlike plain execution this keeps runs that it would decode:
///
/// - `Masked(Constant(c), RunEnd(ends, valid))` becomes `RunEnd(ends, Masked(Constant(c), valid))`.
/// - Chunks concatenate into one [`RunEnd`] whose values are a [`ChunkedArray`] of each chunk's
///   visible run values. A chunk without runs contributes one run per row, unless no chunk of
///   more than one row has runs, in which case the executed chunks are returned unchanged.
///
/// This is opt-in rather than an execution kernel: decoding the run form of a masked constant is
/// slower than masking the constant directly when the caller wants flat data.
pub fn execute_runs(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let array = execute_chunk(array, ctx)?;
    match array.as_opt::<Chunked>() {
        Some(chunks) => concat_runs(&chunks.into_owned(), ctx),
        None => Ok(array),
    }
}

/// Executes a single array until it is run-end, constant or chunked.
fn execute_chunk(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let array = array.execute_until::<RunsInput>(ctx)?;
    if !array.is::<Masked>() {
        return Ok(array);
    }
    if let Some(runs) = masked_constant_runs(&array, ctx)? {
        return Ok(runs);
    }
    array.execute::<Canonical>(ctx).map(IntoArray::into_array)
}

/// Rewrites a masked constant whose validity is run-end encoded, possibly sliced, into runs.
fn masked_constant_runs(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let masked = array.as_::<Masked>();
    let (Some(constant), Some(validity)) =
        (masked.child().as_opt::<Constant>(), masked.validity_child())
    else {
        return Ok(None);
    };
    let validity = if let Some(sliced) = validity.as_opt::<Slice>()
        && let Some(runs) = sliced.child().as_opt::<RunEnd>()
    {
        slice(runs, sliced.slice_range().clone(), ctx)?
    } else if validity.is::<RunEnd>() {
        validity.clone()
    } else {
        return Ok(None);
    };
    let Some(runs) = validity.as_opt::<RunEnd>() else {
        // A single visible run slices to a constant validity, which masking reduces directly.
        return masked.child().clone().mask(validity).map(Some);
    };
    let values = ConstantArray::new(constant.scalar().clone(), runs.values().len())
        .into_array()
        .mask(runs.values().clone())?;
    // SAFETY: ends, offset and length come from a valid run-end array with as many values.
    Ok(Some(
        unsafe { RunEnd::new_unchecked(runs.ends().clone(), values, runs.offset(), runs.len()) }
            .into_array(),
    ))
}

fn concat_runs(chunks: &ChunkedArray, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let mut pending = chunks.chunks();
    pending.reverse();
    let mut executed = Vec::with_capacity(pending.len());
    let mut has_runs = false;
    while let Some(chunk) = pending.pop() {
        match chunk.len() {
            0 => continue,
            // A single row is one run whatever its encoding, so it needs no execution here.
            1 => {
                executed.push(chunk);
                continue;
            }
            _ => {}
        }
        let chunk = execute_chunk(chunk, ctx)?;
        if let Some(nested) = chunk.as_opt::<Chunked>() {
            pending.extend(nested.chunks().into_iter().rev());
            continue;
        }
        has_runs |= chunk.is::<RunEnd>() || chunk.is::<Constant>();
        executed.push(chunk);
    }
    let dtype = chunks.dtype().clone();
    if !has_runs {
        // SAFETY: execution preserves each chunk's dtype.
        return Ok(unsafe { ChunkedArray::new_unchecked(executed, dtype) }.into_array());
    }
    let (ends, values) = if u32::try_from(chunks.len()).is_ok() {
        rebase_runs::<u32>(executed, ctx)?
    } else {
        rebase_runs::<u64>(executed, ctx)?
    };
    // SAFETY: execution preserves each chunk's dtype.
    let values = unsafe { ChunkedArray::new_unchecked(values, dtype) }.into_array();
    // SAFETY: ends strictly increase to the total length, with one value per run.
    Ok(unsafe { RunEnd::new_unchecked(ends, values, 0, chunks.len()) }.into_array())
}

/// Concatenates the chunks' visible run ends, rebased onto the whole array, and their values.
///
/// The caller checks that the total length fits `O`, and every rebased end is at most that total.
fn rebase_runs<O: UnsignedPType + NativePType + WrappingAdd>(
    chunks: Vec<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Vec<ArrayRef>)>
where
    usize: AsPrimitive<O>,
    u8: AsPrimitive<O>,
    u16: AsPrimitive<O>,
    u32: AsPrimitive<O>,
    u64: AsPrimitive<O>,
{
    // A visible run covers at least one row, even when the source retains trailing ends.
    let capacity = chunks
        .iter()
        .map(|chunk| {
            if let Some(runs) = chunk.as_opt::<RunEnd>() {
                runs.ends().len().min(chunk.len())
            } else if chunk.is::<Constant>() {
                1
            } else {
                chunk.len()
            }
        })
        .sum();
    let mut ends = BufferMut::<O>::with_capacity(capacity);
    let mut values = Vec::with_capacity(chunks.len());
    let mut base = 0usize;
    for chunk in chunks {
        let len = chunk.len();
        if let Some(constant) = chunk.as_opt::<Constant>() {
            ends.push((base + len).as_());
            values.push(ConstantArray::new(constant.scalar().clone(), 1).into_array());
        } else if let Some(runs) = chunk.as_opt::<RunEnd>() {
            let physical = runs.ends().clone().execute::<PrimitiveArray>(ctx)?;
            let offset = runs.offset();
            let visible = match_each_unsigned_integer_ptype!(physical.ptype(), |E| {
                let physical = physical.as_slice::<E>();
                let visible = visible_runs(physical, offset, len);
                // Every visible end but the last lies within the chunk, so rebasing is one
                // wrapping add: the true result fits `O`, so modular arithmetic yields it.
                let shift: O = base.wrapping_sub(offset).as_();
                ends.extend_trusted(physical[visible.clone()].iter().map(|&end| {
                    let end: O = end.as_();
                    end.wrapping_add(&shift)
                }));
                visible
            });
            // The last visible run reaches the end of the chunk, where it is clipped.
            if let Some(last) = ends.last_mut() {
                *last = (base + len).as_();
            }
            values.push(runs.values().slice(visible)?);
        } else {
            ends.extend_trusted((base + 1..=base + len).map(AsPrimitive::as_));
            values.push(chunk);
        }
        base += len;
    }
    Ok((ends.freeze().into_array(), values))
}

/// The runs that cover `offset..offset + len`.
fn visible_runs<E: UnsignedPType>(ends: &[E], offset: usize, len: usize) -> Range<usize> {
    let end_of = |e: &E| -> usize { e.as_() };
    // A run ending at the offset contributes no rows, and runs after the first that reaches the
    // end would duplicate the clipped end.
    let start = ends.partition_point(|e| end_of(e) <= offset);
    let stop = start + ends[start..].partition_point(|e| end_of(e) - offset < len);
    start..(stop + 1).min(ends.len())
}
