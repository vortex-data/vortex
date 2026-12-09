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
use crate::arrays::masked::MaskedArrayExt;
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
use crate::scalar::Scalar;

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

/// Rewrites a masked constant whose validity is constant or run-end encoded (possibly sliced)
/// into a [`Constant`] or [`RunEnd`] array.
fn masked_constant_runs(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let masked = array.as_::<Masked>();
    if masked.masked_validity().definitely_all_null() {
        return Ok(Some(
            ConstantArray::new(Scalar::null(masked.dtype().as_nullable()), masked.len())
                .into_array(),
        ));
    }
    let Some(constant) = masked.child().as_opt::<Constant>() else {
        return Ok(None);
    };
    let Some(validity) = masked.validity_child() else {
        // `Validity::AllValid`: keep the constant with nullable dtype.
        return Ok(Some(
            ConstantArray::new(constant.scalar().clone().into_nullable(), constant.len())
                .into_array(),
        ));
    };
    let validity = if let Some(sliced) = validity.as_opt::<Slice>()
        && let Some(runs) = sliced.child().as_opt::<RunEnd>()
    {
        slice(runs, sliced.slice_range().clone(), ctx)?
    } else if validity.is::<RunEnd>() || validity.is::<Constant>() {
        validity.clone()
    } else {
        return Ok(None);
    };
    if let Some(const_validity) = validity.as_opt::<Constant>() {
        // Constant validity (including a single visible run after slicing) reduces directly.
        let scalar = if const_validity.scalar().as_bool().value().unwrap_or(false) {
            constant.scalar().clone().into_nullable()
        } else {
            Scalar::null(constant.dtype().as_nullable())
        };
        return Ok(Some(
            ConstantArray::new(scalar, constant.len()).into_array(),
        ));
    }
    let Some(runs) = validity.as_opt::<RunEnd>() else {
        return Ok(None);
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
fn visible_runs<E: UnsignedPType + Into<u64>>(
    ends: &[E],
    offset: usize,
    len: usize,
) -> Range<usize> {
    let offset = offset as u64;
    let len = len as u64;
    // A run ending at the offset contributes no rows, and runs after the first that reaches the
    // end would duplicate the clipped end.
    let start = ends.partition_point(|&e| e.into() <= offset);
    let stop = start + ends[start..].partition_point(|&e| e.into() - offset < len);
    start..(stop + 1).min(ends.len())
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::execute_runs;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::Chunked;
    use crate::arrays::ChunkedArray;
    use crate::arrays::Constant;
    use crate::arrays::ConstantArray;
    use crate::arrays::MaskedArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::RunEnd;
    use crate::arrays::VarBinViewArray;
    use crate::arrays::runend::RunEndArrayExt;
    use crate::arrays::runend::RunEndArraySlotsExt;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn masked_constant_run_end_preserves_runs() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = RunEnd::try_new(
            buffer![3u32, 7, 10].into_array(),
            BoolArray::from_iter([true, false, true]).into_array(),
            &mut ctx,
        )?;
        let masked = MaskedArray::try_new(
            ConstantArray::new("west", 10).into_array(),
            Validity::Array(validity.into_array()),
            &mut ctx,
        )?
        .into_array();

        let result = execute_runs(masked, &mut ctx)?;
        let runs = result.as_::<RunEnd>();
        assert_eq!(runs.ends().len(), 3);
        let expected = VarBinViewArray::from_iter_nullable_str([
            Some("west"),
            Some("west"),
            Some("west"),
            None,
            None,
            None,
            None,
            Some("west"),
            Some("west"),
            Some("west"),
        ]);
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn sliced_masked_constant_single_and_multi_run() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let validity = RunEnd::try_new(
            buffer![3u32, 7, 10].into_array(),
            BoolArray::from_iter([true, false, true]).into_array(),
            &mut ctx,
        )?;
        let masked = MaskedArray::try_new(
            ConstantArray::new("west", 10).into_array(),
            Validity::Array(validity.into_array()),
            &mut ctx,
        )?
        .into_array();

        // Multi-run slice keeps RunEnd form.
        let multi = execute_runs(masked.slice(2..8)?, &mut ctx)?;
        assert!(multi.is::<RunEnd>());
        assert_arrays_eq!(
            multi,
            VarBinViewArray::from_iter_nullable_str([
                Some("west"),
                None,
                None,
                None,
                None,
                Some("west"),
            ]),
            &mut ctx
        );

        // Single-run valid slice reduces to a ConstantArray, not an unreduced Mask expression.
        let valid_only = execute_runs(masked.slice(0..3)?, &mut ctx)?;
        assert!(valid_only.is::<Constant>());
        assert_arrays_eq!(
            valid_only,
            VarBinViewArray::from_iter_nullable_str([Some("west"), Some("west"), Some("west")]),
            &mut ctx
        );

        // Single-run null slice reduces to a null ConstantArray.
        let null_only = execute_runs(masked.slice(4..6)?, &mut ctx)?;
        assert!(null_only.is::<Constant>());
        assert_arrays_eq!(
            null_only,
            VarBinViewArray::from_iter_nullable_str([None::<&str>, None]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn masked_constant_all_valid_and_all_invalid() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let all_valid = MaskedArray::try_new(
            ConstantArray::new(42i32, 5).into_array(),
            Validity::AllValid,
            &mut ctx,
        )?
        .into_array();
        let res_valid = execute_runs(all_valid, &mut ctx)?;
        assert!(res_valid.is::<Constant>());
        assert_arrays_eq!(
            res_valid,
            PrimitiveArray::from_option_iter([Some(42i32); 5]),
            &mut ctx
        );

        let all_invalid = MaskedArray::try_new(
            ConstantArray::new(42i32, 5).into_array(),
            Validity::AllInvalid,
            &mut ctx,
        )?
        .into_array();
        let res_invalid = execute_runs(all_invalid, &mut ctx)?;
        assert!(res_invalid.is::<Constant>());
        assert_arrays_eq!(
            res_invalid,
            PrimitiveArray::from_option_iter([None::<i32>; 5]),
            &mut ctx
        );

        let runend_all_invalid = MaskedArray::try_new(
            RunEnd::try_new(
                buffer![2u32, 3].into_array(),
                buffer![1i32, 2].into_array(),
                &mut ctx,
            )?
            .into_array(),
            Validity::AllInvalid,
            &mut ctx,
        )?
        .into_array();
        let res_runend_invalid = execute_runs(runend_all_invalid, &mut ctx)?;
        assert!(res_runend_invalid.is::<Constant>());
        assert_arrays_eq!(
            res_runend_invalid,
            PrimitiveArray::from_option_iter([None::<i32>; 3]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn chunked_mixed_runs_constants_flat_and_nested() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);

        let empty =
            PrimitiveArray::from_option_iter(std::iter::empty::<Option<i32>>()).into_array();
        let masked_runs = MaskedArray::try_new(
            ConstantArray::new(10i32, 4).into_array(),
            Validity::Array(
                RunEnd::try_new(
                    buffer![2u32, 4].into_array(),
                    BoolArray::from_iter([true, false]).into_array(),
                    &mut ctx,
                )?
                .into_array(),
            ),
            &mut ctx,
        )?
        .into_array();
        let one_row = PrimitiveArray::from_option_iter([Some(20i32)]).into_array();
        let nested = ChunkedArray::try_new(
            [
                ConstantArray::new(30i32, 3)
                    .into_array()
                    .cast(dtype.clone())?,
                PrimitiveArray::from_option_iter([Some(40i32), None]).into_array(),
            ],
            dtype.clone(),
        )?
        .into_array();
        // Sliced RunEnd retaining a leading boundary run and a trailing run outside offset..offset + len.
        let sliced_runs = RunEnd::try_new_offset_length(
            buffer![3u32, 5, 9, 12].into_array(),
            PrimitiveArray::from_option_iter([Some(1i32), Some(50), Some(60), Some(99)])
                .into_array(),
            3,
            4,
            &mut ctx,
        )?
        .into_array();
        // Single-run sliced masked constant collapses to 1 run rather than 3 flat runs.
        let single_run_slice = MaskedArray::try_new(
            ConstantArray::new(70i32, 6).into_array(),
            Validity::Array(
                RunEnd::try_new(
                    buffer![3u32, 6].into_array(),
                    BoolArray::from_iter([true, false]).into_array(),
                    &mut ctx,
                )?
                .into_array(),
            ),
            &mut ctx,
        )?
        .into_array()
        .slice(0..3)?;

        let chunked = ChunkedArray::try_new(
            [
                empty,
                masked_runs,
                one_row,
                nested,
                sliced_runs,
                single_run_slice,
            ],
            dtype,
        )?
        .into_array();

        let result = execute_runs(chunked, &mut ctx)?;
        let runs = result.as_::<RunEnd>();
        assert_eq!(runs.offset(), 0);
        // 2 (masked) + 1 (one_row) + 1 (constant) + 2 (flat) + 2 (sliced_runs) + 1 (single_run) = 9
        assert_eq!(runs.ends().len(), 9);
        let expected = PrimitiveArray::from_option_iter([
            Some(10i32),
            Some(10),
            None,
            None,
            Some(20),
            Some(30),
            Some(30),
            Some(30),
            Some(40),
            None,
            Some(50),
            Some(50),
            Some(60),
            Some(60),
            Some(70),
            Some(70),
            Some(70),
        ]);
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn chunked_without_runs_stays_chunked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);
        let chunked = ChunkedArray::try_new(
            [
                PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array(),
                PrimitiveArray::from_option_iter([None, Some(4)]).into_array(),
            ],
            dtype,
        )?
        .into_array();

        let result = execute_runs(chunked, &mut ctx)?;
        assert!(result.is::<Chunked>());
        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), None, Some(4)]),
            &mut ctx
        );
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn chunked_large_u64_offset_rebases_to_u32() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::from(PType::I32);
        let big = u64::from(u32::MAX) + 1_000;
        let sliced = RunEnd::try_new_offset_length(
            buffer![big, big + 3, big + 10].into_array(),
            buffer![10i32, 20, 30].into_array(),
            usize::try_from(big - 2)?,
            6,
            &mut ctx,
        )?
        .into_array();
        let tail = ConstantArray::new(40i32, 4).into_array();
        let chunked = ChunkedArray::try_new([sliced, tail], dtype)?.into_array();

        let result = execute_runs(chunked, &mut ctx)?;
        let runs = result.as_::<RunEnd>();
        let ends = runs.ends().clone().execute::<PrimitiveArray>(&mut ctx)?;
        assert_eq!(ends.as_slice::<u32>(), &[2, 5, 6, 10]);
        assert_arrays_eq!(
            result,
            PrimitiveArray::from_iter([10i32, 10, 20, 20, 20, 30, 40, 40, 40, 40]),
            &mut ctx
        );
        Ok(())
    }
}
