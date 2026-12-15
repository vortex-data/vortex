// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execute arrays into run-end form without decoding existing runs.

use std::ops::Range;

use num_traits::AsPrimitive;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ArrayView;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::BoolArray;
use crate::arrays::Chunked;
use crate::arrays::ChunkedArray;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::Dict;
use crate::arrays::Masked;
use crate::arrays::PrimitiveArray;
use crate::arrays::RunEnd;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::arrays::dict::DictArraySlotsExt;
use crate::arrays::masked::MaskedArrayExt;
use crate::arrays::masked::MaskedArraySlotsExt;
use crate::arrays::runend::RunEndArrayExt;
use crate::arrays::runend::RunEndArraySlotsExt;
use crate::builtins::ArrayBuiltins;
use crate::dtype::UnsignedPType;
use crate::match_each_unsigned_integer_ptype;
use crate::matcher::Matcher;
use crate::scalar::Scalar;
use crate::validity::Validity;

/// Opt-in conversion of an encoding to an equivalent `RunEnd` or `Constant` array.
pub type ExecuteRunsFn<V> = fn(ArrayView<'_, V>, &mut ExecutionCtx) -> VortexResult<ArrayRef>;

struct RunsInput;

impl Matcher for RunsInput {
    type Match<'a> = &'a ArrayRef;

    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<RunEnd>()
            || array.is::<Constant>()
            || array.is::<Chunked>()
            || array.is::<Masked>()
            || array.is::<Dict>()
            || array.execute_runs_fn().is_some())
        .then_some(array)
    }
}

/// Executes `array` into a [`RunEnd`] or [`Constant`] array when its encoding holds runs,
/// otherwise executes as usual.
///
/// Encodes dictionary codes and masked-constant validity without comparing logical values,
/// and preserves runs supplied by encoding hooks. Chunks containing runs become one [`RunEnd`]
/// with rebased ends and chunked values. Adjacent runs need not have distinct values.
/// Opt-in because decoding the run form of a masked constant is slower for flat-data callers.
pub fn execute_runs(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let array = execute_chunk(array, ctx)?;
    match array.as_opt::<Chunked>() {
        Some(chunks) => concat_runs(chunks, ctx),
        None => Ok(array),
    }
}

fn execute_chunk(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let array = array.execute_until::<RunsInput>(ctx)?;
    if let Some(encode) = array.execute_runs_fn() {
        return encode(&array, ctx);
    }
    if let Some(dict) = array.as_opt::<Dict>() {
        let codes = execute_runs(dict.codes().clone(), ctx)?;
        if let Some(constant) = codes.as_opt::<Constant>() {
            let value = dict
                .values()
                .take(ConstantArray::new(constant.scalar().clone(), 1).into_array())?;
            return Ok(ConstantArray::new(value.execute_scalar(0, ctx)?, dict.len()).into_array());
        }
        let runs = match codes.try_downcast::<RunEnd>() {
            Ok(runs) => runs,
            Err(codes) => RunEnd::encode(codes.execute::<PrimitiveArray>(ctx)?.into_array(), ctx)?,
        };
        let values = dict.values().take(runs.values().clone())?;
        // SAFETY: the lookup changes only run values, retaining their count and the logical dtype.
        return Ok(unsafe {
            RunEnd::new_unchecked(runs.ends().clone(), values, runs.offset(), runs.len())
        }
        .into_array());
    }
    if let Some(masked) = array.as_opt::<Masked>() {
        return match masked_constant_runs(masked, ctx)? {
            Some(runs) => Ok(runs),
            None => array.execute::<Canonical>(ctx).map(IntoArray::into_array),
        };
    }
    Ok(array)
}

fn masked_constant_runs(
    masked: ArrayView<'_, Masked>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let validity = match masked.masked_validity() {
        Validity::AllInvalid => {
            return Ok(Some(
                ConstantArray::new(Scalar::null(masked.dtype().as_nullable()), masked.len())
                    .into_array(),
            ));
        }
        Validity::AllValid | Validity::NonNullable => {
            return Ok(masked.child().as_opt::<Constant>().map(|c| {
                ConstantArray::new(c.scalar().clone().into_nullable(), c.len()).into_array()
            }));
        }
        Validity::Array(validity) => validity,
    };
    let Some(constant) = masked.child().as_opt::<Constant>() else {
        return Ok(None);
    };
    let validity = execute_runs(validity, ctx)?;
    if let Some(const_validity) = validity.as_opt::<Constant>() {
        let scalar = if const_validity.scalar().as_bool().value().unwrap_or(false) {
            constant.scalar().clone().into_nullable()
        } else {
            Scalar::null(constant.dtype().as_nullable())
        };
        return Ok(Some(
            ConstantArray::new(scalar, constant.len()).into_array(),
        ));
    }
    let runs = match validity.try_downcast::<RunEnd>() {
        Ok(runs) => runs,
        Err(validity) => RunEnd::encode(validity.execute::<BoolArray>(ctx)?.into_array(), ctx)?,
    };
    let values = ConstantArray::new(constant.scalar().clone(), runs.values().len())
        .into_array()
        .mask(runs.values().clone())?;
    // SAFETY: ends, offset and length come from a valid run-end array with matching value count.
    Ok(Some(
        unsafe { RunEnd::new_unchecked(runs.ends().clone(), values, runs.offset(), runs.len()) }
            .into_array(),
    ))
}

fn concat_runs(chunks: ArrayView<'_, Chunked>, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    let mut pending = chunks.chunks();
    pending.reverse();
    let mut executed = Vec::with_capacity(pending.len());
    let mut has_runs = false;
    while let Some(chunk) = pending.pop() {
        match chunk.len() {
            0 => continue,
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

fn rebase_runs<O: UnsignedPType>(
    chunks: Vec<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Vec<ArrayRef>)>
where
    u64: AsPrimitive<O>,
{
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
    let mut base = 0u64;
    for chunk in chunks {
        let len = chunk.len() as u64;
        if let Some(constant) = chunk.as_opt::<Constant>() {
            ends.push((base + len).as_());
            values.push(ConstantArray::new(constant.scalar().clone(), 1).into_array());
        } else if let Some(runs) = chunk.as_opt::<RunEnd>() {
            let physical = runs.ends().clone().execute::<PrimitiveArray>(ctx)?;
            let offset = runs.offset() as u64;
            let visible = match_each_unsigned_integer_ptype!(physical.ptype(), |E| {
                extend_rebased_ends(&mut ends, physical.as_slice::<E>(), offset, len, base)
            });
            values.push(runs.values().slice(visible)?);
        } else {
            ends.extend_trusted((base + 1..=base + len).map(AsPrimitive::as_));
            values.push(chunk);
        }
        base += len;
    }
    Ok((ends.freeze().into_array(), values))
}

fn extend_rebased_ends<E: UnsignedPType + Into<u64>, O: UnsignedPType>(
    ends: &mut BufferMut<O>,
    physical: &[E],
    offset: u64,
    len: u64,
    base: u64,
) -> Range<usize>
where
    u64: AsPrimitive<O>,
{
    let visible = visible_runs(physical, offset, len);
    let shift = base.wrapping_sub(offset);
    ends.extend_trusted(
        physical[visible.clone()]
            .iter()
            .map(|&end| end.into().wrapping_add(shift).as_()),
    );
    if let Some(last) = ends.last_mut() {
        *last = (base + len).as_();
    }
    visible
}

fn visible_runs<E: UnsignedPType + Into<u64>>(ends: &[E], offset: u64, len: u64) -> Range<usize> {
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
    fn masked_constant_runs_and_slices() -> VortexResult<()> {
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

        let full = execute_runs(masked.clone(), &mut ctx)?;
        assert_eq!(full.as_::<RunEnd>().ends().len(), 3);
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
        assert_arrays_eq!(full, expected, &mut ctx);

        let multi = execute_runs(masked.slice(2..8)?, &mut ctx)?;
        assert!(multi.is::<RunEnd>());
        assert_arrays_eq!(multi, expected.slice(2..8)?, &mut ctx);

        let valid_only = execute_runs(masked.slice(0..3)?, &mut ctx)?;
        assert!(valid_only.is::<Constant>());
        assert_arrays_eq!(valid_only, expected.slice(0..3)?, &mut ctx);

        let null_only = execute_runs(masked.slice(4..6)?, &mut ctx)?;
        assert!(null_only.is::<Constant>());
        assert_arrays_eq!(null_only, expected.slice(4..6)?, &mut ctx);

        let all_valid = MaskedArray::try_new(
            ConstantArray::new(42i32, 3).into_array(),
            Validity::AllValid,
            &mut ctx,
        )?
        .into_array();
        let res_valid = execute_runs(all_valid, &mut ctx)?;
        assert!(res_valid.is::<Constant>());
        assert_arrays_eq!(
            res_valid,
            PrimitiveArray::from_option_iter([Some(42i32); 3]),
            &mut ctx
        );

        let all_invalid = MaskedArray::try_new(
            ConstantArray::new(42i32, 3).into_array(),
            Validity::AllInvalid,
            &mut ctx,
        )?
        .into_array();
        let res_invalid = execute_runs(all_invalid, &mut ctx)?;
        assert!(res_invalid.is::<Constant>());
        assert_arrays_eq!(
            res_invalid,
            PrimitiveArray::from_option_iter([None::<i32>; 3]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn chunked_runs_rebases_and_falls_back() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullable);

        let plain = ChunkedArray::try_new(
            [
                PrimitiveArray::from_option_iter([Some(1i32), Some(2)]).into_array(),
                PrimitiveArray::from_option_iter([None, Some(4)]).into_array(),
            ],
            dtype.clone(),
        )?
        .into_array();
        let plain_res = execute_runs(plain, &mut ctx)?;
        assert!(plain_res.is::<Chunked>());
        assert_arrays_eq!(
            plain_res,
            PrimitiveArray::from_option_iter([Some(1i32), Some(2), None, Some(4)]),
            &mut ctx
        );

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
        let sliced_runs = RunEnd::try_new_offset_length(
            buffer![3u32, 5, 9, 12].into_array(),
            PrimitiveArray::from_option_iter([Some(1i32), Some(50), Some(60), Some(99)])
                .into_array(),
            3,
            4,
            &mut ctx,
        )?
        .into_array();
        let single_run_slice = masked_runs.slice(0..2)?;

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
        assert_eq!(runs.ends().len(), 9);
        assert_arrays_eq!(
            result,
            PrimitiveArray::from_option_iter([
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
                Some(10),
                Some(10),
            ]),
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
        let chunked =
            ChunkedArray::try_new([sliced, ConstantArray::new(40i32, 4).into_array()], dtype)?
                .into_array();

        let result = execute_runs(chunked, &mut ctx)?;
        let ends = result
            .as_::<RunEnd>()
            .ends()
            .clone()
            .execute::<PrimitiveArray>(&mut ctx)?;
        assert_eq!(ends.as_slice::<u32>(), &[2, 5, 6, 10]);
        assert_arrays_eq!(
            result,
            PrimitiveArray::from_iter([10i32, 10, 20, 20, 20, 30, 40, 40, 40, 40]),
            &mut ctx
        );
        Ok(())
    }
}
