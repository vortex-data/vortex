// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::runend::RunEnd;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use super::active_physical_range;
use crate::is_constant::IsConstant;
use crate::is_constant::is_constant;

/// RunEnd-specific is_constant kernel.
///
/// If the active slice of the values array covering `[offset..offset + len)` is constant, the
/// entire array is constant.
#[derive(Debug)]
pub(crate) struct RunEndIsConstantKernel;

impl DynAggregateKernel for RunEndIsConstantKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<IsConstant>() {
            return Ok(None);
        }

        let Some(run_end) = batch.as_opt::<RunEnd>() else {
            return Ok(None);
        };

        let result = run_end_is_constant(run_end, ctx)?;
        Ok(Some(IsConstant::make_partial(batch, result, ctx)?))
    }
}

/// Checks whether `run_end` is constant without constructing an [`IsConstant`] partial scalar.
pub(crate) fn run_end_is_constant(
    run_end: ArrayView<'_, RunEnd>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if run_end.is_empty() {
        return Ok(false);
    }

    let active_range = active_physical_range(run_end, ctx)?;
    if active_range.len() == 1 {
        return Ok(true);
    }

    let values = run_end.values();
    if active_range == (0..values.len()) {
        is_constant(values, ctx)
    } else {
        is_constant(&values.slice(active_range)?, ctx)
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::runend::RunEnd;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;

    use crate::is_constant::IsConstant;
    use crate::runend::tests::SESSION;

    fn run_is_constant(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        let mut acc = IsConstant.bind(EmptyOptions).accumulator(array.dtype())?;
        acc.accumulate(array, ctx)?;
        Ok(acc.finish()? == Scalar::bool(true, Nullability::NonNullable))
    }

    #[test]
    fn test_runend_is_constant_sliced() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let cases = [
            (&[0u32, 3, 6][..], &[1i32, 5, 5][..], 0, 6, true),
            (&[3, 6, 10][..], &[1, 5, 5][..], 3, 7, true),
            (&[3, 6, 10][..], &[1, 5, 5][..], 2, 8, false),
            (&[3, 6, 10][..], &[5, 5, 9][..], 0, 5, true),
            (&[3, 6, 9, 12][..], &[1, 5, 5, 9][..], 3, 6, true),
            (&[3, 6, 9][..], &[1, 5, 9][..], 3, 3, true),
            (&[3, 6, 10][..], &[5, 5, 5][..], 3, 0, false),
        ];
        for (ends, values, offset, len, expected) in cases {
            let array = RunEnd::try_new_offset_length(
                PrimitiveArray::from_iter(ends.iter().copied()).into_array(),
                PrimitiveArray::from_iter(values.iter().copied()).into_array(),
                offset,
                len,
                &mut ctx,
            )?
            .into_array();
            assert_eq!(run_is_constant(&array, &mut ctx)?, expected);
        }

        for values in [
            [Some(1i32), None, None, Some(2)],
            [None, Some(7), Some(7), None],
        ] {
            let array = RunEnd::try_new_offset_length(
                buffer![3u32, 6, 9, 12].into_array(),
                PrimitiveArray::from_option_iter(values).into_array(),
                3,
                6,
                &mut ctx,
            )?
            .into_array();
            assert!(run_is_constant(&array, &mut ctx)?);
        }
        Ok(())
    }

    #[test]
    fn test_runend_is_constant_empty_batch_preserves_accumulator() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let empty = RunEnd::try_new_offset_length(
            buffer![3u32, 6].into_array(),
            buffer![1i32, 2].into_array(),
            3,
            0,
            &mut ctx,
        )?
        .into_array();
        let constant = RunEnd::try_new(
            buffer![4u32].into_array(),
            buffer![42i32].into_array(),
            &mut ctx,
        )?
        .into_array();

        let mut acc = IsConstant.bind(EmptyOptions).accumulator(empty.dtype())?;
        acc.accumulate(&empty, &mut ctx)?;
        acc.accumulate(&constant, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::bool(true, Nullability::NonNullable));
        Ok(())
    }
}
