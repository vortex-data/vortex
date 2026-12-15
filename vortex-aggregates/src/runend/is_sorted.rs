// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::runend::RunEnd;
use vortex_array::arrays::runend::RunEndArraySlotsExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use super::active_physical_range;
use crate::is_sorted::IsSorted;
use crate::is_sorted::is_sorted;
use crate::is_sorted::is_strict_sorted;

/// RunEnd-specific is_sorted kernel.
///
/// Non-strict: active slice of the values array sorted implies the run-end array is sorted.
/// Strict: every active run must have logical length 1 (`active_range.len() == batch.len()`)
/// and the active slice of the values array must be strictly sorted.
#[derive(Debug)]
pub(crate) struct RunEndIsSortedKernel;

impl DynAggregateKernel for RunEndIsSortedKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(options) = aggregate_fn.as_opt::<IsSorted>() else {
            return Ok(None);
        };

        let Some(array) = batch.as_opt::<RunEnd>() else {
            return Ok(None);
        };

        let result = if batch.len() <= 1 {
            true
        } else {
            let active_range = active_physical_range(array, ctx)?;
            if options.strict && active_range.len() < batch.len() {
                false
            } else if !options.strict && active_range.len() <= 1 {
                true
            } else {
                let sliced_values = array.values().slice(active_range)?;
                if options.strict {
                    is_strict_sorted(&sliced_values, ctx)?
                } else {
                    is_sorted(&sliced_values, ctx)?
                }
            }
        };

        Ok(Some(IsSorted::make_partial(
            batch,
            result,
            options.strict,
            ctx,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::runend::RunEnd;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;

    use crate::is_sorted::IsSorted;
    use crate::is_sorted::IsSortedOptions;
    use crate::runend::tests::SESSION;

    fn run_is_sorted(array: &ArrayRef, strict: bool, ctx: &mut ExecutionCtx) -> VortexResult<bool> {
        let mut acc = IsSorted
            .bind(IsSortedOptions { strict })
            .accumulator(array.dtype())?;
        acc.accumulate(array, ctx)?;
        Ok(acc.finish()? == Scalar::bool(true, Nullability::NonNullable))
    }

    #[rstest]
    #[case::leading_unsorted_excluded(&[2u32, 5, 8], &[100i32, 1, 2], 2, 6, true)]
    #[case::zero_len_leading_unsorted(&[0u32, 3, 6], &[100i32, 1, 2], 0, 6, true)]
    #[case::trailing_unsorted_excluded(&[3u32, 6, 10], &[1i32, 2, -100], 0, 5, true)]
    #[case::active_runs_unsorted(&[3u32, 6, 9], &[100i32, 5, 2], 3, 4, false)]
    #[case::single_active_run(&[3u32, 6, 9], &[100i32, 5, -100], 3, 3, true)]
    #[case::empty_slice_of_unsorted(&[2u32, 4], &[2i32, 1], 2, 0, true)]
    #[case::single_elem_of_unsorted(&[2u32, 4], &[2i32, 1], 2, 1, true)]
    fn test_runend_is_sorted_sliced(
        #[case] ends: &[u32],
        #[case] values: &[i32],
        #[case] offset: usize,
        #[case] len: usize,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = RunEnd::try_new_offset_length(
            PrimitiveArray::from_iter(ends.iter().copied()).into_array(),
            PrimitiveArray::from_iter(values.iter().copied()).into_array(),
            offset,
            len,
            &mut ctx,
        )?
        .into_array();

        assert_eq!(run_is_sorted(&array, false, &mut ctx)?, expected);
        if len <= 1 {
            assert!(run_is_sorted(&array, true, &mut ctx)?);
        }
        Ok(())
    }

    #[rstest]
    #[case::leading_and_trailing_unsorted_excluded(&[3u32, 4, 5, 8], &[100i32, 1, 2, -100], 3, 2, true)]
    #[case::zero_len_leading_unsorted(&[0u32, 1, 2, 3], &[100i32, 1, 2, 3], 0, 3, true)]
    #[case::sliced_boundary_runs_len_one(&[2u32, 3, 4, 6], &[0i32, 1, 2, 3], 1, 4, true)]
    #[case::repeated_active_run(&[3u32, 5, 6], &[1i32, 2, 3], 2, 4, false)]
    #[case::single_active_run_repeated(&[3u32, 6, 9], &[1i32, 2, 3], 3, 3, false)]
    #[case::active_runs_equal_values(&[1u32, 2, 3], &[1i32, 1, 2], 0, 3, false)]
    #[case::active_runs_unsorted(&[2u32, 3, 4], &[100i32, 2, 1], 2, 2, false)]
    fn test_runend_is_strict_sorted_sliced(
        #[case] ends: &[u32],
        #[case] values: &[i32],
        #[case] offset: usize,
        #[case] len: usize,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = RunEnd::try_new_offset_length(
            PrimitiveArray::from_iter(ends.iter().copied()).into_array(),
            PrimitiveArray::from_iter(values.iter().copied()).into_array(),
            offset,
            len,
            &mut ctx,
        )?
        .into_array();

        assert_eq!(run_is_sorted(&array, true, &mut ctx)?, expected);
        Ok(())
    }

    #[test]
    fn test_runend_is_sorted_sliced_nulls_and_empty_accumulator() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let nullable_sorted = RunEnd::try_new_offset_length(
            buffer![3u32, 6, 9, 12].into_array(),
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(1), None]).into_array(),
            3,
            6,
            &mut ctx,
        )?
        .into_array();
        assert!(run_is_sorted(&nullable_sorted, false, &mut ctx)?);
        assert!(!run_is_sorted(&nullable_sorted, true, &mut ctx)?);

        let nullable_strict_sorted = RunEnd::try_new_offset_length(
            buffer![2u32, 3, 4, 6].into_array(),
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(1), Some(2)]).into_array(),
            2,
            3,
            &mut ctx,
        )?
        .into_array();
        assert!(run_is_sorted(&nullable_strict_sorted, true, &mut ctx)?);

        let nullable_repeated_null = RunEnd::try_new_offset_length(
            buffer![2u32, 4, 5].into_array(),
            PrimitiveArray::from_option_iter([Some(10i32), None, Some(1)]).into_array(),
            2,
            3,
            &mut ctx,
        )?
        .into_array();
        assert!(!run_is_sorted(&nullable_repeated_null, true, &mut ctx)?);

        let empty = RunEnd::try_new_offset_length(
            buffer![2u32, 4].into_array(),
            buffer![2i32, 1].into_array(),
            2,
            0,
            &mut ctx,
        )?
        .into_array();
        let sorted = RunEnd::try_new(
            buffer![2u32, 4].into_array(),
            buffer![1i32, 2].into_array(),
            &mut ctx,
        )?
        .into_array();

        let mut acc = IsSorted
            .bind(IsSortedOptions { strict: false })
            .accumulator(empty.dtype())?;
        acc.accumulate(&empty, &mut ctx)?;
        acc.accumulate(&sorted, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::bool(true, Nullability::NonNullable));
        Ok(())
    }
}
