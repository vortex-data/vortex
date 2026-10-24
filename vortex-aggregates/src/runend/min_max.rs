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
use crate::min_max::MinMax;
use crate::min_max::make_minmax_dtype;
use crate::min_max::min_max;
use vortex_array::arrays::runend::array::RunEndArraySlotsExt;

/// RunEnd-specific min/max kernel.
///
/// Run-end encoded arrays store each run value once, so min/max can be computed directly on the
/// active slice of the values array covering `[offset..offset + len)` without decoding.
#[derive(Debug)]
pub(crate) struct RunEndMinMaxKernel;

impl DynAggregateKernel for RunEndMinMaxKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(options) = aggregate_fn.as_opt::<MinMax>() else {
            return Ok(None);
        };

        let Some(run_end) = batch.as_opt::<RunEnd>() else {
            return Ok(None);
        };

        let struct_dtype = make_minmax_dtype(batch.dtype());
        if run_end.is_empty() {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        let active_range = active_physical_range(run_end, ctx)?;
        let values = run_end.values();
        let result = if active_range == (0..values.len()) {
            min_max(values, ctx, *options)?
        } else {
            let sliced_values = values.slice(active_range)?;
            min_max(&sliced_values, ctx, *options)?
        };

        match result {
            Some(result) => Ok(Some(Scalar::struct_(
                struct_dtype,
                vec![result.min, result.max],
            ))),
            None => Ok(Some(Scalar::null(struct_dtype))),
        }
    }
}

#[cfg(test)]
mod tests {
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;

    use crate::ArrayRef;
    use crate::ExecutionCtx;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::aggregate_fn::AggregateFnVTableExt;
    use crate::aggregate_fn::NumericalAggregateOpts;
    use crate::aggregate_fn::fns::min_max::MinMax;
    use crate::aggregate_fn::fns::min_max::MinMaxResult;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::runend::RunEnd;
    use crate::arrays::runend::tests::SESSION;

    fn run_min_max(
        array: &ArrayRef,
        opts: NumericalAggregateOpts,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<MinMaxResult>> {
        let mut acc = MinMax.bind(opts).accumulator(array.dtype())?;
        acc.accumulate(array, ctx)?;
        MinMaxResult::from_scalar(&acc.finish()?)
    }

    #[test]
    fn test_runend_min_max_sliced() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let cases = [
            (
                &[0u32, 3, 6][..],
                &[-100i32, 5, 10][..],
                0,
                6,
                Some((5, 10)),
            ),
            (&[3, 6, 10][..], &[-100, 5, 10][..], 3, 7, Some((5, 10))),
            (&[3, 6, 10][..], &[5, 10, 999][..], 0, 5, Some((5, 10))),
            (
                &[3, 6, 9, 12][..],
                &[-100, 5, 10, 999][..],
                3,
                5,
                Some((5, 10)),
            ),
            (&[3, 6, 9][..], &[-100, 7, 999][..], 3, 3, Some((7, 7))),
            (&[3, 6, 10][..], &[-100, 5, 999][..], 3, 0, None),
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
            let expected = expected.map(|(min, max)| MinMaxResult {
                min: min.into(),
                max: max.into(),
            });
            assert_eq!(
                run_min_max(&array, NumericalAggregateOpts::default(), &mut ctx)?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn test_runend_min_max_sliced_nulls_and_nans() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let all_null = RunEnd::try_new_offset_length(
            buffer![3u32, 6, 10].into_array(),
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(2)]).into_array(),
            3,
            3,
            &mut ctx,
        )?
        .into_array();
        assert_eq!(
            run_min_max(&all_null, NumericalAggregateOpts::default(), &mut ctx)?,
            None
        );

        let with_nans = RunEnd::try_new_offset_length(
            buffer![3u32, 6, 9, 12].into_array(),
            buffer![f32::NAN, 1.5f32, 4.5f32, f32::NAN].into_array(),
            3,
            6,
            &mut ctx,
        )?
        .into_array();
        assert_eq!(
            run_min_max(
                &with_nans,
                NumericalAggregateOpts { skip_nans: false },
                &mut ctx,
            )?,
            Some(MinMaxResult {
                min: 1.5f32.into(),
                max: 4.5f32.into(),
            })
        );
        Ok(())
    }
}
