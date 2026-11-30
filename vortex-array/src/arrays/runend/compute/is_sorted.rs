// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use super::active_physical_range;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::fns::is_sorted::IsSorted;
use crate::aggregate_fn::fns::is_sorted::is_sorted;
use crate::aggregate_fn::fns::is_sorted::is_strict_sorted;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::arrays::runend::RunEnd;
use crate::arrays::runend::array::RunEndArraySlotsExt;
use crate::scalar::Scalar;

/// RunEnd-specific is_sorted kernel.
///
/// Only the runs that overlap the array's `offset..offset + len` window contribute values, and
/// each of them contributes at least one element.
///
/// Non-strict: the array is sorted exactly when the values of those runs are sorted.
/// Strict: a run with more than one element in the window repeats its value, so the array is
/// strictly sorted exactly when there are as many runs in the window as elements and their
/// values are strictly sorted. Neither check decodes the array.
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

        let result = if array.len() <= 1 {
            true
        } else {
            let active = active_physical_range(array, ctx)?;
            let slice_active = |child: &ArrayRef| {
                if active == (0..child.len()) {
                    Ok(child.clone())
                } else {
                    child.slice(active.clone())
                }
            };

            if options.strict {
                // Checking the ends as well guards against an invalid array whose zero-length
                // runs would hide a repeated value and report a false positive.
                active.len() == array.len()
                    && is_strict_sorted(&slice_active(array.ends())?, ctx)?
                    && is_strict_sorted(&slice_active(array.values())?, ctx)?
            } else {
                is_sorted(&slice_active(array.values())?, ctx)?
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
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;

    use crate::ArrayRef;
    use crate::ExecutionCtx;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::aggregate_fn::AggregateFnVTableExt;
    use crate::aggregate_fn::fns::is_sorted::IsSorted;
    use crate::aggregate_fn::fns::is_sorted::IsSortedOptions;
    use crate::aggregate_fn::fns::is_sorted::is_sorted;
    use crate::aggregate_fn::fns::is_sorted::is_strict_sorted;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::runend::RunEnd;
    use crate::arrays::runend::tests::SESSION;
    use crate::assert_arrays_eq;
    use crate::dtype::Nullability;
    use crate::scalar::Scalar;

    /// Runs the is_sorted aggregate directly, so that the kernel sees every batch, including
    /// those of length one or less that [`is_sorted`] answers without it.
    fn kernel_is_sorted(
        array: &ArrayRef,
        strict: bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let mut acc = IsSorted
            .bind(IsSortedOptions { strict })
            .accumulator(array.dtype())?;
        acc.accumulate(array, ctx)?;
        Ok(acc.finish()? == Scalar::bool(true, Nullability::NonNullable))
    }

    fn run_end(
        ends: &[u32],
        values: PrimitiveArray,
        offset: usize,
        len: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        Ok(RunEnd::try_new_offset_length(
            Buffer::copy_from(ends).into_array(),
            values.into_array(),
            offset,
            len,
            ctx,
        )?
        .into_array())
    }

    /// Compares the kernel, in both modes, with the logical values the runs in the
    /// `offset..offset + len` window decode to.
    #[hegel::test]
    fn matches_decoded(tc: TestCase) {
        let mut ctx = SESSION.create_execution_ctx();

        // Runs are short, so that windows of one-element runs, which can be strictly sorted,
        // are common.
        let run_lens: Vec<u32> = tc.draw(
            gs::vecs(gs::integers::<u32>().min_value(1).max_value(3))
                .min_size(1)
                .max_size(12),
        );
        let num_runs = run_lens.len();
        // Run values either rise by small steps, which may be zero, or are drawn freely.
        let values: Vec<i32> = if tc.draw(gs::booleans()) {
            let steps: Vec<i32> = tc.draw(
                gs::vecs(gs::integers::<i32>().min_value(0).max_value(2))
                    .min_size(num_runs)
                    .max_size(num_runs),
            );
            steps
                .iter()
                .scan(0, |acc, step| {
                    *acc += step;
                    Some(*acc)
                })
                .collect()
        } else {
            tc.draw(
                gs::vecs(gs::integers::<i32>().min_value(-3).max_value(3))
                    .min_size(num_runs)
                    .max_size(num_runs),
            )
        };
        // Nulls, when drawn, are rarer than valid values.
        let validity: Vec<bool> = if tc.draw(gs::booleans()) {
            let draws: Vec<u8> = tc.draw(
                gs::vecs(gs::integers::<u8>().max_value(3))
                    .min_size(num_runs)
                    .max_size(num_runs),
            );
            draws.into_iter().map(|v| v != 0).collect()
        } else {
            vec![true; num_runs]
        };

        // A first run can be empty when the array starts at offset zero.
        let empty_first_run = tc.draw(gs::booleans());
        let mut ends = Vec::with_capacity(num_runs);
        let mut logical = Vec::new();
        let mut end = 0;
        for (run, (&run_len, (&value, &valid))) in run_lens
            .iter()
            .zip(values.iter().zip(&validity))
            .enumerate()
        {
            let run_len = if run == 0 && empty_first_run {
                0
            } else {
                run_len
            };
            end += run_len;
            ends.push(end);
            logical.extend((0..run_len).map(|_| valid.then_some(value)));
        }

        // The window may start no later than the first run end, so only the first run can lie
        // wholly before it, while any number of runs can lie after it.
        let total = logical.len();
        let offset = tc.draw(gs::integers::<usize>().max_value(ends[0] as usize));
        let len = tc.draw(gs::integers::<usize>().max_value(total - offset));
        let nullable = validity.iter().any(|v| !v) || tc.draw(gs::booleans());
        let run_values = if nullable {
            PrimitiveArray::from_option_iter(
                values
                    .iter()
                    .zip(&validity)
                    .map(|(&v, &ok)| ok.then_some(v)),
            )
        } else {
            PrimitiveArray::from_iter(values.iter().copied())
        };
        let mut encoded =
            run_end(&ends, run_values, offset, len, &mut ctx).vortex_expect("valid run-end array");
        let mut window = &logical[offset..offset + len];

        // Slicing moves the window, which can leave further runs wholly before it.
        if tc.draw(gs::booleans()) {
            let start = tc.draw(gs::integers::<usize>().max_value(len));
            let stop = tc.draw(gs::integers::<usize>().min_value(start).max_value(len));
            encoded = encoded.slice(start..stop).vortex_expect("slice");
            window = &window[start..stop];
        }

        let decoded = if nullable {
            PrimitiveArray::from_option_iter(window.iter().copied())
        } else {
            PrimitiveArray::from_iter(window.iter().map(|v| v.vortex_expect("non-nullable")))
        }
        .into_array();
        assert_arrays_eq!(encoded.clone(), decoded.clone(), &mut ctx);

        for strict in [false, true] {
            let expected = if strict {
                is_strict_sorted(&decoded, &mut ctx)
            } else {
                is_sorted(&decoded, &mut ctx)
            }
            .vortex_expect("is_sorted of decoded");
            let actual = kernel_is_sorted(&encoded, strict, &mut ctx).vortex_expect("kernel");
            assert_eq!(
                actual, expected,
                "strict={strict} encoded={encoded} decoded={decoded}"
            );
        }
    }

    #[rstest]
    // Windows that leave out whole runs or clip them, which checks of every run get wrong.
    #[case::inactive_runs_hide_repeat(&[1, 3, 4], &[0, 5, 6], 1, 3, false, true)]
    #[case::inactive_run_unsorted(&[1, 2, 3], &[9, 1, 2], 1, 2, true, true)]
    #[case::active_runs_repeat(&[2, 4], &[10, 20], 2, 2, false, true)]
    #[case::trailing_inactive_unsorted(&[3, 6, 10], &[1, 2, -100], 0, 5, false, true)]
    #[case::empty_first_run(&[0, 3, 6], &[100, 1, 2], 0, 6, false, true)]
    #[case::active_runs_unsorted(&[3, 6, 9], &[100, 5, 2], 3, 4, false, false)]
    #[case::single_element_window(&[2, 4], &[2, 1], 2, 1, true, true)]
    fn sliced_windows(
        #[case] ends: &[u32],
        #[case] values: &[i32],
        #[case] offset: usize,
        #[case] len: usize,
        #[case] strict_expected: bool,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = run_end(
            ends,
            PrimitiveArray::from_iter(values.iter().copied()),
            offset,
            len,
            &mut ctx,
        )?;
        assert_eq!(kernel_is_sorted(&array, true, &mut ctx)?, strict_expected);
        assert_eq!(kernel_is_sorted(&array, false, &mut ctx)?, expected);
        Ok(())
    }

    /// Run ends must be strictly sorted, which only debug builds validate. A zero-length run
    /// in the window must not let a repeated value through.
    #[cfg(not(debug_assertions))]
    #[test]
    fn duplicate_ends_are_not_strictly_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = run_end(
            &[1, 1, 3],
            PrimitiveArray::from_iter([10i32, 20, 30]),
            0,
            3,
            &mut ctx,
        )?;
        assert!(!kernel_is_sorted(&array, true, &mut ctx)?);
        Ok(())
    }
}
