// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Dict;
use vortex_array::arrays::dict::DictArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::dict::has_fallible_scalar_fn;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use crate::is_sorted::IsSorted;
use crate::is_sorted::SortDirection;
use crate::is_sorted::is_sorted_with_options;

/// Dict-specific is_sorted kernel.
///
/// | Values     | Codes     | Dict array sortedness |
/// |------------|-----------|-----------------------|
/// | Ascending  | Ascending | Ascending             |
/// | Descending | Ascending | Descending            |
///
/// Values and codes must be sorted with the same strictness.
#[derive(Debug)]
pub(crate) struct DictIsSortedKernel;

impl DynAggregateKernel for DictIsSortedKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(options) = aggregate_fn.as_opt::<IsSorted>() else {
            return Ok(None);
        };

        let Some(dict) = batch.as_opt::<Dict>() else {
            return Ok(None);
        };

        if !dict.has_all_values_referenced() && has_fallible_scalar_fn(dict.values()) {
            return Ok(None);
        }

        let strict = options.strict;

        // Detect early false. Strict order allows at most one null.
        if strict && batch.invalid_count(ctx)? > 1 {
            return Ok(Some(IsSorted::make_partial(batch, false, strict, ctx)?));
        }

        // `DictEncoder` produces codes incrementally in ascending order, so only that
        // scenario is considered here. Descending codes are not supported.
        let codes_options = options.with_direction(SortDirection::Asc);
        let sorted = is_sorted_with_options(dict.values(), *options, ctx)?
            && is_sorted_with_options(dict.codes(), codes_options, ctx)?;

        if sorted {
            Ok(Some(IsSorted::make_partial(batch, true, strict, ctx)?))
        } else {
            // We can't definitively say it's NOT sorted without canonicalizing,
            // so return None to let the accumulator handle it.
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::DictIsSortedKernel;
    use crate::is_sorted::IsSorted;
    use crate::is_sorted::IsSortedOptions;
    use crate::is_sorted::NullOrder;
    use crate::is_sorted::SortDirection;
    use crate::is_sorted::is_sorted_with_options;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[rstest]
    #[case::ascending(buffer![1i32, 5, 9], buffer![0u32, 1, 2], SortDirection::Asc, Some(true))]
    #[case::descending(buffer![9i32, 5, 1], buffer![0u32, 1, 2], SortDirection::Desc, Some(true))]
    fn kernel_agrees_with_decoded(
        #[case] values: Buffer<i32>,
        #[case] codes: Buffer<u32>,
        #[case] direction: SortDirection,
        #[case] verdict: Option<bool>,
        #[values(false, true)] strict: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let options = IsSortedOptions::default()
            .with_strict(strict)
            .with_direction(direction);
        let dict = DictArray::try_new(codes.into_array(), values.into_array())?.into_array();

        let decoded = dict.clone().execute::<Canonical>(&mut ctx)?.into_array();
        let sorted = is_sorted_with_options(&decoded, options, &mut ctx)?;
        assert!(verdict.is_none_or(|verdict| verdict == sorted));

        let expected = verdict
            .map(|verdict| IsSorted::make_partial(&dict, verdict, strict, &mut ctx))
            .transpose()?;
        let result = DictIsSortedKernel.aggregate(&IsSorted.bind(options), &dict, &mut ctx)?;
        assert_eq!(result, expected);
        Ok(())
    }

    /// Null codes decode to nulls, so trailing null codes are sorted only with nulls last.
    #[rstest]
    #[case::nulls_first(NullOrder::First, None)]
    #[case::nulls_last(NullOrder::Last, Some(true))]
    fn trailing_null_codes(
        #[case] null_order: NullOrder,
        #[case] verdict: Option<bool>,
        #[values(SortDirection::Asc, SortDirection::Desc)] direction: SortDirection,
        #[values(false, true)] strict: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let options = IsSortedOptions {
            strict,
            direction,
            null_order,
        };
        let values = match direction {
            SortDirection::Asc => buffer![1i32, 5],
            SortDirection::Desc => buffer![5i32, 1],
        };
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u32), Some(1), None]).into_array(),
            values.into_array(),
        )?
        .into_array();

        let decoded = dict.clone().execute::<Canonical>(&mut ctx)?.into_array();
        let sorted = is_sorted_with_options(&decoded, options, &mut ctx)?;
        assert_eq!(sorted, null_order == NullOrder::Last);

        let expected = verdict
            .map(|verdict| IsSorted::make_partial(&dict, verdict, strict, &mut ctx))
            .transpose()?;
        let result = DictIsSortedKernel.aggregate(&IsSorted.bind(options), &dict, &mut ctx)?;
        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn strict_repeated_nulls_are_not_sorted() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([None, Some(0u32), Some(1)]).into_array(),
            PrimitiveArray::from_option_iter([None, Some(5i32)]).into_array(),
        )?
        .into_array();
        let options = IsSortedOptions::default().with_strict(true);

        let result = DictIsSortedKernel.aggregate(&IsSorted.bind(options), &dict, &mut ctx)?;
        assert_eq!(
            result,
            Some(IsSorted::make_partial(&dict, false, true, &mut ctx)?)
        );
        Ok(())
    }
}
