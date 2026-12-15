// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Dict;
use vortex_array::arrays::dict::DictArrayExt;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::is_constant::IsConstant;
use crate::is_constant::IsConstantPartial;
use crate::is_constant::is_constant;

/// Dict-specific is_constant kernel.
///
/// If codes are constant, the whole array is constant.
/// When all dictionary values are referenced, is_constant can be computed directly on the values
/// array. Otherwise, unreferenced values are filtered out first.
#[derive(Debug)]
pub(crate) struct DictIsConstantKernel;

impl DynAggregateKernel for DictIsConstantKernel {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(acc) = accumulator.downcast_mut::<IsConstant>() else {
            return Ok(false);
        };

        let Some(dict) = batch.as_opt::<Dict>() else {
            return Ok(false);
        };

        if batch.is_empty() {
            return Ok(true);
        }

        // A constant code selects one physical row, even when the logical batch is very large.
        if is_constant(dict.codes(), ctx)? {
            let code = dict.codes().execute_scalar(0, ctx)?;
            let index = code
                .as_primitive()
                .as_opt::<usize>()
                .ok_or_else(|| vortex_err!("Dictionary code {code} does not fit in usize"))?;
            if let Some(index) = index {
                vortex_ensure!(
                    index < dict.values().len(),
                    "Dictionary code {index} out of bounds"
                );
                acc.accumulate(&dict.values().slice(index..index + 1)?, ctx)?;
            } else {
                let null = Scalar::null(batch.dtype().clone());
                acc.fold_partial(IsConstantPartial::from_scalar(null))?;
            }
            return Ok(true);
        }

        let has_null_codes = !dict.codes().all_valid(ctx)?;
        if has_null_codes && !dict.values().dtype().is_nullable() {
            acc.fold_partial(IsConstantPartial::non_constant())?;
            return Ok(true);
        }

        let values = if dict.has_all_values_referenced() {
            dict.values().clone()
        } else {
            let referenced_mask = dict.compute_referenced_values_mask(true, ctx)?;
            dict.values().filter(Mask::from(referenced_mask))?
        };

        // A null code can only match other nulls, so the validity alone decides the result.
        if !has_null_codes {
            acc.accumulate(&values, ctx)?;
        } else if values.all_invalid(ctx)? {
            let null = Scalar::null(batch.dtype().clone());
            acc.fold_partial(IsConstantPartial::from_scalar(null))?;
        } else {
            acc.fold_partial(IsConstantPartial::non_constant())?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::is_constant::IsConstant;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn invalid_constant_code_returns_an_error_before_slicing() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = ConstantArray::new(Scalar::from(u64::MAX), 2).into_array();
        let dict = DictArray::try_new(codes, buffer![1i32].into_array())?.into_array();
        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, dict.dtype().clone())?;
        assert!(acc.accumulate(&dict, &mut ctx).is_err());
        Ok(())
    }

    #[rstest]
    #[case::non_null_value_and_null_code(vec![Some(0u32), None], vec![Some(42i32)], false, false)]
    #[case::non_null_value_and_null_code_all_ref(vec![Some(0u32), None], vec![Some(42i32)], true, false)]
    #[case::null_value_and_null_code(vec![Some(0u32), None], vec![None::<i32>], false, true)]
    #[case::null_value_and_null_code_all_ref(vec![Some(0u32), None], vec![None::<i32>], true, true)]
    #[case::all_null_codes(vec![None::<u32>, None], vec![Some(42i32)], false, true)]
    #[case::distinct_codes_same_value(vec![Some(0u32), Some(1)], vec![Some(42i32), Some(42)], true, true)]
    fn test_dict_is_constant_respects_null_codes(
        #[case] codes: Vec<Option<u32>>,
        #[case] values: Vec<Option<i32>>,
        #[case] all_values_referenced: bool,
        #[case] expected: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter(codes).into_array(),
            PrimitiveArray::from_option_iter(values).into_array(),
        )?;
        let dict = if all_values_referenced {
            // SAFETY: test cases with `all_values_referenced = true` reference every value index.
            unsafe { dict.set_all_values_referenced(true) }
        } else {
            dict
        }
        .into_array();

        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, dict.dtype().clone())?;
        acc.accumulate(&dict, &mut ctx)?;
        assert_eq!(
            acc.finish()?,
            Scalar::bool(expected, Nullability::NonNullable)
        );
        Ok(())
    }

    #[test]
    fn test_dict_is_constant_non_nullable_values_with_null_code() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = DictArray::try_new(
            PrimitiveArray::from_option_iter([Some(0u32), None]).into_array(),
            buffer![42i32].into_array(),
        )?
        .into_array();

        let mut acc = Accumulator::try_new(IsConstant, EmptyOptions, dict.dtype().clone())?;
        acc.accumulate(&dict, &mut ctx)?;
        assert_eq!(acc.finish()?, Scalar::bool(false, Nullability::NonNullable));
        Ok(())
    }
}
