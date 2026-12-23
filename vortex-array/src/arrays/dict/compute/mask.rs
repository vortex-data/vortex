// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use super::select::has_fallible_scalar_fn;
use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Dict;
use crate::arrays::DictArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::dict::DictArraySlotsExt;
use crate::scalar_fn::builtin::mask::Mask as MaskExpr;
use crate::scalar_fn::builtin::mask::MaskKernel;
use crate::scalar_fn::builtin::mask::MaskReduce;

impl MaskReduce for Dict {
    fn mask(array: ArrayView<'_, Dict>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        // Defer fallible code expressions to `MaskKernel` so downstream selections cannot
        // short-circuit on mask validity before the code expression executes.
        if has_fallible_scalar_fn(array.codes()) {
            return Ok(None);
        }
        mask_dict(array, mask, None)
    }
}

impl MaskKernel for Dict {
    fn mask(
        array: ArrayView<'_, Dict>,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        mask_dict(array, mask, Some(ctx))
    }
}

fn mask_dict(
    array: ArrayView<'_, Dict>,
    mask: &ArrayRef,
    ctx: Option<&mut ExecutionCtx>,
) -> VortexResult<Option<ArrayRef>> {
    let masked_codes = MaskExpr::try_new(array.codes().clone(), mask.clone())?.into_array();
    let masked_codes = if has_fallible_scalar_fn(array.codes()) {
        let Some(ctx) = ctx else {
            return Ok(None);
        };
        masked_codes.execute::<PrimitiveArray>(ctx)?.into_array()
    } else {
        masked_codes
    };
    // SAFETY: masking codes preserves code type and bounds; `new_unchecked` resets
    // `all_values_referenced` so `Dict::execute` skips unreferenced fallible values.
    Ok(Some(unsafe {
        DictArray::new_unchecked(masked_codes, array.values().clone()).into_array()
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ConstantArray;
    use crate::arrays::Dict;
    use crate::arrays::DictArray;
    use crate::arrays::NullArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::Nullability;
    use crate::dtype::PType;
    use crate::scalar::NumericOperator;
    use crate::scalar::Scalar;
    use crate::scalar_fn::builtin::operators::CompareMode;
    use crate::scalar_fn::builtin::operators::CompareOperator;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    /// Returns a mask of two rows whose evaluation fails with a division by zero.
    fn failing_mask() -> VortexResult<ArrayRef> {
        let zero = buffer![0u32, 0].into_array();
        zero.numeric(zero.clone(), NumericOperator::Div)?.compare(
            zero,
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )
    }

    /// Taking rows of a masked null array keeps a fallible mask unevaluated, as masking the
    /// null array itself does.
    #[test]
    fn take_of_masked_null_skips_fallible_mask() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let masked = NullArray::new(2).into_array().mask(failing_mask()?)?;
        let taken = masked.take(buffer![1u64, 0, 1].into_array())?;
        assert_arrays_eq!(taken, NullArray::new(3), &mut ctx);
        Ok(())
    }

    /// Masking a dictionary of null values keeps a fallible mask unevaluated, in batch and
    /// single-row execution.
    #[rstest]
    #[case::null(NullArray::new(2).into_array())]
    #[case::all_invalid(PrimitiveArray::new(buffer![1i32, 2], Validity::AllInvalid).into_array())]
    fn mask_of_null_dict_skips_fallible_mask(#[case] values: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = values.take(buffer![1u64, 0].into_array())?;
        assert!(input.is::<Dict>());
        let masked = input.mask(failing_mask()?)?;
        let expected = ConstantArray::new(Scalar::null(masked.dtype().clone()), 2);
        assert!(masked.execute_scalar(0, &mut ctx)?.is_null());
        let mut probe = masked.repeated_probe();
        for row in 0..masked.len() {
            assert!(probe.execute_scalar(row, &mut ctx)?.is_null());
        }
        assert_arrays_eq!(masked, expected, &mut ctx);
        Ok(())
    }

    /// Dropping a mask over an all-null dictionary preserves errors in the dictionary's own codes
    /// while skipping the mask.
    #[test]
    fn mask_of_fallible_codes_null_dict_preserves_codes_error() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = buffer![256u32, 0]
            .into_array()
            .cast(DType::Primitive(PType::U8, Nullability::NonNullable))?;
        let values = PrimitiveArray::new(buffer![1i32, 2], Validity::AllInvalid).into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();
        let masked = dict.mask(failing_mask()?)?;

        let single = masked.execute_scalar(0, &mut ctx).unwrap_err();
        let repeated = masked
            .repeated_probe()
            .execute_scalar(0, &mut ctx)
            .unwrap_err();
        let batch = masked.execute::<Canonical>(&mut ctx).unwrap_err();

        for err in [single, repeated, batch] {
            assert!(!err.to_string().contains("division by zero"), "{err}");
        }
        Ok(())
    }
}
