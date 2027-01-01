// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::scalar_fn::builtin::mask::MaskKernel;
use vortex_array::scalar_fn::builtin::mask::MaskReduce;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;
use crate::ALPArraySlotsExt;

impl MaskReduce for ALP {
    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        // Masking sparse patches requires reading indices, fall back to kernel.
        if array.patches().is_some() {
            return Ok(None);
        }
        let masked_encoded = array.encoded().clone().mask(mask.clone())?;
        Ok(Some(
            ALP::new(masked_encoded, array.exponents(), None).into_array(),
        ))
    }
}

impl MaskKernel for ALP {
    fn mask(
        array: ArrayView<'_, Self>,
        mask: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let vortex_mask = Validity::Array(mask.not()?).execute_mask(array.len(), ctx)?;
        let masked_encoded = array.encoded().clone().mask(mask.clone())?;
        let masked_patches = array
            .patches()
            .map(|p| p.mask(&vortex_mask, ctx))
            .transpose()?
            .flatten();
        Ok(Some(
            ALP::try_new(masked_encoded, array.exponents(), masked_patches)?.into_array(),
        ))
    }
}

#[cfg(test)]
mod test {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::scalar_fn::ExactScalarFn;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::compute::conformance::mask::test_mask_conformance;
    use vortex_array::dtype::Nullability;
    use vortex_array::kernel::ExecuteParentKernel;
    use vortex_array::matcher::Matcher;
    use vortex_array::patches::Patches;
    use vortex_array::scalar::NumericOperator;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::mask::Mask as MaskExpr;
    use vortex_array::scalar_fn::builtin::mask::MaskExecuteAdaptor;
    use vortex_array::scalar_fn::builtin::mask::MaskKernel;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::ALP;
    use crate::Exponents;
    use crate::alp::array::ALPArrayExt;
    use crate::alp_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[rstest]
    #[case(buffer![10.5f32, 20.5, 30.5, 40.5, 50.5].into_array())]
    #[case(buffer![1000.123f64, 2000.456, 3000.789, 4000.012, 5000.345].into_array())]
    #[case(PrimitiveArray::from_option_iter([Some(1.1f32), None, Some(2.2), Some(3.3), None]).into_array())]
    #[case(buffer![99.99f64].into_array())]
    #[case(buffer![
        0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
        1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0
    ].into_array())]
    fn test_mask_alp_conformance(#[case] array: ArrayRef) {
        let mut ctx = SESSION.create_execution_ctx();
        let array_primitive = array.execute::<PrimitiveArray>(&mut ctx).unwrap();
        let alp = alp_encode(array_primitive.as_view(), None, &mut ctx).unwrap();
        test_mask_conformance(&alp.into_array(), &mut ctx);
    }

    #[test]
    fn test_mask_alp_with_patches() {
        use std::f64::consts::PI;
        let mut ctx = SESSION.create_execution_ctx();
        // PI doesn't encode cleanly with ALP, so it creates patches.
        let values: Vec<f64> = (0..100)
            .map(|i| if i % 4 == 3 { PI } else { 1.0 })
            .collect();
        let array = PrimitiveArray::from_iter(values);
        let alp = alp_encode(array.as_view(), None, &mut ctx).unwrap();
        assert!(alp.patches().is_some(), "expected patches");
        test_mask_conformance(&alp.into_array(), &mut ctx);
    }

    #[test]
    fn test_mask_alp_with_patches_casts_surviving_patch_values_to_nullable() {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_iter([1.234f32, f32::NAN, 2.345, f32::INFINITY, 3.456]);
        let alp = alp_encode(values.as_view(), None, &mut ctx).unwrap();
        assert!(alp.patches().is_some(), "expected patches");

        let keep_mask = BoolArray::from_iter([false, true, true, true, true]).into_array();
        let masked = <ALP as MaskKernel>::mask(alp.as_view(), &keep_mask, &mut ctx)
            .unwrap()
            .unwrap();

        let masked_alp = masked.as_opt::<ALP>().unwrap();
        let masked_patches = masked_alp.patches().unwrap();

        assert_eq!(masked.dtype().nullability(), Nullability::Nullable);
        assert_eq!(masked_patches.dtype().nullability(), Nullability::Nullable);
    }

    #[test]
    fn test_mask_all_invalid_alp_with_patches_skips_fallible_mask() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = PrimitiveArray::new(buffer![0i32, 0], Validity::AllInvalid).into_array();
        let patches = Patches::new(
            2,
            0,
            buffer![0u64].into_array(),
            PrimitiveArray::new(buffer![f32::NAN], Validity::AllInvalid).into_array(),
            None,
            &mut ctx,
        )?;
        let alp = ALP::try_new(encoded, Exponents { e: 0, f: 0 }, Some(patches))?;
        let zero = buffer![0u32, 0].into_array();
        let failing_mask = zero.numeric(zero.clone(), NumericOperator::Div)?.compare(
            zero,
            CompareOperator::Eq,
            CompareMode::TOTAL_ORDER,
        )?;
        let masked = alp.clone().into_array().mask(failing_mask)?;

        // Verify MaskExecuteAdaptor short-circuits directly before ALP::MaskKernel runs.
        let parent = ExactScalarFn::<MaskExpr>::try_match(&masked).unwrap();
        let adapted = MaskExecuteAdaptor(ALP)
            .execute_parent(alp.as_view(), parent, 0, &mut ctx)?
            .unwrap();
        assert!(ArrayRef::ptr_eq(&adapted, alp.as_array()));

        let expected = ConstantArray::new(Scalar::null(masked.dtype().clone()), 2);
        assert!(masked.execute_scalar(0, &mut ctx)?.is_null());
        let mut probe = masked.repeated_probe();
        for row in 0..masked.len() {
            assert!(probe.execute_scalar(row, &mut ctx)?.is_null());
        }
        assert_arrays_eq!(masked, expected, &mut ctx);
        Ok(())
    }
}
