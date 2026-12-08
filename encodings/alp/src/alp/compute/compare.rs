// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::Bounded;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::PValue;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;
use crate::ALPFloat;
use crate::alp::compute::predicate::apply_patch_predicate;
use crate::alp::compute::predicate::encoded_bound;
use crate::alp::compute::predicate::encoded_range;
use crate::match_each_alp_float_ptype;

impl CompareKernel for ALP {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(const_scalar) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(pscalar) = const_scalar.as_primitive_opt() else {
            return Ok(None);
        };
        if pscalar.ptype() != lhs.dtype().as_ptype() {
            return Ok(None);
        }

        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        match_each_alp_float_ptype!(pscalar.ptype(), |T| {
            let value = pscalar
                .typed_value::<T>()
                .vortex_expect("compare adaptor strips null constants");
            alp_scalar_compare(lhs, value, operator, nullability, ctx).map(Some)
        })
    }
}

/// Compares an ALP array to a constant without decoding it.
///
/// The integer bounds follow the decoded floats in total order. Equality can cover several
/// adjacent integers when rounding maps them to the same float. Patched rows compare directly.
fn alp_scalar_compare<F>(
    alp: ArrayView<'_, ALP>,
    value: F,
    operator: CompareOperator,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    F: ALPFloat + NativePType,
    F::ALPInt: NativePType + Into<PValue>,
{
    let exponents = alp.exponents();
    let bound = |strict| encoded_bound(value, exponents, strict);
    let min = Some(F::ALPInt::min_value());
    let (start, end) = match operator {
        CompareOperator::Lt => (min, bound(false)),
        CompareOperator::Lte => (min, bound(true)),
        CompareOperator::Gte => (bound(false), None),
        CompareOperator::Gt => (bound(true), None),
        CompareOperator::Eq | CompareOperator::NotEq => (bound(false), bound(true)),
    };
    let encoded = encoded_range(
        alp,
        start,
        end,
        operator == CompareOperator::NotEq,
        nullability,
    )?;

    let Some(patches) = alp.patches() else {
        return Ok(encoded);
    };
    let predicate = operator.to_predicate::<F>();
    apply_patch_predicate(encoded, &patches, |patch| predicate(patch, value), ctx)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::builtin::compare::Compare;
    use vortex_array::scalar_fn::builtin::operators::CompareMode;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::alp_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    const ALL_OPERATORS: [CompareOperator; 6] = [
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Lt,
        CompareOperator::Lte,
        CompareOperator::Gt,
        CompareOperator::Gte,
    ];

    /// A comparison in which the zeros are equal must give the same result for an ALP array as for
    /// its values, whether the kernel engages or not.
    #[rstest]
    #[case::positive_zero(0.0f32)]
    #[case::negative_zero(-0.0f32)]
    fn zeros_equal_compare_with_zero_matches_primitive(#[case] constant: f32) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::from_iter([0.0f32, -0.0, 1.5, -1.5, 1.234, f32::NAN, -2.5]);
        let encoded = alp_encode(array.as_view(), None, &mut ctx)?;
        let rhs = ConstantArray::new(constant, array.len()).into_array();

        let mode = CompareMode::new(FloatOrder::ZerosEqual);

        for operator in ALL_OPERATORS {
            let actual =
                Compare::try_new(encoded.clone().into_array(), rhs.clone(), operator, mode)?
                    .into_array();
            let expected =
                Compare::try_new(array.clone().into_array(), rhs.clone(), operator, mode)?
                    .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn compare_nullable_constant_result_keeps_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::from_option_iter([Some(1.234f32), None, Some(1.234)]);
        let encoded = alp_encode(array.as_view(), None, &mut ctx)?;
        assert!(encoded.patches().is_none());

        let actual = alp_scalar_compare(
            encoded.as_view(),
            1.234444f32,
            CompareOperator::Eq,
            Nullability::Nullable,
            &mut ctx,
        )?;
        let expected = BoolArray::from_iter([Some(false), None, Some(false)]);
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn compare_to_null() {
        let array = PrimitiveArray::from_iter([1.234f32; 10]);
        let encoded =
            alp_encode(array.as_view(), None, &mut SESSION.create_execution_ctx()).unwrap();

        let other = ConstantArray::new(
            Scalar::null(DType::Primitive(PType::F32, Nullability::Nullable)),
            array.len(),
        );

        let r = encoded
            .into_array()
            .compare(
                other.into_array(),
                CompareOperator::Eq,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        // Comparing to null yields null results
        let expected = BoolArray::from_iter([None::<bool>; 10]);
        assert_arrays_eq!(r, expected, &mut SESSION.create_execution_ctx());
    }
}
