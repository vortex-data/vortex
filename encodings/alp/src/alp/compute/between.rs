// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::patches::Patches;
use vortex_array::scalar::PValue;
use vortex_error::VortexResult;
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::BetweenReduce;

use crate::ALP;
use crate::ALPFloat;
use crate::alp::array::ALPArrayExt;
use crate::alp::compute::predicate::apply_patch_predicate;
use crate::alp::compute::predicate::encoded_bound;
use crate::alp::compute::predicate::encoded_range;
use crate::match_each_alp_float_ptype;

/// Rewrites a between over a patch-free array into a between over its encoded integers.
impl BetweenReduce for ALP {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        let (Some(lower), Some(upper)) = (lower.as_constant(), upper.as_constant()) else {
            return Ok(None);
        };

        // Patched rows need their exact values, which the execute kernel below supplies.
        if array.patches().is_some() {
            return Ok(None);
        }

        let nullability =
            array.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability();
        match_each_alp_float_ptype!(array.dtype().as_ptype(), |F| {
            between_impl::<F>(
                array,
                F::try_from(lower)?,
                F::try_from(upper)?,
                nullability,
                options,
            )
        })
        .map(Some)
    }
}

/// Answers a between over a patched array from its encoded integers, then re-evaluates the
/// patched rows on their exact values.
impl BetweenKernel for ALP {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(patches) = array.patches() else {
            return Ok(None);
        };
        let (Some(lower), Some(upper)) = (lower.as_constant(), upper.as_constant()) else {
            return Ok(None);
        };

        let nullability =
            array.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability();
        match_each_alp_float_ptype!(array.dtype().as_ptype(), |F| {
            between_patched_impl::<F>(
                array,
                F::try_from(lower)?,
                F::try_from(upper)?,
                &patches,
                nullability,
                options,
                ctx,
            )
        })
        .map(Some)
    }
}

/// Answers a between from the encoded integers, then re-evaluates the patched rows exactly.
fn between_patched_impl<T: NativePType + ALPFloat>(
    array: ArrayView<'_, ALP>,
    lower: T,
    upper: T,
    patches: &Patches,
    nullability: Nullability,
    options: &BetweenOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    T::ALPInt: NativePType + Into<PValue>,
{
    let encoded = between_impl::<T>(array, lower, upper, nullability, options)?;
    let lower_fn = options.lower_strict.to_predicate::<T>();
    let upper_fn = options.upper_strict.to_predicate::<T>();
    apply_patch_predicate(
        encoded,
        patches,
        |value: T| lower_fn(lower, value) & upper_fn(value, upper),
        ctx,
    )
}

fn between_impl<T: NativePType + ALPFloat>(
    array: ArrayView<'_, ALP>,
    lower: T,
    upper: T,
    nullability: Nullability,
    options: &BetweenOptions,
) -> VortexResult<ArrayRef>
where
    T::ALPInt: NativePType + Into<PValue>,
{
    let exponents = array.exponents();

    let start = encoded_bound(lower, exponents, options.lower_strict.is_strict());
    let end = encoded_bound(upper, exponents, !options.upper_strict.is_strict());
    encoded_range(array, start, end, false, nullability)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::Nullability;
    use vortex_error::VortexResult;
    use vortex_functions::between::BetweenOptions;
    use vortex_functions::between::StrictComparison;
    use vortex_session::VortexSession;

    use crate::alp::array::ALPArrayExt;
    use crate::alp::compute::between::between_impl;
    use crate::alp_encode;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn nullable_constant_answer_keeps_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = PrimitiveArray::from_option_iter([Some(1.234f32), None, Some(1.234)]);
        let encoded = alp_encode(array.as_view(), None, &mut ctx)?;
        assert!(encoded.patches().is_none());

        let options = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::NonStrict,
        };
        let res = between_impl(
            encoded.as_view(),
            f32::NAN,
            2.0,
            Nullability::Nullable,
            &options,
        )?;
        let expected = BoolArray::from_iter([Some(false), None, Some(false)]);
        assert_arrays_eq!(res, expected, &mut ctx);
        Ok(())
    }
}
