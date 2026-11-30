// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::arrays::Widen;
use vortex_array::arrays::widen::WidenArraySlotsExt;
use vortex_array::arrays::widen::compute::constant_fits_values;
use vortex_array::arrays::widen::compute::constant_in_values_dtype;
use vortex_error::VortexResult;

use crate::between::BetweenOptions;
use crate::between::BetweenReduce;
use crate::between::as_two_compares;
use crate::builtins::ArrayFunctions;

impl BetweenReduce for Widen {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
    ) -> VortexResult<Option<ArrayRef>> {
        let values = array.values();

        if let (Some(lower), Some(upper)) = (lower.as_constant(), upper.as_constant())
            && constant_fits_values(lower, values.dtype()) == Some(true)
            && constant_fits_values(upper, values.dtype()) == Some(true)
        {
            let lower = constant_in_values_dtype(lower, values, array.len())?;
            let upper = constant_in_values_dtype(upper, values, array.len())?;
            return values
                .clone()
                .between(lower, upper, options.clone())
                .map(Some);
        }

        // Each compare of a `Widen` with an accepted bound runs the compare kernel of `Widen`
        // without decoding `array`. For floats, `Widen::compare` only handles another `Widen` or
        // a non-NaN constant bit-exact in `values.dtype()`. Any other bound declines, so that
        // `Between` decodes the `Widen` once.
        let is_float = values.dtype().is_float();
        let is_operand = |bound: &ArrayRef| {
            if let Some(constant) = bound.as_constant() {
                !is_float || constant_fits_values(constant, values.dtype()) == Some(true)
            } else {
                bound.is::<Widen>()
            }
        };
        if !is_operand(lower) || !is_operand(upper) {
            return Ok(None);
        }

        as_two_compares(array.array(), lower, upper, options).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::Canonical;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::ScalarFn;
    use vortex_array::arrays::Widen;
    use vortex_array::arrays::WidenArray;
    use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::half::f16;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::ScalarFnVTable;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::between::Between;
    use crate::between::BetweenOptions;
    use crate::between::BetweenReduce;
    use crate::between::StrictComparison;
    use crate::builtins::ArrayFunctions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        session
    });

    /// Returns `array` executed to its canonical form.
    fn canonical(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        Ok(array.clone().execute::<Canonical>(ctx)?.into_array())
    }

    /// Returns a `Widen` of the `logical` type over `values`, with the nullability of `values`.
    fn widen(values: impl IntoArray, logical: PType) -> WidenArray {
        let values = values.into_array();
        let dtype = DType::Primitive(logical, values.dtype().nullability());
        WidenArray::try_new(values, dtype).vortex_expect("fixture values are narrower integers")
    }

    /// Returns a `Widen` of the `parent` decimal dtype over `values`, with their nullability.
    fn widen_decimal(values: impl IntoArray, parent: DecimalDType) -> VortexResult<WidenArray> {
        let values = values.into_array();
        let dtype = DType::Decimal(parent, values.dtype().nullability());
        WidenArray::try_new(values, dtype)
    }

    /// Returns partially valid decimal values at both ends of the child precision.
    fn partially_valid_decimal(parent: DecimalDType) -> VortexResult<WidenArray> {
        widen_decimal(
            DecimalArray::from_option_iter(
                [Some(-99_999i32), None, Some(0), Some(99_999)],
                DecimalDType::new(5, 2),
            ),
            parent,
        )
    }

    /// Returns `value` as a scalar of the `parent` dtype, or a null scalar.
    fn decimal_scalar(
        value: Option<i64>,
        parent: DecimalDType,
        nullability: Nullability,
    ) -> Scalar {
        match value {
            Some(value) => Scalar::decimal(DecimalValue::I64(value), parent, nullability),
            None => Scalar::null(DType::Decimal(parent, Nullability::Nullable)),
        }
    }

    /// Constant bounds inside the range of the values run on the values, and the other bounds run as
    /// two compares. The strict lower and non-strict upper bounds check an exclusive and an inclusive
    /// edge.
    #[rstest]
    fn test_between_constant_bounds(
        #[values(-129i64, -128, 0, 128)] lower: i64,
        #[values(-128i64, 0, 127, 128)] upper: i64,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let values = PrimitiveArray::from_option_iter([Some(-128i8), None, Some(0), Some(127)]);
        let array = widen(values, PType::I64).into_array();
        let lower = ConstantArray::new(lower, array.len()).into_array();
        let upper = ConstantArray::new(upper, array.len()).into_array();
        let options = BetweenOptions {
            lower_strict: StrictComparison::Strict,
            upper_strict: StrictComparison::NonStrict,
        };

        let between = array
            .clone()
            .between(lower.clone(), upper.clone(), options.clone())?;

        let expected = canonical(&array, &mut ctx)?.between(lower, upper, options)?;
        assert_arrays_eq!(between, expected, &mut ctx);

        Ok(())
    }

    /// Nullable bounds, in range or null, give a nullable result over non-nullable values.
    #[rstest]
    #[case::in_range(
        Scalar::primitive(-1i64, Nullability::Nullable),
        Scalar::primitive(0i64, Nullability::Nullable),
    )]
    #[case::null(
        Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
        Scalar::primitive(0i64, Nullability::Nullable)
    )]
    fn test_between_nullable_bounds(
        #[case] lower: Scalar,
        #[case] upper: Scalar,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = widen(buffer![-128i8, 0, 127], PType::I64).into_array();
        let lower = ConstantArray::new(lower, array.len()).into_array();
        let upper = ConstantArray::new(upper, array.len()).into_array();
        let options = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::NonStrict,
        };

        let between = array
            .clone()
            .between(lower.clone(), upper.clone(), options.clone())?;

        let expected = canonical(&array, &mut ctx)?.between(lower, upper, options)?;
        assert_arrays_eq!(between, expected, &mut ctx);

        Ok(())
    }

    /// A `Widen` bound runs as two compares, and any other array bound declines.
    #[rstest]
    #[case::widen(
        widen(PrimitiveArray::from_option_iter([Some(-129i16), None, Some(128)]), PType::I64)
            .into_array()
    )]
    #[case::primitive(PrimitiveArray::from_option_iter([Some(-129i64), None, Some(128)]).into_array())]
    fn test_between_array_bound(#[case] lower: ArrayRef) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = widen(buffer![-128i8, 0, 127], PType::I64).into_array();
        let upper = ConstantArray::new(0i64, array.len()).into_array();
        let options = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::NonStrict,
        };

        let between = array
            .clone()
            .between(lower.clone(), upper.clone(), options.clone())?;

        let expected =
            canonical(&array, &mut ctx)?.between(canonical(&lower, &mut ctx)?, upper, options)?;
        assert_arrays_eq!(between, expected, &mut ctx);

        Ok(())
    }

    #[rstest]
    #[case::inside(Some(-99_999), Some(99_999))]
    #[case::outside(Some(-100_000), Some(100_000))]
    #[case::below(Some(-100_001), Some(-100_000))]
    #[case::above(Some(100_000), Some(100_001))]
    #[case::reversed(Some(99_999), Some(-99_999))]
    #[case::null_lower(None, Some(99_999))]
    #[case::null_upper(Some(-99_999), None)]
    fn test_decimal_between(
        #[case] lower: Option<i64>,
        #[case] upper: Option<i64>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let parent = DecimalDType::new(18, 2);
        let array = partially_valid_decimal(parent)?.into_array();
        let lower = ConstantArray::new(
            decimal_scalar(lower, parent, Nullability::Nullable),
            array.len(),
        )
        .into_array();
        let upper = ConstantArray::new(
            decimal_scalar(upper, parent, Nullability::Nullable),
            array.len(),
        )
        .into_array();
        let options = BetweenOptions {
            lower_strict: StrictComparison::Strict,
            upper_strict: StrictComparison::NonStrict,
        };

        let result = array
            .clone()
            .between(lower.clone(), upper.clone(), options.clone())?;
        let expected = canonical(&array, &mut ctx)?.between(lower, upper, options)?;
        assert_arrays_eq!(result, expected, &mut ctx);

        Ok(())
    }

    #[test]
    fn test_float_between_pushdown_and_decline() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let f16_to_f64 = widen(
            PrimitiveArray::from_option_iter([
                Some(-f16::NAN),
                Some(f16::NEG_INFINITY),
                Some(f16::from_f32(-1.5)),
                Some(f16::NEG_ZERO),
                Some(f16::ZERO),
                Some(f16::from_f32(0.5)),
                Some(f16::ONE),
                None,
                Some(f16::INFINITY),
                Some(f16::NAN),
            ]),
            PType::F64,
        );
        let len = f16_to_f64.len();
        let f64_const = |v: f64| ConstantArray::new(v, len).into_array();
        let non_strict = BetweenOptions {
            lower_strict: StrictComparison::NonStrict,
            upper_strict: StrictComparison::NonStrict,
        };

        // Exact non-NaN bounds push down to `values.between(...)` in one pass at `f16`.
        for (lo, hi) in [
            (-0.0_f64, 0.0_f64),
            (0.0_f64, 1.0_f64),
            (f64::NEG_INFINITY, f64::INFINITY),
            (f16::MIN.to_f64(), f16::MAX.to_f64()),
        ] {
            let lower = f64_const(lo);
            let upper = f64_const(hi);
            let reduced = Widen::between(f16_to_f64.as_view(), &lower, &upper, &non_strict)?
                .expect("exact non-NaN float bounds must push down");
            let sfn = reduced.as_::<ScalarFn>();
            assert_eq!(sfn.scalar_fn().id(), Between.id());
            assert_eq!(sfn.get_child(0).dtype().as_ptype(), PType::F16);
        }

        // A `Widen` bound paired with an exact constant uses `as_two_compares` without decoding.
        let widen_lower = widen(PrimitiveArray::from_iter([-1.0_f32; 10]), PType::F64).into_array();
        let exact_upper = f64_const(1.0_f64);
        assert!(
            Widen::between(
                f16_to_f64.as_view(),
                &widen_lower,
                &exact_upper,
                &non_strict
            )?
            .is_some()
        );

        // Non-exact or NaN float constant bounds must decline so `Between` decodes once.
        for (lower, upper) in [
            (f64_const(0.1_f64), f64_const(0.9_f64)),
            (f64_const(0.0_f64), f64_const(0.9_f64)),
            (f64_const(0.1_f64), f64_const(1.0_f64)),
            (f64_const(f64::NAN), f64_const(1.0_f64)),
            (f64_const(-f64::NAN), f64_const(1.0_f64)),
            (f64_const(0.0_f64), f64_const(f64::NAN)),
            (widen_lower.clone(), f64_const(0.9_f64)),
        ] {
            assert!(
                Widen::between(f16_to_f64.as_view(), &lower, &upper, &non_strict)?.is_none(),
                "non-exact or NaN float bound must decline"
            );
        }

        // Verify full execution parity against canonical across all strictness combinations,
        // exact, non-exact, NaN, Widen, and nullable bounds on both f16->f64 and f16->f32.
        let f16_to_f64_arr = f16_to_f64.into_array();
        let canonical_f64 = canonical(&f16_to_f64_arr, &mut ctx)?;
        let null_f64 = ConstantArray::new(
            Scalar::null(DType::Primitive(PType::F64, Nullability::Nullable)),
            len,
        )
        .into_array();
        let bound_pairs = [
            (f64_const(-0.0_f64), f64_const(0.0_f64)),
            (f64_const(0.0_f64), f64_const(1.0_f64)),
            (f64_const(0.1_f64), f64_const(0.9_f64)),
            (f64_const(0.0_f64), f64_const(0.9_f64)),
            (f64_const(f64::NAN), f64_const(1.0_f64)),
            (f64_const(-0.0_f64), f64_const(f64::NAN)),
            (widen_lower, f64_const(1.0_f64)),
            (null_f64.clone(), f64_const(0.5_f64)),
            (f64_const(0.0_f64), null_f64),
        ];
        for lower_strict in [StrictComparison::NonStrict, StrictComparison::Strict] {
            for upper_strict in [StrictComparison::NonStrict, StrictComparison::Strict] {
                let options = BetweenOptions {
                    lower_strict,
                    upper_strict,
                };
                for (lower, upper) in &bound_pairs {
                    let actual = f16_to_f64_arr.clone().between(
                        lower.clone(),
                        upper.clone(),
                        options.clone(),
                    )?;
                    let expected = canonical_f64.clone().between(
                        canonical(lower, &mut ctx)?,
                        canonical(upper, &mut ctx)?,
                        options.clone(),
                    )?;
                    assert_arrays_eq!(actual, expected, &mut ctx);
                }
            }
        }

        // Also cover f16->f32 and f32->f64 float Widens.
        let f16_to_f32 = widen(
            buffer![f16::NEG_ZERO, f16::ZERO, f16::ONE, f16::NAN],
            PType::F32,
        )
        .into_array();
        let canonical_f32 = canonical(&f16_to_f32, &mut ctx)?;
        for (lo, hi) in [(-0.0_f32, 1.0_f32), (0.1_f32, 0.9_f32), (f32::NAN, 1.0_f32)] {
            let lower = ConstantArray::new(lo, 4).into_array();
            let upper = ConstantArray::new(hi, 4).into_array();
            let actual =
                f16_to_f32
                    .clone()
                    .between(lower.clone(), upper.clone(), non_strict.clone())?;
            let expected = canonical_f32
                .clone()
                .between(lower, upper, non_strict.clone())?;
            assert_arrays_eq!(actual, expected, &mut ctx);
        }

        Ok(())
    }
}
