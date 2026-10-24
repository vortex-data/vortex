// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use itertools::Itertools;
use num_traits::AsPrimitive;
use num_traits::CheckedAdd;
use num_traits::NumOps;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::DecimalArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::match_each_decimal_value_type;
use vortex_array::scalar::DecimalValue;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_mask::Mask;

use super::SumState;
use super::checked_add_sum_states;
use super::primitive::sum_signed_valid;
use super::sum_signed_all;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::NativePType;

/// Accumulate a decimal array into the sum state.
/// Returns Ok(true) if saturated (overflow), Ok(false) if not.
pub(crate) fn accumulate_decimal(
    inner: &mut SumState,
    return_dtype: &DType,
    d: &DecimalArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    let mask = d.as_ref().validity()?.execute_mask(d.as_ref().len(), ctx)?;
    let validity = match &mask {
        Mask::AllTrue(_) => None,
        Mask::Values(mask_values) => Some(mask_values.bit_buffer()),
        Mask::AllFalse(_) => {
            return Ok(false);
        }
    };

    if let Some(sum) = sum_narrow_decimal(d, validity) {
        return checked_add_sum_states(inner, return_dtype, &SumState::Decimal(sum));
    }

    let SumState::Decimal(value) = inner else {
        vortex_panic!("expected decimal sum state for decimal input");
    };
    let dtype = return_dtype
        .as_decimal_opt()
        .vortex_expect("decimal sum result dtype");

    let values_type = dtype.canonical_values_type();
    Ok(match_each_decimal_value_type!(d.values_type(), |T| {
        match_each_decimal_value_type!(values_type, |I| {
            accumulate_decimal_typed::<T, I>(value, d, validity, *dtype)
        })
    }))
}

fn accumulate_decimal_typed<T, I>(
    value: &mut DecimalValue,
    array: &DecimalArray,
    validity: Option<&BitBuffer>,
    output_dtype: DecimalDType,
) -> bool
where
    T: NativeDecimalType + AsPrimitive<I>,
    I: NativeDecimalType + NumOps + CheckedAdd,
    bool: AsPrimitive<I>,
    DecimalValue: From<I>,
{
    let initial: I = value
        .cast()
        .vortex_expect("cannot fail to cast initial value");
    match sum_decimal_value(initial, array.buffer::<T>(), validity, output_dtype) {
        Some(v) => *value = v,
        None => return true,
    }
    false
}

/// Sum values stored in at most 32 bits with the vectorized `i64` integer sums.
///
/// Returns `None` for wider values, or if the `i64` sum overflows, which a wider result type can
/// still hold. The caller then sums the values in the result type.
fn sum_narrow_decimal(d: &DecimalArray, validity: Option<&BitBuffer>) -> Option<DecimalValue> {
    match d.values_type() {
        DecimalType::I8 => sum_narrow(&d.buffer::<i8>(), validity),
        DecimalType::I16 => sum_narrow(&d.buffer::<i16>(), validity),
        DecimalType::I32 => sum_narrow(&d.buffer::<i32>(), validity),
        DecimalType::I64 | DecimalType::I128 | DecimalType::I256 => None,
    }
}

fn sum_narrow<T>(values: &[T], validity: Option<&BitBuffer>) -> Option<DecimalValue>
where
    T: NativePType + AsPrimitive<i64>,
{
    let mut sum = 0i64;
    let overflow = match validity {
        Some(valid) => sum_signed_valid(&mut sum, values, valid),
        None => sum_signed_all(&mut sum, values),
    };

    (!overflow).then(|| DecimalValue::from(sum))
}

fn sum_decimal_value<T, I>(
    initial: I,
    values: Buffer<T>,
    validity: Option<&BitBuffer>,
    output_dtype: DecimalDType,
) -> Option<DecimalValue>
where
    T: AsPrimitive<I>,
    I: NumOps + CheckedAdd + Copy + NativeDecimalType + 'static,
    bool: AsPrimitive<I>,
    DecimalValue: From<I>,
{
    let sum = match validity {
        Some(v) => sum_decimal_with_validity(values, v, initial),
        None => sum_decimal(values, initial),
    };

    sum.map(DecimalValue::from)
        // We have to make sure that the decimal value fits the precision of the decimal dtype.
        .filter(|v| v.fits_in_precision(output_dtype))
}

fn sum_decimal<T: AsPrimitive<I>, I: Copy + CheckedAdd + 'static>(
    values: Buffer<T>,
    initial: I,
) -> Option<I> {
    let mut sum = initial;
    for v in values.iter() {
        let v: I = v.as_();
        sum = CheckedAdd::checked_add(&sum, &v)?;
    }
    Some(sum)
}

fn sum_decimal_with_validity<T, I>(values: Buffer<T>, validity: &BitBuffer, initial: I) -> Option<I>
where
    T: AsPrimitive<I>,
    I: NumOps + CheckedAdd + Copy + 'static,
    bool: AsPrimitive<I>,
{
    let mut sum = initial;
    for (v, valid) in values.iter().zip_eq(validity) {
        let v: I = v.as_() * valid.as_();

        sum = CheckedAdd::checked_add(&sum, &v)?;
    }
    Some(sum)
}

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use vortex_buffer::Buffer;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateDTypes;
    use vortex_array::aggregate_fn::AggregateFnVTable;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::NativeDecimalType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::dtype::i256;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::sum::Sum;
    use crate::sum::SumPartial;
    use crate::sum::SumState;
    use crate::sum::sum;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    /// A partial whose running decimal sum is `value` (test-only helper bypassing scalar parsing).
    fn partial_with_decimal(value: DecimalValue) -> SumPartial {
        SumPartial {
            current: Some(SumState::Decimal(value)),
        }
    }

    #[test]
    fn sum_decimal_basic() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![100i16, 200, 300],
            DecimalDType::new(4, 2),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(14, 2), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(600i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_with_nulls() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![100i16, 200, 300, 400],
            DecimalDType::new(4, 2),
            Validity::from_iter([true, false, true, true]),
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(14, 2), Nullable),
            Some(ScalarValue::from(DecimalValue::from(800i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_negative_values() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![100i16, -200, 300, -50],
            DecimalDType::new(4, 2),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(14, 2), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(150i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_near_i32_max() -> VortexResult<()> {
        let near_max = i64::from(i32::MAX) - 1000;
        let decimal = DecimalArray::new(
            buffer![near_max, 500, 400],
            DecimalDType::new(10, 2),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected_sum = near_max + 500 + 400;
        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(20, 2), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(expected_sum))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_large_i64_values() -> VortexResult<()> {
        let large_val = i128::from(i64::MAX) / 4;
        let decimal = DecimalArray::new(
            buffer![large_val, large_val, large_val, large_val + 1],
            DecimalDType::new(19, 0),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected_sum = large_val * 4 + 1;
        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(29, 0), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(expected_sum))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_ignores_values_under_nulls() -> VortexResult<()> {
        // 100 rows cover a full 64-row validity word and the partial word after it.
        let values = (0..100i32).map(|i| if i % 3 == 0 { i32::MAX } else { i });
        let validity = Validity::from_iter((0..100).map(|i| i % 3 != 0));
        let expected: i64 = (0..100).filter(|i| i % 3 != 0).sum();
        let decimal = DecimalArray::new(
            values.collect::<Buffer<_>>(),
            DecimalDType::new(9, 0),
            validity,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(19, 0), Nullable),
            Some(ScalarValue::from(DecimalValue::from(expected))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_i64_overflow_fits_result() -> VortexResult<()> {
        // Eleven valid values of 10^18 - 1 overflow i64 but fit the i128 storage of precision 28.
        let max = 999_999_999_999_999_999i64;
        let values = (0..12).map(|i| if i == 5 { i64::MIN } else { max });
        let decimal = DecimalArray::new(
            values.collect::<Buffer<_>>(),
            DecimalDType::new(18, 0),
            Validity::from_iter((0..12).map(|i| i != 5)),
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(28, 0), Nullable),
            Some(ScalarValue::from(DecimalValue::from(i128::from(max) * 11))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_preserves_scale() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![12345i32, 67890i32, 11111i32],
            DecimalDType::new(6, 4),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(16, 4), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(91346i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_single_value() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![42i16],
            DecimalDType::new(3, 1),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(13, 1), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(42i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_all_nulls_except_one() -> VortexResult<()> {
        let decimal = DecimalArray::new(
            buffer![100i16, 200, 300, 400],
            DecimalDType::new(4, 2),
            Validity::from_iter([false, false, true, false]),
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(14, 2), Nullable),
            Some(ScalarValue::from(DecimalValue::from(300i32))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_overflow_detection() -> VortexResult<()> {
        let max_val = i128::MAX / 2;
        let decimal = DecimalArray::new(
            buffer![max_val, max_val, max_val],
            DecimalDType::new(38, 0),
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        let result = sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())?;

        let expected_sum =
            i256::from_i128(max_val) + i256::from_i128(max_val) + i256::from_i128(max_val);
        let expected = Scalar::try_new(
            DType::Decimal(DecimalDType::new(48, 0), Nullability::NonNullable),
            Some(ScalarValue::from(DecimalValue::from(expected_sum))),
        )?;

        assert_eq!(result, expected);
        Ok(())
    }

    #[test]
    fn sum_decimal_i256_overflow() -> VortexResult<()> {
        let decimal_dtype = DecimalDType::new(76, 0);
        let max = i256::MAX_BY_PRECISION[76];
        let decimal = DecimalArray::new(
            buffer![max; 6],
            decimal_dtype,
            Validity::AllValid,
            &mut SESSION.create_execution_ctx(),
        );

        assert_eq!(
            sum(&decimal.into_array(), &mut SESSION.create_execution_ctx())
                .vortex_expect("operation should succeed in test"),
            Scalar::null(DType::Decimal(decimal_dtype, Nullable))
        );
        Ok(())
    }

    #[test]
    fn sum_decimal_near_precision_boundary() -> VortexResult<()> {
        // Input precision 4 → return precision min(76, 4+10) = 14.
        // Native type for precision 14 is I64 (max precision 18), so 14 < 18.
        // Merge partials to push state near (but under) 10^14.
        let input_dtype = DType::Decimal(DecimalDType::new(4, 0), Nullability::NonNullable);
        let options = NumericalAggregateOpts::default();
        let dtypes = AggregateDTypes::try_new(&Sum, &options, input_dtype)?;

        let near_limit = partial_with_decimal(DecimalValue::from(99_999_999_999_990i64));
        // Add a small value that keeps us just under 10^14.
        let small = partial_with_decimal(DecimalValue::from(9i64));
        let state = Sum.merge_partials(dtypes.args(&options), near_limit, small)?;

        let result = Sum.to_scalar(dtypes.args(&options), &state)?;
        assert!(!result.is_null());
        assert_eq!(
            result.as_decimal().decimal_value(),
            Some(DecimalValue::I256(i256::from_i128(99_999_999_999_999)))
        );
        Ok(())
    }

    #[test]
    fn sum_decimal_precision_overflow_within_i256() -> VortexResult<()> {
        // Input precision 4 → return precision 14. Native I64 (max 18).
        // The max representable value for precision 14 is 10^14 - 1.
        // When the sum reaches exactly 10^14, fits_in_precision fails even though
        // i256 arithmetic does not overflow. This tests the precision-based
        // saturation path in merge_partials.
        let input_dtype = DType::Decimal(DecimalDType::new(4, 0), Nullability::NonNullable);
        let options = NumericalAggregateOpts::default();
        let dtypes = AggregateDTypes::try_new(&Sum, &options, input_dtype)?;

        let near_limit = partial_with_decimal(DecimalValue::from(99_999_999_999_999i64));
        // Push the sum to exactly 10^14, exceeding precision 14.
        let one_more = partial_with_decimal(DecimalValue::from(1i64));
        let state = Sum.merge_partials(dtypes.args(&options), near_limit, one_more)?;

        let result = Sum.to_scalar(dtypes.args(&options), &state)?;
        assert!(result.is_null());
        assert_eq!(
            result.dtype(),
            &DType::Decimal(DecimalDType::new(14, 0), Nullable)
        );
        Ok(())
    }

    #[test]
    fn sum_decimal_precision_overflow_negative() -> VortexResult<()> {
        // Same setup but with negative values: sum reaches -10^14.
        let input_dtype = DType::Decimal(DecimalDType::new(4, 0), Nullability::NonNullable);
        let options = NumericalAggregateOpts::default();
        let dtypes = AggregateDTypes::try_new(&Sum, &options, input_dtype)?;

        let near_limit = partial_with_decimal(DecimalValue::from(-99_999_999_999_999i64));
        let one_more = partial_with_decimal(DecimalValue::from(-1i64));
        let state = Sum.merge_partials(dtypes.args(&options), near_limit, one_more)?;

        let result = Sum.to_scalar(dtypes.args(&options), &state)?;
        assert!(result.is_null());
        Ok(())
    }

    #[test]
    fn sum_decimal_accumulate_precision_overflow() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Test precision overflow via the accumulate_decimal path (not merge_partials).
        // Input precision 28 (I128 storage) → return precision min(76, 38) = 38.
        // Native for precision 38 is I128 (max 38), so 38 = 38.
        // Use precision 27 → return 37. Native for 37 is I128 (max 38), so 37 < 38.
        //
        // We seed the state close to 10^37, then accumulate a real array that pushes it over.
        let input_dtype = DType::Decimal(DecimalDType::new(27, 0), Nullability::NonNullable);
        let options = NumericalAggregateOpts::default();
        let dtypes = AggregateDTypes::try_new(&Sum, &options, input_dtype)?;
        assert_eq!(
            dtypes.return_dtype,
            DType::Decimal(DecimalDType::new(37, 0), Nullable)
        );

        let near_limit_val: i128 = 10i128.pow(37) - 1;
        let mut state = partial_with_decimal(DecimalValue::from(near_limit_val));

        // Now accumulate a real i128 array with a single element = 1 to overflow precision.
        let decimal = DecimalArray::new(
            buffer![1i128],
            DecimalDType::new(27, 0),
            Validity::AllValid,
            &mut ctx,
        );

        // Drive accumulate through the vtable directly.
        let columnar = vortex_array::Columnar::Canonical(vortex_array::Canonical::Decimal(decimal));
        Sum.accumulate(dtypes.args(&options), &mut state, &columnar, &mut ctx)?;

        let result = Sum.to_scalar(dtypes.args(&options), &state)?;
        assert!(result.is_null());
        Ok(())
    }
}
