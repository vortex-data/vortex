// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Focused tests for decimal scalar casting, checked arithmetic, conversions, and precision bounds.
//!
//! Cross-width `DecimalValue` `Eq`/`PartialOrd`/`Hash` coherence and general decimal casting are
//! covered by `scalar::tests::hegel`.

use rstest::rstest;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_set::HashSet;

use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::DecimalType;
use crate::dtype::MAX_PRECISION;
use crate::dtype::MAX_SCALE;
use crate::dtype::NativeDecimalType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::half::f16;
use crate::dtype::i256;
use crate::scalar::DecimalScalar;
use crate::scalar::DecimalValue;
use crate::scalar::NumericOperator;
use crate::scalar::Scalar;
use crate::scalar::ScalarValue;
use crate::scalar::decimal_numeric_result_dtype;

#[test]
#[allow(clippy::mutable_key_type)]
fn decimal_scalars_differing_only_in_nullability_hash_equal() {
    let decimal_dtype = DecimalDType::new(5, 2);
    let non_nullable = Scalar::decimal(
        DecimalValue::I32(12345),
        decimal_dtype,
        Nullability::NonNullable,
    );
    let nullable = Scalar::decimal(
        DecimalValue::I32(12345),
        decimal_dtype,
        Nullability::Nullable,
    );
    let (non_nullable, nullable) = (non_nullable.as_decimal(), nullable.as_decimal());
    assert_eq!(non_nullable, nullable);

    let set: HashSet<_> = [non_nullable, nullable].into_iter().collect();
    assert_eq!(set.len(), 1);
}

#[rstest]
#[case::exceeds_precision(
    DType::Decimal(DecimalDType::new(2, 0), Nullability::NonNullable),
    Some(ScalarValue::Decimal(DecimalValue::I8(100)))
)]
#[case::null_for_non_nullable(
    DType::Decimal(DecimalDType::new(2, 0), Nullability::NonNullable),
    None
)]
#[case::non_decimal_value(
    DType::Decimal(DecimalDType::new(2, 0), Nullability::Nullable),
    Some(ScalarValue::Bool(true))
)]
fn decimal_scalar_try_new_rejects_values_invalid_for_dtype(
    #[case] dtype: DType,
    #[case] value: Option<ScalarValue>,
) {
    assert!(DecimalScalar::try_new(&dtype, value.as_ref()).is_err());
}

#[rstest]
#[case::u16_max(
    DecimalValue::I32(6_553_500),
    DecimalDType::new(10, 2),
    PType::U16,
    true
)]
#[case::u16_overflow(
    DecimalValue::I32(6_553_600),
    DecimalDType::new(10, 2),
    PType::U16,
    false
)]
#[case::u8_overflow(DecimalValue::I32(25_600), DecimalDType::new(10, 2), PType::U8, false)]
#[case::i8_overflow(DecimalValue::I32(100_000), DecimalDType::new(10, 0), PType::I8, false)]
#[case::i16_max(
    DecimalValue::I32(3_276_700),
    DecimalDType::new(10, 2),
    PType::I16,
    true
)]
#[case::i16_min(DecimalValue::I32(-3_276_800), DecimalDType::new(10, 2), PType::I16, true)]
#[case::i16_overflow(
    DecimalValue::I32(3_276_800),
    DecimalDType::new(10, 2),
    PType::I16,
    false
)]
#[case::neg_to_unsigned(DecimalValue::I32(-5_000), DecimalDType::new(10, 2), PType::U32, false)]
#[case::u64_max(
    DecimalValue::I128(i128::from(u64::MAX)),
    DecimalDType::new(21, 0),
    PType::U64,
    true
)]
#[case::u64_overflow(
    DecimalValue::I128(i128::MAX),
    DecimalDType::new(39, 0),
    PType::U64,
    false
)]
#[case::i256_overflow(
    DecimalValue::I256(i256::from_i128(i128::MAX) + i256::ONE),
    DecimalDType::new(40, 0),
    PType::I64,
    false
)]
fn test_decimal_to_int_boundaries(
    #[case] value: DecimalValue,
    #[case] dtype: DecimalDType,
    #[case] target: PType,
    #[case] should_succeed: bool,
) {
    let scalar = Scalar::decimal(value, dtype, Nullability::NonNullable);
    let res = scalar.cast(&DType::Primitive(target, Nullability::NonNullable));
    assert_eq!(res.is_ok(), should_succeed, "casting {value} to {target}");
}

#[test]
fn test_decimal_cast_exact_and_lossy_and_unsupported() -> VortexResult<()> {
    // Decimal truncation to int & scale-up / scale-down.
    let d = Scalar::decimal(
        DecimalValue::I32(12_345),
        DecimalDType::new(10, 2),
        Nullability::NonNullable,
    );
    assert_eq!(
        i32::try_from(&d.cast(&DType::Primitive(PType::I32, Nullability::NonNullable))?)?,
        123
    );
    let widened = d.cast(&DType::Decimal(
        DecimalDType::new(20, 4),
        Nullability::NonNullable,
    ))?;
    assert_eq!(
        widened.as_decimal().decimal_value(),
        Some(DecimalValue::I128(1_234_500))
    );
    let narrowed = widened.cast(&DType::Decimal(
        DecimalDType::new(10, 2),
        Nullability::NonNullable,
    ))?;
    assert_eq!(
        narrowed.as_decimal().decimal_value(),
        Some(DecimalValue::I64(12_345))
    );

    // Lossy scale reduction fails.
    let lossy = Scalar::decimal(
        DecimalValue::I64(1_234_567),
        DecimalDType::new(10, 4),
        Nullability::NonNullable,
    )
    .cast(&DType::Decimal(
        DecimalDType::new(10, 2),
        Nullability::NonNullable,
    ))
    .unwrap_err();
    assert!(
        lossy.to_string().contains("would lose precision"),
        "{lossy}"
    );

    // Primitive -> Decimal rescaling and precision overflow.
    let from_i64 = Scalar::from(42i64).cast(&DType::Decimal(
        DecimalDType::new(21, 2),
        Nullability::NonNullable,
    ))?;
    assert_eq!(
        from_i64.as_decimal().decimal_value(),
        Some(DecimalValue::I128(4_200))
    );
    let prec_err = Scalar::from(1000i32)
        .cast(&DType::Decimal(
            DecimalDType::new(2, 0),
            Nullability::NonNullable,
        ))
        .unwrap_err();
    assert!(
        prec_err.to_string().contains("does not fit in precision"),
        "{prec_err}"
    );

    // Decimal -> f16.
    let f16_cast = Scalar::decimal(
        DecimalValue::I16(125),
        DecimalDType::new(4, 1),
        Nullability::NonNullable,
    )
    .cast(&DType::Primitive(PType::F16, Nullability::NonNullable))?;
    assert_eq!(
        f16_cast.as_primitive().typed_value::<f16>(),
        Some(f16::from_f32(12.5))
    );

    // Unsupported target types fail.
    for target in [
        DType::Bool(Nullability::NonNullable),
        DType::Utf8(Nullability::NonNullable),
        DType::Binary(Nullability::NonNullable),
    ] {
        let err = d.cast(&target).unwrap_err();
        assert!(err.to_string().contains("Cannot cast"), "{err}");
    }
    // Out-of-range decimal -> int casts report the target range error.
    let u8_err = Scalar::decimal(
        DecimalValue::I32(25_600),
        DecimalDType::new(10, 2),
        Nullability::NonNullable,
    )
    .cast(&DType::Primitive(PType::U8, Nullability::NonNullable))
    .unwrap_err();
    assert!(
        u8_err.to_string().contains("out of range for u8"),
        "{u8_err}"
    );
    let u32_err = Scalar::decimal(
        DecimalValue::I32(-5_000),
        DecimalDType::new(10, 2),
        Nullability::NonNullable,
    )
    .cast(&DType::Primitive(PType::U32, Nullability::NonNullable))
    .unwrap_err();
    assert!(
        u32_err.to_string().contains("out of range for u32"),
        "{u32_err}"
    );
    Ok(())
}

#[rstest]
#[case::negative_scale(5, -5, 1, 100_000.0)]
#[case::extreme_negative_scale(1, -30, 1, 1e30)]
#[case::scale_past_i128(MAX_PRECISION, 39, 1, 1e-39)]
#[case::max_scale(MAX_PRECISION, MAX_SCALE, 1, 1e-76)]
#[case::negative_value_negative_scale(5, -5, -1, -100_000.0)]
#[case::common_scale(10, 2, 12_345, 123.45)]
#[case::zero_scale(10, 0, -7, -7.0)]
#[case::six_scale(20, 6, 1_500_000, 1.5)]
fn cast_decimal_to_f64_spans_the_scale_domain(
    #[case] precision: u8,
    #[case] scale: i8,
    #[case] stored: i64,
    #[case] expected: f64,
) -> VortexResult<()> {
    let scalar = Scalar::decimal(
        DecimalValue::I64(stored),
        DecimalDType::new(precision, scale),
        Nullability::NonNullable,
    );
    let value: f64 =
        (&scalar.cast(&DType::Primitive(PType::F64, Nullability::NonNullable))?).try_into()?;
    if scale.abs() <= 22 {
        assert_eq!(
            value, expected,
            "decimal({precision},{scale}) storing {stored} cast to {value}, expected {expected}"
        );
    } else {
        // `10^scale` is not exact in `f64` above `10^22`.
        assert!(
            (value - expected).abs() <= expected.abs() * 1e-15,
            "decimal({precision},{scale}) storing {stored} cast to {value}, expected {expected}"
        );
    }
    Ok(())
}

#[test]
fn cast_decimal_to_narrow_float_and_wide_i256_to_f64() -> VortexResult<()> {
    let neg_scale = Scalar::decimal(
        DecimalValue::I64(1),
        DecimalDType::new(5, -5),
        Nullability::NonNullable,
    );
    let f32_value: f32 =
        (&neg_scale.cast(&DType::Primitive(PType::F32, Nullability::NonNullable))?).try_into()?;
    assert_eq!(f32_value, 100_000.0);

    let beyond_i128 = i256::from_i128(i128::MAX) + i256::ONE;
    let wide = Scalar::decimal(
        DecimalValue::I256(beyond_i128),
        DecimalDType::new(MAX_PRECISION, 2),
        Nullability::NonNullable,
    );
    let value: f64 =
        (&wide.cast(&DType::Primitive(PType::F64, Nullability::NonNullable))?).try_into()?;
    assert_eq!(value, 2f64.powi(127) / 100.0);
    Ok(())
}

#[test]
fn test_decimal_conversions_and_partial_ord_mismatch() -> VortexResult<()> {
    // Unsigned From<T> -> wider signed DecimalValue (check both width and exact value).
    let from_u8 = DecimalValue::from(255u8);
    assert_eq!(
        (from_u8.decimal_type(), from_u8),
        (DecimalType::I16, DecimalValue::I16(255))
    );
    let from_u16 = DecimalValue::from(65535u16);
    assert_eq!(
        (from_u16.decimal_type(), from_u16),
        (DecimalType::I32, DecimalValue::I32(65_535))
    );
    let from_u32 = DecimalValue::from(u32::MAX);
    assert_eq!(
        (from_u32.decimal_type(), from_u32),
        (DecimalType::I64, DecimalValue::I64(i64::from(u32::MAX)))
    );
    let from_u64 = DecimalValue::from(u64::MAX);
    assert_eq!(
        (from_u64.decimal_type(), from_u64),
        (DecimalType::I128, DecimalValue::I128(i128::from(u64::MAX)))
    );

    // Scalar::from(DecimalValue) / TryFrom roundtrip across widths.
    for value in [
        DecimalValue::I8(127),
        DecimalValue::I16(32_767),
        DecimalValue::I32(1_000_000),
        DecimalValue::I64(1_000_000_000_000),
        DecimalValue::I128(123_456_789_012_345_678_901_234_567_890),
        DecimalValue::I256(i256::from_i128(987_654_321)),
    ] {
        let scalar = Scalar::from(value);
        assert_eq!(DecimalValue::try_from(&scalar)?, value);
        assert_eq!(Option::<DecimalValue>::try_from(&scalar)?, Some(value));
        assert_eq!(DecimalValue::try_from(scalar)?, value);
    }

    // Wrong target type & null extraction errors.
    let d1 = Scalar::decimal(
        DecimalValue::I16(1234),
        DecimalDType::new(5, 2),
        Nullability::NonNullable,
    );
    assert!(i8::try_from(d1.as_decimal()).is_err());

    let null_d = Scalar::null(DType::Decimal(
        DecimalDType::new(10, 2),
        Nullability::Nullable,
    ));
    assert!(i32::try_from(null_d.as_decimal()).is_err());
    assert_eq!(Option::<i32>::try_from(null_d.as_decimal())?, None);
    assert_eq!(Option::<DecimalValue>::try_from(&null_d)?, None);

    // Different precision/scale are incomparable via PartialOrd.
    let d2 = Scalar::decimal(
        DecimalValue::I32(1234),
        DecimalDType::new(20, 4),
        Nullability::NonNullable,
    );
    assert_eq!(d1.as_decimal().partial_cmp(&d2.as_decimal()), None);
    Ok(())
}

// Tests for checked_binary_numeric and DecimalValue arithmetic

fn checked_op(
    lhs: DecimalValue,
    rhs: DecimalValue,
    dtype: DecimalDType,
    op: NumericOperator,
) -> VortexResult<Option<(DecimalValue, DecimalDType)>> {
    let lhs = Scalar::decimal(lhs, dtype, Nullability::NonNullable);
    let rhs = Scalar::decimal(rhs, dtype, Nullability::NonNullable);
    let Some(result) = lhs
        .as_decimal()
        .checked_binary_numeric(&rhs.as_decimal(), op)?
    else {
        return Ok(None);
    };
    let result = result.as_decimal();
    let result_dtype = DecimalDType::try_from(result.dtype())?;
    Ok(result.decimal_value().map(|value| (value, result_dtype)))
}

#[rstest]
#[case::add(
    NumericOperator::Add,
    DecimalDType::new(10, 2),
    Some(DecimalDType::new(11, 2))
)]
#[case::sub(
    NumericOperator::Sub,
    DecimalDType::new(10, 2),
    Some(DecimalDType::new(11, 2))
)]
#[case::mul(
    NumericOperator::Mul,
    DecimalDType::new(10, 2),
    Some(DecimalDType::new(21, 4))
)]
#[case::div(
    NumericOperator::Div,
    DecimalDType::new(10, 2),
    Some(DecimalDType::new(16, 6))
)]
#[case::mul_negative_scale(
    NumericOperator::Mul,
    DecimalDType::new(10, -2),
    Some(DecimalDType::new(21, -4))
)]
#[case::div_negative_scale(
    NumericOperator::Div,
    DecimalDType::new(10, -2),
    Some(DecimalDType::new(12, 2))
)]
#[case::add_saturates_precision(
    NumericOperator::Add,
    DecimalDType::new(MAX_PRECISION, 2),
    Some(DecimalDType::new(MAX_PRECISION, 2))
)]
#[case::mul_saturates_precision(
    NumericOperator::Mul,
    DecimalDType::new(40, 2),
    Some(DecimalDType::new(MAX_PRECISION, 4))
)]
#[case::mul_scale_exceeds_max(NumericOperator::Mul, DecimalDType::new(MAX_PRECISION, 39), None)]
#[case::mul_scale_underflows(NumericOperator::Mul, DecimalDType::new(10, -70), None)]
#[case::mul_scale_reaches_min(
    NumericOperator::Mul,
    DecimalDType::new(10, -64),
    Some(DecimalDType::new(21, -128))
)]
#[case::div_precision_underflows(NumericOperator::Div, DecimalDType::new(2, -8), None)]
fn test_decimal_numeric_result_dtype(
    #[case] op: NumericOperator,
    #[case] input: DecimalDType,
    #[case] expected: Option<DecimalDType>,
) {
    assert_eq!(decimal_numeric_result_dtype(input, op).ok(), expected);
}

#[rstest]
#[case::add(DecimalDType::new(10, 2), 100, 200, NumericOperator::Add, Some(300))]
#[case::sub(DecimalDType::new(10, 2), 500, 200, NumericOperator::Sub, Some(300))]
#[case::mul(DecimalDType::new(10, 2), 50, 10, NumericOperator::Mul, Some(500))]
#[case::mul_keeps_every_digit(DecimalDType::new(10, 2), 15, 17, NumericOperator::Mul, Some(255))]
#[case::div(
    DecimalDType::new(10, 2),
    1_000,
    10,
    NumericOperator::Div,
    Some(100_000_000)
)]
#[case::div_truncates(
    DecimalDType::new(10, 2),
    1_000,
    300,
    NumericOperator::Div,
    Some(3_333_333)
)]
#[case::div_truncates_neg(
    DecimalDType::new(10, 2),
    -1_000,
    300,
    NumericOperator::Div,
    Some(-3_333_333)
)]
#[case::div_by_zero(DecimalDType::new(10, 2), 1_000, 0, NumericOperator::Div, None)]
#[case::mul_negative_scale(DecimalDType::new(10, -2), 5, 3, NumericOperator::Mul, Some(15))]
#[case::div_negative_scale(DecimalDType::new(10, -2), 600, 3, NumericOperator::Div, Some(20_000))]
#[case::div_negative_result_scale(
    DecimalDType::new(10, -8),
    50_000,
    2,
    NumericOperator::Div,
    Some(2)
)]
fn test_decimal_scalar_checked_binary_numeric(
    #[case] dtype: DecimalDType,
    #[case] lhs: i128,
    #[case] rhs: i128,
    #[case] op: NumericOperator,
    #[case] expected: Option<i128>,
) -> VortexResult<()> {
    let result = checked_op(DecimalValue::I128(lhs), DecimalValue::I128(rhs), dtype, op)?;
    assert_eq!(
        result.map(|(value, _)| value),
        expected.map(DecimalValue::I128)
    );
    Ok(())
}

#[test]
fn test_decimal_scalar_checked_binary_numeric_edge_cases() -> VortexResult<()> {
    // Mul widens beyond operand storage (1e17 * 1e17 -> i128).
    let operand = DecimalValue::I64(100_000_000_000_000_000);
    let (prod, prod_dtype) = checked_op(
        operand,
        operand,
        DecimalDType::new(18, 0),
        NumericOperator::Mul,
    )?
    .ok_or_else(|| vortex_err!("expected in-precision product"))?;
    assert_eq!(prod_dtype, DecimalDType::new(37, 0));
    assert_eq!(prod.decimal_type(), DecimalType::I128);
    assert_eq!(
        prod,
        DecimalValue::I128(10_000_000_000_000_000_000_000_000_000_000_000)
    );

    // Add reserves a carry digit (999 + 2 = 1001 in precision 4).
    let (sum, sum_dtype) = checked_op(
        DecimalValue::I16(999),
        DecimalValue::I16(2),
        DecimalDType::new(3, 0),
        NumericOperator::Add,
    )?
    .ok_or_else(|| vortex_err!("expected carry digit"))?;
    assert_eq!(sum_dtype, DecimalDType::new(4, 0));
    assert_eq!(sum.decimal_type(), DecimalType::I16);
    assert_eq!(sum, DecimalValue::I16(1_001));

    // Saturated precision overflow for Add and Mul.
    let max_dtype = DecimalDType::new(MAX_PRECISION, 0);
    let max_val = DecimalValue::I256(
        <i256 as NativeDecimalType>::MAX_BY_PRECISION[usize::from(MAX_PRECISION)],
    );
    assert_eq!(
        checked_op(max_val, max_val, max_dtype, NumericOperator::Add)?,
        None
    );
    assert_eq!(
        checked_op(max_val, max_val, max_dtype, NumericOperator::Mul)?,
        None
    );

    // Unrepresentable intermediate dividend in Div at MAX_PRECISION reports overflow.
    let pow10 = |exp: u32| {
        i256::from_i128(10)
            .checked_pow(exp)
            .ok_or_else(|| vortex_err!("10^{exp} is representable as i256"))
    };
    assert_eq!(
        checked_op(
            DecimalValue::I256(pow10(75)?),
            DecimalValue::I256(pow10(70)?),
            max_dtype,
            NumericOperator::Div,
        )?,
        None
    );

    // Null operand yields a null result with widened precision.
    let d10_2 = DecimalDType::new(10, 2);
    let null_res = Scalar::null(DType::Decimal(d10_2, Nullability::Nullable))
        .as_decimal()
        .checked_binary_numeric(
            &Scalar::decimal(DecimalValue::I64(200), d10_2, Nullability::NonNullable).as_decimal(),
            NumericOperator::Add,
        )?
        .ok_or_else(|| vortex_err!("null operand yields null"))?;
    assert!(null_res.is_null());
    assert_eq!(
        null_res.dtype(),
        &DType::Decimal(DecimalDType::new(11, 2), Nullability::Nullable)
    );

    // Unrepresentable scale and mismatched decimal types return Err.
    let neg70 = Scalar::decimal(
        DecimalValue::I64(2),
        DecimalDType::new(10, -70),
        Nullability::NonNullable,
    );
    assert!(
        neg70
            .as_decimal()
            .checked_binary_numeric(&neg70.as_decimal(), NumericOperator::Mul)
            .is_err()
    );
    let d10_3 = Scalar::decimal(
        DecimalValue::I64(1),
        DecimalDType::new(10, 3),
        Nullability::NonNullable,
    );
    assert!(
        Scalar::decimal(DecimalValue::I64(1), d10_2, Nullability::NonNullable)
            .as_decimal()
            .checked_binary_numeric(&d10_3.as_decimal(), NumericOperator::Add)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_decimal_value_checked_ops_width_and_overflow() {
    let add = DecimalValue::I32(5)
        .checked_add(&DecimalValue::I32(3))
        .unwrap();
    assert_eq!(
        (add.decimal_type(), add),
        (DecimalType::I32, DecimalValue::I32(8))
    );

    let sub = DecimalValue::I64(10)
        .checked_sub(&DecimalValue::I64(3))
        .unwrap();
    assert_eq!(
        (sub.decimal_type(), sub),
        (DecimalType::I64, DecimalValue::I64(7))
    );

    let mul = DecimalValue::I8(2)
        .checked_mul(&DecimalValue::I8(3))
        .unwrap();
    assert_eq!(
        (mul.decimal_type(), mul),
        (DecimalType::I8, DecimalValue::I8(6))
    );

    let div = DecimalValue::I128(10)
        .checked_div(&DecimalValue::I128(2))
        .unwrap();
    assert_eq!(
        (div.decimal_type(), div),
        (DecimalType::I128, DecimalValue::I128(5))
    );

    let mixed = DecimalValue::I8(1)
        .checked_add(&DecimalValue::I64(2))
        .unwrap();
    assert_eq!(
        (mixed.decimal_type(), mixed),
        (DecimalType::I64, DecimalValue::I64(3))
    );

    let wide = DecimalValue::I256(i256::from_i128(1))
        .checked_add(&DecimalValue::I256(i256::from_i128(2)))
        .unwrap();
    assert_eq!(wide.decimal_type(), DecimalType::I256);

    assert_eq!(
        DecimalValue::I64(1000).checked_div(&DecimalValue::I64(0)),
        None
    );
    assert_eq!(
        DecimalValue::I8(i8::MAX).checked_add(&DecimalValue::I8(1)),
        None
    );
    assert_eq!(
        DecimalValue::I16(i16::MIN).checked_sub(&DecimalValue::I16(1)),
        None
    );
    assert_eq!(
        DecimalValue::I32(i32::MAX).checked_mul(&DecimalValue::I32(2)),
        None
    );
    assert_eq!(
        DecimalValue::I8(i8::MIN).checked_div(&DecimalValue::I8(-1)),
        None
    );
}

#[rstest]
#[case::p1_max(DecimalValue::I8(9), DecimalDType::new(1, 0), true)]
#[case::p1_min(DecimalValue::I8(-9), DecimalDType::new(1, 0), true)]
#[case::p1_over(DecimalValue::I8(10), DecimalDType::new(1, 0), false)]
#[case::p1_under(DecimalValue::I8(-10), DecimalDType::new(1, 0), false)]
#[case::p3_max(DecimalValue::I16(999), DecimalDType::new(3, 0), true)]
#[case::p3_over(DecimalValue::I16(1000), DecimalDType::new(3, 0), false)]
#[case::p3_min(DecimalValue::I16(-999), DecimalDType::new(3, 0), true)]
#[case::p3_under(DecimalValue::I16(-1000), DecimalDType::new(3, 0), false)]
#[case::scale_invariance_pos(DecimalValue::I32(12_345), DecimalDType::new(5, 2), true)]
#[case::scale_invariance_neg(DecimalValue::I32(12_345), DecimalDType::new(5, -2), true)]
#[case::scale_invariance_fail(DecimalValue::I32(12_345), DecimalDType::new(4, 2), false)]
#[case::p38_i128_max_fails(DecimalValue::I128(i128::MAX), DecimalDType::new(38, 0), false)]
#[case::p38_exact_max(
    DecimalValue::I256(i256::from_i128(10).wrapping_pow(38) - i256::ONE),
    DecimalDType::new(38, 0),
    true
)]
#[case::p38_over_max(
    DecimalValue::I256(i256::from_i128(10).wrapping_pow(38)),
    DecimalDType::new(38, 0),
    false
)]
#[case::p76_i128_min(
    DecimalValue::I256(i256::from_i128(i128::MIN)),
    DecimalDType::new(76, 0),
    true
)]
#[case::zero_fits(DecimalValue::I8(0), DecimalDType::new(5, 2), true)]
fn test_fits_in_precision_boundaries(
    #[case] value: DecimalValue,
    #[case] dtype: DecimalDType,
    #[case] expected: bool,
) {
    assert_eq!(value.fits_in_precision(dtype), expected);
}
