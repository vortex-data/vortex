// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Ordering;

use num_traits::CheckedSub;
use rstest::rstest;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_utils::aliases::hash_set::HashSet;

use super::pvalue::CoercePValue;
use super::*;
use crate::dtype::DType;
use crate::dtype::FromPrimitiveOrF16;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::dtype::ToBytes;
use crate::dtype::half::f16;
use crate::scalar::PValue;
use crate::scalar::PrimitiveScalar;
use crate::scalar::ScalarValue;

#[test]
fn test_subtract_and_overflow() -> VortexResult<()> {
    let i32_dt = DType::Primitive(PType::I32, Nullability::NonNullable);
    let v5 = ScalarValue::Primitive(PValue::I32(5));
    let v4 = ScalarValue::Primitive(PValue::I32(4));
    let a = PrimitiveScalar::try_new(&i32_dt, Some(&v5))?;
    let b = PrimitiveScalar::try_new(&i32_dt, Some(&v4))?;
    assert_eq!(a.checked_sub(&b).unwrap().as_::<i32>(), Some(1));
    assert_eq!((a - b).as_::<i32>(), Some(1));

    let f32_dt = DType::Primitive(PType::F32, Nullability::NonNullable);
    let f1 = ScalarValue::Primitive(PValue::F32(1.99f32));
    let f2 = ScalarValue::Primitive(PValue::F32(1.0f32));
    let fa = PrimitiveScalar::try_new(&f32_dt, Some(&f1))?;
    let fb = PrimitiveScalar::try_new(&f32_dt, Some(&f2))?;
    assert_eq!(fa.checked_sub(&fb).unwrap().as_::<f32>(), Some(0.99f32));
    assert_eq!((fa - fb).as_::<f32>(), Some(0.99f32));
    Ok(())
}

#[test]
#[should_panic(expected = "PrimitiveScalar subtract: overflow or underflow")]
fn test_integer_subtract_overflow() {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let v1 = ScalarValue::Primitive(PValue::I32(i32::MIN));
    let v2 = ScalarValue::Primitive(PValue::I32(i32::MAX));
    let a = PrimitiveScalar::try_new(&dtype, Some(&v1)).unwrap();
    let b = PrimitiveScalar::try_new(&dtype, Some(&v2)).unwrap();
    let _ = a - b;
}

#[test]
#[should_panic(expected = "Attempting to read")]
fn test_typed_value_wrong_type() {
    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let value = ScalarValue::Primitive(PValue::F64(3.5));
    let scalar = PrimitiveScalar::try_new(&dtype, Some(&value)).unwrap();
    let _ = scalar.typed_value::<i32>();
}

#[rstest]
#[case(PType::I8, 127i32, PType::I16, true)]
#[case(PType::U8, 255i32, PType::U32, true)]
#[case(PType::I32, 42i32, PType::F64, true)]
#[case(PType::I32, 300i32, PType::U8, false)]
#[case(PType::I32, -1i32, PType::U32, false)]
#[case(PType::I32, 256i32, PType::I8, false)]
#[case(PType::U16, 65535i32, PType::I8, false)]
fn test_primitive_cast_boundaries(
    #[case] source_type: PType,
    #[case] source_value: i32,
    #[case] target_type: PType,
    #[case] should_succeed: bool,
) -> VortexResult<()> {
    let source_pvalue = match source_type {
        PType::I8 => PValue::I8(i8::try_from(source_value).vortex_expect("i8")),
        PType::U8 => PValue::U8(u8::try_from(source_value).vortex_expect("u8")),
        PType::U16 => PValue::U16(u16::try_from(source_value).vortex_expect("u16")),
        PType::I32 => PValue::I32(source_value),
        _ => unreachable!(),
    };
    let dtype = DType::Primitive(source_type, Nullability::NonNullable);
    let value = ScalarValue::Primitive(source_pvalue);
    let scalar = PrimitiveScalar::try_new(&dtype, Some(&value))?;
    let target = DType::Primitive(target_type, Nullability::NonNullable);
    let result = scalar.cast(&target);
    if should_succeed {
        assert_eq!(
            result?.as_primitive().as_::<f64>(),
            Some(f64::from(source_value))
        );
    } else {
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn test_checked_binary_numeric_int_and_float() -> VortexResult<()> {
    let i32_dt = DType::Primitive(PType::I32, Nullability::NonNullable);
    let v = |x: i32| ScalarValue::Primitive(PValue::I32(x));
    let (v10, v20, v4, v0, vmax, v1) = (v(10), v(20), v(4), v(0), v(i32::MAX), v(1));
    let s10 = PrimitiveScalar::try_new(&i32_dt, Some(&v10))?;
    let s20 = PrimitiveScalar::try_new(&i32_dt, Some(&v20))?;
    let s4 = PrimitiveScalar::try_new(&i32_dt, Some(&v4))?;
    let s0 = PrimitiveScalar::try_new(&i32_dt, Some(&v0))?;
    let smax = PrimitiveScalar::try_new(&i32_dt, Some(&vmax))?;
    let s1 = PrimitiveScalar::try_new(&i32_dt, Some(&v1))?;

    assert_eq!(
        s10.checked_binary_numeric(&s20, NumericOperator::Add)
            .unwrap()
            .typed_value::<i32>(),
        Some(30)
    );
    assert_eq!(
        s10.checked_binary_numeric(&s4, NumericOperator::Mul)
            .unwrap()
            .typed_value::<i32>(),
        Some(40)
    );
    assert_eq!(
        s20.checked_binary_numeric(&s4, NumericOperator::Div)
            .unwrap()
            .typed_value::<i32>(),
        Some(5)
    );
    assert!(
        smax.checked_binary_numeric(&s1, NumericOperator::Add)
            .is_none()
    );
    assert!(
        s10.checked_binary_numeric(&s0, NumericOperator::Div)
            .is_none()
    );

    let nullable_dt = DType::Primitive(PType::I32, Nullability::Nullable);
    let sn10 = PrimitiveScalar::try_new(&nullable_dt, Some(&v10))?;
    let snull = PrimitiveScalar::try_new(&nullable_dt, None)?;
    assert_eq!(
        sn10.checked_binary_numeric(&snull, NumericOperator::Add)
            .unwrap()
            .pvalue(),
        None
    );

    let f32_dt = DType::Primitive(PType::F32, Nullability::NonNullable);
    let (fv1, fv2) = (
        ScalarValue::Primitive(PValue::F32(10.0)),
        ScalarValue::Primitive(PValue::F32(2.5)),
    );
    let f1 = PrimitiveScalar::try_new(&f32_dt, Some(&fv1))?;
    let f2 = PrimitiveScalar::try_new(&f32_dt, Some(&fv2))?;
    assert_eq!(
        f1.checked_binary_numeric(&f2, NumericOperator::Add)
            .unwrap()
            .typed_value::<f32>(),
        Some(12.5)
    );
    assert_eq!(
        f1.checked_binary_numeric(&f2, NumericOperator::Sub)
            .unwrap()
            .typed_value::<f32>(),
        Some(7.5)
    );
    assert_eq!(
        f1.checked_binary_numeric(&f2, NumericOperator::Mul)
            .unwrap()
            .typed_value::<f32>(),
        Some(25.0)
    );
    assert_eq!(
        f1.checked_binary_numeric(&f2, NumericOperator::Div)
            .unwrap()
            .typed_value::<f32>(),
        Some(4.0)
    );
    Ok(())
}

#[test]
fn test_as_and_try_from_pvalue_conversions() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
    let v42 = ScalarValue::Primitive(PValue::I32(42));
    let vneg = ScalarValue::Primitive(PValue::I32(-1));
    let s42 = PrimitiveScalar::try_new(&dtype, Some(&v42))?;
    let sneg = PrimitiveScalar::try_new(&dtype, Some(&vneg))?;
    let snull = PrimitiveScalar::try_new(&dtype, None)?;

    assert_eq!(s42.as_::<i64>(), Some(42));
    assert_eq!(s42.as_::<f64>(), Some(42.0));
    assert_eq!(sneg.as_opt::<u32>(), None);
    assert_eq!(snull.as_::<i32>(), None);
    assert_eq!(snull.pvalue(), None);

    assert_eq!(PValue::U16(255).as_u8(), Some(255));
    assert_eq!(PValue::U16(256).as_u8(), None);
    assert_eq!(PValue::U64(u64::MAX).as_i32(), None);
    assert_eq!(PValue::F32(42.5).as_f64(), Some(42.5));

    assert_eq!(u8::try_from(PValue::I8(42))?, 42);
    assert!(u8::try_from(PValue::I8(-1)).is_err());
    assert!(i32::try_from(PValue::F32(42.5)).is_err());
    assert_eq!(f32::try_from(PValue::U8(255))?, 255.0);
    assert_eq!(f64::try_from(PValue::I64(-100))?, -100.0);

    let f16_val = f16::from_f32(3.5);
    assert_eq!(f32::from_f16(f16_val), Some(3.5));
    assert_eq!(f64::from_f16(f16_val), Some(3.5));
    assert!(i32::try_from(PValue::from(f16_val)).is_err());

    let from_usize: PValue = usize::MAX.into();
    assert_eq!(from_usize, PValue::U64(usize::MAX as u64));
    assert_eq!(from_usize.ptype(), PType::U64);
    assert!(matches!(
        ScalarValue::from(42usize),
        ScalarValue::Primitive(PValue::U64(42))
    ));
    Ok(())
}

#[test]
fn test_pvalue_cross_type_eq_ord_hash_zero_and_bytes() {
    // Cross-width integer equality, ordering, and hashing.
    let set = HashSet::from([
        PValue::U8(1),
        PValue::U16(1),
        PValue::U32(1),
        PValue::U64(1),
        PValue::I8(1),
        PValue::I16(1),
        PValue::I32(1),
        PValue::I64(1),
        PValue::I8(-1),
        PValue::I16(-1),
        PValue::I32(-1),
        PValue::I64(-1),
    ]);
    assert_eq!(set.len(), 2);
    assert_eq!(
        PValue::I8(-10).partial_cmp(&PValue::I64(0)),
        Some(Ordering::Less)
    );
    assert_eq!(
        PValue::U32(42).partial_cmp(&PValue::I32(42)),
        Some(Ordering::Equal)
    );
    assert_ne!(PValue::F32(42.0), PValue::F64(42.0));
    assert_ne!(PValue::F32(42.0), PValue::I32(42));
    assert_eq!(PValue::F32(42.0).partial_cmp(&PValue::I32(42)), None);
    assert_eq!(PValue::F32(42.0).partial_cmp(&PValue::F64(42.0)), None);

    // Zero values and is_instance_of across all PTypes.
    for (ptype, expected_zero) in [
        (PType::U8, PValue::U8(0)),
        (PType::U16, PValue::U16(0)),
        (PType::U32, PValue::U32(0)),
        (PType::U64, PValue::U64(0)),
        (PType::I8, PValue::I8(0)),
        (PType::I16, PValue::I16(0)),
        (PType::I32, PValue::I32(0)),
        (PType::I64, PValue::I64(0)),
        (PType::F16, PValue::F16(f16::ZERO)),
        (PType::F32, PValue::F32(0.0)),
        (PType::F64, PValue::F64(0.0)),
    ] {
        let z = PValue::zero(&ptype);
        assert_eq!(z.ptype(), ptype);
        assert_eq!(z, expected_zero);
        assert!(z.is_instance_of(&ptype));
    }
    assert!(!PValue::U8(10).is_instance_of(&PType::U16));
    assert!(!PValue::F16(f16::ONE).is_instance_of(&PType::F32));

    // Little-endian bytes.
    assert_eq!(PValue::U8(0x12).to_le_bytes(), &[0x12]);
    assert_eq!(PValue::U16(0x1234).to_le_bytes(), &[0x34, 0x12]);
    assert_eq!(
        PValue::U32(0x12345678).to_le_bytes(),
        &[0x78, 0x56, 0x34, 0x12]
    );
    assert_eq!(PValue::I8(-1).to_le_bytes(), &[0xFF]);
    assert_eq!(PValue::F32(1.0).to_le_bytes(), &[0x00, 0x00, 0x80, 0x3f]);
    assert_eq!(
        PValue::F64(1.0).to_le_bytes(),
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f]
    );

    // f16 NaN bit preservation & total ordering equality.
    let nan = f16::from_le_bytes([154, 253]);
    assert!(nan.is_nan());
    assert_eq!(f16::from_f16(nan).unwrap().to_bits(), nan.to_bits());
    assert_eq!(
        PValue::F16(f16::NAN).partial_cmp(&PValue::F16(f16::NAN)),
        Some(Ordering::Equal)
    );
}

#[rstest]
#[case::same(PValue::U32(42), PType::U32, PValue::U32(42))]
#[case::u8_to_i8(PValue::U8(255), PType::I8, PValue::I8(-1))]
#[case::u16_to_i16(PValue::U16(12345), PType::I16, PValue::I16(12345))]
#[case::u16_to_f16(PValue::U16(12345), PType::F16, PValue::F16(f16::from_bits(12345)))]
#[case::u32_to_f32(PValue::U32(0x3f80_0000), PType::F32, PValue::F32(1.0))]
#[case::u32_to_i32(PValue::U32(0x8000_0000), PType::I32, PValue::I32(i32::MIN))]
#[case::f32_to_u32(PValue::F32(1.0), PType::U32, PValue::U32(0x3f80_0000))]
#[case::f64_to_i64(PValue::F64(1.0), PType::I64, PValue::I64(0x3ff0_0000_0000_0000))]
fn test_reinterpret_cast(#[case] src: PValue, #[case] target: PType, #[case] expected: PValue) {
    let casted = src.reinterpret_cast(target);
    assert_eq!(casted, expected);
    assert_eq!(casted.ptype(), target);
}

#[test]
#[should_panic(expected = "Cannot reinterpret cast between types of different widths")]
fn test_reinterpret_cast_different_widths() {
    let _ = PValue::U8(42).reinterpret_cast(PType::U16);
}

#[test]
fn test_coerce_pvalue_and_bounds() -> VortexResult<()> {
    assert_eq!(u32::coerce(PValue::U16(42))?, 42u32);
    assert_eq!(i64::coerce(PValue::I32(-42))?, -42i64);

    // f16 bit coercion bounds.
    assert_eq!(
        f16::coerce(PValue::U32(u32::from(u16::MAX)))?.to_bits(),
        u16::MAX
    );
    assert_eq!(f16::coerce(PValue::U64(0x3C00))?, f16::from_bits(0x3C00));
    assert!(f16::coerce(PValue::U32(u32::from(u16::MAX) + 1)).is_err());
    assert!(f16::coerce(PValue::U64(u64::from(u16::MAX) + 1)).is_err());

    // f32 bit coercion bounds (including narrow unsigned widths U8/U16).
    assert_eq!(f32::coerce(PValue::U8(0x2A))?.to_bits(), 0x2Au32);
    assert_eq!(f32::coerce(PValue::U16(0x1234))?.to_bits(), 0x1234u32);
    assert_eq!(f32::coerce(PValue::U32(0x3f80_0000))?, 1.0f32);
    assert_eq!(
        f32::coerce(PValue::U64(u64::from(u32::MAX)))?.to_bits(),
        u32::MAX
    );
    assert!(f32::coerce(PValue::U64(u64::from(u32::MAX) + 1)).is_err());

    // f64 accepts all unsigned widths (U8/U16/U32/U64) as bit patterns.
    assert_eq!(f64::coerce(PValue::U8(0x2A))?.to_bits(), 0x2Au64);
    assert_eq!(f64::coerce(PValue::U16(0x1234))?.to_bits(), 0x1234u64);
    assert_eq!(
        f64::coerce(PValue::U32(0x1234_5678))?.to_bits(),
        0x1234_5678u64
    );
    assert_eq!(f64::coerce(PValue::U64(0x3ff0_0000_0000_0000))?, 1.0f64);
    assert_eq!(f64::coerce(PValue::U64(u64::MAX))?.to_bits(), u64::MAX);
    Ok(())
}

#[rstest]
#[case(PValue::U8(u8::MAX), Some(255))]
#[case(PValue::U64(u64::MAX), Some(i128::from(u64::MAX)))]
#[case(PValue::I8(i8::MIN), Some(-128))]
#[case(PValue::I64(i64::MIN), Some(i128::from(i64::MIN)))]
#[case(PValue::F16(f16::ONE), None)]
#[case(PValue::F32(1.0), None)]
#[case(PValue::F64(1.0), None)]
fn test_as_i128(#[case] value: PValue, #[case] expected: Option<i128>) {
    assert_eq!(value.as_i128(), expected);
}
