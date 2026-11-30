// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::iter;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::sum::sum;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::i256;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::sum_canonical_array;
use crate::Action;
use crate::CompressorStrategy;
use crate::ExpectedValue;
use crate::FuzzArrayAction;
use crate::SESSION;
use crate::run_fuzz_action;

#[test]
fn test_sum_ignores_cached_statistics() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for (values, expected) in [
        ([1i64, 2, 3], Some(Scalar::from(6i64))),
        ([i64::MAX, -1, 1], None),
    ] {
        let array = PrimitiveArray::from_iter(values).into_array();
        array
            .statistics()
            .set(Stat::Sum, Precision::Exact(ScalarValue::from(999i64)));
        assert_eq!(sum_canonical_array(&array, &mut ctx)?, expected);
    }
    Ok(())
}

#[test]
fn test_sum_integer_and_bool_values() -> VortexResult<()> {
    let cases: [(ArrayRef, Scalar); 17] = [
        (buffer![i8::MAX, i8::MAX, -1].into_array(), 253i64.into()),
        (
            buffer![i16::MAX, i16::MAX, -1].into_array(),
            65_533i64.into(),
        ),
        (
            buffer![i32::MAX, i32::MAX, -1].into_array(),
            4_294_967_293i64.into(),
        ),
        (buffer![1i64, 2, 3].into_array(), 6i64.into()),
        (buffer![u8::MAX, u8::MAX].into_array(), 510u64.into()),
        (buffer![u16::MAX, u16::MAX].into_array(), 131_070u64.into()),
        (
            buffer![u32::MAX, u32::MAX].into_array(),
            8_589_934_590u64.into(),
        ),
        (buffer![u64::MAX, 0].into_array(), u64::MAX.into()),
        (buffer![u64::MAX, 1].into_array(), Scalar::from(None::<u64>)),
        (
            PrimitiveArray::new(
                buffer![u64::MAX, u64::MAX],
                Validity::from_iter([true, false]),
            )
            .into_array(),
            u64::MAX.into(),
        ),
        (
            PrimitiveArray::from_option_iter([None::<u64>, None]).into_array(),
            0u64.into(),
        ),
        (Buffer::<u64>::empty().into_array(), 0u64.into()),
        (Buffer::<i32>::empty().into_array(), 0i64.into()),
        (
            BoolArray::from_iter([true, false, true]).into_array(),
            2u64.into(),
        ),
        (
            BoolArray::from_iter([Some(true), None, Some(false)]).into_array(),
            1u64.into(),
        ),
        (
            BoolArray::from_iter([None::<bool>, None]).into_array(),
            0u64.into(),
        ),
        (
            BoolArray::from_iter([] as [bool; 0]).into_array(),
            0u64.into(),
        ),
    ];
    let mut ctx = SESSION.create_execution_ctx();
    for (array, expected) in cases {
        assert_eq!(
            sum_canonical_array(&array, &mut ctx)?,
            Some(expected.clone())
        );
        assert_eq!(sum(&array, &mut ctx)?, expected);
    }
    Ok(())
}

#[test]
fn test_sum_rejects_ambiguous_native_overflow() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for values in [
        [i64::MAX, 1, -1],
        [i64::MAX, -1, 1],
        [i64::MIN, -1, 1],
        [i64::MIN, 1, -1],
    ] {
        for batch_size in 1..=values.len() {
            let array = ChunkedArray::try_new(
                values
                    .chunks(batch_size)
                    .map(|values| PrimitiveArray::from_iter(values.iter().copied()).into_array()),
                DType::Primitive(PType::I64, Nullability::NonNullable),
            )?
            .into_array();
            assert_eq!(sum_canonical_array(&array, &mut ctx)?, None);
            let canonical = array.execute::<Canonical>(&mut ctx)?.into_array();
            assert_eq!(sum_canonical_array(&canonical, &mut ctx)?, None);
        }
    }
    Ok(())
}

#[test]
fn test_sum_signed_unambiguous() -> VortexResult<()> {
    let cases: [(&[Option<i64>], Option<i64>); 5] = [
        (&[Some(i64::MAX), Some(1), Some(0)], None),
        (&[Some(i64::MIN), Some(-1), Some(0)], None),
        (&[Some(i64::MAX), Some(i64::MIN)], Some(-1)),
        (&[Some(i64::MAX), None, Some(-1)], Some(i64::MAX - 1)),
        (&[None, None], Some(0)),
    ];
    let mut ctx = SESSION.create_execution_ctx();
    for (values, expected) in cases {
        let array = PrimitiveArray::from_option_iter(values.iter().copied()).into_array();
        let expected = Scalar::from(expected);
        assert_eq!(
            sum_canonical_array(&array, &mut ctx)?,
            Some(expected.clone())
        );
        assert_eq!(sum(&array, &mut ctx)?, expected);
    }
    Ok(())
}

#[test]
fn test_sum_decimal_storage() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for (precision, values_type, sum_precision) in [
        (2, DecimalType::I8, 12),
        (4, DecimalType::I16, 14),
        (9, DecimalType::I32, 19),
        (18, DecimalType::I64, 28),
        (38, DecimalType::I128, 48),
        (76, DecimalType::I256, 76),
    ] {
        let array = DecimalArray::from_iter([99i8, 99, -99], DecimalDType::new(precision, 0));
        assert_eq!(array.values_type(), values_type);
        let array = array.into_array();
        let expected = Scalar::decimal(
            DecimalValue::I8(99),
            DecimalDType::new(sum_precision, 0),
            Nullability::Nullable,
        );
        assert_eq!(
            sum_canonical_array(&array, &mut ctx)?,
            Some(expected.clone())
        );
        assert_eq!(sum(&array, &mut ctx)?, expected);
    }
    Ok(())
}

#[test]
fn test_sum_decimal_widens_beyond_i128() -> VortexResult<()> {
    let value = 10i128.pow(38) - 1;
    let array = DecimalArray::new(
        buffer![value, value],
        DecimalDType::new(38, 2),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    )
    .into_array();
    assert_eq!(
        sum_canonical_array(&array, &mut SESSION.create_execution_ctx())?,
        Some(Scalar::decimal(
            DecimalValue::I256(i256::from_i128(value) * i256::from_i128(2)),
            DecimalDType::new(48, 2),
            Nullability::Nullable,
        ))
    );
    Ok(())
}

fn decimal_chunks(groups: &[&[i8]]) -> VortexResult<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    let unit = i256::from_i128(10).wrapping_pow(75);
    let dtype = DecimalDType::new(76, -76);
    ChunkedArray::try_new(
        groups.iter().map(|values| {
            DecimalArray::new(
                values
                    .iter()
                    .map(|&value| unit * i256::from_i128(i128::from(value)))
                    .collect::<Buffer<_>>(),
                dtype,
                Validity::NonNullable,
                &mut ctx,
            )
            .into_array()
        }),
        DType::Decimal(dtype, Nullability::NonNullable),
    )
    .map(IntoArray::into_array)
}

#[test]
fn test_sum_rejects_ambiguous_decimal_precision() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for groups in [
        &[&[6i8, 6][..], &[-6][..]][..],
        &[&[6, -6], &[6]],
        &[&[-6, -6], &[6]],
        &[&[-6, 6], &[-6]],
        &[&[6, 6], &[-6, -6]],
    ] {
        let array = decimal_chunks(groups)?;
        let nested =
            ChunkedArray::try_new(vec![array.clone()], array.dtype().clone())?.into_array();
        let canonical = array.clone().execute::<Canonical>(&mut ctx)?.into_array();
        for array in [array, nested, canonical] {
            assert_eq!(sum_canonical_array(&array, &mut ctx)?, None);
        }
    }
    Ok(())
}

#[test]
fn test_sum_decimal_native_overflow() -> VortexResult<()> {
    let dtype = DecimalDType::new(76, 0);
    let mut ctx = SESSION.create_execution_ctx();
    for negative in [false, true] {
        let value =
            i256::from_i128(10).wrapping_pow(75) * i256::from_i128(if negative { -6 } else { 6 });
        for mixed in [false, true] {
            let values = iter::repeat_n(value, 10)
                .chain(iter::repeat_n(-value, if mixed { 10 } else { 0 }))
                .collect::<Buffer<_>>();
            let array =
                DecimalArray::new(values, dtype, Validity::NonNullable, &mut ctx).into_array();
            let expected =
                (!mixed).then(|| Scalar::null(DType::Decimal(dtype, Nullability::Nullable)));
            assert_eq!(sum_canonical_array(&array, &mut ctx)?, expected);
        }
    }
    Ok(())
}

#[test]
fn test_sum_decimal_precision_boundary_and_nulls() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dtype = DecimalDType::new(76, 0);
    let max = i256::from_i128(10).wrapping_pow(76) - i256::ONE;
    for (validity, expected_multiple) in [
        (Validity::from_iter([true, false, false]), Some(1i64)),
        (Validity::from_iter([true, false, true]), Some(0)),
        (Validity::AllValid, None),
        (Validity::AllInvalid, Some(0)),
    ] {
        let array = DecimalArray::new(buffer![max, i256::ONE, -max], dtype, validity, &mut ctx)
            .into_array();
        let expected = expected_multiple.map(|multiple| {
            Scalar::decimal(
                DecimalValue::I256(max * i256::from(multiple)),
                dtype,
                Nullability::Nullable,
            )
        });
        assert_eq!(sum_canonical_array(&array, &mut ctx)?, expected);
        if let Some(expected) = expected {
            assert_eq!(sum(&array, &mut ctx)?, expected);
        }
    }
    Ok(())
}

#[test]
fn test_sum_constant_decimal_definite_overflow() -> VortexResult<()> {
    let dtype = DecimalDType::new(76, 0);
    let mut ctx = SESSION.create_execution_ctx();
    for value in [6i128, -6] {
        let scalar = Scalar::decimal(
            DecimalValue::I256(i256::from_i128(10).wrapping_pow(75) * i256::from_i128(value)),
            dtype,
            Nullability::NonNullable,
        );
        let array = ConstantArray::new(scalar, 2).into_array();
        assert_eq!(
            sum_canonical_array(&array, &mut ctx)?,
            Some(Scalar::null(DType::Decimal(dtype, Nullability::Nullable)))
        );
    }
    Ok(())
}

#[test]
fn test_sum_action_accepts_unambiguous_inputs() -> VortexResult<()> {
    let cases: [(&[&[i8]], Option<i8>); 5] = [
        (&[&[4, 4], &[-4]], Some(4)),
        (&[&[-4, -4], &[4]], Some(-4)),
        (&[&[6, 5]], None),
        (&[&[-6, -5]], None),
        (&[&[], &[]], Some(0)),
    ];
    for (groups, expected) in cases {
        let array = decimal_chunks(groups)?;
        let expected = match expected {
            Some(value) => Scalar::decimal(
                DecimalValue::I256(
                    i256::from_i128(10).wrapping_pow(75) * i256::from_i128(i128::from(value)),
                ),
                DecimalDType::new(76, -76),
                Nullability::Nullable,
            ),
            None => Scalar::null(array.dtype().as_nullable()),
        };
        assert_eq!(
            sum_canonical_array(&array, &mut SESSION.create_execution_ctx())?,
            Some(expected.clone())
        );
        for compress in [false, true] {
            let mut actions = Vec::new();
            if compress {
                actions.push((
                    Action::Compress(CompressorStrategy::Default),
                    ExpectedValue::Array(array.clone()),
                ));
            }
            actions.push((Action::Sum, ExpectedValue::Scalar(expected.clone())));
            assert!(
                run_fuzz_action(FuzzArrayAction {
                    array: array.clone(),
                    actions,
                })
                .map_err(|error| vortex_err!("{error}"))?
            );
        }
    }
    Ok(())
}

#[test]
fn test_sum_rejects_floats() -> VortexResult<()> {
    let array = PrimitiveArray::from_iter([1.0f64, 2.0]).into_array();
    assert_eq!(
        sum_canonical_array(&array, &mut SESSION.create_execution_ctx())?,
        None
    );
    Ok(())
}
