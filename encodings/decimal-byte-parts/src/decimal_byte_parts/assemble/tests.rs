// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Tests of assembly widths and buffer reuse.

use std::sync::LazyLock;

use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::BigCast;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::PType;
use vortex_array::dtype::i256;
use vortex_array::match_each_decimal_value_type;
use vortex_array::test_harness::trace::trace_op;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::assemble_decimal;
use crate::DecimalByteParts;
use crate::DecimalBytePartsArraySlotsExt;
use crate::decimal_byte_parts::split_decimal;
use crate::decimal_byte_parts::testing::full_width_lower_part_count;
use crate::decimal_byte_parts::testing::stored_decimal;
use crate::decimal_byte_parts::testing::validity_mask;
use crate::decimal_byte_parts::testing::widen_msp;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn round_trip(decimal: DecimalArray) -> VortexResult<DecimalArray> {
    let mut ctx = SESSION.create_execution_ctx();
    let lower_part_count = full_width_lower_part_count(decimal.values_type());
    let parts = split_decimal(&decimal, &validity_mask(&decimal)?, lower_part_count)?;
    assemble_decimal(
        &parts.msp,
        &parts.lower_parts,
        decimal.decimal_dtype(),
        &mut ctx,
    )?
    .execute::<DecimalArray>(&mut ctx)
}

#[test]
fn test_split_without_valid_rows() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validities = [
        (0usize, Validity::NonNullable),
        (0, Validity::AllValid),
        (0, Validity::AllInvalid),
        (3, Validity::AllInvalid),
        (
            3,
            Validity::Array(BoolArray::from_iter([false; 3]).into_array()),
        ),
    ];
    let types = [
        DecimalType::I8,
        DecimalType::I16,
        DecimalType::I32,
        DecimalType::I64,
        DecimalType::I128,
        DecimalType::I256,
    ];
    for (len, validity) in validities {
        for values_type in types {
            let decimal = match_each_decimal_value_type!(values_type, |T| {
                DecimalArray::new(
                    Buffer::<T>::zeroed(len),
                    DecimalDType::new(T::MAX_PRECISION, 0),
                    validity.clone(),
                    &mut ctx,
                )
            });
            let lower_part_count = full_width_lower_part_count(values_type);
            let parts = split_decimal(&decimal, &validity_mask(&decimal)?, lower_part_count)?;
            assert!(parts.msp.is::<Constant>());
            assert!(parts.lower_parts.iter().all(|part| part.is::<Constant>()));
            assert_eq!(parts.msp.len(), len);
            assert_eq!(
                parts.msp.dtype().nullability(),
                decimal.dtype().nullability()
            );
            let round_tripped = round_trip(decimal.clone())?;
            assert_eq!(round_tripped.values_type(), values_type);
            assert_arrays_eq!(round_tripped, decimal, &mut ctx);
        }
    }
    Ok(())
}

#[test]
fn test_split_zeroes_null_words() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let validities = [
        Validity::NonNullable,
        Validity::AllValid,
        Validity::AllInvalid,
        Validity::from_iter((0..263).map(|i| i % 3 != 1)),
        Validity::from_iter((0..263).map(|i| i % 16 == 0)),
        Validity::from_iter((0..263).map(|i| (67..196).contains(&i))),
    ];
    for validity in validities {
        for wide_256 in [false, true] {
            for len in [0usize, 1, 63, 64, 65, 257] {
                let decimal = if wide_256 {
                    DecimalArray::new(
                        buffer![i256::from_i128(-1); 263],
                        DecimalDType::new(76, 2),
                        validity.clone(),
                        &mut ctx,
                    )
                } else {
                    DecimalArray::new(
                        buffer![-1i128; 263],
                        DecimalDType::new(38, 2),
                        validity.clone(),
                        &mut ctx,
                    )
                };
                let decimal = decimal
                    .slice(3..len + 3)?
                    .execute::<DecimalArray>(&mut ctx)?;
                let mask = decimal.validity()?.execute_mask(len, &mut ctx)?;
                let expected = PrimitiveArray::new(
                    mask.iter()
                        .map(|valid| if valid { u64::MAX } else { 0 })
                        .collect::<Buffer<_>>(),
                    Validity::NonNullable,
                );
                let lower_part_count = if wide_256 { 3 } else { 1 };
                let parts = split_decimal(&decimal, &mask, lower_part_count)?;
                assert_eq!(parts.lower_parts.len(), lower_part_count);
                assert_eq!(
                    parts.msp.dtype(),
                    &DType::Primitive(PType::I64, decimal.dtype().nullability())
                );
                for lower in parts.lower_parts {
                    assert_arrays_eq!(lower, expected.clone(), &mut ctx);
                }
                assert_arrays_eq!(round_trip(decimal.clone())?, decimal, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn test_split_assemble_boundary_values() -> VortexResult<()> {
    for value in [
        0i128,
        1,
        -1,
        1i128 << 64,
        (1i128 << 64) - 1,
        -(1i128 << 64),
        i128::MAX,
        i128::MIN,
    ] {
        let decimal = stored_decimal(
            Buffer::from(vec![value]),
            DecimalDType::new(i128::MAX_PRECISION, 2),
            Validity::NonNullable,
        )?;
        assert_eq!(round_trip(decimal)?.buffer::<i128>().as_slice(), &[value]);
    }
    for value in [
        i256::ZERO,
        i256::ONE,
        i256::ZERO - i256::ONE,
        i256::MAX,
        i256::MIN,
        i256::from_parts(1u128 << 64, 0),
        i256::from_parts(0, 1),
        i256::from_parts(0, 1i128 << 64),
        i256::from_parts(u128::MAX, -3),
    ] {
        let decimal = stored_decimal(
            Buffer::from(vec![value]),
            DecimalDType::new(i256::MAX_PRECISION, 2),
            Validity::NonNullable,
        )?;
        assert_eq!(round_trip(decimal)?.buffer::<i256>().as_slice(), &[value]);
    }
    Ok(())
}

#[test]
fn test_split_narrow_decimal_reuses_values() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for validity in [
        Validity::NonNullable,
        Validity::from_iter([true, false, true]),
    ] {
        let decimal = DecimalArray::new(
            buffer![1i32, 2, 3],
            DecimalDType::new(9, 0),
            validity,
            &mut ctx,
        );
        let parts = split_decimal(&decimal, &validity_mask(&decimal)?, 0)?;
        assert!(parts.lower_parts.is_empty());
        assert_eq!(parts.msp.dtype().as_ptype(), PType::I32);
        let msp = parts.msp.execute::<PrimitiveArray>(&mut ctx)?;
        assert_eq!(
            msp.as_slice::<i32>().as_ptr(),
            decimal.buffer::<i32>().as_ptr()
        );
        assert_arrays_eq!(round_trip(decimal.clone())?, decimal, &mut ctx);
    }
    Ok(())
}

#[test]
fn test_assemble_validates_parts() {
    let msp = buffer![0i64; 2].into_array();
    let lower = [buffer![0u32; 2].into_array()];

    let result = assemble_decimal(
        &msp,
        &lower,
        DecimalDType::new(38, 0),
        &mut SESSION.create_execution_ctx(),
    );

    let expected_error = "lower part 0 dtype\n  left: u32\n right: u64";
    assert!(
        result
            .as_ref()
            .is_err_and(|err| err.to_string().contains(expected_error)),
        "expected the lower-part dtype check to reject a u32 part, got {result:?}"
    );
}

#[test]
fn test_msp_assembly_is_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [
        (2u8, PType::I8),
        (4, PType::I16),
        (9, PType::I32),
        (18, PType::I64),
        (38, PType::I64),
        (76, PType::I64),
    ];
    for (precision, logical_ptype) in cases {
        for narrow in [false, true] {
            for validity in [
                Validity::NonNullable,
                Validity::AllValid,
                Validity::AllInvalid,
            ] {
                let decimal_dtype = DecimalDType::new(precision, 0);
                let child_ptype = if narrow { PType::I8 } else { logical_ptype };
                let nullability = validity.nullability();
                let values = PrimitiveArray::new(buffer![-99i64, 0, 99], validity).into_array();
                let msp = values
                    .cast(DType::Primitive(child_ptype, nullability))?
                    .execute::<PrimitiveArray>(&mut ctx)?;
                let ptr = msp.buffer_handle().as_host().as_ptr();
                let msp = if child_ptype.byte_width() < logical_ptype.byte_width() {
                    widen_msp(msp.into_array(), decimal_dtype)?
                } else {
                    msp.into_array()
                };
                let decoded = assemble_decimal(&msp, &[], decimal_dtype, &mut ctx)?;
                assert!(decoded.is::<Decimal>());
                let decoded = decoded.execute::<DecimalArray>(&mut ctx)?;
                assert_eq!(decoded.values_type(), decimal_dtype.canonical_values_type());
                if child_ptype == logical_ptype && precision <= 18 {
                    assert_eq!(decoded.buffer_handle().as_host().as_ptr(), ptr);
                }
                assert_arrays_eq!(
                    decoded,
                    values.cast(DType::Decimal(decimal_dtype, nullability))?,
                    &mut ctx
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_decode_uses_widen_msp_child() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cases = [(18u8, 0usize), (38, 0), (38, 1), (40, 1), (76, 2), (76, 3)];
    for (precision, lower_part_count) in cases {
        for direct_assembly in [false, true] {
            let decimal_dtype = DecimalDType::new(precision, 0);
            let child = DictArray::try_new(
                PrimitiveArray::from_option_iter([Some(0u8), None, Some(2)]).into_array(),
                buffer![-1i8, 0, 1].into_array(),
            )?
            .into_array();
            let array = DecimalByteParts::try_new_with_lower_parts(
                widen_msp(child, decimal_dtype)?,
                vec![buffer![u64::MAX, 0, 0].into_array(); lower_part_count],
                decimal_dtype,
            )?;
            let traced = trace_op(|| {
                let decoded = if direct_assembly {
                    assemble_decimal(
                        array.msp(),
                        &array.lower_parts().to_vec(),
                        decimal_dtype,
                        &mut ctx,
                    )?
                } else {
                    array.into_array()
                };
                decoded.execute::<DecimalArray>(&mut ctx)
            })?;
            let trace = traced.trace.to_string();
            assert!(!trace.contains("execute encoding=vortex.widen"), "{trace}");
            assert_eq!(
                traced.output.values_type(),
                decimal_dtype.canonical_values_type()
            );

            let high = i256::ONE << (64 * lower_part_count);
            let expected =
                match_each_decimal_value_type!(decimal_dtype.canonical_values_type(), |T| {
                    let values = [-i256::ONE, i256::ZERO, high]
                        .into_iter()
                        .map(|value| {
                            <T as BigCast>::from(value)
                                .vortex_expect("fixture values fit the canonical width")
                        })
                        .collect::<Buffer<T>>();
                    DecimalArray::new(
                        values,
                        decimal_dtype,
                        Validity::from_iter([true, false, true]),
                        &mut ctx,
                    )
                });
            assert_arrays_eq!(traced.output, expected, &mut ctx);
        }
    }
    Ok(())
}
