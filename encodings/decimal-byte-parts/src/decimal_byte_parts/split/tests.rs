// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lower-part selection and checked splitting of valid decimal values.

use std::sync::LazyLock;

use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::PType;
use vortex_array::dtype::i256;
use vortex_array::match_each_decimal_value_type;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::lower_part_count;
use super::split_decimal;
use crate::decimal_byte_parts::DecimalByteParts;
use crate::decimal_byte_parts::MAX_LOWER_PARTS;
use crate::decimal_byte_parts::testing::stored_decimal;
use crate::decimal_byte_parts::testing::validity_mask;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

/// 2^127, the smallest positive value that does not fit `i128`.
const I256_ABOVE_I128: i256 = i256::from_parts(1 << 127, 0);

/// A decimal of `values` at the largest precision of their storage width.
fn decimal<T: NativeDecimalType>(values: Buffer<T>, validity: Validity) -> DecimalArray {
    stored_decimal(values, DecimalDType::new(T::MAX_PRECISION, 0), validity)
        .vortex_expect("the native buffer has the canonical width and fixture validity length")
}

/// Runs splitting through validation and checks the reported requirement.
#[track_caller]
fn assert_split_error(decimal: &DecimalArray, lower_part_count: usize, expected: &str) {
    let mask = validity_mask(decimal).vortex_expect("the fixture validity executes");
    let error = match split_decimal(decimal, &mask, lower_part_count) {
        Ok(_) => panic!("the fixture must violate a split requirement"),
        Err(error) => error,
    };
    assert!(error.to_string().contains(expected), "{error}");
}

#[test]
fn test_lower_part_count() -> VortexResult<()> {
    let cases = [
        (
            decimal(buffer![i64::MIN, i64::MAX], Validity::NonNullable),
            0usize,
        ),
        (
            decimal(
                buffer![i128::from(i64::MIN), i128::from(i64::MAX)],
                Validity::NonNullable,
            ),
            0,
        ),
        (
            decimal(buffer![i128::from(i64::MIN) - 1, 0], Validity::NonNullable),
            1,
        ),
        (
            decimal(buffer![0, i128::from(i64::MAX) + 1], Validity::NonNullable),
            1,
        ),
        (
            decimal(buffer![i128::MIN, i128::MAX], Validity::NonNullable),
            1,
        ),
        (
            decimal(
                buffer![i256::from_i128(i128::from(i64::MIN))],
                Validity::NonNullable,
            ),
            0,
        ),
        (
            decimal(
                buffer![i256::from_i128(i128::from(i64::MIN) - 1)],
                Validity::NonNullable,
            ),
            1,
        ),
        (
            decimal(buffer![i256::from_i128(i128::MIN)], Validity::NonNullable),
            1,
        ),
        (
            decimal(
                buffer![i256::from_i128(i128::MIN) - i256::ONE],
                Validity::NonNullable,
            ),
            3,
        ),
        (decimal(buffer![I256_ABOVE_I128], Validity::NonNullable), 3),
        (
            decimal(buffer![1i128, 1 << 100], Validity::from_iter([true, false])),
            0,
        ),
        (decimal(buffer![1i128 << 100], Validity::AllInvalid), 0),
        (decimal(Buffer::<i256>::empty(), Validity::NonNullable), 0),
    ];
    for (decimal, expected) in cases {
        let count = lower_part_count(&decimal, &validity_mask(&decimal)?)?;
        assert_eq!(count, expected);
    }
    Ok(())
}

/// Both functions reject a validity mask that does not have one bit per value.
#[test]
fn test_rejects_mask_of_other_length() {
    let decimal = decimal(buffer![1i128, 1 << 100], Validity::NonNullable);
    let mask = Mask::new_true(3);
    let expected_error = "validity mask length\n  left: 3\n right: 2";

    let count = lower_part_count(&decimal, &mask);
    assert!(
        count
            .as_ref()
            .is_err_and(|err| err.to_string().contains(expected_error)),
        "expected the mask length check to reject the count, got {count:?}"
    );

    let parts = split_decimal(&decimal, &mask, 1);
    assert!(
        parts
            .as_ref()
            .is_err_and(|err| err.to_string().contains(expected_error)),
        "expected the mask length check to reject the split, got {:?}",
        parts.as_ref().err()
    );
}

/// Validation guards for `split_decimal`: too-small count and invalid lower-part count.
#[test]
fn test_split_decimal_validation_errors() {
    for (decimal, lower_part_count) in [
        (decimal(buffer![0i128, 1 << 70], Validity::NonNullable), 0),
        (
            decimal(buffer![i256::ZERO, I256_ABOVE_I128], Validity::NonNullable),
            1,
        ),
    ] {
        assert_split_error(&decimal, lower_part_count, "does not fit");
    }

    for (decimal, lower_part_count, expected) in [
        (
            decimal(buffer![0i64], Validity::NonNullable),
            1,
            "allows at most 0 lower parts, got 1",
        ),
        (
            decimal(buffer![0i128], Validity::NonNullable),
            2,
            "allows at most 1 lower parts, got 2",
        ),
        (
            decimal(buffer![i256::ZERO], Validity::NonNullable),
            2,
            "i256 values split into 0, 1, or 3 lower parts, got 2",
        ),
        (
            decimal(buffer![i256::ZERO], Validity::NonNullable),
            4,
            "allows at most 3 lower parts, got 4",
        ),
        (
            decimal(buffer![i16::MAX], Validity::AllInvalid),
            1,
            "allows at most 0 lower parts, got 1",
        ),
        (
            decimal(Buffer::<i64>::empty(), Validity::NonNullable),
            1,
            "allows at most 0 lower parts, got 1",
        ),
    ] {
        assert_split_error(&decimal, lower_part_count, expected);
    }
}

/// An array without valid values splits into constant parts with the requested count, not the
/// count of its storage width.
#[test]
fn test_split_without_valid_rows_uses_requested_count() -> VortexResult<()> {
    let cases = [
        (
            decimal(buffer![1i128 << 100; 3], Validity::AllInvalid),
            0usize,
        ),
        (decimal(Buffer::<i128>::empty(), Validity::NonNullable), 0),
        (
            decimal(buffer![I256_ABOVE_I128; 3], Validity::AllInvalid),
            1,
        ),
    ];
    for (decimal, lower_part_count) in cases {
        let parts = split_decimal(&decimal, &validity_mask(&decimal)?, lower_part_count)?;
        assert!(parts.msp.is::<Constant>());
        assert_eq!(parts.msp.dtype().as_ptype(), PType::I64);
        assert_eq!(
            parts.msp.dtype().nullability(),
            decimal.dtype().nullability()
        );
        assert_eq!(parts.lower_parts.len(), lower_part_count);
        assert!(parts.lower_parts.iter().all(|part| part.is::<Constant>()));
    }
    Ok(())
}

/// `i256` values that fit `i128` split into an `i64` MSP and one lower part. The null slot
/// holds a value outside `i128`, which the narrowing copy ignores.
#[test]
fn test_split_i256_part_order_and_one_lower_part() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal = DecimalArray::new(
        buffer![
            i256::from_i128(i128::MIN),
            I256_ABOVE_I128,
            i256::from_i128(-1),
            i256::from_i128((1 << 64) | 5),
            i256::from_i128(i128::MAX),
        ],
        DecimalDType::new(76, 0),
        Validity::from_iter([true, false, true, true, true]),
        &mut ctx,
    );
    let parts = split_decimal(&decimal, &validity_mask(&decimal)?, 1)?;
    assert_arrays_eq!(
        parts.msp,
        PrimitiveArray::new(
            buffer![i64::MIN, 0, -1, 1, i64::MAX],
            Validity::from_iter([true, false, true, true, true]),
        ),
        &mut ctx
    );
    assert_eq!(parts.lower_parts.len(), 1);
    assert_arrays_eq!(
        parts.lower_parts[0],
        PrimitiveArray::new(
            buffer![0u64, 0, u64::MAX, 5, u64::MAX],
            Validity::NonNullable
        ),
        &mut ctx
    );

    let encoded = DecimalByteParts::try_new_with_lower_parts(
        parts.msp,
        parts.lower_parts,
        decimal.decimal_dtype(),
    )?;
    assert_arrays_eq!(encoded, decimal, &mut ctx);

    for validity in [
        Validity::NonNullable,
        Validity::from_iter([true, false, true]),
    ] {
        let decimal = DecimalArray::new(
            buffer![
                i256::from_parts((2u128 << 64) | 3, (1i128 << 64) | 4),
                i256::ZERO,
                i256::from_parts((6u128 << 64) | 7, (-2i128 << 64) | 5),
            ],
            DecimalDType::new(76, 0),
            validity.clone(),
            &mut ctx,
        );
        let parts = split_decimal(&decimal, &validity_mask(&decimal)?, MAX_LOWER_PARTS)?;
        assert_arrays_eq!(
            parts.msp,
            PrimitiveArray::new(buffer![1i64, 0, -2], validity),
            &mut ctx
        );
        assert_eq!(parts.lower_parts.len(), 3);
        for (part, expected) in parts.lower_parts.into_iter().zip([
            buffer![4u64, 0, 5],
            buffer![2u64, 0, 6],
            buffer![3u64, 0, 7],
        ]) {
            assert_arrays_eq!(
                part,
                PrimitiveArray::new(expected, Validity::NonNullable),
                &mut ctx
            );
        }
    }
    Ok(())
}

#[test]
fn test_split_uses_logical_msp() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let precisions = [
        (2u8, PType::I8),
        (4, PType::I16),
        (9, PType::I32),
        (18, PType::I64),
        (38, PType::I64),
        (76, PType::I64),
    ];
    for (precision, expected_ptype) in precisions {
        for validity in [
            Validity::NonNullable,
            Validity::from_iter([true, false, true]),
            Validity::AllInvalid,
        ] {
            let decimal_dtype = DecimalDType::new(precision, 0);
            let decimal =
                match_each_decimal_value_type!(decimal_dtype.canonical_values_type(), |T| {
                    let mut values = [-99i16, 0, 99].map(|value| {
                        <T as dtype::BigCast>::from(value)
                            .vortex_expect("fixture values fit every storage width")
                    });
                    if !matches!(validity, Validity::NonNullable) {
                        values[1] = T::MAX;
                    }
                    DecimalArray::new(Buffer::copy_from(values), decimal_dtype, validity, &mut ctx)
                });
            let parts = split_decimal(&decimal, &validity_mask(&decimal)?, 0)?;
            assert!(parts.lower_parts.is_empty());
            assert_eq!(parts.msp.dtype().as_ptype(), expected_ptype);
            assert_eq!(
                parts.msp.dtype().nullability(),
                decimal.dtype().nullability()
            );
            let encoded = DecimalByteParts::try_new(parts.msp, decimal_dtype)?;
            assert_arrays_eq!(encoded, decimal.clone(), &mut ctx);
            assert_arrays_eq!(
                DecimalByteParts::encode(&decimal, &mut ctx)?,
                decimal,
                &mut ctx
            );
        }
    }
    Ok(())
}
