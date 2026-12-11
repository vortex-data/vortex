// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use super::records::take_byte_records;
use super::slices::take_slices;
use super::slices::take_slices_constant_length;
use super::take_values;
use crate::ArrayRef;
use crate::IntoArray;
use crate::RecursiveCanonical;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::DictArray;
use crate::arrays::PiecewiseSequenceArray;
use crate::arrays::PrimitiveArray;
use crate::assert_arrays_eq;
use crate::compute::conformance::take::test_take_conformance;
use crate::dtype::DecimalDType;
use crate::dtype::i256;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn allocator() -> BufferAllocatorRef {
    BufferAllocatorRef::statically_allocated()
}

#[test]
fn take_four_byte_records() {
    let values = [[1u8, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]];
    let taken = take_values(&values, &[2u32, 0], &allocator()).expect("indices are in bounds");
    assert_eq!(taken.as_slice(), &[[9, 10, 11, 12], [1, 2, 3, 4]]);
}

#[test]
fn take_eight_byte_values() {
    let taken =
        take_values(&[10i64, 20, 30], &[1u16, 2, 0], &allocator()).expect("indices are in bounds");
    assert_eq!(taken.as_slice(), &[20, 30, 10]);
}

#[rstest]
#[case(64)]
#[case(65)]
#[case(79)]
#[case(128)]
fn take_small_byte_table(#[case] len: usize) {
    let values = [10u8, 20, 30, 40];
    let indices = (0u8..4).cycle().take(len).collect::<Vec<_>>();
    let expected = indices
        .iter()
        .map(|index| values[usize::from(*index)])
        .collect::<Vec<_>>();
    let taken = take_values(&values, &indices, &allocator()).expect("indices are in bounds");
    assert_eq!(taken.as_slice(), expected.as_slice());
}

#[rstest]
#[case::vector(64)]
#[case::tail(128)]
fn take_small_byte_table_rejects_out_of_bounds_index(#[case] offset: usize) {
    let mut indices = vec![0u8; 129];
    indices[offset] = 4;
    assert!(take_values(&[10u8, 20, 30, 40], &indices, &allocator()).is_none());
}

#[rstest]
#[case(1)]
#[case(2)]
#[case(4)]
#[case(8)]
#[case(16)]
#[case(32)]
#[case::fallback(3)]
#[case::fallback_wide(12)]
fn take_runtime_width_records(#[case] byte_width: usize) -> VortexResult<()> {
    let values = Buffer::from_iter((0u8..).take(3 * byte_width));
    let expected = values[2 * byte_width..3 * byte_width]
        .iter()
        .chain(&values[..byte_width])
        .copied()
        .collect::<Vec<_>>();
    let taken = take_byte_records(
        &values.into_byte_buffer(),
        byte_width,
        3,
        &[2u32, 0],
        &allocator(),
    )?;
    assert_eq!(taken.as_slice(), expected);
    Ok(())
}

#[test]
fn fallback_take_rejects_out_of_bounds_index() {
    let values = Buffer::from_iter((0u8..).take(9)).into_byte_buffer();
    let error = take_byte_records(&values, 3, 3, &[3u32], &allocator())
        .expect_err("index 3 is out of bounds for length 3");
    assert!(
        error
            .to_string()
            .contains("take index 3 out of bounds for length 3"),
        "{error}"
    );
}

#[test]
fn take_variable_length_slices() -> VortexResult<()> {
    let values = buffer![10u8, 11, 12, 13, 14].into_byte_buffer();
    let taken = take_slices(&values, 1, 5, &[1u32, 3], &[2u32, 1], 3, &allocator())?;
    assert_eq!(taken.as_slice(), &[11, 12, 13]);
    Ok(())
}

#[test]
fn variable_length_slices_validate_output_length() {
    let values = buffer![10u8, 11, 12, 13].into_byte_buffer();
    let error = take_slices(&values, 1, 4, &[0u32, 2], &[1u32, 1], 3, &allocator())
        .expect_err("expanded length differs from declared output length");
    assert!(
        error
            .to_string()
            .contains("expanded byte length does not match declared byte length"),
        "{error}"
    );
}

#[test]
fn take_constant_length_slices() -> VortexResult<()> {
    let values = buffer![10u8, 11, 12, 13, 14].into_byte_buffer();
    let taken = take_slices_constant_length(&values, 1, 5, &[0u32, 3], 2, 4, &allocator())?;
    assert_eq!(taken.as_slice(), &[10, 11, 13, 14]);
    Ok(())
}

/// Dictionary codes are read from files without validation, so a corrupted code must fail the
/// take with an error. These are the codes of a fuzzed file where one code was changed to 63.
#[test]
fn dictionary_code_out_of_bounds_is_an_error() -> VortexResult<()> {
    let codes = buffer![
        12u8, 2, 0, 2, 0, 2, 0, 2, 0, 15, 4, 3, 5, 4, 1, 8, 5, 6, 0, 9, 3, 13, 4, 10, 8, 6, 9, 7,
        0, 3, 7, 1, 11, 5, 1, 7, 6, 0, 3, 10, 5, 11, 1, 14, 63, 1, 0
    ];
    let values = Buffer::from_iter(0i16..16);
    let dict = DictArray::try_new(codes.into_array(), values.into_array())?.into_array();

    let error = dict
        .execute::<RecursiveCanonical>(&mut SESSION.create_execution_ctx())
        .map(|_| ())
        .expect_err("code 63 is out of bounds for 16 values");
    assert!(
        error
            .to_string()
            .contains("take index 63 out of bounds for length 16"),
        "{error}"
    );
    Ok(())
}

#[test]
fn null_index_skips_out_of_bounds_primitive_value() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values = PrimitiveArray::from_iter([10i32, 20, 30]);
    let indices = PrimitiveArray::new(
        buffer![1u64, 3],
        Validity::Array(BoolArray::from_iter([true, false]).into_array()),
    );

    let taken = values.take(indices.into_array())?;

    assert_arrays_eq!(
        taken,
        PrimitiveArray::from_option_iter([Some(20i32), None]).into_array(),
        &mut ctx
    );
    Ok(())
}

#[test]
fn null_index_skips_out_of_bounds_decimal_value() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal_dtype = DecimalDType::new(19, 1);
    let values = DecimalArray::from_iter([10i128, 20, 30], decimal_dtype);
    let indices = PrimitiveArray::new(
        buffer![1u64, 3],
        Validity::Array(BoolArray::from_iter([true, false]).into_array()),
    );

    let taken = values.take(indices.into_array())?;

    assert_arrays_eq!(
        taken,
        DecimalArray::from_option_iter([Some(20i128), None], decimal_dtype).into_array(),
        &mut ctx
    );
    Ok(())
}

#[test]
fn decimal_i256_take_consumes_piecewise_indices() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let decimal_dtype = DecimalDType::new(76, 2);
    let values = DecimalArray::from_iter(
        [
            i256::from_i128(100),
            i256::from_i128(200),
            i256::from_i128(300),
            i256::from_i128(400),
            i256::from_i128(500),
        ],
        decimal_dtype,
    );
    let starts = PrimitiveArray::from_iter([1u64, 3]).into_array();
    let lengths = PrimitiveArray::from_iter([2u64, 1]).into_array();
    let multipliers = ConstantArray::new(1u64, 2).into_array();
    let indices = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 3)?.into_array();

    let taken = values.take(indices)?;

    let expected = DecimalArray::from_iter(
        [
            i256::from_i128(200),
            i256::from_i128(300),
            i256::from_i128(400),
        ],
        decimal_dtype,
    );
    assert_arrays_eq!(taken, expected, &mut ctx);
    Ok(())
}

#[rstest]
#[case::primitive(PrimitiveArray::new(
    buffer![0i32, 1, 2, 3, 4],
    Validity::NonNullable,
).into_array())]
#[case::primitive_nullable(PrimitiveArray::from_option_iter(
    [Some(1i64), None, Some(3), Some(4), None],
).into_array())]
#[case::decimal_i32(DecimalArray::from_iter([1i32, 2, 3, 4, 5], DecimalDType::new(5, 0)).into_array())]
#[case::decimal_i64(DecimalArray::from_iter([10i64, 20, 30, 40, 50], DecimalDType::new(10, 1)).into_array())]
#[case::decimal_i128(DecimalArray::new(
    buffer![100i128, 200, 300, 400, 500],
    DecimalDType::new(19, 2),
    Validity::from_iter([true, false, true, true, false]),
    &mut SESSION.create_execution_ctx(),
).into_array())]
#[case::decimal_i256(DecimalArray::from_iter([
        i256::from_i128(100),
        i256::from_i128(200),
        i256::from_i128(300),
        i256::from_i128(400),
        i256::from_i128(500),
    ], DecimalDType::new(76, 2)).into_array())]
fn fixed_width_take_conformance(#[case] array: ArrayRef) {
    test_take_conformance(&array, &mut SESSION.create_execution_ctx());
}
