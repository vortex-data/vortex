// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use num_traits::AsPrimitive;
use rstest::rstest;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayContext;
use crate::ArrayRef;
use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ChunkedArray;
use crate::arrays::ConstantArray;
use crate::arrays::DecimalArray;
use crate::arrays::FixedSizeListArray;
use crate::arrays::ListArray;
use crate::arrays::PiecewiseSequenceArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::VarBinArray;
use crate::arrays::VarBinViewArray;
use crate::assert_arrays_eq;
use crate::compute::conformance::consistency::test_scalar_probe_consistency;
use crate::dtype::DType;
use crate::dtype::DecimalDType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::serde::SerializeOptions;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

fn piecewise_indices(
    starts: impl IntoIterator<Item = u64>,
    lengths: &[u64],
) -> VortexResult<ArrayRef> {
    let len = lengths
        .iter()
        .map(|&length| -> usize { length.as_() })
        .sum();
    let starts = PrimitiveArray::from_iter(starts).into_array();
    let lengths = PrimitiveArray::from_iter(lengths.iter().copied()).into_array();
    let multipliers = ConstantArray::new(1u64, lengths.len()).into_array();
    Ok(PiecewiseSequenceArray::try_new(starts, lengths, multipliers, len)?.into_array())
}

fn piecewise_indices_constant_length(
    starts: impl IntoIterator<Item = u64>,
    length: u64,
) -> VortexResult<ArrayRef> {
    let starts = starts.into_iter().collect::<Vec<_>>();
    let length_usize: usize = length.as_();
    let len = starts.len() * length_usize;
    let piece_count = starts.len();
    let starts = PrimitiveArray::from_iter(starts).into_array();
    let lengths = ConstantArray::new(length, piece_count).into_array();
    let multipliers = ConstantArray::new(1u64, piece_count).into_array();
    Ok(PiecewiseSequenceArray::try_new(starts, lengths, multipliers, len)?.into_array())
}

#[test]
fn materializes_piecewise_indices() -> VortexResult<()> {
    let starts = buffer![3u64, 15, 21].into_array();
    let lengths = buffer![3u64, 3, 3].into_array();
    let multipliers = ConstantArray::new(1u64, 3).into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 9)?.into_array();

    let expected = PrimitiveArray::from_iter([3u64, 4, 5, 15, 16, 17, 21, 22, 23]).into_array();
    assert_arrays_eq!(array, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn materializes_repeated_and_empty_ranges() -> VortexResult<()> {
    let starts = buffer![5u64, 2, 5].into_array();
    let lengths = buffer![2u64, 0, 2].into_array();
    let multipliers = ConstantArray::new(1u64, 3).into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 4)?.into_array();

    let expected = PrimitiveArray::from_iter([5u64, 6, 5, 6]).into_array();
    assert_arrays_eq!(array, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn materializes_multiplied_ranges() -> VortexResult<()> {
    let starts = buffer![3u64, 15].into_array();
    let lengths = buffer![3u64, 2].into_array();
    let multipliers = buffer![2u64, 4].into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 5)?.into_array();

    let expected = PrimitiveArray::from_iter([3u64, 5, 7, 15, 19]).into_array();
    assert_arrays_eq!(array, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn supports_constant_lengths() -> VortexResult<()> {
    let starts = buffer![0u64, 10, 20].into_array();
    let lengths = ConstantArray::new(2u64, 3).into_array();
    let multipliers = ConstantArray::new(1u64, 3).into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 6)?.into_array();

    let expected = PrimitiveArray::from_iter([0u64, 1, 10, 11, 20, 21]).into_array();
    assert_arrays_eq!(array, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}

#[test]
fn scalar_at_maps_into_piece() -> VortexResult<()> {
    let starts = buffer![3u64, 15, 21].into_array();
    let lengths = buffer![3u64, 3, 3].into_array();
    let multipliers = buffer![1u64, 1, 1].into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 9)?.into_array();
    let mut ctx = SESSION.create_execution_ctx();

    assert_eq!(array.execute_scalar(0, &mut ctx)?, 3u64.into());
    assert_eq!(array.execute_scalar(4, &mut ctx)?, 16u64.into());
    assert_eq!(array.execute_scalar(8, &mut ctx)?, 23u64.into());
    Ok(())
}

#[test]
fn scalar_probe_handles_empty_pieces_mixed_widths_and_revisits() -> VortexResult<()> {
    let array = PiecewiseSequenceArray::try_new(
        buffer![100u32, 10, 200, 20, 50].into_array(),
        buffer![0u16, 2, 0, 3, 1].into_array(),
        buffer![9u8, 2, 1, 3, 0].into_array(),
        6,
    )?
    .into_array();
    let expected = [10u64, 12, 20, 23, 26, 50];
    let mut ctx = SESSION.create_execution_ctx();
    let mut probe = array.repeated_probe();
    for index in [5, 0, 4, 1, 3, 2, 0, 5] {
        assert_eq!(
            probe.execute_scalar(index, &mut ctx)?,
            expected[index].into()
        );
        assert_eq!(
            array.execute_scalar(index, &mut ctx)?,
            expected[index].into()
        );
    }

    let slice = array.slice(1..5)?;
    let mut slice_probe = slice.repeated_probe();
    for (index, value) in [12u64, 20, 23, 26].into_iter().enumerate() {
        assert_eq!(slice_probe.execute_scalar(index, &mut ctx)?, value.into());
    }
    test_scalar_probe_consistency(&array, &mut ctx);
    Ok(())
}

#[test]
fn scalar_probe_preserves_deferred_range_errors() -> VortexResult<()> {
    let overflow = PiecewiseSequenceArray::try_new(
        buffer![u64::MAX].into_array(),
        buffer![2u16].into_array(),
        buffer![1u8].into_array(),
        2,
    )?
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
    assert_eq!(overflow.execute_scalar(0, &mut ctx)?, u64::MAX.into());
    let mut probe = overflow.repeated_probe();
    for error in [
        overflow.execute_scalar(1, &mut ctx).unwrap_err(),
        probe.execute_scalar(1, &mut ctx).unwrap_err(),
    ] {
        assert!(
            error
                .to_string()
                .contains("PiecewiseSequenceArray range overflows usize"),
            "{error}"
        );
    }

    let short = PiecewiseSequenceArray::try_new(
        buffer![3u32].into_array(),
        buffer![2u16].into_array(),
        buffer![1u8].into_array(),
        4,
    )?
    .into_array();
    assert_eq!(short.execute_scalar(1, &mut ctx)?, 4u64.into());
    let mut probe = short.repeated_probe();
    assert_eq!(probe.execute_scalar(0, &mut ctx)?, 3u64.into());
    for error in [
        short.execute_scalar(2, &mut ctx).unwrap_err(),
        probe.execute_scalar(2, &mut ctx).unwrap_err(),
    ] {
        assert!(
            error.to_string().contains("index 2 out of bounds"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn scalar_probe_reads_chunked_lengths() -> VortexResult<()> {
    let lengths = ChunkedArray::try_new(
        vec![buffer![2u16, 0].into_array(), buffer![1u16, 2].into_array()],
        DType::from(PType::U16),
    )?
    .into_array();
    let array = PiecewiseSequenceArray::try_new(
        buffer![0u32, 50, 10, 20].into_array(),
        lengths,
        ConstantArray::new(1u8, 4).into_array(),
        5,
    )?
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
    for (index, value) in [0u64, 1, 10, 20, 21].into_iter().enumerate() {
        assert_eq!(array.execute_scalar(index, &mut ctx)?, value.into());
    }
    test_scalar_probe_consistency(&array, &mut ctx);
    Ok(())
}

fn variable_lengths() -> ArrayRef {
    PrimitiveArray::from_iter((0u16..600).map(|piece| piece % 4)).into_array()
}

fn chunked_variable_lengths() -> VortexResult<ArrayRef> {
    let lengths = variable_lengths();
    Ok(ChunkedArray::try_new(
        vec![lengths.slice(0..300)?, lengths.slice(300..600)?],
        DType::from(PType::U16),
    )?
    .into_array())
}

/// Compares one-off and retained reads with the executed array. The 600 pieces span three
/// 256-piece decode blocks of non-Primitive lengths, and pieces 0 and 256 are empty.
#[rstest]
#[case::primitive_lengths(variable_lengths())]
#[case::chunked_lengths(chunked_variable_lengths()?)]
#[case::constant_lengths(ConstantArray::new(3u16, 600).into_array())]
fn scalar_probe_matches_execution(#[case] lengths: ArrayRef) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let len = lengths
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .as_slice::<u16>()
        .iter()
        .map(|&length| usize::from(length))
        .sum();

    let starts = PrimitiveArray::from_iter((0u32..600).map(|piece| piece * 1000)).into_array();
    let multipliers = PrimitiveArray::from_iter((0u8..120).flat_map(|_| 0u8..5)).into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, len)?.into_array();
    let expected = array
        .clone()
        .execute::<PrimitiveArray>(&mut ctx)?
        .into_array();

    let mut probe = array.repeated_probe();
    let order = (0..len).rev().chain((0..len).step_by(7)).chain(0..len);
    for index in order {
        let value = expected.execute_scalar(index, &mut ctx)?;
        assert_eq!(probe.execute_scalar(index, &mut ctx)?, value, "row {index}");
        assert_eq!(array.execute_scalar(index, &mut ctx)?, value, "row {index}");
    }

    Ok(())
}

#[test]
fn signed_pieces_wrap_and_restart() -> VortexResult<()> {
    let array = PiecewiseSequenceArray::try_new_i64(
        buffer![i64::MAX, -3, 42].into_array(),
        buffer![2u64, 3, 1].into_array(),
        buffer![1i64, -2, 0].into_array(),
        6,
    )?
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();
    let expected = buffer![i64::MAX, i64::MIN, -3, -5, -7, 42].into_array();
    test_scalar_probe_consistency(&array, &mut ctx);
    assert_arrays_eq!(array, expected, &mut ctx);
    Ok(())
}

#[test]
fn malformed_lengths_fail_before_expansion() -> VortexResult<()> {
    for length in [0u64, 1, u64::MAX] {
        let array = PiecewiseSequenceArray::try_new_i64(
            buffer![1i64].into_array(),
            buffer![length].into_array(),
            buffer![1i64].into_array(),
            2,
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        assert!(
            array
                .into_array()
                .execute::<PrimitiveArray>(&mut ctx)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn constructor_defers_range_value_validation() -> VortexResult<()> {
    let starts = buffer![u64::MAX].into_array();
    let lengths = buffer![2u64].into_array();
    let multipliers = buffer![1u64].into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 2)?.into_array();

    let err = array
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("PiecewiseSequenceArray range overflows usize"),
        "{err}"
    );
    Ok(())
}

#[test]
fn execution_checks_declared_length() -> VortexResult<()> {
    let starts = buffer![0u64, 3].into_array();
    let lengths = buffer![2u64, 2].into_array();
    let multipliers = ConstantArray::new(1u64, 2).into_array();
    let array = PiecewiseSequenceArray::try_new(starts, lengths, multipliers, 3)?.into_array();

    let err = array
        .execute::<PrimitiveArray>(&mut SESSION.create_execution_ctx())
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("PiecewiseSequenceArray expanded length 4 does not match declared length 3"),
        "{err}"
    );
    Ok(())
}

#[test]
fn unsigned_indices_are_not_serializable_by_default() -> VortexResult<()> {
    let array = PiecewiseSequenceArray::try_new(
        buffer![3u32, 15, 21].into_array(),
        buffer![2u16, 0, 2].into_array(),
        buffer![2u8, 1, 3].into_array(),
        4,
    )?
    .into_array();

    let err = array
        .serialize(
            &ArrayContext::empty(),
            &SESSION,
            &SerializeOptions::default(),
        )
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Array vortex.piecewise-sequence is not registered for serialization"),
        "{err}"
    );
    Ok(())
}

#[test]
fn primitive_take_consumes_piecewise_indices() -> VortexResult<()> {
    let values = PrimitiveArray::from_iter(0i32..20).into_array();
    let taken = values.take(piecewise_indices([3, 10], &[2, 3])?)?;

    assert_arrays_eq!(
        taken,
        PrimitiveArray::from_iter([3i32, 4, 10, 11, 12]).into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn primitive_take_handles_non_unit_multiplier() -> VortexResult<()> {
    let values = PrimitiveArray::from_iter(0i32..20).into_array();
    let indices = PiecewiseSequenceArray::try_new(
        buffer![3u64].into_array(),
        buffer![3u64].into_array(),
        buffer![2u64].into_array(),
        3,
    )?
    .into_array();
    let taken = values.take(indices)?;

    assert_arrays_eq!(
        taken,
        PrimitiveArray::from_iter([3i32, 5, 7]).into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn bool_take_consumes_piecewise_indices() -> VortexResult<()> {
    let values = BoolArray::from_iter([true, false, true, true, false, false]).into_array();
    let taken = values.take(piecewise_indices([1, 4], &[2, 2])?)?;

    assert_arrays_eq!(
        taken,
        BoolArray::from_iter([false, true, false, false]).into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn decimal_take_consumes_piecewise_indices() -> VortexResult<()> {
    let decimal_dtype = DecimalDType::new(19, 2);
    let values = DecimalArray::from_iter([10i128, 20, 30, 40, 50, 60], decimal_dtype).into_array();
    let taken = values.take(piecewise_indices([1, 4], &[2, 1])?)?;

    assert_arrays_eq!(
        taken,
        DecimalArray::from_iter([20i128, 30, 50], decimal_dtype).into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn varbinview_take_consumes_piecewise_indices() -> VortexResult<()> {
    let values = VarBinViewArray::from_iter(
        ["a", "bb", "ccc", "dddd", "eeeee"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let taken = values.take(piecewise_indices([1, 3], &[2, 1])?)?;

    assert_arrays_eq!(
        taken,
        VarBinViewArray::from_iter(
            ["bb", "ccc", "dddd"].map(Some),
            DType::Utf8(Nullability::NonNullable)
        )
        .into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn varbin_take_consumes_piecewise_indices() -> VortexResult<()> {
    let values = VarBinArray::from_iter(
        ["a", "bb", "ccc", "dddd", "eeeee"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let taken = values.take(piecewise_indices([1, 3], &[2, 1])?)?;

    assert_arrays_eq!(
        taken,
        VarBinArray::from_iter(
            ["bb", "ccc", "dddd"].map(Some),
            DType::Utf8(Nullability::NonNullable)
        )
        .into_array(),
        &mut SESSION.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn contiguous_take_consumers_support_constant_piecewise_lengths() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let indices = piecewise_indices_constant_length([1, 3], 2)?;

    let primitive = PrimitiveArray::from_iter(0i32..10).into_array();
    assert_arrays_eq!(
        primitive.take(indices.clone())?,
        PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array(),
        &mut ctx
    );

    let bools = BoolArray::from_iter([false, true, false, true, false]).into_array();
    assert_arrays_eq!(
        bools.take(indices.clone())?,
        BoolArray::from_iter([true, false, true, false]).into_array(),
        &mut ctx
    );

    let decimal_dtype = DecimalDType::new(19, 2);
    let decimals = DecimalArray::from_iter([10i128, 20, 30, 40, 50], decimal_dtype).into_array();
    assert_arrays_eq!(
        decimals.take(indices.clone())?,
        DecimalArray::from_iter([20i128, 30, 40, 50], decimal_dtype).into_array(),
        &mut ctx
    );

    let varbinview = VarBinViewArray::from_iter(
        ["a", "bb", "ccc", "dddd", "eeeee"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    assert_arrays_eq!(
        varbinview.take(indices.clone())?,
        VarBinViewArray::from_iter(
            ["bb", "ccc", "dddd", "eeeee"].map(Some),
            DType::Utf8(Nullability::NonNullable),
        )
        .into_array(),
        &mut ctx
    );

    let varbin = VarBinArray::from_iter(
        ["a", "bb", "ccc", "dddd", "eeeee"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    assert_arrays_eq!(
        varbin.take(indices)?,
        VarBinArray::from_iter(
            ["bb", "ccc", "dddd", "eeeee"].map(Some),
            DType::Utf8(Nullability::NonNullable),
        )
        .into_array(),
        &mut ctx
    );

    Ok(())
}

#[test]
fn list_take_consumes_constant_piecewise_lengths() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let list = ListArray::try_new(
        buffer![0i32, 1, 2, 3, 4, 5, 6].into_array(),
        buffer![0u32, 2, 5, 5, 7].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    let list_indices = piecewise_indices_constant_length([1, 0], 2)?;
    let expected = ListArray::try_new(
        buffer![2i32, 3, 4, 0, 1, 2, 3, 4].into_array(),
        buffer![0u32, 3, 3, 5, 8].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )?
    .into_array();
    assert_arrays_eq!(list.take(list_indices)?, expected, &mut ctx);

    Ok(())
}

#[test]
fn fixed_size_list_take_builds_piecewise_element_indices() -> VortexResult<()> {
    let elements = PrimitiveArray::from_iter(0i32..12).into_array();
    let array = FixedSizeListArray::new(elements, 3, Validity::NonNullable, 4).into_array();
    let taken = array.take(buffer![1u64, 3].into_array())?;

    let expected_elements = PrimitiveArray::from_iter([3i32, 4, 5, 9, 10, 11]).into_array();
    let expected =
        FixedSizeListArray::new(expected_elements, 3, Validity::NonNullable, 2).into_array();
    assert_arrays_eq!(taken, expected, &mut SESSION.create_execution_ctx());
    Ok(())
}
