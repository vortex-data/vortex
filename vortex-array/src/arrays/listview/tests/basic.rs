// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::IntoArray;
use crate::VortexSessionExecute;
use crate::arrays::BoolArray;
use crate::arrays::ConstantArray;
use crate::arrays::ListArray;
use crate::arrays::ListViewArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::listview::ListViewArrayExt;
use crate::arrays::listview::ListViewArraySlotsExt;
use crate::arrays::listview::list_view_from_list;
use crate::assert_arrays_eq;
use crate::dtype::DType;
use crate::dtype::Nullability;
use crate::dtype::PType;
use crate::scalar::Scalar;
use crate::stats::Precision;
use crate::stats::Stat;
use crate::stats::StatsProviderExt;
use crate::validity::Validity;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

#[test]
fn test_basic_listview_comprehensive() {
    let mut ctx = SESSION.create_execution_ctx();
    // Comprehensive test for basic ListView functionality including scalar_at.
    // Logical lists: [[1,2,3], [4,5], [6,7,8,9]]
    let elements = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
    let offsets = buffer![0i32, 3, 5].into_array();
    let sizes = buffer![3i32, 2, 4].into_array();

    let listview = unsafe {
        ListViewArray::new_unchecked(elements.into_array(), offsets, sizes, Validity::NonNullable)
            .with_zero_copy_to_list(true)
    };

    assert_eq!(listview.len(), 3);
    assert!(!listview.is_empty());

    // Check the dtype.
    assert!(matches!(
        listview.dtype(),
        DType::List(elem_dtype, Nullability::NonNullable)
            if matches!(elem_dtype.as_ref(), DType::Primitive(PType::I32, Nullability::NonNullable))
    ));

    // Check individual list elements.
    assert_arrays_eq!(
        listview.list_elements_at(0, &mut ctx).unwrap(),
        PrimitiveArray::from_iter([1i32, 2, 3]),
        &mut ctx
    );

    // Test scalar_at which returns entire lists as Scalar values.
    let first_scalar = listview
        .execute_scalar(0, &mut SESSION.create_execution_ctx())
        .unwrap();
    assert_eq!(
        first_scalar,
        Scalar::list(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            vec![1i32.into(), 2i32.into(), 3i32.into()],
            Nullability::NonNullable,
        )
    );

    assert_arrays_eq!(
        listview.list_elements_at(1, &mut ctx).unwrap(),
        PrimitiveArray::from_iter([4i32, 5]),
        &mut ctx
    );

    assert_arrays_eq!(
        listview.list_elements_at(2, &mut ctx).unwrap(),
        PrimitiveArray::from_iter([6i32, 7, 8, 9]),
        &mut ctx
    );
}

#[test]
fn test_out_of_order_offsets() {
    let mut ctx = SESSION.create_execution_ctx();
    // ListView-specific: Tests that offsets can be non-sequential and out-of-order.
    // Logical lists: [[7,8,9], [1,2,3], [4,5,6]]
    let elements = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
    let offsets = buffer![6i32, 0, 3].into_array(); // Out-of-order offsets.
    let sizes = buffer![3i32, 3, 3].into_array();

    let listview = ListViewArray::new(
        elements.into_array(),
        offsets,
        sizes,
        Validity::NonNullable,
        &mut ctx,
    );

    assert_eq!(listview.len(), 3);

    // First list starts at offset 6: [7, 8, 9].
    assert_arrays_eq!(
        listview.list_elements_at(0, &mut ctx).unwrap(),
        PrimitiveArray::from_iter([7i32, 8, 9]),
        &mut ctx
    );

    // Second list starts at offset 0: [1, 2, 3].
    assert_arrays_eq!(
        listview.list_elements_at(1, &mut ctx).unwrap(),
        PrimitiveArray::from_iter([1i32, 2, 3]),
        &mut ctx
    );
}

#[test]
fn test_empty_listview() {
    // Test empty ListView array (0 lists).
    // Logical lists: [] (empty ListView)
    let elements = buffer![1i32].into_array(); // Dummy element.
    let offsets = buffer![0i32; 0].into_array();
    let sizes = buffer![0i32; 0].into_array();

    let listview = unsafe {
        ListViewArray::new_unchecked(elements.into_array(), offsets, sizes, Validity::NonNullable)
            .with_zero_copy_to_list(true)
    };

    assert_eq!(listview.len(), 0);
    assert!(listview.is_empty());
}

#[test]
fn test_from_list_array() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Test conversion from ListArray to ListViewArray.
    // Logical lists: [[1,2], null, [5,6,7]]
    let offsets = buffer![0i64, 2, 4, 7].into_array();
    let elements = buffer![1i32, 2, 3, 4, 5, 6, 7].into_array();
    let validity = Validity::from_iter([true, false, true]);

    let list_array = ListArray::try_new(elements, offsets, validity, &mut ctx)?;
    let mut ctx = SESSION.create_execution_ctx();
    let list_view = list_view_from_list(list_array, &mut ctx)?;

    assert_eq!(list_view.len(), 3);

    // Check first list.
    assert_arrays_eq!(
        list_view.list_elements_at(0, &mut ctx)?,
        PrimitiveArray::from_iter([1i32, 2]),
        &mut ctx
    );

    // Check validity is preserved.
    assert!(list_view.is_valid(0, &mut SESSION.create_execution_ctx())?);
    assert!(list_view.is_invalid(1, &mut SESSION.create_execution_ctx())?);
    assert!(list_view.is_valid(2, &mut SESSION.create_execution_ctx())?);

    // Check third list.
    assert_arrays_eq!(
        list_view.list_elements_at(2, &mut ctx)?,
        PrimitiveArray::from_iter([5i32, 6, 7]),
        &mut ctx
    );
    Ok(())
}

// Parameterized tests for ConstantArray scenarios.
#[rstest]
#[case::constant_sizes(true, false)] // Constant sizes, varying offsets
#[case::constant_offsets(false, true)] // Varying sizes, constant offsets
#[case::both_constant(true, true)] // Both constant
fn test_listview_with_constant_arrays(#[case] const_sizes: bool, #[case] const_offsets: bool) {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists vary by case:
    // - constant_sizes: [[1,2,3], [4,5,6], [7,8,9]] (size 3 each, varying offsets)
    // - constant_offsets: [[1,2,3], [1,2], [1]] (all start at 0, varying sizes)
    // - both_constant: [[1,2,3], [1,2,3], [1,2,3]] (all identical)
    let elements = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10].into_array();

    let offsets = if const_offsets {
        ConstantArray::new(0i32, 3).into_array()
    } else {
        buffer![0i32, 3, 6].into_array()
    };

    let sizes = if const_sizes {
        ConstantArray::new(3i32, 3).into_array()
    } else {
        buffer![3i32, 2, 1].into_array()
    };

    // Determine if the array is zero-copy to list based on test case.
    // The array is NOT zero-copy when there are overlaps (const_offsets case).
    let is_zctl = !const_offsets;

    let listview = unsafe {
        ListViewArray::new_unchecked(elements.into_array(), offsets, sizes, Validity::NonNullable)
            .with_zero_copy_to_list(is_zctl)
    };
    assert_eq!(listview.len(), 3);

    let expected_lists: &[&[i32]] = match (const_sizes, const_offsets) {
        (true, true) => &[&[1, 2, 3], &[1, 2, 3], &[1, 2, 3]],
        (true, false) => &[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9]],
        (false, true) => &[&[1, 2, 3], &[1, 2], &[1]],
        (false, false) => unreachable!(),
    };
    for (i, expected) in expected_lists.iter().enumerate() {
        let actual = listview.list_elements_at(i, &mut ctx).unwrap();
        if const_offsets && !const_sizes {
            assert_eq!(actual.execute_scalar(0, &mut ctx).unwrap(), 1i32.into());
        }
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter(expected.iter().copied()),
            &mut ctx
        );
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Validation tests
////////////////////////////////////////////////////////////////////////////////////////////////////

// Parameterized validation error tests.
#[rstest]
#[case::offset_size_overflow(
    buffer![1i32, 2, 3],
    buffer![2i32, 0],
    buffer![3i32, 1],
    "exceeds elements length"
)]
#[case::length_mismatch(
    buffer![1i32, 2, 3],
    buffer![0i32, 1],
    buffer![1i32, 1, 1],
    "same length"
)]
fn test_validation_errors(
    #[case] elements: vortex_buffer::Buffer<i32>,
    #[case] offsets: vortex_buffer::Buffer<i32>,
    #[case] sizes: vortex_buffer::Buffer<i32>,
    #[case] expected_error: &str,
) {
    let result = ListViewArray::try_new(
        elements.into_array(),
        offsets.into_array(),
        sizes.into_array(),
        Validity::NonNullable,
        &mut SESSION.create_execution_ctx(),
    );

    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains(expected_error));
}

#[test]
fn test_validate_nullable_offsets() {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists (invalid due to nullable offsets): [[1,2], [3], ???]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = PrimitiveArray::from_option_iter(vec![Some(0u32), Some(2), None]).into_array();
    let sizes = buffer![2u32, 1, 2].into_array();

    let result = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("offsets must be non-nullable")
    );
}

#[test]
fn test_validate_nullable_sizes() {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists (invalid due to nullable sizes): [[1,2], ???, [2,3]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = buffer![0u32, 2, 1].into_array();
    let sizes = PrimitiveArray::from_option_iter(vec![Some(2u32), None, Some(2)]).into_array();

    let result = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("sizes must be non-nullable")
    );
}

#[test]
fn test_validate_offset_plus_size_overflow() {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists (invalid due to overflow): would overflow, [[1], [1]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    // Create an offset + size that would overflow.
    let offsets = buffer![u32::MAX - 1, 0, 0].into_array();
    let sizes = buffer![2u32, 1, 1].into_array();

    let result = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("overflow") || err.to_string().contains("exceeds"),
        "Unexpected error: {err}"
    );
}

#[test]
fn test_validate_invalid_validity_length() {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists (invalid due to validity length mismatch): [[1,2], [3,4], [5]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = buffer![0u32, 2, 4].into_array();
    let sizes = buffer![2u32, 2, 1].into_array();
    // Validity has wrong length.
    let validity = Validity::Array(BoolArray::from_iter(vec![true, false]).into_array());

    let result = ListViewArray::try_new(elements, offsets, sizes, validity, &mut ctx);

    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("validity") && err.to_string().contains("size"),
        "Unexpected error: {err}"
    );
}

#[test]
fn test_validate_non_integer_offsets() {
    let mut ctx = SESSION.create_execution_ctx();
    // Logical lists (invalid due to float offsets): [[1,2], [3,4], [5]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    // Try to use float offsets.
    let offsets = buffer![0.0f32, 2.0, 4.0].into_array();
    let sizes = buffer![2u32, 2, 1].into_array();

    let result = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("integer"),
        "Unexpected error: {err}"
    );
}

#[test]
fn test_validate_different_int_types() {
    let mut ctx = SESSION.create_execution_ctx();
    // Test that different integer types work as long as sizes type ≤ offsets type.
    // Logical lists: [[1,2], [3], [2,3]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = buffer![0u64, 2, 1].into_array();
    let sizes = buffer![2u32, 1, 2].into_array();

    let _listview = ListViewArray::new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);
}

#[test]
fn test_validate_u64_overflow() {
    let mut ctx = SESSION.create_execution_ctx();
    // Test overflow with u64 offsets and sizes.
    // Logical lists (invalid due to u64 overflow): would overflow, [[0], [0]]
    let elements = PrimitiveArray::from_iter(0i32..100).into_array();
    let offsets = buffer![u64::MAX - 10, 0, 0].into_array();
    let sizes = buffer![20u64, 1, 1].into_array();

    let result = ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("overflow"),
        "Unexpected error: {err}"
    );
}

#[test]
fn test_verify_is_zero_copy_to_list() {
    let mut ctx = SESSION.create_execution_ctx();
    // Create a ListView that IS zero-copyable to List.
    // Logical lists: [[1,2], [3,4], [5]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = buffer![0i32, 2, 4].into_array(); // Sorted, no gaps
    let sizes = buffer![2i32, 2, 1].into_array(); // No overlaps

    let listview = ListViewArray::new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    // Marking as zero-copy-to-list validates the components and should succeed since offsets
    // are sorted and no overlaps exist.
    let zctl = unsafe { listview.with_zero_copy_to_list(true) };
    assert!(zctl.is_zero_copy_to_list());
}

#[test]
#[should_panic(expected = "Zero-copy-to-list requires views to be non-overlapping and ordered")]
fn test_verify_is_zero_copy_to_list_overlapping() {
    let mut ctx = SESSION.create_execution_ctx();
    // Create a ListView that is NOT zero-copyable to List due to overlapping views.
    // Logical lists: [[1,2], [2,3,4], [3,4]]
    let elements = buffer![1i32, 2, 3, 4, 5].into_array();
    let offsets = buffer![0i32, 1, 2].into_array(); // Sorted but overlapping
    let sizes = buffer![2i32, 3, 2].into_array(); // These cause overlaps

    let listview = ListViewArray::new(elements, offsets, sizes, Validity::NonNullable, &mut ctx);

    // Validation should reject overlapping list views.
    unsafe {
        let _zctl = listview.with_zero_copy_to_list(true);
    }
}

#[test]
#[should_panic(expected = "Zero-copy-to-list requires views to be non-overlapping and ordered")]
fn test_validate_monotonic_ends_with_nulls() {
    let mut ctx = SESSION.create_execution_ctx();
    // Regression test for issue #5412
    // Tests that validate_zctl catches incorrect NULL offsets

    // Create an array with buggy NULL offsets (as would be produced by the old naive_rebuild)
    // Elements: [1, 2, 3, 4]
    // View 0: [1, 2] at offset 0
    // View 1: [3, 4] at offset 2
    // View 2 (NULL): incorrectly at offset 2 (should be 4)
    let elements = buffer![1i32, 2, 3, 4].into_array();
    let offsets = buffer![0u32, 2, 2].into_array(); // Bug: NULL reuses offset 2
    let sizes = buffer![2u32, 2, 0].into_array();
    let validity = Validity::from_iter(vec![true, true, false]);

    let listview = ListViewArray::new(elements, offsets, sizes, validity, &mut ctx);

    // The array itself is valid (can be constructed)
    assert_eq!(listview.len(), 3);

    // But it should NOT be valid as zero-copy-to-list due to the monotonic violation
    // offset[1] + size[1] = 2 + 2 = 4, but offset[2] = 2, violating 4 <= 2
    // This should panic with our new monotonic check
    unsafe {
        let _zctl = listview.with_zero_copy_to_list(true);
    }
}

#[test]
fn test_validate_monotonic_ends_correct_nulls() {
    let mut ctx = SESSION.create_execution_ctx();
    // Test that correctly placed NULLs pass validation
    // Elements: [1, 2, 3, 4]
    // View 0: [1, 2] at offset 0
    // View 1: [3, 4] at offset 2
    // View 2 (NULL): correctly at offset 4 (after all data)
    let elements = buffer![1i32, 2, 3, 4].into_array();
    let offsets = buffer![0u32, 2, 4].into_array(); // Correct: NULL at position 4
    let sizes = buffer![2u32, 2, 0].into_array();
    let validity = Validity::from_iter(vec![true, true, false]);

    let listview = ListViewArray::new(elements, offsets, sizes, validity, &mut ctx);

    // Should be valid as zero-copy-to-list - this should NOT panic
    let zctl_listview = unsafe { listview.with_zero_copy_to_list(true) };
    assert!(zctl_listview.is_zero_copy_to_list());
}

#[cfg(debug_assertions)]
#[rstest]
#[case::gap_after_leading_empty(
    buffer![10i32, 20, 30],
    buffer![0u32, 2],
    buffer![0u32, 1],
)]
#[case::gap_between_empty_lists(
    buffer![10i32, 20],
    buffer![0u32, 2],
    buffer![0u32, 0],
)]
#[case::gap_before_trailing_empty(
    buffer![10i32, 20, 30],
    buffer![0u32, 3],
    buffer![1u32, 0],
)]
#[should_panic(expected = "Zero-copy-to-list requires contiguous views without gaps")]
fn test_validate_zctl_rejects_gaps_around_empty_lists(
    #[case] elements: vortex_buffer::Buffer<i32>,
    #[case] offsets: vortex_buffer::Buffer<u32>,
    #[case] sizes: vortex_buffer::Buffer<u32>,
) {
    let mut ctx = SESSION.create_execution_ctx();
    let listview = ListViewArray::new(
        elements.into_array(),
        offsets.into_array(),
        sizes.into_array(),
        Validity::NonNullable,
        &mut ctx,
    );
    // SAFETY: Intentionally passing invalid zero-copy metadata to verify the debug_assertions
    // validator rejects gaps around empty lists.
    unsafe {
        let _zctl = listview.with_zero_copy_to_list(true);
    }
}

#[test]
fn test_try_new_rejects_negative_signed_offsets_and_sizes() {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = PrimitiveArray::from_iter(0i32..300).into_array();

    // -1i8 reinterprets to 255u8, which is < 300 if signedness is ignored.
    let err = ListViewArray::try_new(
        elements.clone(),
        buffer![-1i8].into_array(),
        buffer![1i8].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("cannot have negative"),
        "unexpected error: {err}"
    );

    let err = ListViewArray::try_new(
        elements,
        buffer![0i8].into_array(),
        buffer![-1i8].into_array(),
        Validity::NonNullable,
        &mut ctx,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("cannot have negative"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_validate_overwrites_forged_stats_and_referenced_bounds_ignore_them() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = buffer![10i32, 20, 30, 40, 50].into_array();
    let offsets = buffer![1i32, 3].into_array();
    let sizes = buffer![2i32, 1].into_array();

    // Attach forged negative/out-of-bounds wire stats before validation.
    offsets.statistics().set(Stat::Min, Precision::exact(-5i32));
    offsets
        .statistics()
        .set(Stat::Max, Precision::exact(999i32));
    sizes.statistics().set(Stat::Min, Precision::exact(-3i32));
    sizes.statistics().set(Stat::Max, Precision::exact(999i32));

    let listview =
        ListViewArray::try_new(elements, offsets, sizes, Validity::NonNullable, &mut ctx)?;

    // Validation must overwrite Min/Max on offsets and sizes with verified bounds.
    assert_eq!(
        listview.offsets().statistics().get_as::<i32>(Stat::Min),
        Precision::exact(1i32)
    );
    assert_eq!(
        listview.offsets().statistics().get_as::<i32>(Stat::Max),
        Precision::exact(3i32)
    );
    assert_eq!(
        listview.sizes().statistics().get_as::<i32>(Stat::Min),
        Precision::exact(1i32)
    );
    assert_eq!(
        listview.sizes().statistics().get_as::<i32>(Stat::Max),
        Precision::exact(2i32)
    );
    assert_eq!(listview.referenced_element_bounds(&mut ctx)?, (1, 4));

    // Even if stats are forged afterwards, referenced_element_bounds ignores them and never panics.
    listview
        .offsets()
        .statistics()
        .set(Stat::Min, Precision::exact(-100i32));
    listview
        .offsets()
        .statistics()
        .set(Stat::Max, Precision::exact(500i32));
    listview
        .sizes()
        .statistics()
        .set(Stat::Max, Precision::exact(500i32));
    assert_eq!(listview.referenced_element_bounds(&mut ctx)?, (1, 4));

    // Constant-offset branch with forged negative/huge sizes stats also ignores them.
    let same_offsets = buffer![2i32, 2].into_array();
    let varied_sizes = buffer![1i32, 2].into_array();
    let same_lv = ListViewArray::try_new(
        buffer![10i32, 20, 30, 40, 50].into_array(),
        same_offsets,
        varied_sizes,
        Validity::NonNullable,
        &mut ctx,
    )?;
    same_lv
        .sizes()
        .statistics()
        .set(Stat::Max, Precision::exact(-7i32));
    assert_eq!(same_lv.referenced_element_bounds(&mut ctx)?, (2, 4));

    Ok(())
}
