// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::buffer;
use vortex_error::VortexExpect;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray as _;
use crate::RecursiveCanonical;
use crate::arrays::ConstantArray;
use crate::arrays::PrimitiveArray;
use crate::assert_arrays_eq;
use crate::dtype::Nullability;
use crate::validity::Validity;

/// Test conformance of the take compute function for an array.
///
/// This function tests various scenarios including:
/// - Taking all elements
/// - Taking no elements
/// - Taking selective elements
/// - Taking with out-of-bounds indices (should panic)
/// - Taking with nullable indices
/// - Edge cases like empty arrays
pub fn test_take_conformance(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();

    if len > 0 {
        test_take_all(array, ctx);
        test_take_selective(array, ctx);
        test_take_first_and_last(array, ctx);
        test_take_with_nullable_indices(array, ctx);
        test_take_null_slot_out_of_bounds_ignored(array, ctx);
        test_take_repeated_indices(array, ctx);
    }

    test_empty_indices(array, ctx);

    // Additional edge cases for non-empty arrays
    if len > 0 {
        test_take_reverse(array, ctx);
        test_take_single_middle(array, ctx);
    }

    if len > 3 {
        test_take_random_unsorted(array, ctx);
        test_take_contiguous_range(array, ctx);
        test_take_mixed_repeated(array, ctx);
    }

    // Test for larger arrays
    if len >= 1024 {
        test_take_large_indices(array, ctx);
    }
}

/// Verifies that taking with out-of-bounds indices returns an error rather than panicking or
/// wrapping negative signed indices into large arrays.
pub fn test_take_out_of_bounds(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    assert!(
        len > 0,
        "test_take_out_of_bounds requires a non-empty array"
    );

    // Positive out-of-bounds index (non-null).
    let oob = PrimitiveArray::from_iter([0u64, len as u64]).into_array();
    assert!(
        array
            .take(oob)
            .and_then(|a| a.execute::<RecursiveCanonical>(ctx))
            .is_err(),
        "positive out-of-bounds take index must return Err for {}",
        array.encoding_id()
    );

    // Negative `i8` index (catches signed->unsigned wraparound when `len > i8::MAX`).
    let neg_i8 = PrimitiveArray::from_iter([0i8, -1i8]).into_array();
    assert!(
        array
            .take(neg_i8)
            .and_then(|a| a.execute::<RecursiveCanonical>(ctx))
            .is_err(),
        "negative i8 take index must return Err for {}",
        array.encoding_id()
    );

    // Nullable indices where a valid lane is out of bounds and a null lane is also out of bounds.
    let nullable_oob = PrimitiveArray::new(
        buffer![0i8, -1i8, -2i8],
        Validity::from_iter([true, false, true]),
    )
    .into_array();
    assert!(
        array
            .take(nullable_oob)
            .and_then(|a| a.execute::<RecursiveCanonical>(ctx))
            .is_err(),
        "nullable valid-lane negative take index must return Err for {}",
        array.encoding_id()
    );

    // Constant negative index (exercises DictConstantCodesKernel).
    let const_neg = ConstantArray::new(-1i8, 2).into_array();
    assert!(
        array
            .take(const_neg)
            .and_then(|a| a.execute::<RecursiveCanonical>(ctx))
            .is_err(),
        "constant negative take index must return Err for {}",
        array.encoding_id()
    );
}

fn test_take_null_slot_out_of_bounds_ignored(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    // Garbage payloads at null index positions must be ignored without failing.
    let indices = PrimitiveArray::new(buffer![0i8, -1i8], Validity::from_iter([true, false]));
    let result = array
        .take(indices.into_array())
        .vortex_expect("take with null-slot OOB payload should construct")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take with null-slot OOB payload should succeed")
        .0
        .into_array();
    assert_eq!(result.len(), 2);
    assert_eq!(
        array
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
            .into_nullable(),
        result
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
    );
    assert!(
        result
            .execute_scalar(1, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
            .is_null()
    );

    // All-null indices with garbage payloads must also succeed.
    let all_null = PrimitiveArray::new(buffer![-1i8, -2i8], Validity::from_iter([false, false]));
    let result = array
        .take(all_null.into_array())
        .vortex_expect("take with all-null OOB payloads should construct")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take with all-null OOB payloads should succeed")
        .0
        .into_array();
    assert_eq!(result.len(), 2);
    assert!(
        result
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
            .is_null()
    );
    assert!(
        result
            .execute_scalar(1, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
            .is_null()
    );
}

pub(super) fn test_take_all(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    let indices = PrimitiveArray::from_iter(0..len as u64);
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), len);
    assert_eq!(result.dtype(), array.dtype());

    // The aggregate comparator does not support every dtype in this suite, including unions.
    for i in 0..len {
        assert_eq!(
            array
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

#[expect(clippy::cast_possible_truncation)]
fn test_take_selective(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();

    // Take every other element
    let indices: Vec<u64> = (0..len as u64).step_by(2).collect();
    let expected_len = indices.len();
    let indices_array = PrimitiveArray::from_iter(indices.clone());

    let result = array
        .take(indices_array.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();
    assert_eq!(result.len(), expected_len);

    // Verify the taken elements
    for (result_idx, &original_idx) in indices.iter().enumerate() {
        assert_eq!(
            array
                .execute_scalar(original_idx as usize, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(result_idx, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

fn test_take_first_and_last(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    let indices = PrimitiveArray::from_iter([0u64, (len - 1) as u64]);
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), 2);
    assert_eq!(
        array
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test"),
        result
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
    );
    assert_eq!(
        array
            .execute_scalar(len - 1, ctx)
            .vortex_expect("scalar_at should succeed in conformance test"),
        result
            .execute_scalar(1, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
    );
}

#[expect(clippy::cast_possible_truncation)]
fn test_take_with_nullable_indices(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();

    // Create indices with some null values
    let indices_vec: Vec<Option<u64>> = if len >= 3 {
        vec![Some(0), None, Some((len - 1) as u64)]
    } else if len >= 2 {
        vec![Some(0), None]
    } else {
        vec![None]
    };

    let indices = PrimitiveArray::from_option_iter(indices_vec.clone());
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), indices_vec.len());
    assert_eq!(
        result.dtype(),
        &array.dtype().with_nullability(Nullability::Nullable)
    );

    // Verify values
    for (i, idx_opt) in indices_vec.iter().enumerate() {
        match idx_opt {
            Some(idx) => {
                let expected = array
                    .execute_scalar(*idx as usize, ctx)
                    .vortex_expect("scalar_at should succeed in conformance test");
                let actual = result
                    .execute_scalar(i, ctx)
                    .vortex_expect("scalar_at should succeed in conformance test");
                assert_eq!(expected, actual);
            }
            None => {
                assert!(
                    result
                        .execute_scalar(i, ctx)
                        .vortex_expect("scalar_at should succeed in conformance test")
                        .is_null()
                );
            }
        }
    }
}

pub(super) fn test_take_repeated_indices(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    if array.is_empty() {
        return;
    }

    // Take the first element multiple times
    let indices = buffer![0u64, 0, 0].into_array();
    let result = array
        .take(indices)
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), 3);
    let first_elem = array
        .execute_scalar(0, ctx)
        .vortex_expect("scalar_at should succeed in conformance test");
    for i in 0..3 {
        assert_eq!(
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            first_elem
        );
    }
}

fn test_empty_indices(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let indices = PrimitiveArray::empty::<u64>(Nullability::NonNullable);
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test");

    assert_arrays_eq!(result, Canonical::empty(array.dtype()), ctx);
}

fn test_take_reverse(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    // Take elements in reverse order
    let indices = PrimitiveArray::from_iter((0..len as u64).rev());
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), len);

    // Verify elements are in reverse order
    for i in 0..len {
        assert_eq!(
            array
                .execute_scalar(len - 1 - i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

fn test_take_single_middle(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    let middle_idx = len / 2;

    let indices = PrimitiveArray::from_iter([middle_idx as u64]);
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), 1);
    assert_eq!(
        array
            .execute_scalar(middle_idx, ctx)
            .vortex_expect("scalar_at should succeed in conformance test"),
        result
            .execute_scalar(0, ctx)
            .vortex_expect("scalar_at should succeed in conformance test")
    );
}

#[expect(clippy::cast_possible_truncation)]
fn test_take_random_unsorted(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();

    // Create a pseudo-random but deterministic pattern
    let mut indices = Vec::with_capacity(len.min(10));
    let mut idx = 1u64;
    for _ in 0..len.min(10) {
        indices.push((idx * 7 + 3) % len as u64);
        idx = (idx * 3 + 1) % len as u64;
    }

    let indices_array = PrimitiveArray::from_iter(indices.clone());
    let result = array
        .take(indices_array.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), indices.len());

    // Verify elements match
    for (i, &idx) in indices.iter().enumerate() {
        assert_eq!(
            array
                .execute_scalar(idx as usize, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

fn test_take_contiguous_range(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();
    let start = len / 4;
    let end = len / 2;

    // Take a contiguous range from the middle
    let indices = PrimitiveArray::from_iter(start as u64..end as u64);
    let result = array
        .take(indices.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), end - start);

    // Verify elements
    for i in 0..(end - start) {
        assert_eq!(
            array
                .execute_scalar(start + i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

#[expect(clippy::cast_possible_truncation)]
fn test_take_mixed_repeated(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    let len = array.len();

    // Create pattern with some repeated indices
    let indices = vec![
        0u64,
        0,
        1,
        1,
        len as u64 / 2,
        len as u64 / 2,
        len as u64 / 2,
        (len - 1) as u64,
    ];

    let indices_array = PrimitiveArray::from_iter(indices.clone());
    let result = array
        .take(indices_array.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), indices.len());

    // Verify elements
    for (i, &idx) in indices.iter().enumerate() {
        assert_eq!(
            array
                .execute_scalar(idx as usize, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}

#[expect(clippy::cast_possible_truncation)]
fn test_take_large_indices(array: &ArrayRef, ctx: &mut ExecutionCtx) {
    // Test with a large number of indices to stress test performance
    let len = array.len();
    let num_indices = 10000.min(len * 3);

    // Create many indices with a pattern
    let indices: Vec<u64> = (0..num_indices)
        .map(|i| ((i * 17 + 5) % len) as u64)
        .collect();

    let indices_array = PrimitiveArray::from_iter(indices.clone());
    let result = array
        .take(indices_array.into_array())
        .vortex_expect("take should succeed in conformance test")
        .execute::<RecursiveCanonical>(ctx)
        .vortex_expect("take execution should succeed in conformance test")
        .0
        .into_array();

    assert_eq!(result.len(), num_indices);

    // Spot check a few elements
    for i in (0..num_indices).step_by(1000) {
        let expected_idx = indices[i] as usize;
        assert_eq!(
            array
                .execute_scalar(expected_idx, ctx)
                .vortex_expect("scalar_at should succeed in conformance test"),
            result
                .execute_scalar(i, ctx)
                .vortex_expect("scalar_at should succeed in conformance test")
        );
    }
}
