// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BitBufferMut;
use vortex_error::VortexExpect;
use vortex_mask::Mask;
use vortex_mask::MaskValues;
use vortex_mask::MaskValuesRef;

use crate::arrays::FixedSizeListArray;
use crate::arrays::filter::execute::filter_validity;
use crate::arrays::fixed_size_list::FixedSizeListArrayExt;
use crate::arrays::fixed_size_list::FixedSizeListArraySlotsExt;

/// Selections of lists at least this long cache the ranges of selected elements on the element
/// mask. Those ranges hold at least this many elements each, so filters can copy them whole
/// rather than walk the bitmap.
const MIN_CACHED_SLICES_LIST_SIZE: usize = 8;

/// Filter implementation for [`FixedSizeListArray`].
///
/// Expands the selection mask to cover all elements within selected lists and pushes the expanded
/// mask down to the child elements array.
pub fn filter_fixed_size_list(
    array: &FixedSizeListArray,
    selection_mask: &MaskValuesRef,
) -> FixedSizeListArray {
    let filtered_validity = filter_validity(
        array
            .validity()
            .vortex_expect("validity is derivable for a valid FixedSizeListArray"),
        selection_mask,
    );

    let elements = array.elements();
    let new_len = selection_mask.true_count();
    let list_size = array.list_size();

    let new_elements = {
        if list_size != 0 {
            let elements_mask =
                compute_mask_for_fsl_elements(selection_mask.as_ref(), list_size as usize);

            let new_elements = elements
                .filter(elements_mask)
                .vortex_expect("FixedSizeListArray elements are guaranteed to support filter");
            debug_assert_eq!(new_elements.len(), new_len * list_size as usize);

            new_elements
        } else {
            // We make a special case for degenerate `FixedSizeList` arrays.
            debug_assert_eq!(
                elements.len(),
                0,
                "degenerate FixedSizeListArray is invalid"
            );

            elements.clone()
        }
    };

    // SAFETY:
    // - A valid zero-width array has no elements, which the zero-width branch preserves.
    // - Otherwise, the expanded selection retains `list_size` elements for each selected list.
    // - Filtering validity with `selection_mask` gives it the required `new_len`.
    unsafe {
        FixedSizeListArray::new_unchecked(new_elements, list_size, filtered_validity, new_len)
    }
}

/// Given a mask for a fixed-size list array, creates a new mask for the underlying elements.
///
/// This function simply "expands" out the input `selection_mask` by duplicating each bit
/// `list_size` times.
///
/// The output `Mask` is guaranteed to have a length equal to `selection_mask.len() * list_size`.
///
/// The element bitmap is built directly rather than from a list of ranges: each run of selected
/// lists is filled a word at a time.
fn compute_mask_for_fsl_elements(selection_mask: &MaskValues, list_size: usize) -> Mask {
    let selection = selection_mask.bit_buffer();
    let len = selection.len() * list_size;

    if list_size == 1 {
        return Mask::from_buffer(selection.clone());
    }

    let cache_slices = list_size >= MIN_CACHED_SLICES_LIST_SIZE;
    let mut elements = BitBufferMut::new_unset(len);
    let mut slices = Vec::new();
    for (start, end) in selection.set_slices() {
        let (start, end) = (start * list_size, end * list_size);
        // SAFETY: selected lists lie within the selection, so `start <= end <= len`.
        unsafe { elements.fill_range_unchecked(start, end, true) };
        if cache_slices {
            slices.push((start, end));
        }
    }

    let elements = elements.freeze();
    if cache_slices {
        // SAFETY: scaling nonempty, ordered, disjoint runs by a positive list size
        // preserves their order and bounds. These are exactly the ranges filled above
        // in the initially empty bitmap.
        unsafe { Mask::from_buffer_with_slices_unchecked(elements, slices) }
    } else {
        Mask::from_buffer(elements)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::buffer;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::compute_mask_for_fsl_elements;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::FixedSizeListArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::compute::conformance::filter::test_filter_conformance;
    use crate::dtype::Nullability;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn test_filter_fixed_size_list_conformance() {
        let elements = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6, 7, 8, 9]);
        let array = FixedSizeListArray::new(elements.into_array(), 3, Validity::NonNullable, 3);
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn test_filter_fixed_size_list_with_nulls_conformance() {
        let elements =
            PrimitiveArray::from_option_iter([Some(1i32), None, Some(3), Some(4), Some(5), None]);
        let validity = Validity::from_iter([true, false, true]);
        let array = FixedSizeListArray::new(elements.into_array(), 2, validity, 3);
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[test]
    fn filter_fixed_size_list_selects_correct_lists() {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = PrimitiveArray::from_iter([10i32, 20, 30, 40, 50, 60]);
        let array = FixedSizeListArray::new(elements.into_array(), 2, Validity::NonNullable, 3);

        let mask = Mask::from_iter([true, false, true]);
        let filtered = array.filter(mask).unwrap();

        // Should select lists 0 and 2: [10, 20] and [50, 60].
        let expected_elements = PrimitiveArray::from_iter([10i32, 20, 50, 60]);
        let expected =
            FixedSizeListArray::new(expected_elements.into_array(), 2, Validity::NonNullable, 2);

        assert_arrays_eq!(filtered, expected, &mut ctx);
    }

    #[test]
    fn filter_degenerate_list_size_zero() {
        let mut ctx = SESSION.create_execution_ctx();
        let elements = PrimitiveArray::empty::<i32>(Nullability::NonNullable);
        let array = FixedSizeListArray::new(elements.into_array(), 0, Validity::NonNullable, 5);

        let mask = Mask::from_iter([true, false, true, false, true]);
        let filtered = array.filter(mask).unwrap();

        let expected_elements = PrimitiveArray::empty::<i32>(Nullability::NonNullable);
        let expected =
            FixedSizeListArray::new(expected_elements.into_array(), 0, Validity::NonNullable, 3);

        assert_arrays_eq!(filtered, expected, &mut ctx);
    }

    #[test]
    fn filter_nested_fixed_size_lists() {
        let mut ctx = SESSION.create_execution_ctx();
        // Inner lists of size 2, outer lists of size 2 (so 2 outer lists, each with 2 inner lists).
        let inner_elements = buffer![1i32, 2, 3, 4, 5, 6, 7, 8].into_array();
        let inner_fsl = FixedSizeListArray::new(inner_elements, 2, Validity::NonNullable, 4);
        let outer_fsl =
            FixedSizeListArray::new(inner_fsl.into_array(), 2, Validity::NonNullable, 2);

        // Keep only the second outer list.
        let mask = Mask::from_iter([false, true]);
        let filtered = outer_fsl.filter(mask).unwrap();

        let expected_inner_elements = buffer![5i32, 6, 7, 8].into_array();
        let expected_inner =
            FixedSizeListArray::new(expected_inner_elements, 2, Validity::NonNullable, 2);
        let expected_outer =
            FixedSizeListArray::new(expected_inner.into_array(), 2, Validity::NonNullable, 1);

        assert_arrays_eq!(filtered, expected_outer, &mut ctx);
    }

    #[rstest]
    fn expanded_mask_repeats_each_bit(
        #[values(1, 2, 3, 4, 5, 8, 16, 63, 64, 65, 130)] list_size: usize,
        #[values(0.01, 0.5, 0.99)] density: f64,
        #[values(0, 5, 64)] offset: usize,
    ) {
        let mut rng = StdRng::seed_from_u64(0);
        let bits = BitBuffer::from_iter((0..offset + 333).map(|_| rng.random_bool(density)))
            .slice(offset..);
        let Mask::Values(selection) = Mask::from_buffer(bits.clone()) else {
            unreachable!("the selection is neither empty nor full")
        };

        let expanded = compute_mask_for_fsl_elements(&selection, list_size);
        let expected = Mask::from_buffer(BitBuffer::from_iter(
            bits.iter()
                .flat_map(|selected| std::iter::repeat_n(selected, list_size)),
        ));
        assert_eq!(expanded, expected);

        let values = expanded.values().unwrap();
        if list_size >= 8 {
            let expected_slices: Vec<_> = values.bit_buffer().set_slices().collect();
            assert_eq!(values.cached_slices(), Some(expected_slices.as_slice()));
        } else {
            assert!(values.cached_slices().is_none());
        }
    }
}
