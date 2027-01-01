// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use num_traits::FromPrimitive;
use num_traits::ToPrimitive;
use num_traits::Zero;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_mask::MaskValuesRef;

use crate::ArrayRef;
use crate::Canonical;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::ConstantArray;
use crate::arrays::List;
use crate::arrays::ListArray;
use crate::arrays::PiecewiseSequenceArray;
use crate::arrays::PrimitiveArray;
use crate::arrays::filter::FilterKernel;
use crate::arrays::filter::sparse_offsets::SPARSE_OFFSET_PROBE_MAX_COUNT;
use crate::arrays::filter::sparse_offsets::SparseOffsetProbe;
use crate::arrays::filter::sparse_offsets::should_probe_sparse_offsets;
use crate::arrays::list::ListArrayExt;
use crate::arrays::list::ListArraySlotsExt;
use crate::arrays::list::element_mask_from_offsets;
use crate::dtype::DType;
use crate::dtype::IntegerPType;
use crate::match_each_integer_ptype;
use crate::validity::Validity;

/// Crop when at least `1 / threshold` of referenced elements are unselected.
const PERCENTAGE_REFERENCED_UNSELECTED_ELEMENTS_THRESHOLD: usize = 20;

/// Minimum percentage of referenced-but-unselected prefix and suffix elements required before
/// cropping.
const N_REFERENCED_UNSELECTED_ELEMENTS_THRESHOLD: usize = 1024;

/// Maximum number of selected list rows that take the sparse element-run path.
const SPARSE_LIST_FILTER_MAX_COUNT: usize = SPARSE_OFFSET_PROBE_MAX_COUNT;

/// Maximum total selected elements gathered via a flat primitive index buffer.
const SPARSE_TAKE_FLAT_MAX_ELEMENTS: usize = 256;

/// Minimum span-to-selected-element ratio required to gather multi-run elements via `take` with a
/// `PiecewiseSequenceArray` instead of slicing the span and filtering with an element mask.
const SPARSE_TAKE_SPAN_RATIO: usize = 4;

/// Return the element range to construct new mask over and to subsequently filter. In the general case this will be the range
/// of elements referenced by a sublist.
///
/// If there are enough elements in head or tail that are referenced but not selected, it is more efficient
/// to bound the element range to the first and last selected indices. We can then expand the
/// mask only over this subset of elements, slice the elements array, and then filter. This avoids the
/// overhead of potentially wasteful mask reconstruction.
///
/// Returns the range and a flag indicating whether the range is a subinterval of the referenced element range.
fn element_range_from_offsets<O: IntegerPType>(
    offsets: &[O],
    selection: &MaskValuesRef,
) -> (Range<usize>, bool) {
    let referenced_elements_range = offsets[0].as_()..offsets[offsets.len() - 1].as_();

    let selected_indices = selection.indices();
    let first_selected_sublist_index = selected_indices[0];
    let last_selected_sublist_index = selected_indices[selected_indices.len() - 1];
    let selected_elements_range =
        offsets[first_selected_sublist_index].as_()..offsets[last_selected_sublist_index + 1].as_();
    let trimmed_element_count = referenced_elements_range.len() - selected_elements_range.len();

    if trimmed_element_count >= N_REFERENCED_UNSELECTED_ELEMENTS_THRESHOLD
        && trimmed_element_count.saturating_mul(PERCENTAGE_REFERENCED_UNSELECTED_ELEMENTS_THRESHOLD)
            >= referenced_elements_range.len()
    {
        (selected_elements_range, true)
    } else {
        (referenced_elements_range, false)
    }
}

fn push_element_run(runs: &mut Vec<(usize, usize)>, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    if let Some((prev_start, prev_len)) = runs.last_mut()
        && *prev_start + *prev_len == start
    {
        *prev_len += len;
    } else {
        runs.push((start, len));
    }
}

fn filter_sparse_elements(
    elements: &ArrayRef,
    element_dtype: &DType,
    runs: &[(usize, usize)],
    total_elements: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ArrayRef> {
    if total_elements == 0 {
        return Ok(Canonical::empty(element_dtype).into_array());
    }

    if let &[(start, len)] = runs {
        return elements.slice(start..start + len);
    }

    let first_start = runs[0].0;
    let (last_start, last_len) = *runs.last().vortex_expect("runs is non-empty");
    let last_end = last_start + last_len;
    let span_len = last_end - first_start;
    let gap_elements = span_len - total_elements;

    if total_elements <= SPARSE_TAKE_FLAT_MAX_ELEMENTS
        && span_len > total_elements.saturating_mul(2)
    {
        let indices = if last_end <= u32::MAX as usize {
            let mut indices = BufferMut::<u32>::with_capacity_in(total_elements, allocator.clone());
            for &(start, len) in runs {
                for pos in start..start + len {
                    #[expect(clippy::cast_possible_truncation)]
                    indices.push(pos as u32);
                }
            }
            PrimitiveArray::new(indices.freeze(), Validity::NonNullable).into_array()
        } else {
            let mut indices = BufferMut::<u64>::with_capacity_in(total_elements, allocator.clone());
            for &(start, len) in runs {
                for pos in start..start + len {
                    indices.push(pos as u64);
                }
            }
            PrimitiveArray::new(indices.freeze(), Validity::NonNullable).into_array()
        };
        return elements.take(indices);
    }

    if gap_elements >= N_REFERENCED_UNSELECTED_ELEMENTS_THRESHOLD
        && span_len > total_elements.saturating_mul(SPARSE_TAKE_SPAN_RATIO)
    {
        let mut starts = BufferMut::<u64>::with_capacity_in(runs.len(), allocator.clone());
        let mut lengths = BufferMut::<u64>::with_capacity_in(runs.len(), allocator.clone());
        for &(start, len) in runs {
            starts.push(start as u64);
            lengths.push(len as u64);
        }
        let multipliers = ConstantArray::new(1u64, runs.len()).into_array();
        // SAFETY: `starts` and `lengths` were validated against `elements.len()`, `total_elements`
        // equals the checked sum of `lengths`, and multiplier 1 preserves contiguous ranges.
        let indices = unsafe {
            PiecewiseSequenceArray::new_unchecked(
                starts.into_array(),
                lengths.into_array(),
                multipliers,
                total_elements,
            )
        };
        return elements.take(indices.into_array());
    }

    let relative_slices = runs
        .iter()
        .map(|&(start, len)| (start - first_start, start - first_start + len))
        .collect::<Vec<_>>();
    let element_mask = Mask::from_slices(span_len, relative_slices);
    elements.slice(first_start..last_end)?.filter(element_mask)
}

fn filter_sparse_list(
    array: ArrayView<'_, List>,
    selection: &MaskValuesRef,
    new_validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = array.offsets();
    let elements_len = array.elements().len();
    let selected_indices = selection.indices();
    let allocator = ctx.allocator().clone();
    let probe_offsets = should_probe_sparse_offsets(offsets, selection.true_count(), array.len());

    let mut runs = Vec::with_capacity(selected_indices.len());
    let mut total_elements = 0usize;
    let mut prev_end = 0usize;

    let new_offsets = if probe_offsets {
        let mut offset_probe = SparseOffsetProbe::new(offsets, elements_len);

        match_each_integer_ptype!(offsets.dtype().as_ptype(), |O| {
            let mut new_offsets =
                BufferMut::<O>::with_capacity_in(selected_indices.len() + 1, allocator.clone());
            new_offsets.push(O::zero());
            for &idx in selected_indices {
                let (start, end) = offset_probe.range_at(idx, ctx)?;
                vortex_ensure!(
                    start >= prev_end,
                    "List offsets are not monotonic at index {idx}: previous end {prev_end} > start {start}"
                );
                let len = end - start;
                prev_end = end;
                push_element_run(&mut runs, start, len);
                total_elements = total_elements
                    .checked_add(len)
                    .ok_or_else(|| vortex_err!("Filtered list element count overflow"))?;
                let next_offset = O::from_usize(total_elements).ok_or_else(|| {
                    vortex_err!("Filtered list offset {total_elements} exceeds offset type range")
                })?;
                new_offsets.push(next_offset);
            }
            new_offsets.freeze().into_array()
        })
    } else {
        match_each_integer_ptype!(offsets.dtype().as_ptype(), |O| {
            let offsets_buffer = offsets.clone().execute::<Buffer<O>>(ctx)?;
            let offsets = offsets_buffer.as_slice();
            let mut new_offsets =
                BufferMut::<O>::with_capacity_in(selected_indices.len() + 1, allocator.clone());
            new_offsets.push(O::zero());
            for &idx in selected_indices {
                let start = offsets[idx].to_usize().ok_or_else(|| {
                    vortex_err!("Failed to convert list offset at index {idx} to usize")
                })?;
                let end = offsets[idx + 1].to_usize().ok_or_else(|| {
                    vortex_err!(
                        "Failed to convert list offset at index {} to usize",
                        idx + 1
                    )
                })?;
                vortex_ensure!(
                    start >= prev_end && start <= end && end <= elements_len,
                    "Invalid list offset range {start}..{end} at index {idx} (prev_end={prev_end}, elements_len={elements_len})"
                );
                let len = end - start;
                prev_end = end;
                push_element_run(&mut runs, start, len);
                total_elements = total_elements
                    .checked_add(len)
                    .ok_or_else(|| vortex_err!("Filtered list element count overflow"))?;
                let next_offset = O::from_usize(total_elements).ok_or_else(|| {
                    vortex_err!("Filtered list offset {total_elements} exceeds offset type range")
                })?;
                new_offsets.push(next_offset);
            }
            new_offsets.freeze().into_array()
        })
    };

    let new_elements = filter_sparse_elements(
        array.elements(),
        array.element_dtype(),
        &runs,
        total_elements,
        &allocator,
    )?;

    // SAFETY: `new_offsets` are monotonically non-decreasing starting from 0 with length
    // `selection.true_count() + 1`, and `new_elements` holds the exact gathered element ranges.
    Ok(unsafe { ListArray::new_unchecked(new_elements, new_offsets, new_validity).into_array() })
}

impl FilterKernel for List {
    fn filter(
        array: ArrayView<'_, List>,
        mask: &Mask,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let selection = match mask {
            Mask::AllTrue(_) | Mask::AllFalse(_) => return Ok(None),
            Mask::Values(values) => values,
        };

        let new_validity = match array.validity()? {
            Validity::NonNullable => Validity::NonNullable,
            Validity::AllValid => Validity::AllValid,
            Validity::AllInvalid => {
                let elements = Canonical::empty(array.element_dtype()).into_array();
                let offsets = ConstantArray::new(0u64, selection.true_count() + 1).into_array();
                return Ok(Some(unsafe {
                    ListArray::new_unchecked(elements, offsets, Validity::AllInvalid).into_array()
                }));
            }
            Validity::Array(a) => Validity::Array(a.filter(mask.clone())?),
        };

        if selection.true_count() <= SPARSE_LIST_FILTER_MAX_COUNT {
            return filter_sparse_list(array, selection, new_validity, ctx).map(Some);
        }

        let offsets = array.offsets().clone();

        let (new_offsets, element_range, range_is_subinterval, element_mask) =
            match_each_integer_ptype!(offsets.dtype().as_ptype(), |O| {
                let offsets_buffer = offsets.execute::<Buffer<O>>(ctx)?;
                let offsets = offsets_buffer.as_slice();
                let mut new_offsets = BufferMut::<O>::with_capacity(selection.true_count() + 1);

                let mut offset = O::zero();
                unsafe { new_offsets.push_unchecked(offset) };
                for idx in selection.indices() {
                    let size = offsets[idx + 1] - offsets[*idx];
                    offset += size;
                    unsafe { new_offsets.push_unchecked(offset) };
                }

                // TODO(ngates): for very dense masks, there may be no point in filtering the elements,
                //  and instead we should construct a view against the unfiltered elements.
                let (element_range, range_is_subinterval) =
                    element_range_from_offsets::<O>(offsets, selection);
                let element_mask = element_mask_from_offsets(offsets, mask, element_range.clone());

                (
                    new_offsets.freeze().into_array(),
                    element_range,
                    range_is_subinterval,
                    element_mask,
                )
            });

        let new_elements = if range_is_subinterval {
            array
                .elements()
                .slice(element_range)?
                .filter(element_mask)?
        } else {
            array.sliced_elements(ctx)?.filter(element_mask)?
        };

        // SAFETY: new_offsets are monotonically increasing starting from 0 with length
        // true_count + 1, and the elements have been filtered to match.
        Ok(Some(unsafe {
            ListArray::new_unchecked(new_elements, new_offsets, new_validity).into_array()
        }))
    }
}

#[cfg(test)]
#[expect(clippy::cast_possible_truncation)]
mod tests {
    use std::sync::LazyLock;

    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::element_mask_from_offsets;
    use super::element_range_from_offsets;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::ListArray;
    use crate::arrays::PiecewiseSequenceArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::RunEnd;
    use crate::assert_arrays_eq;
    use crate::validity::Validity;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn element_mask_excludes_unselected_prefix_and_suffix() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_indices(5, [2]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };

        let offsets = [10u32, 20010, 40010, 60010, 80010, 100010];
        let (range, range_is_subinterval) = element_range_from_offsets(&offsets, &selection);
        let element_mask =
            element_mask_from_offsets(&offsets, &Mask::Values(selection), range.clone());

        assert_eq!(range, 40010..60010);
        assert!(range_is_subinterval);
        assert!(element_mask.all_true());
        assert_eq!(element_mask.len(), 20000);
        Ok(())
    }

    #[test]
    fn element_mask_retains_gaps_between_selected_lists() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_indices(5, [1, 3]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };

        let offsets = [10u32, 20010, 40010, 60010, 80010, 100010];
        let (range, range_is_subinterval) = element_range_from_offsets(&offsets, &selection);
        let element_mask =
            element_mask_from_offsets(&offsets, &Mask::Values(selection), range.clone());

        assert_eq!(range, 20010..80010);
        assert!(range_is_subinterval);
        assert_eq!(element_mask.len(), 60000);
        assert_eq!(element_mask.true_count(), 40000);
        assert_eq!(
            element_mask,
            Mask::from_slices(60000, vec![(0, 20000), (40000, 60000)])
        );
        Ok(())
    }

    #[test]
    fn element_range_preserves_complete_range_for_short_lists() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_indices(5, [2]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };

        let offsets = [10u32, 20, 30, 40, 50, 60];
        let (range, range_is_subinterval) = element_range_from_offsets(&offsets, &selection);
        let element_mask =
            element_mask_from_offsets(&offsets, &Mask::Values(selection), range.clone());

        assert_eq!(range, 10..60);
        assert!(!range_is_subinterval);
        assert_eq!(element_mask.len(), 50);
        assert_eq!(element_mask.true_count(), 10);
        assert_eq!(element_mask, Mask::from_slices(50, vec![(20, 30)]));
        Ok(())
    }

    #[test]
    fn element_range_requires_minimum_savings() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_indices(2, [0]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };

        let offsets = [0u32, 512, 1024];
        assert_eq!(
            element_range_from_offsets(&offsets, &selection),
            (0..1024, false)
        );
        Ok(())
    }

    #[test]
    fn element_range_requires_sufficient_savings_ratio() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_slices(100, vec![(0, 96)]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };
        let offsets = (0..=100).map(|index| index * 1000).collect::<Vec<u32>>();

        assert_eq!(
            element_range_from_offsets(&offsets, &selection),
            (0..100_000, false)
        );
        Ok(())
    }

    #[test]
    fn element_range_crops_at_sufficient_savings_ratio() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_slices(100, vec![(0, 95)]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };
        let offsets = (0..=100).map(|index| index * 1000).collect::<Vec<u32>>();

        assert_eq!(
            element_range_from_offsets(&offsets, &selection),
            (0..95_000, true)
        );
        Ok(())
    }

    #[test]
    fn element_mask_preserves_complete_range_for_edge_spanning_selection() -> VortexResult<()> {
        let Mask::Values(selection) = Mask::from_indices(5, [0, 4]) else {
            vortex_bail!("a partially selective mask uses Mask::Values")
        };

        let offsets = [10u32, 20010, 40010, 60010, 80010, 100010];
        let (range, range_is_subinterval) = element_range_from_offsets(&offsets, &selection);
        let element_mask =
            element_mask_from_offsets(&offsets, &Mask::Values(selection), range.clone());

        assert_eq!(range, 10..100010);
        assert!(!range_is_subinterval);
        assert_eq!(element_mask.len(), 100000);
        assert_eq!(element_mask.true_count(), 40000);
        assert_eq!(
            element_mask,
            Mask::from_slices(100000, vec![(0, 20000), (80000, 100000)])
        );
        Ok(())
    }

    #[test]
    fn sparse_filter_non_canonical_offsets_boundaries_and_gaps() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_lists = 2048usize;
        let width = 10usize;
        let elements = PrimitiveArray::from_iter(0..(num_lists * width) as i32).into_array();
        let offsets = PiecewiseSequenceArray::try_new(
            buffer![0u64].into_array(),
            buffer![(num_lists + 1) as u64].into_array(),
            buffer![width as u64].into_array(),
            num_lists + 1,
        )?
        .into_array();
        // SAFETY: `offsets` is `[0, 10, 20, ..., 20480]`, matching `elements.len()`.
        let list = unsafe { ListArray::new_unchecked(elements, offsets, Validity::NonNullable) }
            .into_array();

        for indices in [
            vec![0usize],
            vec![1000],
            vec![num_lists - 1],
            vec![0, num_lists - 1],
            vec![500, 501, 502],
            vec![0, 1, 1000, num_lists - 1],
        ] {
            let mask = Mask::from_indices(num_lists, indices.clone());
            let filtered = list.filter(mask)?;

            let mut expected_elements = Vec::with_capacity(indices.len() * width);
            let mut expected_offsets = Vec::with_capacity(indices.len() + 1);
            expected_offsets.push(0u64);
            for &row in &indices {
                let start = (row * width) as i32;
                expected_elements.extend(start..start + width as i32);
                expected_offsets.push(expected_elements.len() as u64);
            }
            let expected = ListArray::try_new(
                PrimitiveArray::from_iter(expected_elements).into_array(),
                Buffer::from(expected_offsets).into_array(),
                Validity::NonNullable,
                &mut ctx,
            )?;

            assert_arrays_eq!(filtered, expected, &mut ctx);
        }
        Ok(())
    }

    #[test]
    fn sparse_filter_large_runs_with_huge_gap() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_lists = 512usize;
        let width = 500usize;
        let elements = PrimitiveArray::from_iter(0..(num_lists * width) as u32).into_array();
        let offsets = PiecewiseSequenceArray::try_new(
            buffer![0u64].into_array(),
            buffer![(num_lists + 1) as u64].into_array(),
            buffer![width as u64].into_array(),
            num_lists + 1,
        )?
        .into_array();
        // SAFETY: `offsets` is `[0, 500, ..., 256000]`, matching `elements.len()`.
        let list = unsafe { ListArray::new_unchecked(elements, offsets, Validity::NonNullable) }
            .into_array();

        // Selects 1,000 elements across a 256,000-element span, exercising the piecewise take path.
        let mask = Mask::from_indices(num_lists, [0, num_lists - 1]);
        let filtered = list.filter(mask)?;

        let mut expected_elements = Vec::with_capacity(2 * width);
        expected_elements.extend(0..width as u32);
        let tail_start = ((num_lists - 1) * width) as u32;
        expected_elements.extend(tail_start..tail_start + width as u32);
        let expected = ListArray::try_new(
            PrimitiveArray::from_iter(expected_elements).into_array(),
            buffer![0u64, width as u64, (2 * width) as u64].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;

        assert_arrays_eq!(filtered, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn sparse_filter_empty_and_mixed_lists() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_lists = 2048usize;

        // All-empty lists with constant offsets.
        let all_empty = unsafe {
            ListArray::new_unchecked(
                PrimitiveArray::empty::<i32>(crate::dtype::Nullability::NonNullable).into_array(),
                ConstantArray::new(0u32, num_lists + 1).into_array(),
                Validity::NonNullable,
            )
        }
        .into_array();
        let filtered_empty = all_empty.filter(Mask::from_indices(num_lists, [0, 1000, 2047]))?;
        let expected_empty = ListArray::try_new(
            PrimitiveArray::empty::<i32>(crate::dtype::Nullability::NonNullable).into_array(),
            buffer![0u32, 0, 0, 0].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert_arrays_eq!(filtered_empty, expected_empty, &mut ctx);

        // Mixed empty and non-empty lists where row 10 is empty between adjacent non-empty rows 9
        // and 11, plus a distant non-empty row 2000.
        let elements = PrimitiveArray::from_iter(0i32..100).into_array();
        let offsets = RunEnd::try_new(
            buffer![9u32, 11, 2000, (num_lists + 1) as u32].into_array(),
            buffer![0u32, 4, 10, 15].into_array(),
            &mut ctx,
        )?
        .into_array();
        // Row 8: 0..4, row 9: 4..4 (empty), row 10: 4..10, row 1999: 10..15, row 2000: 15..15.
        let mixed = unsafe { ListArray::new_unchecked(elements, offsets, Validity::NonNullable) }
            .into_array();
        let filtered = mixed.filter(Mask::from_indices(num_lists, [8, 9, 10, 1999, 2000]))?;
        let expected = ListArray::try_new(
            PrimitiveArray::from_iter(0i32..15).into_array(),
            buffer![0u32, 4, 4, 10, 15, 15].into_array(),
            Validity::NonNullable,
            &mut ctx,
        )?;
        assert_arrays_eq!(filtered, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn sparse_filter_validity_variants_and_signed_sliced_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let num_lists = 2048usize;
        let width = 4usize;
        let start_offset = 100i64;
        let elements =
            PrimitiveArray::from_iter(0..(start_offset as usize + num_lists * width + 50) as i32)
                .into_array();
        let signed_offsets = PiecewiseSequenceArray::try_new_i64(
            buffer![start_offset].into_array(),
            buffer![(num_lists + 1) as u64].into_array(),
            buffer![width as i64].into_array(),
            num_lists + 1,
        )?
        .into_array();

        // Validity::AllValid
        let all_valid = unsafe {
            ListArray::new_unchecked(elements.clone(), signed_offsets.clone(), Validity::AllValid)
        }
        .into_array();
        let filtered = all_valid.filter(Mask::from_indices(num_lists, [0, num_lists - 1]))?;
        let last_start = start_offset as i32 + ((num_lists - 1) * width) as i32;
        let expected = ListArray::try_new(
            PrimitiveArray::from_iter(
                (start_offset as i32..start_offset as i32 + width as i32)
                    .chain(last_start..last_start + width as i32),
            )
            .into_array(),
            buffer![0i64, width as i64, (2 * width) as i64].into_array(),
            Validity::AllValid,
            &mut ctx,
        )?;
        assert_arrays_eq!(filtered, expected, &mut ctx);

        // Validity::AllInvalid
        let all_invalid = unsafe {
            ListArray::new_unchecked(
                elements.clone(),
                signed_offsets.clone(),
                Validity::AllInvalid,
            )
        }
        .into_array();
        let filtered_invalid = all_invalid.filter(Mask::from_indices(num_lists, [10, 2000]))?;
        let expected_invalid = ListArray::try_new(
            PrimitiveArray::empty::<i32>(crate::dtype::Nullability::NonNullable).into_array(),
            buffer![0u64, 0, 0].into_array(),
            Validity::AllInvalid,
            &mut ctx,
        )?;
        assert_arrays_eq!(filtered_invalid, expected_invalid, &mut ctx);

        // Validity::Array with non-canonical RunEndArray validity where null rows still span
        // non-empty element ranges.
        let validity_arr = RunEnd::try_new(
            buffer![10u32, 1000, num_lists as u32].into_array(),
            BoolArray::from_iter([true, false, true]).into_array(),
            &mut ctx,
        )?
        .into_array();
        let nullable = unsafe {
            ListArray::new_unchecked(elements, signed_offsets, Validity::Array(validity_arr))
        }
        .into_array();
        let filtered_nullable = nullable.filter(Mask::from_indices(num_lists, [0, 500, 1500]))?;
        let row1500_start = start_offset as i32 + (1500 * width) as i32;
        let expected_nullable = ListArray::try_new(
            PrimitiveArray::from_iter(
                (start_offset as i32..start_offset as i32 + width as i32)
                    .chain(row1500_start..row1500_start + width as i32),
            )
            .into_array(),
            buffer![0i64, width as i64, width as i64, (2 * width) as i64].into_array(),
            Validity::Array(BoolArray::from_iter([true, false, true]).into_array()),
            &mut ctx,
        )?;
        assert_arrays_eq!(filtered_nullable, expected_nullable, &mut ctx);
        Ok(())
    }

    #[test]
    fn sparse_list_filter_rejects_malformed_offsets_from_try_from_parts() -> VortexResult<()> {
        use std::sync::Arc;

        use crate::ArrayParts;
        use crate::arrays::List;
        use crate::arrays::list::ListData;
        use crate::dtype::DType;
        use crate::dtype::Nullability;
        use crate::dtype::PType;

        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::List(
            Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable)),
            Nullability::NonNullable,
        );
        let elements = buffer![1i32, 2, 3].into_array();

        for bad_offsets in [
            // Non-monotonic offsets (end < start)
            buffer![0u32, 3, 1, 1, 1].into_array(),
            // Out-of-bounds offset (> elements.len())
            buffer![0u32, 2, 99, 99, 99].into_array(),
        ] {
            let parts = ArrayParts::new(
                List,
                dtype.clone(),
                4,
                ListData,
                [Some(elements.clone()), Some(bad_offsets), None]
                    .into_iter()
                    .collect(),
            );
            let malformed = crate::Array::<List>::try_from_parts(parts)?.into_array();
            // Non-contiguous mask avoids slice/identity reductions and exercises the filter kernel.
            let res = malformed.filter(Mask::from_indices(4, [0, 2]))?;
            assert!(res.execute::<crate::Canonical>(&mut ctx).is_err());
        }
        Ok(())
    }
}
