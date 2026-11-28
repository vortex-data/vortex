// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_buffer::BitBufferMut;
use vortex_mask::Mask;

use crate::dtype::IntegerPType;

/// Expand a list-row selection to a mask relative to `elements`.
///
/// The list offsets must be monotonic, with one more offset than rows. The element range must
/// contain every selected list's elements, and may include unreferenced elements at either end.
pub fn element_mask_from_offsets<O: IntegerPType>(
    offsets: &[O],
    lists: &Mask,
    elements: Range<usize>,
) -> Mask {
    assert_eq!(offsets.len() - 1, lists.len());
    let len = elements.len();
    if lists.all_false() || len == 0 {
        return Mask::new_false(len);
    }
    if lists.all_true()
        && offsets[0].as_() == elements.start
        && offsets[lists.len()].as_() == elements.end
    {
        return Mask::new_true(len);
    }

    let mut bits = BitBufferMut::new_unset(len);
    let mut fill = |start: O, stop: O| {
        bits.fill_range(
            start.as_() - elements.start,
            stop.as_() - elements.start,
            true,
        );
    };
    match lists {
        Mask::AllTrue(rows) => fill(offsets[0], offsets[*rows]),
        Mask::AllFalse(_) => unreachable!("handled above"),
        Mask::Values(values) => {
            if let Some(runs) = values.cached_slices() {
                for &(start, stop) in runs {
                    fill(offsets[start], offsets[stop]);
                }
            } else if values.true_count() / (lists.false_count() + 1) >= 8 {
                // Even if every unset bit separates two runs, the average run has at least eight rows.
                for (start, stop) in values.bit_buffer().set_slices() {
                    fill(offsets[start], offsets[stop]);
                }
            } else if let Some(indices) = values.cached_indices() {
                for &row in indices {
                    fill(offsets[row], offsets[row + 1]);
                }
            } else {
                for (bounds, selected) in offsets.windows(2).zip(values.bit_buffer().iter()) {
                    if selected {
                        fill(bounds[0], bounds[1]);
                    }
                }
            }
        }
    }
    Mask::from_buffer(bits.freeze())
}
