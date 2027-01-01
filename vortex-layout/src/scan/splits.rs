// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use vortex_scan::selection::Selection;

use crate::scan::IDEAL_SPLIT_SIZE;

/// The maximum number of rows in a single range. This is somewhat arbitrarily chosen.
const MAX_RANGE_SIZE: u64 = IDEAL_SPLIT_SIZE / 25;

/// The minimum gap between ranges. This is somewhat arbitrarily chosen.
const MIN_GAP_BETWEEN_RANGES: u64 = IDEAL_SPLIT_SIZE / 2;

/// Target number of selected output rows per coalesced sparse split.
pub(crate) const TARGET_SPARSE_SPLIT_ROWS: u64 = 4_096;

/// Maximum input row span of a coalesced sparse split, capping the size of its selection mask
/// (1 Mi rows = 128 KiB bit buffer) and the number of skipped chunks walked during projection.
pub(crate) const MAX_COALESCED_INPUT_ROWS: u64 = 1 << 20;

/// Maximum number of underlying splits spanned by a single coalesced sparse split.
pub(crate) const MAX_COALESCED_SPLITS: usize = 128;

/// Maximum empty gap (in input rows) bridged between two adjacent selected ranges when
/// coalescing, bounding wasted bitmap storage to ~8 KiB per gap.
const MAX_COALESCED_GAP_ROWS: u64 = 65_536;

/// The way in which we compute splits for a file.
pub enum Splits {
    /// Natural splits computed by the layout reader (e.g., computing splits across different-sized
    /// column chunks).
    ///
    /// The boundaries are sorted in ascending order and deduplicated.
    Natural(Arc<[u64]>),

    /// Exact split ranges.
    ///
    /// This is an optimization for when we know the exact rows we need to get from a file (which is
    /// common if we just want to select a few (sparse) indices).
    Ranges(Vec<Range<u64>>),
}

/// Attempts to compute split ranges from the given selection.
pub fn attempt_split_ranges(
    selection: &Selection,
    row_range: Option<&Range<u64>>,
) -> Option<Vec<Range<u64>>> {
    if row_range.is_some_and(|row_range| row_range.is_empty()) {
        return Some(Vec::new());
    }

    let row_range = row_range.cloned().unwrap_or(0..u64::MAX);

    match selection {
        Selection::IncludeByIndex(buffer) => {
            let indices = buffer.as_slice();
            let start = indices.partition_point(|&index| index < row_range.start);
            let end = indices.partition_point(|&index| index < row_range.end);
            debug_assert!(indices[start..end].is_sorted());
            sparse_ranges(indices[start..end].iter().copied())
        }
        Selection::IncludeRoaring(roaring) => {
            let mut iter = roaring.iter();
            iter.advance_to(row_range.start);
            sparse_ranges(iter.take_while(|&index| index < row_range.end))
        }
        _ => None,
    }
}

/// Builds ranges covering the sorted, unique `indices`, or returns `None` if they are too dense
/// for exact ranges to beat the natural splits.
fn sparse_ranges(mut indices: impl Iterator<Item = u64>) -> Option<Vec<Range<u64>>> {
    let Some(first) = indices.next() else {
        return Some(Vec::new());
    };

    // We need to create ranges that will represent splits that cover our indices.
    // We want to make sure that we do not create too many splits. We also want to make sure our
    // splits do not cover too much as they would overlap column chunk boundaries.

    let mut ranges = Vec::new();
    let mut curr_start = first;
    let mut curr_end = first + 1; // Ranges are exclusive at the end.

    // Build the ranges by iterating over the indices and attempting to extend the current range.
    for idx in indices {
        // Check what the new range size would be if we extend the current range.
        let new_range_size = (idx + 1) - curr_start;
        let gap = (idx + 1) - curr_end;

        if new_range_size >= MAX_RANGE_SIZE {
            // If we need to start a new range, check that it is far enough away.
            if gap >= MIN_GAP_BETWEEN_RANGES {
                // Finalize the current range and start a new one.
                ranges.push(curr_start..curr_end);
                curr_start = idx;
                curr_end = idx + 1;
            } else {
                return None;
            }
        } else {
            // Extend the current range to include this index.
            curr_end = idx + 1;
        }
    }

    // Add the last range.
    ranges.push(curr_start..curr_end);

    Some(ranges)
}

/// Coalesces sparse index or roaring split ranges by selected output row count.
///
/// Empty ranges (those containing no selected rows) are dropped. Remaining ranges are merged in
/// ascending order as long as the combined range stays within [`TARGET_SPARSE_SPLIT_ROWS`]
/// selected output rows (further capped by `max_split_rows` when configured, e.g. via
/// `SplitBy::LayoutSubSplitting`), [`MAX_COALESCED_INPUT_ROWS`] total input rows,
/// [`MAX_COALESCED_GAP_ROWS`] gap rows between consecutive non-empty ranges, and
/// [`MAX_COALESCED_SPLITS`] spanned underlying splits.
pub(crate) fn coalesce_sparse_ranges(
    ranges: Vec<Range<u64>>,
    selection: &Selection,
    max_split_rows: Option<u64>,
) -> Vec<Range<u64>> {
    let target_selected = max_split_rows.map_or(TARGET_SPARSE_SPLIT_ROWS, |cap| {
        TARGET_SPARSE_SPLIT_ROWS.min(cap)
    });
    coalesce_sparse_ranges_with(
        ranges,
        selection,
        target_selected,
        MAX_COALESCED_INPUT_ROWS,
        MAX_COALESCED_GAP_ROWS,
        MAX_COALESCED_SPLITS,
    )
}

fn coalesce_sparse_ranges_with(
    ranges: Vec<Range<u64>>,
    selection: &Selection,
    target_selected_rows: u64,
    max_input_rows: u64,
    max_gap_rows: u64,
    max_splits: usize,
) -> Vec<Range<u64>> {
    debug_assert!(
        ranges.windows(2).all(|w| w[0].end <= w[1].start),
        "split ranges must be sorted and non-overlapping"
    );

    if ranges.is_empty() {
        return ranges;
    }

    let mut coalesced = Vec::with_capacity(ranges.len());
    let mut current: Option<(Range<u64>, u64, usize)> = None;

    // Advance a slice cursor for `IncludeByIndex` so empty gaps short-circuit in O(1).
    let mut index_cursor = match selection {
        Selection::IncludeByIndex(buf) => Some(buf.as_slice()),
        _ => None,
    };

    for (idx, range) in ranges.into_iter().enumerate() {
        if range.is_empty() {
            continue;
        }
        let selected = match &mut index_cursor {
            Some(remaining) => count_in_sorted_range(remaining, &range),
            None => selection.row_count_in_range(&range),
        };
        if selected == 0 {
            continue;
        }

        if let Some((curr_range, curr_selected, first_idx)) = &mut current {
            let gap = range.start.saturating_sub(curr_range.end);
            let merged_span = range.end.saturating_sub(curr_range.start);
            let merged_selected = curr_selected.saturating_add(selected);
            let spanned_splits = idx - *first_idx + 1;
            if gap <= max_gap_rows
                && merged_selected <= target_selected_rows
                && merged_span <= max_input_rows
                && spanned_splits <= max_splits
            {
                curr_range.end = range.end;
                *curr_selected = merged_selected;
                continue;
            }
            coalesced.push(curr_range.clone());
        }

        current = Some((range, selected, idx));
    }

    if let Some((curr_range, ..)) = current {
        coalesced.push(curr_range);
    }

    coalesced
}

/// Counts indices in `remaining` that fall within `range` and advances `remaining` past them.
///
/// Callers must pass sorted, non-overlapping ranges in ascending order.
fn count_in_sorted_range(remaining: &mut &[u64], range: &Range<u64>) -> u64 {
    if remaining.first().is_none_or(|&first| first >= range.end) {
        return 0;
    }
    let start = remaining.partition_point(|&idx| idx < range.start);
    *remaining = &remaining[start..];
    let end = remaining.partition_point(|&idx| idx < range.end);
    *remaining = &remaining[end..];
    end as u64
}

#[cfg(test)]
#[expect(
    clippy::single_range_in_vec_init,
    reason = "tests construct single-element lists of row ranges"
)]
mod tests {
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;

    use super::*;

    fn include(indices: impl IntoIterator<Item = u64>) -> Selection {
        Selection::IncludeByIndex(
            StrictSortedBuffer::try_new(Buffer::from_iter(indices))
                .vortex_expect("test indices must be strictly sorted"),
        )
    }

    #[test]
    fn split_ranges_intersect_row_range() {
        let ranges = attempt_split_ranges(&include([1, 3, 5, 7, 9]), Some(&(3..9)))
            .vortex_expect("sparse split planning should apply");

        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 3..8);
    }

    #[test]
    fn roaring_split_ranges_match_index_split_ranges() {
        let indices = [1u64, 3, 5, MAX_RANGE_SIZE * 2 + MIN_GAP_BETWEEN_RANGES];
        let roaring = Selection::IncludeRoaring(indices.into_iter().collect());

        for row_range in [None, Some(3..9), Some(6..9), Some(0..u64::MAX)] {
            assert_eq!(
                attempt_split_ranges(&roaring, row_range.as_ref()),
                attempt_split_ranges(&include(indices), row_range.as_ref()),
                "row range {row_range:?}"
            );
        }
    }

    #[test]
    fn dense_roaring_selection_uses_natural_splits() {
        let roaring = Selection::IncludeRoaring((0..MAX_RANGE_SIZE * 2).collect());
        assert_eq!(attempt_split_ranges(&roaring, None), None);
    }

    #[test]
    fn split_ranges_empty_intersection() {
        assert_eq!(
            attempt_split_ranges(&include([1, 3, 5]), Some(&(6..9))),
            Some(Vec::new())
        );
    }

    #[test]
    fn restrictive_row_range_enables_sparse_splits() {
        let indices = (0..MAX_RANGE_SIZE).chain([MAX_RANGE_SIZE + MIN_GAP_BETWEEN_RANGES]);
        let ranges = attempt_split_ranges(&include(indices), Some(&(MAX_RANGE_SIZE..u64::MAX)))
            .vortex_expect("the row range should make sparse split planning applicable");

        assert_eq!(ranges.len(), 1);
        assert_eq!(
            ranges[0],
            MAX_RANGE_SIZE + MIN_GAP_BETWEEN_RANGES..MAX_RANGE_SIZE + MIN_GAP_BETWEEN_RANGES + 1
        );
    }

    #[test]
    fn coalesce_sparse_ranges_merges_by_selected_rows() {
        let chunks: Vec<Range<u64>> = (0..62).map(|i| i * 16_384..(i + 1) * 16_384).collect();

        // 40 selected rows per chunk (2,480 total <= TARGET_SPARSE_SPLIT_ROWS) collapses into 1 split.
        let sparse_indices: Vec<u64> = (0..62)
            .flat_map(|chunk| (0..40).map(move |offset| chunk * 16_384 + offset * 400))
            .collect();
        let sparse_roaring = Selection::IncludeRoaring(sparse_indices.iter().copied().collect());
        let sparse_by_idx = include(sparse_indices);

        for selection in [&sparse_by_idx, &sparse_roaring] {
            let coalesced = coalesce_sparse_ranges(chunks.clone(), selection, None);
            assert_eq!(coalesced, [0..62 * 16_384]);
        }

        // 200 selected rows per chunk (12,400 total) groups into 20-chunk splits (4,000 rows each).
        let medium_indices: Vec<u64> = (0..62)
            .flat_map(|chunk| (0..200).map(move |offset| chunk * 16_384 + offset * 80))
            .collect();
        let medium_roaring = Selection::IncludeRoaring(medium_indices.iter().copied().collect());
        let medium_by_idx = include(medium_indices);

        for selection in [&medium_by_idx, &medium_roaring] {
            let coalesced = coalesce_sparse_ranges(chunks.clone(), selection, None);
            assert_eq!(
                coalesced,
                vec![
                    0..20 * 16_384,
                    20 * 16_384..40 * 16_384,
                    40 * 16_384..60 * 16_384,
                    60 * 16_384..62 * 16_384,
                ]
            );
        }
    }

    #[test]
    fn coalesce_sparse_ranges_respects_caps_and_drops_empty() {
        // Leading, interior, and trailing empty ranges are dropped, while hits within caps merge.
        let ranges = vec![0..10, 10..20, 20..30, 30..40, 40..50];
        let selection = include([12, 35]);
        let roaring = Selection::IncludeRoaring([12, 35].into_iter().collect());
        for sel in [&selection, &roaring] {
            assert_eq!(
                coalesce_sparse_ranges_with(ranges.clone(), sel, 10, 100, 100, 10),
                [10..40]
            );
            // Input row span cap prevents merging across wide gaps.
            assert_eq!(
                coalesce_sparse_ranges_with(ranges.clone(), sel, 10, 25, 100, 10),
                [10..20, 30..40]
            );
            // Gap cap prevents merging across empty gaps that would bloat bitmaps.
            assert_eq!(
                coalesce_sparse_ranges_with(ranges.clone(), sel, 10, 100, 5, 10),
                [10..20, 30..40]
            );
            // Spanned-splits cap counts skipped empty splits between hits.
            assert_eq!(
                coalesce_sparse_ranges_with(ranges.clone(), sel, 10, 100, 100, 2),
                [10..20, 30..40]
            );
        }

        // A dense split exceeding the target stays separate from adjacent sparse splits.
        let dense = include([2].into_iter().chain(10..20).chain([25]));
        assert_eq!(
            coalesce_sparse_ranges_with(vec![0..10, 10..20, 20..30], &dense, 5, 100, 100, 10),
            [0..10, 10..20, 20..30]
        );

        // Edge cases: empty, single selected/unselected/empty range, and near u64::MAX.
        assert_eq!(
            coalesce_sparse_ranges(Vec::new(), &selection, None),
            Vec::new()
        );
        assert_eq!(
            coalesce_sparse_ranges(Vec::from([10..20]), &selection, None),
            [10..20]
        );
        assert_eq!(
            coalesce_sparse_ranges(Vec::from([0..10]), &selection, None),
            Vec::new()
        );
        assert_eq!(
            coalesce_sparse_ranges(Vec::from([5..5]), &selection, None),
            Vec::new()
        );
        let near_max = include([u64::MAX - 5, u64::MAX - 1]);
        assert_eq!(
            coalesce_sparse_ranges(
                vec![u64::MAX - 6..u64::MAX - 3, u64::MAX - 3..u64::MAX],
                &near_max,
                None,
            ),
            [u64::MAX - 6..u64::MAX]
        );

        // Configured max_split_rows caps merged ranges.
        let dense_chunks: Vec<Range<u64>> = (0..6).map(|i| i * 100..(i + 1) * 100).collect();
        let all_rows = include(0..600);
        assert_eq!(
            coalesce_sparse_ranges(dense_chunks.clone(), &all_rows, Some(100)),
            dense_chunks
        );
    }
}
