// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::ops::Range;
use std::sync::Arc;

use vortex_scan::selection::Selection;

use crate::scan::IDEAL_SPLIT_SIZE;
use crate::scan::split_by::sub_split_size;

/// The maximum number of rows in a single range. This is somewhat arbitrarily chosen.
const MAX_RANGE_SIZE: u64 = IDEAL_SPLIT_SIZE / 25;

/// The minimum gap between ranges. This is somewhat arbitrarily chosen.
const MIN_GAP_BETWEEN_RANGES: u64 = IDEAL_SPLIT_SIZE / 2;

/// The way in which we compute splits for a file.
pub enum Splits {
    /// Natural split boundaries computed by the layout reader (or supplied by the caller).
    ///
    /// The boundaries are sorted in ascending order and deduplicated. When `max_rows` is `Some`,
    /// spans wider than `max_rows` are lazily sub-divided during iteration.
    Natural {
        boundaries: Arc<[u64]>,
        max_rows: Option<u64>,
    },

    /// Fixed-size splits of `step` rows over `range`, generated lazily during iteration.
    RowCount { range: Range<u64>, step: u64 },

    /// Exact split ranges.
    ///
    /// This is an optimization for when we know the exact rows we need to get from a file (which is
    /// common if we just want to select a few (sparse) indices).
    Ranges(Arc<[Range<u64>]>),
}

impl Splits {
    pub fn natural(boundaries: Arc<[u64]>) -> Self {
        debug_assert!(boundaries.is_sorted(), "boundaries must be sorted");
        Self::Natural {
            boundaries,
            max_rows: None,
        }
    }

    pub fn subdivided(boundaries: Arc<[u64]>, max_rows: u64) -> Self {
        debug_assert!(boundaries.is_sorted(), "boundaries must be sorted");
        debug_assert!(max_rows > 0, "max_rows must be non-zero");
        Self::Natural {
            boundaries,
            max_rows: Some(max_rows),
        }
    }

    pub fn row_count(range: Range<u64>, step: u64) -> Self {
        debug_assert!(step > 0, "step must be non-zero");
        Self::RowCount { range, step }
    }

    pub fn ranges(ranges: Vec<Range<u64>>) -> Self {
        Self::Ranges(ranges.into())
    }

    /// Lazily iterate split ranges, optionally clamped to `row_range`.
    pub fn iter_ranges(&self, row_range: Option<Range<u64>>) -> SplitRanges {
        match self {
            Self::Natural {
                boundaries,
                max_rows,
            } => {
                debug_assert!(boundaries.is_sorted(), "boundaries must be sorted");
                let subdivide = match max_rows {
                    Some(max_rows) => Subdivide::Even {
                        max_rows: *max_rows,
                    },
                    None => Subdivide::None,
                };
                SplitRanges(SplitRangesInner::Boundaries(BoundaryRanges::new(
                    BoundarySource::Slice(Arc::clone(boundaries)),
                    subdivide,
                    row_range,
                )))
            }
            Self::RowCount { range, step } => {
                let source = if range.start < range.end {
                    BoundarySource::Pair([range.start, range.end])
                } else {
                    BoundarySource::Pair([range.end, range.end])
                };
                SplitRanges(SplitRangesInner::Boundaries(BoundaryRanges::new(
                    source,
                    Subdivide::Fixed { step: *step },
                    row_range,
                )))
            }
            Self::Ranges(ranges) => {
                let idx = if row_range.as_ref().is_some_and(Range::is_empty) {
                    ranges.len()
                } else {
                    0
                };
                SplitRanges(SplitRangesInner::Ranges(ClampedRanges {
                    ranges: Arc::clone(ranges),
                    idx,
                    clamp: row_range,
                }))
            }
        }
    }
}

/// Owned, lazy iterator over the row ranges of a [`Splits`].
pub struct SplitRanges(SplitRangesInner);

enum SplitRangesInner {
    Boundaries(BoundaryRanges),
    Ranges(ClampedRanges),
}

impl Iterator for SplitRanges {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Range<u64>> {
        match &mut self.0 {
            SplitRangesInner::Boundaries(iter) => iter.next(),
            SplitRangesInner::Ranges(iter) => iter.next(),
        }
    }
}

enum BoundarySource {
    Slice(Arc<[u64]>),
    Pair([u64; 2]),
}

impl BoundarySource {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Slice(slice) => slice,
            Self::Pair(pair) => pair,
        }
    }
}

#[derive(Clone, Copy)]
enum Subdivide {
    None,
    Even { max_rows: u64 },
    Fixed { step: u64 },
}

impl Subdivide {
    fn step_for(self, span: u64) -> Option<u64> {
        match self {
            Self::None => None,
            Self::Even { max_rows } => (span > max_rows).then(|| sub_split_size(span, max_rows)),
            Self::Fixed { step } => (span > step).then_some(step),
        }
    }
}

struct BoundaryRanges {
    source: BoundarySource,
    subdivide: Subdivide,
    curr: u64,
    end: u64,
    next_idx: usize,
    span_end: u64,
    sub_next: u64,
    sub_step: u64,
}

impl BoundaryRanges {
    fn empty() -> Self {
        Self {
            source: BoundarySource::Pair([0, 0]),
            subdivide: Subdivide::None,
            curr: 0,
            end: 0,
            next_idx: 0,
            span_end: 0,
            sub_next: 0,
            sub_step: 0,
        }
    }

    fn new(source: BoundarySource, subdivide: Subdivide, row_range: Option<Range<u64>>) -> Self {
        let boundaries = source.as_slice();
        let range = match row_range {
            Some(range) => range,
            None => match (boundaries.first(), boundaries.last()) {
                (Some(&start), Some(&end)) => start..end,
                _ => return Self::empty(),
            },
        };
        if range.is_empty() {
            return Self::empty();
        }

        let next_idx = boundaries.partition_point(|&x| x <= range.start);
        Self {
            source,
            subdivide,
            curr: range.start,
            end: range.end,
            next_idx,
            span_end: 0,
            sub_next: 0,
            sub_step: 0,
        }
    }

    fn advance_to(&mut self, next: u64) -> Range<u64> {
        let range = self.curr..next;
        self.curr = next;
        range
    }
}

impl Iterator for BoundaryRanges {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Range<u64>> {
        if self.curr >= self.end {
            return None;
        }
        if self.sub_next < self.span_end {
            let next = self.sub_next;
            self.sub_next = next.saturating_add(self.sub_step);
            return Some(self.advance_to(next));
        }
        if self.curr < self.span_end {
            return Some(self.advance_to(self.span_end));
        }

        let boundaries = self.source.as_slice();
        while self.next_idx < boundaries.len() && boundaries[self.next_idx] <= self.curr {
            self.next_idx += 1;
        }
        if self.next_idx >= boundaries.len() {
            return Some(self.advance_to(self.end));
        }

        let hi = boundaries[self.next_idx];
        self.next_idx += 1;
        self.span_end = hi.min(self.end);
        self.sub_next = self.span_end;
        if self.next_idx >= 2 {
            let lo = boundaries[self.next_idx - 2];
            if let Some(step) = self.subdivide.step_for(hi - lo) {
                let first = if self.curr <= lo {
                    lo.saturating_add(step)
                } else {
                    // `lo < self.curr < hi` holds here, so `base <= self.curr`.
                    let base = lo + ((self.curr - lo) / step) * step;
                    base.saturating_add(step)
                };
                if first < self.span_end {
                    self.sub_step = step;
                    self.sub_next = first.saturating_add(step);
                    return Some(self.advance_to(first));
                }
            }
        }
        Some(self.advance_to(self.span_end))
    }
}

struct ClampedRanges {
    ranges: Arc<[Range<u64>]>,
    idx: usize,
    clamp: Option<Range<u64>>,
}

impl Iterator for ClampedRanges {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Range<u64>> {
        while self.idx < self.ranges.len() {
            let range = self.ranges[self.idx].clone();
            self.idx += 1;
            match &self.clamp {
                None => return Some(range),
                Some(clamp) => {
                    let start = cmp::max(range.start, clamp.start);
                    let end = cmp::min(range.end, clamp.end);
                    if start < end {
                        return Some(start..end);
                    }
                }
            }
        }
        None
    }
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

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::iter;
    use std::sync::Arc;

    use itertools::Itertools;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::prelude::StdRng;
    use vortex_array::MaskFuture;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_bail;
    use vortex_expr::BoundExpression;
    use vortex_mask::Mask;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;

    use super::*;
    use crate::ArrayFuture;
    use crate::LayoutReader;
    use crate::RowSplits;
    use crate::SplitRange;
    use crate::scan::split_by::DEFAULT_MAX_SPLIT_ROWS;
    use crate::scan::split_by::SplitBy;

    fn include(indices: impl IntoIterator<Item = u64>) -> Selection {
        Selection::IncludeByIndex(
            StrictSortedBuffer::try_new(Buffer::from_iter(indices))
                .vortex_expect("test indices must be strictly sorted"),
        )
    }

    fn materialize_and_clamp(boundaries: &[u64], row_range: Option<Range<u64>>) -> Vec<Range<u64>> {
        let clamped: Vec<u64> = match row_range {
            None => boundaries.to_vec(),
            Some(range) if range.is_empty() => return Vec::new(),
            Some(range) => {
                let lo = boundaries.partition_point(|&x| x <= range.start);
                let hi = boundaries.partition_point(|&x| x < range.end);
                iter::once(range.start)
                    .chain(boundaries[lo..hi].iter().copied())
                    .chain(iter::once(range.end))
                    .collect()
            }
        };
        clamped
            .into_iter()
            .tuple_windows()
            .map(|(start, end)| start..end)
            .collect()
    }

    struct StubBoundaryReader {
        name: Arc<str>,
        dtype: DType,
        row_count: u64,
        interior: Vec<(u64, bool)>,
    }

    impl StubBoundaryReader {
        fn new(row_count: u64, interior: Vec<(u64, bool)>) -> Self {
            Self {
                name: Arc::from("stub"),
                dtype: DType::Primitive(PType::U8, Nullability::NonNullable),
                row_count,
                interior,
            }
        }
    }

    impl LayoutReader for StubBoundaryReader {
        fn name(&self) -> &Arc<str> {
            &self.name
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn dtype(&self) -> &DType {
            &self.dtype
        }

        fn row_count(&self) -> u64 {
            self.row_count
        }

        fn register_splits(
            &self,
            _field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            let range = split_range.row_range();
            for &(pos, is_soft) in &self.interior {
                if pos > range.start && pos < range.end {
                    let root_pos = split_range.row_offset() + pos;
                    splits.push(root_pos);
                    if is_soft {
                        splits.mark_soft([root_pos]);
                    }
                }
            }
            splits.push(split_range.root_row_range().end);
            Ok(())
        }

        fn pruning_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: Mask,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed")
        }

        fn filter_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            vortex_bail!("not needed")
        }

        fn projection_evaluation(
            &self,
            _: &Range<u64>,
            _: &BoundExpression,
            _: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            vortex_bail!("not needed")
        }
    }

    #[test]
    fn lazy_splits_match_materialized_splits() -> VortexResult<()> {
        let mut rng = StdRng::seed_from_u64(13270);
        let fixed_cases = [
            (
                0u64..0,
                vec![],
                vec![None, Some(0..0), Some(0..5), Some(5..5)],
            ),
            (0..1, vec![], vec![None, Some(0..1), Some(0..0), Some(1..1)]),
            (
                5..15,
                vec![(7, true), (9, false), (12, true)],
                vec![
                    None,
                    Some(5..15),
                    Some(6..14),
                    Some(8..11),
                    Some(0..20),
                    Some(0..5),
                    Some(15..20),
                    Some(7..7),
                ],
            ),
            (
                0..250_000,
                vec![(50_000, false)],
                vec![
                    None,
                    Some(0..250_000),
                    Some(25_000..180_000),
                    Some(50_000..150_000),
                ],
            ),
        ];

        for (split_range, interior, clamps) in fixed_cases {
            let reader = StubBoundaryReader::new(split_range.end.max(1), interior);
            for split_by in [
                SplitBy::Layout,
                SplitBy::LayoutSubSplitting { max_rows: 3 },
                SplitBy::LayoutSubSplitting { max_rows: 4 },
                SplitBy::LayoutSubSplitting {
                    max_rows: DEFAULT_MAX_SPLIT_ROWS,
                },
                SplitBy::RowCount(3),
                SplitBy::RowCount(100_000),
            ] {
                let materialized = split_by.splits(&reader, &split_range, &[FieldMask::All])?;
                let lazy = split_by.prepare_splits(&reader, &split_range, &[FieldMask::All])?;
                for clamp in &clamps {
                    let expected = materialize_and_clamp(&materialized, clamp.clone());
                    let actual: Vec<_> = lazy.iter_ranges(clamp.clone()).collect();
                    assert_eq!(
                        actual, expected,
                        "mismatch for {split_by:?}, split_range={split_range:?}, clamp={clamp:?}"
                    );
                }
            }
        }

        // Randomized parity check across spans, soft boundaries, split sizes, and clamps.
        for _ in 0..200 {
            let start = rng.random_range(0..50u64);
            let len = rng.random_range(0..300u64);
            let split_range = start..start + len;
            let mut interior = Vec::new();
            let mut pos = start;
            for _ in 0..rng.random_range(0..12) {
                pos += rng.random_range(1..40u64);
                if pos < split_range.end {
                    interior.push((pos, rng.random_bool(0.5)));
                }
            }
            let reader = StubBoundaryReader::new(split_range.end.max(1), interior);
            let max_rows = rng.random_range(1..80u64);
            let step = rng.random_range(1..80usize);
            for split_by in [
                SplitBy::Layout,
                SplitBy::LayoutSubSplitting { max_rows },
                SplitBy::RowCount(step),
            ] {
                let materialized = split_by.splits(&reader, &split_range, &[FieldMask::All])?;
                let lazy = split_by.prepare_splits(&reader, &split_range, &[FieldMask::All])?;
                for _ in 0..4 {
                    let clamp = if rng.random_bool(0.2) {
                        None
                    } else {
                        let a = rng.random_range(0..split_range.end + 20);
                        let b = rng.random_range(0..split_range.end + 20);
                        Some(a..b)
                    };
                    let expected = materialize_and_clamp(&materialized, clamp.clone());
                    let actual: Vec<_> = lazy.iter_ranges(clamp.clone()).collect();
                    assert_eq!(
                        actual, expected,
                        "mismatch for {split_by:?}, split_range={split_range:?}, clamp={clamp:?}"
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn lazy_splits_handle_huge_and_u64_max_ranges() {
        const HUGE_ROWS: u64 = 850_000_000_000;

        let sub = Splits::subdivided(vec![0, HUGE_ROWS].into(), DEFAULT_MAX_SPLIT_ROWS);
        let first_five: Vec<_> = sub.iter_ranges(None).take(5).collect();
        assert_eq!(
            first_five,
            vec![
                0..100_000,
                100_000..200_000,
                200_000..300_000,
                300_000..400_000,
                400_000..500_000,
            ]
        );

        let rc = Splits::row_count(0..HUGE_ROWS, DEFAULT_MAX_SPLIT_ROWS);
        let first_five_rc: Vec<_> = rc.iter_ranges(None).take(5).collect();
        assert_eq!(first_five_rc, first_five);

        // Near u64::MAX must not overflow when subdividing or clamping.
        let near_max = Splits::subdivided(vec![u64::MAX - 3, u64::MAX].into(), 2);
        assert_eq!(
            near_max.iter_ranges(None).collect::<Vec<_>>(),
            vec![(u64::MAX - 3)..(u64::MAX - 1), (u64::MAX - 1)..u64::MAX]
        );
        assert_eq!(
            near_max
                .iter_ranges(Some((u64::MAX - 1)..u64::MAX))
                .collect::<Vec<_>>(),
            vec![(u64::MAX - 1)..u64::MAX]
        );

        let full_u64 = Splits::row_count(0..u64::MAX, DEFAULT_MAX_SPLIT_ROWS);
        let tail: Vec<_> = full_u64
            .iter_ranges(Some((u64::MAX - 250_000)..u64::MAX))
            .collect();
        assert_eq!(tail.first().map(|r| r.start), Some(u64::MAX - 250_000));
        assert_eq!(tail.last().map(|r| r.end), Some(u64::MAX));
        assert!(tail.windows(2).all(|w| w[0].end == w[1].start));
        assert!(
            tail.iter()
                .all(|r| r.end - r.start <= DEFAULT_MAX_SPLIT_ROWS)
        );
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
}
