// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! How a scan's rows are cut into the units of its parts plan.
//!
//! A part pays a fixed cost to start, such as pruning against zone maps, and workers reading
//! parts of the same column chunk contend for its segments. So a scan is cut where the chunks of
//! the columns it reads end, by [`units`]. A chunk is cut inside only where a host splits a scan
//! into more pieces than its units, by [`at_least_units`], on the row grid of
//! [`ROW_BLOCK_SIZE`], weighed by the rows that survive.

use std::cmp::Ordering;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

use vortex_error::VortexExpect;

use super::ROW_BLOCK_SIZE;

/// [`ROW_BLOCK_SIZE`] in the row domain.
const BLOCK: u64 = ROW_BLOCK_SIZE as u64;

/// The most surviving rows of a part that a host asks no more parts of.
const MAX_PART_ROWS: u64 = 128 * BLOCK;

/// The narrowest unit: a span between two chunk boundaries narrower than this joins its
/// neighbour.
///
/// Chosen from measurement: each unit costs a worker about 25 us of fixed work (building its
/// planners, filter setup, read bookkeeping), and a worker's reads are only as dense as the units it
/// has claimed. On TPC-H SF10 lineitem (chunks shared by every column every 262K rows) with
/// DataFusion on NVMe, 262K / 512K / 1M-row units ran q14 in 19.1 / 17.9 / 17.6 ms and q15 in
/// 38.9 / 36.6 / 35.7 ms (develop 17.4 and 33.8), and q6, q12 and q19 did not move. Wider units
/// leave fewer for the last workers to share; the claim rule in the worker keeps that tail short.
/// A per-unit cost model of the scan's columns would replace this constant.
const MIN_UNIT_ROWS: u64 = 128 * BLOCK;

/// The points at which a scan of `rows` is cut into parts: `rows.start`, each cut in order, then
/// `rows.end`. A scan with no rows has no parts.
///
/// Each part is weighed by its rows in `surviving`, the sorted, disjoint row ranges the scan's
/// zone pruning keeps, or by all its rows when that is `None`.
///
/// The rows are first cut at every one of the sorted chunk `boundaries` of the columns the scan
/// reads. Where fewer than `min_parts` of the spans between them weigh anything, the spans that
/// weigh the most per piece are cut inside, one more piece at a time, into pieces of equal weight
/// at multiples of [`ROW_BLOCK_SIZE`] from the span's start, until enough pieces weigh anything or
/// none can be cut further. The pieces are then joined in order into as many parts as the
/// larger of `min_parts` and the parts of [`MAX_PART_ROWS`] the weight needs, but no more than
/// the pieces that weigh anything, so that the heaviest part weighs as little as it can. A piece
/// that weighs nothing joins the part before it.
///
/// So a cut falls inside a chunk only where the chunks are too few for `min_parts`, and a scan
/// whose zones keep few rows spreads them over its parts.
///
/// The cuts depend only on the arguments, so two engines that agree on a scan's rows, boundaries
/// and surviving rows cut it into the same parts.
fn split_points(
    rows: Range<u64>,
    boundaries: &[u64],
    surviving: Option<&[Range<u64>]>,
    min_parts: usize,
) -> Vec<u64> {
    if rows.is_empty() {
        return Vec::new();
    }
    let weight = |range: Range<u64>| match surviving {
        None => range.end - range.start,
        Some(surviving) => surviving_rows(surviving, range),
    };
    let total = weight(rows.clone());
    if total == 0 {
        return vec![rows.start, rows.end];
    }
    let inner = boundaries
        .iter()
        .copied()
        .filter(|&boundary| boundary > rows.start && boundary < rows.end);
    let edges: Vec<u64> = std::iter::once(rows.start)
        .chain(inner)
        .chain(std::iter::once(rows.end))
        .collect();
    let mut spans: Vec<Span> = edges
        .windows(2)
        .map(|pair| Span::new(pair[0]..pair[1], &weight))
        .collect();
    let floor = min_parts.max(1);
    loop {
        let weighed: usize = spans.iter().map(Span::weighed).sum();
        if weighed >= floor {
            break;
        }
        // One more piece for each missing part, to the spans with the most weight per piece.
        let mut heap: BinaryHeap<(PieceWeight, Reverse<usize>)> = spans
            .iter()
            .enumerate()
            .filter(|(_, span)| !span.full)
            .map(|(idx, span)| (span.piece_weight(), Reverse(idx)))
            .collect();
        if heap.is_empty() {
            break;
        }
        let mut cut = Vec::new();
        for _ in weighed..floor {
            let Some((_, Reverse(idx))) = heap.pop() else {
                break;
            };
            let span = &mut spans[idx];
            span.cuts += 1;
            if span.cuts < span.blocks() {
                heap.push((span.piece_weight(), Reverse(idx)));
            }
            cut.push(idx);
        }
        cut.sort_unstable();
        cut.dedup();
        for idx in cut {
            spans[idx].cut(&weight);
        }
    }
    let pieces: Vec<(Range<u64>, u64)> = spans.into_iter().flat_map(|span| span.pieces).collect();
    let weighed = pieces.iter().filter(|(_, weight)| *weight > 0).count();
    let capped = usize::try_from(total.div_ceil(MAX_PART_ROWS)).unwrap_or(usize::MAX);
    join(rows, &pieces, floor.max(capped).min(weighed))
}

/// A span between two chunk boundaries and the pieces it is cut into.
struct Span {
    range: Range<u64>,
    weight: u64,
    /// The pieces the span is cut into, at most.
    cuts: u64,
    pieces: Vec<(Range<u64>, u64)>,
    /// Whether cutting the span into more pieces would add no piece that weighs anything.
    full: bool,
}

impl Span {
    fn new(range: Range<u64>, weight: &impl Fn(Range<u64>) -> u64) -> Self {
        let span_weight = weight(range.clone());
        let mut span = Self {
            pieces: vec![(range.clone(), span_weight)],
            range,
            weight: span_weight,
            cuts: 1,
            full: false,
        };
        span.full = span_weight == 0 || span.blocks() <= 1;
        span
    }

    fn blocks(&self) -> u64 {
        (self.range.end - self.range.start).div_ceil(BLOCK)
    }

    /// The pieces of the span that weigh anything.
    fn weighed(&self) -> usize {
        self.pieces.iter().filter(|(_, weight)| *weight > 0).count()
    }

    /// The weight of each piece of the span were it cut once more.
    fn piece_weight(&self) -> PieceWeight {
        PieceWeight {
            weight: self.weight,
            pieces: self.cuts,
        }
    }

    /// Cuts the span into up to `cuts` pieces of about equal weight at multiples of
    /// [`ROW_BLOCK_SIZE`] from its start.
    fn cut(&mut self, weight: &impl Fn(Range<u64>) -> u64) {
        let range = self.range.clone();
        let blocks = self.blocks();
        let pieces = self.cuts.clamp(1, blocks);
        let mut start = range.start;
        self.pieces.clear();
        for piece in 1..pieces {
            let goal =
                u64::try_from(u128::from(self.weight) * u128::from(piece) / u128::from(pieces))
                    .vortex_expect("a share of the span's weight");
            // The first block end from the span's start whose prefix reaches the goal.
            let (mut lo, mut hi) = ((start - range.start).div_ceil(BLOCK).max(1), blocks);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if weight(range.start..range.start + mid * BLOCK) >= goal {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            let end = (range.start + lo * BLOCK).min(range.end);
            if end > start && end < range.end {
                self.pieces.push((start..end, weight(start..end)));
                start = end;
            }
        }
        self.pieces
            .push((start..range.end, weight(start..range.end)));
        let weighed = u64::try_from(self.weighed()).unwrap_or(u64::MAX);
        self.full = self.cuts >= blocks || weighed < self.cuts;
    }
}

/// The weight of each of a span's pieces, ordered by `weight / pieces` without rounding.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PieceWeight {
    weight: u64,
    pieces: u64,
}

impl Ord for PieceWeight {
    fn cmp(&self, other: &Self) -> Ordering {
        (u128::from(self.weight) * u128::from(other.pieces))
            .cmp(&(u128::from(other.weight) * u128::from(self.pieces)))
    }
}

impl PartialOrd for PieceWeight {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Joins the `pieces` of `rows`, in order, into `parts` parts whose heaviest part weighs as little
/// as it can, as the points between them. `parts` is at least one and at most the pieces that
/// weigh anything. A piece that weighs nothing joins the part before it.
fn join(rows: Range<u64>, pieces: &[(Range<u64>, u64)], parts: usize) -> Vec<u64> {
    let parts = parts.max(1);
    // The pieces that weigh anything from each piece on.
    let mut left = vec![0usize; pieces.len() + 1];
    for (idx, (_, weight)) in pieces.iter().enumerate().rev() {
        left[idx] = left[idx + 1] + usize::from(*weight > 0);
    }
    // The fewest parts no heavier than `limit` the pieces join into.
    let fewest = |limit: u64| {
        let (mut count, mut part) = (1usize, 0u64);
        for &(_, weight) in pieces {
            if weight > 0 && part > 0 && part + weight > limit {
                count += 1;
                part = 0;
            }
            part += weight;
        }
        count
    };
    let heaviest = pieces.iter().map(|(_, weight)| *weight).max().unwrap_or(0);
    let total = pieces.iter().map(|(_, weight)| *weight).sum::<u64>();
    let (mut lo, mut hi) = (heaviest, total.max(heaviest));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if fewest(mid) <= parts {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let mut points = vec![rows.start];
    let (mut opened, mut part) = (1usize, 0u64);
    for (idx, (range, weight)) in pieces.iter().enumerate() {
        // A part closes where the next piece would make it too heavy, or where every piece left
        // that weighs anything must start a part of its own to make `parts`.
        if *weight > 0 && part > 0 && (part + weight > lo || left[idx] <= parts - opened) {
            points.push(range.start);
            opened += 1;
            part = 0;
        }
        part += weight;
    }
    points.push(rows.end);
    points
}

/// The rows of `range` in the sorted, disjoint `surviving` ranges.
fn surviving_rows(surviving: &[Range<u64>], range: Range<u64>) -> u64 {
    let first = surviving.partition_point(|kept| kept.end <= range.start);
    surviving[first..]
        .iter()
        .take_while(|kept| kept.start < range.end)
        .map(|kept| kept.end.min(range.end) - kept.start.max(range.start))
        .sum()
}

/// The units of a scan of `rows`, in row order: the spans between the sorted chunk `boundaries`
/// of the columns the scan reads, leaving out the units of which no row is in `surviving`, the
/// sorted, disjoint rows the scan's zone pruning keeps (all rows when `None`).
///
/// A boundary that leaves a span narrower than [`MIN_UNIT_ROWS`] since the last one kept is
/// dropped, as is the last one kept where it leaves a span that narrow before `rows.end`, so a
/// column chunked finer than its neighbours does not cut the scan into slivers.
///
/// No unit cuts a chunk, so no two claims decode the same chunk. Unlike the layout reader, a
/// span wider than its default split is not cut further: a scan of a few narrow columns, whose
/// chunks are wide, runs fastest with a chunk per claim, and the files of a multi-file scan give
/// threads units enough.
pub(crate) fn units(
    rows: Range<u64>,
    boundaries: &[u64],
    surviving: Option<&[Range<u64>]>,
) -> Vec<Range<u64>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let min = MIN_UNIT_ROWS;
    let mut kept = vec![rows.start];
    for &boundary in boundaries
        .iter()
        .filter(|&&boundary| boundary > rows.start && boundary < rows.end)
    {
        if boundary - kept[kept.len() - 1] >= min {
            kept.push(boundary);
        }
    }
    if kept.len() > 1 && rows.end - kept[kept.len() - 1] < min {
        kept.pop();
    }
    kept.push(rows.end);
    kept.windows(2)
        .map(|pair| pair[0]..pair[1])
        .filter(|unit| {
            surviving.is_none_or(|surviving| surviving_rows(surviving, unit.clone()) > 0)
        })
        .collect()
}

/// `units`, sorted and disjoint, cut further where they are fewer than `min_units`, so that a host
/// asking for `min_units` pieces gets one for each where the rows hold the blocks: the units'
/// edges are cut by [`split_points`] into at least `min_units` parts of even weight in
/// `surviving`, leaving out the parts of which no row survives.
///
/// Where the units are at least `min_units`, they are returned as they are, so a chunk is cut
/// inside only for a scan, such as a small table's, that has fewer chunks than the host has
/// threads to give it.
pub(crate) fn at_least_units(
    units: Vec<Range<u64>>,
    surviving: Option<&[Range<u64>]>,
    min_units: usize,
) -> Vec<Range<u64>> {
    let (Some(first), Some(last)) = (units.first(), units.last()) else {
        return units;
    };
    if units.len() >= min_units {
        return units;
    }
    let rows = first.start..last.end;
    let edges: Vec<u64> = units
        .iter()
        .flat_map(|unit| [unit.start, unit.end])
        .collect();
    parts_between(&split_points(rows, &edges, surviving, min_units))
        .into_iter()
        .filter(|part| {
            surviving.is_none_or(|surviving| surviving_rows(surviving, part.clone()) > 0)
        })
        .collect()
}

/// The parts between consecutive `points`.
fn parts_between(points: &[u64]) -> Vec<Range<u64>> {
    points.windows(2).map(|pair| pair[0]..pair[1]).collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    const B: u64 = BLOCK;
    const U: u64 = MIN_UNIT_ROWS;

    const M: u64 = MAX_PART_ROWS;

    #[rstest]
    #[case::empty(0..0, &[], None, 1, vec![])]
    #[case::one_chunk(0..3 * B, &[], None, 1, vec![0, 3 * B])]
    #[case::large_chunk_stays_whole(0..3 * M, &[], None, 1, vec![0, 3 * M])]
    #[case::joins_chunks_up_to_the_cap(
        0..4 * M, &[M / 2, M, 3 * M / 2, 2 * M, 3 * M], None, 1, vec![0, M, 2 * M, 3 * M, 4 * M]
    )]
    #[case::keeps_off_grid_boundaries(
        0..8 * B, &[3 * B - 100, 5 * B + 7], None, 3, vec![0, 3 * B - 100, 5 * B + 7, 8 * B]
    )]
    #[case::cuts_a_chunk_for_the_floor(0..4 * B, &[], None, 4, vec![0, B, 2 * B, 3 * B, 4 * B])]
    #[case::cuts_on_the_chunk_grid(
        0..2 * B + 100, &[100], None, 3, vec![0, 100, B + 100, 2 * B + 100]
    )]
    #[case::no_more_parts_than_blocks(0..2 * B + 1, &[], None, 8, vec![0, B, 2 * B, 2 * B + 1])]
    #[case::pruned_chunks_join_their_neighbour(
        0..4 * B, &[B, 2 * B, 3 * B], Some(&[B..2 * B, 3 * B..4 * B][..]), 2,
        vec![0, 3 * B, 4 * B]
    )]
    #[allow(clippy::single_range_in_vec_init, reason = "one surviving range")]
    #[case::cuts_by_surviving_rows(
        0..8 * B, &[], Some(&[6 * B..8 * B][..]), 2, vec![0, 7 * B, 8 * B]
    )]
    fn cuts(
        #[case] rows: Range<u64>,
        #[case] boundaries: &[u64],
        #[case] surviving: Option<&[Range<u64>]>,
        #[case] min_parts: usize,
        #[case] expected: Vec<u64>,
    ) {
        assert_eq!(
            split_points(rows, boundaries, surviving, min_parts),
            expected
        );
    }

    #[rstest]
    #[case::empty(0..0, &[], None, vec![])]
    #[case::one_unit_per_chunk(0..3 * U, &[U, 2 * U], None, vec![0..U, U..2 * U, 2 * U..3 * U])]
    #[case::slivers_join_the_unit_before(
        0..3 * U, &[100, U, U + B, 2 * U], None, vec![0..U, U..2 * U, 2 * U..3 * U]
    )]
    #[case::a_short_tail_joins_the_last_unit(
        0..2 * U + 100, &[U, 2 * U], None, vec![0..U, U..2 * U + 100]
    )]
    #[case::narrow_chunks_join_into_one_unit(0..U, &[B, 2 * B, 3 * B], None, vec![0..U])]
    #[case::wide_chunks_stay_whole(0..5 * U, &[], None, vec![0..5 * U])]
    #[allow(clippy::single_range_in_vec_init, reason = "one surviving range")]
    #[case::pruned_units_are_left_out(
        0..3 * U, &[U, 2 * U], Some(&[2 * U + 5..2 * U + 6][..]), vec![2 * U..3 * U]
    )]
    fn unit_cuts(
        #[case] rows: Range<u64>,
        #[case] boundaries: &[u64],
        #[case] surviving: Option<&[Range<u64>]>,
        #[case] expected: Vec<Range<u64>>,
    ) {
        assert_eq!(units(rows, boundaries, surviving), expected);
    }

    #[rstest]
    #[case::enough_units_stay(vec![0..B, B..2 * B], None, 2, vec![0..B, B..2 * B])]
    #[case::few_units_are_cut_on_the_block_grid(
        vec![0..4 * B], None, 4, vec![0..B, B..2 * B, 2 * B..3 * B, 3 * B..4 * B]
    )]
    #[case::no_more_units_than_blocks(vec![0..B, B..2 * B], None, 8, vec![0..B, B..2 * B])]
    #[allow(clippy::single_range_in_vec_init, reason = "one surviving range")]
    #[case::cuts_follow_the_surviving_rows(
        vec![0..2 * B, 4 * B..8 * B], Some(&[6 * B..8 * B][..]), 3,
        vec![0..7 * B, 7 * B..8 * B]
    )]
    fn units_for_a_host(
        #[case] units: Vec<Range<u64>>,
        #[case] surviving: Option<&[Range<u64>]>,
        #[case] min_units: usize,
        #[case] expected: Vec<Range<u64>>,
    ) {
        assert_eq!(at_least_units(units, surviving, min_units), expected);
    }

    /// Without pruning, the units cover the rows in order, each non-empty and ending at a chunk
    /// boundary or the end of the rows.
    #[rstest]
    fn units_cover_the_rows(
        #[values(0..1, 0..B, 7..18 * B + 3, 0..1_000_000, 0..5_000_003)] rows: Range<u64>,
        #[values(1, 997, 3 * B + 5, 300_007)] chunk: u64,
    ) {
        let boundaries: Vec<u64> = (rows.start..rows.end)
            .step_by(usize::try_from(chunk).unwrap_or(1))
            .collect();
        let units = units(rows.clone(), &boundaries, None);
        assert_eq!(units.first().map(|unit| unit.start), Some(rows.start));
        assert_eq!(units.last().map(|unit| unit.end), Some(rows.end));
        assert!(units.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert!(units.iter().all(|unit| !unit.is_empty()
            && (unit.end == rows.end || boundaries.binary_search(&unit.end).is_ok())));
    }

    /// Every part of every scan is non-empty, the parts cover the rows in order, and they number
    /// at least the floor where the rows have the blocks for it.
    #[rstest]
    fn parts_cover_the_rows(
        #[values(0..1, 0..B, 7..18 * B + 3, 0..1_000_000, 0..5_000_000)] rows: Range<u64>,
        #[values(1, 3, 18, 64)] min_parts: usize,
    ) {
        let boundaries: Vec<u64> = (0..rows.end).step_by(15_841).collect();
        let points = split_points(rows.clone(), &boundaries, None, min_parts);
        assert_eq!(points.first(), Some(&rows.start));
        assert_eq!(points.last(), Some(&rows.end));
        assert!(points.windows(2).all(|pair| pair[0] < pair[1]));
        let blocks = usize::try_from((rows.end - rows.start).div_ceil(B)).unwrap_or(usize::MAX);
        assert!(points.len() > min_parts.min(blocks));
        let parts = points.windows(2).map(|pair| pair[1] - pair[0]);
        assert!(parts.clone().all(|rows| rows <= M + 15_841));
    }

    /// Where few rows survive, the parts hold equal surviving rows rather than equal rows.
    #[test]
    fn parts_share_the_surviving_rows() {
        let surviving = [10 * B..11 * B, 40 * B..48 * B, 90 * B..91 * B];
        let points = split_points(0..100 * B, &[50 * B], Some(&surviving), 5);
        let weights: Vec<u64> = points
            .windows(2)
            .map(|pair| surviving_rows(&surviving, pair[0]..pair[1]))
            .collect();
        assert_eq!(weights.len(), 5);
        let (least, most) = (weights.iter().min(), weights.iter().max());
        assert!(
            most.zip(least)
                .is_some_and(|(most, least)| most - least <= 2 * B),
            "{weights:?}"
        );
    }

    /// Chunks that already give the floor its parts are joined into exactly that many, not cut.
    #[test]
    fn chunks_that_meet_the_floor_are_not_cut() {
        let boundaries: Vec<u64> = (1..50)
            .map(|chunk| chunk * 3 * B - (chunk % 2) * B)
            .collect();
        let points = split_points(0..150 * B, &boundaries, None, 18);
        assert_eq!(points.len(), 19);
        assert!(points[1..18].iter().all(|point| boundaries.contains(point)));
    }

    /// Only the heaviest chunk is cut, into only as many pieces as the floor is short of.
    #[test]
    fn only_the_heaviest_chunk_is_cut() {
        let points = split_points(0..7 * B, &[5 * B, 6 * B], None, 4);
        assert_eq!(points, vec![0, 3 * B, 5 * B, 6 * B, 7 * B]);
    }
}
