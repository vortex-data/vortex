// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The rule that grows one read over its neighbours.

use std::ops::Range;

use vortex_buffer::Alignment;

use crate::CoalesceConfig;

/// The read to issue for `seed`: grown over `wanted` (sorted by offset) within `distance`, start
/// aligned down, no larger than `max_size`. Returns the range, its alignment and the members
/// taken, the seed among them, in offset order.
///
/// Each pass looks at the requests whose start lies within `distance` of the current range, and
/// takes each one that lies within `distance` of it unless the grown read, its start aligned down
/// to the largest alignment taken so far, would exceed `max_size`. A request too large to take is
/// skipped and may still be taken by a later read. Passes repeat until one takes nothing.
pub fn coalesce(
    seed: usize,
    wanted: &[(Range<u64>, Alignment)],
    config: &CoalesceConfig,
) -> (Range<u64>, Alignment, Vec<usize>) {
    let mut members = Vec::new();
    let (range, alignment) = coalesce_into(seed, wanted, config, &mut Vec::new(), &mut members);
    (range, alignment, members)
}

/// [`coalesce`], reusing `taken` as scratch and writing the members to `members`.
pub(crate) fn coalesce_into(
    seed: usize,
    wanted: &[(Range<u64>, Alignment)],
    config: &CoalesceConfig,
    taken: &mut Vec<bool>,
    members: &mut Vec<usize>,
) -> (Range<u64>, Alignment) {
    taken.clear();
    taken.resize(wanted.len(), false);
    taken[seed] = true;
    members.clear();
    members.push(seed);
    let mut start = wanted[seed].0.start;
    let mut end = wanted[seed].0.end;
    let mut alignment = wanted[seed].1;

    let mut grew = true;
    while grew {
        grew = false;
        let scan_start = start.saturating_sub(config.distance);
        let scan_end = end.saturating_add(config.distance);
        let first = wanted.partition_point(|(range, _)| range.start < scan_start);
        for (index, (range, member_alignment)) in wanted.iter().enumerate().skip(first) {
            if range.start > scan_end {
                break;
            }
            if taken[index] {
                continue;
            }
            let near = (range.start <= end.saturating_add(config.distance) && range.end >= start)
                || (range.end.saturating_add(config.distance) >= start && range.start <= end);
            if !near {
                continue;
            }
            let grown_start = start.min(range.start);
            let grown_end = end.max(range.end);
            let grown_alignment = alignment.max(*member_alignment);
            if grown_end - align_down(grown_start, grown_alignment) > config.max_size {
                continue;
            }
            start = grown_start;
            end = grown_end;
            alignment = grown_alignment;
            taken[index] = true;
            members.push(index);
            grew = true;
        }
    }

    members.sort_unstable_by_key(|&index| wanted[index].0.start);
    (align_down(start, alignment)..end, alignment)
}

fn align_down(offset: u64, alignment: Alignment) -> u64 {
    offset - offset % alignment.as_usize() as u64
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use vortex_buffer::Alignment;

    use super::coalesce;
    use crate::CoalesceConfig;

    fn wanted(ranges: &[Range<u64>]) -> Vec<(Range<u64>, Alignment)> {
        ranges
            .iter()
            .map(|range| (range.clone(), Alignment::none()))
            .collect()
    }

    #[test]
    fn grows_both_ways_within_distance() {
        let wanted = wanted(&[8..10, 12..20, 22..30, 100..110]);
        let (range, _, members) = coalesce(1, &wanted, &CoalesceConfig::new(5, 1 << 20));
        assert_eq!(range, 8..30);
        assert_eq!(members, vec![0, 1, 2]);
    }

    #[test]
    fn skips_a_neighbour_past_max_size_and_keeps_looking() {
        // 10..90 would grow the read past 64 bytes, and 12..20 still joins it.
        let wanted = wanted(&[0..10, 10..90, 12..20]);
        let (range, _, members) = coalesce(0, &wanted, &CoalesceConfig::new(2, 64));
        assert_eq!(range, 0..20);
        assert_eq!(members, vec![0, 2]);
    }

    #[test]
    fn aligns_the_start_down() {
        let wanted = vec![(6..11, Alignment::new(2)), (12..13, Alignment::new(4))];
        let (range, alignment, members) = coalesce(0, &wanted, &CoalesceConfig::new(1, 64));
        assert_eq!(range, 4..13);
        assert_eq!(alignment, Alignment::new(4));
        assert_eq!(members, vec![0, 1]);
    }
}
