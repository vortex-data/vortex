// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A sparse index from the lists of a list column to the element rows that hold them.

use std::ops::Range;
use std::sync::Arc;

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_mask::AllOr;
use vortex_mask::Mask;

/// A sparse index from the lists of a list column to the element rows that hold them.
///
/// It is a set of anchors. Anchor `(list, element)` says that list `list` starts at element row
/// `element`, which is the offset of that list. Offsets never decrease, so the lists before an
/// anchor hold only element rows before it, and the lists from it on hold only element rows from
/// it on. A selection of lists therefore maps to the element rows between the anchors around it
/// without reading the offsets.
///
/// That makes the elements a selection reads known when its plan is compiled, like the segments
/// of any flat column, so they are read in the same round as the offsets. The lists of a nested
/// list are the elements of the list around it, so the same holds at every depth.
///
/// The index is plain plan data and says nothing about which lists a writer anchors or how it
/// stores them. A storage format rebuilds it with [`ElementIndex::try_new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementIndex {
    lists: Arc<[u64]>,
    elements: Arc<[u64]>,
    list_rows: u64,
    element_rows: u64,
    /// The fewest element rows read on either side of an estimate.
    pad: u64,
    /// The values up to which every element row the lists can hold is read.
    small_read: u64,
}

/// The fewest element rows read on either side of the rows a run of lists is estimated to hold.
const LIKELY_PAD: u64 = 2048;

/// The values up to which every element row the lists can hold is read, and not only the rows
/// they probably hold. A read this small costs an object store a request and no more, which is
/// what a wrong estimate costs.
const SMALL_READ: u64 = 1 << 18;

impl ElementIndex {
    /// An index of `list_rows` lists holding `element_rows` elements, anchoring each of `lists`
    /// at the same position of `elements`.
    ///
    /// The anchored lists must strictly increase and be at most `list_rows`. Their element rows
    /// must never decrease and be at most `element_rows`.
    pub fn try_new(
        lists: impl Into<Arc<[u64]>>,
        elements: impl Into<Arc<[u64]>>,
        list_rows: u64,
        element_rows: u64,
    ) -> VortexResult<Self> {
        let lists = lists.into();
        let elements = elements.into();
        vortex_ensure_eq!(
            lists.len(),
            elements.len(),
            "A list element index needs one element row per anchored list"
        );
        vortex_ensure!(
            lists.windows(2).all(|pair| pair[0] < pair[1]),
            "The lists of a list element index must strictly increase"
        );
        vortex_ensure!(
            elements.is_sorted(),
            "The element rows of a list element index must never decrease"
        );
        if let (Some(&list), Some(&element)) = (lists.last(), elements.last()) {
            vortex_ensure!(
                list <= list_rows,
                "List element index anchors list {list} of {list_rows}"
            );
            vortex_ensure!(
                element <= element_rows,
                "List element index anchors element row {element} of {element_rows}"
            );
        }
        Ok(Self {
            lists,
            elements,
            list_rows,
            element_rows,
            pad: LIKELY_PAD,
            small_read: SMALL_READ,
        })
    }

    /// The index reading at least `pad` element rows on either side of an estimate.
    #[cfg(test)]
    pub(crate) fn with_pad(mut self, pad: u64) -> Self {
        self.pad = pad;
        self
    }

    /// The index reading every element row the lists can hold when that is at most
    /// `small_read` values.
    pub(crate) fn with_small_read(mut self, small_read: u64) -> Self {
        self.small_read = small_read;
        self
    }

    /// The anchored lists, in order.
    pub fn lists(&self) -> &[u64] {
        &self.lists
    }

    /// The element row each anchored list starts at.
    pub fn elements(&self) -> &[u64] {
        &self.elements
    }

    /// The index with only every `stride`-th anchor, for measuring coarser indexes.
    pub fn thinned(&self, stride: usize) -> Self {
        let stride = stride.max(1);
        Self {
            lists: self.lists.iter().copied().step_by(stride).collect(),
            elements: self.elements.iter().copied().step_by(stride).collect(),
            list_rows: self.list_rows,
            element_rows: self.element_rows,
            pad: self.pad,
            small_read: self.small_read,
        }
    }

    /// Element rows holding every element of `lists`: from the last anchor at or before the
    /// first list to the first anchor at or after the end.
    pub fn element_range(&self, lists: Range<u64>) -> Range<u64> {
        self.bounds(&lists).0
    }

    /// [`Self::element_range`], and the list up to which later lists hold no element row past
    /// the range.
    fn bounds(&self, lists: &Range<u64>) -> (Range<u64>, u64) {
        if lists.start >= lists.end {
            return (0..0, 0);
        }
        // Anchors at or before the first list.
        let before = self.lists.partition_point(|&list| list <= lists.start);
        let start = before
            .checked_sub(1)
            .map_or(0, |anchor| self.elements[anchor]);
        // The first anchor at or after the end.
        let after = self.lists.partition_point(|&list| list < lists.end);
        let end = self
            .elements
            .get(after)
            .copied()
            .unwrap_or(self.element_rows);
        let covered = self.lists.get(after).copied().unwrap_or(u64::MAX);
        (start..end.max(start), covered)
    }

    /// The element row list `list` is estimated to start at, taking the lists between two
    /// anchors to be equally long.
    fn position(&self, list: u64) -> f64 {
        let after = self.lists.partition_point(|&anchored| anchored <= list);
        let (list0, element0) = after
            .checked_sub(1)
            .map_or((0, 0), |anchor| (self.lists[anchor], self.elements[anchor]));
        let (list1, element1) = match self.lists.get(after) {
            Some(&anchored) => (anchored, self.elements[after]),
            None => (self.list_rows, self.element_rows),
        };
        if list1 <= list0 {
            return element0 as f64;
        }
        let share = (list - list0) as f64 / (list1 - list0) as f64;
        element0 as f64 + share * (element1 - element0) as f64
    }

    /// The part of `range`, the element rows that hold every element of `lists`, that they
    /// probably hold: the rows they are estimated to hold and some on either side.
    ///
    /// The anchors around a few lists are far apart next to what the lists hold, and the lists
    /// of a nested list are the elements of the list around it, so reading everything between
    /// the anchors multiplies at each level down. When the estimate is under half the range it
    /// is read instead, and a list that proves it wrong reads the rest a round later.
    fn likely(&self, lists: &Range<u64>, range: &Range<u64>) -> Range<u64> {
        let first = self.position(lists.start).floor() as u64;
        let last = self.position(lists.end).ceil() as u64;
        let pad = (last.saturating_sub(first) / 8).max(self.pad);
        let start = first.saturating_sub(pad).max(range.start);
        let end = last.saturating_add(pad).min(range.end);
        if start < end && (end - start) * 2 <= range.end - range.start {
            start..end
        } else {
            range.clone()
        }
    }

    /// Element rows to read for the lists `mask` selects among the lists `rows`, before their
    /// offsets say which they hold, and which of those rows to read. `None` when the index
    /// shows the lists hold no element. An element row holds `weight` values.
    ///
    /// The mask on the element rows is cut on anchors, so a selection of few lists reads only
    /// the element rows between the anchors around each of them: rows that hold every element
    /// of the lists. When that is a small read, or with `exact`, those are the rows. A heavier
    /// read of one run of lists that is short next to the anchors around it is narrowed to the
    /// rows the run probably holds (see [`Self::likely`]). A selection of several runs is not:
    /// each run is short, so its estimate is as often wrong as the lists are uneven, and
    /// together the runs read most of what lies between the anchors anyway (E18: narrowing
    /// them saves nothing on an object store and costs a round on local disk).
    pub fn element_selection(
        &self,
        rows: &Range<u64>,
        mask: &Mask,
        weight: f64,
        exact: bool,
    ) -> VortexResult<Option<(Range<u64>, Mask)>> {
        let spans = self.spans(rows, mask, false);
        let held: u64 = spans.iter().map(|&(start, end)| end - start).sum();
        let runs = match mask.slices() {
            AllOr::Some(slices) => slices.len(),
            _ => 1,
        };
        if exact || runs > 1 || held as f64 * weight <= self.small_read as f64 {
            return spans_selection(&spans);
        }
        spans_selection(&self.spans(rows, mask, true))
    }

    /// The element rows read for each run of lists `mask` selects among the lists `rows`, in
    /// order and apart: the rows between the anchors around the run, or with `narrow` the rows
    /// it probably holds.
    fn spans(&self, rows: &Range<u64>, mask: &Mask, narrow: bool) -> Vec<(u64, u64)> {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        // The list up to which every list lies in the last span, when it is a whole range.
        let mut covered = 0u64;
        let mut add = |start: usize, end: usize| {
            let lists = rows.start + start as u64..rows.start + end as u64;
            if lists.end <= covered {
                return;
            }
            let (range, upto) = self.bounds(&lists);
            if range.is_empty() {
                return;
            }
            let read = if narrow {
                self.likely(&lists, &range)
            } else {
                range.clone()
            };
            covered = if read == range { upto } else { 0 };
            spans.push((read.start, read.end));
        };
        match mask.slices() {
            AllOr::All => add(0, mask.len()),
            AllOr::None => {}
            AllOr::Some(slices) => {
                for &(start, end) in slices {
                    add(start, end);
                }
            }
        }
        // A padded estimate can start before the span of the run before it.
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            match merged.last_mut() {
                Some(span) if start <= span.1 => span.1 = span.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        merged
    }
}

/// The element rows spanning `spans`, which are in order and apart, and which of them the spans
/// hold. `None` when the spans hold no element.
pub(crate) fn spans_selection(spans: &[(u64, u64)]) -> VortexResult<Option<(Range<u64>, Mask)>> {
    let (Some(&(start, _)), Some(&(_, end))) = (spans.first(), spans.last()) else {
        return Ok(None);
    };
    let len = usize::try_from(end - start)?;
    let mask = if spans.len() == 1 {
        Mask::new_true(len)
    } else {
        Mask::from_slices(
            len,
            spans
                .iter()
                .map(|&(first, last)| {
                    Ok((
                        usize::try_from(first - start)?,
                        usize::try_from(last - start)?,
                    ))
                })
                .collect::<VortexResult<Vec<_>>>()?,
        )
    };
    Ok(Some((start..end, mask)))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_error::VortexResult;
    use vortex_mask::Mask;

    use super::ElementIndex;

    /// Lists of these lengths, with empty lists at the ends and in runs.
    const LENGTHS: [u64; 16] = [0, 0, 5, 1, 0, 40, 3, 0, 0, 7, 1, 1, 0, 64, 2, 0];

    fn offsets() -> Vec<u64> {
        let mut offsets = vec![0u64];
        for length in LENGTHS {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        offsets
    }

    fn index(stride: usize) -> VortexResult<(ElementIndex, Vec<u64>)> {
        let offsets = offsets();
        let list_rows = LENGTHS.len() as u64;
        let anchored: Vec<u64> = (0..=list_rows).step_by(stride).collect();
        let elements: Vec<u64> = anchored
            .iter()
            .map(|&list| offsets[usize::try_from(list).unwrap_or(usize::MAX)])
            .collect();
        let index =
            ElementIndex::try_new(anchored.clone(), elements, list_rows, offsets[LENGTHS.len()])?;
        Ok((index, anchored))
    }

    /// Every run of lists maps to element rows holding all of their elements, and to exactly
    /// their elements when the run is cut on anchors.
    #[rstest]
    fn element_range_bounds_the_elements_of_any_lists(
        #[values(1, 2, 3, 5, 16, 1_000)] stride: usize,
    ) -> VortexResult<()> {
        let offsets = offsets();
        let list_rows = LENGTHS.len() as u64;
        let (index, anchored) = index(stride)?;
        for start in 0..list_rows {
            for end in start + 1..=list_rows {
                let (first, last) = (
                    offsets[usize::try_from(start)?],
                    offsets[usize::try_from(end)?],
                );
                let range = index.element_range(start..end);
                assert!(
                    range.start <= first && last <= range.end,
                    "{start}..{end} @ {stride}: {range:?}"
                );
                if anchored.contains(&start) {
                    assert_eq!(range.start, first, "{start}..{end} @ {stride}");
                }
                if anchored.contains(&end) || end == list_rows {
                    assert_eq!(range.end, last, "{start}..{end} @ {stride}");
                }
            }
        }
        Ok(())
    }

    /// Every selection of lists, over every run of them, maps to element rows that hold all of
    /// the selected lists' elements.
    #[rstest]
    fn element_selection_holds_the_elements_of_any_selection(
        #[values(1, 2, 3, 5, 1_000)] stride: usize,
        #[values(0, 3, 9)] first: usize,
    ) -> VortexResult<()> {
        let offsets = offsets();
        let (index, _) = index(stride)?;
        let len = (LENGTHS.len() - first).min(10);
        for bits in 0u32..1 << len {
            let mask = Mask::from_iter((0..len).map(|list| bits >> list & 1 == 1));
            let rows = first as u64..(first + len) as u64;
            let selection = index.element_selection(&rows, &mask, 1.0, true)?;
            for list in (0..len).filter(|list| bits >> list & 1 == 1) {
                for element in offsets[first + list]..offsets[first + list + 1] {
                    let Some((range, held)) = &selection else {
                        panic!("{bits:b} @ {stride}: no rows for element {element}");
                    };
                    assert!(
                        range.contains(&element)
                            && held.value(usize::try_from(element - range.start)?),
                        "{bits:b} @ {stride}: element {element} is not in {range:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// The rows a selection probably holds are among the rows that can hold it, and are all of
    /// the rows it holds when the lists are equally long.
    #[rstest]
    fn likely_rows_are_within_the_range_and_right_for_equal_lists(
        #[values(1, 3, 7)] length: u64,
        #[values(0, 2)] pad: u64,
        #[values(4, 16, 1_000)] stride: u64,
    ) -> VortexResult<()> {
        let list_rows = 64u64;
        let anchored: Vec<u64> = (0..=list_rows).step_by(stride as usize).collect();
        let elements: Vec<u64> = anchored.iter().map(|list| list * length).collect();
        let index = ElementIndex::try_new(anchored, elements, list_rows, list_rows * length)?
            .with_pad(pad)
            .with_small_read(0);
        for (start, end) in [(0, 1), (5, 6), (30, 34), (63, 64), (0, 64), (10, 50)] {
            let rows = start..end;
            let mask = Mask::new_true(usize::try_from(end - start)?);
            let (range, held) = index
                .element_selection(&rows, &mask, 1.0, true)?
                .expect("lists hold elements");
            let (likely, read) = index
                .element_selection(&rows, &mask, 1.0, false)?
                .expect("lists hold elements");
            assert!(held.all_true() && read.all_true());
            assert!(range.start <= likely.start && likely.end <= range.end);
            assert!(likely.start <= start * length && end * length <= likely.end);
            // A single list between far anchors reads little more than itself.
            if end - start == 1 && stride == 1_000 {
                assert!(likely.end - likely.start <= length + 2 * pad.max(1));
            }
        }
        Ok(())
    }

    /// One run of a heavy selection reads the rows it probably holds. A small selection, and
    /// one of several runs, reads every row that can hold it.
    #[test]
    fn only_a_heavy_read_of_one_run_is_narrowed() -> VortexResult<()> {
        let (list_rows, length) = (64u64, 3u64);
        let index = ElementIndex::try_new(vec![0], vec![0], list_rows, list_rows * length)?
            .with_pad(0);
        let rows = 0..list_rows;
        let one = Mask::from_slices(64, vec![(40, 42)]);
        let two = Mask::from_slices(64, vec![(5, 6), (40, 42)]);
        // The same rows weigh more than a small read when each holds many values.
        let (light, heavy) = (1.0, 1e6);

        for (mask, weight, expected) in [
            (&one, light, 0..list_rows * length),
            (&one, heavy, 120..126),
            (&two, heavy, 0..list_rows * length),
        ] {
            let (range, held) = index
                .element_selection(&rows, mask, weight, false)?
                .expect("lists hold elements");
            assert_eq!(range, expected);
            assert!(held.all_true());
        }
        Ok(())
    }

    #[rstest]
    #[case::unpaired(vec![1], vec![], 2, 2, "one element row per anchored list")]
    #[case::repeated_list(vec![1, 1], vec![0, 0], 2, 2, "strictly increase")]
    #[case::decreasing_elements(vec![0, 1], vec![2, 1], 2, 2, "never decrease")]
    #[case::past_the_lists(vec![0, 3], vec![0, 2], 2, 2, "anchors list 3 of 2")]
    #[case::past_the_elements(vec![0, 2], vec![0, 3], 2, 2, "anchors element row 3 of 2")]
    fn try_new_rejects_an_inconsistent_index(
        #[case] lists: Vec<u64>,
        #[case] elements: Vec<u64>,
        #[case] list_rows: u64,
        #[case] element_rows: u64,
        #[case] message: &str,
    ) {
        let err = ElementIndex::try_new(lists, elements, list_rows, element_rows)
            .expect_err("an inconsistent index must be rejected");
        assert!(err.to_string().contains(message), "{err}");
    }
}
