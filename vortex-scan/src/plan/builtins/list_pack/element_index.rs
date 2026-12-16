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
}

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
        })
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

    /// Element rows to read for the lists `mask` selects among the lists `rows`, before their
    /// offsets say which they hold, and which of those rows to read. `None` when the index
    /// shows the lists hold no element.
    ///
    /// The mask on the element rows is cut on anchors: each run of lists reads the element rows
    /// between the anchors around it, which hold every element of the run.
    pub fn element_selection(
        &self,
        rows: &Range<u64>,
        mask: &Mask,
    ) -> VortexResult<Option<(Range<u64>, Mask)>> {
        spans_selection(&self.spans(rows, mask))
    }

    /// The element rows read for each run of lists `mask` selects among the lists `rows`, in
    /// order and apart: the rows between the anchors around each run.
    fn spans(&self, rows: &Range<u64>, mask: &Mask) -> Vec<(u64, u64)> {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        // The list up to which every list lies in the last span.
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
            covered = upto;
            // Runs are in order, so a span starts at or after the one before it.
            match spans.last_mut() {
                Some(span) if range.start <= span.1 => span.1 = span.1.max(range.end),
                _ => spans.push((range.start, range.end)),
            }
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
        spans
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
            let selection = index.element_selection(&rows, &mask)?;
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
