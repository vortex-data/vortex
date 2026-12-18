// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A sparse mapping from the rows of a list column to the rows of its elements.

mod builder;

use std::ops::Range;
use std::sync::Arc;

pub use builder::ListElementIndexBuilder;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

/// A sparse mapping from the row domain of a list column to the row domain of its elements.
///
/// Entry `(list, element)` says that the lists before row `list` hold only element rows before
/// `element`, and the lists from row `list` on hold only element rows from `element` on. The
/// offset a list starts at is such an entry, because offsets never decrease. A run of lists
/// therefore maps to the element rows between the entries around it without reading any
/// offsets, so its elements can be read in the same round as its offsets. The lists of a
/// nested list are the elements of the list around it, so the same holds at every depth.
///
/// The first entry is for list row zero and the last is for the list count, the row after the
/// last list, so every run of lists lies between two entries. A column of no lists has the one
/// entry that is both. Which lists lie between the first and the last entry is for the writer
/// to choose: [`ListElementIndexBuilder`] spaces them by the chunks the elements are cut into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListElementIndex {
    list_rows: Arc<[u64]>,
    element_rows: Arc<[u64]>,
}

impl ListElementIndex {
    /// An index whose entry `i` maps list row `list_rows[i]` to element row `element_rows[i]`.
    ///
    /// The list rows must start at zero and strictly increase, and their element rows must
    /// never decrease.
    pub fn try_new(
        list_rows: impl Into<Arc<[u64]>>,
        element_rows: impl Into<Arc<[u64]>>,
    ) -> VortexResult<Self> {
        let list_rows = list_rows.into();
        let element_rows = element_rows.into();
        vortex_ensure_eq!(
            list_rows.len(),
            element_rows.len(),
            "A list element index needs one element row per list row"
        );
        vortex_ensure!(
            list_rows.first() == Some(&0),
            "A list element index must start at list row zero"
        );
        vortex_ensure!(
            list_rows.windows(2).all(|pair| pair[0] < pair[1]),
            "The list rows of a list element index must strictly increase"
        );
        vortex_ensure!(
            element_rows.is_sorted(),
            "The element rows of a list element index must never decrease"
        );
        Ok(Self {
            list_rows,
            element_rows,
        })
    }

    /// The index with no entry between its first and its last: it says only that `list_count`
    /// lists lie among `element_count` elements. It is the index of a column of no lists, and
    /// of one whose elements are too few for a writer to give it another entry.
    pub fn trivial(list_count: u64, element_count: u64) -> Self {
        let (list_rows, element_rows): (Vec<u64>, Vec<u64>) = match list_count {
            0 => (vec![0], vec![0]),
            _ => (vec![0, list_count], vec![0, element_count]),
        };
        Self {
            list_rows: list_rows.into(),
            element_rows: element_rows.into(),
        }
    }

    /// The index as a list layout's metadata stores it.
    pub(crate) fn encode(&self) -> ListElementIndexMetadata {
        ListElementIndexMetadata {
            list_rows: deltas(&self.list_rows),
            element_rows: deltas(&self.element_rows),
        }
    }

    /// The index that [`Self::encode`] stored as `metadata`.
    pub(crate) fn decode(metadata: &ListElementIndexMetadata) -> VortexResult<Self> {
        Self::try_new(
            running_sums(&metadata.list_rows)?,
            running_sums(&metadata.element_rows)?,
        )
    }

    /// The list row of every entry, in order.
    pub fn list_rows(&self) -> &[u64] {
        &self.list_rows
    }

    /// The element row of every entry, in the order of [`Self::list_rows`].
    pub fn element_rows(&self) -> &[u64] {
        &self.element_rows
    }

    /// Element rows holding every element of `lists`: from the last entry at or before the
    /// first list to the first entry at or after the end.
    pub fn element_range(&self, lists: Range<u64>) -> Range<u64> {
        if lists.start >= lists.end {
            return 0..0;
        }
        let last = self.list_rows.len() - 1;
        // The first entry is at list row zero, so one entry at least is at or before the lists.
        let before = self.list_rows.partition_point(|&list| list <= lists.start) - 1;
        let after = self.list_rows.partition_point(|&list| list < lists.end);
        let start = self.element_rows[before.min(last)];
        start..self.element_rows[after.min(last)].max(start)
    }

    /// The first list row at or after `list` that has an entry.
    pub fn next_entry(&self, list: u64) -> Option<u64> {
        let at = self.list_rows.partition_point(|&row| row < list);
        self.list_rows.get(at).copied()
    }
}

/// A [`ListElementIndex`] as a list layout's metadata stores it.
///
/// Every row is stored as its distance from the row of the entry before, the first from row
/// zero. The distances are small numbers, which take few bytes as varints.
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct ListElementIndexMetadata {
    /// The list row of every entry. Never empty: the first entry is for list row zero and the
    /// last is for the list count.
    #[prost(uint64, repeated, tag = "1")]
    list_rows: Vec<u64>,
    /// The element row of every entry, in the order of `list_rows`.
    #[prost(uint64, repeated, tag = "2")]
    element_rows: Vec<u64>,
}

/// Each of `values`, which never decrease, as its distance from the one before.
fn deltas(values: &[u64]) -> Vec<u64> {
    let mut last = 0;
    values
        .iter()
        .map(|&value| {
            let delta = value - last;
            last = value;
            delta
        })
        .collect()
}

/// The values whose distances from one another are `deltas`.
fn running_sums(deltas: &[u64]) -> VortexResult<Vec<u64>> {
    let mut sum = 0u64;
    deltas
        .iter()
        .map(|&delta| {
            sum = sum
                .checked_add(delta)
                .ok_or_else(|| vortex_err!("List element index overflows"))?;
            Ok(sum)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_error::VortexResult;

    use super::ListElementIndex;
    use super::ListElementIndexMetadata;

    /// Lists of these lengths, with empty lists at the ends and in runs.
    const LENGTHS: [u64; 16] = [0, 0, 5, 1, 0, 40, 3, 0, 0, 7, 1, 1, 0, 64, 2, 0];

    /// The offsets of the lists, the first of which starts at element row `base`.
    fn offsets(base: u64) -> Vec<u64> {
        let mut offsets = vec![base];
        for length in LENGTHS {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        offsets
    }

    /// The index with an entry at every `stride`th list, and at the first and the last.
    fn index(offsets: &[u64], stride: usize) -> VortexResult<(Vec<u64>, ListElementIndex)> {
        let list_count = LENGTHS.len() as u64;
        let mut list_rows: Vec<u64> = (0..list_count).step_by(stride).collect();
        list_rows.push(list_count);
        let element_rows: Vec<u64> = list_rows
            .iter()
            .map(|&list| offsets[usize::try_from(list).unwrap_or(usize::MAX)])
            .collect();
        let index = ListElementIndex::try_new(list_rows.clone(), element_rows)?;
        Ok((list_rows, index))
    }

    /// Every run of lists maps to element rows holding all of their elements, and to exactly
    /// their elements when the run is cut on entries.
    #[rstest]
    fn element_range_bounds_the_elements_of_any_lists(
        #[values(1, 2, 3, 5, 16, 1_000)] stride: usize,
        #[values(0, 9)] base: u64,
    ) -> VortexResult<()> {
        let offsets = offsets(base);
        let (list_rows, index) = index(&offsets, stride)?;
        let list_count = LENGTHS.len() as u64;
        assert_eq!(
            index.element_range(0..list_count),
            base..offsets[LENGTHS.len()]
        );
        for start in 0..list_count {
            for end in start + 1..=list_count {
                let (first, last) = (
                    offsets[usize::try_from(start)?],
                    offsets[usize::try_from(end)?],
                );
                let range = index.element_range(start..end);
                assert!(
                    range.start <= first && last <= range.end,
                    "{start}..{end} @ {stride}: {range:?}"
                );
                if list_rows.contains(&start) {
                    assert_eq!(range.start, first, "{start}..{end} @ {stride}");
                }
                if list_rows.contains(&end) {
                    assert_eq!(range.end, last, "{start}..{end} @ {stride}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn next_entry_is_the_first_at_or_after_a_list() -> VortexResult<()> {
        let index = ListElementIndex::try_new(vec![0, 4, 9], vec![0, 10, 30])?;
        assert_eq!(index.next_entry(0), Some(0));
        assert_eq!(index.next_entry(1), Some(4));
        assert_eq!(index.next_entry(4), Some(4));
        assert_eq!(index.next_entry(5), Some(9));
        assert_eq!(index.next_entry(10), None);
        Ok(())
    }

    #[test]
    fn an_index_of_no_lists_has_one_entry() -> VortexResult<()> {
        let index = ListElementIndex::try_new(vec![0], vec![7])?;
        assert_eq!(index.element_range(0..0), 0..0);
        assert_eq!(ListElementIndex::trivial(0, 5).list_rows(), &[0]);
        Ok(())
    }

    #[test]
    fn a_trivial_index_maps_any_lists_to_every_element() {
        let index = ListElementIndex::trivial(8, 100);
        assert_eq!(index.element_range(3..4), 0..100);
        assert_eq!(index.element_range(0..8), 0..100);
    }

    #[test]
    fn an_encoded_index_decodes_to_itself() -> VortexResult<()> {
        let index = ListElementIndex::try_new(vec![0, 3, 4, 900], vec![7, 7, 2_000, 1 << 40])?;
        let metadata = index.encode();
        assert_eq!(metadata.list_rows, [0, 3, 1, 896]);
        assert_eq!(metadata.element_rows, [7, 0, 1_993, (1 << 40) - 2_000]);
        assert_eq!(ListElementIndex::decode(&metadata)?, index);
        Ok(())
    }

    #[rstest]
    #[case::missing(vec![], vec![], "start at list row zero")]
    #[case::unpaired(vec![0, 3], vec![0], "one element row per list row")]
    #[case::repeated_list(vec![0, 0], vec![0, 1], "strictly increase")]
    #[case::overflow(vec![0, 1], vec![u64::MAX, 1], "overflows")]
    fn decode_rejects_an_inconsistent_index(
        #[case] list_rows: Vec<u64>,
        #[case] element_rows: Vec<u64>,
        #[case] message: &str,
    ) {
        let metadata = ListElementIndexMetadata {
            list_rows,
            element_rows,
        };
        let error = ListElementIndex::decode(&metadata).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    #[case::empty(vec![], vec![], "start at list row zero")]
    #[case::unpaired(vec![0, 1], vec![0], "one element row per list row")]
    #[case::not_from_zero(vec![1, 2], vec![0, 0], "start at list row zero")]
    #[case::repeated_list(vec![0, 1, 1], vec![0, 0, 0], "strictly increase")]
    #[case::decreasing_elements(vec![0, 1], vec![2, 1], "never decrease")]
    fn try_new_rejects_an_inconsistent_index(
        #[case] list_rows: Vec<u64>,
        #[case] element_rows: Vec<u64>,
        #[case] message: &str,
    ) {
        let err = ListElementIndex::try_new(list_rows, element_rows)
            .expect_err("an inconsistent index must be rejected");
        assert!(err.to_string().contains(message), "{err}");
    }
}
