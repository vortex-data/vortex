// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Building a [`ListElementIndex`] while a list column is written.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::layouts::list::ListElementIndex;

/// Builds a [`ListElementIndex`] from the offsets of a list column, one chunk at a time.
///
/// The index holds the first and last offset, and an entry about every `spacing` uncompressed
/// bytes of elements in between.
///
/// Byte positions are estimates: the bytes of a chunk are taken as spread evenly over its
/// elements. Entries are therefore further apart than `spacing` next to elements that are
/// larger than the rest of their chunk.
#[derive(Clone, Debug)]
pub struct ListElementIndexBuilder {
    /// Uncompressed element bytes between entries. Zero adds no entries.
    spacing: u64,
    /// The list row of each entry chosen so far, starting with list zero.
    list_rows: Vec<u64>,
    /// The element row of each entry, in the order of `list_rows`.
    element_rows: Vec<u64>,
    /// The number of lists appended.
    lists: u64,
    /// The element row the last list appended ends at.
    end: u64,
    /// Uncompressed element bytes appended.
    bytes: u64,
}

impl ListElementIndexBuilder {
    /// A builder that adds an entry about every `spacing` uncompressed bytes of elements.
    /// A spacing of zero gives an index of the first and last offset only.
    pub fn new(spacing: u64) -> Self {
        Self {
            spacing,
            list_rows: Vec::new(),
            element_rows: Vec::new(),
            lists: 0,
            end: 0,
            bytes: 0,
        }
    }

    /// Appends the offsets of the next chunk of lists, as element rows of the whole column.
    ///
    /// The first chunk starts with the offset of list zero. Later chunks leave out their
    /// first offset, which is the last offset of the chunk before. `bytes` is the
    /// uncompressed size of the chunk's elements.
    pub fn append(&mut self, offsets: &[u64], bytes: u64) -> VortexResult<()> {
        let bytes_before = self.bytes;
        let bytes_after = bytes_before
            .checked_add(bytes)
            .ok_or_else(|| vortex_err!("The elements of a list column overflow a u64 of bytes"))?;
        // The offset of list zero is the first entry. Every other offset ends a list.
        let (start, ends) = match (self.list_rows.is_empty(), offsets.split_first()) {
            (true, Some((&first, ends))) => (first, ends),
            _ => (self.end, offsets),
        };
        vortex_ensure!(
            ends.first().is_none_or(|&end| start <= end) && ends.is_sorted(),
            "The offsets of a list column must never decrease"
        );
        if self.list_rows.is_empty() && !offsets.is_empty() {
            self.push(0, start);
        }
        self.bytes = bytes_after;
        let Some(&end) = ends.last() else {
            self.end = start;
            return Ok(());
        };

        if self.spacing > 0 && end > start {
            let chunk = ChunkBytes {
                start,
                elements: end - start,
                bytes_before,
                bytes,
            };
            self.add_entries(ends, &chunk);
        }
        self.lists += ends.len() as u64;
        self.end = end;
        Ok(())
    }

    /// Adds entries at each multiple of the spacing that the bytes of a chunk reach.
    ///
    /// `ends[i]` is where list `self.lists + i` ends and the list after it starts.
    fn add_entries(&mut self, ends: &[u64], chunk: &ChunkBytes) {
        let chunk_end = chunk.byte_position(chunk.start + chunk.elements);
        let mut searched = 0;
        let mut target = self.next_multiple(chunk.bytes_before);
        while let Some(byte) = target.filter(|&byte| byte <= chunk_end) {
            // The first list that starts at or after the target byte.
            let at =
                searched + ends[searched..].partition_point(|&end| chunk.byte_position(end) < byte);
            let list = self.lists + at as u64 + 1;
            let list_start = chunk.byte_position(ends[at]);
            // The list before it holds the target byte. Give it an entry too, so that a read
            // of the lists on either side of a long list leaves the long list out.
            if list_start > byte {
                let previous = if at == 0 { chunk.start } else { ends[at - 1] };
                self.push(list - 1, previous);
            }
            self.push(list, ends[at]);
            searched = at;
            target = self.next_multiple(list_start);
        }
    }

    /// The first multiple of the spacing after `byte`, or `None` if a `u64` cannot hold it.
    fn next_multiple(&self, byte: u64) -> Option<u64> {
        (byte / self.spacing)
            .checked_add(1)?
            .checked_mul(self.spacing)
    }

    /// Adds an entry, unless the last entry is already for `list`.
    fn push(&mut self, list: u64, element: u64) {
        if self.list_rows.last() != Some(&list) {
            self.list_rows.push(list);
            self.element_rows.push(element);
        }
    }

    /// The index of the lists appended.
    pub fn finish(mut self) -> VortexResult<ListElementIndex> {
        // The last entry is for the list count, and is the only entry of a column of no lists.
        self.push(self.lists, self.end);
        ListElementIndex::try_new(self.list_rows, self.element_rows)
    }
}

/// Where the elements of one chunk lie among the uncompressed bytes of the whole column.
struct ChunkBytes {
    /// The element row the chunk starts at.
    start: u64,
    /// The number of elements in the chunk. Never zero.
    elements: u64,
    /// The bytes of the elements before the chunk.
    bytes_before: u64,
    /// The bytes of the chunk's elements.
    bytes: u64,
}

impl ChunkBytes {
    /// The estimated bytes of the elements before element row `offset`, which lies in the chunk.
    fn byte_position(&self, offset: u64) -> u64 {
        let within =
            u128::from(offset - self.start) * u128::from(self.bytes) / u128::from(self.elements);
        let within = u64::try_from(within).vortex_expect("at most the bytes of the chunk");
        self.bytes_before + within
    }
}

#[cfg(test)]
mod tests {
    use hegel::Generator;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_error::VortexResult;

    use super::ListElementIndexBuilder;

    /// However the lists are sized and cut into chunks, and however many bytes an element of a
    /// chunk holds, every entry names a list and the offset it starts at, the first and the
    /// last entry are for the first and the last offset, and the elements the index gives for
    /// any run of lists hold the run's elements and lie within the spacings of bytes that hold
    /// them: but for the spacing that starts where the run ends, which is read when an empty
    /// list starts there before the run's end.
    #[vortex_hegel::test(test_cases = 200)]
    fn entries_bound_the_elements_of_any_lists(tc: TestCase) {
        let short = gs::integers::<u64>().max_value(6);
        let long = gs::integers::<u64>().min_value(20).max_value(200);
        let lengths = tc.draw(gs::vecs(gs::one_of(vec![short.boxed(), long.boxed()])).max_size(64));
        let base = tc.draw(gs::integers::<u64>().max_value(40));
        let spacing = tc.draw(gs::integers::<u64>().min_value(1).max_value(256));
        let mut offsets = vec![base];
        for length in &lengths {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        let end = offsets[lengths.len()];
        let element = |offset: u64| usize::try_from(offset - base).unwrap();

        // The builder sees the offsets a chunk at a time: the first chunk whole, and every later
        // one without its first offset. An element of a chunk is zero to four bytes.
        let mut builder = ListElementIndexBuilder::new(spacing);
        // The bytes before each element from `base` on, and after the last.
        let mut starts = vec![0u64];
        let mut list = 0;
        while list < lengths.len() || list == 0 {
            let chunk = tc.draw(
                gs::integers::<usize>()
                    .min_value(usize::from(list < lengths.len()))
                    .max_value(lengths.len() - list),
            );
            let width = tc.draw(gs::integers::<u64>().max_value(4));
            let elements = offsets[list + chunk] - offsets[list];
            for _ in 0..elements {
                starts.push(starts[starts.len() - 1] + width);
            }
            let appended = if list == 0 {
                &offsets[..=chunk]
            } else {
                &offsets[list + 1..=list + chunk]
            };
            builder.append(appended, elements * width).unwrap();
            list += chunk;
            if lengths.is_empty() {
                break;
            }
        }
        let position = |offset: u64| starts[element(offset)];
        let index = builder.finish().unwrap();
        assert_eq!(index.list_rows().first(), Some(&0));
        assert_eq!(index.list_rows().last(), Some(&(lengths.len() as u64)));
        assert_eq!(index.element_rows().first(), Some(&base));
        assert_eq!(index.element_rows().last(), Some(&end));

        for (&list, &element) in index.list_rows().iter().zip(index.element_rows()) {
            assert_eq!(
                element,
                offsets[usize::try_from(list).unwrap()],
                "{index:?}"
            );
        }
        for start in 0..lengths.len() {
            for end in start + 1..=lengths.len() {
                let range = index.element_range(start as u64..end as u64);
                let (first, last) = (offsets[start], offsets[end]);
                assert!(
                    range.start <= first
                        && position(range.start) >= position(first) / spacing * spacing,
                    "{start}..{end} @ {spacing}: {range:?} {index:?}"
                );
                assert!(
                    last <= range.end
                        && position(range.end) <= (position(last) / spacing + 1) * spacing,
                    "{start}..{end} @ {spacing}: {range:?} {index:?}"
                );
            }
        }
    }

    /// Lists of one length whose elements are a byte each: the index gives a run of lists the
    /// whole spacings of elements that hold its own.
    #[test]
    fn entries_of_even_lists_are_a_spacing_apart() -> VortexResult<()> {
        let (length, spacing, lists) = (3u64, 16u64, 100u64);
        let offsets: Vec<u64> = (0..=lists).map(|list| list * length).collect();
        let mut builder = ListElementIndexBuilder::new(spacing);
        builder.append(&offsets[..=40], 40 * length)?;
        builder.append(&offsets[41..], 60 * length)?;
        let index = builder.finish()?;
        for start in 0..lists {
            for end in start + 1..=lists {
                let range = index.element_range(start..end);
                let (first, last) = (start * length, end * length);
                assert!(
                    first / spacing * spacing <= range.start && range.start <= first,
                    "{start}..{end}: {range:?}"
                );
                assert!(
                    last <= range.end && range.end <= last.div_ceil(spacing) * spacing,
                    "{start}..{end}: {range:?}"
                );
            }
        }
        Ok(())
    }

    /// With no spacing, and with no lists, the index holds only its first and last entry.
    #[test]
    fn an_index_without_a_spacing_holds_its_first_and_last_entry() -> VortexResult<()> {
        let index = ListElementIndexBuilder::new(1).finish()?;
        assert_eq!(
            (index.list_rows(), index.element_rows()),
            (&[0][..], &[0][..])
        );

        let mut builder = ListElementIndexBuilder::new(0);
        builder.append(&[0, 3, 3, 9], 9)?;
        builder.append(&[12], 3)?;
        let index = builder.finish()?;
        assert_eq!(
            (index.list_rows(), index.element_rows()),
            (&[0, 4][..], &[0, 12][..])
        );
        Ok(())
    }

    #[rstest]
    #[case::offsets_that_decrease(&[5, 4])]
    #[case::a_chunk_that_starts_before_the_last_offset(&[2, 6])]
    fn append_rejects_offsets_that_decrease(#[case] offsets: &[u64]) {
        let mut builder = ListElementIndexBuilder::new(4);
        builder.append(&[0, 3], 3).unwrap();
        assert!(builder.append(offsets, 4).is_err());
    }

    /// No multiple of the spacing lies past the last byte a u64 can count, so the entries end
    /// there.
    #[test]
    fn entries_end_at_the_last_byte_a_u64_counts() -> VortexResult<()> {
        for spacing in [1, 2, u64::MAX] {
            let mut builder = ListElementIndexBuilder::new(spacing);
            builder.append(&[0, 1], u64::MAX)?;
            let index = builder.finish()?;
            assert_eq!(index.list_rows(), &[0, 1], "spacing {spacing}");
            assert_eq!(index.element_rows(), &[0, 1], "spacing {spacing}");
        }
        Ok(())
    }

    #[test]
    fn append_rejects_more_bytes_than_a_u64_counts() -> VortexResult<()> {
        let mut builder = ListElementIndexBuilder::new(2);
        builder.append(&[0, 1], u64::MAX)?;
        assert!(builder.append(&[2], 1).is_err());
        // The chunk that was rejected left no trace.
        let index = builder.finish()?;
        assert_eq!(index.list_rows(), &[0, 1]);
        assert_eq!(index.element_rows(), &[0, 1]);
        Ok(())
    }
}
