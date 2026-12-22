// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Choosing the entries of a [`ListElementIndex`] as a list column is written.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

use crate::layouts::list::ListElementIndex;

/// Builds the [`ListElementIndex`] of a list column from its offsets, a chunk at a time.
///
/// The index always holds the first and the last offset. Between them it gets an entry about
/// every `spacing` uncompressed bytes of the elements: each time the bytes written pass a
/// multiple of the spacing, two lists get an entry, the first to start at or after that point
/// and the list before it when it holds the point.
///
/// The builder is told the bytes of a chunk's elements as one number and takes them as spread
/// evenly over the chunk's elements. Where they are, the elements the index gives for a run of
/// lists start less than one spacing of bytes before the run's elements and end at most one
/// after, however long any one list is. Where the elements of a chunk differ in size, the
/// entries within it are further apart or closer together than the spacing, by no more than
/// the bytes of that chunk.
#[derive(Clone, Debug)]
pub struct ListElementIndexBuilder {
    /// The uncompressed bytes of elements between entries. Zero adds no entries.
    spacing: u64,
    list_rows: Vec<u64>,
    element_rows: Vec<u64>,
    /// The offsets appended: one more than the lists, once there are any.
    offsets: u64,
    /// The first offset appended: where list zero starts.
    first: u64,
    /// The last offset appended: where the last list ends.
    last: u64,
    /// The uncompressed bytes of the elements appended.
    bytes: u64,
}

impl ListElementIndexBuilder {
    /// A builder that adds an entry about every `spacing` uncompressed bytes of the elements.
    /// With a spacing of zero the index holds only its first and last entry.
    pub fn new(spacing: u64) -> Self {
        Self {
            spacing,
            list_rows: Vec::new(),
            element_rows: Vec::new(),
            offsets: 0,
            first: 0,
            last: 0,
            bytes: 0,
        }
    }

    /// Appends the offsets of the next chunk of lists, as rows of the whole column's elements.
    ///
    /// The first offset ever appended is where list zero starts. Every later chunk carries on
    /// from the last offset appended and does not repeat it, so it has one offset for each of
    /// its lists. `bytes` is the uncompressed size of the chunk's elements, which are the
    /// elements from the offset before the chunk's lists to the chunk's last offset.
    pub fn append(&mut self, offsets: &[u64], bytes: u64) -> VortexResult<()> {
        let byte_base = self.bytes;
        let Some(total) = byte_base.checked_add(bytes) else {
            vortex_bail!("The elements of a list column hold more bytes than a u64 can count");
        };
        let Some(&last) = offsets.last() else {
            self.bytes = total;
            return Ok(());
        };
        // The list row of the first of the offsets, and the offset of the list before it.
        let first_list = self.offsets;
        let before = if first_list == 0 {
            offsets[0]
        } else {
            self.last
        };
        vortex_ensure!(
            before <= offsets[0] && offsets.is_sorted(),
            "The offsets of a list column must never decrease"
        );
        self.bytes = total;
        if first_list == 0 {
            self.first = offsets[0];
        }
        self.offsets += offsets.len() as u64;
        self.last = last;

        let elements = last - before;
        if self.spacing == 0 || elements == 0 {
            return Ok(());
        }
        // The bytes of elements written before the one an offset stands at.
        let position = |offset: u64| {
            let within = u128::from(offset - before) * u128::from(bytes) / u128::from(elements);
            byte_base + u64::try_from(within).vortex_expect("no more than the chunk's bytes")
        };
        let last = position(last);
        let mut from = 0;
        // The first multiple of the spacing past a byte position, if a u64 holds it.
        let spacing = self.spacing;
        let next_point = |position: u64| (position / spacing).checked_add(1)?.checked_mul(spacing);
        let mut next = next_point(position(before));
        while let Some(point) = next.filter(|&point| point <= last) {
            // The first list to start at or after the point.
            let at = from + offsets[from..].partition_point(|&offset| position(offset) < point);
            let (list, offset) = (first_list + at as u64, offsets[at]);
            let start = position(offset);
            if start > point && list > 0 {
                let previous = if at == 0 { before } else { offsets[at - 1] };
                self.push(list - 1, previous);
            }
            self.push(list, offset);
            from = at;
            next = next_point(start);
        }
        Ok(())
    }

    /// The index of the lists appended: the entries between an entry for the first offset and
    /// one for the last.
    pub fn finish(self) -> VortexResult<ListElementIndex> {
        let list_count = self.offsets.saturating_sub(1);
        let mut list_rows = vec![0];
        let mut element_rows = vec![self.first];
        for (list, element) in self.list_rows.into_iter().zip(self.element_rows) {
            if 0 < list && list < list_count {
                list_rows.push(list);
                element_rows.push(element);
            }
        }
        if list_count > 0 {
            list_rows.push(list_count);
            element_rows.push(self.last);
        }
        ListElementIndex::try_new(list_rows, element_rows)
    }

    fn push(&mut self, list: u64, element: u64) {
        if self.list_rows.last() != Some(&list) {
            self.list_rows.push(list);
            self.element_rows.push(element);
        }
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
