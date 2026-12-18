// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Choosing the entries of a [`ListElementIndex`] as a list column is written.

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use crate::layouts::list::ListElementIndex;

/// The column beneath a list that the entries of its index are spaced by: of the columns a
/// chunk of the list's elements is written as, the one with the most uncompressed bytes.
///
/// An index entry is for finding chunks, and every column is cut into chunks by its own bytes.
/// The heaviest column is the one cut most often, so entries spaced by its chunks are close
/// enough together for every lighter one.
#[derive(Clone, Debug)]
pub struct HeaviestColumn {
    /// Its uncompressed bytes.
    bytes: u64,
    /// Its rows.
    rows: u64,
    /// The rows of the column before each of the elements, and after the last of them. `None`
    /// when the column has a row for each element.
    starts: Option<Vec<u64>>,
}

impl HeaviestColumn {
    /// A column of `bytes` uncompressed bytes that has one row for each of `rows` elements.
    pub fn new(bytes: u64, rows: u64) -> Self {
        Self {
            bytes,
            rows,
            starts: None,
        }
    }

    /// Its uncompressed bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// This column as the heaviest beneath lists of its elements. `offsets` are the element
    /// each of those lists starts at, and the element the last of them ends at.
    pub fn beneath(self, offsets: &[u64]) -> Self {
        let starts = offsets.iter().map(|&offset| self.start(offset)).collect();
        Self {
            starts: Some(starts),
            ..self
        }
    }

    /// The elements the column is described for.
    fn elements(&self) -> u64 {
        match &self.starts {
            Some(starts) => starts.len().saturating_sub(1) as u64,
            None => self.rows,
        }
    }

    /// The rows of the column before the element `element`.
    fn start(&self, element: u64) -> u64 {
        match &self.starts {
            Some(starts) => {
                starts[usize::try_from(element).vortex_expect("an element of a chunk fits usize")]
            }
            None => element,
        }
    }
}

/// Builds the [`ListElementIndex`] of a list column from its offsets, a chunk at a time.
///
/// The index always holds the first and the last offset. Between them, the rows of the
/// [`HeaviestColumn`] the elements are written as are laid on a grid, and at every grid point
/// two lists get an entry: the first whose rows of that column start at or after it, and the
/// list before that one when it holds the point. So the elements the index gives for a run of
/// lists lie in the grid cells that hold the run's rows of the column: they start less than one
/// cell before them and end at most one cell after.
///
/// A cell is a power of two of rows: the one whose bytes come nearest the builder's spacing,
/// which is the bytes a column is cut into chunks at. A column of values of one width is cut
/// into chunks of that many rows, so its chunks start on grid points and the index names exactly
/// the chunks that hold a run's elements, however many lists lie between the run and the
/// column. Lighter columns are cut into more rows, a multiple of the cell.
#[derive(Clone, Debug)]
pub struct ListElementIndexBuilder {
    /// The bytes of the heaviest column in a grid cell. No grid is laid when zero.
    spacing: u64,
    list_rows: Vec<u64>,
    element_rows: Vec<u64>,
    /// The offsets appended: one more than the lists, once there are any.
    offsets: u64,
    /// The first offset appended: where list zero starts.
    first: u64,
    /// The last offset appended: where the last list ends.
    last: u64,
    /// The rows of the heaviest column appended.
    column_rows: u64,
}

impl ListElementIndexBuilder {
    /// A builder that adds an entry about every `spacing` uncompressed bytes of the heaviest
    /// column. With a spacing of zero the index holds only its first and last entry.
    pub fn new(spacing: u64) -> Self {
        Self {
            spacing,
            list_rows: Vec::new(),
            element_rows: Vec::new(),
            offsets: 0,
            first: 0,
            last: 0,
            column_rows: 0,
        }
    }

    /// Appends the offsets of the next chunk of lists, as rows of the whole column's elements.
    ///
    /// The first offset ever appended is where list zero starts. Every later chunk carries on
    /// from the last offset appended and does not repeat it, so it has one offset for each of
    /// its lists. `column` is the heaviest column of the chunk's elements, which are the
    /// elements from the offset before the chunk's lists to the chunk's last offset.
    pub fn append(&mut self, offsets: &[u64], column: &HeaviestColumn) -> VortexResult<()> {
        let column_base = self.column_rows;
        self.column_rows += column.rows;
        let Some(&last) = offsets.last() else {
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
        vortex_ensure!(
            last - before <= column.elements(),
            "A chunk of {} elements has a column described for {}",
            last - before,
            column.elements()
        );
        if first_list == 0 {
            self.first = offsets[0];
        }
        self.offsets += offsets.len() as u64;
        self.last = last;

        let cell = self.cell(column);
        if cell == 0 {
            return Ok(());
        }
        // The row of the grid's column an offset stands at.
        let position = |offset: u64| column_base + column.start(offset - before);
        let last = position(last);
        let mut from = 0;
        // The first grid point past the list before.
        let mut point = (position(before) / cell + 1).saturating_mul(cell);
        while point <= last {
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
            point = (start / cell + 1).saturating_mul(cell);
        }
        Ok(())
    }

    /// The index of the lists appended: the entries on the grid between an entry for the first
    /// offset and one for the last.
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

    /// The rows of a grid cell for a chunk of `column`. Zero lays no grid.
    fn cell(&self, column: &HeaviestColumn) -> u64 {
        if self.spacing == 0 || column.rows == 0 || column.bytes == 0 {
            return 0;
        }
        let row_bytes = column.bytes as f64 / column.rows as f64;
        let rows = (self.spacing as f64 / row_bytes).max(1.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "saturating cast of a logarithm that is not negative"
        )]
        let exponent = (rows.log2().round() as u32).min(62);
        1 << exponent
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

    use super::HeaviestColumn;
    use super::ListElementIndexBuilder;

    /// However the lists are sized and cut into chunks, and however many rows of the heaviest
    /// column an element holds, every entry names a list and the offset it starts at, the first
    /// and the last entry are for the first and the last offset, and the elements the index
    /// gives for any run of lists hold the run's elements and lie in the grid cells that hold
    /// their rows of the column: but for the cell that starts where the run ends, which is read
    /// when an empty list starts there before the run's end.
    #[vortex_hegel::test(test_cases = 200)]
    fn entries_bound_the_elements_of_any_lists(tc: TestCase) {
        let short = gs::integers::<u64>().max_value(6);
        let long = gs::integers::<u64>().min_value(20).max_value(200);
        let lengths = tc.draw(gs::vecs(gs::one_of(vec![short.boxed(), long.boxed()])).max_size(64));
        let base = tc.draw(gs::integers::<u64>().max_value(40));
        let cell = 1u64 << tc.draw(gs::integers::<u32>().max_value(6));
        let mut offsets = vec![base];
        for length in &lengths {
            offsets.push(offsets[offsets.len() - 1] + length);
        }
        let end = offsets[lengths.len()];
        // The rows of the column before each element from `base` on, and after the last: a row
        // an element, or as many rows as the elements of a nested list have.
        let nested = tc.draw(gs::booleans());
        let mut starts = vec![0u64];
        for _ in base..end {
            let rows = if nested {
                tc.draw(gs::integers::<u64>().max_value(9))
            } else {
                1
            };
            starts.push(starts[starts.len() - 1] + rows);
        }
        let element = |offset: u64| usize::try_from(offset - base).unwrap();
        let position = |offset: u64| starts[element(offset)];

        // The builder sees the offsets a chunk at a time: the first chunk whole, and every later
        // one without its first offset. A row of a chunk's column is four, two or one of the
        // bytes a cell of four times `cell` holds, so a chunk's cell is `cell`, or twice or
        // four times that: a chunk of a lighter column has a grid of larger cells, whose points
        // are points of the smallest cell's grid too.
        let mut builder = ListElementIndexBuilder::new(cell << 2);
        let mut list = 0;
        while list < lengths.len() || list == 0 {
            let chunk = tc.draw(
                gs::integers::<usize>()
                    .min_value(usize::from(list < lengths.len()))
                    .max_value(lengths.len() - list),
            );
            let row_bytes = 4u64 >> tc.draw(gs::integers::<u32>().max_value(2));
            let (from, to) = (element(offsets[list]), element(offsets[list + chunk]));
            let rows = starts[to] - starts[from];
            let column = HeaviestColumn::new(rows * row_bytes, rows);
            let column = if nested {
                let starts: Vec<u64> = starts[from..=to]
                    .iter()
                    .map(|start| start - starts[from])
                    .collect();
                column.beneath(&starts)
            } else {
                column
            };
            let appended = if list == 0 {
                &offsets[..=chunk]
            } else {
                &offsets[list + 1..=list + chunk]
            };
            builder.append(appended, &column).unwrap();
            list += chunk;
            if lengths.is_empty() {
                break;
            }
        }
        let index = builder.finish().unwrap();
        assert_eq!(index.list_rows().first(), Some(&0));
        assert_eq!(index.list_rows().last(), Some(&(lengths.len() as u64)));
        assert_eq!(index.element_rows().first(), Some(&base));
        assert_eq!(index.element_rows().last(), Some(&end));
        // The largest cell a chunk was given.
        let widest = cell << 2;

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
                        && position(range.start) >= position(first) / widest * widest,
                    "{start}..{end} @ {cell}: {range:?} {index:?}"
                );
                assert!(
                    last <= range.end
                        && position(range.end) <= (position(last) / widest + 1) * widest,
                    "{start}..{end} @ {cell}: {range:?} {index:?}"
                );
            }
        }
    }

    /// Lists of one length whose elements are of one width: the index names exactly the grid
    /// cells, which are the chunks the elements are cut into, that hold a run's elements.
    #[test]
    fn entries_of_even_lists_name_whole_cells() -> VortexResult<()> {
        let (length, cell, lists) = (3u64, 16u64, 100u64);
        let offsets: Vec<u64> = (0..=lists).map(|list| list * length).collect();
        // A row of the column is a byte, so a cell is `cell` rows.
        let mut builder = ListElementIndexBuilder::new(cell);
        builder.append(
            &offsets[..=40],
            &HeaviestColumn::new(40 * length, 40 * length),
        )?;
        builder.append(
            &offsets[41..],
            &HeaviestColumn::new(60 * length, 60 * length),
        )?;
        let index = builder.finish()?;
        for start in 0..lists {
            for end in start + 1..=lists {
                let range = index.element_range(start..end);
                let (first, last) = (start * length, end * length);
                assert!(
                    first / cell * cell <= range.start && range.start <= first,
                    "{start}..{end}: {range:?}"
                );
                assert!(
                    last <= range.end && range.end <= last.div_ceil(cell) * cell,
                    "{start}..{end}: {range:?}"
                );
            }
        }
        Ok(())
    }

    /// With no spacing, and with no lists, the index holds only its first and last entry.
    #[test]
    fn an_index_without_a_grid_holds_its_first_and_last_entry() -> VortexResult<()> {
        let index = ListElementIndexBuilder::new(1).finish()?;
        assert_eq!(
            (index.list_rows(), index.element_rows()),
            (&[0][..], &[0][..])
        );

        let mut builder = ListElementIndexBuilder::new(0);
        builder.append(&[0, 3, 3, 9], &HeaviestColumn::new(9, 9))?;
        builder.append(&[12], &HeaviestColumn::new(3, 3))?;
        let index = builder.finish()?;
        assert_eq!(
            (index.list_rows(), index.element_rows()),
            (&[0, 4][..], &[0, 12][..])
        );
        Ok(())
    }

    #[rstest]
    #[case::offsets_that_decrease(&[5, 4], 5)]
    #[case::a_chunk_that_starts_before_the_last_offset(&[2, 6], 6)]
    #[case::more_elements_than_the_column_is_described_for(&[4, 9], 5)]
    fn append_rejects_offsets_it_cannot_place(#[case] offsets: &[u64], #[case] rows: u64) {
        let mut builder = ListElementIndexBuilder::new(4);
        builder.append(&[0, 3], &HeaviestColumn::new(3, 3)).unwrap();
        let column = HeaviestColumn::new(rows, rows);
        assert!(builder.append(offsets, &column).is_err());
    }
}
