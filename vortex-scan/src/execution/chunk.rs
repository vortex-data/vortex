// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cuts a scan's rows into chunks and plans each one.

use std::ops::Range;
use std::sync::Arc;
use std::vec::IntoIter;

use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_io::request::IoResult;
use vortex_mask::Mask;

use super::PreparedScan;
use super::SegmentLocation;
use super::selection::plan_selection;
use crate::planning::planner::Planner;
use crate::planning::planner::PlannerOutput;
use crate::planning::planner::State;
use crate::planning::planner::WorkScope;
use crate::selection::Selection;

/// The row grid every chunk boundary lies on.
pub(crate) const ROW_BLOCK_SIZE: usize = 8192;
/// The rows of a projection chunk.
pub(crate) const MAX_ROWS_PER_CHUNK: usize = 8 * ROW_BLOCK_SIZE;
/// The rows of a filtered chunk, balancing conjunct setup against parallelism.
pub(crate) const FILTERED_ROWS_PER_CHUNK: usize = 16 * ROW_BLOCK_SIZE;
const TARGET_BYTES_PER_CHUNK: u64 = 8 * 1024 * 1024;

/// Limit estimated bytes per chunk without changing the writer-aligned row granularity.
pub(crate) fn rows_per_chunk(row_count: u64, locations: &[SegmentLocation]) -> usize {
    if row_count <= MAX_ROWS_PER_CHUNK as u64 {
        return MAX_ROWS_PER_CHUNK;
    }
    let bytes: u64 = locations
        .iter()
        .map(|location| u64::from(location.length))
        .sum();
    let bytes_per_row = bytes.div_ceil(row_count).max(1);
    let blocks = TARGET_BYTES_PER_CHUNK / bytes_per_row / ROW_BLOCK_SIZE as u64;
    blocks.clamp(1, 8) as usize * ROW_BLOCK_SIZE
}

/// The rows of a chunk's grid for scans that read lists.
const LIST_ROW_BLOCK_SIZE: u64 = 1024;
/// The list elements of a chunk of a scan that reads lists.
const TARGET_LIST_ELEMENTS_PER_CHUNK: u64 = 1 << 19;

/// The rows of a chunk of a scan that reads lists holding `elements` elements over `row_count`
/// rows.
///
/// A row of lists holds as many elements as its lists are long, so a row count says little about
/// the work in a chunk, and stored bytes say little more: the elements of long lists can compress
/// to almost nothing and still have to be decoded, evaluated and exported. Chunks hold about
/// [`TARGET_LIST_ELEMENTS_PER_CHUNK`] elements, on a finer grid than [`ROW_BLOCK_SIZE`], since a
/// block of long lists can be many times that.
pub(crate) fn list_rows_per_chunk(row_count: u64, elements: u64) -> usize {
    let elements_per_row = elements.div_ceil(row_count.max(1)).max(1);
    let blocks = TARGET_LIST_ELEMENTS_PER_CHUNK / elements_per_row / LIST_ROW_BLOCK_SIZE;
    let most = MAX_ROWS_PER_CHUNK as u64 / LIST_ROW_BLOCK_SIZE;
    usize::try_from(blocks.clamp(1, most) * LIST_ROW_BLOCK_SIZE).unwrap_or(MAX_ROWS_PER_CHUNK)
}

/// The rows a byte range stands for in a file of `row_count` rows over `file_size` bytes, when an
/// engine splits the file by bytes before opening it. Consecutive byte ranges give consecutive
/// row ranges that tile the file, with boundaries on a grid of `block_rows` rows. A byte range
/// that falls inside one block of the grid stands for no rows.
pub fn partition_row_range(
    bytes: Range<u64>,
    file_size: u64,
    row_count: u64,
    block_rows: usize,
) -> Range<u64> {
    let block_rows = block_rows.max(1) as u64;
    let row = |byte: u64| -> u64 {
        if byte >= file_size {
            return row_count;
        }
        let row = u128::from(byte) * u128::from(row_count) / u128::from(file_size);
        let row = u64::try_from(row).vortex_expect("a row of the file fits u64");
        row / block_rows * block_rows
    };
    let start = row(bytes.start);
    start..row(bytes.end).max(start)
}

/// The grid the partitions of a scan are cut on, when the lists its projection reads give it
/// chunks of `list_chunk_rows` rows: row blocks, or its chunks where those are finer.
///
/// A row block of long lists is many chunks of work. On the block grid, a file of few blocks
/// gives rows to few of an engine's partitions however many the engine cuts, and whatever the
/// engine computes over the scan's output then runs on that few threads.
pub(crate) fn partition_block_rows(list_chunk_rows: Option<usize>) -> usize {
    list_chunk_rows.map_or(ROW_BLOCK_SIZE, |rows| rows.min(ROW_BLOCK_SIZE))
}

/// Fixed boundaries in the file's row domain, clipped to the requested range.
pub(crate) fn row_chunks(rows: Range<u64>, rows_per_chunk: usize) -> Vec<Range<u64>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let first = rows.start / rows_per_chunk as u64 * rows_per_chunk as u64;
    (first..rows.end)
        .step_by(rows_per_chunk)
        .map(|start| {
            start.max(rows.start)..start.saturating_add(rows_per_chunk as u64).min(rows.end)
        })
        .collect()
}

/// The chunks a scan of `rows` plans: [`row_chunks`], with a chunk at either edge of `rows` that
/// is under half of `rows_per_chunk` joined to its neighbour. An engine cuts a file into
/// partitions whose edges fall off the chunk grid, and a short edge chunk would cost a whole
/// chunk's planning and conjunct setup for a few rows.
pub(crate) fn scan_chunks(rows: Range<u64>, rows_per_chunk: usize) -> Vec<Range<u64>> {
    let mut chunks = row_chunks(rows.clone(), rows_per_chunk);
    let short = |chunk: &Range<u64>| chunk.end - chunk.start < rows_per_chunk as u64 / 2;
    if chunks.len() > 1 && chunks.last().is_some_and(short) {
        let last = chunks.pop().vortex_expect("more than one chunk");
        chunks.last_mut().vortex_expect("more than one chunk").end = last.end;
    }
    if chunks.len() > 1 && short(&chunks[0]) {
        let first = chunks.remove(0);
        chunks[0].start = first.start;
    }
    // A range smaller than two chunks cannot yield two full chunks; keep it whole rather than
    // cutting a split into two undersized halves across a grid line.
    if chunks.len() == 2 && rows.end - rows.start < 2 * rows_per_chunk as u64 {
        return vec![rows];
    }
    chunks
}

/// Emits one planner per chunk of a scan's rows, in row order, each spawned as independent so
/// the driver may run it beside the others. A chunk none of whose rows is selected and kept is
/// never planned.
pub struct ChunkPlanner {
    scan: Arc<PreparedScan>,
    rows: Range<u64>,
    chunks: IntoIter<Range<u64>>,
    selection: Selection,
    /// The rows zone pruning kept, over `rows`, or `None` when nothing was pruned.
    kept: Option<Mask>,
}

impl ChunkPlanner {
    /// The planner of the chunks of `rows`, planning only what `selection` and `kept`, the rows
    /// zone pruning left over `rows`, leave something of.
    pub fn new(
        scan: Arc<PreparedScan>,
        rows: Range<u64>,
        selection: Selection,
        kept: Option<Mask>,
    ) -> Self {
        let chunks = scan_chunks(rows.clone(), scan.chunk_rows).into_iter();
        Self {
            scan,
            rows,
            chunks,
            selection,
            kept,
        }
    }
}

impl IoConsumer for ChunkPlanner {
    fn set_io_result(&mut self, _request: IoRequestId, _result: IoResult) {}
}

impl Planner for ChunkPlanner {
    fn state(&self) -> State {
        if self.chunks.as_slice().is_empty() {
            State::Done
        } else {
            State::NeedsCompute
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        let kept = self.kept.as_ref().map(|kept| (kept, self.rows.start));
        for chunk in self.chunks.by_ref() {
            let scope = WorkScope {
                file_ordinal: 0,
                rows: chunk,
            };
            if let Some((scope, planner)) = plan_selection(&self.scan, scope, &self.selection, kept)
            {
                return Ok(PlannerOutput::Spawn(scope, planner));
            }
        }
        Ok(PlannerOutput::Done)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use rstest::rstest;

    use super::MAX_ROWS_PER_CHUNK;
    use super::ROW_BLOCK_SIZE;
    use super::list_rows_per_chunk;
    use super::partition_block_rows;
    use super::partition_row_range;
    use super::scan_chunks;

    /// Chunks of list scans hold about half a million elements, in whole blocks of 1,024 rows
    /// and never more rows than any other chunk.
    #[rstest]
    #[case::short_lists(1_000_000, 94_552_535, 5 * 1024)]
    #[case::long_lists(100_000, 415_100_000, 1024)]
    #[case::single_elements(1_000_000, 1_000_000, MAX_ROWS_PER_CHUNK)]
    #[case::empty_lists(1_000_000, 0, MAX_ROWS_PER_CHUNK)]
    #[case::no_rows(0, 0, MAX_ROWS_PER_CHUNK)]
    fn list_chunks_are_sized_by_their_elements(
        #[case] row_count: u64,
        #[case] elements: u64,
        #[case] expected: usize,
    ) {
        assert_eq!(list_rows_per_chunk(row_count, elements), expected);
    }

    /// The byte ranges an engine cuts a file into tile its rows on the grid, and a file of long
    /// lists gives every one of many partitions rows only on its chunks' finer grid.
    #[rstest]
    #[case::row_blocks(None, ROW_BLOCK_SIZE, 13)]
    #[case::short_lists(Some(MAX_ROWS_PER_CHUNK), ROW_BLOCK_SIZE, 13)]
    #[case::long_lists(Some(1024), 1024, 96)]
    fn partitions_tile_the_file_on_their_grid(
        #[case] list_chunk_rows: Option<usize>,
        #[case] block_rows: usize,
        #[case] with_rows: usize,
    ) {
        assert_eq!(partition_block_rows(list_chunk_rows), block_rows);
        let (file_size, row_count, partitions) = (1_875_825_772u64, 100_000u64, 96u64);
        let rows: Vec<_> = (0..partitions)
            .map(|partition| {
                partition_row_range(
                    file_size * partition / partitions..file_size * (partition + 1) / partitions,
                    file_size,
                    row_count,
                    block_rows,
                )
            })
            .collect();
        assert_eq!(rows[0].start, 0);
        assert_eq!(rows[rows.len() - 1].end, row_count);
        for pair in rows.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
            assert_eq!(pair[0].end % block_rows as u64, 0);
        }
        assert_eq!(
            rows.iter().filter(|rows| !rows.is_empty()).count(),
            with_rows
        );
    }

    #[rstest]
    #[case::straddling_split(1075..2637, 1024, vec![1075..2637])]
    #[case::two_full_chunks(0..2048, 1024, vec![0..1024, 1024..2048])]
    #[case::over_two_chunks(500..2600, 1024, vec![500..1024, 1024..2048, 2048..2600])]
    fn splits_under_two_chunks_stay_whole(
        #[case] rows: Range<u64>,
        #[case] rows_per_chunk: usize,
        #[case] expected: Vec<Range<u64>>,
    ) {
        assert_eq!(scan_chunks(rows, rows_per_chunk), expected);
    }
}
