// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cuts a scan's rows into chunks and plans each one.

use std::iter::StepBy;
use std::ops::Range;
use std::sync::Arc;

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

/// Fixed boundaries in the file's row domain, clipped to the requested range.
#[cfg(test)]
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

/// The chunks a scan of `rows` plans: the file's fixed chunk boundaries clipped to `rows`, with a
/// chunk at either edge of `rows` that is under half of `rows_per_chunk` joined to its neighbour.
/// An engine cuts a file into partitions whose edges fall off the chunk grid, and a short edge
/// chunk would cost a whole chunk's planning and conjunct setup for a few rows.
///
/// The chunks are produced as they are planned: the row count comes from the file, and a corrupt
/// one can declare more chunks than memory holds.
pub(crate) fn scan_chunks(rows: Range<u64>, rows_per_chunk: usize) -> ScanChunks {
    let step = rows_per_chunk as u64;
    let half = step / 2;
    // The grid boundaries strictly inside `rows`, from the first past `rows.start` to the last
    // before `rows.end`. Dropping the outer ones joins the short edge chunks to their neighbours.
    let mut first = (rows.start / step)
        .checked_add(1)
        .and_then(|block| block.checked_mul(step))
        .unwrap_or(u64::MAX);
    let mut last = rows.end.saturating_sub(1) / step * step;
    if first <= last && rows.end - last < half {
        last -= step;
    }
    if first <= last && first - rows.start < half {
        first = first.saturating_add(step);
    }
    // `last` lies before `rows.end`, so it is below `u64::MAX`.
    let cuts = if first <= last { first..last + 1 } else { 0..0 };
    ScanChunks {
        next: rows.start,
        end: rows.end,
        cuts: cuts.step_by(rows_per_chunk),
    }
}

/// The chunks of [`scan_chunks`], in row order.
pub(crate) struct ScanChunks {
    /// The first row of the next chunk.
    next: u64,
    /// The end of the scan's rows.
    end: u64,
    /// The boundaries between the remaining chunks.
    cuts: StepBy<Range<u64>>,
}

impl ScanChunks {
    /// Whether every chunk has been produced.
    fn is_empty(&self) -> bool {
        self.next >= self.end
    }
}

impl Iterator for ScanChunks {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Range<u64>> {
        if self.is_empty() {
            return None;
        }
        let end = self.cuts.next().unwrap_or(self.end);
        let chunk = self.next..end;
        self.next = end;
        Some(chunk)
    }
}

/// Emits one planner per chunk of a scan's rows, in row order, each spawned as independent so
/// the driver may run it beside the others. A chunk none of whose rows is selected and kept is
/// never planned.
pub struct ChunkPlanner {
    scan: Arc<PreparedScan>,
    rows: Range<u64>,
    chunks: ScanChunks,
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
        let chunks = scan_chunks(rows.clone(), scan.chunk_rows);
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
        if self.chunks.is_empty() {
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
