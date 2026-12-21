// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cuts a scan's rows into chunks and plans each one.

use std::collections::VecDeque;
use std::iter::StepBy;
use std::ops::Range;
use std::ops::RangeInclusive;
use std::sync::Arc;

use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_mask::Mask;

use super::PreparedScan;
use super::SegmentLocation;
use super::SelectedRows;
use super::prune::DynamicPrunePlanner;
use super::selection::select_chunk;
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

/// Fixed chunk boundaries clipped to `rows`, joining edge chunks under half of `rows_per_chunk`
/// to their neighbour. Produced lazily so a huge declared row count does not allocate up front.
pub(crate) fn scan_chunks(rows: Range<u64>, rows_per_chunk: usize) -> ScanChunks {
    let step = rows_per_chunk as u64;
    let half = step / 2;
    // Interior grid cuts strictly inside `rows`; dropping outer ones joins short edge chunks.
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
    ScanChunks {
        next: rows.start,
        end: rows.end,
        cuts: (first..=last).step_by(rows_per_chunk),
    }
}

/// EXPERIMENT: the first chunks of a scan limited to `limit` rows: the first holds about the
/// limit's rows, and at least a block, and each one after is twice as long, until a chunk would
/// reach `rows_per_chunk`. Cuts lie on the row grid.
fn ramp_chunks(rows: &Range<u64>, limit: u64, rows_per_chunk: usize) -> VecDeque<Range<u64>> {
    let block = ROW_BLOCK_SIZE as u64;
    let mut size = limit.div_ceil(block).max(1).saturating_mul(block);
    let mut start = rows.start;
    let mut chunks = VecDeque::new();
    while size < rows_per_chunk as u64 && start < rows.end {
        let aligned = start.saturating_add(size) / block * block;
        let end = if aligned > start {
            aligned
        } else {
            start.saturating_add(size)
        }
        .min(rows.end);
        chunks.push_back(start..end);
        start = end;
        size = size.saturating_mul(2);
    }
    chunks
}

pub(crate) struct ScanChunks {
    next: u64,
    end: u64,
    cuts: StepBy<RangeInclusive<u64>>,
}

impl ScanChunks {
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
///
/// A chunk is first pruned again, by a `DynamicPrunePlanner`, when a dynamic conjunct with a
/// pruning plan changed its values since the chunk planner was made, which is after the scan's
/// own pruning finished. Otherwise the chunk goes straight to its conjuncts or its projection.
pub struct ChunkPlanner {
    scan: Arc<PreparedScan>,
    rows: Range<u64>,
    /// EXPERIMENT: the small first chunks of a limited scan, each twice the one before.
    ramp: VecDeque<Range<u64>>,
    chunks: ScanChunks,
    selection: Selection,
    /// The rows zone pruning kept, over `rows`, or `None` when nothing was pruned.
    kept: Option<Mask>,
    /// The dynamic versions of the filter's conjuncts when this planner was made, when a dynamic
    /// conjunct has a pruning plan.
    dynamic_versions: Option<Vec<Option<u64>>>,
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
        let ramp = match &scan.limit {
            Some(limit) if scan.chunk_ramp => ramp_chunks(&rows, limit.rows(), scan.chunk_rows),
            _ => VecDeque::new(),
        };
        let rest = ramp.back().map_or(rows.start, |chunk| chunk.end)..rows.end;
        let chunks = scan_chunks(rest, scan.chunk_rows);
        let dynamic_versions = scan
            .filter
            .as_ref()
            .filter(|filter| filter.has_dynamic_pruning())
            .map(|filter| filter.dynamic_versions());
        Self {
            scan,
            rows,
            ramp,
            chunks,
            selection,
            kept,
            dynamic_versions,
        }
    }

    /// The planner of a chunk's selected rows: pruning them again first when a dynamic
    /// conjunct's values changed since this planner was made.
    fn chunk_planner(&self, selected: SelectedRows) -> Box<dyn Planner> {
        let moved = match (&self.scan.filter, &self.dynamic_versions) {
            (Some(filter), Some(versions)) => {
                filter.moved_dynamic_pruning(versions, self.scan.skip_unselective_dynamic)
            }
            _ => Vec::new(),
        };
        if moved.is_empty() {
            self.scan.split_planner(selected)
        } else {
            Box::new(DynamicPrunePlanner::new(
                Arc::clone(&self.scan),
                selected,
                moved,
            ))
        }
    }
}

impl IoConsumer for ChunkPlanner {
    fn set_io_result(&mut self, _request: IoRequestId, _result: BufferHandle) {}
}

impl Planner for ChunkPlanner {
    fn state(&self) -> State {
        if self.ramp.is_empty() && self.chunks.is_empty() {
            State::Done
        } else {
            State::NeedsCompute
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        // The driver asks for a chunk when it has room to run one: once the limit is spent, no
        // later chunk can contribute a row.
        while !self.scan.is_spent()
            && let Some(chunk) = self.ramp.pop_front().or_else(|| self.chunks.next())
        {
            let scope = WorkScope {
                file_ordinal: 0,
                rows: chunk,
            };
            let kept = self.kept.as_ref().map(|kept| (kept, self.rows.start));
            let Some(selected) = select_chunk(scope, &self.selection, kept) else {
                continue;
            };
            // Without a filter every selected row is returned, so the chunk's surviving rows
            // are known here: take them from the limit, in row order, before projecting.
            let selected = if self.scan.filter.is_none() {
                match self.scan.grant(selected) {
                    Some(selected) => selected,
                    None => continue,
                }
            } else {
                selected
            };
            let scope = selected.scope.clone();
            return Ok(PlannerOutput::Spawn(scope, self.chunk_planner(selected)));
        }
        Ok(PlannerOutput::Done)
    }
}
