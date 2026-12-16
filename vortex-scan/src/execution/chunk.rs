// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cuts a scan's rows into chunks and plans each one.

use std::iter::StepBy;
use std::ops::Range;
use std::ops::RangeInclusive;
use std::sync::Arc;

use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_io::request::IoConsumer;
use vortex_io::request::IoRequestId;
use vortex_mask::Mask;
use vortex_utils::parallelism::get_available_parallelism;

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

/// The rows of a chunk of `scan`, given the rows zone pruning kept.
///
/// A scan is cut for throughput: chunks large enough that their fixed costs do not show. An
/// engine gives the scans of a file's parts a core each, and pruning that drops a share of a
/// scan's rows leaves about that share of the cores without rows of their own. So the rows it
/// keeps are cut finer, down to the scan's finest chunk, until there is a chunk for each of
/// those cores. A scan that pruning drops nothing of is cut as if it had no filter.
fn chunk_rows(scan: &PreparedScan, kept: Option<&Mask>) -> usize {
    let Some(kept) = kept else {
        return scan.chunk_rows;
    };
    // Experiment knob (experiments/list-v2): the cores a scan that keeps nothing leaves idle.
    let cores = std::env::var("VORTEX_SCAN_SPREAD")
        .ok()
        .and_then(|cores| cores.parse().ok())
        .unwrap_or_else(|| get_available_parallelism().unwrap_or(1));
    let chunks = scan.fine_chunk_rows..=scan.chunk_rows;
    pruned_chunk_rows(chunks, kept.len(), kept.true_count(), cores)
}

/// The rows of a chunk between the finest and the usual one, `chunks`, for a scan of `rows`
/// rows of which pruning kept `kept`, on `cores` cores.
pub(crate) fn pruned_chunk_rows(
    chunks: RangeInclusive<usize>,
    rows: usize,
    kept: usize,
    cores: usize,
) -> usize {
    let (fine, usual) = (*chunks.start(), *chunks.end());
    if kept >= rows || fine >= usual {
        return usual;
    }
    let idle = (cores * (rows - kept)).div_ceil(rows).max(1);
    // The largest power of two that cuts the kept rows into a chunk or more for each.
    let even = 1 << (kept / idle).max(1).ilog2();
    even.clamp(fine, usual)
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
        let chunks = scan_chunks(rows.clone(), chunk_rows(&scan, kept.as_ref()));
        let dynamic_versions = scan
            .filter
            .as_ref()
            .filter(|filter| filter.has_dynamic_pruning())
            .map(|filter| filter.dynamic_versions());
        Self {
            scan,
            rows,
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
        if self.chunks.is_empty() {
            State::Done
        } else {
            State::NeedsCompute
        }
    }

    fn compute(&mut self) -> VortexResult<PlannerOutput> {
        while let Some(chunk) = self.chunks.next() {
            let scope = WorkScope {
                file_ordinal: 0,
                rows: chunk,
            };
            let kept = self.kept.as_ref().map(|kept| (kept, self.rows.start));
            if let Some(selected) = select_chunk(scope, &self.selection, kept) {
                let scope = selected.scope.clone();
                return Ok(PlannerOutput::Spawn(scope, self.chunk_planner(selected)));
            }
        }
        Ok(PlannerOutput::Done)
    }
}
