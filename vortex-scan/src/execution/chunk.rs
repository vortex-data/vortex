// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Cuts a part's rows into chunks.

use std::ops::Range;

use super::SegmentLocation;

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
#[cfg(test)]
pub(crate) fn scan_chunks(
    rows: Range<u64>,
    rows_per_chunk: usize,
) -> impl Iterator<Item = Range<u64>> {
    let grid = ChunkGrid::new(rows, rows_per_chunk);
    (0..grid.len()).map(move |chunk| grid.chunk(chunk))
}

/// The chunks of a range of rows, by index: cut on a fixed grid, with edge chunks under half a
/// grid step joined to their neighbour. Holds no per-chunk state.
#[derive(Clone, Debug)]
pub(crate) struct ChunkGrid {
    rows: Range<u64>,
    step: u64,
    /// The first interior cut.
    first: u64,
    /// The interior cuts.
    cuts: u64,
}

impl ChunkGrid {
    /// The chunks of `rows` on a grid of `rows_per_chunk`.
    pub(crate) fn new(rows: Range<u64>, rows_per_chunk: usize) -> Self {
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
        let cuts = if rows.is_empty() || first > last {
            0
        } else {
            (last - first) / step + 1
        };
        Self {
            rows,
            step,
            first,
            cuts,
        }
    }

    /// The number of chunks.
    pub(crate) fn len(&self) -> u64 {
        if self.rows.is_empty() {
            0
        } else {
            self.cuts + 1
        }
    }

    /// The rows of chunk `index`, which is less than [`len`](Self::len).
    pub(crate) fn chunk(&self, index: u64) -> Range<u64> {
        let cut = |cut: u64| self.first + cut * self.step;
        let start = if index == 0 {
            self.rows.start
        } else {
            cut(index - 1)
        };
        let end = if index == self.cuts {
            self.rows.end
        } else {
            cut(index)
        };
        start..end
    }

    /// The rows of chunks `chunks`, which is not empty.
    pub(crate) fn span(&self, chunks: Range<u64>) -> Range<u64> {
        self.chunk(chunks.start).start..self.chunk(chunks.end - 1).end
    }
}
