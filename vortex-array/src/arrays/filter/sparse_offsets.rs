// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::RepeatedArrayProbe;
use crate::arrays::Primitive;

/// Maximum number of selected rows for which non-canonical offsets are probed individually
/// instead of materializing the full offsets array.
pub(crate) const SPARSE_OFFSET_PROBE_MAX_COUNT: usize = 32;

/// Minimum ratio of total rows to selected rows before probing non-canonical offsets directly.
pub(crate) const SPARSE_OFFSET_PROBE_RATIO: usize = 32;

/// Returns whether probing individual non-canonical offsets is cheaper than materializing all
/// offsets for a sparse filter selection.
pub(crate) fn should_probe_sparse_offsets(
    offsets: &ArrayRef,
    selection_count: usize,
    array_len: usize,
) -> bool {
    selection_count <= SPARSE_OFFSET_PROBE_MAX_COUNT
        && selection_count.saturating_mul(SPARSE_OFFSET_PROBE_RATIO) < array_len
        && !offsets.is::<Primitive>()
}

/// Repeatedly probes `(start, end)` offset pairs for sparse row indices with a single-entry cache
/// (reusing `offsets[idx + 1]` when the next selected row is `idx + 1`) and validates bounds.
pub(crate) struct SparseOffsetProbe {
    probe: RepeatedArrayProbe,
    cached: Option<(usize, usize)>,
    max_offset: usize,
}

impl SparseOffsetProbe {
    pub(crate) fn new(offsets: &ArrayRef, max_offset: usize) -> Self {
        Self {
            probe: offsets.repeated_probe(),
            cached: None,
            max_offset,
        }
    }

    fn offset_at(&mut self, offset_idx: usize, ctx: &mut ExecutionCtx) -> VortexResult<usize> {
        if let Some((cached_idx, cached_val)) = self.cached
            && cached_idx == offset_idx
        {
            return Ok(cached_val);
        }
        let val = self
            .probe
            .execute_scalar(offset_idx, ctx)?
            .as_primitive()
            .as_opt::<usize>()
            .flatten()
            .ok_or_else(|| {
                vortex_err!("Failed to convert offset at index {offset_idx} to usize")
            })?;
        self.cached = Some((offset_idx, val));
        Ok(val)
    }

    /// Probes and validates the offset range `(start, end)` for logical row `row`.
    pub(crate) fn range_at(
        &mut self,
        row: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(usize, usize)> {
        let start = self.offset_at(row, ctx)?;
        let end = self.offset_at(row + 1, ctx)?;
        vortex_ensure!(
            start <= end && end <= self.max_offset,
            "Invalid offset range {start}..{end} at row {row} for backing length {}",
            self.max_offset
        );
        Ok((start, end))
    }
}
