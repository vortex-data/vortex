// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Preparation of source-independent scan plans.

use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::analysis::referenced_field_paths;
pub use crate::execution::ChunkPlanner;
use crate::execution::FILTERED_ROWS_PER_CHUNK;
pub use crate::execution::FilterPlans;
use crate::execution::MAX_ROWS_PER_CHUNK;
pub use crate::execution::PreparedScan;
pub use crate::execution::PruneNext;
pub use crate::execution::PrunePlanner;
use crate::execution::ROW_BLOCK_SIZE;
pub use crate::execution::SegmentLocation;
pub use crate::execution::cache::ScanCache;
pub use crate::execution::cache::WeakScanCache;
use crate::execution::rows_per_chunk;
use crate::plan::optimize;
use crate::plan::plan_row_idx_expression;
use crate::plan::values_per_row;
use crate::selection::Selection;
use crate::source::ScanInput;
use crate::strict_sorted_buffer::StrictSortedBuffer;

/// Prepares a scan on the planner-driven executor.
///
/// This builder plans a source without reading its payloads.
/// Driving the plan is the engine's: see [`PreparedScan`]. Row limits are not supported.
pub struct ScanBuilder {
    session: VortexSession,
    file: ScanInput,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    row_range: Option<Range<u64>>,
    selection: Selection,
    row_offset: u64,
    skip_unselective_dynamic: bool,
    prepare_io: Option<BoxFuture<'static, VortexResult<()>>>,
}

impl ScanBuilder {
    /// Creates a scan over a lazily lowered plan and its byte source.
    pub fn new(session: VortexSession, file: impl Into<ScanInput>) -> Self {
        let file = file.into();
        Self {
            projection: BoundExpression::new_root(file.dtype.clone()),
            filter: None,
            session,
            file,
            row_range: None,
            selection: Selection::default(),
            row_offset: 0,
            skip_unselective_dynamic: false,
            prepare_io: None,
        }
    }

    /// The output dtype after projection.
    pub fn dtype(&self) -> &DType {
        self.projection.dtype()
    }

    /// The session the scan decodes and evaluates expressions with.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Sets a projection bound against the file's dtype.
    pub fn with_projection(mut self, projection: BoundExpression) -> Self {
        self.projection = projection;
        self
    }

    /// Evaluates a bound predicate before projecting the surviving rows.
    pub fn with_some_filter(mut self, filter: Option<BoundExpression>) -> Self {
        self.filter = filter;
        self
    }

    /// Allows the scan to switch off a filter conjunct containing dynamic expressions once it has
    /// kept almost every row on several consecutive chunks, skipping its zone pruning and its
    /// evaluation until its dynamic values change.
    ///
    /// The scan may then return rows the conjunct would reject, so only enable this when the
    /// dynamic expressions are hints whose producer applies them again, such as DataFusion's
    /// TopK and hash-join dynamic filters. Off by default.
    pub fn with_skip_unselective_dynamic(mut self, skip: bool) -> Self {
        self.skip_unselective_dynamic = skip;
        self
    }

    /// Restricts scanning to a contiguous source-local row range. A range that starts after it
    /// ends selects no rows.
    pub fn with_row_range(mut self, row_range: Range<u64>) -> Self {
        self.row_range = Some(row_range.start..row_range.end.max(row_range.start));
        self
    }

    /// Applies a row selection within the scan's row range.
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Selects rows by strictly sorted source-local indices.
    pub fn with_row_indices(self, row_indices: StrictSortedBuffer<u64>) -> Self {
        self.with_selection(Selection::IncludeByIndex(row_indices))
    }

    /// Sets the root row offset used by row-index expressions.
    pub fn with_row_offset(mut self, row_offset: u64) -> Self {
        self.row_offset = row_offset;
        self
    }

    /// Registers async I/O to run before [`prepare`](Self::prepare) lowers the plan, such as
    /// fetching out-of-band layout schemas stored in segments.
    pub fn with_prepare_io(mut self, io: BoxFuture<'static, VortexResult<()>>) -> Self {
        self.prepare_io = Some(io);
        self
    }

    /// Resolves any deferred metadata I/O registered via [`with_prepare_io`](Self::with_prepare_io).
    pub async fn resolve_io(&mut self) -> VortexResult<()> {
        if let Some(io) = self.prepare_io.take() {
            io.await?;
        }
        Ok(())
    }

    /// Resolves any deferred metadata I/O and prepares the scan.
    pub async fn prepare_async(mut self) -> VortexResult<PreparedScan> {
        self.resolve_io().await?;
        self.prepare()
    }

    /// Initializes the source plan and plans the filter and the projection, from the file's cache
    /// where an earlier scan planned them already. Touches no segment. Lowering and optimizing a
    /// wide file is real CPU, so a driver runs this where it runs compute.
    pub fn prepare(self) -> VortexResult<PreparedScan> {
        let file = self.file;
        let cache = file.cache.unwrap_or_default();
        let root = cache.root(|| Ok(file.root.get()?.clone()))?;
        let row_count = root.row_count();
        let filtered_chunk_rows = self
            .filter
            .as_ref()
            .map(|filter| filtered_rows_per_chunk(root.dtype(), &self.projection, filter))
            .transpose()?;
        let filter = self
            .filter
            .map(|filter| {
                cache.filter_plans(&filter, || {
                    Ok(Arc::new(FilterPlans::new(
                        filter.clone(),
                        &root,
                        &self.session,
                    )?))
                })
            })
            .transpose()?;
        // Optimizing drops the zone tables a projection never reads and keeps the chunks of a
        // chunked column lazy, so an identity projection is optimized like any other.
        let identity = self.projection.is_root() && self.projection.dtype() == root.dtype();
        let projection = cache.projection(&self.projection, || {
            optimize(
                plan_row_idx_expression(self.projection.clone(), root, &self.session)?,
                &self.session,
            )
        })?;
        let chunk_rows = if let Some(rows) = filtered_chunk_rows {
            rows
        } else if identity {
            rows_per_chunk(row_count, &file.locations)
        } else {
            MAX_ROWS_PER_CHUNK
        };
        // Experiment knobs (experiments/list-v2).
        let knob = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|values| values.parse().ok())
                .unwrap_or(default)
        };
        // Rows are sized for columns of one value each. A scan that reads lists holds as many
        // values in a row as its lists hold elements, so its chunks and slots are sized by
        // values: a chunk, the unit of parallel work, holds about `CHUNK_VALUES` and no more
        // rows than any other scan's, and a driver's slot carries about `SLOT_VALUES`, so the
        // chunks that make one up run in it together. Rows of long or nested lists come in
        // smaller chunks, and chunks of short or mostly empty lists share a slot.
        let (values_per_row, lists) = values_per_row(&projection)?;
        // Experiment (experiments/list-v2): `VORTEX_SCAN_WEIGH` is `all` to size every scan by
        // values, `off` to size none, `noshare` to keep every chunk in a slot of its own.
        let weigh = std::env::var("VORTEX_SCAN_WEIGH").ok();
        let weigh = weigh.as_deref();
        let (chunk_rows, chunks_per_slot, fine_chunk_rows) = if (lists || weigh == Some("all"))
            && weigh != Some("off")
        {
            let rows_holding = |values: f64| {
                ((values / values_per_row) as usize)
                    .checked_next_power_of_two()
                    .map_or(usize::MAX, |rows| rows.max(MIN_ROWS_PER_CHUNK))
            };
            let slot_rows = rows_holding(knob("VORTEX_SCAN_SLOT_VALUES", SLOT_VALUES));
            let chunk_rows = chunk_rows
                .min(rows_holding(knob("VORTEX_SCAN_CHUNK_VALUES", CHUNK_VALUES)))
                .min(slot_rows);
            let share = if weigh == Some("noshare") {
                1
            } else {
                slot_rows / chunk_rows
            };
            // Experiment (experiments/list-v2): `VORTEX_SCAN_FINE_VALUES` is the fewest values
            // of a chunk of a scan that pruning left little of; 0 never cuts finer.
            let fine_values = knob("VORTEX_SCAN_FINE_VALUES", FINE_CHUNK_VALUES);
            let fine_rows = if fine_values > 0.0 {
                chunk_rows.min(rows_holding(fine_values))
            } else {
                chunk_rows
            };
            (chunk_rows, share, fine_rows)
        } else {
            (chunk_rows, 1, chunk_rows)
        };
        // Experiment knob (experiments/list-v2): override the chunk size.
        let chunk_rows = std::env::var("VORTEX_SCAN_CHUNK_ROWS")
            .ok()
            .and_then(|rows| rows.parse().ok())
            .unwrap_or(chunk_rows);
        let fine_chunk_rows = fine_chunk_rows.min(chunk_rows);
        let values = cache.values();
        Ok(PreparedScan {
            session: self.session,
            rows: self.row_range.unwrap_or(0..row_count),
            selection: self.selection,
            segments: cache.retaining(file.segments),
            cache,
            locations: file.locations,
            projection,
            filter,
            row_offset: self.row_offset,
            values,
            chunk_rows,
            fine_chunk_rows,
            chunks_per_slot,
            skip_unselective_dynamic: self.skip_unselective_dynamic,
        })
    }
}

/// The leaf values a chunk aims to hold. A chunk is computed on one task, so this is how finely
/// a scan of heavy rows is cut for the cores (experiments/list-v2, E16 and E24).
const CHUNK_VALUES: f64 = 2_097_152.0;
/// The leaf values one of a driver's slots aims to carry. A slot's reads are in flight
/// together, so on object storage this is what bounds the throughput of a scan (E11, E16). A
/// driver has four slots a core, so with fewer cores a slot has to carry more for the same
/// bytes in flight: 4M values were enough at 32 cores and held scans back at 16 and 8 (E38).
const SLOT_VALUES: f64 = 16_777_216.0;
/// The fewest leaf values of a chunk of a scan that pruning left little of. Such a scan cuts
/// its chunks finer, down to this, so that the rows it keeps spread over the cores; below it a
/// chunk's fixed cost, compiling its plan, outweighs what it decodes.
const FINE_CHUNK_VALUES: f64 = 65_536.0;
/// The fewest rows of a chunk, however much each row weighs. A chunk compiles its plan and sets
/// up its filter whatever its rows, a cost by column, so a filter that keeps few rows of a
/// table of heavy ones pays it once for every chunk it looks at (experiments/list-v2, E31).
const MIN_ROWS_PER_CHUNK: usize = 512;

pub(crate) fn filtered_rows_per_chunk(
    dtype: &DType,
    projection: &BoundExpression,
    filter: &BoundExpression,
) -> VortexResult<usize> {
    let mut fields = referenced_field_paths(projection)?;
    fields.extend(referenced_field_paths(filter)?);
    // At a million rows per chunk, a budget of 32 bytes per row targets 32 MiB of values.
    // Keep smaller chunks for constant-only scans and scans with wide or variable-width fields.
    let mut fields = fields.into_iter().peekable();
    let narrow = fields.peek().is_some()
        && fields
            .try_fold(32usize, |remaining, field| {
                remaining.checked_sub(field.resolve(dtype.clone())?.element_size()?)
            })
            .is_some();
    Ok(if narrow {
        128 * ROW_BLOCK_SIZE
    } else {
        FILTERED_ROWS_PER_CHUNK
    })
}

#[cfg(test)]
mod tests;
