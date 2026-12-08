// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The planners of a V2 scan, and the prepared plans they run.
//!
//! A [`PreparedScan`] holds a scan's plans over one file. An engine composes the planners over it
//! and drives them: a [`PrunePlanner`] evaluates the filter's pruning plans over the scan's rows and
//! emits the planner it was built to continue into, with the rows they keep; a [`ChunkPlanner`]
//! cuts those rows into chunks and spawns a `FilterPlanner` or a `ProjectionPlanner` per
//! chunk; a filter planner runs its chunk's conjuncts and emits a projection planner for the rows
//! that survive; a projection planner emits one morsel per piece of its rows. A planner only
//! says what it needs, compute or reads; where either runs is the engine's driver's decision.

pub mod cache;
pub mod driver;
pub mod filter_expr;
pub(crate) mod io;
pub mod operator;
pub(crate) mod operators;
pub mod pipeline;
pub mod planning;
mod retain;
pub(crate) mod zone_map;

mod adaptor;
mod chunk;
mod filter;
mod projection;
mod prune;
mod selection;

use std::ops::Range;
use std::sync::Arc;

use vortex_io::request::IoScheduler;
use vortex_io::request::ObjectId;
pub use vortex_io::segments::SegmentLocation;
use vortex_mask::Mask;
use vortex_session::VortexSession;

pub use self::chunk::ChunkPlanner;
pub(crate) use self::chunk::FILTERED_ROWS_PER_CHUNK;
pub(crate) use self::chunk::MAX_ROWS_PER_CHUNK;
pub(crate) use self::chunk::ROW_BLOCK_SIZE;
#[cfg(test)]
pub(crate) use self::chunk::row_chunks;
pub(crate) use self::chunk::rows_per_chunk;
#[cfg(test)]
pub(crate) use self::chunk::scan_chunks;
use self::filter::FilterPlanner;
pub use self::filter::FilterPlans;
use self::projection::ProjectionPlanner;
pub use self::prune::PruneNext;
pub use self::prune::PrunePlanner;
use crate::execution::cache::ScanCache;
use crate::execution::io::ScanObject;
use crate::execution::io::ScanSegments;
use crate::execution::pipeline::ValueCache;
use crate::plan::PlanRef;
use crate::planning::planner::Planner;
use crate::planning::planner::WorkScope;
use crate::selection::Selection;

/// A scan's plans over one file, built once from the file's footer and read by every planner of
/// the scan. Nothing here touches a segment, and no planner plans again.
pub struct PreparedScan {
    /// The session used for decoding and expression evaluation.
    pub(crate) session: VortexSession,
    /// The rows of the root row domain the scan covers.
    pub(crate) rows: Range<u64>,
    /// The rows of `rows` the scan selects.
    pub(crate) selection: Selection,
    /// Where each segment's bytes come from.
    pub(crate) segments: Arc<ScanSegments>,
    /// The object the segments are read from, registered while the scan lives.
    pub(crate) object: ScanObject,
    /// Held for the scan's life, so scans of the file that start meanwhile share it.
    #[expect(dead_code, reason = "kept alive, never read")]
    pub(crate) cache: ScanCache,
    /// The optimized projection plan, over the scan's root row domain.
    pub(crate) projection: PlanRef,
    /// The filter's conjuncts, their plans and their pruning plans.
    pub(crate) filter: Option<Arc<FilterPlans>>,
    /// The global row index of the root row domain's first row.
    pub(crate) row_offset: u64,
    /// Whole values, such as dictionary values, shared by the chunks of this scan. Their plans
    /// always read the same complete row domain, independently of a chunk's selection.
    pub(crate) values: ValueCache,
    /// The rows of one chunk, the unit of work a chunk planner emits.
    pub(crate) chunk_rows: usize,
    /// Whether the scan skips a dynamic conjunct that kept almost every row at its current
    /// values, in its pruning and its evaluation. The filter plans record how selective each
    /// dynamic conjunct was for every scan of the file; this scan's engine decides whether to act
    /// on it, as only an engine that applies its dynamic filters again may.
    pub(crate) skip_unselective_dynamic: bool,
}

impl PreparedScan {
    /// The rows of the file's row domain the scan covers.
    pub fn rows(&self) -> &Range<u64> {
        &self.rows
    }

    /// The rows of [`rows`](Self::rows) the scan selects.
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    /// The filter's plans, when the scan has a filter.
    pub fn filter(&self) -> Option<&FilterPlans> {
        self.filter.as_deref()
    }

    /// The scheduler a driver submits the scan's reads to, through a session of its own.
    pub fn scheduler(&self) -> &Arc<IoScheduler> {
        self.object.scheduler()
    }

    /// The object every read a planner of the scan requests is a byte range of.
    pub fn object(&self) -> ObjectId {
        self.object.id()
    }

    /// The planner of one chunk's selected rows: its conjuncts when the scan has a filter, else
    /// its projection.
    fn split_planner(self: &Arc<Self>, selected: SelectedRows) -> Box<dyn Planner> {
        if self.filter.is_some() {
            Box::new(FilterPlanner::new(Arc::clone(self), selected))
        } else {
            Box::new(ProjectionPlanner::new(Arc::clone(self), selected))
        }
    }
}

/// The rows a planner works on: a chunk, and which of its rows are selected.
struct SelectedRows {
    /// The chunk the rows belong to.
    scope: WorkScope,
    /// Which rows of `scope.rows` are selected.
    mask: Mask,
}

#[cfg(test)]
mod tests;
