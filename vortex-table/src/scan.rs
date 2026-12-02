// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Scanning a table: one scan whose units are the table's files.
//!
//! The files are the units of one shared work. A worker that claims a file opens it, reading its
//! footer in one read of the region the manifest records; drops it when its statistics rule out
//! the filter, with the values any dynamic expressions have then; and continues into the file's
//! parts, which other workers may take. No file is opened before a worker claims it, so a scan
//! that stops early, at a row limit, never opens the files after it, and the files open at once
//! are bounded by the workers and their claims, not by the size of the table.

use std::ops::Range;
use std::sync::Arc;

use futures::stream::BoxStream;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_file::v2::OpenFilePlanner;
use vortex_file::v2::OpenedFile;
use vortex_file::v2::ScanDriver;
use vortex_io::request::ObjectIdentity;
use vortex_io::request::ObjectSpec;
use vortex_io::session::IoSchedulerSessionExt;
use vortex_io::session::RuntimeSessionExt;
use vortex_layout::scan::v2::ScanBuilder;
use vortex_scan::PlanScan;
use vortex_scan::execution::parts_range;
use vortex_scan::planning::planner::OpenPlanner;
use vortex_scan::planning::planner::Planner;
use vortex_scan::planning::planner::PlannerOutput;
use vortex_scan::planning::planner::WorkScope;
use vortex_scan::planning::unit::UnitPlan;
use vortex_scan::planning::unit::WorkRange;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::Manifest;
use crate::ManifestEntry;
use crate::Openable;

/// A scan over a table's files.
pub struct TableScan {
    session: VortexSession,
    dtype: DType,
    projection: Option<Expression>,
    filter: Option<Expression>,
    limit: Option<u64>,
    ordered: bool,
    concurrency: usize,
}

impl TableScan {
    /// A scan of every column of every row of a table whose rows are `dtype`.
    pub fn new(session: VortexSession, dtype: DType) -> Self {
        Self {
            session,
            dtype,
            projection: None,
            filter: None,
            limit: None,
            ordered: true,
            concurrency: get_available_parallelism().unwrap_or(1),
        }
    }

    /// Returns only these columns, or this expression of each row.
    pub fn with_projection(mut self, projection: Expression) -> Self {
        self.projection = Some(projection);
        self
    }

    /// Returns only the rows this predicate keeps.
    pub fn with_filter(mut self, filter: Expression) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Returns at most `limit` rows.
    pub fn with_limit(mut self, limit: u64) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Whether [`run`](Self::run) returns rows in table order, from one worker, or as
    /// [`with_concurrency`](Self::with_concurrency) workers produce them. Ordered by default.
    pub fn with_ordered(mut self, ordered: bool) -> Self {
        self.ordered = ordered;
        self
    }

    /// How many workers an unordered [`run`](Self::run) runs, at least one. Defaults to the
    /// available parallelism.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// The scan of the manifest's files, each opened through the [`Openable`] `open` gives for
    /// its entry. Opens nothing.
    pub fn plan(
        &self,
        manifest: &Manifest,
        open: impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>>,
    ) -> VortexResult<PlanScan> {
        let projection = match &self.projection {
            Some(projection) => projection.bind(&self.dtype)?,
            None => BoundExpression::new_root(self.dtype.clone()),
        };
        let filter = self
            .filter
            .as_ref()
            .map(|filter| filter.bind(&self.dtype))
            .transpose()?;
        let mut row_ends = Vec::with_capacity(manifest.entries.len());
        let mut rows = 0u64;
        let files = manifest
            .entries
            .iter()
            .map(|entry| {
                let row_offset = rows;
                rows += entry.row_count;
                row_ends.push(rows);
                Ok(TableFile {
                    entry: entry.clone(),
                    open: open(entry)?,
                    row_offset,
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let units = u32::try_from(files.len())
            .map_err(|_| vortex_err!("a table scan has at most u32::MAX files"))?;
        let dtype = projection.dtype().clone();
        let plan = FilesPlan {
            session: self.session.clone(),
            dtype: self.dtype.clone(),
            projection,
            filter,
            files,
            row_ends,
        };
        Ok(PlanScan::new(
            dtype,
            WorkRange::new(None, Arc::new(plan), 0..units),
            self.session.io_scheduler(),
        )
        .with_ordered(self.ordered)
        .with_limit(self.limit))
    }

    /// Runs the scan of the manifest's files on the session's runtime: one worker in table order
    /// when ordered, else several sharing the table's files.
    pub fn run(
        &self,
        manifest: &Manifest,
        open: impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>>,
    ) -> VortexResult<BoxStream<'static, VortexResult<ArrayRef>>> {
        let plan = self.plan(manifest, open)?;
        let workers = if self.ordered {
            1
        } else {
            self.concurrency.max(1)
        };
        Ok(
            ScanDriver::new(self.session.handle(), workers, self.ordered).run_open(
                plan,
                self.session.io_scheduler(),
                Ok,
            ),
        )
    }
}

/// One file of a table scan.
struct TableFile {
    entry: ManifestEntry,
    open: Arc<dyn Openable>,
    /// The table row of the file's first row.
    row_offset: u64,
}

/// A table's files, one unit each, in table order.
struct FilesPlan {
    session: VortexSession,
    /// The table's row dtype, which every file must have.
    dtype: DType,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    files: Vec<TableFile>,
    /// The table row after each file's last row.
    row_ends: Vec<u64>,
}

impl FilesPlan {
    /// What a file continues into once its footer is read: its parts, unless its statistics
    /// rule out the filter.
    fn opened(&self, file: &TableFile) -> OpenedFile {
        let session = self.session.clone();
        let dtype = self.dtype.clone();
        let projection = self.projection.clone();
        let filter = self.filter.clone();
        let row_offset = file.row_offset;
        let path = file.entry.path.clone();
        Box::new(move |footer, scan_file| {
            vortex_ensure_eq!(
                footer.dtype(),
                &dtype,
                "{path} does not have the table's dtype"
            );
            if let Some(filter) = &filter
                && footer.can_prune(filter, &session)?
            {
                return Ok(PlannerOutput::Done);
            }
            let scan = ScanBuilder::new(session, scan_file)
                .with_projection(projection)
                .with_some_filter(filter)
                .with_row_offset(row_offset)
                .prepare()?;
            Ok(PlannerOutput::Expand(parts_range(Arc::new(scan))?))
        })
    }
}

impl UnitPlan for FilesPlan {
    fn planner(&self, unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
        let file = &self.files[unit as usize];
        let entry = &file.entry;
        // The manifest holds no statistics, so before a file is open only its row count can
        // rule it out.
        if entry.row_count == 0 {
            return None;
        }
        let identity = Arc::new(ObjectIdentity {
            location: Arc::clone(file.open.key()),
            version: Some(Arc::from(entry.byte_size.to_string())),
            scope: Arc::from([]),
        });
        let spec = ObjectSpec::openable(identity, Arc::clone(&file.open), Some(entry.byte_size));
        let tail = entry
            .byte_size
            .checked_sub(entry.footer_offset)
            .and_then(|tail| u32::try_from(tail).ok());
        let open = OpenFilePlanner::new(&self.session, spec, tail, self.opened(file));
        let scope = WorkScope {
            file_ordinal: u64::from(unit),
            rows: 0..entry.row_count,
        };
        Some((
            scope,
            Box::new(OpenPlanner::new(open.object(), Box::new(open))),
        ))
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        let end = |unit: u32| match unit.checked_sub(1) {
            Some(last) => self.row_ends[last as usize],
            None => 0,
        };
        end(units.end) - end(units.start)
    }

    fn expands(&self) -> bool {
        true
    }
}
