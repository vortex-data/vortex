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
use vortex_io::Openable;
use vortex_io::request::IoScheduler;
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

/// A scan over a table's files.
pub struct TableScan {
    session: VortexSession,
    dtype: DType,
    projection: Option<RowExpr>,
    filter: Option<RowExpr>,
    limit: Option<u64>,
    ordered: bool,
    concurrency: usize,
    scheduler: Option<Arc<IoScheduler>>,
    number_rows_per_file: bool,
    skip_unselective_dynamic: bool,
}

/// An expression of a table's rows, bound when the scan is planned unless it already is.
enum RowExpr {
    Unbound(Expression),
    Bound(BoundExpression),
}

impl RowExpr {
    fn bind(&self, dtype: &DType) -> VortexResult<BoundExpression> {
        match self {
            Self::Unbound(expr) => expr.bind(dtype),
            Self::Bound(expr) => Ok(expr.clone()),
        }
    }
}

/// A file of a table scan, with what is known of it before a worker opens it.
#[derive(Clone)]
pub struct TableFile {
    /// Opens the file. Its key is the file's location, which identifies its bytes.
    pub open: Arc<dyn Openable>,
    /// The file's length in bytes.
    pub byte_size: Option<u64>,
    /// Rows in the file.
    pub row_count: Option<u64>,
    /// Where the file's footer region starts. With `byte_size`, the open reads exactly the
    /// footer.
    pub footer_offset: Option<u64>,
}

impl TableFile {
    /// A file known only by how to open it. The worker that opens it finds its length and
    /// footer, and the file's rows are numbered from zero.
    pub fn unopened(open: Arc<dyn Openable>) -> Self {
        Self {
            open,
            byte_size: None,
            row_count: None,
            footer_offset: None,
        }
    }

    /// The file a manifest entry describes.
    pub fn from_entry(entry: &ManifestEntry, open: Arc<dyn Openable>) -> Self {
        Self {
            open,
            byte_size: Some(entry.byte_size),
            row_count: Some(entry.row_count),
            footer_offset: Some(entry.footer_offset),
        }
    }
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
            scheduler: None,
            number_rows_per_file: false,
            skip_unselective_dynamic: false,
        }
    }

    /// Returns only these columns, or this expression of each row.
    pub fn with_projection(mut self, projection: Expression) -> Self {
        self.projection = Some(RowExpr::Unbound(projection));
        self
    }

    /// Returns this expression of each row, which the caller bound to the table's dtype.
    pub fn with_bound_projection(mut self, projection: BoundExpression) -> Self {
        self.projection = Some(RowExpr::Bound(projection));
        self
    }

    /// Returns only the rows this predicate keeps.
    pub fn with_filter(mut self, filter: Expression) -> Self {
        self.filter = Some(RowExpr::Unbound(filter));
        self
    }

    /// Returns only the rows this predicate, which the caller bound to the table's dtype, keeps.
    pub fn with_bound_filter(mut self, filter: BoundExpression) -> Self {
        self.filter = Some(RowExpr::Bound(filter));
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

    /// Forms the scan's reads in `scheduler` instead of the session's, for a host that performs
    /// every read of its scheduler itself.
    pub fn with_io_scheduler(mut self, scheduler: Arc<IoScheduler>) -> Self {
        self.scheduler = Some(scheduler);
        self
    }

    /// Whether row-index expressions number each file's rows from zero, as a reader of one file
    /// would, rather than across the table. Off by default.
    pub fn with_rows_numbered_per_file(mut self, number_rows_per_file: bool) -> Self {
        self.number_rows_per_file = number_rows_per_file;
        self
    }

    /// Whether each file's scan may stop evaluating a dynamic conjunct of the filter that rejects
    /// almost nothing. Only for a host that applies that conjunct again itself.
    pub fn with_skip_unselective_dynamic(mut self, skip: bool) -> Self {
        self.skip_unselective_dynamic = skip;
        self
    }

    /// The scan of the manifest's files, each opened through the [`Openable`] `open` gives for
    /// its entry. Opens nothing.
    pub fn plan(
        &self,
        manifest: &Manifest,
        open: impl Fn(&ManifestEntry) -> VortexResult<Arc<dyn Openable>>,
    ) -> VortexResult<PlanScan> {
        let files = manifest
            .entries
            .iter()
            .map(|entry| Ok(TableFile::from_entry(entry, open(entry)?)))
            .collect::<VortexResult<Vec<_>>>()?;
        self.plan_files(files)
    }

    /// The scan of `files`, in table order. Opens nothing.
    ///
    /// When every file's row count is known, rows weigh the files and, unless
    /// [numbered per file](Self::with_rows_numbered_per_file), number the table's rows
    /// across them; otherwise each file weighs one, and its rows are numbered from zero.
    pub fn plan_files(&self, files: Vec<TableFile>) -> VortexResult<PlanScan> {
        let projection = match &self.projection {
            Some(projection) => projection.bind(&self.dtype)?,
            None => BoundExpression::new_root(self.dtype.clone()),
        };
        let filter = self
            .filter
            .as_ref()
            .map(|filter| filter.bind(&self.dtype))
            .transpose()?;
        let rows_known = files.iter().all(|file| file.row_count.is_some());
        let mut weight_ends = Vec::with_capacity(files.len());
        let mut weight = 0u64;
        let files = files
            .into_iter()
            .map(|file| {
                let row_offset = (rows_known && !self.number_rows_per_file).then_some(weight);
                weight += if rows_known {
                    file.row_count.unwrap_or_default()
                } else {
                    1
                };
                weight_ends.push(weight);
                PlannedFile { file, row_offset }
            })
            .collect::<Vec<_>>();
        let units = u32::try_from(files.len())
            .map_err(|_| vortex_err!("a table scan has at most u32::MAX files"))?;
        let dtype = projection.dtype().clone();
        let scheduler = self
            .scheduler
            .clone()
            .unwrap_or_else(|| self.session.io_scheduler());
        let plan = FilesPlan {
            session: self.session.clone(),
            scheduler: Arc::clone(&scheduler),
            dtype: self.dtype.clone(),
            projection,
            filter,
            files,
            weight_ends,
            skip_unselective_dynamic: self.skip_unselective_dynamic,
        };
        Ok(PlanScan::new(
            dtype,
            WorkRange::new(None, Arc::new(plan), 0..units),
            scheduler,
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
        let scheduler = self
            .scheduler
            .clone()
            .unwrap_or_else(|| self.session.io_scheduler());
        Ok(
            ScanDriver::new(self.session.handle(), workers, self.ordered)
                .run_open(plan, scheduler, Ok),
        )
    }
}

/// One file of a planned table scan.
struct PlannedFile {
    file: TableFile,
    /// The table row of the file's first row, when the rows before it are known and row indices
    /// run across the table.
    row_offset: Option<u64>,
}

/// A table's files, one unit each, in table order.
struct FilesPlan {
    session: VortexSession,
    /// The scheduler every file of the scan registers with.
    scheduler: Arc<IoScheduler>,
    /// The table's row dtype, which every file must have.
    dtype: DType,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    files: Vec<PlannedFile>,
    /// The scan's weight up to the end of each file.
    weight_ends: Vec<u64>,
    skip_unselective_dynamic: bool,
}

impl FilesPlan {
    /// What a file continues into once its footer is read: its parts, unless its statistics
    /// rule out the filter.
    fn opened(&self, file: &PlannedFile) -> OpenedFile {
        let session = self.session.clone();
        let scheduler = Arc::clone(&self.scheduler);
        let dtype = self.dtype.clone();
        let projection = self.projection.clone();
        let filter = self.filter.clone();
        let row_offset = file.row_offset;
        let skip_unselective_dynamic = self.skip_unselective_dynamic;
        let path = Arc::clone(file.file.open.key());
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
            let mut scan = ScanBuilder::new(session, scan_file)
                .with_io_scheduler(scheduler)
                .with_projection(projection)
                .with_some_filter(filter)
                .with_skip_unselective_dynamic(skip_unselective_dynamic);
            if let Some(row_offset) = row_offset {
                scan = scan.with_row_offset(row_offset);
            }
            Ok(PlannerOutput::Expand(parts_range(Arc::new(
                scan.prepare()?,
            ))?))
        })
    }
}

impl UnitPlan for FilesPlan {
    fn planner(&self, unit: u32) -> Option<(WorkScope, Box<dyn Planner>)> {
        let planned = &self.files[unit as usize];
        let file = &planned.file;
        // Before a file is open only its row count, when known, can rule it out.
        if file.row_count == Some(0) {
            return None;
        }
        let identity = Arc::new(ObjectIdentity {
            location: Arc::clone(file.open.key()),
            version: file.byte_size.map(|size| Arc::from(size.to_string())),
            scope: Arc::from([]),
        });
        let spec = ObjectSpec::openable(identity, Arc::clone(&file.open), file.byte_size);
        let tail = file
            .byte_size
            .zip(file.footer_offset)
            .and_then(|(size, footer)| size.checked_sub(footer))
            .and_then(|tail| u32::try_from(tail).ok());
        let open = OpenFilePlanner::with_scheduler(
            &self.session,
            &self.scheduler,
            spec,
            tail,
            self.opened(planned),
        );
        let scope = WorkScope {
            file_ordinal: u64::from(unit),
            // The whole file, however many rows it has.
            rows: 0..file.row_count.unwrap_or(u64::MAX),
        };
        Some((
            scope,
            Box::new(OpenPlanner::new(open.object(), Box::new(open))),
        ))
    }

    fn weight(&self, units: Range<u32>) -> u64 {
        let end = |unit: u32| match unit.checked_sub(1) {
            Some(last) => self.weight_ends[last as usize],
            None => 0,
        };
        end(units.end) - end(units.start)
    }

    fn expands(&self) -> bool {
        true
    }
}
