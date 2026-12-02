// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `vortex_table_scan`: one V2 scan over a set of files, as a table format built on Vortex scans
//! its table.
//!
//! `read_vortex` is DuckDB's multi-file function: DuckDB hands it one file at a time, so each
//! file is its own scan and each thread a worker of the file it is on. Here the files are the
//! units of one scan, planned by `vortex-table`: a worker that claims a file opens it and expands
//! it into its parts, which other workers may take. Each DuckDB thread runs one worker for the
//! whole scan, stealing across files, and no file is opened before a worker claims it.
//!
//! Binding reads only the first file's footer, for the table's columns. The other files are
//! opened by the workers that claim them, and must have the same dtype.

use std::fmt;
use std::sync::Arc;

use futures::FutureExt;
use futures::future;
use futures::future::BoxFuture;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::multi::parse_uri_or_path;
use vortex::io::CoalesceConfig;
use vortex::io::FileSystemOpenable;
use vortex::io::Openable;
use vortex::io::VortexReadAt;
use vortex::io::session::IoSchedulerSessionExt;
use vortex_table::TableFile;
use vortex_table::TableScan;

use crate::SESSION;
use crate::duckdb::BindResultRef;
use crate::duckdb::DataChunkRef;
use crate::duckdb::TableInitInput;
use crate::exporter::ConversionCache;
use crate::file_reader::ReadLimits;
use crate::file_reader::ReaderScan;
use crate::file_reader::V2Reads;
use crate::file_reader::V2Scan;
use crate::file_reader::reader_bind;
use crate::file_reader::reader_open;
use crate::file_reader::resolve_filesystem;
use crate::file_reader::scan_split;
use crate::native_io::Waiting;
use crate::table_function::BindState;
use crate::table_function::GlobalState;
use crate::table_function::LocalState;
use crate::table_function::init_global;
use crate::table_function::init_local;

/// Rows DuckDB gives one thread, for the thread count of a scan of unknown parts.
const ROWS_PER_THREAD: u64 = 122_880;

/// Conversions a thread's cache may hold before it drops them, between batches. A file scan's
/// cache lives as long as the file; a table scan's thread crosses files, so its cache is bounded
/// instead.
const MAX_CACHED_CONVERSIONS: usize = 256;

/// The bind state of a table scan: the scan's columns and pushdowns, and its files.
#[derive(Clone)]
pub(crate) struct TableBindState {
    pub bind: BindState,
    /// The table's files as DuckDB names them, in table order.
    paths: Vec<Arc<str>>,
    /// The limits on reads of the first file, which stand for every file.
    limits: ReadLimits,
}

impl TableBindState {
    /// The number of files in the table.
    pub(crate) fn file_count(&self) -> u64 {
        self.paths.len() as u64
    }
}

/// Binds a scan of the files at `paths`, in table order, adding the first file's columns to
/// `result`. Reads only the first file's footer.
pub(crate) fn table_scan_bind(
    paths: Vec<String>,
    result: &mut BindResultRef,
) -> VortexResult<TableBindState> {
    let first = paths
        .first()
        .ok_or_else(|| vortex_err!("vortex_table_scan has no files to scan"))?;
    let first = reader_open(first)?;
    let bind = reader_bind(&first, result)?;
    Ok(TableBindState {
        bind,
        paths: paths.into_iter().map(Arc::from).collect(),
        limits: first.read_limits(),
    })
}

/// The global state of a table scan: its one opened V2 scan.
pub(crate) struct TableGlobalState {
    global: GlobalState,
    scan: V2Scan,
    max_threads: u64,
}

impl TableGlobalState {
    /// The threads that can scan the table at once.
    pub(crate) fn max_threads(&self) -> u64 {
        self.max_threads
    }

    /// The percentage of the scan's known units that threads have claimed.
    pub(crate) fn progress(&self) -> f64 {
        self.scan.progress()
    }
}

/// Plans and opens the table's scan with the projection and filter DuckDB pushed down. Opens no
/// file.
pub(crate) fn table_scan_init_global(
    table: &TableBindState,
    init_input: &TableInitInput,
) -> VortexResult<TableGlobalState> {
    let global = init_global(init_input, true)?;
    let mut scan = TableScan::new(SESSION.clone(), table.bind.dtype.clone())
        .with_bound_projection(global.projection.clone())
        .with_ordered(false);
    if let Some(filter) = &global.filter.filter {
        scan = scan.with_bound_filter(filter.clone());
    }
    let (scan, reads, opener) = match &global.native_io {
        Some(io) => (
            scan.with_io_scheduler(Arc::clone(io.scheduler())),
            V2Reads::Native,
            PathOpener::DuckDb,
        ),
        None => (
            scan,
            V2Reads::Stream(SESSION.io_scheduler()),
            PathOpener::Vortex,
        ),
    };
    let files = table
        .paths
        .iter()
        .map(|path| {
            let file = TablePathFile::new(Arc::clone(path), opener, table.limits)?;
            Ok(TableFile::unopened(Arc::new(file)))
        })
        .collect::<VortexResult<Vec<_>>>()?;
    let scan = V2Scan::open(scan.plan_files(files)?, reads)?;
    // A file expands into parts that threads share, so the files do not bound the threads.
    let rows = table
        .bind
        .first_file_row_count
        .saturating_mul(table.file_count());
    let max_threads = rows
        .div_ceil(ROWS_PER_THREAD)
        .max(table.file_count())
        .max(1);
    Ok(TableGlobalState {
        global,
        scan,
        max_threads,
    })
}

/// A thread's state: its worker of the table's scan, kept across files.
pub(crate) struct TableLocalState {
    local: LocalState,
    cache: ConversionCache,
}

/// A thread's worker of the table's scan. Reads nothing.
pub(crate) fn table_scan_init_local(
    table: &TableBindState,
    global: &TableGlobalState,
) -> TableLocalState {
    let mut local = init_local(&table.bind, &global.global);
    local.split = Some(global.scan.split());
    TableLocalState {
        local,
        cache: ConversionCache::default(),
    }
}

/// Scans the next chunk of the thread's worker.
pub(crate) fn table_scan_scan(
    global: &TableGlobalState,
    local: &mut TableLocalState,
    chunk: &mut DataChunkRef,
    waiting: Waiting<'_>,
) -> VortexResult<ReaderScan> {
    let TableLocalState { local, cache } = local;
    let between_batches = local.exporter.is_none() && local.pending.is_empty();
    if between_batches && cache.len() > MAX_CACHED_CONVERSIONS {
        cache.clear();
    }
    scan_split(&global.global, local, cache, chunk, waiting)
}

/// How a table scan's file is opened.
#[derive(Clone, Copy, Debug)]
enum PathOpener {
    /// Through Vortex's file system for the path's scheme, when `IoStream` performs the reads.
    Vortex,
    /// Never: DuckDB's file system reads the path, when the reads run as DuckDB tasks.
    DuckDb,
}

/// A file of the table, keyed by the path DuckDB names it by, which is the location DuckDB's
/// file system reads.
struct TablePathFile {
    path: Arc<str>,
    open: Option<FileSystemOpenable>,
    limits: ReadLimits,
}

impl TablePathFile {
    fn new(path: Arc<str>, opener: PathOpener, limits: ReadLimits) -> VortexResult<Self> {
        let open = match opener {
            PathOpener::Vortex => {
                let (fs, fs_path) = resolve_filesystem(&parse_uri_or_path(&path)?)?;
                Some(FileSystemOpenable::new(fs, fs_path))
            }
            PathOpener::DuckDb => None,
        };
        Ok(Self { path, open, limits })
    }
}

impl fmt::Debug for TablePathFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TablePathFile").field(&self.path).finish()
    }
}

impl Openable for TablePathFile {
    fn key(&self) -> &Arc<str> {
        &self.path
    }

    fn open(&self) -> BoxFuture<'static, VortexResult<Arc<dyn VortexReadAt>>> {
        match &self.open {
            Some(open) => open.open(),
            None => {
                let path = Arc::clone(&self.path);
                future::ready(Err(vortex_err!(
                    "{path} is read through DuckDB's file system only"
                )))
                .boxed()
            }
        }
    }

    fn concurrency(&self) -> usize {
        self.limits.concurrency
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.limits.coalesce
    }
}
