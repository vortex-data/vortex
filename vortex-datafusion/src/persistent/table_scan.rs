// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! One table-wide V2 scan per execution of an unordered file scan.
//!
//! The partitions of an unordered file scan take unopened files and byte ranges from each other,
//! but a range, once opened, is read by its partition alone, so a query ends with a few
//! partitions finishing large ranges. A [`SharedTableScan`] shares one level down: the first range
//! an execution opens builds one Vortex scan over every file of the scan configuration, and every
//! later open joins it as another worker until it is exhausted, or returns nothing. The workers
//! steal units across every file until the scan ends.
//!
//! A later open joins while any claimed file may still expand into parts, not only while units
//! are unclaimed: the scan's first units are its files, which the first workers claim at once,
//! so a partition that waited only for unclaimed units would find none until those files' footers
//! are read, and leave the table to a few workers.

use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use datafusion_common::Result as DFResult;
use datafusion_common::exec_datafusion_err;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_plan::metrics::Count;
use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::stream;
use object_store::path::Path;
use parking_lot::Mutex;
use tokio::sync::OnceCell;
use vortex::dtype::DType;
use vortex::expr::BoundExpression;
use vortex::file::Footer;
use vortex::file::OpenOptionsSessionExt;
use vortex::io::InstrumentedReadAt;
use vortex::io::ReadAtOpenable;
use vortex::io::VortexReadAt;
use vortex::metrics::Label;
use vortex::metrics::MetricsRegistry;
use vortex::scan::DataSourceScan;
use vortex::scan::ScanExec;
use vortex::session::VortexSession;
use vortex_table::TableFile;
use vortex_table::TableScan;
use vortex_utils::aliases::hash_map::HashMap;
use vortex_utils::aliases::hash_set::HashSet;

use crate::VortexAccessPlan;
use crate::metrics::PATH_LABEL;
use crate::persistent::cache::CacheScope;
use crate::persistent::cache::CachedVortexMetadata;
use crate::persistent::reader::VortexReaderFactory;

/// Footers read at once when the first open of an execution checks every file's dtype.
const FOOTER_READS: usize = 16;

/// The [`SharedTableScan`] of the current execution of each file scan configuration.
#[derive(Default)]
pub(crate) struct SharedTableScans {
    /// Keyed by the address of the [`FileScanConfig`], which is fixed for the life of the
    /// `DataSourceExec` that owns it.
    executions: Mutex<HashMap<usize, Arc<SharedTableScan>>>,
}

impl SharedTableScans {
    /// The shared scan of the execution in which `partition` of `config` is being opened, or
    /// `None` when `config`'s files cannot be scanned as one table.
    ///
    /// DataFusion opens each partition once per execution, so a partition the current execution
    /// has already admitted starts the next one. This assumes two executions of one plan never
    /// run at once, which DataFusion's own per-execution sibling state also assumes.
    pub(crate) fn execution(
        &self,
        config: &FileScanConfig,
        partition: usize,
    ) -> Option<Arc<SharedTableScan>> {
        let key = ptr::from_ref(config).addr();
        let mut executions = self.executions.lock();
        if let Some(execution) = executions.get(&key)
            && execution.admit(partition)
        {
            return Some(Arc::clone(execution));
        }
        let execution = Arc::new(SharedTableScan::try_new(config)?);
        execution.admit(partition);
        executions.insert(key, Arc::clone(&execution));
        Some(execution)
    }
}

/// One execution's table-wide scan, shared by the openers of all its partitions.
pub(crate) struct SharedTableScan {
    /// Every file of the configuration once, in configuration order.
    files: Vec<PartitionedFile>,
    /// The partitions opened in this execution.
    partitions: Mutex<HashSet<usize>>,
    /// The scan, or `None` when the files' dtypes differ and each range is scanned on its own.
    scan: OnceCell<Option<ScanExec>>,
}

impl SharedTableScan {
    /// The files of `config`, when every one is read whole, without an access plan.
    fn try_new(config: &FileScanConfig) -> Option<Self> {
        let mut files: Vec<PartitionedFile> = Vec::new();
        let mut ranges: HashMap<Path, Vec<Option<Range<i64>>>> = HashMap::default();
        for file in config.file_groups.iter().flat_map(|group| group.iter()) {
            if file.extensions.get::<VortexAccessPlan>().is_some() {
                return None;
            }
            let range = file.range.as_ref().map(|range| range.start..range.end);
            let file_ranges = ranges.entry(file.object_meta.location.clone()).or_default();
            if file_ranges.is_empty() {
                let mut whole = file.clone();
                whole.range = None;
                files.push(whole);
            }
            file_ranges.push(range);
        }
        files
            .iter()
            .all(|file| {
                covers_whole_file(&ranges[&file.object_meta.location], file.object_meta.size)
            })
            .then(|| Self {
                files,
                partitions: Mutex::default(),
                scan: OnceCell::new(),
            })
    }

    /// Whether `partition` is new to this execution, recording it.
    fn admit(&self, partition: usize) -> bool {
        self.partitions.lock().insert(partition)
    }

    /// Whether `location` is one of the configuration's files, so its open may join the scan.
    pub(crate) fn includes(&self, location: &Path) -> bool {
        self.files
            .iter()
            .any(|file| &file.object_meta.location == location)
    }

    /// Whether the execution's scan is open and exhausted, so a later open has nothing to join.
    pub(crate) fn is_exhausted(&self) -> bool {
        matches!(self.scan.get(), Some(Some(scan)) if scan.is_exhausted())
    }

    /// The execution's scan, built from `build` by the first caller, or `None` when its files
    /// are scanned range by range.
    pub(crate) fn scan(
        self: &Arc<Self>,
        build: TableScanBuild,
    ) -> BoxFuture<'static, DFResult<Option<ScanExec>>> {
        let this = Arc::clone(self);
        async move {
            this.scan
                .get_or_try_init(|| build.build(this.files.clone()))
                .await
                .cloned()
        }
        .boxed()
    }
}

/// Whether `ranges` of one file, `None` for the whole file, read each of its `size` bytes once.
fn covers_whole_file(ranges: &[Option<Range<i64>>], size: u64) -> bool {
    let Some(mut ranges) = ranges.iter().cloned().collect::<Option<Vec<_>>>() else {
        return ranges.len() == 1;
    };
    ranges.sort_unstable_by_key(|range| range.start);
    let mut end = 0;
    for range in ranges {
        if range.start != end {
            return false;
        }
        end = range.end;
    }
    u64::try_from(end).is_ok_and(|end| end == size)
}

/// What the first open of an execution builds the table-wide scan from: its file's dtype, and
/// the projection and filter it bound to that dtype.
pub(crate) struct TableScanBuild {
    pub session: VortexSession,
    pub reader_factory: Arc<dyn VortexReaderFactory>,
    pub file_metadata_cache: Option<Arc<FileMetadataCache>>,
    /// The reader scope the metadata cache's entries must match.
    pub cache_scope: CacheScope,
    pub metrics_registry: Arc<dyn MetricsRegistry>,
    pub dtype: DType,
    pub projection: BoundExpression,
    pub filter: Option<BoundExpression>,
    /// Counts the table scans built.
    pub built: Count,
}

impl TableScanBuild {
    /// The scan of `files`, or `None` when one of them has another dtype.
    async fn build(self, files: Vec<PartitionedFile>) -> DFResult<Option<ScanExec>> {
        let footers = files
            .iter()
            .map(|file| self.footer(file))
            .collect::<Vec<_>>();
        let footers: Vec<Footer> = stream::iter(footers)
            .buffered(FOOTER_READS)
            .try_collect()
            .await?;
        if footers.iter().any(|footer| footer.dtype() != &self.dtype) {
            return Ok(None);
        }
        let table_files = files
            .iter()
            .zip(&footers)
            .map(|(file, footer)| {
                Ok(TableFile {
                    open: Arc::new(ReadAtOpenable::new(
                        file.path().to_string(),
                        self.reader(file)?,
                    )),
                    byte_size: Some(file.object_meta.size),
                    row_count: Some(footer.row_count()),
                    footer_offset: footer.segments_end(),
                })
            })
            .collect::<DFResult<Vec<_>>>()?;
        let mut scan = TableScan::new(self.session, self.dtype)
            .with_bound_projection(self.projection)
            .with_ordered(false)
            // A DataFusion row index is the row's position in its own file.
            .with_rows_numbered_per_file(true)
            // Dynamic filters are pushed down inexactly: the operator that produces one applies
            // it again.
            .with_skip_unselective_dynamic(true);
        if let Some(filter) = self.filter {
            scan = scan.with_bound_filter(filter);
        }
        let plan = scan
            .plan_files(table_files)
            .map_err(|e| exec_datafusion_err!("Failed to plan the table scan: {e}"))?;
        let scan = Box::new(plan)
            .open()
            .map_err(|e| exec_datafusion_err!("Failed to open the table scan: {e}"))?;
        self.built.add(1);
        Ok(Some(scan))
    }

    /// The footer of `file`, from the metadata cache or read and then cached.
    fn footer(&self, file: &PartitionedFile) -> BoxFuture<'static, DFResult<Footer>> {
        let cached = self
            .file_metadata_cache
            .as_ref()
            .and_then(|cache| cache.get(file.path()))
            .filter(|entry| entry.is_valid_for(&file.object_meta))
            .and_then(|entry| {
                entry
                    .file_metadata
                    .as_any()
                    .downcast_ref::<CachedVortexMetadata>()
                    .filter(|metadata| metadata.matches_scope(&self.cache_scope))
                    .map(|metadata| metadata.footer().clone())
            });
        if let Some(footer) = cached {
            return future::ready(Ok(footer)).boxed();
        }
        let reader = match self.reader(file) {
            Ok(reader) => reader,
            Err(error) => return future::ready(Err(error)).boxed(),
        };
        let open = self
            .session
            .open_options()
            .with_file_size(file.object_meta.size)
            .open_read(reader);
        let cache = self.file_metadata_cache.clone();
        let cache_scope = self.cache_scope.clone();
        let object_meta = file.object_meta.clone();
        async move {
            let vxf = open.await.map_err(|e| {
                exec_datafusion_err!("Failed to open Vortex file {}: {e}", object_meta.location)
            })?;
            if let Some(cache) = cache {
                cache.put(
                    &object_meta.location,
                    CachedFileMetadataEntry::new(
                        object_meta.clone(),
                        Arc::new(CachedVortexMetadata::new(&vxf, cache_scope)),
                    ),
                );
            }
            Ok(vxf.footer().clone())
        }
        .boxed()
    }

    fn reader(&self, file: &PartitionedFile) -> DFResult<Arc<dyn VortexReadAt>> {
        let reader = self.reader_factory.create_reader(file, &self.session)?;
        Ok(Arc::new(InstrumentedReadAt::new_with_labels(
            reader,
            self.metrics_registry.as_ref(),
            [Label::new(PATH_LABEL, file.path().to_string())],
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::covers_whole_file;

    #[test]
    fn whole_file_coverage() {
        assert!(covers_whole_file(&[None], 10));
        assert!(!covers_whole_file(&[None, None], 10));
        assert!(!covers_whole_file(&[None, Some(0..10)], 10));
        assert!(covers_whole_file(&[Some(5..10), Some(0..5)], 10));
        assert!(!covers_whole_file(&[Some(0..5)], 10));
        assert!(!covers_whole_file(&[Some(0..6), Some(5..10)], 10));
    }
}
