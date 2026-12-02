// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A table's files as a Scan API [`DataSource`], whose scan is one [`TableScan`].
//!
//! The scan is read by [`open`](vortex_scan::DataSourceScan::open)ing it: each stream of the
//! opened scan is a worker that steals units across every file of the table. It has no
//! partitions.

use std::sync::Arc;

use async_trait::async_trait;
use futures::TryStreamExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::stats::Precision;
use vortex_array::stats::StatsSet;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_file::OpenOptionsSessionExt;
use vortex_io::FileSystemOpenable;
use vortex_io::filesystem::FileSystemRef;
use vortex_scan::DataSource;
use vortex_scan::DataSourceScanRef;
use vortex_scan::ScanRequest;
use vortex_scan::selection::Selection;
use vortex_session::VortexSession;

use crate::TableFile;
use crate::TableScan;

/// A table's files, scanned as one [`TableScan`] whose reads go through the session's I/O
/// scheduler.
pub struct TableSource {
    session: VortexSession,
    dtype: DType,
    files: Vec<TableFile>,
    row_count: Precision<u64>,
}

impl TableSource {
    /// A source over `files`, in table order, whose rows are `dtype`.
    pub fn new(session: VortexSession, dtype: DType, files: Vec<TableFile>) -> Self {
        Self {
            session,
            dtype,
            files,
            row_count: Precision::Absent,
        }
    }

    /// The files of `fs` that match `glob`, in listing order. Reads only the first file's
    /// footer, for the table's dtype; every other file must have the same dtype.
    pub async fn from_glob(
        session: VortexSession,
        fs: FileSystemRef,
        glob: &str,
    ) -> VortexResult<Self> {
        let listings: Vec<_> = fs.glob(glob)?.try_collect().await?;
        let first = listings
            .first()
            .ok_or_else(|| vortex_err!("no files match {glob}"))?;
        let mut options = session.open_options();
        if let Some(size) = first.size {
            options = options.with_file_size(size);
        }
        let first = options.open(fs.open_read(&first.path).await?).await?;
        let dtype = first.dtype().clone();
        // The other files are not opened: estimate them as the first file's size.
        let row_count = match listings.len() {
            1 => Precision::Exact(first.row_count()),
            files => Precision::Inexact(first.row_count().saturating_mul(files as u64)),
        };
        let files = listings
            .into_iter()
            .map(|listing| TableFile {
                byte_size: listing.size,
                ..TableFile::unopened(Arc::new(FileSystemOpenable::new(
                    Arc::clone(&fs),
                    listing.path,
                )))
            })
            .collect();
        Ok(Self {
            row_count,
            ..Self::new(session, dtype, files)
        })
    }
}

#[async_trait]
impl DataSource for TableSource {
    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> Precision<u64> {
        self.row_count
    }

    fn byte_size(&self) -> Precision<u64> {
        self.files
            .iter()
            .map(|file| file.byte_size)
            .sum::<Option<u64>>()
            .map_or(Precision::Absent, Precision::Exact)
    }

    async fn scan(&self, request: ScanRequest) -> VortexResult<DataSourceScanRef> {
        if request.row_range.is_some()
            || request.partition_range.is_some()
            || !matches!(request.selection, Selection::All)
            || !matches!(request.partition_selection, Selection::All)
        {
            vortex_bail!("a table scan selects no rows or partitions");
        }
        let mut scan = TableScan::new(self.session.clone(), self.dtype.clone())
            .with_projection(request.projection)
            .with_ordered(request.ordered);
        if let Some(filter) = request.filter {
            scan = scan.with_filter(filter);
        }
        if let Some(limit) = request.limit {
            scan = scan.with_limit(limit);
        }
        Ok(Box::new(scan.plan_files(self.files.clone())?))
    }

    async fn field_statistics(&self, _field_path: &FieldPath) -> VortexResult<StatsSet> {
        Ok(StatsSet::default())
    }
}
