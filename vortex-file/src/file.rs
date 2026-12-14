// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the [`VortexFile`] struct, which represents a Vortex file on disk or in memory.
//!
//! The `VortexFile` provides methods for accessing file metadata, creating segment sources for reading
//! data from the file, and initiating scans to read the file's contents into memory as Vortex arrays.

use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_layout::LayoutReader;
use vortex_layout::layouts::file_stats::AggregateStats;
use vortex_layout::layouts::file_stats::is_variant_stats_leaf;
use vortex_layout::lowering::eval_plan_expression_stats;
use vortex_layout::lowering::eval_plan_file_pruning;
use vortex_layout::lowering::extract_direct_field_path;
use vortex_layout::scan::layout::LayoutReaderDataSource;
use vortex_layout::scan::metrics::ScanUsage;
use vortex_layout::scan::scan_builder::ScanBuilder;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::scan::v2::ScanFile;
use vortex_layout::segments::SegmentSource;
use vortex_layout::segments::UsageSegmentSource;
use vortex_scan::DataSourceRef;
use vortex_scan::prepare::ScanCache;
use vortex_scan::prepare::SegmentLocation;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::FileStatistics;
use crate::footer::Footer;
use crate::pruning::is_falsified_by_file_stats;
use crate::source::FileDataSource;
use crate::v2::FileStatsLayoutReader;

/// Represents a Vortex file, providing access to its metadata and content.
///
/// A `VortexFile` is created by opening a Vortex file using [`VortexOpenOptions`](crate::VortexOpenOptions).
/// It provides methods for accessing file metadata (such as row count, data type, and statistics)
/// and for initiating scans to read the file's contents.
#[derive(Clone)]
pub struct VortexFile {
    /// The footer of the Vortex file, containing metadata and layout information.
    footer: Footer,
    /// The segment source used to read segments from this file.
    segment_source: Arc<dyn SegmentSource>,
    /// The Vortex session used to open this file.
    session: VortexSession,
    /// User-defined metadata values resolved for this file open.
    metadata: Arc<HashMap<String, ByteBuffer>>,
    /// None id LayoutReader caching is turned off
    layout_reader_cache: Option<OnceLock<Arc<dyn LayoutReader>>>,
    /// None if V2 scan caching is turned off
    scan_cache: Option<FileScanCache>,
    /// Resource usage that segment reads and scans of this handle add to.
    usage: Option<Arc<ScanUsage>>,
}

/// What repeated V2 scans of a file share: its segment locations, read from the footer once, and
/// the plan state derived from them.
#[derive(Clone)]
struct FileScanCache {
    locations: Arc<[SegmentLocation]>,
    plans: ScanCache,
}

fn layout_reader(
    segment_source: Arc<dyn SegmentSource>,
    footer: &Footer,
    session: &VortexSession,
) -> VortexResult<Arc<dyn LayoutReader>> {
    let root_reader = footer
        .layout()
        // TODO(ngates): we may want to allow the user pass in a name here?
        .new_reader("".into(), segment_source, session, &Default::default())?;

    Ok(if let Some(stats) = footer.statistics().cloned() {
        Arc::new(FileStatsLayoutReader::new(
            root_reader,
            stats,
            session.clone(),
        ))
    } else {
        root_reader
    })
}

impl VortexFile {
    /// Creates a new `VortexFile` from the given footer, segment source, and session.
    pub fn new(
        footer: Footer,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            footer,
            segment_source,
            session,
            metadata: Arc::new(HashMap::new()),
            layout_reader_cache: None,
            scan_cache: None,
            usage: None,
        }
    }

    pub(crate) fn with_metadata(mut self, metadata: Arc<HashMap<String, ByteBuffer>>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Enable layout reader and V2 scan caching.
    ///
    /// Repeated calls to [`layout_reader`](Self::layout_reader), [`scan`](Self::scan), and
    /// [`data_source`](Self::data_source) will share the same reader tree. Repeated V2 scans of
    /// [`scan_file`](Self::scan_file) will share its segment locations and a [`ScanCache`].
    pub fn with_caching(self) -> Self {
        let scan_cache = FileScanCache {
            locations: self.footer.segment_locations(),
            plans: ScanCache::default(),
        };
        Self {
            footer: self.footer,
            segment_source: self.segment_source,
            session: self.session,
            metadata: self.metadata,
            layout_reader_cache: Some(OnceLock::new()),
            scan_cache: Some(scan_cache),
            usage: self.usage,
        }
    }

    /// Returns a reference to the file's footer, which contains metadata and layout information.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// Returns the number of rows in the file.
    pub fn row_count(&self) -> u64 {
        self.footer.row_count()
    }

    /// Returns the data type of the file's contents.
    pub fn dtype(&self) -> &DType {
        self.footer.dtype()
    }

    /// Returns the file's statistics, if available.
    ///
    /// Statistics can be used for query optimization and data exploration.
    pub fn file_stats(&self) -> Option<&FileStatistics> {
        self.footer.statistics()
    }

    /// The user-defined metadata segments loaded for this file.
    pub(crate) fn metadata(&self) -> &Arc<HashMap<String, ByteBuffer>> {
        &self.metadata
    }

    /// Returns the user-defined metadata segments loaded for this file.
    ///
    /// Metadata is only loaded when requested during open. Iteration order is unspecified.
    pub fn metadata_segments(&self) -> impl Iterator<Item = (&str, &ByteBuffer)> {
        self.metadata
            .iter()
            .map(|(key, metadata)| (key.as_str(), metadata))
    }

    /// Returns the loaded user-defined metadata segment for the given key.
    ///
    /// Returns `None` when the key is absent or metadata was not loaded.
    pub fn metadata_segment(&self, key: &str) -> Option<&ByteBuffer> {
        self.metadata.get(key)
    }

    /// Create a new segment source for reading from the file.
    ///
    /// This may spawn a background I/O driver that will exit when the returned segment source
    /// is dropped.
    pub fn segment_source(&self) -> Arc<dyn SegmentSource> {
        Arc::clone(&self.segment_source)
    }

    /// Replace the segment source used by this file.
    ///
    /// Any cached layout reader or V2 scan state is cleared so that subsequent scans read from
    /// the replacement source. Usage from [`Self::with_usage`] is cleared too, because the
    /// replacement source does not count reads.
    pub fn with_segment_source(mut self, segment_source: Arc<dyn SegmentSource>) -> Self {
        self.segment_source = segment_source;
        self.usage = None;
        if self.layout_reader_cache.is_some() {
            self.layout_reader_cache = Some(OnceLock::new());
        }
        if let Some(cache) = &mut self.scan_cache {
            cache.plans = ScanCache::default();
        }
        self
    }

    /// Returns a handle on this file whose segment reads and scans add to `usage`.
    ///
    /// The handle shares the footer and the inner segment source, so deriving it reads nothing.
    /// It counts every segment read above the current segment source, so apply it after any
    /// caching wrapper: reads that a cache serves then count too.
    pub fn with_usage(self, usage: Arc<ScanUsage>) -> Self {
        let source = UsageSegmentSource::new(self.segment_source(), Arc::clone(&usage));
        let mut file = self.with_segment_source(Arc::new(source));
        file.usage = Some(usage);
        file
    }

    /// Returns a reference to the Vortex session used to open this file.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Create a new layout reader for the file.
    ///
    /// Wraps the root layout in a [`FileStatsLayoutReader`] if file stats are available.
    pub fn layout_reader(&self) -> VortexResult<Arc<dyn LayoutReader>> {
        match &self.layout_reader_cache {
            None => layout_reader(
                Arc::clone(&self.segment_source),
                &self.footer,
                &self.session,
            ),
            Some(reader) => {
                // get_or_try_init is unstable
                if let Some(val) = reader.get() {
                    Ok(Arc::clone(val))
                } else {
                    let inner = layout_reader(
                        Arc::clone(&self.segment_source),
                        &self.footer,
                        &self.session,
                    )?;
                    Ok(if let Err(val) = reader.set(Arc::clone(&inner)) {
                        val
                    } else {
                        inner
                    })
                }
            }
        }
    }

    /// Create a [`DataSource`](vortex_scan::DataSource) from this file for scanning.
    ///
    /// Wraps the file's layout reader with [`FileStatsLayoutReader`] (when file-level
    /// statistics are available) and [`LayoutReaderDataSource`]. Stored footer aggregates are
    /// available through the source statistics methods without reading payloads.
    pub fn data_source(&self) -> VortexResult<DataSourceRef> {
        let reader = self.layout_reader()?;

        Ok(Arc::new(FileDataSource::new(
            LayoutReaderDataSource::new(reader, self.session.clone()),
            self.file_stats().cloned(),
        )))
    }

    /// Initiate a scan of the file, returning a builder for projection, filtering, selection, and
    /// execution options.
    pub fn scan(&self) -> VortexResult<ScanBuilder<ArrayRef>> {
        Ok(
            ScanBuilder::new(self.session.clone(), self.layout_reader()?)
                .with_some_usage(self.usage.clone()),
        )
    }

    /// The parts of this file the planner-driven scan executor reads through: its root layout,
    /// where each of its segments lives, and its segment source.
    ///
    /// Pass this to [`vortex_layout::scan::v2::ScanBuilder::new`] to build a V2 scan explicitly.
    /// With [caching](Self::with_caching), every returned [`ScanFile`] shares one [`ScanCache`].
    pub fn scan_file(&self) -> ScanFile {
        let (locations, cache) = match &self.scan_cache {
            Some(cache) => (Arc::clone(&cache.locations), Some(cache.plans.clone())),
            None => (self.footer.segment_locations(), None),
        };
        ScanFile {
            layout: Arc::clone(self.footer.layout()),
            locations,
            segments: Arc::clone(&self.segment_source),
            cache,
        }
    }

    /// Resolves available file-level aggregate statistics for `expr` (bound to this file's logical
    /// [`DType`]).
    ///
    /// Uses footer [`FileStatistics`] with zero extra I/O when `expr` is a direct field path
    /// present in the footer, except that Variant fields can have additional zone-only aggregates.
    /// For those and other expressions, evaluates `expr` through the scan plan optimizer over
    /// `vortex.zoned` / `vortex.zoned.v2` zone maps (preferring single-zone whole-column maps).
    ///
    /// Returns `Ok(None)` when `expr` cannot be answered from file-level statistics alone.
    pub async fn expression_stats(
        &self,
        expr: &BoundExpression,
    ) -> VortexResult<Option<AggregateStats>> {
        self.expression_stats_for_range(expr, 0..self.row_count())
            .await
    }

    /// For a partial range, return only conservative bounds from the zones that overlap it.
    /// Zones may extend beyond the requested rows, so the bounds are always inexact.
    pub async fn expression_stats_for_range(
        &self,
        expr: &BoundExpression,
        rows: Range<u64>,
    ) -> VortexResult<Option<AggregateStats>> {
        vortex_ensure!(
            rows.start <= rows.end && rows.end <= self.row_count(),
            "Invalid row range {rows:?} for {} rows",
            self.row_count()
        );
        vortex_ensure!(
            expr.is_root_bound_to(self.dtype()),
            "Expression for file statistics is bound to a different dtype"
        );
        if rows.is_empty() {
            return Ok(None);
        }
        let mut footer = AggregateStats::default();
        if rows == (0..self.row_count())
            && let Some(stats) = self.footer.statistics()
            && let Some(path) = extract_direct_field_path(expr)
            && let Some((aggs, stats_dtype)) = stats.get_by_path(&path)
            && !aggs.is_empty()
            && stats_dtype.as_nullable() == expr.dtype().as_nullable()
        {
            if !is_variant_stats_leaf(stats_dtype) {
                return Ok(Some(aggs.clone()));
            }
            // A Variant or list of Variants can have NullCount in the footer
            // and First or Last in zone maps. Preserve both sources.
            footer = aggs.clone();
        }
        let zones = eval_plan_expression_stats(
            self.footer.layout(),
            expr,
            rows,
            &self.segment_source,
            &self.session,
        )
        .await?;
        if footer.is_empty() {
            return Ok(zones);
        }
        if let Some(zones) = zones {
            footer.extend_missing(&zones);
        }
        Ok(Some(footer))
    }

    /// Returns `true` if file-level statistics prove the expression cannot
    /// match any rows in this file.
    ///
    /// Row-count-aware pruning predicates are evaluated with the file's total
    /// row count as their scope.
    pub fn can_prune(&self, filter: &Expression) -> VortexResult<bool> {
        let Some(stats) = self.footer.statistics() else {
            return Ok(false);
        };

        is_falsified_by_file_stats(
            &filter.bind(self.footer.dtype())?,
            self.footer.row_count(),
            stats,
            &self.session,
        )
    }

    /// Returns whether file statistics rule out a predicate already bound to this file's dtype.
    /// This does not construct a layout reader or read data segments.
    pub fn can_prune_bound(&self, filter: &BoundExpression) -> VortexResult<bool> {
        vortex_ensure!(
            filter.is_root_bound_to(self.dtype()),
            "File pruning predicate is bound to a different dtype"
        );
        let Some(stats) = self.footer.statistics() else {
            return Ok(false);
        };
        is_falsified_by_file_stats(filter, self.row_count(), stats, &self.session)
    }

    /// Like [`Self::can_prune_bound`], also checking whole-column (single-zone) zone maps in
    /// `vortex.zoned` / `vortex.zoned.v2` via the scan plan optimizer without reading fine-grained
    /// zone tables or data segments.
    pub async fn can_prune_bound_async(&self, filter: &BoundExpression) -> VortexResult<bool> {
        vortex_ensure!(
            filter.is_root_bound_to(self.dtype()),
            "File pruning predicate is bound to a different dtype"
        );
        if self.row_count() == 0 {
            return Ok(true);
        }
        if self.can_prune_bound(filter)? {
            return Ok(true);
        }
        eval_plan_file_pruning(
            self.footer.layout(),
            filter,
            &self.segment_source,
            &self.session,
        )
        .await
    }

    /// Return the file's natural row splits as root-coordinate ranges.
    ///
    /// These are the ranges that the default [`SplitBy`] would use for an all-fields scan.
    pub fn splits(&self) -> VortexResult<Vec<Range<u64>>> {
        self.splits_for(&[FieldMask::All])
    }

    /// Return the natural row splits of the fields in `field_mask` as root-coordinate ranges.
    ///
    /// These are the ranges that the default [`SplitBy`] would use for a scan of those fields. Only
    /// the layouts of the selected fields are read, so this is much cheaper than [`Self::splits`]
    /// for a scan of a few columns of a wide file.
    pub fn splits_for(&self, field_mask: &[FieldMask]) -> VortexResult<Vec<Range<u64>>> {
        let reader = self.layout_reader()?;
        Ok(SplitBy::default()
            .splits(reader.as_ref(), &(0..reader.row_count()), field_mask)?
            .into_iter()
            .tuple_windows()
            .map(|(start, end)| start..end)
            .collect())
    }
}
