// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the [`VortexFile`] struct, which represents a Vortex file on disk or in memory.
//!
//! The `VortexFile` provides methods for accessing file metadata, creating segment sources for reading
//! data from the file, and initiating scans to read the file's contents into memory as Vortex arrays.

mod resident;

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
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_layout::LayoutReader;
use vortex_layout::SplitRange;
use vortex_layout::scan::layout::LayoutReaderDataSource;
use vortex_layout::scan::metrics::ScanUsage;
use vortex_layout::scan::scan_builder::ScanBuilder;
use vortex_layout::scan::split_by::SplitBy;
use vortex_layout::scan::v2::ScanFile;
use vortex_layout::segment_hints::SegmentHintCollector;
use vortex_layout::segment_hints::SegmentHintLimits;
use vortex_layout::segment_hints::SegmentHintRefusal;
use vortex_layout::segments::SegmentId;
use vortex_layout::segments::SegmentSource;
use vortex_layout::segments::UsageSegmentSource;
use vortex_scan::DataSourceRef;
use vortex_scan::prepare::ScanCache;
use vortex_scan::prepare::SegmentLocation;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::FileStatistics;
use crate::footer::Footer;
use crate::footer::SegmentSpec;
use crate::pruning::is_falsified_by_file_stats;
use crate::source::FileDataSource;
use crate::v2::FileStatsLayoutReader;

/// Result of advisory metadata-only range planning.
#[derive(Debug)]
pub enum SegmentHintPlan {
    /// Complete exact segment ranges; an empty vector is a successful empty plan.
    Ready(Vec<SegmentSpec>),
    /// Unsupported or over-budget planning, without partial ranges.
    Refused(SegmentHintRefusal),
}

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
    /// Optional wrapper applied to every root layout reader this file constructs.
    reader_layer: Option<ReaderLayer>,
    resident_splits: bool,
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

/// Wraps a file's root layout reader, for example to restrict which requests its scans accept.
pub type ReaderLayer = Arc<dyn Fn(Arc<dyn LayoutReader>) -> Arc<dyn LayoutReader> + Send + Sync>;

fn layout_reader(
    segment_source: Arc<dyn SegmentSource>,
    footer: &Footer,
    session: &VortexSession,
    reader_layer: Option<&ReaderLayer>,
    resident_splits: bool,
) -> VortexResult<Arc<dyn LayoutReader>> {
    let reader = root_layout_reader(segment_source, footer, session)?;
    let reader = match reader_layer {
        Some(layer) => layer(reader),
        None => reader,
    };
    Ok(if resident_splits {
        Arc::new(resident::ResidentReader(reader))
    } else {
        reader
    })
}

fn root_layout_reader(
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
            reader_layer: None,
            resident_splits: false,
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
            reader_layer: self.reader_layer,
            resident_splits: self.resident_splits,
        }
    }

    /// Prepare splits inline when the caller has made the file's scan data resident.
    pub fn with_resident_splits(mut self) -> Self {
        self.resident_splits = true;
        if self.layout_reader_cache.is_some() {
            self.layout_reader_cache = Some(OnceLock::new());
        }
        self
    }

    /// Wrap every root layout reader this file constructs, including those behind
    /// [`layout_reader`](Self::layout_reader), [`scan`](Self::scan) and
    /// [`data_source`](Self::data_source). Layers compose: a later layer wraps the reader the
    /// earlier ones produced, so adding one never removes a restriction installed before it.
    /// Clears a cached reader.
    pub fn with_reader_layer(mut self, layer: ReaderLayer) -> Self {
        self.reader_layer = Some(match self.reader_layer.take() {
            Some(inner) => Arc::new(move |reader| layer(inner(reader))),
            None => layer,
        });
        if self.layout_reader_cache.is_some() {
            self.layout_reader_cache = Some(OnceLock::new());
        }
        self
    }

    /// Returns a reference to the file's footer, which contains metadata and layout information.
    pub fn footer(&self) -> &Footer {
        &self.footer
    }

    /// Plan exact encoded segments on this retained file, without opening a path or reading data.
    ///
    /// Ranges are sorted and deduplicated; no gaps are widened. Flat segments can include rows
    /// outside `row_range`. Masks follow layout split semantics: empty selects no fields (struct
    /// validity may still be needed), All selects every field, duplicate masks are harmless.
    /// Zoned layouts visit only data, without claiming zone-map pruning. Empty zone maps and
    /// unknown-aggregate fallbacks refuse hints because their readers construct data eagerly.
    /// Refusals contain no partial ranges and are advisory: callers may continue normal demand
    /// execution.
    pub fn segment_hints(
        &self,
        fields: &[FieldMask],
        row_range: Range<u64>,
        limits: SegmentHintLimits,
    ) -> VortexResult<SegmentHintPlan> {
        let range = SplitRange::root(row_range)?;
        SegmentHintCollector::check_range(&range, self.row_count())?;
        let map = self.footer.segment_map();
        let mut resolve = |id: SegmentId| {
            let spec = map
                .get(*id as usize)
                .ok_or_else(|| vortex_err!("Invalid segment hint ID: {id}"))?;
            spec.offset
                .checked_add(u64::from(spec.length))
                .ok_or_else(|| vortex_err!("Segment hint byte offset overflow"))?;
            Ok(u64::from(spec.length))
        };
        let mut hints = SegmentHintCollector::new(limits, &mut resolve);
        let result = hints.validate_fields(self.dtype(), fields).and_then(|()| {
            if range.is_empty() {
                return Ok(());
            }
            hints.visit(|hints| {
                if !self.footer.layout().dyn_supports_segment_hints() {
                    hints.refuse(SegmentHintRefusal::UnsupportedLayout)?;
                }
                hints.reserve_child_slots(self.footer.layout().nchildren())?;
                self.layout_reader()?
                    .register_segment_hints(fields, &range, hints)
            })
        });
        if let Some(reason) = hints.refusal() {
            return Ok(SegmentHintPlan::Refused(reason));
        }
        result?;
        let ids = hints
            .finish()
            .map_err(|reason| vortex_err!("Unexpected segment hint refusal: {reason:?}"))?;
        let mut ranges: Vec<_> = ids.into_iter().map(|id| map[*id as usize]).collect();
        ranges.sort_unstable_by_key(|spec| (spec.offset, spec.length, spec.alignment.exponent()));
        ranges.dedup_by_key(|spec| (spec.offset, spec.length, spec.alignment.exponent()));
        Ok(SegmentHintPlan::Ready(ranges))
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
        self.resident_splits = false;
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
        let resident_splits = self.resident_splits;
        let mut file = self.with_segment_source(Arc::new(source));
        file.resident_splits = resident_splits;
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
                self.reader_layer.as_ref(),
                self.resident_splits,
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
                        self.reader_layer.as_ref(),
                        self.resident_splits,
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

#[cfg(test)]
mod segment_hints_tests {
    use vortex_array::dtype::Field;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_buffer::Alignment;
    use vortex_layout::layouts::file_stats::AggregateStats;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::layouts::struct_::StructLayout;
    use vortex_layout::segments::SegmentFuture;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::SegmentSpec;

    struct NoIo;
    impl SegmentSource for NoIo {
        fn request(&self, _: SegmentId) -> SegmentFuture {
            panic!("hint requested data")
        }
    }
    fn limits() -> SegmentHintLimits {
        SegmentHintLimits {
            max_fields: 4,
            max_field_depth: 4,
            max_visits: 10,
            max_child_slots: 100,
            max_depth: 4,
            max_segments: 4,
            max_bytes: 100,
        }
    }
    fn file(offset: u64, id: u32) -> VortexFile {
        let dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let flat = |id| {
            FlatLayout::new(5, dtype.clone(), SegmentId::from(id), ReadContext::new([]))
                .into_layout()
        };
        let root_dtype = DType::Struct(
            StructFields::from_iter([("a", dtype.clone()), ("b", dtype.clone())]),
            Nullability::NonNullable,
        );
        let root = StructLayout::new(5, root_dtype.clone(), vec![flat(id), flat(1)]).into_layout();
        let stats = FileStatistics::new_with_dtype(
            Arc::from([AggregateStats::default(), AggregateStats::default()]),
            Arc::from([AggregateStats::default(), AggregateStats::default()]),
            &root_dtype,
        );
        VortexFile::new(
            Footer::new(
                root,
                Arc::from([
                    SegmentSpec {
                        offset,
                        length: 10,
                        alignment: Alignment::new(8),
                    },
                    SegmentSpec {
                        offset: 1000,
                        length: 100000,
                        alignment: Alignment::new(64),
                    },
                ]),
                Some(stats),
                ReadContext::new([]),
            ),
            Arc::new(NoIo),
            VortexSession::empty(),
        )
    }
    fn a() -> FieldMask {
        FieldMask::Prefix(FieldPath::from(vec![Field::Name("a".into())]))
    }
    #[test]
    fn segment_hints_file_exact_ranges_and_stats_wrapper() -> VortexResult<()> {
        let file = file(80, 0);
        let SegmentHintPlan::Ready(ranges) = file.segment_hints(&[a(), a()], 1..3, limits())?
        else {
            panic!("unexpected refusal")
        };
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].byte_range(), 80..90);
        assert_eq!(ranges[0].alignment, Alignment::new(8));
        assert!(matches!(
            file.segment_hints(&[FieldMask::All], 0..5, limits())?,
            SegmentHintPlan::Refused(SegmentHintRefusal::BudgetExceeded)
        ));
        assert!(matches!(
            file.segment_hints(
                &[a()],
                1..3,
                SegmentHintLimits {
                    max_visits: 2,
                    ..limits()
                }
            )?,
            SegmentHintPlan::Refused(SegmentHintRefusal::BudgetExceeded)
        ));
        assert!(matches!(
            file.segment_hints(
                &[a()],
                1..3,
                SegmentHintLimits {
                    max_visits: 3,
                    max_depth: 3,
                    max_segments: 1,
                    max_bytes: 10,
                    ..limits()
                }
            )?,
            SegmentHintPlan::Ready(_)
        ));
        Ok(())
    }
    #[test]
    fn segment_hints_file_corrupt_map_is_error() {
        assert!(
            file(u64::MAX, 0)
                .segment_hints(&[a()], 0..5, limits())
                .is_err()
        );
        assert!(file(80, 9).segment_hints(&[a()], 0..5, limits()).is_err());
    }
}
