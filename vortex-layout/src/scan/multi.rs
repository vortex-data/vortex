// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A [`DataSource`] that combines multiple [`LayoutReaderRef`]s into a single scannable source.
//!
//! Readers may be pre-opened or deferred via [`LayoutReaderFactory`]. Deferred readers are opened
//! concurrently during scanning using `buffer_unordered`: up to `concurrency` file opens run in
//! parallel as spawned tasks on the session runtime. Once opened, each reader yields a single
//! partition covering its full row range; internal I/O pipelining and chunking are handled by
//! [`ScanBuilder`].
//!
//! # Schema Resolution
//!
//! Currently, all children must share the exact same [`DType`]. A dtype
//! mismatch produces an error.
//!
//! # Future Work
//!
//! - **Schema union**: Allow missing columns (filled with nulls) and compatible type upcasts
//!   across sources instead of requiring exact dtype matches.
//! - **Hive-style partitioning**: Extract partition values from file paths (e.g. `year=2024/month=01/`)
//!   and expose them as virtual columns.
//! - **Virtual columns**: `filename`, `file_row_number`, `file_index`.
//! - **Per-file statistics**: Merge column statistics across sources for planner hints.
//! - **Error resilience**: Skip failed sources instead of aborting the entire scan.

use std::any::Any;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::StreamExt;
use futures::stream;
use itertools::Itertools;
use tracing::Instrument;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Schema;
use vortex_array::stats::Precision;
use vortex_array::stats::StatsSet;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::stream::SendableArrayStream;
use vortex_error::SharedVortexResult;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_scan::DataSource;
use vortex_scan::DataSourceScan;
use vortex_scan::DataSourceScanRef;
use vortex_scan::Partition;
use vortex_scan::PartitionRef;
use vortex_scan::PartitionStream;
use vortex_scan::ScanRequest;
use vortex_scan::selection::Selection;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutReaderRef;
use crate::scan::limit::RowLimit;
use crate::scan::scan_builder::ScanBuilder;

/// Default concurrency for opening deferred readers.
const DEFAULT_CONCURRENCY: usize = 8;

/// An async factory that produces a [`LayoutReaderRef`].
///
/// Implementations handle file opening, footer caching, and statistics-based pruning.
/// Returns `None` if the source should be skipped (e.g., pruned based on file-level
/// statistics before the reader is fully constructed).
#[async_trait]
pub trait LayoutReaderFactory: 'static + Send + Sync {
    /// Opens the layout reader, or returns `None` if it should be skipped.
    async fn open(&self) -> VortexResult<Option<LayoutReaderRef>>;
}

/// A [`DataSource`] that combines multiple [`LayoutReaderRef`]s into a single scannable source.
///
/// Readers may be pre-opened or deferred via [`LayoutReaderFactory`]. Deferred readers are opened
/// concurrently during scanning using `buffer_unordered`, mirroring the DuckDB scan pattern: up
/// to `concurrency` file opens run in parallel as spawned tasks on the session runtime. Once
/// opened, each reader yields a single partition covering its full row range; internal I/O
/// pipelining and chunking are handled by [`ScanBuilder`].
///
/// Partition `i` always corresponds to the `i`-th child in this source, regardless of async open
/// completion order or earlier children pruned via `Ok(None)`.
#[derive(Clone)]
pub struct MultiLayoutDataSource {
    schema: Schema,
    session: VortexSession,
    children: Arc<[MultiLayoutChild]>,
    concurrency: usize,
}

pub enum MultiLayoutChild {
    Opened {
        reader: LayoutReaderRef,
        /// On-storage file size in bytes, if known from the listing metadata.
        byte_size: Option<u64>,
    },
    Deferred {
        factory: Arc<dyn LayoutReaderFactory>,
        /// On-storage file size in bytes, if known from the listing metadata.
        byte_size: Option<u64>,
    },
}

impl MultiLayoutChild {
    /// On-storage file size in bytes for this child, if known.
    pub fn byte_size(&self) -> Option<u64> {
        match self {
            MultiLayoutChild::Opened { byte_size, .. } => *byte_size,
            MultiLayoutChild::Deferred { byte_size, .. } => *byte_size,
        }
    }
}

impl MultiLayoutDataSource {
    /// Creates a multi-layout data source with the first reader pre-opened.
    ///
    /// The first reader determines the dtype. Remaining readers are opened lazily during
    /// scanning via their factories. `byte_sizes` carries the on-storage file size in bytes for
    /// each child (first followed by remaining); pass `None` for entries where the size is
    /// unknown. Must be empty or have length `1 + remaining.len()`.
    pub fn new_with_first(
        first: LayoutReaderRef,
        remaining: Vec<Arc<dyn LayoutReaderFactory>>,
        byte_sizes: Vec<Option<u64>>,
        session: &VortexSession,
    ) -> Self {
        let schema = Schema::from_dtype(first.dtype().clone());
        let concurrency = get_available_parallelism().unwrap_or(DEFAULT_CONCURRENCY);

        let total = 1 + remaining.len();
        let mut sizes = byte_sizes;
        if sizes.is_empty() {
            sizes = vec![None; total];
        }
        debug_assert_eq!(
            sizes.len(),
            total,
            "byte_sizes length must match the number of children"
        );

        let mut children = Vec::with_capacity(total);
        let mut sizes_iter = sizes.into_iter();
        let first_size = sizes_iter.next().unwrap_or(None);
        children.push(MultiLayoutChild::Opened {
            reader: first,
            byte_size: first_size,
        });
        children.extend(
            remaining
                .into_iter()
                .zip_eq(sizes_iter)
                .map(|(factory, byte_size)| MultiLayoutChild::Deferred { factory, byte_size }),
        );

        Self {
            schema,
            session: session.clone(),
            children: children.into(),
            concurrency,
        }
    }

    /// Creates a multi-layout data source where all children are deferred.
    ///
    /// The dtype must be provided externally since there is no pre-opened reader to infer it
    /// from. This avoids eagerly opening any file when the schema is already known (e.g. from
    /// a catalog or a prior scan). `byte_sizes` carries the on-storage file size in bytes for
    /// each factory; pass `None` for entries where the size is unknown. Must be empty or have
    /// the same length as `factories`.
    pub fn new_deferred(
        dtype: DType,
        factories: Vec<Arc<dyn LayoutReaderFactory>>,
        byte_sizes: Vec<Option<u64>>,
        session: &VortexSession,
    ) -> Self {
        let schema = Schema::from_dtype(dtype);
        let concurrency = get_available_parallelism().unwrap_or(DEFAULT_CONCURRENCY);

        let mut sizes = byte_sizes;
        if sizes.is_empty() {
            sizes = vec![None; factories.len()];
        }
        debug_assert_eq!(
            sizes.len(),
            factories.len(),
            "byte_sizes length must match the number of factories"
        );

        Self {
            schema,
            session: session.clone(),
            children: factories
                .into_iter()
                .zip_eq(sizes)
                .map(|(factory, byte_size)| MultiLayoutChild::Deferred { factory, byte_size })
                .collect(),
            concurrency,
        }
    }

    /// Attaches a logical [`Schema`] carrying generic per-node metadata for this source.
    ///
    /// All child layouts are assumed to share this schema, matching the shared-[`DType`]
    /// requirement of [`MultiLayoutDataSource`].
    ///
    /// # Errors
    ///
    /// Returns an error if `schema.dtype()` does not match this data source's dtype.
    pub fn with_schema(mut self, schema: Schema) -> VortexResult<Self> {
        vortex_ensure!(
            schema.dtype() == self.schema.dtype(),
            "schema dtype must match data source dtype {}, got {}",
            self.schema.dtype(),
            schema.dtype()
        );
        self.schema = schema;

        Ok(self)
    }

    pub fn children(&self) -> &[MultiLayoutChild] {
        &self.children
    }

    /// Sets the concurrency for opening deferred readers.
    ///
    /// Controls how many file opens run in parallel via `buffered` or `buffer_unordered`.
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }
}

#[async_trait]
impl DataSource for MultiLayoutDataSource {
    fn dtype(&self) -> &DType {
        self.schema.dtype()
    }

    fn schema(&self) -> Cow<'_, Schema> {
        Cow::Borrowed(&self.schema)
    }

    fn row_count(&self) -> Precision<u64> {
        let mut sum: u64 = 0;
        let mut opened_count: u64 = 0;
        let mut deferred_count: u64 = 0;

        for child in self.children.iter() {
            match child {
                MultiLayoutChild::Opened { reader, .. } => {
                    opened_count += 1;
                    sum = sum.saturating_add(reader.row_count());
                }
                MultiLayoutChild::Deferred { .. } => {
                    deferred_count += 1;
                }
            }
        }

        let total_count = opened_count + deferred_count;
        if total_count == 0 {
            return Precision::exact(0u64);
        }

        if deferred_count == 0 {
            Precision::exact(sum)
        } else if let Some(avg) = sum.checked_div(opened_count) {
            let extrapolated = avg.saturating_mul(total_count);
            Precision::inexact(extrapolated)
        } else {
            Precision::Absent
        }
    }

    fn byte_size(&self) -> Precision<u64> {
        let total_count = self.children.len() as u64;
        if total_count == 0 {
            return Precision::exact(0u64);
        }

        let mut sum: u64 = 0;
        let mut known_count: u64 = 0;
        for child in self.children.iter() {
            if let Some(size) = child.byte_size() {
                sum = sum.saturating_add(size);
                known_count += 1;
            }
        }

        if known_count == 0 {
            return Precision::Absent;
        }

        if known_count == total_count {
            Precision::exact(sum)
        } else {
            let avg = sum / known_count;
            let extrapolated = avg.saturating_mul(total_count);
            Precision::inexact(extrapolated)
        }
    }

    fn deserialize_partition(
        &self,
        _data: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<PartitionRef> {
        vortex_bail!("MultiLayoutDataSource partitions are not yet serializable")
    }

    async fn scan(&self, scan_request: ScanRequest) -> VortexResult<DataSourceScanRef> {
        let request = BoundScanRequest::try_new(scan_request, self.schema.dtype())?;
        let dtype = request.projection.dtype().clone();

        let mut ready = VecDeque::new();
        let mut deferred = VecDeque::new();

        for (partition_idx, child) in self.children.iter().enumerate() {
            if !request.includes_partition(partition_idx as u64) {
                continue;
            }
            match child {
                MultiLayoutChild::Opened { reader, .. } => {
                    ready.push_back((partition_idx, Arc::clone(reader)))
                }
                MultiLayoutChild::Deferred { factory, .. } => {
                    deferred.push_back((partition_idx, Arc::clone(factory)))
                }
            }
        }

        // Only unordered scans share a limit across external partitions: reservation order is
        // completion order, which an ordered scan cannot accept. Ordered partitions each apply the
        // limit locally and the engine trims the concatenated result.
        let row_limit = (!request.ordered)
            .then(|| request.limit.map(RowLimit::new))
            .flatten();

        Ok(Box::new(MultiLayoutScan {
            session: self.session.clone(),
            source_dtype: self.schema.dtype().clone(),
            dtype,
            request,
            row_limit,
            ready,
            deferred,
            handle: self.session.handle(),
            concurrency: self.concurrency,
        }))
    }

    async fn field_statistics(&self, _field_path: &FieldPath) -> VortexResult<StatsSet> {
        Ok(StatsSet::default())
    }
}

#[derive(Clone)]
struct BoundScanRequest {
    projection: BoundExpression,
    filter: SharedVortexResult<Option<BoundExpression>>,
    row_range: Option<Range<u64>>,
    selection: Selection,
    partition_selection: Selection,
    partition_range: Option<Range<u64>>,
    ordered: bool,
    limit: Option<u64>,
    split_concurrency: Option<NonZeroUsize>,
}

impl BoundScanRequest {
    fn try_new(request: ScanRequest, dtype: &DType) -> VortexResult<Self> {
        let ScanRequest {
            projection,
            filter,
            row_range,
            selection,
            partition_selection,
            partition_range,
            ordered,
            limit,
            split_concurrency,
        } = request;

        Ok(Self {
            projection: projection.bind(dtype)?.optimize_recursive()?,
            filter: filter
                .map(|expr| expr.bind(dtype)?.optimize_recursive())
                .transpose()
                .map_err(Arc::new),
            // A range that starts after it ends selects no rows.
            row_range: row_range.map(|range| range.start..range.end.max(range.start)),
            selection,
            partition_selection,
            partition_range,
            ordered,
            limit,
            split_concurrency,
        })
    }

    fn includes_partition(&self, partition_idx: u64) -> bool {
        self.partition_range
            .as_ref()
            .is_none_or(|range| range.contains(&partition_idx))
            && self.partition_selection.contains(partition_idx)
    }
}

struct MultiLayoutScan {
    session: VortexSession,
    source_dtype: DType,
    dtype: DType,
    request: BoundScanRequest,
    row_limit: Option<RowLimit>,
    ready: VecDeque<(usize, LayoutReaderRef)>,
    deferred: VecDeque<(usize, Arc<dyn LayoutReaderFactory>)>,
    handle: vortex_io::runtime::Handle,
    concurrency: usize,
}

impl DataSourceScan for MultiLayoutScan {
    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn partition_count(&self) -> Precision<usize> {
        let count = self.ready.len() + self.deferred.len();
        if !self.deferred.is_empty() || matches!(self.request.filter, Ok(Some(_))) {
            Precision::inexact(count)
        } else {
            Precision::exact(count)
        }
    }

    fn partitions(self: Box<Self>) -> PartitionStream {
        let Self {
            session,
            source_dtype,
            dtype: _,
            request,
            row_limit,
            ready,
            deferred,
            handle,
            concurrency,
        } = *self;

        let ordered = request.ordered;

        // Pre-opened readers are immediately available with their discovery partition IDs.
        let ready_stream =
            stream::iter(ready).map(|(partition_idx, reader)| (partition_idx, Ok(reader)));

        // Deferred readers are opened concurrently via spawned tasks while preserving their
        // discovery partition IDs across asynchronous completions and `Ok(None)` pruning.
        // When ordered, we use `buffered` to preserve the original partition order.
        // When unordered, we use `buffer_unordered` to yield partitions as they open.
        let spawned = stream::iter(deferred).map(move |(partition_idx, factory)| {
            handle.spawn(async move {
                let result = factory
                    .open()
                    .instrument(tracing::info_span!("LayoutReaderFactory::open"))
                    .await;
                (partition_idx, result)
            })
        });

        let deferred_stream = if ordered {
            spawned
                .buffered(concurrency)
                .filter_map(|(partition_idx, result)| async move {
                    match result {
                        Ok(Some(reader)) => Some((partition_idx, Ok(reader))),
                        Ok(None) => None,
                        Err(e) => Some((partition_idx, Err(e))),
                    }
                })
                .boxed()
        } else {
            spawned
                .buffer_unordered(concurrency)
                .filter_map(|(partition_idx, result)| async move {
                    match result {
                        Ok(Some(reader)) => Some((partition_idx, Ok(reader))),
                        Ok(None) => None,
                        Err(e) => Some((partition_idx, Err(e))),
                    }
                })
                .boxed()
        };

        // For each reader (ready or just-opened), generate a partition.
        // Partition generation is synchronous (just creates structs with row ranges), so
        // `flat_map` is appropriate here. The real I/O work happens when `execute()` is called.
        ready_stream
            .chain(deferred_stream)
            .flat_map(move |(partition_idx, reader_result)| match reader_result {
                Ok(reader) => reader_partition(
                    partition_idx,
                    reader,
                    session.clone(),
                    &source_dtype,
                    request.clone(),
                    row_limit.clone(),
                ),
                Err(e) => stream::once(async move { Err(e) }).boxed(),
            })
            .boxed()
    }
}

/// Generates a partition stream for a single layout reader.
///
/// Checks file-level pruning first (via `pruning_evaluation`). If the filter proves no rows
/// can match, returns an empty stream. Otherwise, yields a single partition covering the
/// reader's full row range.
fn reader_partition(
    partition_idx: usize,
    reader: LayoutReaderRef,
    session: VortexSession,
    source_dtype: &DType,
    request: BoundScanRequest,
    row_limit: Option<RowLimit>,
) -> PartitionStream {
    if reader.dtype() != source_dtype {
        let error = vortex_err!(
            "Multi-layout reader dtype mismatch: expected {}, got {}",
            source_dtype,
            reader.dtype()
        );
        return stream::once(async move { Err(error) }).boxed();
    }

    let row_count = reader.row_count();
    let row_range = request.row_range.as_ref().map_or(0..row_count, |r| {
        r.start.min(row_count)..r.end.min(row_count)
    });

    // Check file-level pruning: if the filter can be proven false for the entire row range
    // using file-level statistics, skip this reader entirely.
    if let Ok(Some(filter)) = &request.filter {
        let mask_len = usize::try_from(row_range.end - row_range.start).unwrap_or(usize::MAX);
        let mask = Mask::new_true(mask_len);
        if let Ok(pruning_future) = reader.pruning_evaluation(&row_range, filter, mask)
            && let Some(Ok(result_mask)) = pruning_future.now_or_never()
            && result_mask.all_false()
        {
            return stream::empty().boxed();
        }
    }

    stream::once(async move {
        Ok(Box::new(MultiLayoutPartition {
            reader,
            session,
            request: BoundScanRequest {
                row_range: Some(row_range),
                ..request
            },
            row_limit,
            index: partition_idx,
        }) as PartitionRef)
    })
    .boxed()
}

/// A partition backed by a single [`LayoutReaderRef`] and a row range.
///
/// On `execute()`, creates a [`ScanBuilder`] over the row range, enabling
/// internal I/O pipelining and split-level parallelism within the reader.
struct MultiLayoutPartition {
    reader: LayoutReaderRef,
    session: VortexSession,
    request: BoundScanRequest,
    row_limit: Option<RowLimit>,
    index: usize,
}

impl Partition for MultiLayoutPartition {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn index(&self) -> usize {
        self.index
    }

    fn row_count(&self) -> Precision<u64> {
        let Some(row_range) = self.request.row_range.as_ref() else {
            return Precision::Absent;
        };
        let row_count = self.request.selection.row_count_in_range(row_range);
        let row_count = self
            .request
            .limit
            .map_or(row_count, |limit| row_count.min(limit));

        let has_filter = match &self.request.filter {
            Ok(filter) => filter.is_some(),
            Err(_) => true,
        };
        if has_filter || self.row_limit.is_some() {
            Precision::inexact(row_count)
        } else {
            Precision::exact(row_count)
        }
    }

    fn byte_size(&self) -> Precision<u64> {
        Precision::Absent
    }

    fn execute(self: Box<Self>) -> VortexResult<SendableArrayStream> {
        let request = self.request;
        let filter = request.filter?;
        let mut builder = ScanBuilder::new(self.session, self.reader)
            .with_selection(request.selection)
            .with_projection(request.projection)
            .with_some_filter(filter)
            .with_ordered(request.ordered)
            .with_some_max_splits_in_flight(request.split_concurrency);
        builder = match self.row_limit {
            Some(row_limit) => builder.with_shared_limit(row_limit),
            None => builder.with_some_limit(request.limit),
        };

        if let Some(row_range) = request.row_range {
            builder = builder.with_row_range(row_range);
        }

        let dtype = builder.dtype()?;
        let stream = builder.into_stream()?.boxed();

        Ok(ArrayStreamExt::boxed(ArrayStreamAdapter::new(
            dtype, stream,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_error::VortexResult;
    use vortex_expr::eq;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_io::runtime::BlockingRuntime;
    use vortex_io::runtime::single::SingleThreadRuntime;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_scan::DataSource;
    use vortex_scan::ScanRequest;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;

    use super::*;
    use crate::scan::test::InFlight;
    use crate::scan::test::TestLayoutReader;
    use crate::scan::test::collect_scan_values;
    use crate::scan::test::new_session;
    use crate::scan::test::session_with_handle;

    struct NeverOpened;

    #[async_trait]
    impl LayoutReaderFactory for NeverOpened {
        async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
            unreachable!("byte_size must not open readers")
        }
    }

    fn deferred_source(byte_sizes: Vec<Option<u64>>) -> MultiLayoutDataSource {
        let factories: Vec<Arc<dyn LayoutReaderFactory>> = byte_sizes
            .iter()
            .map(|_| Arc::new(NeverOpened) as _)
            .collect();
        MultiLayoutDataSource::new_deferred(
            DType::Bool(Nullability::NonNullable),
            factories,
            byte_sizes,
            &new_session(),
        )
    }

    #[rstest]
    #[case::all_known(vec![Some(10), Some(20), Some(30)], Precision::exact(60u64))]
    #[case::some_known_extrapolates(vec![Some(10), None, Some(30)], Precision::inexact(60u64))]
    #[case::none_known(vec![None, None], Precision::Absent)]
    #[case::no_children(vec![], Precision::exact(0u64))]
    fn byte_size_precision(#[case] sizes: Vec<Option<u64>>, #[case] expected: Precision<u64>) {
        assert_eq!(deferred_source(sizes).byte_size(), expected);
    }

    #[test]
    fn filter_binding_errors_are_deferred() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
        let request = ScanRequest {
            filter: Some(eq(root(), lit(67_i32))),
            ..ScanRequest::default()
        };

        let request = BoundScanRequest::try_new(request, &dtype)?;

        assert_eq!(request.projection.dtype(), &dtype);
        assert!(request.filter.is_err());
        Ok(())
    }

    struct StaticReaderFactory {
        reader: LayoutReaderRef,
    }

    #[async_trait]
    impl LayoutReaderFactory for StaticReaderFactory {
        async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
            Ok(Some(Arc::clone(&self.reader)))
        }
    }

    /// An unordered limit is shared by every file of the scan, so the files together return no
    /// more than the limit even though each one is scanned independently.
    #[test]
    fn unordered_limit_is_shared_across_readers() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let first: LayoutReaderRef = Arc::new(TestLayoutReader::new(2));
        let second: LayoutReaderRef = Arc::new(TestLayoutReader::new(2).with_base(10));
        let source = MultiLayoutDataSource::new_with_first(
            first,
            vec![Arc::new(StaticReaderFactory { reader: second })],
            vec![],
            &session,
        );

        let scan = runtime.block_on(source.scan(ScanRequest {
            filter: Some(root()),
            limit: Some(3),
            ordered: false,
            ..Default::default()
        }))?;
        let partitions = runtime.block_on(scan.partitions().try_collect::<Vec<_>>())?;
        assert_eq!(partitions.len(), 2);

        let mut values = Vec::new();
        for partition in partitions {
            values.extend(collect_scan_values(
                runtime.block_on_stream(partition.execute()?),
            )?);
        }

        // Three of the four rows, whichever partition reserved them first.
        assert_eq!(values.len(), 3);
        Ok(())
    }

    /// Scans 64 one-row splits, returning the rows and the most splits read at once.
    fn scan_with_split_concurrency(
        split_concurrency: Option<NonZeroUsize>,
    ) -> VortexResult<(Vec<i32>, usize)> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let in_flight = Arc::new(InFlight::default());
        let reader: LayoutReaderRef = Arc::new(
            TestLayoutReader::new(64)
                .with_split_size(1)
                .with_in_flight(Arc::clone(&in_flight)),
        );
        let source = MultiLayoutDataSource::new_with_first(reader, vec![], vec![], &session);

        let scan = runtime.block_on(source.scan(ScanRequest {
            ordered: true,
            split_concurrency,
            ..Default::default()
        }))?;
        let mut values = Vec::new();
        for partition in runtime.block_on(scan.partitions().try_collect::<Vec<_>>())? {
            values.extend(collect_scan_values(
                runtime.block_on_stream(partition.execute()?),
            )?);
        }
        Ok((values, in_flight.peak()))
    }

    #[test]
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "the inverted range is the input"
    )]
    fn inverted_row_range_selects_no_rows() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader: LayoutReaderRef = Arc::new(TestLayoutReader::new(8));
        let source = MultiLayoutDataSource::new_with_first(reader, vec![], vec![], &session);
        // The filter reaches the pruning check in `reader_partition`, which needs the range's
        // length.
        let scan = runtime.block_on(source.scan(ScanRequest {
            filter: Some(eq(root(), lit(1i32))),
            row_range: Some(5..3),
            ..Default::default()
        }))?;
        let mut values = Vec::new();
        for partition in runtime.block_on(scan.partitions().try_collect::<Vec<_>>())? {
            values.extend(collect_scan_values(
                runtime.block_on_stream(partition.execute()?),
            )?);
        }
        assert!(values.is_empty(), "{values:?}");
        Ok(())
    }

    /// A per-worker concurrency set after the bound leaves the bound in place.
    #[test]
    fn a_later_per_worker_concurrency_keeps_the_bound() {
        let reader: LayoutReaderRef = Arc::new(TestLayoutReader::new(1));
        let builder = ScanBuilder::new(new_session(), reader)
            .with_some_max_splits_in_flight(NonZeroUsize::new(2))
            .with_concurrency(8);

        assert_eq!(builder.concurrency(), 8);
        assert_eq!(builder.max_splits_in_flight(), NonZeroUsize::new(2));
    }

    /// The scan reads at most `split_concurrency` splits at once, however many cores there are.
    #[rstest]
    #[case(1)]
    #[case(2)]
    fn split_concurrency_bounds_the_splits_read_at_once(#[case] max: usize) -> VortexResult<()> {
        let (values, peak) = scan_with_split_concurrency(NonZeroUsize::new(max))?;
        let (default_values, default_peak) = scan_with_split_concurrency(None)?;

        assert_eq!(values, (0..64).collect::<Vec<_>>());
        assert_eq!(values, default_values);
        assert_eq!(peak, max, "splits read at once");
        assert!(
            default_peak > max,
            "the default read {default_peak} at once"
        );
        Ok(())
    }

    #[rstest]
    #[case::ordered(true)]
    #[case::unordered(false)]
    #[tokio::test]
    async fn deferred_scan_completes_with_zero_concurrency(
        #[case] ordered: bool,
    ) -> VortexResult<()> {
        let session = session_with_handle(TokioRuntime::current());
        let reader: LayoutReaderRef = Arc::new(TestLayoutReader::new(3));
        let source = MultiLayoutDataSource::new_deferred(
            reader.dtype().clone(),
            vec![Arc::new(StaticReaderFactory { reader })],
            vec![],
            &session,
        )
        .with_concurrency(0);

        let scan = source
            .scan(ScanRequest {
                ordered,
                ..Default::default()
            })
            .await?;
        let partitions = tokio::time::timeout(
            Duration::from_secs(5),
            scan.partitions().try_collect::<Vec<_>>(),
        )
        .await
        .expect("scan stalled")?;
        assert_eq!(partitions.len(), 1);
        Ok(())
    }

    #[test]
    fn partition_count_is_inexact_with_filter() -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let reader: LayoutReaderRef = Arc::new(TestLayoutReader::new(3));
        let opened = MultiLayoutDataSource::new_with_first(reader, vec![], vec![], &session);
        let scan = runtime.block_on(opened.scan(ScanRequest {
            filter: Some(eq(root(), lit(1i32))),
            ..Default::default()
        }))?;
        assert_eq!(scan.partition_count(), Precision::inexact(1usize));
        Ok(())
    }

    struct DelayedReaderFactory {
        reader: Option<LayoutReaderRef>,
        yields: usize,
    }

    async fn yield_once() {
        let mut yielded = false;
        futures::future::poll_fn(|cx| {
            if yielded {
                std::task::Poll::Ready(())
            } else {
                yielded = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        })
        .await;
    }

    #[async_trait]
    impl LayoutReaderFactory for DelayedReaderFactory {
        async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
            for _ in 0..self.yields {
                yield_once().await;
            }
            Ok(self.reader.clone())
        }
    }

    #[rstest]
    #[case::ordered(true)]
    #[case::unordered(false)]
    fn partition_ids_stay_stable_across_async_open_and_pruning(
        #[case] ordered: bool,
    ) -> VortexResult<()> {
        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);

        // Discovery IDs:
        // 0 -> pruned (Ok(None))
        // 1 -> delayed reader with values [10, 11]
        // 2 -> fast reader with values [20, 21]
        // 3 -> fast reader with values [30, 31]
        let factories: Vec<Arc<dyn LayoutReaderFactory>> = vec![
            Arc::new(DelayedReaderFactory {
                reader: None,
                yields: 0,
            }),
            Arc::new(DelayedReaderFactory {
                reader: Some(Arc::new(TestLayoutReader::new(2).with_base(10))),
                yields: 4,
            }),
            Arc::new(DelayedReaderFactory {
                reader: Some(Arc::new(TestLayoutReader::new(2).with_base(20))),
                yields: 0,
            }),
            Arc::new(DelayedReaderFactory {
                reader: Some(Arc::new(TestLayoutReader::new(2).with_base(30))),
                yields: 1,
            }),
        ];
        let source = MultiLayoutDataSource::new_deferred(dtype, factories, vec![], &session);

        // Full scan: discovery IDs must remain 1, 2, 3 even though partition 0 pruned to None
        // and partition 2 opened before partition 1.
        let scan = runtime.block_on(source.scan(ScanRequest {
            ordered,
            ..Default::default()
        }))?;
        let partitions = runtime.block_on(scan.partitions().try_collect::<Vec<_>>())?;
        let mut results: Vec<(usize, Vec<i32>)> = Vec::new();
        for partition in partitions {
            let idx = partition.index();
            let values = collect_scan_values(runtime.block_on_stream(partition.execute()?))?;
            results.push((idx, values));
        }
        if !ordered {
            results.sort_by_key(|(idx, _)| *idx);
        }
        assert_eq!(
            results,
            vec![(1, vec![10, 11]), (2, vec![20, 21]), (3, vec![30, 31])]
        );

        // Selecting partition 2 via IncludeByIndex must return file 2 ([20, 21]), not file 3.
        let scan = runtime.block_on(source.scan(ScanRequest {
            ordered,
            partition_selection: Selection::IncludeByIndex(StrictSortedBuffer::try_new(
                vortex_buffer::Buffer::from_iter([2u64]),
            )?),
            ..Default::default()
        }))?;
        let partitions = runtime.block_on(scan.partitions().try_collect::<Vec<_>>())?;
        let [partition]: [_; 1] = partitions
            .try_into()
            .map_err(|parts: Vec<_>| vortex_err!("expected 1 partition, got {}", parts.len()))?;
        assert_eq!(partition.index(), 2);
        let values = collect_scan_values(runtime.block_on_stream(partition.execute()?))?;
        assert_eq!(values, vec![20, 21]);

        Ok(())
    }
}
