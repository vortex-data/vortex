// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Poll;

use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::Handle;
use vortex_io::runtime::single::SingleThreadRuntime;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayFuture;
use crate::LayoutReader;
use crate::RowSplits;
use crate::SplitRange;
use crate::session::LayoutSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

pub fn new_session() -> VortexSession {
    VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
}

pub fn session_with_handle(handle: Handle) -> VortexSession {
    new_session().with_handle(handle)
}

pub static SCAN_SESSION: LazyLock<VortexSession> = LazyLock::new(new_session);

/// A configurable [`LayoutReader`] test double producing `base + row` for every selected row.
///
/// `split_size` controls the split layout (`None` is a single split), `keep_row` filters rows, and
/// the `fail_*` flags inject filter/projection errors. Every projection records its mask's
/// true-count into `projection_masks`, letting tests assert that a limit is applied before
/// projection, and every filter evaluation records its expression into `filter_exprs`.
#[derive(Debug)]
pub struct TestLayoutReader {
    name: Arc<str>,
    dtype: DType,
    row_count: u64,
    base: i32,
    split_size: Option<u64>,
    keep_row: fn(u64) -> bool,
    fail_first_filter: bool,
    fail_first_projection: bool,
    fail_projection: bool,
    pruning_rejection: Option<(bool, bool)>,
    projection_masks: Option<Arc<Mutex<Vec<usize>>>>,
    filter_exprs: Option<Arc<Mutex<Vec<BoundExpression>>>>,
    in_flight: Option<Arc<InFlight>>,
}

/// Counts projections running at once, and the most that ever were.
#[derive(Debug, Default)]
pub struct InFlight {
    now: AtomicUsize,
    peak: AtomicUsize,
}

impl InFlight {
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl TestLayoutReader {
    pub fn new(row_count: u64) -> Self {
        Self {
            name: Arc::from("test"),
            dtype: DType::Primitive(PType::I32, Nullability::NonNullable),
            row_count,
            base: 0,
            split_size: None,
            keep_row: keep_all,
            fail_first_filter: false,
            fail_first_projection: false,
            fail_projection: false,
            pruning_rejection: None,
            projection_masks: None,
            filter_exprs: None,
            in_flight: None,
        }
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    /// Offset every produced value, so tests can tell which reader a row came from.
    pub fn with_base(mut self, base: i32) -> Self {
        self.base = base;
        self
    }

    pub fn with_split_size(mut self, split_size: u64) -> Self {
        self.split_size = Some(split_size);
        self
    }

    pub fn with_keep_row(mut self, keep_row: fn(u64) -> bool) -> Self {
        self.keep_row = keep_row;
        self
    }

    pub fn with_projection_masks(mut self, projection_masks: Arc<Mutex<Vec<usize>>>) -> Self {
        self.projection_masks = Some(projection_masks);
        self
    }

    /// Records into `in_flight` how many projections are running at once. Each projection yields
    /// once before finishing, so others that the scan has started get to run alongside it.
    pub fn with_in_flight(mut self, in_flight: Arc<InFlight>) -> Self {
        self.in_flight = Some(in_flight);
        self
    }

    pub fn with_filter_exprs(mut self, filter_exprs: Arc<Mutex<Vec<BoundExpression>>>) -> Self {
        self.filter_exprs = Some(filter_exprs);
        self
    }

    pub fn with_fail_first_filter(mut self) -> Self {
        self.fail_first_filter = true;
        self
    }

    pub fn with_fail_first_projection(mut self) -> Self {
        self.fail_first_projection = true;
        self
    }

    pub fn with_pruning_rejection(mut self, whole_file: bool, statistics: bool) -> Self {
        self.pruning_rejection = Some((whole_file, statistics));
        self
    }

    pub fn with_projection_error(mut self) -> Self {
        self.fail_projection = true;
        self
    }
}

impl LayoutReader for TestLayoutReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        let row_range = split_range.row_range();
        if let Some(size) = self.split_size {
            let mut boundary = row_range.start + size;
            while boundary < row_range.end {
                splits.push(split_range.row_offset() + boundary);
                boundary += size;
            }
        }
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(if self.pruning_rejection.is_some() {
            Mask::new_false(mask.len())
        } else {
            mask
        }))
    }

    fn can_prune_file(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(self
            .pruning_rejection
            .is_some_and(|(whole_file, _)| whole_file))
    }

    fn split_pruning_is_statistics(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(self
            .pruning_rejection
            .is_none_or(|(_, statistics)| statistics))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if let Some(filter_exprs) = &self.filter_exprs {
            filter_exprs.lock().push(expr.clone());
        }
        if self.fail_first_filter && row_range.start == 0 {
            let len = mask.len();
            return Ok(MaskFuture::new(len, async move {
                Err(vortex_err!("first split filter failed"))
            }));
        }

        let row_range = row_range.clone();
        let keep_row = self.keep_row;
        let row_count = usize::try_from(row_range.end - row_range.start)
            .map_err(|_| vortex_err!("row range must fit in usize"))?;

        Ok(MaskFuture::new(row_count, async move {
            let input_mask = mask.await?;
            Ok(Mask::from_iter(
                (row_range.start..row_range.end)
                    .enumerate()
                    .map(|(idx, row)| input_mask.value(idx) && keep_row(row)),
            ))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let row_range = row_range.clone();
        let base = self.base;
        let projection_masks = self.projection_masks.clone();
        let fail = self.fail_projection || (self.fail_first_projection && row_range.start == 0);
        let in_flight = self.in_flight.clone();

        Ok(Box::pin(async move {
            if let Some(in_flight) = &in_flight {
                let now = in_flight.now.fetch_add(1, Ordering::SeqCst) + 1;
                in_flight.peak.fetch_max(now, Ordering::SeqCst);
                tokio::task::yield_now().await;
                in_flight.now.fetch_sub(1, Ordering::SeqCst);
            }
            let mask = mask.await?;
            if let Some(projection_masks) = projection_masks {
                projection_masks.lock().push(mask.true_count());
            }
            if fail {
                return Err(vortex_err!("projection failed"));
            }
            let start = i32::try_from(row_range.start)
                .map_err(|_| vortex_err!("row_range.start must fit in i32"))?;
            let end = i32::try_from(row_range.end)
                .map_err(|_| vortex_err!("row_range.end must fit in i32"))?;
            PrimitiveArray::from_iter((start..end).map(|value| base + value))
                .into_array()
                .filter(mask)
        }))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub fn keep_all(_: u64) -> bool {
    true
}

pub fn keep_odd(row: u64) -> bool {
    row % 2 == 1
}

/// Canonicalize every chunk of a scan into a flat list of `i32` values.
pub fn collect_scan_values<I>(iter: I) -> VortexResult<Vec<i32>>
where
    I: IntoIterator<Item = VortexResult<ArrayRef>>,
{
    let mut ctx = SESSION.create_execution_ctx();
    let mut values = Vec::new();
    for chunk in iter {
        let primitive = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
        values.extend(primitive.into_buffer::<i32>());
    }
    Ok(values)
}

/// Let already-spawned scan tasks run to completion after the stream has been dropped.
pub fn drain_runtime(runtime: &SingleThreadRuntime) {
    for _ in 0..4 {
        let mut yielded = false;
        runtime.block_on(futures::future::poll_fn(move |cx| {
            if yielded {
                Poll::Ready(())
            } else {
                yielded = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }));
    }
}

#[cfg(test)]
mod output_policy_tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicI32;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::TryStreamExt;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::scalar_fn::builtin::operators::CompareOperator;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_expr::eq;
    use vortex_expr::get_item;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_scan::DataSource;
    use vortex_scan::OutputBatchingPolicy;
    use vortex_scan::ScanRequest;
    use vortex_scan::selection::Selection;
    use vortex_scan::strict_sorted_buffer::StrictSortedBuffer;
    use vortex_session::VortexSession;

    use super::new_session;
    use crate::LayoutReaderRef;
    use crate::LayoutStrategy;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::repartition::RepartitionStrategy;
    use crate::layouts::repartition::RepartitionWriterOptions;
    use crate::layouts::struct_::writer::StructStrategy;
    use crate::scan::layout::LayoutReaderDataSource;
    use crate::scan::multi::LayoutReaderFactory;
    use crate::scan::multi::MultiLayoutDataSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;

    async fn reader(
        session: &VortexSession,
        rows: i32,
        a_chunk: usize,
        b_chunk: usize,
    ) -> VortexResult<LayoutReaderRef> {
        let input = StructArray::from_fields(&[
            (
                "a",
                PrimitiveArray::from_option_iter((0..rows).map(|i| (i % 7 != 0).then_some(i)))
                    .into_array(),
            ),
            (
                "b",
                PrimitiveArray::from_iter((0..rows).map(|i| i % 3)).into_array(),
            ),
        ])?
        .into_array();
        let chunks = |n| {
            Arc::new(RepartitionStrategy::new(
                ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
                RepartitionWriterOptions {
                    block_size_minimum: 0,
                    block_len_multiple: n,
                    block_size_target: None,
                    canonicalize: true,
                },
            )) as Arc<dyn LayoutStrategy>
        };
        let strategy =
            StructStrategy::new(Arc::new(FlatLayoutStrategy::default()), chunks(a_chunk))
                .with_field_writer("b", chunks(b_chunk));
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                input.to_array_stream().sequenced(ptr),
                eof,
                session,
            )
            .await?;
        layout.new_reader(
            "output-policy".into(),
            segments,
            session,
            &Default::default(),
        )
    }

    fn source(
        reader: LayoutReaderRef,
        session: &VortexSession,
        multi: bool,
    ) -> Box<dyn DataSource> {
        if multi {
            Box::new(MultiLayoutDataSource::new_with_first(
                reader,
                vec![],
                vec![],
                session,
            ))
        } else {
            Box::new(LayoutReaderDataSource::new(reader, session.clone()))
        }
    }

    async fn collect(
        source: &dyn DataSource,
        request: ScanRequest,
    ) -> VortexResult<(ArrayRef, Vec<usize>)> {
        let scan = source.scan(request).await?;
        let dtype = scan.dtype().clone();
        let mut partitions = scan.partitions();
        let mut chunks = Vec::new();
        while let Some(partition) = partitions.try_next().await? {
            chunks.extend(partition.execute()?.try_collect::<Vec<_>>().await?);
        }
        let lengths = chunks.iter().map(|chunk| chunk.len()).collect();
        Ok((ChunkedArray::try_new(chunks, dtype)?.into_array(), lengths))
    }

    #[tokio::test]
    async fn binding_cache_dynamic_rhs_can_reenter_source() -> VortexResult<()> {
        let session = new_session().with_tokio();
        let source = Arc::new(LayoutReaderDataSource::new(
            reader(&session, 12, 6, 4).await?,
            session.clone(),
        ));
        let callbacks = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&callbacks);
        let nested = Arc::clone(&source);
        let column = get_item("b", root());
        let filter = vortex_functions::expr::dynamic(
            CompareOperator::Eq,
            move || {
                let scan = nested.scan(ScanRequest::default()).now_or_never();
                assert!(scan.expect("nested scan is ready").is_ok());
                count.fetch_add(1, Ordering::Relaxed);
                Some(1i32.into())
            },
            column.return_dtype(source.dtype())?,
            true,
            column.clone(),
        );
        // Binding alone detects dynamic nodes without initializing their RHS versions.
        let scan = source
            .scan(ScanRequest {
                projection: column.clone(),
                filter: Some(filter.clone()),
                ..Default::default()
            })
            .await?;
        assert_eq!(callbacks.load(Ordering::Relaxed), 0);
        drop(scan);
        let (actual, _) = collect(
            source.as_ref(),
            ScanRequest {
                projection: column,
                filter: Some(filter),
                ordered: true,
                ..Default::default()
            },
        )
        .await?;
        assert!(callbacks.load(Ordering::Relaxed) > 0);
        assert_arrays_eq!(
            actual,
            PrimitiveArray::from_iter([1i32; 4]),
            &mut session.create_execution_ctx()
        );
        Ok(())
    }

    #[tokio::test]
    async fn binding_cache_changes_projection_filter_and_source() -> VortexResult<()> {
        let session = new_session().with_tokio();
        let source =
            LayoutReaderDataSource::new(reader(&session, 12, 6, 4).await?, session.clone());
        let mut ctx = session.create_execution_ctx();
        for column in ["a", "b", "a"] {
            for value in [1i32, 2, 1] {
                let expression = get_item(column, root());
                let (actual, _) = collect(
                    &source,
                    ScanRequest {
                        projection: expression.clone(),
                        filter: Some(eq(expression, lit(value))),
                        ordered: true,
                        ..Default::default()
                    },
                )
                .await?;
                let values = (0..12).filter_map(|i| {
                    let cell = if column == "a" {
                        (i % 7 != 0).then_some(i)
                    } else {
                        Some(i % 3)
                    };
                    cell.filter(|cell| *cell == value)
                });
                let values: Vec<i32> = values.collect();
                let expected = if column == "a" {
                    PrimitiveArray::from_option_iter(values.into_iter().map(Some))
                } else {
                    PrimitiveArray::from_iter(values)
                };
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
        }
        assert!(
            source
                .scan(ScanRequest {
                    projection: get_item("missing", root()),
                    ..Default::default()
                })
                .await
                .is_err()
        );
        let dynamic_value = Arc::new(AtomicI32::new(1));
        let rhs = Arc::clone(&dynamic_value);
        let column = get_item("b", root());
        let filter = vortex_functions::expr::dynamic(
            CompareOperator::Eq,
            move || Some(rhs.load(Ordering::Relaxed).into()),
            column.return_dtype(source.dtype())?,
            true,
            column.clone(),
        );
        for value in [1, 2, 1] {
            dynamic_value.store(value, Ordering::Relaxed);
            let (actual, _) = collect(
                &source,
                ScanRequest {
                    projection: column.clone(),
                    filter: Some(filter.clone()),
                    ordered: true,
                    ..Default::default()
                },
            )
            .await?;
            assert_arrays_eq!(actual, PrimitiveArray::from_iter(vec![value; 4]), &mut ctx);
        }
        let changed =
            LayoutReaderDataSource::new(reader(&session, 3, 3, 3).await?, session.clone());
        let (actual, _) = collect(
            &changed,
            ScanRequest {
                projection: get_item("b", root()),
                ..Default::default()
            },
        )
        .await?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter([0i32, 1, 2]), &mut ctx);
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                PrimitiveArray::from_iter([61i64, 62])
                    .into_array()
                    .to_array_stream()
                    .sequenced(ptr),
                eof,
                &session,
            )
            .await?;
        let primitive_reader = layout.new_reader(
            "changed-schema".into(),
            segments,
            &session,
            &Default::default(),
        )?;
        let rebound = LayoutReaderDataSource::new(primitive_reader, session.clone());
        let (actual, _) = collect(&rebound, ScanRequest::default()).await?;
        assert_arrays_eq!(actual, PrimitiveArray::from_iter([61i64, 62]), &mut ctx);
        assert!(
            rebound
                .scan(ScanRequest {
                    projection: get_item("b", root()),
                    ..Default::default()
                })
                .await
                .is_err()
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn output_policy_range_and_request_isolation(
        #[values(false, true)] multi: bool,
    ) -> VortexResult<()> {
        let session = new_session().with_tokio();
        let reader = reader(&session, 500_000, 250_000, 200_000).await?;
        let source = source(reader, &session, multi);
        for (range, default_rows, natural_rows) in [
            (
                0..500_000,
                vec![83_334, 83_334, 83_332, 83_334, 83_334, 83_332],
                vec![250_000, 250_000],
            ),
            (25_000..475_000, vec![75_000; 6], vec![225_000, 225_000]),
        ] {
            let request = ScanRequest {
                projection: get_item("a", root()),
                row_range: Some(range.clone()),
                ordered: true,
                ..Default::default()
            };
            let natural = ScanRequest {
                output_batching_policy: OutputBatchingPolicy::NaturalBoundaries,
                ..request.clone()
            };
            // Both requests share one source and are polled concurrently.
            let (default, natural) = futures::try_join!(
                collect(source.as_ref(), request),
                collect(source.as_ref(), natural)
            )?;
            assert_eq!(default.1, default_rows);
            assert_eq!(natural.1, natural_rows);
            let expected = PrimitiveArray::from_option_iter(
                range.map(|i| (i % 7 != 0).then_some(i32::try_from(i).unwrap())),
            );
            let mut ctx = session.create_execution_ctx();
            assert_arrays_eq!(default.0, expected, &mut ctx);
            assert_arrays_eq!(natural.0, expected, &mut ctx);
        }
        Ok(())
    }

    fn include(indices: impl IntoIterator<Item = u64>) -> VortexResult<Selection> {
        Ok(Selection::IncludeByIndex(StrictSortedBuffer::try_new(
            Buffer::from_iter(indices),
        )?))
    }

    #[rstest]
    #[tokio::test]
    async fn output_policy_semantics(#[values(false, true)] multi: bool) -> VortexResult<()> {
        let session = new_session().with_tokio();
        let reader = reader(&session, 200, 7, 11).await?;
        let source = source(reader, &session, multi);
        let mut ctx = session.create_execution_ctx();
        for (selection, selected) in [
            (Selection::All, (0..200u64).collect::<Vec<_>>()),
            (include([])?, vec![]),
            (include(0..200)?, (0..200).collect()),
            (
                include([0, 4, 7, 31, 100, 199])?,
                vec![0, 4, 7, 31, 100, 199],
            ),
            (
                Selection::ExcludeByIndex(StrictSortedBuffer::try_new(Buffer::from_iter([
                    4, 7, 100,
                ]))?),
                (0..200).filter(|i| ![4, 7, 100].contains(i)).collect(),
            ),
        ] {
            for filter in [false, true] {
                for limit in [None, Some(4)] {
                    for policy in [
                        OutputBatchingPolicy::Default,
                        OutputBatchingPolicy::NaturalBoundaries,
                    ] {
                        let request = ScanRequest {
                            projection: get_item("a", root()),
                            filter: filter.then(|| eq(get_item("b", root()), lit(1i32))),
                            row_range: Some(3..190),
                            selection: selection.clone(),
                            ordered: true,
                            limit,
                            output_batching_policy: policy,
                            ..Default::default()
                        };
                        let result = collect(source.as_ref(), request).await;
                        let (actual, _) = result?;
                        let expected = PrimitiveArray::from_option_iter(
                            selected
                                .iter()
                                .copied()
                                .filter(|i| (3..190).contains(i) && (!filter || i % 3 == 1))
                                .take(
                                    limit
                                        .map(usize::try_from)
                                        .transpose()?
                                        .unwrap_or(usize::MAX),
                                )
                                .map(|i| (i % 7 != 0).then_some(i32::try_from(i).unwrap())),
                        );
                        assert_arrays_eq!(actual, expected, &mut ctx);
                    }
                }
            }
        }
        // Explicitly empty range, independently of an empty selection.
        let (actual, _) = collect(
            source.as_ref(),
            ScanRequest {
                projection: get_item("a", root()),
                row_range: Some(10..10),
                output_batching_policy: OutputBatchingPolicy::NaturalBoundaries,
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(actual.len(), 0);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn output_policy_sparse_precedence(
        #[values(false, true)] multi: bool,
    ) -> VortexResult<()> {
        let session = new_session().with_tokio();
        let source = source(
            reader(&session, 500_000, 250_000, 200_000).await?,
            &session,
            multi,
        );
        let mut ctx = session.create_execution_ctx();
        for policy in [
            OutputBatchingPolicy::Default,
            OutputBatchingPolicy::NaturalBoundaries,
        ] {
            let (actual, lengths) = collect(
                source.as_ref(),
                ScanRequest {
                    projection: get_item("a", root()),
                    row_range: Some(1..499_999),
                    selection: include([0, 1, 100_001, 300_001, 499_999])?,
                    ordered: true,
                    output_batching_policy: policy,
                    ..Default::default()
                },
            )
            .await?;
            assert_eq!(lengths, [1, 1, 1]);
            let expected = PrimitiveArray::from_option_iter(
                [1, 100_001, 300_001].map(|i| (i % 7 != 0).then_some(i)),
            );
            assert_arrays_eq!(actual, expected, &mut ctx);
        }
        Ok(())
    }

    #[tokio::test]
    async fn output_policy_preserves_outer_splits() -> VortexResult<()> {
        let session = new_session().with_tokio();
        let source = LayoutReaderDataSource::new(
            reader(&session, 500_000, 250_000, 200_000).await?,
            session.clone(),
        )
        .with_split_max_row_count(200_000);
        let (actual, lengths) = collect(
            &source,
            ScanRequest {
                projection: get_item("a", root()),
                ordered: true,
                output_batching_policy: OutputBatchingPolicy::NaturalBoundaries,
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(lengths, [200_000, 50_000, 150_000, 100_000]);
        let expected =
            PrimitiveArray::from_option_iter((0..500_000).map(|i| (i % 7 != 0).then_some(i)));
        assert_arrays_eq!(actual, expected, &mut session.create_execution_ctx());
        Ok(())
    }

    struct SameReader(LayoutReaderRef);

    #[async_trait::async_trait]
    impl LayoutReaderFactory for SameReader {
        async fn open(&self) -> VortexResult<Option<LayoutReaderRef>> {
            Ok(Some(Arc::clone(&self.0)))
        }
    }

    #[tokio::test]
    async fn output_policy_preserves_partition_constraints_and_dense_selection() -> VortexResult<()>
    {
        let session = new_session().with_tokio();
        let reader = reader(&session, 500_000, 250_000, 200_000).await?;
        let source = MultiLayoutDataSource::new_with_first(
            Arc::clone(&reader),
            vec![Arc::new(SameReader(reader))],
            vec![],
            &session,
        );
        let mut ctx = session.create_execution_ctx();
        for policy in [
            OutputBatchingPolicy::Default,
            OutputBatchingPolicy::NaturalBoundaries,
        ] {
            for partition_range in [Some(1..2), None] {
                let request = ScanRequest {
                    projection: get_item("a", root()),
                    ordered: true,
                    row_range: Some(25_000..475_000),
                    // Dense IncludeByIndex declines the sparse-selection fast path.
                    selection: include(0..500_000)?,
                    partition_selection: include([1])?,
                    partition_range,
                    output_batching_policy: policy,
                    ..Default::default()
                };
                let mut partitions = source.scan(request).await?.partitions();
                let partition = partitions.try_next().await?.expect("selected partition");
                assert_eq!(partition.index(), 1);
                assert!(partitions.try_next().await?.is_none());
                let chunks = partition.execute()?.try_collect::<Vec<_>>().await?;
                let lengths = chunks.iter().map(|chunk| chunk.len()).collect::<Vec<_>>();
                assert_eq!(
                    lengths,
                    match policy {
                        OutputBatchingPolicy::Default => vec![75_000; 6],
                        OutputBatchingPolicy::NaturalBoundaries => vec![225_000, 225_000],
                    }
                );
                let expected = PrimitiveArray::from_option_iter(
                    (25_000..475_000).map(|i| (i % 7 != 0).then_some(i)),
                );
                assert_arrays_eq!(
                    ChunkedArray::try_new(chunks, expected.dtype().clone())?,
                    expected,
                    &mut ctx
                );
            }
            let (actual, _) = collect(
                &source,
                ScanRequest {
                    partition_selection: include([0])?,
                    partition_range: Some(1..2),
                    output_batching_policy: policy,
                    ..Default::default()
                },
            )
            .await?;
            assert_eq!(actual.len(), 0);
        }
        Ok(())
    }
}
