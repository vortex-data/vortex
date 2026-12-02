// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::Layout;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::pruning::PruningState;
use crate::layouts::zoned::pruning::ZoneTable;
use crate::segments::SegmentSource;

pub struct ZonedReader {
    dtype: DType,
    row_count: u64,
    name: Arc<str>,
    lazy_children: Arc<LazyReaderChildren>,
    /// The zone maps that the session can read, in evaluation order.
    zone_maps: Vec<ZoneMapPruning>,
}

struct ZoneMapPruning {
    zone_len: u64,
    pruning: Arc<PruningState>,
}

impl ZonedReader {
    pub(super) fn try_new<V>(
        layout: Layout<V>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: crate::LayoutReaderContext,
    ) -> VortexResult<Self>
    where
        V: VTable<LayoutData = ZonedData>,
    {
        let dtype = layout.dtype().clone();
        let row_count = layout.row_count();

        // Zone map `i` is child `i + 1`. One that the session cannot read is left out.
        let mut dtypes = vec![dtype.clone()];
        let mut names = vec![Arc::clone(&name)];
        let mut zone_tables = Vec::new();
        for (index, zone_map) in layout.zone_maps().iter().enumerate() {
            dtypes.push(zone_map.table_dtype().clone());
            names.push(match index {
                0 => format!("{name}.zones").into(),
                _ => format!("{name}.zones.{index}").into(),
            });
            if zone_map.is_readable() {
                zone_tables.push((
                    index + 1,
                    zone_map.zone_len(),
                    zone_map.table_dtype().clone(),
                    zone_map.schema.aggregate_fns(),
                ));
            }
        }
        vortex_ensure!(
            !zone_tables.is_empty(),
            "zoned layout reader requires a non-zero zone length"
        );

        let lazy_children = Arc::new(LazyReaderChildren::new(
            Arc::clone(layout.children()),
            dtypes,
            names,
            Arc::clone(&segment_source),
            session.clone(),
            ctx,
        ));

        let zone_maps = zone_tables
            .into_iter()
            .map(|(child, zone_len, table_dtype, aggregate_fns)| {
                // A zone count that disagrees with `row_count` / `zone_len` would index past
                // the mask.
                let zone_count = layout.children().child_row_count(child);
                let expected_zones = row_count.div_ceil(zone_len as u64);
                vortex_ensure_eq!(
                    zone_count,
                    expected_zones,
                    "zoned layout zone count must cover {row_count} rows of {zone_len}-row zones"
                );
                Ok(ZoneMapPruning {
                    zone_len: zone_len as u64,
                    pruning: Arc::new(PruningState::for_zone_table(
                        ZoneTable {
                            child,
                            dtype: table_dtype,
                            zone_count: usize::try_from(zone_count)?,
                            zone_len: zone_len as u64,
                        },
                        row_count,
                        dtype.clone(),
                        aggregate_fns,
                        Arc::clone(&lazy_children),
                        session.clone(),
                    )),
                })
            })
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(Self {
            dtype,
            row_count,
            name,
            lazy_children,
            zone_maps,
        })
    }

    fn data_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(0)
    }
}

impl LayoutReader for ZonedReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.data_child()?
            .register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        trace!("Stats pruning evaluation: {} - {}", &self.name, expr);
        let data_eval = self
            .data_child()?
            .pruning_evaluation(row_range, expr, mask.clone())?;

        // A zone map that stores no statistic the predicate reads cannot prune, so it is left
        // out here, before anything of it is read.
        let zone_maps = self
            .zone_maps
            .iter()
            .filter(|zone_map| zone_map.pruning.stores_stat_of(expr))
            .map(|zone_map| {
                Ok((
                    Arc::clone(&zone_map.pruning),
                    ZoneRows::try_new(zone_map.zone_len, row_range)?,
                ))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        if zone_maps.is_empty() {
            trace!("Stats pruning evaluation: not prune-able {expr}");
            return Ok(data_eval);
        }

        let name = Arc::clone(&self.name);
        let expr = expr.clone();
        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Invoking stats pruning evaluation {}: {}", name, expr);
            let mask_density = mask.density();

            let mut stats_mask = mask;
            for (pruning, zone_rows) in zone_maps {
                if stats_mask.all_false() {
                    break;
                }
                // Reading the zone map starts here, so a zone map that follows one which pruned
                // every row is never read.
                let Some(pruned_zones) = pruning.pruning_mask_future(&expr) else {
                    continue;
                };
                let pruned_zones = pruned_zones.await?.mask()?;
                stats_mask = stats_mask.bitand(&zone_rows.kept_rows(&pruned_zones));
            }

            // Forward to data child for further pruning.
            if !stats_mask.all_false() {
                let data_mask = data_eval.await?;
                stats_mask = stats_mask.bitand(&data_mask);
            }

            trace!(
                "Stats evaluation approx {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                stats_mask.density(),
            );

            Ok(stats_mask)
        }))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        self.data_child()?.filter_evaluation(row_range, expr, mask)
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        // TODO(ngates): there are some projection expressions that we may also be able to
        //  short-circuit with statistics.
        self.data_child()?
            .projection_evaluation(row_range, expr, mask)
    }
}

/// The zones of one zone map that overlap a row range, and how many rows of the range lie in
/// each.
struct ZoneRows {
    first_zone: usize,
    /// The number of rows of the range in each overlapping zone, in zone order.
    row_counts: Vec<usize>,
}

impl ZoneRows {
    fn try_new(zone_len: u64, row_range: &Range<u64>) -> VortexResult<Self> {
        let first_zone = row_range.start / zone_len;
        let end_zone = row_range.end.div_ceil(zone_len);
        let row_counts = (first_zone..end_zone)
            .map(|zone| {
                let start = (zone * zone_len).max(row_range.start);
                let end = ((zone + 1) * zone_len).min(row_range.end);
                Ok(usize::try_from(end - start)?)
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(Self {
            first_zone: usize::try_from(first_zone)?,
            row_counts,
        })
    }

    /// Returns the rows of the range that lie in zones which `pruned_zones` does not prune.
    /// `pruned_zones` has one value for each zone of the zone map.
    fn kept_rows(&self, pruned_zones: &Mask) -> Mask {
        let mut kept = BitBufferMut::with_capacity(self.row_counts.iter().sum());
        for (offset, &row_count) in self.row_counts.iter().enumerate() {
            kept.append_n(!pruned_zones.value(self.first_zone + offset), row_count);
        }
        Mask::from(kept.freeze())
    }
}

#[cfg(test)]
mod test {
    use std::num::NonZeroU32;
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::StreamExt;
    use futures::future;
    use futures::join;
    use rstest::fixture;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnRef;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::null_count::NullCount;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::and;
    use vortex_expr::gt;
    use vortex_expr::gt_eq;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::root;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::segments::SegmentFuture;
    use vortex_io::segments::SegmentId;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use crate::LayoutBuildContext;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::VTable;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::LegacyStats;
    use crate::layouts::zoned::LegacyStatsLayoutEncoding;
    use crate::layouts::zoned::LegacyStatsMetadata;
    use crate::layouts::zoned::ZoneMapSchema;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::ZonedLayout;
    use crate::layouts::zoned::writer::ZoneMapAggregates;
    use crate::layouts::zoned::writer::ZoneMapOptions;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::scan::metrics::ScanUsage;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::segments::RecordingSegments;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::session::LayoutSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn session_with_handle(handle: Handle) -> VortexSession {
        VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_handle(handle)
    }

    #[fixture]
    /// Create a stats layout with three chunks of primitive arrays.
    fn stats_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                zone_maps: vec![ZoneMapOptions::new(
                    NonZeroU32::new(3).vortex_expect("non zero"),
                )],
                ..Default::default()
            },
        );
        let array_stream = ChunkedArray::from_iter([
            buffer![1, 2, 3].into_array(),
            buffer![4, 5, 6].into_array(),
            buffer![7, 8, 9].into_array(),
        ])
        .into_array()
        .to_array_stream()
        .sequenced(ptr);
        let segments2 = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            let session = session_with_handle(handle);
            strategy
                .write_stream(ctx.into(), segments2, array_stream, eof, &session)
                .await
        })
        .unwrap();
        (segments, layout)
    }

    #[rstest]
    fn test_stats_evaluator(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        block_on(|handle| async {
            let mut ctx = SESSION.create_execution_ctx();
            let session = session_with_handle(handle);
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[rstest]
    fn test_stats_pruning_mask(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) {
        block_on(|handle| async {
            let row_count = layout.row_count();
            let session = session_with_handle(handle);
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();

            // Choose a prune-able expression
            let expr = gt(root(), lit(7)).bind(reader.dtype()).unwrap();

            let result = reader
                .pruning_evaluation(
                    &(0..row_count),
                    &expr,
                    Mask::new_true(row_count.try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            assert_eq!(
                result,
                Mask::from_iter([false, false, false, false, false, false, true, true, true])
            );
        })
    }

    /// A zone table is read only for a filter that reads one of the statistics it stores. Either
    /// way, the rows of the zones it cannot rule out are kept.
    #[rstest]
    #[case::stores_the_statistic(Max.bind(NumericalAggregateOpts::default()), true)]
    #[case::stores_another_statistic(NullCount.bind(EmptyOptions), false)]
    fn zone_table_is_read_only_for_a_statistic_it_stores(
        #[case] aggregate_fn: AggregateFnRef,
        #[case] reads_the_table: bool,
    ) -> VortexResult<()> {
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                zone_maps: vec![ZoneMapOptions {
                    zone_len: NonZeroU32::new(3).vortex_expect("non zero"),
                    aggregates: ZoneMapAggregates::Set([aggregate_fn].into()),
                }],
                ..Default::default()
            },
        );
        let array_stream = buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9]
            .into_array()
            .to_array_stream()
            .sequenced(ptr);
        let sink = Arc::<TestSegments>::clone(&segments);
        let layout = block_on(|handle| async move {
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    sink,
                    array_stream,
                    eof,
                    &session_with_handle(handle),
                )
                .await
        })?;
        let zone_table = layout
            .slot(1)?
            .ok_or_else(|| vortex_err!("zoned layout has no zones child"))?;
        let recording = RecordingSegments::new(segments);

        // `x >= 7` is false for every row of a zone whose max is below 7.
        let source: Arc<dyn SegmentSource> = Arc::<RecordingSegments>::clone(&recording);
        let kept = block_on(|handle| async move {
            let session = session_with_handle(handle);
            let reader = layout.new_reader("".into(), source, &session, &Default::default())?;
            let filter = gt_eq(root(), lit(7i32)).bind(reader.dtype())?;
            reader
                .pruning_evaluation(&(0..9), &filter, Mask::new_true(9))?
                .await
        })?;

        assert_eq!(
            recording.requested_any(&zone_table.segment_ids()),
            reads_the_table
        );
        let pruned_rows = if reads_the_table { 6 } else { 0 };
        assert_eq!(kept, Mask::from_iter((0..9).map(|row| row >= pruned_rows)));
        Ok(())
    }

    #[test]
    fn test_default_zoned_null_count_pruning_mask() {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                zone_maps: vec![ZoneMapOptions::new(
                    NonZeroU32::new(3).vortex_expect("non zero"),
                )],
                ..Default::default()
            },
        );
        let array_stream = ChunkedArray::from_iter([
            PrimitiveArray::new(
                buffer![0i32, 0, 0],
                Validity::from_iter([false, false, false]),
            )
            .into_array(),
            PrimitiveArray::new(buffer![1i32, 2, 3], Validity::from_iter([true, true, true]))
                .into_array(),
            PrimitiveArray::new(
                buffer![0i32, 0, 0],
                Validity::from_iter([false, false, false]),
            )
            .into_array(),
        ])
        .into_array()
        .to_array_stream()
        .sequenced(ptr);
        let segments2 = Arc::<TestSegments>::clone(&segments);

        let layout = block_on(|handle| async move {
            let session = session_with_handle(handle);
            strategy
                .write_stream(ctx.into(), segments2, array_stream, eof, &session)
                .await
        })
        .unwrap();

        block_on(|handle| async {
            let row_count = layout.row_count();
            let session = session_with_handle(handle);
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();

            let expr = is_not_null(root()).bind(reader.dtype()).unwrap();
            let result = reader
                .pruning_evaluation(
                    &(0..row_count),
                    &expr,
                    Mask::new_true(row_count.try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            assert_eq!(
                result,
                Mask::from_iter([false, false, false, true, true, true, false, false, false])
            );
        })
    }

    #[rstest]
    #[case::zero_zone_len(0, [true; 9])]
    #[case::zoned_reader(
        3,
        [false, false, false, false, false, false, true, true, true]
    )]
    fn test_legacy_zoned_reader(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] zone_len: u32,
        #[case] expected: [bool; 9],
    ) -> VortexResult<()> {
        let zoned_layout = layout.as_::<Zoned>();
        let children = OwnedLayoutChildren::layout_children(vec![
            layout
                .slot(0)?
                .vortex_expect("ZonedLayout always has a data child"),
            layout
                .slot(1)?
                .vortex_expect("ZonedLayout always has a stats child"),
        ]);
        let session = VortexSession::empty();
        let read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &session,
            array_read_ctx: &read_ctx,
        };
        let legacy_layout = <LegacyStats as VTable>::build(
            &LegacyStatsLayoutEncoding,
            layout.dtype(),
            layout.row_count(),
            &LegacyStatsMetadata {
                zone_len,
                zone_map_schema: zoned_layout.first_zone_map().schema.clone(),
            },
            vec![],
            children.as_ref(),
            &build_ctx,
        )?
        .into_layout();

        block_on(|handle| async {
            let row_count = legacy_layout.row_count();
            let session = session_with_handle(handle);
            let reader =
                legacy_layout.new_reader("".into(), segments, &session, &Default::default())?;

            let expr = gt(root(), lit(7)).bind(reader.dtype())?;
            let result = reader
                .pruning_evaluation(
                    &(0..row_count),
                    &expr,
                    Mask::new_true(row_count.try_into().unwrap()),
                )?
                .await?;

            assert_eq!(result, Mask::from_iter(expected));

            let root = root().bind(reader.dtype())?;
            let projected = reader
                .projection_evaluation(
                    &(0..row_count),
                    &root,
                    MaskFuture::new_true(row_count.try_into().unwrap()),
                )?
                .await?;
            let mut ctx = SESSION.create_execution_ctx();
            assert_arrays_eq!(
                projected,
                buffer![1i32, 2, 3, 4, 5, 6, 7, 8, 9].into_array(),
                &mut ctx
            );
            Ok(())
        })
    }

    /// A zone map whose zone count disagrees with `row_count` / `zone_len` is
    /// rejected on open. The fixture has 9 rows and 3 zones, so zone lengths 2 and 5 are invalid.
    #[rstest]
    #[case::too_few_zones(2)]
    #[case::too_many_zones(5)]
    #[should_panic(expected = "zone count must cover 9 rows of")]
    fn new_reader_rejects_mismatched_zone_count(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] zone_len: usize,
    ) {
        let zoned = layout.as_::<Zoned>();
        let ZoneMapSchema::AggregateFns(aggregate_fns) = &zoned.first_zone_map().schema else {
            unreachable!("ZonedStrategy writes aggregate functions")
        };
        let invalid_layout = ZonedLayout::try_new(
            layout.slot(0).unwrap().vortex_expect("data child"),
            layout.slot(1).unwrap().vortex_expect("zones child"),
            NonZeroUsize::new(zone_len).vortex_expect("non zero"),
            Arc::clone(aggregate_fns),
        )
        .unwrap()
        .into_layout();

        block_on(|handle| async {
            let session = session_with_handle(handle);
            invalid_layout.new_reader("".into(), segments, &session, &Default::default())
        })
        .unwrap();
    }

    #[rstest]
    fn minimal_session_range_scan_prunes_excluded_zones(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        let usage = Arc::new(ScanUsage::default());

        block_on(|handle| async {
            let session = session_with_handle(handle);
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let filter =
                and(gt_eq(root(), lit(7i32)), lt(root(), lit(10i32))).bind(reader.dtype())?;
            let mut stream = ScanBuilder::new(session.clone(), reader)
                .with_filter(filter)
                .with_usage(Arc::clone(&usage))
                .into_stream()?;

            let mut ctx = session.create_execution_ctx();
            let mut values = Vec::new();
            while let Some(chunk) = stream.next().await {
                let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
                values.extend(prim.into_buffer::<i32>().iter().copied());
            }

            assert_eq!(values, vec![7, 8, 9]);
            let snapshot = usage.snapshot();
            assert_eq!(snapshot.splits_pruned, 2);
            assert_eq!(snapshot.splits_empty_after_predicate, 0);
            Ok(())
        })
    }

    struct FailOnceZoneSource {
        inner: Arc<dyn SegmentSource>,
        target: SegmentId,
        calls: AtomicUsize,
    }

    impl SegmentSource for FailOnceZoneSource {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            if id == self.target && self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                return future::ready(Err(vortex_err!("transient zone map read error"))).boxed();
            }
            self.inner.request(id)
        }
    }

    #[rstest]
    fn transient_zone_map_read_recovers_on_retry(
        #[from(stats_layout)] (data, layout): (Arc<dyn SegmentSource>, LayoutRef),
    ) -> VortexResult<()> {
        block_on(|handle| async {
            let session = session_with_handle(handle);
            let zones_segment = layout
                .slot(1)?
                .ok_or_else(|| vortex_err!("zoned layout missing zones child"))?
                .segment_ids()[0];
            let source = Arc::new(FailOnceZoneSource {
                inner: data,
                target: zones_segment,
                calls: AtomicUsize::new(0),
            });
            let reader = layout.new_reader(
                "zoned".into(),
                Arc::clone(&source) as Arc<dyn SegmentSource>,
                &session,
                &Default::default(),
            )?;
            let expr = gt(root(), lit(7)).bind(reader.dtype())?;
            let equivalent = gt(root(), lit(7)).bind(reader.dtype())?;
            let expected =
                Mask::from_iter([false, false, false, false, false, false, true, true, true]);

            assert!(
                reader
                    .pruning_evaluation(&(0..9), &expr, Mask::new_true(9))?
                    .await
                    .is_err()
            );
            assert_eq!(source.calls.load(Ordering::SeqCst), 1);

            // Retry with the same expression and an equivalent expression concurrently:
            // both must succeed and share a single successful zone-map load.
            let same_fut = reader.pruning_evaluation(&(0..9), &expr, Mask::new_true(9))?;
            let equiv_fut = reader.pruning_evaluation(&(0..9), &equivalent, Mask::new_true(9))?;
            let (same_res, equiv_res) = join!(same_fut, equiv_fut);
            assert_eq!(same_res?, expected);
            assert_eq!(equiv_res?, expected);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);

            // Subsequent pruning requests hit the cache without reading the zone map again.
            let cached = reader
                .pruning_evaluation(&(0..9), &expr, Mask::new_true(9))?
                .await?;
            assert_eq!(cached, expected);
            assert_eq!(source.calls.load(Ordering::SeqCst), 2);
            Ok(())
        })
    }
}
