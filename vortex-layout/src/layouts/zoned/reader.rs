// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use itertools::Itertools;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::Layout;
use crate::LayoutReader;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::layouts::zoned::pruning::PruningState;
use crate::layouts::zoned::spec::ZoneMapSpec;
use crate::segments::SegmentSource;

pub struct ZonedReader {
    dtype: DType,
    row_count: u64,
    name: Arc<str>,
    lazy_children: Arc<LazyReaderChildren>,
    /// The pruning state of each zone map that the reader can prune with.
    pruning: Vec<PruningState>,
}

impl ZonedReader {
    /// Creates the reader of `layout`, whose child `i + 1` holds zone map `i` of `zone_maps` once
    /// it is read through `zones_projection`.
    ///
    /// The reader prunes with every zone map that is [readable](ZoneMapSpec::is_readable). A
    /// layout with none has nothing to prune with, so its reader is the reader of its data child.
    pub(super) fn new_reader<'a, V: VTable>(
        layout: &Layout<V>,
        zone_maps: impl IntoIterator<Item = &'a ZoneMapSpec>,
        zones_projection: &Expression,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        let zone_maps = zone_maps
            .into_iter()
            .enumerate()
            .filter(|(_, zone_map)| zone_map.is_readable())
            .map(|(idx, zone_map)| (idx + 1, zone_map))
            .collect_vec();
        if zone_maps.is_empty() {
            return layout
                .slot(0)?
                .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?
                .new_reader(name, segment_source, session, ctx);
        }

        // Child 0 is the data, and every other child is the table of a zone map.
        let nchildren = layout.children().nchildren();
        let dtypes = (0..nchildren)
            .map(|idx| V::child_dtype(layout, idx))
            .try_collect()?;
        let zones_name: Arc<str> = format!("{name}.zones").into();
        let names = (0..nchildren)
            .map(|idx| Arc::clone(if idx == 0 { &name } else { &zones_name }))
            .collect();
        let lazy_children = Arc::new(LazyReaderChildren::new(
            Arc::clone(layout.children()),
            dtypes,
            names,
            segment_source,
            session.clone(),
            ctx.clone(),
        ));

        let pruning = zone_maps
            .into_iter()
            .map(|(zones_child, zone_map)| {
                PruningState::try_new(
                    layout,
                    zone_map,
                    zones_child,
                    zones_projection.clone(),
                    Arc::clone(&lazy_children),
                    session.clone(),
                )
            })
            .try_collect()?;

        Ok(Arc::new(Self {
            pruning,
            dtype: layout.dtype().clone(),
            row_count: layout.row_count(),
            name,
            lazy_children,
        }))
    }

    fn data_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(0)
    }

    /// Get the range of zone IDs containing a row range, for zones of `zone_len` rows.
    fn zone_range(zone_len: u64, row_range: &Range<u64>) -> Range<u64> {
        // `PruningState::try_new` rejects a zero zone length.
        debug_assert!(zone_len > 0, "zone_len must be > 0");

        let zone_start = row_range.start / zone_len;
        let zone_end = row_range.end.div_ceil(zone_len);
        zone_start..zone_end
    }

    /// Get the row index for the first row in a zone with the given `zone_index`, for zones of
    /// `zone_len` rows.
    fn first_row_offset(&self, zone_len: u64, zone_idx: u64) -> u64 {
        zone_idx.saturating_mul(zone_len).min(self.row_count)
    }

    /// The zones of `zone_len` rows that contain `row_range`, and how many rows of the range
    /// each of them holds.
    fn zone_lengths(
        &self,
        zone_len: u64,
        row_range: &Range<u64>,
    ) -> VortexResult<(Range<u64>, Vec<usize>)> {
        let row_count = row_range.end - row_range.start;
        let zone_range = Self::zone_range(zone_len, row_range);
        let zone_lengths = zone_range
            .clone()
            .map(|zone_idx| {
                // Figure out the range in the mask that corresponds to the zone
                let start = usize::try_from(
                    self.first_row_offset(zone_len, zone_idx)
                        .saturating_sub(row_range.start),
                )?;
                let end = usize::try_from(
                    self.first_row_offset(zone_len, zone_idx + 1)
                        .saturating_sub(row_range.start)
                        .min(row_count),
                )?;
                Ok::<_, VortexError>(end - start)
            })
            .try_collect()?;
        Ok((zone_range, zone_lengths))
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

        // Each zone map that can falsify the expression gives a mask over its own zones.
        let zone_masks: Vec<_> = self
            .pruning
            .iter()
            .filter_map(|pruning| {
                let pruning_mask_future = pruning.pruning_mask_future(expr)?;
                Some(self.zone_lengths(pruning.zone_len(), row_range).map(
                    |(zone_range, zone_lengths)| (pruning_mask_future, zone_range, zone_lengths),
                ))
            })
            .try_collect()?;
        if zone_masks.is_empty() {
            trace!("Stats pruning evaluation: not prune-able {expr}");
            return Ok(data_eval);
        }

        let name = Arc::clone(&self.name);
        let expr = expr.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Invoking stats pruning evaluation {}: {}", name, expr);

            // Intersect the masks.
            let mask_density = mask.density();
            let mut stats_mask = mask;
            for (pruning_mask_future, zone_range, zone_lengths) in zone_masks {
                let pruning_mask = pruning_mask_future.await?.mask()?;

                let mut builder = BitBufferMut::with_capacity(stats_mask.len());
                for (zone_idx, &zone_length) in zone_range.zip_eq(&zone_lengths) {
                    builder.append_n(!pruning_mask.value(usize::try_from(zone_idx)?), zone_length);
                }

                let zone_mask = Mask::from(builder.freeze());
                assert_eq!(zone_mask.len(), stats_mask.len(), "Mask length mismatch");
                stats_mask = stats_mask.bitand(&zone_mask);

                // No later zone map can bring a row back.
                if stats_mask.all_false() {
                    break;
                }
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

#[cfg(test)]
mod test {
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
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::stats::Stat;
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

    use crate::LayoutPlugin;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::ZonedLayout;
    use crate::layouts::zoned::reader::ZonedReader;
    use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::plan::physical::Zoned as ZonedPlanEncoding;
    use crate::scan::metrics::ScanUsage;
    use crate::scan::scan_builder::ScanBuilder;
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
                block_size: NonZeroUsize::new(3).vortex_expect("non zero"),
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

    #[test]
    fn test_default_zoned_null_count_pruning_mask() {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(3).vortex_expect("non zero"),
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
        let zone_map = layout.as_::<Zoned>().only_zone_map().unwrap();
        let invalid_layout = ZonedLayout::try_new(
            layout.slot(0).unwrap().vortex_expect("data child"),
            layout.slot(1).unwrap().vortex_expect("zones child"),
            NonZeroUsize::new(zone_len).vortex_expect("non zero"),
            Arc::clone(zone_map.spec.aggregate_fns()),
        )
        .unwrap()
        .into_layout();

        block_on(|handle| async {
            let session = session_with_handle(handle);
            invalid_layout.new_reader("".into(), segments, &session, &Default::default())
        })
        .unwrap();
    }

    /// Writes `1..=9` as a zoned layout whose zones of `zone_len` rows hold the aggregate of
    /// `stat`.
    fn write_zoned(
        segments: &Arc<TestSegments>,
        zone_len: usize,
        stat: Stat,
    ) -> VortexResult<LayoutRef> {
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions {
                block_size: NonZeroUsize::new(zone_len).vortex_expect("non zero"),
                aggregate_fns: Some(Arc::from([stat
                    .aggregate_fn()
                    .vortex_expect("stat with an aggregate")])),
                ..Default::default()
            },
        );
        let array_stream = buffer![1, 2, 3, 4, 5, 6, 7, 8, 9]
            .into_array()
            .to_array_stream()
            .sequenced(ptr);
        let segments = Arc::<TestSegments>::clone(segments);
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments,
                    array_stream,
                    eof,
                    &session,
                )
                .await
        })
    }

    /// A layout over `1..=9` with two zone maps: zones of 3 rows that hold a max, and zones of 2
    /// rows that hold a min.
    fn two_zone_map_layout() -> VortexResult<(Arc<TestSegments>, LayoutRef)> {
        let segments = Arc::new(TestSegments::default());
        let by_max = write_zoned(&segments, 3, Stat::Max)?;
        let by_min = write_zoned(&segments, 2, Stat::Min)?;
        let zone_map = |layout: &LayoutRef| -> VortexResult<_> {
            let zoned = layout.as_::<Zoned>();
            Ok((
                layout.slot(1)?.vortex_expect("zones child"),
                NonZeroUsize::new(zoned.zone_len()).vortex_expect("non zero"),
                Arc::clone(zoned.only_zone_map()?.spec.aggregate_fns()),
            ))
        };
        let layout = ZonedLayout::try_new_with_zone_maps(
            by_max.slot(0)?.vortex_expect("data child"),
            [zone_map(&by_max)?, zone_map(&by_min)?],
        )?;
        Ok((segments, layout.into_layout()))
    }

    /// A reader prunes with every zone map of its layout, each over its own zones.
    #[test]
    fn several_zone_maps_prune_together() -> VortexResult<()> {
        let (segments, layout) = two_zone_map_layout()?;

        block_on(|handle| async {
            let session = session_with_handle(handle);
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;

            // Only the max can falsify `> 3`, only the min can falsify `< 7`, and the conjunction
            // needs both.
            let above = gt(root(), lit(3));
            let below = lt(root(), lit(7));
            for (expr, expected) in [
                (
                    above.clone(),
                    [false, false, false, true, true, true, true, true, true],
                ),
                (
                    below.clone(),
                    [true, true, true, true, true, true, false, false, false],
                ),
                (
                    and(above, below),
                    [false, false, false, true, true, true, false, false, false],
                ),
            ] {
                let pruned = reader
                    .pruning_evaluation(&(0..9), &expr.bind(reader.dtype())?, Mask::new_true(9))?
                    .await?;
                assert_eq!(pruned, Mask::from_iter(expected), "{expr}");
            }
            Ok(())
        })
    }

    /// A plan and the metadata hold one zone map, so a layout with several has neither yet.
    #[test]
    fn several_zone_maps_have_no_plan_or_metadata() -> VortexResult<()> {
        let (_, layout) = two_zone_map_layout()?;

        assert!(layout.new_plan().is_err());
        assert!(LayoutPlugin::serialize(&Zoned, layout.as_ref(), &SESSION).is_err());
        Ok(())
    }

    /// A zone map none of whose aggregates has a state for the column has nothing to prune with,
    /// so the layout reads and plans its data child directly.
    #[test]
    fn stateless_aggregates_read_data_child() -> VortexResult<()> {
        // An integer column has no NaN count.
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let aggregate_fns = Arc::from([Stat::NaNCount
            .aggregate_fn()
            .vortex_expect("NaN count aggregate")]);
        let read_ctx = ReadContext::new([]);
        let data = FlatLayout::new(9, dtype.clone(), SegmentId::from(0), read_ctx.clone());
        let zones = FlatLayout::new(
            3,
            aggregate_stats_table_dtype(&dtype, &aggregate_fns),
            SegmentId::from(1),
            read_ctx,
        );
        let layout = ZonedLayout::try_new(
            data.into_layout(),
            zones.into_layout(),
            NonZeroUsize::new(3).vortex_expect("non zero"),
            aggregate_fns,
        )?
        .into_layout();

        assert!(!layout.new_plan()?.is::<ZonedPlanEncoding>());

        let session = VortexSession::empty().with::<LayoutSession>();
        let reader = layout.new_reader(
            "".into(),
            Arc::new(TestSegments::default()),
            &session,
            &Default::default(),
        )?;
        assert!(!reader.as_any().is::<ZonedReader>());
        Ok(())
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
