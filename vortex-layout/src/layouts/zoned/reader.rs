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
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::Layout;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::LazyReaderChildren;
use crate::RowSplits;
use crate::SplitRange;
use crate::VTable;
use crate::layouts::zoned::pruning::PruningState;
use crate::segments::SegmentSource;

/// How a [`ZonedReader`] reads the zones child of its layout as a zone map.
pub(crate) struct ZoneMapSpec {
    /// The number of rows in each zone. Only the final zone may be shorter.
    pub(crate) zone_len: usize,
    /// The aggregates of the zone map, in field order.
    pub(crate) aggregate_fns: Arc<[AggregateFnRef]>,
    /// Converts the zones child to the zone map schema of `aggregate_fns`.
    pub(crate) zones_projection: Expression,
}

pub struct ZonedReader {
    dtype: DType,
    row_count: u64,
    zone_len: usize,
    name: Arc<str>,
    lazy_children: Arc<LazyReaderChildren>,
    pruning: PruningState,
}

impl ZonedReader {
    pub(super) fn try_new<V: VTable>(
        layout: Layout<V>,
        zone_count: usize,
        spec: ZoneMapSpec,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: crate::LayoutReaderContext,
    ) -> VortexResult<Self> {
        let ZoneMapSpec {
            zone_len,
            aggregate_fns,
            zones_projection,
        } = spec;
        let zones_dtype = V::child_dtype(&layout, 1)?;
        let zones_projection = zones_projection.bind(&zones_dtype)?;
        let dtypes = vec![layout.dtype().clone(), zones_dtype];
        let names = vec![Arc::clone(&name), format!("{}.zones", name).into()];
        let lazy_children = Arc::new(LazyReaderChildren::new(
            Arc::clone(layout.children()),
            dtypes,
            names,
            Arc::clone(&segment_source),
            session.clone(),
            ctx,
        ));
        let dtype = layout.dtype().clone();
        let row_count = layout.row_count();

        // A zone count that disagrees with `row_count` / `zone_len` would index past the mask.
        vortex_ensure!(
            zone_len > 0,
            "zoned layout reader requires a non-zero zone length"
        );
        let expected_zones = row_count.div_ceil(zone_len as u64);
        vortex_ensure_eq!(
            zone_count as u64,
            expected_zones,
            "zoned layout zone count must cover {row_count} rows of {zone_len}-row zones"
        );

        Ok(Self {
            pruning: PruningState::new(
                layout,
                zone_count,
                zone_len,
                aggregate_fns,
                zones_projection,
                Arc::clone(&lazy_children),
                session,
            ),
            dtype,
            row_count,
            zone_len,
            name,
            lazy_children,
        })
    }

    fn data_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(0)
    }

    /// Get the range of zone IDs containing a row range.
    pub(crate) fn zone_range(&self, row_range: &Range<u64>) -> Range<u64> {
        // Callers rely on `zone_len > 0`. `new_reader` never constructs a `ZonedReader` for a
        // zero-length zone map (it reads the data child directly), so this holds by construction.
        debug_assert!(self.zone_len > 0, "zone_len must be > 0");

        let zone_len_u64 = self.zone_len as u64;
        let zone_start = row_range.start / zone_len_u64;
        let zone_end = row_range.end.div_ceil(zone_len_u64);
        zone_start..zone_end
    }

    /// Get the row index for the first row in a zone with the given `zone_index`.
    pub(crate) fn first_row_offset(&self, zone_idx: u64) -> u64 {
        zone_idx
            .saturating_mul(self.zone_len as u64)
            .min(self.row_count)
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

        let Some(pruning_mask_future) = self.pruning.pruning_mask_future(expr) else {
            trace!("Stats pruning evaluation: not prune-able {expr}");
            return Ok(data_eval);
        };

        let row_count = row_range.end - row_range.start;
        let zone_range = self.zone_range(row_range);
        let zone_lengths: Vec<_> = zone_range
            .clone()
            .map(|zone_idx| {
                // Figure out the range in the mask that corresponds to the zone
                let start = usize::try_from(
                    self.first_row_offset(zone_idx)
                        .saturating_sub(row_range.start),
                )?;
                let end = usize::try_from(
                    self.first_row_offset(zone_idx + 1)
                        .saturating_sub(row_range.start)
                        .min(row_count),
                )?;
                Ok::<_, VortexError>(end - start)
            })
            .try_collect()?;

        let name = Arc::clone(&self.name);
        let expr = expr.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Invoking stats pruning evaluation {}: {}", name, expr);

            let pruning_mask = pruning_mask_future.await?.mask()?;

            let mut builder = BitBufferMut::with_capacity(mask.len());
            for (zone_idx, &zone_length) in zone_range.clone().zip_eq(&zone_lengths) {
                builder.append_n(!pruning_mask.value(usize::try_from(zone_idx)?), zone_length);
            }

            let stats_mask = Mask::from(builder.freeze());
            assert_eq!(stats_mask.len(), mask.len(), "Mask length mismatch");

            // Intersect the masks.
            let mask_density = mask.density();
            let mut stats_mask = mask.bitand(&stats_mask);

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
    use vortex_utils::aliases::hash_set::HashSet;

    use crate::LayoutParts;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::VTable;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::LegacyStats;
    use crate::layouts::zoned::ZoneMapSchema;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::ZonedData;
    use crate::layouts::zoned::ZonedLayout;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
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
        write_stats_layout(ArrayContext::empty().into())
    }

    /// Writes the values 1 to 9 in zones of 3 rows, with the layouts that `ctx` permits.
    fn write_stats_layout(ctx: LayoutWriterContext) -> (Arc<dyn SegmentSource>, LayoutRef) {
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
                .write_stream(ctx, segments2, array_stream, eof, &session)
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

    /// A legacy `vortex.stats` layout prunes with its `Stat`-named zone table, unless the file
    /// records a zero zone length, as older files may.
    #[rstest]
    #[case::zero_zone_len(0, [true; 9])]
    #[case::zoned_reader(
        3,
        [false, false, false, false, false, false, true, true, true]
    )]
    fn test_legacy_zoned_reader(
        #[case] zone_len: u32,
        #[case] expected: [bool; 9],
    ) -> VortexResult<()> {
        let ctx = LayoutWriterContext::from(ArrayContext::empty())
            .with_allowed_layouts(HashSet::from_iter([LegacyStats.id()]));
        let (segments, layout) = write_stats_layout(ctx);
        let legacy = layout.as_::<LegacyStats>();
        // The plugin reads a zero zone length as it is, so the layout is rebuilt with `zone_len`.
        let legacy_layout = LayoutParts::new(
            LegacyStats,
            layout.dtype().clone(),
            layout.row_count(),
            vec![],
            Arc::clone(legacy.children()),
            ZonedData {
                zone_len: zone_len as usize,
                ..legacy.data().clone()
            },
        )
        .into_typed()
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
        let ZoneMapSchema::AggregateFns(aggregate_fns) = &zoned.zone_map_schema else {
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
