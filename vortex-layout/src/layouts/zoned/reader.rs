// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::future::BoxFuture;
use futures::future::try_join_all;
use tracing::trace;
use vortex_aggregates::null_count::NullCount;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::scalar::Scalar;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::Expression;
use vortex_expr::bound::is_not_null;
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
use crate::expr_cache::WeakExprCache;
use crate::layouts::zoned::ZoneMapSpec;
use crate::layouts::zoned::pruning::PruningFutures;
use crate::layouts::zoned::pruning::PruningState;
use crate::segments::SegmentSource;

pub struct ZonedReader {
    dtype: DType,
    row_count: u64,
    name: Arc<str>,
    lazy_children: Arc<LazyReaderChildren>,
    /// The pruning state of each zone map the reader prunes with, in child order.
    pruning: Vec<PruningState>,
    prune_projections: bool,
    /// Keep the predicate identity stable across splits of the same projection.
    projection_predicates: LazyLock<WeakExprCache<BoundExpression>>,
}

impl ZonedReader {
    /// Creates the reader of `layout`, whose child `i + 1` holds zone map `i` of `zone_maps` once
    /// it is read through `zones_projection`.
    ///
    /// The reader prunes with every zone map that is [readable](ZoneMapSpec::is_readable). A
    /// layout with none has nothing to prune with, so its reader is the reader of its data child.
    pub(super) fn new_reader<V: VTable>(
        layout: &Layout<V>,
        zone_maps: &[ZoneMapSpec],
        zones_projection: &Expression,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        if !zone_maps.iter().any(ZoneMapSpec::is_readable) {
            return layout
                .slot(0)?
                .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?
                .new_reader(name, segment_source, session, ctx);
        }

        let mut dtypes = Vec::with_capacity(1 + zone_maps.len());
        let mut names = Vec::with_capacity(1 + zone_maps.len());
        dtypes.push(layout.dtype().clone());
        names.push(Arc::clone(&name));
        for zones_child in 1..=zone_maps.len() {
            dtypes.push(V::child_dtype(layout, zones_child)?);
            names.push(format!("{name}.{}", V::child_type(layout, zones_child).name()).into());
        }
        let lazy_children = Arc::new(LazyReaderChildren::new(
            Arc::clone(layout.children()),
            dtypes,
            names,
            segment_source,
            session.clone(),
            ctx.clone(),
        ));

        let mut pruning = Vec::with_capacity(zone_maps.len());
        for (idx, zone_map) in zone_maps.iter().enumerate() {
            if zone_map.is_readable() {
                pruning.push(PruningState::try_new(
                    layout,
                    zone_map,
                    idx + 1,
                    zones_projection.clone(),
                    Arc::clone(&lazy_children),
                    session.clone(),
                )?);
            }
        }

        // On small Variant columns, opening a zone table costs more than decoding
        // the residual directly, even for a missing key. Filters still use the table.
        const MIN_VARIANT_PROJECTION_ROWS: u64 = 256;
        let prune_projections = !layout.dtype().is_variant()
            || (layout.row_count() >= MIN_VARIANT_PROJECTION_ROWS
                && zone_maps.iter().any(|map| {
                    // A null count alone cannot tell which object keys are absent.
                    map.is_readable() && map.aggregate_fns().iter().any(|f| !f.is::<NullCount>())
                }));
        Ok(Arc::new(Self {
            pruning,
            prune_projections,
            projection_predicates: LazyLock::new(|| WeakExprCache::with_shard_amount(8)),
            dtype: layout.dtype().clone(),
            row_count: layout.row_count(),
            name,
            lazy_children,
        }))
    }

    fn zone_pruning(&self, expr: &BoundExpression) -> Vec<(u64, PruningFutures)> {
        self.pruning
            .iter()
            .filter_map(|state| Some((state.zone_len(), state.pruning_futures(expr)?)))
            .collect()
    }

    fn projection_pruning(&self, expr: &BoundExpression) -> Vec<(u64, PruningFutures)> {
        // The cached predicate must not keep its own weak key alive.
        let predicate = self
            .projection_predicates
            .get_or_insert_with(expr, || is_not_null(expr.detach_identity()));
        self.zone_pruning(&predicate)
    }

    fn data_child(&self) -> VortexResult<&LayoutReaderRef> {
        self.lazy_children.get(0)
    }
}

/// Start independent table reads together, then evaluate predicates in order until
/// there are no selected rows left.
async fn prune_zones(
    pruning: Vec<(u64, PruningFutures)>,
    rows: &Range<u64>,
    mut mask: Mask,
) -> VortexResult<Mask> {
    if mask.all_false() {
        return Ok(mask);
    }
    let unread = pruning
        .iter()
        .map(|(_, futures)| &futures.zone_map)
        .filter(|zone_map| zone_map.peek().is_none())
        .cloned();
    try_join_all(unread).await?;

    for (zone_len, futures) in pruning {
        let pruned = futures.result.await?.mask()?;
        if !pruned.all_false() {
            mask = mask.bitand(&kept_rows(&pruned, zone_len, rows)?);
            if mask.all_false() {
                break;
            }
        }
    }
    Ok(mask)
}

/// Returns the rows of `row_range` that lie in zones which `pruned_zones` does not prune.
///
/// `pruned_zones` has one value for each zone of `zone_len` rows.
fn kept_rows(pruned_zones: &Mask, zone_len: u64, row_range: &Range<u64>) -> VortexResult<Mask> {
    let mut kept = BitBufferMut::with_capacity(usize::try_from(row_range.end - row_range.start)?);
    for zone in row_range.start / zone_len..row_range.end.div_ceil(zone_len) {
        // The part of the zone that lies in the row range.
        let start = zone.saturating_mul(zone_len).max(row_range.start);
        let end = (zone + 1).saturating_mul(zone_len).min(row_range.end);
        kept.append_n(
            !pruned_zones.value(usize::try_from(zone)?),
            usize::try_from(end - start)?,
        );
    }
    Ok(Mask::from(kept.freeze()))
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

    fn can_prune_without_io(&self, rows: &Range<u64>, expr: &BoundExpression) -> bool {
        self.pruning
            .iter()
            .all(|state| state.can_prune_without_io(expr))
            && self
                .data_child()
                .is_ok_and(|reader| reader.can_prune_without_io(rows, expr))
    }

    fn pruning_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        trace!("Stats pruning evaluation: {} - {}", &self.name, expr);
        // No row is left to prune, so neither the zone table nor the data child is needed.
        if mask.all_false() {
            return Ok(MaskFuture::ready(mask));
        }

        let data_eval = self
            .data_child()?
            .pruning_evaluation(row_range, expr, mask.clone())?;

        // Every zone map that can prune `expr` is asked for here, which registers the reads of
        // their tables before any is polled, so the segment source can coalesce them.
        let pruning = self.zone_pruning(expr);
        if pruning.is_empty() {
            trace!("Stats pruning evaluation: not prune-able {expr}");
            return Ok(data_eval);
        }

        let name = Arc::clone(&self.name);
        let expr = expr.clone();
        let row_range = row_range.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            trace!("Invoking stats pruning evaluation {}: {}", name, expr);

            let mask_density = mask.density();
            let mut stats_mask = prune_zones(pruning, &row_range, mask).await?;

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
        let data = self.data_child()?;
        // Do not add a zone table read to ordinary column scans. For computed nullable
        // projections, a proof that IS NOT NULL cannot match gives the result directly.
        if !self.prune_projections
            || expr.is_root()
            || !expr.dtype().is_nullable()
            || mask.peek().is_some_and(Mask::all_false)
        {
            return data.projection_evaluation(row_range, expr, mask);
        }
        let pruning = self.projection_pruning(expr);
        if pruning.is_empty() {
            return data.projection_evaluation(row_range, expr, mask);
        }

        let data = Arc::clone(data);
        let rows = row_range.clone();
        let expr = expr.clone();
        Ok(Box::pin(async move {
            let selected = mask.await?;
            let read = prune_zones(pruning, &rows, selected.clone()).await?;
            let count = selected.true_count();
            if read.all_false() {
                let null = Scalar::null(expr.dtype().clone());
                return Ok(ConstantArray::new(null, count).into_array());
            }

            // Register data reads only once the zone maps have narrowed the selection.
            let result = data
                .projection_evaluation(&rows, &expr, MaskFuture::ready(read.clone()))?
                .await?;
            if read.true_count() == count {
                return Ok(result);
            }

            // Restore the selected but skipped rows as nulls, in selection order.
            let mut positions = 0u64..;
            let indices = selected
                .iter()
                .zip(read.iter())
                .filter(|(selected, _)| *selected)
                .map(|(_, read)| if read { positions.next() } else { None });
            result.take(PrimitiveArray::from_option_iter(indices).into_array())
        }))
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
    use vortex_scan::execution::zone_map::aggregate_stats_table_dtype;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use crate::LayoutBuildContext;
    use crate::LayoutDeserialization;
    use crate::LayoutPlugin;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::children::layout_children;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::zoned::Zoned;
    use crate::layouts::zoned::ZonedLayout;
    use crate::layouts::zoned::ZonedMetadata;
    use crate::layouts::zoned::reader::ZonedReader;
    use crate::layouts::zoned::writer::ZonedLayoutOptions;
    use crate::layouts::zoned::writer::ZonedStrategy;
    use crate::layouts::zoned::zoned_v1_id;
    use crate::plan::physical::Zoned as ZonedPlanEncoding;
    use crate::scan::metrics::ScanUsage;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::segments::CountingSegmentSource;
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
            ZonedLayoutOptions::with_one_default_zone(NonZeroU32::new(3).vortex_expect("non zero")),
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
    fn projection_skips_null_zones_and_preserves_selected_positions() -> VortexResult<()> {
        let (segments, layout) = nullable_layout();
        block_on(|handle| async {
            let session = session_with_handle(handle);
            let data = layout.slot(0)?.vortex_expect("data");
            let first_segment = data.slot(0)?.vortex_expect("first chunk").segment_ids()[0];
            let source = Arc::new(FailOnceZoneSource {
                inner: segments,
                target: first_segment,
                calls: AtomicUsize::new(0),
            });
            let reader = layout.new_reader(
                "".into(),
                Arc::clone(&source) as Arc<dyn SegmentSource>,
                &session,
                &Default::default(),
            )?;
            let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
            let expr = vortex_expr::cast(root(), dtype).bind(reader.dtype())?;
            let mut ctx = session.create_execution_ctx();
            let skipped = reader
                .projection_evaluation(&(0..3), &expr, MaskFuture::new_true(3))?
                .await?;
            let nulls = PrimitiveArray::from_option_iter([None::<i64>; 3]).into_array();
            assert_arrays_eq!(skipped, nulls, &mut ctx);
            let mask = Mask::from_iter([true, false, true, false, true, true, false]);
            let result = reader
                .projection_evaluation(&(1..8), &expr, MaskFuture::ready(mask))?
                .await?;
            let expected = PrimitiveArray::from_option_iter([None, Some(1i64), Some(3), None]);
            assert_arrays_eq!(result, expected.into_array(), &mut ctx);
            assert_eq!(source.calls.load(Ordering::SeqCst), 0);
            Ok(())
        })
    }

    #[test]
    fn projection_reuses_completed_pruning_result_across_splits() -> VortexResult<()> {
        let (segments, layout) = nullable_layout();
        block_on(|handle| async {
            let session = session_with_handle(handle);
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
            let expr = vortex_expr::cast(root(), dtype).bind(reader.dtype())?;
            for rows in [0..3, 6..9] {
                let result = reader
                    .projection_evaluation(&rows, &expr, MaskFuture::new_true(3))?
                    .await?;
                assert_eq!(result.len(), 3);
            }

            // A cache miss would return an unpolled future even with the zone table loaded.
            let reader = reader
                .as_any()
                .downcast_ref::<ZonedReader>()
                .vortex_expect("zoned reader");
            let pruning = reader.projection_pruning(&expr);
            assert_eq!(pruning.len(), 1);
            let (_, futures) = &pruning[0];
            assert!(matches!(futures.result.peek(), Some(Ok(_))));
            Ok(())
        })
    }

    fn nullable_layout() -> (Arc<dyn SegmentSource>, LayoutRef) {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = ZonedStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            FlatLayoutStrategy::default(),
            ZonedLayoutOptions::with_one_default_zone(NonZeroU32::new(3).vortex_expect("non zero")),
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
        (segments, layout)
    }

    #[test]
    fn test_default_zoned_null_count_pruning_mask() {
        let (segments, layout) = nullable_layout();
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
    ///
    /// Only a file holds such a layout: `vortex.zoned` does not check the zone count when it is
    /// read, and a layout cannot be built with one.
    #[rstest]
    #[case::too_few_zones(2)]
    #[case::too_many_zones(5)]
    #[should_panic(expected = "zone count must cover 9 rows of")]
    fn new_reader_rejects_mismatched_zone_count(
        #[from(stats_layout)] (segments, layout): (Arc<dyn SegmentSource>, LayoutRef),
        #[case] zone_len: u32,
    ) {
        let metadata = ZonedMetadata {
            zone_len,
            aggregate_specs: layout.as_::<Zoned>().aggregate_specs(0).unwrap(),
            logical_stats: true,
        };
        let read_ctx = ReadContext::new([]);
        let invalid_layout = Zoned
            .deserialize(
                LayoutDeserialization {
                    serialized_id: zoned_v1_id(),
                    dtype: layout.dtype(),
                    row_count: layout.row_count(),
                    metadata: &metadata.serialize(),
                    segment_ids: vec![],
                    children: layout_children(layout.children().unwrap()).as_ref(),
                },
                &LayoutBuildContext {
                    session: &VortexSession::empty(),
                    array_read_ctx: &read_ctx,
                },
            )
            .unwrap();

        block_on(|handle| async {
            let session = session_with_handle(handle);
            invalid_layout.new_reader("".into(), segments, &session, &Default::default())
        })
        .unwrap();
    }

    /// A zone map none of whose aggregates has a state for the column has nothing to prune with,
    /// so the layout reads and plans its data child directly.
    #[test]
    fn stateless_aggregates_read_data_child() -> VortexResult<()> {
        // An integer column has no NaN count.
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let aggregate_fns = Arc::from([vortex_aggregates::stat_aggregate_fn(Stat::NaNCount)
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
        let counting = CountingSegmentSource::new(segments);
        let segments = Arc::new(counting.clone());

        block_on(|handle| async {
            let session = session_with_handle(handle);
            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let filter =
                and(gt_eq(root(), lit(7i32)), lt(root(), lit(10i32))).bind(reader.dtype())?;
            let mut stream = ScanBuilder::new(session.clone(), reader)
                .with_filter(filter)
                .with_usage(Arc::clone(&usage))
                .prepare()?
                .execute_stream(None)?;

            // The zone table is in memory. The last chunk's projection should already
            // be registered for coalescing, but the filter has not polled it yet.
            let registered = counting.requested_segments();
            let polled = counting.polled_segments();
            assert_eq!(polled.len(), 1);
            assert_eq!(registered.len(), 2);
            assert_eq!(usage.snapshot().splits_attempted, 0);

            let mut ctx = session.create_execution_ctx();
            let mut values = Vec::new();
            while let Some(chunk) = stream.next().await {
                let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
                values.extend(prim.into_buffer::<i32>().iter().copied());
            }

            assert_eq!(values, vec![7, 8, 9]);
            // Unpolled requests can widen a physical read, so check registrations too.
            let polled = counting.polled_segments();
            assert!(
                counting
                    .requested_segments()
                    .iter()
                    .all(|id| polled.contains(id))
            );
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
