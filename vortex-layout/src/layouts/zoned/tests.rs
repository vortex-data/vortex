// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::stats::Stat;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::and;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_io::runtime::Handle;
use vortex_io::runtime::single::block_on;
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
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::writer::ZonedLayoutOptions;
use crate::layouts::zoned::writer::ZonedStrategy;
use crate::segments::CountingSegmentSource;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::session::LayoutSession;

const ROWS: u64 = 9;
/// The number of rows that [`write_zoned`] writes.
const WRITTEN_ROWS: u64 = 24;

fn column_dtype() -> DType {
    DType::Primitive(PType::I32, Nullability::NonNullable)
}

fn data() -> LayoutRef {
    FlatLayout::new(
        ROWS,
        column_dtype(),
        SegmentId::from(0),
        ReadContext::new([]),
    )
    .into_layout()
}

/// A zone map that stores `stat` for zones of `zone_len` rows, with its table in `segment`.
fn zone_map(
    stat: Stat,
    zone_len: usize,
    segment: u32,
) -> (LayoutRef, NonZeroUsize, Arc<[AggregateFnRef]>) {
    let aggregate_fns: Arc<[AggregateFnRef]> =
        Arc::from([
            vortex_aggregates::stat_aggregate_fn(stat).vortex_expect("stat with an aggregate")
        ]);
    let zones = FlatLayout::new(
        ROWS.div_ceil(zone_len as u64),
        aggregate_stats_table_dtype(&column_dtype(), &aggregate_fns),
        SegmentId::from(segment),
        ReadContext::new([]),
    );
    (
        zones.into_layout(),
        NonZeroUsize::new(zone_len).vortex_expect("non zero"),
        aggregate_fns,
    )
}

/// A layout with the max of 3-row zones and the min of 2-row zones.
fn two_zone_maps() -> VortexResult<LayoutRef> {
    Ok(ZonedLayout::try_new_with_zone_maps(
        data(),
        [zone_map(Stat::Max, 3, 1), zone_map(Stat::Min, 2, 2)],
    )?
    .into_layout())
}

#[test]
fn zone_maps_are_children_after_the_data() -> VortexResult<()> {
    let layout = two_zone_maps()?;
    let zoned = layout.as_::<Zoned>();

    let zone_lens: Vec<_> = zoned.zone_maps().iter().map(|z| z.zone_len()).collect();
    assert_eq!(zone_lens, [3, 2]);
    assert_eq!(zoned.present_aggregates().len(), 2);

    let names: Vec<_> = layout.child_names().collect();
    assert_eq!(names, ["data".into(), "zones_0".into(), "zones_1".into()]);

    let children = layout.children()?;
    assert_eq!(children[0].dtype(), &column_dtype());
    for (zone_map, zones) in zoned.zone_maps().iter().zip(&children[1..]) {
        assert_eq!(
            zones.dtype(),
            &aggregate_stats_table_dtype(&column_dtype(), zone_map.aggregate_fns())
        );
        assert_eq!(zones.row_count(), ROWS.div_ceil(zone_map.zone_len() as u64));
    }
    Ok(())
}

#[test]
fn a_layout_needs_a_zone_map() {
    assert!(ZonedLayout::try_new_with_zone_maps(data(), []).is_err());
}

fn session_with_handle(handle: Handle) -> VortexSession {
    VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with_handle(handle)
}

/// Writes the rows `0..WRITTEN_ROWS` to `segments` with one zone map that stores `stat` for
/// zones of `zone_len` rows.
fn write_zoned(
    segments: &Arc<TestSegments>,
    zone_len: usize,
    stat: Stat,
) -> VortexResult<LayoutRef> {
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            block_size: NonZeroUsize::new(zone_len).vortex_expect("non zero"),
            aggregate_fns: Some(Arc::from([
                vortex_aggregates::stat_aggregate_fn(stat).vortex_expect("stat with an aggregate")
            ])),
            ..Default::default()
        },
    );
    let (ptr, eof) = SequenceId::root().split();
    let stream = PrimitiveArray::from_iter(0..i32::try_from(WRITTEN_ROWS)?)
        .into_array()
        .to_array_stream()
        .sequenced(ptr);
    let sink = Arc::<TestSegments>::clone(segments);
    block_on(|handle| async move {
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                sink,
                stream,
                eof,
                &session_with_handle(handle),
            )
            .await
    })
}

/// The rows `0..WRITTEN_ROWS` with the max of 4-row zones and the min of 6-row zones.
fn written_two_zone_maps(segments: &Arc<TestSegments>) -> VortexResult<LayoutRef> {
    let by_max = write_zoned(segments, 4, Stat::Max)?;
    let by_min = write_zoned(segments, 6, Stat::Min)?;
    Ok(ZonedLayout::try_new_with_zone_maps(
        by_max.slot(0)?.vortex_expect("data child"),
        [written_zone_map(&by_max)?, written_zone_map(&by_min)?],
    )?
    .into_layout())
}

/// The zone map of `written`, a layout with one, and the layout of its table.
fn written_zone_map(
    written: &LayoutRef,
) -> VortexResult<(LayoutRef, NonZeroUsize, Arc<[AggregateFnRef]>)> {
    let zone_map = &written.as_::<Zoned>().zone_maps()[0];
    Ok((
        written.slot(1)?.vortex_expect("zones child"),
        NonZeroUsize::new(zone_map.zone_len()).vortex_expect("non zero"),
        Arc::clone(zone_map.aggregate_fns()),
    ))
}

/// The rows of `row_range` that pruning with `lower <= x < upper` keeps.
fn prune(
    layout: &LayoutRef,
    segments: Arc<dyn SegmentSource>,
    (lower, upper): (i32, i32),
    row_range: Range<u64>,
) -> VortexResult<Mask> {
    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
        let filter = and(gt_eq(root(), lit(lower)), lt(root(), lit(upper))).bind(reader.dtype())?;
        let len = usize::try_from(row_range.end - row_range.start)?;
        reader
            .pruning_evaluation(&row_range, &filter, Mask::new_true(len))?
            .await
    })
}

/// Zone maps of different zone lengths each prune their own zones. For `9 <= x < 13`, the max of
/// the 4-row zones prunes the rows below 8, and the min of the 6-row zones prunes the rows from
/// 18.
#[rstest]
#[case::whole_column(0..WRITTEN_ROWS)]
#[case::unaligned_with_both_zone_lengths(5..21)]
#[case::inside_one_zone_of_each(9..11)]
#[case::pruned_by_the_first_zone_map(1..7)]
fn every_zone_map_prunes(#[case] row_range: Range<u64>) -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = written_two_zone_maps(&segments)?;

    let kept = prune(&layout, segments, (9, 13), row_range.clone())?;

    assert_eq!(
        kept,
        Mask::from_iter(row_range.map(|row| (8..18).contains(&row)))
    );
    Ok(())
}

/// A plan uses the first zone map too. The metadata stores one zone map, so a layout with
/// several is not written with only its first.
#[test]
fn several_zone_maps_are_planned_but_not_serialized() -> VortexResult<()> {
    let layout = two_zone_maps()?;

    layout.new_plan()?;
    let error = LayoutPlugin::serialize(&Zoned, layout.as_ref(), &VortexSession::empty())
        .err()
        .vortex_expect("a layout with several zone maps is not serialized");
    assert!(
        error
            .to_string()
            .contains("cannot be written as vortex.zoned"),
        "{error}"
    );
    Ok(())
}

/// A range with no rows left to prune requests no segment: its zone table cannot change the
/// result.
#[test]
fn a_range_without_rows_requests_no_zone_table() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = write_zoned(&segments, 4, Stat::Max)?;
    let counting = CountingSegmentSource::new(segments);
    let source = Arc::new(counting.clone());

    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), source, &session, &Default::default())?;
        let filter = gt_eq(root(), lit(9)).bind(reader.dtype())?;
        let len = usize::try_from(WRITTEN_ROWS)?;

        let kept = reader
            .pruning_evaluation(&(0..WRITTEN_ROWS), &filter, Mask::new_false(len))?
            .await?;

        assert!(kept.all_false());
        assert_eq!(counting.requests(), 0);
        Ok(())
    })
}

/// Every zone table the filter can use is requested before the result is polled, so that the
/// segment source can coalesce the reads. The tables are then read together, even where the first
/// zone map prunes every row.
#[test]
fn zone_tables_are_requested_together() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = written_two_zone_maps(&segments)?;
    let mut zone_tables = Vec::new();
    for zones_child in 1..=2 {
        let zone_table = layout.slot(zones_child)?.vortex_expect("zones child");
        zone_tables.extend(zone_table.segment_ids());
    }
    let counting = CountingSegmentSource::new(segments);
    let source = Arc::new(counting.clone());

    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), source, &session, &Default::default())?;
        let filter = and(gt_eq(root(), lit(100)), lt(root(), lit(200))).bind(reader.dtype())?;
        let kept = reader.pruning_evaluation(
            &(0..WRITTEN_ROWS),
            &filter,
            Mask::new_true(usize::try_from(WRITTEN_ROWS)?),
        )?;

        let requested = counting.requested_segments();
        assert!(zone_tables.iter().all(|id| requested.contains(id)));
        assert!(counting.polled_segments().is_empty());

        assert!(kept.await?.all_false());
        let polled = counting.polled_segments();
        assert!(zone_tables.iter().all(|id| polled.contains(id)));
        Ok(())
    })
}

/// A zone map the reader cannot prune with is left out, and a zone map after it still prunes
/// with its own table. For `9 <= x < 13`, the min of the 6-row zones prunes the rows from 18.
#[test]
fn a_zone_map_after_an_unreadable_one_prunes() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let by_min = write_zoned(&segments, 6, Stat::Min)?;
    // A zone map that stores no aggregates has a table without fields, which is never read.
    let no_aggregates: Arc<[AggregateFnRef]> = Arc::from([]);
    let unreadable = FlatLayout::new(
        WRITTEN_ROWS.div_ceil(4),
        aggregate_stats_table_dtype(by_min.dtype(), &no_aggregates),
        SegmentId::from(0),
        ReadContext::new([]),
    );
    let layout = ZonedLayout::try_new_with_zone_maps(
        by_min.slot(0)?.vortex_expect("data child"),
        [
            (
                unreadable.into_layout(),
                NonZeroUsize::new(4).vortex_expect("non zero"),
                no_aggregates,
            ),
            written_zone_map(&by_min)?,
        ],
    )?
    .into_layout();

    let kept = prune(&layout, segments, (9, 13), 0..WRITTEN_ROWS)?;

    assert_eq!(kept, Mask::from_iter((0..WRITTEN_ROWS).map(|row| row < 18)));
    Ok(())
}

/// A zone table is read only for a filter that reads a statistic it stores. `9 <= x < 13` reads
/// the max and the min, so a table of null counts is left unread and prunes nothing.
#[rstest]
#[case::stores_a_statistic(Stat::Max, true)]
#[case::stores_another_statistic(Stat::NullCount, false)]
fn a_zone_table_is_read_only_for_a_statistic_it_stores(
    #[case] stat: Stat,
    #[case] reads_the_table: bool,
) -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = write_zoned(&segments, 4, stat)?;
    let zone_table = layout.slot(1)?.vortex_expect("zones child").segment_ids();
    let counting = CountingSegmentSource::new(segments);

    let kept = prune(
        &layout,
        Arc::new(counting.clone()),
        (9, 13),
        0..WRITTEN_ROWS,
    )?;

    let requested = counting.requested_segments();
    assert_eq!(
        zone_table.iter().any(|id| requested.contains(id)),
        reads_the_table
    );
    let first_kept = if reads_the_table { 8 } else { 0 };
    assert_eq!(
        kept,
        Mask::from_iter((0..WRITTEN_ROWS).map(|row| row >= first_kept))
    );
    Ok(())
}

/// Each zone map of a layout is asked on its own. `x < 13` reads the min only, so the table of
/// maxes is left unread while the min of the 6-row zones prunes the rows from 18.
#[test]
fn a_filter_reads_only_the_zone_tables_it_can_use() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = written_two_zone_maps(&segments)?;
    let by_max = layout.slot(1)?.vortex_expect("zones child").segment_ids();
    let by_min = layout.slot(2)?.vortex_expect("zones child").segment_ids();
    let counting = CountingSegmentSource::new(segments);
    let source = Arc::new(counting.clone());

    let kept = block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), source, &session, &Default::default())?;
        let filter = lt(root(), lit(13)).bind(reader.dtype())?;
        reader
            .pruning_evaluation(
                &(0..WRITTEN_ROWS),
                &filter,
                Mask::new_true(usize::try_from(WRITTEN_ROWS)?),
            )?
            .await
    })?;

    let requested = counting.requested_segments();
    assert!(by_min.iter().all(|id| requested.contains(id)));
    assert!(!by_max.iter().any(|id| requested.contains(id)));
    assert_eq!(kept, Mask::from_iter((0..WRITTEN_ROWS).map(|row| row < 18)));
    Ok(())
}
