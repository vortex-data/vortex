// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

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
        Arc::from([stat.aggregate_fn().vortex_expect("stat with an aggregate")]);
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
            aggregate_fns: Some(Arc::from([stat
                .aggregate_fn()
                .vortex_expect("stat with an aggregate")])),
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
    let zone_map = |written: &LayoutRef| -> VortexResult<_> {
        let zone_map = &written.as_::<Zoned>().zone_maps()[0];
        Ok((
            written.slot(1)?.vortex_expect("zones child"),
            NonZeroUsize::new(zone_map.zone_len()).vortex_expect("non zero"),
            Arc::clone(zone_map.aggregate_fns()),
        ))
    };
    Ok(ZonedLayout::try_new_with_zone_maps(
        by_max.slot(0)?.vortex_expect("data child"),
        [zone_map(&by_max)?, zone_map(&by_min)?],
    )?
    .into_layout())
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

/// A reader prunes with the first zone map and ignores the others. For `9 <= x < 13`, the max
/// of the 4-row zones prunes the rows below 8. The min of the 6-row zones would prune the rows
/// from 18, but it is the second zone map.
#[test]
fn a_reader_prunes_with_the_first_zone_map() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = written_two_zone_maps(&segments)?;

    let kept = prune(&layout, segments, (9, 13), 0..WRITTEN_ROWS)?;

    assert_eq!(kept, Mask::from_iter((0..WRITTEN_ROWS).map(|row| row >= 8)));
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
