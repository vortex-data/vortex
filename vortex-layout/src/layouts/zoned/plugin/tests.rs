// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::StreamExt;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::null_count::NullCount;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::assert_arrays_eq;
use vortex_array::test_harness::check_metadata;
use vortex_buffer::Buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::Expression;
use vortex_expr::and;
use vortex_expr::gt_eq;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_io::runtime::Handle;
use vortex_io::runtime::single::block_on;
use vortex_io::segments::SegmentId;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_utils::aliases::hash_set::HashSet;

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::VTable;
use crate::children::layout_children;
use crate::layouts::chunked::Chunked;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::flat::Flat;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::zoned::ZoneMapSpec;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::ZonedPlugin;
use crate::layouts::zoned::plugin::zoned_v2_id;
use crate::layouts::zoned::writer::ZoneMapAggregates;
use crate::layouts::zoned::writer::ZoneMapOptions;
use crate::layouts::zoned::writer::ZonedLayoutOptions;
use crate::layouts::zoned::writer::ZonedStrategy;
use crate::scan::scan_builder::ScanBuilder;
use crate::segments::RecordingSegments;
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::session::LayoutSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// The fixture column: the integers `0..ROW_COUNT`, in order.
const ROW_COUNT: u64 = 24;

fn session_with_handle(handle: Handle) -> VortexSession {
    VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with_handle(handle)
}

fn max() -> AggregateFnRef {
    Max.bind(NumericalAggregateOpts::default())
}

fn min() -> AggregateFnRef {
    Min.bind(NumericalAggregateOpts::default())
}

fn null_count() -> AggregateFnRef {
    NullCount.bind(EmptyOptions)
}

/// Options for one zone map of `zone_len`-row zones that stores `aggregate_fns`.
fn zone_map_options(
    zone_len: usize,
    aggregate_fns: Vec<AggregateFnRef>,
) -> VortexResult<ZoneMapOptions> {
    Ok(ZoneMapOptions {
        zone_len: NonZeroU32::try_from(u32::try_from(zone_len)?)?,
        aggregates: ZoneMapAggregates::Set(aggregate_fns.into()),
    })
}

fn fixture() -> VortexResult<Vec<i32>> {
    Ok((0..i32::try_from(ROW_COUNT)?).collect())
}

fn chunked_stream(values: &[i32], chunk_len: usize) -> ArrayRef {
    ChunkedArray::from_iter(
        values
            .chunks(chunk_len)
            .map(|chunk| chunk.iter().copied().collect::<Buffer<i32>>().into_array()),
    )
    .into_array()
}

/// Writes the fixture column with one zone map of `zone_len`-row zones, and returns the data
/// child with that zone map.
fn write_zone_map(
    segments: &Arc<TestSegments>,
    zone_len: usize,
    aggregate_fns: Vec<AggregateFnRef>,
) -> VortexResult<(LayoutRef, (ZoneMapSpec, LayoutRef))> {
    write_zone_map_of(segments, &fixture()?, zone_len, aggregate_fns)
}

/// Writes `values` with the zoned writer and one zone map of `zone_len`-row zones, and returns
/// the data child with that zone map.
fn write_zone_map_of(
    segments: &Arc<TestSegments>,
    values: &[i32],
    zone_len: usize,
    aggregate_fns: Vec<AggregateFnRef>,
) -> VortexResult<(LayoutRef, (ZoneMapSpec, LayoutRef))> {
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            zone_maps: vec![zone_map_options(zone_len, aggregate_fns)?],
            ..Default::default()
        },
    );
    // One chunk per zone, so no pieces are merged.
    let layout = write(
        segments,
        &strategy,
        chunked_stream(values, zone_len),
        ArrayContext::empty().into(),
    )?;

    let data = layout
        .slot(0)?
        .ok_or_else(|| vortex_err!("zoned layout has no data child"))?;
    let table = layout
        .slot(1)?
        .ok_or_else(|| vortex_err!("zoned layout has no zones child"))?;
    let spec = ZoneMapSpec::try_new(
        layout.dtype(),
        NonZeroUsize::new(zone_len).vortex_expect("non zero"),
        layout.as_::<Zoned>().aggregate_fns(),
    )?;
    Ok((data, (spec, table)))
}

fn write(
    segments: &Arc<TestSegments>,
    strategy: &dyn LayoutStrategy,
    array: ArrayRef,
    ctx: LayoutWriterContext,
) -> VortexResult<LayoutRef> {
    let (ptr, eof) = SequenceId::root().split();
    let sink = Arc::<TestSegments>::clone(segments);
    block_on(|handle| async move {
        strategy
            .write_stream(
                ctx,
                sink,
                array.to_array_stream().sequenced(ptr),
                eof,
                &session_with_handle(handle),
            )
            .await
    })
}

/// Writes `values` in chunks of `chunk_len` rows with [`ZonedStrategy`] and one zone map for each
/// zone length and its aggregates.
fn write_zone_maps(
    segments: &Arc<TestSegments>,
    values: &[i32],
    chunk_len: usize,
    zone_maps: Vec<(usize, Vec<AggregateFnRef>)>,
    ctx: LayoutWriterContext,
) -> VortexResult<LayoutRef> {
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            zone_maps: zone_maps
                .into_iter()
                .map(|(zone_len, aggregate_fns)| zone_map_options(zone_len, aggregate_fns))
                .collect::<VortexResult<_>>()?,
            ..Default::default()
        },
    );
    write(segments, &strategy, chunked_stream(values, chunk_len), ctx)
}

/// Reads the whole of `table`, the layout of a zone table.
fn read_table(table: &LayoutRef, segments: Arc<dyn SegmentSource>) -> VortexResult<ArrayRef> {
    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = table.new_reader("".into(), segments, &session, &Default::default())?;
        let row_count = table.row_count();
        reader
            .projection_evaluation(
                &(0..row_count),
                &root().bind(reader.dtype())?,
                MaskFuture::new_true(usize::try_from(row_count)?),
            )?
            .await
    })
}

/// Builds a zoned layout over the fixture column with one zone map for each zone length and its
/// aggregates, then reads it back from its serialized form.
fn zoned(
    segments: &Arc<TestSegments>,
    zone_maps: Vec<(usize, Vec<AggregateFnRef>)>,
) -> VortexResult<LayoutRef> {
    let mut data = None;
    let mut written = Vec::new();
    for (zone_len, aggregate_fns) in zone_maps {
        let (zone_map_data, zone_map) = write_zone_map(segments, zone_len, aggregate_fns)?;
        data.get_or_insert(zone_map_data);
        written.push(zone_map);
    }
    let data = data.ok_or_else(|| vortex_err!("no zone maps"))?;
    reopen(&ZonedLayout::try_new_zone_maps(data, written)?.into_layout())
}

/// Rebuilds `layout` from its serialized ID and metadata, as a file reader does.
fn reopen(layout: &LayoutRef) -> VortexResult<LayoutRef> {
    let session = VortexSession::empty();
    let serialized = ZonedPlugin.serialize(layout.as_ref(), &session)?;
    let read_ctx = ReadContext::new([]);
    let children = layout_children(layout.children()?);
    ZonedPlugin.deserialize(
        LayoutDeserialization {
            serialized_id: serialized.serialized_id,
            dtype: layout.dtype(),
            row_count: layout.row_count(),
            metadata: &serialized.metadata,
            segment_ids: vec![],
            children: children.as_ref(),
        },
        &LayoutBuildContext {
            session: &session,
            array_read_ctx: &read_ctx,
        },
    )
}

/// The segments of zone map `slot` of a zoned layout.
fn zone_map_segments(layout: &LayoutRef, slot: usize) -> VortexResult<Vec<SegmentId>> {
    Ok(layout
        .slot(slot + 1)?
        .ok_or_else(|| vortex_err!("no zone map {slot}"))?
        .segment_ids())
}

/// `lower <= x < upper`, which is false for a zone whose max is below `lower` or whose min is at
/// least `upper`.
fn between(lower: i32, upper: i32) -> Expression {
    and(gt_eq(root(), lit(lower)), lt(root(), lit(upper)))
}

/// Evaluates the pruning of `filter` over `row_range`, returning the rows that survive.
fn prune(
    layout: &LayoutRef,
    segments: Arc<dyn SegmentSource>,
    filter: Expression,
    row_range: Range<u64>,
) -> VortexResult<Mask> {
    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
        let filter = filter.bind(reader.dtype())?;
        let len = usize::try_from(row_range.end - row_range.start)?;
        reader
            .pruning_evaluation(&row_range, &filter, Mask::new_true(len))?
            .await
    })
}

fn rows_kept(row_range: Range<u64>, kept: Range<u64>) -> Mask {
    Mask::from_iter(row_range.map(|row| kept.contains(&row)))
}

/// Zone maps of different zone lengths each prune their own zones: the max of the 4-row zones
/// prunes rows below 8, and the min of the 6-row zones prunes rows from 18.
#[rstest]
#[case::whole_column(0..ROW_COUNT)]
#[case::unaligned_with_both_zone_lengths(5..21)]
#[case::inside_one_zone_of_each(9..11)]
#[case::pruned_by_the_first_zone_map(1..7)]
fn every_zone_map_prunes(#[case] row_range: Range<u64>) -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![min()])])?;

    let kept = prune(&layout, segments, between(9, 13), row_range.clone())?;

    assert_eq!(kept, rows_kept(row_range, 8..18));
    Ok(())
}

/// The filter reads only the max, so the zone map that stores only null counts is never read.
#[test]
fn zone_map_without_the_statistic_is_not_read() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![null_count()])])?;
    let recording = RecordingSegments::new(segments);

    let kept = prune(
        &layout,
        Arc::<RecordingSegments>::clone(&recording),
        gt_eq(root(), lit(9i32)),
        0..ROW_COUNT,
    )?;

    assert_eq!(kept, rows_kept(0..ROW_COUNT, 8..ROW_COUNT));
    assert!(recording.requested_any(&zone_map_segments(&layout, 0)?));
    assert!(!recording.requested_any(&zone_map_segments(&layout, 1)?));
    Ok(())
}

/// The first zone map prunes every row, so the second one is never read although it stores a
/// statistic that the filter reads.
#[test]
fn zone_map_after_full_pruning_is_not_read() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![min()])])?;
    let recording = RecordingSegments::new(segments);

    let kept = prune(
        &layout,
        Arc::<RecordingSegments>::clone(&recording),
        between(100, 200),
        0..ROW_COUNT,
    )?;

    assert!(kept.all_false());
    assert!(recording.requested_any(&zone_map_segments(&layout, 0)?));
    assert!(!recording.requested_any(&zone_map_segments(&layout, 1)?));
    Ok(())
}

#[test]
fn scan_returns_the_matching_rows() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![min()])])?;

    block_on(|handle| async move {
        let session = session_with_handle(handle);
        let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
        let filter = between(9, 13).bind(reader.dtype())?;
        let mut stream = ScanBuilder::new(session.clone(), reader)
            .with_filter(filter)
            .into_stream()?;

        let mut ctx = session.create_execution_ctx();
        let mut values = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            values.extend(chunk.into_buffer::<i32>().iter().copied());
        }
        assert_eq!(values, vec![9, 10, 11, 12]);
        Ok(())
    })
}

/// One zone map is written as `vortex.zoned`, several as `vortex.zoned.v2`, and both read back
/// with the same zone maps.
#[rstest]
#[case::one_zone_map(vec![(4, vec![max(), min()])], false)]
#[case::several_zone_maps(vec![(4, vec![max(), min()]), (6, vec![min()])], true)]
fn wire_id_follows_the_number_of_zone_maps(
    #[case] zone_maps: Vec<(usize, Vec<AggregateFnRef>)>,
    #[case] v2: bool,
) -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, zone_maps.clone())?;

    let serialized = ZonedPlugin.serialize(layout.as_ref(), &VortexSession::empty())?;
    assert_eq!(serialized.serialized_id == zoned_v2_id(), v2);
    if v2 {
        check_metadata("zoned_v2.metadata", &serialized.metadata);
    }

    let read = layout
        .as_::<Zoned>()
        .zone_maps()
        .iter()
        .map(|zone_map| {
            let aggregate_fns = zone_map
                .aggregate_fns()
                .ok_or_else(|| vortex_err!("unknown aggregate"))?;
            Ok((zone_map.zone_len(), aggregate_fns.to_vec()))
        })
        .collect::<VortexResult<Vec<_>>>()?;
    assert_eq!(read, zone_maps);
    Ok(())
}

/// A child after the zone maps is ignored, so that a later writer can append one.
#[test]
fn trailing_child_is_ignored() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![min()])])?;
    let mut children = layout.children()?;
    children.push(Arc::clone(&children[0]));
    let session = VortexSession::empty();
    let serialized = ZonedPlugin.serialize(layout.as_ref(), &session)?;
    let read_ctx = ReadContext::new([]);

    let reopened = ZonedPlugin.deserialize(
        LayoutDeserialization {
            serialized_id: serialized.serialized_id,
            dtype: layout.dtype(),
            row_count: layout.row_count(),
            metadata: &serialized.metadata,
            segment_ids: vec![],
            children: layout_children(children).as_ref(),
        },
        &LayoutBuildContext {
            session: &session,
            array_read_ctx: &read_ctx,
        },
    )?;

    assert_eq!(reopened.nslots(), 3);
    let kept = prune(&reopened, segments, between(9, 13), 0..ROW_COUNT)?;
    assert_eq!(kept, rows_kept(0..ROW_COUNT, 8..18));
    Ok(())
}

/// A zone table must have one row for each zone of its zone length.
#[test]
fn zone_count_must_cover_the_data() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let (data, (spec, table)) = write_zone_map(&segments, 4, vec![max()])?;
    let aggregate_fns = spec
        .aggregate_fns()
        .ok_or_else(|| vortex_err!("unknown aggregate"))?;
    let wrong_zone_len = ZoneMapSpec::try_new(
        data.dtype(),
        NonZeroUsize::new(5).vortex_expect("non zero"),
        Arc::clone(aggregate_fns),
    )?;

    let error = ZonedLayout::try_new_zone_maps(data, vec![(wrong_zone_len, table)])
        .err()
        .ok_or_else(|| vortex_err!("layout was accepted"))?;

    assert!(
        error
            .to_string()
            .contains("a zone map must cover 24 rows with 5-row zones"),
        "{error}"
    );
    Ok(())
}

#[test]
fn layout_needs_a_zone_map() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let (data, _) = write_zone_map(&segments, 4, vec![max()])?;

    assert!(ZonedLayout::try_new_zone_maps(data, vec![]).is_err());
    Ok(())
}

/// Each zone table is the one written from one chunk per zone, where no pieces are merged,
/// however the input is chunked: smaller than, larger than, or unaligned with the zones.
#[rstest]
fn zone_tables_do_not_depend_on_chunking(
    #[values(1, 3, 7, 16, 50)] chunk_len: usize,
) -> VortexResult<()> {
    // 48 rows, so the final zone of each zone map is short.
    let values: Vec<i32> = (0..48).map(|i| (i * 37) % 23).collect();
    let zone_maps = vec![(5, vec![max(), min()]), (8, vec![min()])];
    let segments = Arc::new(TestSegments::default());

    let layout = write_zone_maps(
        &segments,
        &values,
        chunk_len,
        zone_maps.clone(),
        ArrayContext::empty().into(),
    )?;

    assert!(layout.is::<Zoned>());
    for (slot, (zone_len, aggregate_fns)) in zone_maps.into_iter().enumerate() {
        let table = layout
            .slot(slot + 1)?
            .ok_or_else(|| vortex_err!("no zone map {slot}"))?;
        let (_, (_, expected)) = write_zone_map_of(&segments, &values, zone_len, aggregate_fns)?;
        assert_eq!(table.row_count(), values.len().div_ceil(zone_len) as u64);
        assert_arrays_eq!(
            read_table(&table, Arc::<TestSegments>::clone(&segments))?,
            read_table(&expected, Arc::<TestSegments>::clone(&segments))?,
            &mut SESSION.create_execution_ctx()
        );
    }
    Ok(())
}

#[test]
fn written_zone_maps_prune() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = write_zone_maps(
        &segments,
        &fixture()?,
        5,
        vec![(4, vec![max()]), (6, vec![min()])],
        ArrayContext::empty().into(),
    )?;

    let kept = prune(&layout, segments, between(9, 13), 0..ROW_COUNT)?;

    assert_eq!(kept, rows_kept(0..ROW_COUNT, 8..18));
    Ok(())
}

/// A write that does not permit `vortex.zoned.v2` fails for a column with several zone maps,
/// and still writes a column with one.
#[rstest]
#[case::one_zone_map(vec![(4, vec![max()])], true)]
#[case::several_zone_maps(vec![(4, vec![max()]), (6, vec![min()])], false)]
fn several_zone_maps_need_v2(
    #[case] zone_maps: Vec<(usize, Vec<AggregateFnRef>)>,
    #[case] written: bool,
) -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let ctx =
        LayoutWriterContext::new(ArrayContext::empty()).with_allowed_layouts(HashSet::from_iter([
            VTable::id(&Zoned),
            VTable::id(&Chunked),
            VTable::id(&Flat),
        ]));

    let result = write_zone_maps(&segments, &fixture()?, 5, zone_maps, ctx);

    match result {
        Ok(layout) => assert!(written && layout.is::<Zoned>()),
        Err(error) => assert!(
            !written && error.to_string().contains("vortex.zoned.v2"),
            "{error}"
        ),
    }
    Ok(())
}

#[test]
fn forbidden_aggregate_fails_the_write() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let ctx = LayoutWriterContext::new(ArrayContext::empty())
        .with_allowed_aggregates(HashSet::from_iter([Min.id()]));

    let result = write_zone_maps(&segments, &fixture()?, 5, vec![(4, vec![max()])], ctx);

    assert!(result.is_err());
    Ok(())
}
