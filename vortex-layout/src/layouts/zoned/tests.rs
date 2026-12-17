// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use prost::Message;
use rstest::rstest;
use vortex_aggregates::is_sorted::make_is_sorted_partial_dtype;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::stats::Stat;
use vortex_array::test_harness::check_metadata;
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
use vortex_json::Json;
use vortex_mask::Mask;
use vortex_scan::execution::zone_map::aggregate_stats_table_dtype;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;
use vortex_temporal::datetime::TimeUnit;
use vortex_temporal::datetime::Timestamp;

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::LayoutStrategy;
use crate::children::layout_children;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
use crate::layouts::flat::FlatLayout;
use crate::layouts::flat::writer::FlatLayoutStrategy;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::plugin::ZoneMapMetadata;
use crate::layouts::zoned::plugin::ZonedMetadata;
use crate::layouts::zoned::plugin::ZonedV2Metadata;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::unknown_aggregate_spec;
use crate::layouts::zoned::writer::ZoneMapOptions;
use crate::layouts::zoned::writer::ZonedLayoutOptions;
use crate::layouts::zoned::writer::ZonedStrategy;
use crate::layouts::zoned::zoned_v1_id;
use crate::layouts::zoned::zoned_v2_id;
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

/// Rebuilds a zoned layout from what a file stores of it: its wire ID and metadata, and its
/// children, of which the first is the data.
fn read(
    serialized: &LayoutSerialization,
    children: Vec<LayoutRef>,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    let row_count = children[0].row_count();
    read_rows(serialized, row_count, children, session)
}

/// Like [`read`], for a layout of `row_count` rows.
fn read_rows(
    serialized: &LayoutSerialization,
    row_count: u64,
    children: Vec<LayoutRef>,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    let dtype = children[0].dtype().clone();
    let read_ctx = ReadContext::new([]);
    Zoned.deserialize(
        LayoutDeserialization {
            serialized_id: serialized.serialized_id,
            dtype: &dtype,
            row_count,
            metadata: &serialized.metadata,
            segment_ids: vec![],
            children: layout_children(children).as_ref(),
        },
        &LayoutBuildContext {
            session,
            array_read_ctx: &read_ctx,
        },
    )
}

/// Serializes `layout` and reads it back.
fn reopen(layout: &LayoutRef) -> VortexResult<LayoutRef> {
    let session = VortexSession::empty();
    let serialized = Zoned.serialize(layout.as_ref(), &session)?;
    read(&serialized, layout.children()?, &session)
}

/// The metadata of a zone map that stores `stat` for zones of `zone_len` rows.
fn zone_map_metadata(stat: Stat, zone_len: u32) -> VortexResult<ZoneMapMetadata> {
    let aggregate_fn =
        vortex_aggregates::stat_aggregate_fn(stat).vortex_expect("stat with an aggregate");
    Ok(ZoneMapMetadata {
        zone_len,
        aggregate_specs: vec![aggregate_fn.serialize_proto()?],
    })
}

/// What a file stores of a `vortex.zoned.v2` layout with `zone_maps`, whose statistics describe
/// the logical column.
fn v2(zone_maps: Vec<ZoneMapMetadata>) -> LayoutSerialization {
    let metadata = ZonedV2Metadata {
        zone_maps,
        logical_stats: true,
    };
    LayoutSerialization {
        serialized_id: zoned_v2_id(),
        metadata: metadata.encode_to_vec(),
    }
}

/// One zone map is written as `vortex.zoned`, which its older readers still read, and several as
/// `vortex.zoned.v2`. Both read back with the same zone maps, and still describe the logical
/// column.
#[rstest]
#[case::one_zone_map(vec![zone_map(Stat::Max, 3, 1)], "vortex.zoned")]
#[case::several_zone_maps(
    vec![zone_map(Stat::Max, 3, 1), zone_map(Stat::Min, 2, 2)],
    "vortex.zoned.v2"
)]
fn wire_id_follows_the_number_of_zone_maps(
    #[case] zone_maps: Vec<(LayoutRef, NonZeroUsize, Arc<[AggregateFnRef]>)>,
    #[case] wire_id: &str,
) -> VortexResult<()> {
    let layout = ZonedLayout::try_new_with_zone_maps(data(), zone_maps)?.into_layout();

    let serialized = Zoned.serialize(layout.as_ref(), &VortexSession::empty())?;
    assert_eq!(serialized.serialized_id.as_ref(), wire_id);

    let reopened = reopen(&layout)?;
    let zone_maps = |layout: &LayoutRef| -> Vec<_> {
        let zone_maps = layout.as_::<Zoned>().zone_maps().iter();
        zone_maps
            .map(|zone_map| (zone_map.zone_len(), Arc::clone(zone_map.aggregate_fns())))
            .collect()
    };
    assert_eq!(zone_maps(&reopened), zone_maps(&layout));
    assert!(layout.as_::<Zoned>().logical_stats);
    assert!(reopened.as_::<Zoned>().logical_stats);
    Ok(())
}

#[test]
fn v2_metadata_is_stable() -> VortexResult<()> {
    let serialized = Zoned.serialize(two_zone_maps()?.as_ref(), &VortexSession::empty())?;

    check_metadata("zoned_v2.metadata", &serialized.metadata);
    Ok(())
}

/// A child after the tables of the zone maps is ignored, so that a later writer can append one.
#[test]
fn a_trailing_child_is_ignored() -> VortexResult<()> {
    let layout = two_zone_maps()?;
    let session = VortexSession::empty();
    let serialized = Zoned.serialize(layout.as_ref(), &session)?;
    let mut children = layout.children()?;
    children.push(data());

    let read = read(&serialized, children, &session)?;

    let names: Vec<_> = read.child_names().collect();
    assert_eq!(names, ["data".into(), "zones_0".into(), "zones_1".into()]);
    assert_eq!(read.children()?.len(), 3);
    Ok(())
}

/// The tables hold the max of 3-row zones and the min of 2-row zones over [`ROWS`] rows.
#[rstest]
#[case::no_zone_maps(vec![], 0, "needs a zone map")]
#[case::a_table_is_missing(
    vec![(Stat::Max, 3), (Stat::Min, 2)],
    1,
    "needs a data child and their tables"
)]
#[case::zero_zone_length(vec![(Stat::Max, 3), (Stat::Min, 0)], 2, "zone length of zero")]
#[case::zone_count_does_not_cover_the_rows(
    vec![(Stat::Max, 3), (Stat::Min, 5)],
    2,
    "does not have one row for each zone of 5 rows"
)]
#[case::a_table_of_another_zone_map(
    vec![(Stat::Min, 3), (Stat::Max, 2)],
    2,
    "Child dtype mismatch: {vortex.max()=i32?} != {vortex.min()=i32?}"
)]
fn a_malformed_v2_layout_is_rejected(
    #[case] zone_maps: Vec<(Stat, u32)>,
    #[case] tables: usize,
    #[case] expected: &str,
) -> VortexResult<()> {
    let zone_maps = zone_maps
        .into_iter()
        .map(|(stat, zone_len)| zone_map_metadata(stat, zone_len))
        .collect::<VortexResult<_>>()?;
    let mut children = two_zone_maps()?.children()?;
    children.truncate(1 + tables);

    let error = read(&v2(zone_maps), children, &VortexSession::empty())
        .err()
        .vortex_expect("the layout is rejected");

    assert!(error.to_string().contains(expected), "{error}");
    Ok(())
}

#[test]
fn v2_metadata_must_be_a_protobuf_message() -> VortexResult<()> {
    let serialized = LayoutSerialization {
        serialized_id: zoned_v2_id(),
        metadata: vec![0xff],
    };

    let error = read(
        &serialized,
        two_zone_maps()?.children()?,
        &VortexSession::empty(),
    )
    .err()
    .vortex_expect("the layout is rejected");

    assert!(
        error
            .to_string()
            .contains("failed to decode Protobuf message"),
        "{error}"
    );
    Ok(())
}

/// The data child has the row count of the layout.
#[test]
fn a_v2_layout_needs_data_of_its_row_count() -> VortexResult<()> {
    let layout = two_zone_maps()?;
    let session = VortexSession::empty();
    let serialized = Zoned.serialize(layout.as_ref(), &session)?;

    let error = read_rows(&serialized, ROWS + 1, layout.children()?, &session)
        .err()
        .vortex_expect("the layout is rejected");

    assert!(error.to_string().contains("child_row_count(0)"), "{error}");
    Ok(())
}

/// A table with one row for each 2-row zone, which holds ints and so is the table of no zone map.
fn table_of_ints() -> LayoutRef {
    FlatLayout::new(
        ROWS.div_ceil(2),
        column_dtype(),
        SegmentId::from(1),
        ReadContext::new([]),
    )
    .into_layout()
}

/// A session that allows unknown plugins reads a zone map whose aggregate it does not know, and
/// does not prune with it. The dtype of the zone map's table is not checked, a zone map after it
/// keeps its own table, and the layout is written back with the metadata it was read from.
#[rstest]
#[case::v1(false)]
#[case::v2(true)]
fn an_unknown_aggregate_is_written_back(#[case] several: bool) -> VortexResult<()> {
    let unknown = unknown_aggregate_spec("vortex.test.unknown");
    let (known_table, ..) = zone_map(Stat::Max, 3, 2);
    let mut children = vec![data(), table_of_ints()];
    let serialized = if several {
        children.push(known_table);
        v2(vec![
            ZoneMapMetadata {
                zone_len: 2,
                aggregate_specs: vec![unknown],
            },
            zone_map_metadata(Stat::Max, 3)?,
        ])
    } else {
        let metadata = ZonedMetadata {
            zone_len: 2,
            aggregate_specs: Arc::new([unknown]),
            logical_stats: true,
        };
        LayoutSerialization {
            serialized_id: zoned_v1_id(),
            metadata: metadata.serialize(),
        }
    };
    let session = VortexSession::empty();
    session.allow_unknown();

    let layout = read(&serialized, children, &session)?;

    let zone_maps = layout.as_::<Zoned>().zone_maps();
    assert_eq!(zone_maps.len(), if several { 2 } else { 1 });
    assert!(!zone_maps[0].is_readable());
    assert!(zone_maps[1..].iter().all(|zone_map| zone_map.is_readable()));
    let written = Zoned.serialize(layout.as_ref(), &session)?;
    assert_eq!(written.serialized_id, serialized.serialized_id);
    assert_eq!(written.metadata, serialized.metadata);
    Ok(())
}

#[rstest]
#[case::v1(false)]
#[case::v2(true)]
fn retired_sortedness_round_trips_in_strict_sessions(
    #[case] with_null_count: bool,
    #[values(false, true)] strict: bool,
) -> VortexResult<()> {
    let session = VortexSession::empty();
    let timestamp = Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable);

    // The retired adapter serialized its boundaries as storage values.
    let state = make_is_sorted_partial_dtype(timestamp.storage_dtype());
    let dtype = DType::Extension(timestamp.erased());
    let data = FlatLayout::new(ROWS, dtype, SegmentId::from(0), ReadContext::new([])).into_layout();

    let id = "vortex.is_sorted[vortex.timestamp]";
    let name = format!("{id}(strict={strict})");
    let table = FlatLayout::new(
        ROWS.div_ceil(2),
        DType::struct_([(name.as_str(), state)], Nullability::NonNullable),
        SegmentId::from(1),
        ReadContext::new([]),
    )
    .into_layout();

    let mut children = vec![data, table];
    let mut retired = unknown_aggregate_spec(id);
    retired.metadata = Some(vec![u8::from(strict)]);

    let serialized = if with_null_count {
        let (counts, ..) = zone_map(Stat::NullCount, 3, 2);
        children.push(counts);

        v2(vec![
            ZoneMapMetadata {
                zone_len: 2,
                aggregate_specs: vec![retired],
            },
            zone_map_metadata(Stat::NullCount, 3)?,
        ])
    } else {
        let metadata = ZonedMetadata {
            zone_len: 2,
            logical_stats: true,
            aggregate_specs: Arc::new([retired]),
        };

        LayoutSerialization {
            serialized_id: zoned_v1_id(),
            metadata: metadata.serialize(),
        }
    };

    let layout = read(&serialized, children, &session)?;
    let maps = layout.as_::<Zoned>().zone_maps();
    assert!(!maps[0].is_readable());
    if with_null_count {
        assert!(maps[1].is_readable());
    }

    let written = Zoned.serialize(layout.as_ref(), &session)?;
    assert_eq!(written.serialized_id, serialized.serialized_id);
    assert_eq!(written.metadata, serialized.metadata);

    Ok(())
}

#[test]
fn old_zoned_json_min_max_leaves_data_readable() -> VortexResult<()> {
    block_on(|handle| async move {
        let session = session_with_handle(handle);
        vortex_json::initialize(&session);

        let storage = VarBinViewArray::from_iter_nullable_str([Some("2"), None, Some("1")]);
        let array = ExtensionArray::try_from_storage::<Json>(EmptyMetadata, storage.into_array())?
            .into_array();

        // The old writer ordered JSON by its UTF-8 storage. Its bounds were themselves JSON.
        let mut exec = session.create_execution_ctx();
        let max = array.slice(0..1)?.execute::<ExtensionArray>(&mut exec)?;
        let min = array.slice(2..3)?.execute::<ExtensionArray>(&mut exec)?;
        let options = NumericalAggregateOpts::skip_nans();
        let max_fn = Max.bind(options);
        let min_fn = Min.bind(options);
        let bounds = StructArray::from_fields(&[
            (max_fn.to_string(), max.into_array()),
            (min_fn.to_string(), min.into_array()),
        ])?;

        let metadata = ZonedMetadata {
            zone_len: 3,
            logical_stats: true,
            aggregate_specs: aggregate_specs_from_fns(&[max_fn, min_fn])?,
        };
        let serialized = LayoutSerialization {
            serialized_id: zoned_v1_id(),
            metadata: metadata.serialize(),
        };

        let segments = Arc::new(TestSegments::default());
        let data = write_flat(array.clone(), &segments, &session).await?;
        let zones = write_flat(bounds.into_array(), &segments, &session).await?;
        let layout = read(&serialized, vec![data, zones], &session)?;
        assert!(!layout.as_::<Zoned>().zone_maps()[0].is_readable());

        let reader = layout.new_reader("col".into(), segments, &session, &Default::default())?;
        let projection = root().bind(array.dtype())?;
        let result = reader
            .projection_evaluation(&(0..3), &projection, MaskFuture::new_true(3))?
            .await?;

        assert_arrays_eq!(result, array, &mut exec);

        Ok(())
    })
}

async fn write_flat(
    array: ArrayRef,
    segments: &Arc<TestSegments>,
    session: &VortexSession,
) -> VortexResult<LayoutRef> {
    let (ptr, eof) = SequenceId::root().split();
    let stream = array.to_array_stream().sequenced(ptr);

    FlatLayoutStrategy::default()
        .write_stream(
            ArrayContext::empty().into(),
            Arc::<TestSegments>::clone(segments),
            stream,
            eof,
            session,
        )
        .await
}

/// The number of zones does not depend on the aggregates, so the table of a zone map whose
/// aggregate the session does not know must still have one row for each zone.
#[test]
fn a_table_of_an_unknown_aggregate_must_cover_the_rows() -> VortexResult<()> {
    let (known_table, ..) = zone_map(Stat::Max, 3, 2);
    let serialized = v2(vec![
        ZoneMapMetadata {
            zone_len: 2,
            aggregate_specs: vec![unknown_aggregate_spec("vortex.test.unknown")],
        },
        zone_map_metadata(Stat::Max, 3)?,
    ]);
    let session = VortexSession::empty();
    session.allow_unknown();

    // The data has one row for each row, not one for each 2-row zone.
    let error = read(&serialized, vec![data(), data(), known_table], &session)
        .err()
        .vortex_expect("the layout is rejected");

    assert!(
        error
            .to_string()
            .contains("does not have one row for each zone of 2 rows"),
        "{error}"
    );
    Ok(())
}

fn session_with_handle(handle: Handle) -> VortexSession {
    VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
        .with_handle(handle)
}

/// Writes the rows `0..WRITTEN_ROWS` to `segments` with one zone map for each of `zone_maps`,
/// which stores a statistic for zones of a number of rows.
fn write_zoned(segments: &Arc<TestSegments>, zone_maps: &[(u32, Stat)]) -> VortexResult<LayoutRef> {
    let zone_maps = zone_maps.iter().map(|(zone_len, stat)| {
        ZoneMapOptions::new(
            NonZeroU32::new(*zone_len).vortex_expect("non zero"),
            [vortex_aggregates::stat_aggregate_fn(*stat).vortex_expect("stat with an aggregate")],
        )
    });
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions::default().with_default_zone_maps(zone_maps),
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
    write_zoned(segments, &[(4, Stat::Max), (6, Stat::Min)])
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

/// A layout that is read back from `vortex.zoned.v2` prunes with every zone map, as
/// [`every_zone_map_prunes`] does.
#[test]
fn a_layout_that_is_read_back_prunes_with_every_zone_map() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = reopen(&written_two_zone_maps(&segments)?)?;

    let kept = prune(&layout, segments, (9, 13), 0..WRITTEN_ROWS)?;

    assert_eq!(
        kept,
        Mask::from_iter((0..WRITTEN_ROWS).map(|row| (8..18).contains(&row)))
    );
    Ok(())
}

/// A range with no rows left to prune requests no segment: its zone table cannot change the
/// result.
#[test]
fn a_range_without_rows_requests_no_zone_table() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = write_zoned(&segments, &[(4, Stat::Max)])?;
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
    let by_min = write_zoned(&segments, &[(6, Stat::Min)])?;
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
    let layout = write_zoned(&segments, &[(4, stat)])?;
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
