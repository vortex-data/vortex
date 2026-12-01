// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use futures::StreamExt;
use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::PrimitiveArray;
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
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::children::layout_children;
use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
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
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::session::LayoutSession;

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

/// Writes the fixture column with one zone map of `zone_len`-row zones, and returns the data
/// child with that zone map.
fn write_zone_map(
    segments: &Arc<TestSegments>,
    zone_len: usize,
    aggregate_fns: Vec<AggregateFnRef>,
) -> VortexResult<(LayoutRef, (ZoneMapSpec, LayoutRef))> {
    let zone_len = NonZeroUsize::new(zone_len).vortex_expect("non zero");
    let strategy = ZonedStrategy::new(
        ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
        FlatLayoutStrategy::default(),
        ZonedLayoutOptions {
            zone_maps: vec![zone_map_options(zone_len.get(), aggregate_fns)?],
            ..Default::default()
        },
    );
    // One chunk per zone, so no pieces are merged.
    let values = (0..i32::try_from(ROW_COUNT)?).collect::<Vec<_>>();
    let stream = ChunkedArray::from_iter(
        values
            .chunks(zone_len.get())
            .map(|chunk| chunk.iter().copied().collect::<Buffer<i32>>().into_array()),
    )
    .into_array()
    .to_array_stream();

    let (ptr, eof) = SequenceId::root().split();
    let sink = Arc::<TestSegments>::clone(segments);
    let layout = block_on(|handle| async move {
        strategy
            .write_stream(
                ArrayContext::empty().into(),
                sink,
                stream.sequenced(ptr),
                eof,
                &session_with_handle(handle),
            )
            .await
    })?;

    let data = layout
        .slot(0)?
        .ok_or_else(|| vortex_err!("zoned layout has no data child"))?;
    let table = layout
        .slot(1)?
        .ok_or_else(|| vortex_err!("zoned layout has no zones child"))?;
    let spec = ZoneMapSpec::try_new(
        layout.dtype(),
        zone_len,
        layout.as_::<Zoned>().aggregate_fns(),
    )?;
    Ok((data, (spec, table)))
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

/// The reader prunes with the first zone map only: the max of the 4-row zones prunes rows below
/// 8, and the min of the 6-row zones is not used.
#[test]
fn first_zone_map_prunes() -> VortexResult<()> {
    let segments = Arc::new(TestSegments::default());
    let layout = zoned(&segments, vec![(4, vec![max()]), (6, vec![min()])])?;

    let kept = prune(&layout, segments, between(9, 13), 0..ROW_COUNT)?;

    assert_eq!(kept, rows_kept(0..ROW_COUNT, 8..ROW_COUNT));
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
    assert_eq!(kept, rows_kept(0..ROW_COUNT, 8..ROW_COUNT));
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
