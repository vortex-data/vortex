// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use flatbuffers::FlatBufferBuilder;
use rstest::rstest;
use vortex_aggregates::min::Min;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::flatbuffers::FlatBuffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::Zoned;
use super::ZonedMetadata;
use super::schema::unknown_aggregate_spec;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutPluginRef;
use crate::LayoutRef;
use crate::SplitRange;
use crate::children::layout_children;
use crate::flatbuffers::layout as fbl;
use crate::layouts::chunked::Chunked;
use crate::layouts::chunked::ChunkedLayout;
use crate::layouts::flat::Flat;
use crate::segment_hints::SegmentHintCollector;
use crate::segment_hints::SegmentHintLimits;
use crate::segment_hints::SegmentHintRefusal;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::serde::layout_from_flatbuffer;
use crate::session::LayoutSession;
use crate::session::LayoutSessionExt;

#[derive(Debug)]
struct CountedEncoding {
    inner: LayoutPluginRef,
    builds: Arc<AtomicUsize>,
}

impl LayoutPlugin for CountedEncoding {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn id(&self) -> LayoutId {
        self.inner.id()
    }

    fn serialized_ids(&self) -> Vec<LayoutId> {
        self.inner.serialized_ids()
    }

    fn serialize(
        &self,
        layout: &dyn crate::DynLayout,
        session: &VortexSession,
    ) -> VortexResult<crate::LayoutSerialization> {
        self.inner.serialize(layout, session)
    }

    fn is_indivisible(&self) -> bool {
        self.inner.is_indivisible()
    }

    fn supports_segment_hints(&self) -> bool {
        self.inner.supports_segment_hints()
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        self.builds.fetch_add(1, Ordering::SeqCst);
        self.inner.deserialize(parts, ctx)
    }
}

struct NoIo;
impl SegmentSource for NoIo {
    fn request(&self, _: SegmentId) -> SegmentFuture {
        panic!("segment hint planning requested data")
    }
}

fn limits() -> SegmentHintLimits {
    SegmentHintLimits {
        max_fields: 1,
        max_field_depth: 1,
        max_visits: 64,
        max_depth: 64,
        max_child_slots: 128,
        max_segments: 1,
        max_bytes: 10,
    }
}

struct Fixture {
    layout: LayoutRef,
    session: VortexSession,
    // Zoned, Chunked, Flat, in layout encoding order.
    builds: [Arc<AtomicUsize>; 3],
}

impl Fixture {
    fn counts(&self) -> [usize; 3] {
        self.builds.each_ref().map(|n| n.load(Ordering::SeqCst))
    }

    fn plan(
        &self,
        limits: SegmentHintLimits,
    ) -> VortexResult<Result<Vec<SegmentId>, SegmentHintRefusal>> {
        let mut size = |_| Ok(10);
        let mut hints = SegmentHintCollector::new(limits, &mut size);
        hints.validate_fields(self.layout.dtype(), &[FieldMask::All])?;
        let range = SplitRange::root(0..5)?;
        let result = hints.visit(|hints| {
            if !self.layout.dyn_supports_segment_hints() {
                hints.refuse(SegmentHintRefusal::UnsupportedLayout)?;
            }
            hints.reserve_child_slots(self.layout.nchildren())?;
            self.layout
                .new_reader(
                    "".into(),
                    Arc::new(NoIo),
                    &self.session,
                    &Default::default(),
                )?
                .register_segment_hints(&[FieldMask::All], &range, hints)
        });
        if hints.refusal().is_none() {
            result?;
        }
        Ok(hints.finish())
    }
}

// Construct a serialized tree so each unvisited node really requires deserialization. Its wide
// auxiliary Chunked layout must never be materialized while planning data hints.
fn fixture(
    depth: usize,
    wrapped: bool,
    zone_len: u32,
    unknown: bool,
    valid_data: bool,
) -> VortexResult<Fixture> {
    let session = VortexSession::empty().with::<LayoutSession>();
    session.allow_unknown();
    let builds = std::array::from_fn(|_| Arc::new(AtomicUsize::new(0)));
    let encodings: [LayoutPluginRef; 3] = [
        (&Zoned as &dyn LayoutPlugin).into(),
        (&Chunked as &dyn LayoutPlugin).into(),
        (&Flat as &dyn LayoutPlugin).into(),
    ];
    let layout_ctx = ReadContext::new([super::zoned_v1_id(), encodings[1].id(), encodings[2].id()]);
    for (inner, count) in encodings.into_iter().zip(&builds) {
        session.layouts().register(Arc::new(CountedEncoding {
            inner,
            builds: Arc::clone(count),
        }) as Arc<dyn LayoutPlugin>);
    }
    let mut fbb = FlatBufferBuilder::new();
    let segments = fbb.create_vector(&[7u32]);
    let mut data = fbl::Layout::create(
        &mut fbb,
        &fbl::LayoutArgs {
            encoding: 2,
            row_count: 5,
            segments: valid_data.then_some(segments),
            ..Default::default()
        },
    );
    let zone = fbl::Layout::create(
        &mut fbb,
        &fbl::LayoutArgs {
            encoding: 2,
            row_count: 0,
            segments: Some(segments),
            ..Default::default()
        },
    );
    let one_zone = fbl::Layout::create(
        &mut fbb,
        &fbl::LayoutArgs {
            encoding: 2,
            row_count: 1,
            segments: Some(segments),
            ..Default::default()
        },
    );
    let mut zone_children = vec![zone; 512];
    zone_children[0] = one_zone;
    let children = fbb.create_vector(&zone_children);
    let zones = fbl::Layout::create(
        &mut fbb,
        &fbl::LayoutArgs {
            encoding: 1,
            row_count: 1,
            children: Some(children),
            ..Default::default()
        },
    );
    // Proto3 omits zero scalars; explicitly encode zone_len=0 so metadata is nonempty.
    let metadata = if zone_len == 0 {
        vec![1, 8, 0]
    } else {
        ZonedMetadata {
            logical_stats: false,
            zone_len,
            aggregate_specs: if unknown {
                Arc::new([unknown_aggregate_spec("vortex.test.missing")])
            } else {
                Arc::new([Min.bind(Default::default()).serialize_proto()?])
            },
        }
        .serialize()
    };
    let metadata = fbb.create_vector(&metadata);
    for _ in 0..depth {
        let children = fbb.create_vector(&[data, zones]);
        data = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 0,
                row_count: 5,
                metadata: Some(metadata),
                children: Some(children),
                ..Default::default()
            },
        );
    }
    if wrapped {
        let children = fbb.create_vector(&[data]);
        data = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: 1,
                row_count: 5,
                children: Some(children),
                ..Default::default()
            },
        );
    }
    fbb.finish_minimal(data);
    let (buffer, offset) = fbb.collapse();
    let layout = layout_from_flatbuffer(
        FlatBuffer::align_from(ByteBuffer::from(buffer).slice(offset..)),
        &DType::Primitive(PType::U8, Nullability::NonNullable),
        &layout_ctx,
        &ReadContext::new([]),
        &session,
    )?;
    for count in &builds {
        count.store(0, Ordering::SeqCst);
    }
    Ok(Fixture {
        layout,
        session,
        builds,
    })
}

#[rstest]
#[case(1)]
#[case(12)]
fn segment_hints_serialized_zoned_data_only(#[case] depth: usize) -> VortexResult<()> {
    let fixture = fixture(depth, true, 5, false, true)?;
    assert_eq!(
        fixture.plan(SegmentHintLimits {
            max_visits: depth + 2,
            max_depth: depth + 2,
            max_child_slots: 1 + 2 * depth,
            ..limits()
        })?,
        Ok(vec![7.into()])
    );
    assert_eq!(fixture.counts(), [depth, 0, 1]);
    Ok(())
}

#[rstest]
#[case::visits(SegmentHintLimits { max_visits: 2, ..limits() }, 1)]
#[case::depth(SegmentHintLimits { max_depth: 2, ..limits() }, 1)]
#[case::slots(SegmentHintLimits { max_child_slots: 2, ..limits() }, 0)]
#[case::next_slots(SegmentHintLimits { max_child_slots: 3, ..limits() }, 1)]
fn segment_hints_serialized_zoned_stops_before_descendants(
    #[case] limits: SegmentHintLimits,
    #[case] admitted: usize,
) -> VortexResult<()> {
    let fixture = fixture(12, true, 5, false, true)?;
    assert_eq!(
        fixture.plan(limits)?,
        Err(SegmentHintRefusal::BudgetExceeded)
    );
    assert_eq!(fixture.counts(), [admitted, 0, 0]);
    Ok(())
}

#[rstest]
#[case::zero_root(false, 0, false)]
#[case::zero_child(true, 0, false)]
#[case::unknown_root(false, 5, true)]
#[case::unknown_child(true, 5, true)]
fn segment_hints_zoned_eager_fallback_refused(
    #[case] wrapped: bool,
    #[case] zone_len: u32,
    #[case] unknown: bool,
) -> VortexResult<()> {
    let fixture = fixture(12, wrapped, zone_len, unknown, true)?;
    assert_eq!(
        fixture.plan(limits())?,
        Err(SegmentHintRefusal::UnsupportedLayout)
    );
    assert_eq!(fixture.counts(), [usize::from(wrapped), 0, 0]);
    Ok(())
}

#[test]
fn segment_hints_owned_zoned_fallback_refused() -> VortexResult<()> {
    let mut fixture = fixture(12, false, 0, false, true)?;
    fixture.layout = ChunkedLayout::new(
        5,
        fixture.layout.dtype().clone(),
        layout_children(vec![Arc::clone(&fixture.layout)]),
    )
    .into_layout();
    assert_eq!(
        fixture.plan(limits())?,
        Err(SegmentHintRefusal::UnsupportedLayout)
    );
    assert_eq!(fixture.counts(), [0, 0, 0]);
    Ok(())
}

#[test]
fn segment_hints_zoned_malformed_child_validates_on_access() -> VortexResult<()> {
    let fixture = fixture(1, false, 5, false, false)?;
    assert_eq!(fixture.counts(), [0, 0, 0]);
    assert!(fixture.layout.slot(0).is_err());
    assert_eq!(fixture.counts(), [0, 0, 1]);
    assert!(fixture.plan(limits()).is_err());
    Ok(())
}
