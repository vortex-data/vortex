// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::LazyLock;

use rstest::rstest;
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::BoundedMaxOptions;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::sum::Sum;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::session::AggregateFnSession;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use super::v1::ZONED_METADATA_PROTO_VERSION;
use super::v1::ZonedMetadata;
use super::zoned_v1_id;
use crate::LayoutBuildContext;
use crate::LayoutChildren;
use crate::LayoutDeserialization;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::children::OwnedLayoutChildren;
use crate::layouts::flat::FlatLayout;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::layouts::zoned::schema::unknown_aggregate_spec;
use crate::segments::SegmentId;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

/// Reads a `vortex.zoned` layout of no rows from `metadata` and `children`, as reading a file does.
fn read_v1(
    dtype: &DType,
    metadata: ZonedMetadata,
    children: &dyn LayoutChildren,
    ctx: &LayoutBuildContext<'_>,
) -> VortexResult<LayoutRef> {
    LayoutPlugin::deserialize(
        &Zoned,
        LayoutDeserialization {
            serialized_id: zoned_v1_id(),
            dtype,
            row_count: 0,
            metadata: &metadata.serialize(),
            segment_ids: vec![],
            children,
        },
        ctx,
    )
}

fn aggregate_spec(aggregate_fn: AggregateFnRef) -> pb::AggregateFn {
    aggregate_fn.serialize_proto().unwrap()
}

#[rstest]
#[case(ZonedMetadata {
        zone_len: u32::MAX,
        aggregate_specs: Arc::new([]),
        logical_stats: false,
    })]
#[case::min_max(ZonedMetadata {
        zone_len: 314,
        aggregate_specs: Arc::new([
            aggregate_spec(Max.bind(NumericalAggregateOpts::skip_nans())),
            aggregate_spec(Min.bind(NumericalAggregateOpts::skip_nans())),
        ]),
        logical_stats: true,
    })]
#[case::bloom(ZonedMetadata {
        zone_len: 1,
        aggregate_specs: Arc::new([
            aggregate_spec(BloomFilter.bind(BloomOptions::default())),
        ]),
        logical_stats: true,
    })]
fn test_metadata_serialization(#[case] metadata: ZonedMetadata) {
    let serialized = metadata.clone().serialize();
    assert_eq!(serialized[0], ZONED_METADATA_PROTO_VERSION);
    let deserialized = ZonedMetadata::deserialize(&serialized).unwrap();
    assert_eq!(deserialized, metadata);
}

#[test]
fn test_metadata_serialization_preserves_aggregate_options() -> VortexResult<()> {
    let aggregate_fn = BoundedMax.bind(BoundedMaxOptions {
        // SAFETY: 128 is non-zero.
        max_bytes: unsafe { NonZeroUsize::new_unchecked(128) },
    });
    let metadata = ZonedMetadata {
        zone_len: 314,
        aggregate_specs: Arc::new([aggregate_fn.serialize_proto()?]),
        logical_stats: true,
    };

    let deserialized = ZonedMetadata::deserialize(&metadata.serialize())?;
    let session = VortexSession::empty().with::<AggregateFnSession>();
    vortex_aggregates::initialize(&session);
    let aggregate_fns = try_aggregate_fns_from_specs(&deserialized.aggregate_specs, &session)?
        .expect("known aggregates resolve");

    assert_eq!(aggregate_fns.as_ref(), std::slice::from_ref(&aggregate_fn));
    Ok(())
}

/// Zoned metadata written before specs were stored as `vortex.expr.AggregateFn` omits the
/// options field when the options are empty. It must still resolve.
#[test]
fn test_metadata_without_options_field_resolves() -> VortexResult<()> {
    // Version 1, `zone_len: 8`, one spec holding only `id: "vortex.sum"`.
    let bytes = b"\x01\x08\x08\x12\x0c\x0a\x0avortex.sum";
    let metadata = ZonedMetadata::deserialize(bytes)?;
    assert_eq!(metadata.zone_len, 8);
    // Metadata written before `logical_stats` existed does not claim logical statistics.
    assert!(!metadata.logical_stats);

    let session = VortexSession::empty().with::<AggregateFnSession>();
    vortex_aggregates::initialize(&session);
    let aggregate_fns = try_aggregate_fns_from_specs(&metadata.aggregate_specs, &session)?
        .expect("known aggregates resolve");
    assert_eq!(
        aggregate_fns.as_ref(),
        [Sum.bind(NumericalAggregateOpts::include_nans())]
    );
    Ok(())
}

#[rstest]
#[case::empty(vec![])]
#[case::unsupported_version(vec![0])]
#[case::missing_proto(vec![ZONED_METADATA_PROTO_VERSION])]
#[case::malformed_proto(vec![ZONED_METADATA_PROTO_VERSION, 0])]
fn test_deserialize_short_metadata_errors(#[case] metadata: Vec<u8>) {
    assert!(ZonedMetadata::deserialize(&metadata).is_err());
}

#[test]
fn test_build_rejects_invalid_child_count() {
    let metadata = ZonedMetadata {
        zone_len: 3,
        aggregate_specs: Arc::new([]),
        logical_stats: true,
    };
    let children = OwnedLayoutChildren::layout_children(vec![]);
    let build_read_ctx = ReadContext::new([]);
    let build_ctx = LayoutBuildContext {
        session: &SESSION,
        array_read_ctx: &build_read_ctx,
    };

    let result = read_v1(
        &DType::Primitive(PType::I32, Nullability::NonNullable),
        metadata,
        children.as_ref(),
        &build_ctx,
    );

    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(error.contains("exactly 2 children"), "{error}");
}

#[test]
fn test_build_unknown_aggregate_disables_pruning_when_allowed() -> VortexResult<()> {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let read_ctx = ReadContext::new([]);
    let children = OwnedLayoutChildren::layout_children(vec![
        FlatLayout::new(0, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
        FlatLayout::new(0, dtype.clone(), SegmentId::from(1), read_ctx).into_layout(),
    ]);
    let session = VortexSession::empty();
    session.allow_unknown();
    let build_read_ctx = ReadContext::new([]);
    let build_ctx = LayoutBuildContext {
        session: &session,
        array_read_ctx: &build_read_ctx,
    };

    let metadata = ZonedMetadata {
        zone_len: 8,
        aggregate_specs: Arc::new([unknown_aggregate_spec("vortex.test.unknown")]),
        logical_stats: true,
    };

    let layout = read_v1(&dtype, metadata, children.as_ref(), &build_ctx)?;

    // An unknown aggregate disables zoned pruning while leaving the data child readable, so
    // the index is ignored rather than turned into a hard read error.
    assert!(!layout.as_::<Zoned>().zone_maps()[0].is_readable());
    Ok(())
}

#[test]
fn test_build_unknown_aggregate_errors_without_allow_unknown() {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let read_ctx = ReadContext::new([]);
    let children = OwnedLayoutChildren::layout_children(vec![
        FlatLayout::new(0, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
        FlatLayout::new(0, dtype.clone(), SegmentId::from(1), read_ctx).into_layout(),
    ]);
    let build_read_ctx = ReadContext::new([]);
    let build_ctx = LayoutBuildContext {
        session: &SESSION,
        array_read_ctx: &build_read_ctx,
    };

    let metadata = ZonedMetadata {
        zone_len: 8,
        aggregate_specs: Arc::new([unknown_aggregate_spec("vortex.test.unknown")]),
        logical_stats: true,
    };

    let result = read_v1(&dtype, metadata, children.as_ref(), &build_ctx);

    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(error.contains("unknown aggregate function"), "{error}");
}

#[test]
fn test_build_v1_rejects_zero_zone_len() {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let read_ctx = ReadContext::new([]);
    let children = OwnedLayoutChildren::layout_children(vec![
        FlatLayout::new(0, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
        FlatLayout::new(0, dtype.clone(), SegmentId::from(1), read_ctx).into_layout(),
    ]);
    let build_read_ctx = ReadContext::new([]);
    let build_ctx = LayoutBuildContext {
        session: &SESSION,
        array_read_ctx: &build_read_ctx,
    };
    let metadata = ZonedMetadata {
        zone_len: 0,
        aggregate_specs: Arc::new([]),
        logical_stats: true,
    };

    let result = read_v1(&dtype, metadata, children.as_ref(), &build_ctx);
    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(error.contains("zone length of zero"), "{error}");
}

#[rstest]
#[case::too_few_zones(2)]
#[case::too_many_zones(5)]
fn test_build_v1_rejects_mismatched_zone_count(#[case] zone_len: u32) {
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let read_ctx = ReadContext::new([]);
    let children = OwnedLayoutChildren::layout_children(vec![
        FlatLayout::new(9, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
        FlatLayout::new(3, dtype.clone(), SegmentId::from(1), read_ctx).into_layout(),
    ]);
    let build_read_ctx = ReadContext::new([]);
    let build_ctx = LayoutBuildContext {
        session: &SESSION,
        array_read_ctx: &build_read_ctx,
    };
    let metadata = ZonedMetadata {
        zone_len,
        aggregate_specs: Arc::new([]),
        logical_stats: true,
    };

    let result = LayoutPlugin::deserialize(
        &Zoned,
        LayoutDeserialization {
            serialized_id: zoned_v1_id(),
            dtype: &dtype,
            row_count: 9,
            metadata: &metadata.serialize(),
            segment_ids: vec![],
            children: children.as_ref(),
        },
        &build_ctx,
    );
    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(
        error.contains(&format!("for each zone of {zone_len} rows")),
        "{error}"
    );
}
