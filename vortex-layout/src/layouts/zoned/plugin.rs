// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementation for [`Zoned`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use prost::Message;
use vortex_array::proto::expr as pb;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_session::VortexSession;

use super::Zoned;
use super::ZonedData;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::layouts::zoned::spec::ZoneMapSpec;

/// Serialized zoned-layout metadata.
///
/// `zone_len` is the logical row length of each zone. `aggregate_specs` is the ordered list of
/// aggregate functions stored in the auxiliary stats-table child.
///
/// `logical_stats` is true when the zone statistics describe the logical column. A field of a
/// nullable struct stores a value even in the rows where the struct is null. With
/// `logical_stats`, the statistics count those rows as null and exclude their stored values:
///
/// ```text
/// struct validity:  [true, false, true]
/// stored field:     [1,    99,    3   ]
/// logical field:    [1,    null,  3   ]
///
/// logical_stats = true:   min 1, max 3,  null_count 1
/// logical_stats = false:  min 1, max 99, null_count 0, or no zone map
/// ```
///
/// In the same way, the statistics of a list's elements leave out the elements of null lists.
///
/// Files written before this field existed decode it as false. Their zone maps under a nullable
/// struct either describe the stored values or are absent, so a reader must not use them to prune
/// such a field. The flag does not change the statistics of a column without a nullable ancestor,
/// which are the same with both semantics.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ZonedMetadata {
    pub(super) zone_len: u32,
    pub(super) aggregate_specs: Arc<[pb::AggregateFn]>,
    pub(super) logical_stats: bool,
}

const ZONED_METADATA_PROTO_VERSION: u8 = 1;

#[derive(Clone, PartialEq, Message)]
struct ZonedMetadataProto {
    #[prost(uint32, tag = "1")]
    zone_len: u32,
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<pb::AggregateFn>,
    #[prost(bool, tag = "3")]
    logical_stats: bool,
}

impl ZonedMetadata {
    /// Decodes the metadata of a layout node.
    pub(super) fn deserialize(metadata: &[u8]) -> VortexResult<Self> {
        let Some((&version, proto_bytes)) = metadata.split_first() else {
            vortex_bail!("Zoned metadata missing protobuf version");
        };

        vortex_ensure_eq!(
            version,
            ZONED_METADATA_PROTO_VERSION,
            "Unsupported zoned metadata version"
        );
        vortex_ensure!(!proto_bytes.is_empty(), "Zoned metadata missing protobuf");

        let proto = ZonedMetadataProto::decode(proto_bytes)?;
        Ok(Self {
            zone_len: proto.zone_len,
            aggregate_specs: proto.aggregate_specs.into(),
            logical_stats: proto.logical_stats,
        })
    }
}

impl ZonedMetadata {
    /// Encodes the metadata of a layout node.
    pub(super) fn serialize(self) -> Vec<u8> {
        let proto = ZonedMetadataProto {
            zone_len: self.zone_len,
            aggregate_specs: self.aggregate_specs.to_vec(),
            logical_stats: self.logical_stats,
        };
        let mut metadata = vec![ZONED_METADATA_PROTO_VERSION];
        metadata.extend(proto.encode_to_vec());
        metadata
    }
}

impl LayoutPlugin for Zoned {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> LayoutId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        layout: &dyn DynLayout,
        _session: &VortexSession,
    ) -> VortexResult<LayoutSerialization> {
        let Some(layout) = layout.as_opt::<Self>() else {
            vortex_bail!(
                "{} plugin cannot serialize a layout of another encoding",
                LayoutPlugin::id(self)
            );
        };
        // The metadata stores one zone map, and writing only the first would lose the others.
        let [zone_map] = layout.zone_maps() else {
            vortex_bail!(
                "A zoned layout with {} zone maps cannot be written as {}",
                layout.zone_maps().len(),
                LayoutPlugin::id(self)
            );
        };
        let metadata = ZonedMetadata {
            zone_len: u32::try_from(zone_map.zone_len()).vortex_expect("Invalid zone length"),
            aggregate_specs: aggregate_specs_from_fns(zone_map.aggregate_fns()).vortex_expect(
                "aggregate functions should be validated as serializable during build",
            ),
            logical_stats: layout.logical_stats,
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = ZonedMetadata::deserialize(parts.metadata)?;
        vortex_ensure_eq!(
            parts.children.nchildren(),
            2,
            "ZonedLayout expects exactly 2 children (data, zones)"
        );
        vortex_ensure_eq!(parts.children.child_row_count(0), parts.row_count);
        let Some(aggregate_fns) =
            try_aggregate_fns_from_specs(&metadata.aggregate_specs, ctx.session)?
        else {
            // The session does not know one of the aggregates, so there is no zone map to prune
            // with: an empty table stands in for the zone table, which is never read.
            parts.children.child(0, parts.dtype)?;
            let zone_map = ZoneMapSpec::new(parts.dtype, metadata.zone_len as usize, Arc::new([]));
            return Ok(parts.into_layout(
                self,
                ZonedData::try_new([zone_map], metadata.logical_stats)?,
            ));
        };
        let zone_map = ZoneMapSpec::new(parts.dtype, metadata.zone_len as usize, aggregate_fns);
        parts.children.child(0, parts.dtype)?;
        parts.children.child(1, zone_map.table_dtype())?;
        Ok(parts.into_layout(
            self,
            ZonedData::try_new([zone_map], metadata.logical_stats)?,
        ))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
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
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::LayoutBuildContext;
    use crate::build_from_metadata;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::zoned::ZonedLayoutEncoding;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
    use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
    use crate::layouts::zoned::schema::unknown_aggregate_spec;
    use crate::segments::SegmentId;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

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

        let result = build_from_metadata(
            &ZonedLayoutEncoding,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            0,
            &metadata.serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        );

        assert!(result.is_err());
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

        let layout = build_from_metadata(
            &ZonedLayoutEncoding,
            &dtype,
            0,
            &metadata.serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        )?;

        // An unknown aggregate disables zoned pruning while leaving the data child readable, so
        // the index is ignored rather than turned into a hard read error.
        assert!(!layout.zone_maps()[0].is_readable());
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

        let result = build_from_metadata(
            &ZonedLayoutEncoding,
            &dtype,
            0,
            &metadata.serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        );

        assert!(result.is_err());
    }
}
