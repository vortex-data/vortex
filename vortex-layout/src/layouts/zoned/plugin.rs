// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementations for [`Zoned`] and [`LegacyStats`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use prost::Message;
use vortex_array::dtype::TryFromBytes;
use vortex_array::proto::expr as pb;
use vortex_array::stats::Stat;
use vortex_array::stats::as_stat_bitset_bytes;
use vortex_array::stats::stats_from_bitset_bytes;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;

use super::LegacyStats;
use super::ZoneMapSchema;
use super::Zoned;
use super::ZonedData;
use super::projected_zone_map_state_bytes;
use crate::DynLayout;
use crate::LayoutBuildContext;
use crate::LayoutDeserialization;
use crate::LayoutId;
use crate::LayoutPlugin;
use crate::LayoutRef;
use crate::LayoutSerialization;
use crate::VTable;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;

/// Serialized zoned-layout metadata.
///
/// `zone_len` is the logical row length of each zone. `aggregate_specs` is the ordered list of
/// aggregate functions stored in the auxiliary stats-table child.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ZonedMetadata {
    pub(super) zone_len: u32,
    pub(super) aggregate_specs: Arc<[pb::AggregateFn]>,
}

/// Serialized metadata for legacy `vortex.stats` layouts.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct LegacyStatsMetadata {
    pub(super) zone_len: u32,
    pub(crate) zone_map_schema: ZoneMapSchema,
}

const ZONED_METADATA_PROTO_VERSION: u8 = 1;

#[derive(Clone, PartialEq, Message)]
struct ZonedMetadataProto {
    #[prost(uint32, tag = "1")]
    zone_len: u32,
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<pb::AggregateFn>,
}

/// Counts the aggregate specs of a [`ZonedMetadataProto`] without allocating.
///
/// Each spec decodes as `()`, which skips its fields, and a `Vec<()>` never allocates. The tag
/// **must** match `ZonedMetadataProto::aggregate_specs`.
#[derive(Message)]
struct ZonedAggregateCountProto {
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<()>,
}

impl ZonedMetadata {
    /// Projects the zone-map state of a zoned layout from its serialized metadata without
    /// decoding its aggregate functions. Metadata that does not decode projects no aggregates.
    pub(crate) fn projected_state_bytes(metadata: &[u8]) -> usize {
        let aggregate_count = metadata
            .split_first()
            .filter(|(version, _)| **version == ZONED_METADATA_PROTO_VERSION)
            .and_then(|(_, proto_bytes)| ZonedAggregateCountProto::decode(proto_bytes).ok())
            .map_or(0, |proto| proto.aggregate_specs.len());

        projected_zone_map_state_bytes(aggregate_count)
    }
}

impl LegacyStatsMetadata {
    /// Projects the zone-map state of a legacy stats layout from its serialized metadata. Metadata
    /// without a zone length projects no stats.
    pub(crate) fn projected_state_bytes(metadata: &[u8]) -> usize {
        let stat_count = metadata
            .get(4..)
            .map_or(0, |stat_bitset| stats_from_bitset_bytes(stat_bitset).len());

        projected_zone_map_state_bytes(stat_count)
    }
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
        })
    }
}

impl ZonedMetadata {
    /// Encodes the metadata of a layout node.
    pub(super) fn serialize(self) -> Vec<u8> {
        let proto = ZonedMetadataProto {
            zone_len: self.zone_len,
            aggregate_specs: self.aggregate_specs.to_vec(),
        };
        let mut metadata = vec![ZONED_METADATA_PROTO_VERSION];
        metadata.extend(proto.encode_to_vec());
        metadata
    }
}

impl LegacyStatsMetadata {
    /// Decodes the metadata of a layout node.
    pub(super) fn deserialize(metadata: &[u8]) -> VortexResult<Self> {
        vortex_ensure!(
            metadata.len() >= 4,
            "Legacy zoned metadata must contain at least 4 bytes for zone length, got {}",
            metadata.len()
        );

        // Backward compat: older files may encode `zone_len == 0`. Preserve the raw metadata on
        // read and let the reader disable zoned pruning for those layouts instead of rejecting
        // deserialization outright.
        let zone_len = u32::try_from_le_bytes(&metadata[0..4])?;
        let present_stats: Arc<[Stat]> = stats_from_bitset_bytes(&metadata[4..]).into();

        Ok(Self {
            zone_len,
            zone_map_schema: ZoneMapSchema::LegacyStats(present_stats),
        })
    }
}

impl LegacyStatsMetadata {
    /// Encodes the metadata of a layout node.
    pub(super) fn serialize(self) -> Vec<u8> {
        match self.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => {
                let mut metadata = self.zone_len.to_le_bytes().to_vec();
                metadata.extend(as_stat_bitset_bytes(&stats));
                metadata
            }
            ZoneMapSchema::AggregateFns(_) => {
                vortex_panic!("Cannot serialize aggregate specs as legacy stats metadata")
            }
        }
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
        let metadata = ZonedMetadata {
            zone_len: u32::try_from(layout.zone_len).vortex_expect("Invalid zone length"),
            aggregate_specs: match &layout.zone_map_schema {
                ZoneMapSchema::AggregateFns(aggregate_fns) => {
                    aggregate_specs_from_fns(aggregate_fns).vortex_expect(
                        "aggregate functions should be validated as serializable during build",
                    )
                }
                ZoneMapSchema::LegacyStats(_) => {
                    vortex_panic!("Cannot serialize legacy stats schema as vortex.zoned")
                }
            },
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
            // The session does not know one of the aggregates, so the zone map cannot be read.
            parts.children.child(0, parts.dtype)?;
            let data = ZonedData {
                zone_len: 0,
                zone_map_schema: ZoneMapSchema::AggregateFns(Arc::new([])),
                stats_table_dtype: aggregate_stats_table_dtype(parts.dtype, &[]),
            };
            return Ok(parts.into_layout(self, data));
        };
        aggregate_specs_from_fns(&aggregate_fns)?;
        let stats_table_dtype = aggregate_stats_table_dtype(parts.dtype, &aggregate_fns);
        parts.children.child(0, parts.dtype)?;
        parts.children.child(1, &stats_table_dtype)?;
        let data = ZonedData {
            zone_len: metadata.zone_len as usize,
            zone_map_schema: ZoneMapSchema::AggregateFns(aggregate_fns),
            stats_table_dtype,
        };
        Ok(parts.into_layout(self, data))
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

impl LayoutPlugin for LegacyStats {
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
        let metadata = LegacyStatsMetadata {
            zone_len: u32::try_from(layout.zone_len).vortex_expect("Invalid zone length"),
            zone_map_schema: layout.zone_map_schema.clone(),
        };
        Ok(LayoutSerialization {
            serialized_id: LayoutPlugin::id(self),
            metadata: metadata.serialize(),
        })
    }

    fn deserialize(
        &self,
        parts: LayoutDeserialization<'_>,
        _ctx: &LayoutBuildContext<'_>,
    ) -> VortexResult<LayoutRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            LayoutPlugin::id(self),
            "{} plugin does not recognize the serialized ID",
            LayoutPlugin::id(self)
        );
        let metadata = LegacyStatsMetadata::deserialize(parts.metadata)?;
        vortex_ensure_eq!(
            parts.children.nchildren(),
            2,
            "LegacyStatsLayout expects exactly 2 children (data, zones)"
        );
        let stats_table_dtype = match &metadata.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => legacy_stats_table_dtype(parts.dtype, stats),
            ZoneMapSchema::AggregateFns(aggregate_fns) => {
                aggregate_stats_table_dtype(parts.dtype, aggregate_fns)
            }
        };
        parts.children.child(0, parts.dtype)?;
        parts.children.child(1, &stats_table_dtype)?;
        let data = ZonedData {
            zone_len: metadata.zone_len as usize,
            zone_map_schema: metadata.zone_map_schema,
            stats_table_dtype,
        };
        Ok(parts.into_layout(self, data))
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
    use vortex_array::aggregate_fn::AggregateFnRef;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
    use vortex_array::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
    use vortex_array::aggregate_fn::fns::bounded_min::BoundedMin;
    use vortex_array::aggregate_fn::fns::bounded_min::BoundedMinOptions;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::min::Min;
    use vortex_array::aggregate_fn::fns::nan_count::NanCount;
    use vortex_array::aggregate_fn::fns::null_count::NullCount;
    use vortex_array::aggregate_fn::fns::sum::Sum;
    use vortex_array::aggregate_fn::session::AggregateFnSession;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_array::stats::as_stat_bitset_bytes;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::Layout;
    use crate::LayoutBuildContext;
    use crate::LayoutContext;
    use crate::VerifiedLayout;
    use crate::build_from_metadata;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::file_stats::StatisticsFootprint;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::zoned::LegacyStatsLayout;
    use crate::layouts::zoned::LegacyStatsLayoutEncoding;
    use crate::layouts::zoned::ZonedLayout;
    use crate::layouts::zoned::ZonedLayoutEncoding;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
    use crate::layouts::zoned::schema::aggregate_state_dtype;
    use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
    use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
    use crate::layouts::zoned::schema::unknown_aggregate_spec;
    use crate::segments::SegmentId;
    use crate::session::LayoutSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn aggregate_spec(aggregate_fn: AggregateFnRef) -> pb::AggregateFn {
        aggregate_fn.serialize_proto().unwrap()
    }

    fn flat(dtype: DType, segment: u32) -> LayoutRef {
        FlatLayout::new(1, dtype, SegmentId::from(segment), ReadContext::new([])).into_layout()
    }

    /// Asserts that `projected_state_bytes`, applied to the serialized metadata of `layout`,
    /// covers the zone-map state that `layout` keeps, and that a parsed copy of `layout` is charged
    /// for that state once its encoding resolves.
    #[track_caller]
    fn assert_projection_covers_built_state<V: VTable<LayoutData = ZonedData> + LayoutPlugin>(
        layout: &Layout<V>,
        projected_state_bytes: fn(&[u8]) -> usize,
    ) -> VortexResult<()> {
        let session = VortexSession::empty().with::<LayoutSession>();
        let built = layout
            .data()
            .zone_map_state_bytes(&mut StatisticsFootprint::default());
        let serialized = layout.vtable().serialize(layout, &session)?;
        let projected = projected_state_bytes(&serialized.metadata);

        assert!(
            projected >= built,
            "{} {}: projected {projected} < built {built}",
            VTable::id(layout.vtable()),
            layout.dtype(),
        );

        let layout_ctx = LayoutContext::default();
        let flatbuffer = layout
            .to_layout()
            .flatbuffer_writer(&layout_ctx, &session)
            .write_flatbuffer_bytes()?;
        let resolved =
            VerifiedLayout::try_new(flatbuffer.clone(), ReadContext::new(layout_ctx.to_ids()))?;
        let unresolved = VerifiedLayout::try_new(flatbuffer, ReadContext::new([]))?;

        assert!(
            resolved.projected_retained_bytes() > unresolved.projected_retained_bytes(),
            "{} {}: a parsed zone map is not charged for its state",
            VTable::id(layout.vtable()),
            layout.dtype(),
        );

        Ok(())
    }

    /// The projection from serialized metadata covers the state that the built zone map keeps.
    #[test]
    fn test_projected_zone_map_state_covers_built_state() -> VortexResult<()> {
        let Some(zone_len) = NonZeroUsize::new(2) else {
            vortex_bail!("expected a non-zero zone length");
        };
        let dtypes = [
            DType::Primitive(PType::I32, Nullability::NonNullable),
            DType::Primitive(PType::F64, Nullability::Nullable),
            DType::Utf8(Nullability::Nullable),
            DType::Decimal(DecimalDType::new(38, 4), Nullability::Nullable),
            DType::struct_(
                [
                    ("a", DType::Primitive(PType::I32, Nullability::Nullable)),
                    ("b", DType::Utf8(Nullability::Nullable)),
                ],
                Nullability::Nullable,
            ),
        ];

        for dtype in dtypes {
            let stats = Stat::all()
                .filter(|stat| {
                    stat.aggregate_fn().is_some_and(|aggregate_fn| {
                        aggregate_state_dtype(&dtype, &aggregate_fn).is_some()
                    })
                })
                .collect::<Vec<_>>();
            let stat_aggregate_fns = stats
                .iter()
                .filter_map(Stat::aggregate_fn)
                .collect::<Vec<_>>();
            let mut aggregate_fn_sets =
                vec![stat_aggregate_fns[..1].to_vec(), stat_aggregate_fns.clone()];
            if matches!(&dtype, DType::Utf8(_)) {
                let max_bytes = default_bounded_stat_max_bytes();
                aggregate_fn_sets.push(vec![
                    BoundedMax.bind(BoundedMaxOptions { max_bytes }),
                    BoundedMin.bind(BoundedMinOptions { max_bytes }),
                    NanCount.bind(EmptyOptions),
                    NullCount.bind(EmptyOptions),
                ]);
            }

            for aggregate_fns in aggregate_fn_sets {
                let zones_dtype = aggregate_stats_table_dtype(&dtype, &aggregate_fns);
                let layout = ZonedLayout::try_new(
                    flat(dtype.clone(), 0),
                    flat(zones_dtype, 1),
                    zone_len,
                    aggregate_fns.into(),
                )?;
                assert_projection_covers_built_state(
                    &layout,
                    ZonedMetadata::projected_state_bytes,
                )?;
            }

            let zones_dtype = legacy_stats_table_dtype(&dtype, &stats);
            let layout = LegacyStatsLayout::try_new(
                flat(dtype, 0),
                flat(zones_dtype, 1),
                zone_len,
                stats.into(),
            )?;
            assert_projection_covers_built_state(
                &layout,
                LegacyStatsMetadata::projected_state_bytes,
            )?;
        }

        Ok(())
    }

    #[rstest]
    #[case(ZonedMetadata {
            zone_len: u32::MAX,
            aggregate_specs: Arc::new([]),
        })]
    #[case::min_max(ZonedMetadata {
            zone_len: 314,
            aggregate_specs: Arc::new([
                aggregate_spec(Max.bind(NumericalAggregateOpts::skip_nans())),
                aggregate_spec(Min.bind(NumericalAggregateOpts::skip_nans())),
            ]),
        })]
    #[case::bloom(ZonedMetadata {
            zone_len: 1,
            aggregate_specs: Arc::new([
                aggregate_spec(BloomFilter.bind(BloomOptions::default())),
            ]),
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
        };

        let deserialized = ZonedMetadata::deserialize(&metadata.serialize())?;
        let session = VortexSession::empty().with::<AggregateFnSession>();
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

        let aggregate_fns = try_aggregate_fns_from_specs(&metadata.aggregate_specs, &SESSION)?
            .expect("known aggregates resolve");
        assert_eq!(
            aggregate_fns.as_ref(),
            [Sum.bind(NumericalAggregateOpts::include_nans())]
        );
        Ok(())
    }

    #[test]
    fn test_deserialize_legacy_stat_bitset_as_legacy_stats() {
        let mut serialized = u32::MAX.to_le_bytes().to_vec();
        serialized.extend(as_stat_bitset_bytes(&[
            Stat::IsStrictSorted,
            Stat::IsSorted,
            Stat::Max,
        ]));
        let deserialized = LegacyStatsMetadata::deserialize(&serialized).unwrap();
        let ZoneMapSchema::LegacyStats(legacy_stats) = deserialized.zone_map_schema else {
            panic!("legacy bitset metadata should deserialize as legacy stats");
        };

        assert!(legacy_stats.is_sorted());
        assert_eq!(
            legacy_stats.as_ref(),
            &[Stat::IsSorted, Stat::IsStrictSorted, Stat::Max]
        );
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
    fn test_deserialize_zero_zone_len_is_allowed_for_backcompat() {
        let metadata = 0u32.to_le_bytes();
        let deserialized = LegacyStatsMetadata::deserialize(&metadata).unwrap();
        assert_eq!(deserialized.zone_len, 0);
        let ZoneMapSchema::LegacyStats(legacy_stats) = deserialized.zone_map_schema else {
            panic!("legacy bitset metadata should deserialize as legacy stats");
        };
        assert!(legacy_stats.is_empty());
    }

    #[test]
    fn test_build_allows_zero_zone_len_for_backcompat() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let read_ctx = ReadContext::new([]);
        let children = OwnedLayoutChildren::layout_children(vec![
            FlatLayout::new(0, dtype.clone(), SegmentId::from(0), read_ctx.clone()).into_layout(),
            FlatLayout::new(
                0,
                legacy_stats_table_dtype(&dtype, &[]),
                SegmentId::from(1),
                read_ctx,
            )
            .into_layout(),
        ]);
        let build_read_ctx = ReadContext::new([]);
        let build_ctx = LayoutBuildContext {
            session: &SESSION,
            array_read_ctx: &build_read_ctx,
        };

        let layout = build_from_metadata(
            &LegacyStatsLayoutEncoding,
            &dtype,
            0,
            &LegacyStatsMetadata {
                zone_len: 0,
                zone_map_schema: ZoneMapSchema::LegacyStats(Arc::new([])),
            }
            .serialize(),
            vec![],
            children.as_ref(),
            &build_ctx,
        )?;

        assert_eq!(layout.zone_len, 0);
        Ok(())
    }

    #[test]
    fn test_build_rejects_invalid_child_count() {
        let metadata = ZonedMetadata {
            zone_len: 3,
            aggregate_specs: Arc::new([]),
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

        // An unknown aggregate disables zoned pruning (`zone_len == 0`) while leaving the data
        // child readable, so the index is ignored rather than turned into a hard read error.
        assert_eq!(layout.zone_len, 0);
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
