// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`LayoutPlugin`] implementations for [`Zoned`] and [`LegacyStats`]: the wire format of the layout.

use std::any::Any;
use std::sync::Arc;

use prost::Message;
use vortex_array::dtype::DType;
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
use vortex_utils::retained_size::ProjectRetainedSize;
use vortex_utils::retained_size::RetainedSize;

use super::LegacyStats;
use super::ZoneMapSchema;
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

impl ZonedMetadata {
    pub(crate) fn projected_state_bytes(
        metadata: &[u8],
        column_dtype: &DType,
        session: &VortexSession,
    ) -> usize {
        let Ok(metadata) = Self::deserialize(metadata) else {
            return 0;
        };
        let aggregate_fns = match try_aggregate_fns_from_specs(&metadata.aggregate_specs, session) {
            Ok(Some(aggregate_fns)) => aggregate_fns,
            Ok(None) => Arc::new([]),
            Err(_) => return 0,
        };
        let stats_table_dtype = aggregate_stats_table_dtype(column_dtype, &aggregate_fns);
        let mut local = RetainedSize::new();
        column_dtype.visit_retained(&mut local);
        let baseline = local.total_bytes();
        local.visit_arc(&aggregate_fns, |functions, size| {
            for function in functions.iter() {
                function.visit_retained(size);
            }
        });
        stats_table_dtype.visit_retained(&mut local);
        local.total_bytes().saturating_sub(baseline)
    }
}

impl LegacyStatsMetadata {
    pub(crate) fn projected_state_bytes(metadata: &[u8], column_dtype: &DType) -> usize {
        let Ok(metadata) = Self::deserialize(metadata) else {
            return 0;
        };
        let ZoneMapSchema::LegacyStats(stats) = metadata.zone_map_schema else {
            return 0;
        };
        let stats_table_dtype = legacy_stats_table_dtype(column_dtype, &stats);
        let mut local = RetainedSize::new();
        column_dtype.visit_retained(&mut local);
        let baseline = local.total_bytes();
        local.visit_arc(&stats, |_, _| {});
        stats_table_dtype.visit_retained(&mut local);
        local.total_bytes().saturating_sub(baseline)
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

    fn child_dtypes_from_serialized(
        &self,
        serialized_id: LayoutId,
        dtype: &DType,
        metadata: &[u8],
        child_count: usize,
        session: &VortexSession,
    ) -> Option<Vec<DType>> {
        if serialized_id != LayoutPlugin::id(self) || child_count != 2 {
            return None;
        }
        let metadata = ZonedMetadata::deserialize(metadata).ok()?;
        let aggregate_fns =
            match try_aggregate_fns_from_specs(&metadata.aggregate_specs, session).ok()? {
                Some(functions) => functions,
                None => Arc::new([]),
            };
        Some(vec![
            dtype.clone(),
            aggregate_stats_table_dtype(dtype, &aggregate_fns),
        ])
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

    fn child_dtypes_from_serialized(
        &self,
        serialized_id: LayoutId,
        dtype: &DType,
        metadata: &[u8],
        child_count: usize,
        _session: &VortexSession,
    ) -> Option<Vec<DType>> {
        if serialized_id != LayoutPlugin::id(self) || child_count != 2 {
            return None;
        }
        let metadata = LegacyStatsMetadata::deserialize(metadata).ok()?;
        let stats_table_dtype = match metadata.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => legacy_stats_table_dtype(dtype, &stats),
            ZoneMapSchema::AggregateFns(functions) => {
                aggregate_stats_table_dtype(dtype, &functions)
            }
        };
        Some(vec![dtype.clone(), stats_table_dtype])
    }

    fn is_indivisible(&self) -> bool {
        VTable::is_indivisible(self)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::LazyLock;

    use flatbuffers::FlatBufferBuilder;
    use rstest::rstest;
    use vortex_array::aggregate_fn::AggregateFnRef;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
    use vortex_array::aggregate_fn::fns::bounded_max::BoundedMaxOptions;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::min::Min;
    use vortex_array::aggregate_fn::fns::sum::Sum;
    use vortex_array::aggregate_fn::session::AggregateFnSession;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::flatbuffers::FlatBuffer;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_array::stats::as_stat_bitset_bytes;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::LayoutBuildContext;
    use crate::build_from_metadata;
    use crate::children::OwnedLayoutChildren;
    use crate::flatbuffers::layout as fbl;
    use crate::layouts::chunked::Chunked;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::struct_::Struct;
    use crate::layouts::zoned::LegacyStatsLayoutEncoding;
    use crate::layouts::zoned::ZonedLayoutEncoding;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
    use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
    use crate::session::LayoutSession;

    fn nested_struct_zoned_buffer(metadata: &[u8], chunked_root: bool) -> FlatBuffer {
        let struct_encoding = u16::from(chunked_root);
        let zoned_encoding = struct_encoding + 1;
        let flat_encoding = zoned_encoding + 1;
        let mut fbb = FlatBufferBuilder::new();
        let data = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: flat_encoding,
                row_count: 3,
                metadata: None,
                children: None,
                segments: None,
            },
        );
        let zones = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: flat_encoding,
                row_count: 1,
                metadata: None,
                children: None,
                segments: None,
            },
        );
        let zoned_children = fbb.create_vector(&[data, zones]);
        let metadata = fbb.create_vector(metadata);
        let zoned = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: zoned_encoding,
                row_count: 3,
                metadata: Some(metadata),
                children: Some(zoned_children),
                segments: None,
            },
        );
        let struct_children = fbb.create_vector(&[zoned]);
        let struct_layout = fbl::Layout::create(
            &mut fbb,
            &fbl::LayoutArgs {
                encoding: struct_encoding,
                row_count: 3,
                metadata: None,
                children: Some(struct_children),
                segments: None,
            },
        );
        let root = if chunked_root {
            let children = fbb.create_vector(&[struct_layout]);
            fbl::Layout::create(
                &mut fbb,
                &fbl::LayoutArgs {
                    encoding: 0,
                    row_count: 3,
                    metadata: None,
                    children: Some(children),
                    segments: None,
                },
            )
        } else {
            struct_layout
        };
        fbb.finish_minimal(root);
        let (bytes, start) = fbb.collapse();
        FlatBuffer::align_from(ByteBuffer::from(bytes).slice(start..))
    }

    fn retained_nested_layout(
        buffer: FlatBuffer,
        dtype: &DType,
        layout_ids: Vec<LayoutId>,
        session: &VortexSession,
    ) -> VortexResult<(usize, usize)> {
        let buffer_bytes = {
            let mut buffer_size = RetainedSize::new();
            buffer_size.visit_buffer(buffer.as_ref());
            buffer_size.total_bytes()
        };
        let root = crate::layout_from_flatbuffer(
            buffer,
            dtype,
            &ReadContext::new(layout_ids),
            &ReadContext::new([]),
            session,
        )?;
        let mut retained_size = RetainedSize::new();
        crate::visit_layout_retained(&root, &mut retained_size);
        Ok((retained_size.total_bytes(), buffer_bytes))
    }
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
            max_bytes: NonZeroUsize::new(128).unwrap(),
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

    #[test]
    fn projected_state_uses_zoned_and_legacy_metadata() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let session = VortexSession::empty().with::<AggregateFnSession>();
        let aggregate_fn = BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(128).unwrap(),
        });
        let zoned = ZonedMetadata {
            zone_len: 8,
            aggregate_specs: Arc::new([aggregate_fn.serialize_proto()?]),
        };
        let aggregate_fns = try_aggregate_fns_from_specs(&zoned.aggregate_specs, &session)?
            .ok_or_else(|| vortex_err!("registered aggregate did not resolve"))?;
        let mut expected = RetainedSize::new();
        expected.visit_arc(&aggregate_fns, |functions, size| {
            for function in functions.iter() {
                function.visit_retained(size);
            }
        });
        let stats_table_dtype = aggregate_stats_table_dtype(&dtype, &aggregate_fns);
        stats_table_dtype.visit_retained(&mut expected);
        assert_eq!(
            ZonedMetadata::projected_state_bytes(&zoned.serialize(), &dtype, &session),
            expected.total_bytes()
        );

        let present_stats = [Stat::IsSorted, Stat::Max];
        let mut legacy = 8u32.to_le_bytes().to_vec();
        legacy.extend(as_stat_bitset_bytes(&present_stats));
        let metadata = LegacyStatsMetadata::deserialize(&legacy)?;
        let ZoneMapSchema::LegacyStats(stats) = metadata.zone_map_schema else {
            return Err(vortex_err!(
                "legacy metadata did not decode its stat bitset"
            ));
        };
        let mut expected = RetainedSize::new();
        expected.visit_arc(&stats, |_, _| {});
        let stats_table_dtype = legacy_stats_table_dtype(&dtype, &stats);
        stats_table_dtype.visit_retained(&mut expected);
        assert_eq!(
            LegacyStatsMetadata::projected_state_bytes(&legacy, &dtype),
            expected.total_bytes()
        );
        Ok(())
    }

    #[test]
    fn lazy_struct_field_projects_nested_zoned_metadata() -> VortexResult<()> {
        let field_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let dtype = DType::struct_([("value", field_dtype.clone())], Nullability::NonNullable);
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<AggregateFnSession>();
        let dtype_buffer = dtype.write_flatbuffer_bytes()?;
        let lazy_dtype = DType::from_flatbuffer(dtype_buffer, &session)?;

        let empty_metadata = ZonedMetadata {
            zone_len: 3,
            aggregate_specs: Arc::new([]),
        }
        .serialize();
        let aggregate_fn = BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(8).unwrap(),
        });
        let metadata = ZonedMetadata {
            zone_len: 3,
            aggregate_specs: Arc::new([aggregate_fn.serialize_proto()?]),
        }
        .serialize();
        let expected_state_bytes =
            ZonedMetadata::projected_state_bytes(&metadata, &field_dtype, &session).saturating_sub(
                ZonedMetadata::projected_state_bytes(&empty_metadata, &field_dtype, &session),
            );
        let wrong_state_bytes =
            ZonedMetadata::projected_state_bytes(&metadata, &lazy_dtype, &session).saturating_sub(
                ZonedMetadata::projected_state_bytes(&empty_metadata, &lazy_dtype, &session),
            );
        assert_ne!(expected_state_bytes, wrong_state_bytes);

        for (chunked_root, layout_ids) in [
            (
                false,
                vec![VTable::id(&Struct), VTable::id(&Zoned), VTable::id(&Flat)],
            ),
            (
                true,
                vec![
                    VTable::id(&Chunked),
                    VTable::id(&Struct),
                    VTable::id(&Zoned),
                    VTable::id(&Flat),
                ],
            ),
        ] {
            let (empty_total, empty_buffer) = retained_nested_layout(
                nested_struct_zoned_buffer(&empty_metadata, chunked_root),
                &lazy_dtype,
                layout_ids.clone(),
                &session,
            )?;
            let (total, buffer) = retained_nested_layout(
                nested_struct_zoned_buffer(&metadata, chunked_root),
                &lazy_dtype,
                layout_ids,
                &session,
            )?;
            assert_eq!(
                total.saturating_sub(empty_total),
                buffer
                    .saturating_sub(empty_buffer)
                    .saturating_add(expected_state_bytes)
            );
        }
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
