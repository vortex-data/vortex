//! Zoned layouts wrap a data layout with an auxiliary per-zone statistics layout.
//!
//! The zoned layout tree has exactly two children:
//! - a transparent `data` child containing the underlying column data
//! - an auxiliary `zones` child containing one row of aggregate statistics per zone
//!
//! Metadata stores the logical zone length in rows plus the aggregate functions present in the
//! auxiliary table. During scans, pruning first evaluates a falsification predicate against the
//! `zones` child and only forwards surviving rows to the underlying `data` child.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub mod aggregates;
mod builder;
mod legacy_builder;
mod pruning;
mod reader;
mod schema;
pub mod writer;
pub mod zone_map;

use std::num::NonZeroUsize;
use std::sync::Arc;

pub(crate) use builder::AggregateStatsAccumulator;
pub(crate) use legacy_builder::LegacyStatsAccumulator;
pub(crate) use legacy_builder::legacy_stat_values;
use prost::Message;
pub use schema::MAX_IS_TRUNCATED;
pub use schema::MIN_IS_TRUNCATED;
pub(crate) use schema::default_bounded_stat_max_bytes;
pub(crate) use schema::legacy_stats_to_aggregates;
use vortex_array::DeserializeMetadata;
use vortex_array::SerializeMetadata;
use vortex_array::aggregate_fn::AggregateFnRef;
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
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutDeserializeArgs;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::layouts::file_stats::StatisticsFootprint;
use crate::layouts::zoned::reader::ZonedReader;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::lowering::LegacyStats as LegacyStatsPlanEncoding;
use crate::lowering::slots_from_layout_slots;
use crate::plan::physical::PlanRef;
use crate::plan::physical::ZonedPlan;
use crate::segments::SegmentSource;

/// Zoned layout vtable.
#[derive(Clone, Debug)]
pub struct Zoned;

/// Legacy `vortex.stats` layout vtable.
#[derive(Clone, Debug)]
pub struct LegacyStats;

/// Backwards-compatible plugin names.
pub use LegacyStats as LegacyStatsLayoutEncoding;
pub use Zoned as ZonedLayoutEncoding;

/// Zoned-layout-specific data.
#[derive(Clone, Debug)]
pub struct ZonedData {
    zone_len: usize,
    zone_map_schema: ZoneMapSchema,
    stats_table_dtype: DType,
}

/// A layout annotating a data child with per-zone statistics.
pub type ZonedLayout = Layout<Zoned>;
/// A legacy `vortex.stats` layout using the same runtime data.
pub type LegacyStatsLayout = Layout<LegacyStats>;

impl VTable for Zoned {
    type LayoutData = ZonedData;
    type Metadata = ZonedMetadata;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.zoned");
        *ID
    }

    fn metadata(layout: &Layout<Self>) -> Self::Metadata {
        ZonedMetadata {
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
        }
    }

    fn deserialize(
        &self,
        args: &LayoutDeserializeArgs<'_>,
        metadata: &ZonedMetadata,
    ) -> VortexResult<Self::LayoutData> {
        vortex_ensure_eq!(
            args.children.nchildren(),
            2,
            "ZonedLayout expects exactly 2 children (data, zones)"
        );
        vortex_ensure_eq!(args.children.child_row_count(0), args.row_count);
        let Some(aggregate_fns) =
            try_aggregate_fns_from_specs(&metadata.aggregate_specs, args.session)?
        else {
            args.children.child(0, args.dtype)?;
            return Ok(ZonedData {
                zone_len: 0,
                zone_map_schema: ZoneMapSchema::AggregateFns(Arc::new([])),
                stats_table_dtype: aggregate_stats_table_dtype(args.dtype, &[]),
            });
        };
        aggregate_specs_from_fns(&aggregate_fns)?;
        let stats_table_dtype = aggregate_stats_table_dtype(args.dtype, &aggregate_fns);
        args.children.child(0, args.dtype)?;
        args.children.child(1, &stats_table_dtype)?;
        Ok(ZonedData {
            zone_len: metadata.zone_len as usize,
            zone_map_schema: ZoneMapSchema::AggregateFns(aggregate_fns),
            stats_table_dtype,
        })
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            1 => Ok(layout.stats_table_dtype.clone()),
            _ => vortex_bail!("Invalid child index: {idx}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
            _ => vortex_panic!("Invalid child index: {}", idx),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        layout.zoned_reader(name, segment_source, session, ctx)
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        zoned_plan(layout)
    }
}

impl VTable for LegacyStats {
    type LayoutData = ZonedData;
    type Metadata = LegacyStatsMetadata;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.stats");
        *ID
    }

    fn metadata(layout: &Layout<Self>) -> Self::Metadata {
        LegacyStatsMetadata {
            zone_len: u32::try_from(layout.zone_len).vortex_expect("Invalid zone length"),
            zone_map_schema: layout.zone_map_schema.clone(),
        }
    }

    fn deserialize(
        &self,
        args: &LayoutDeserializeArgs<'_>,
        metadata: &LegacyStatsMetadata,
    ) -> VortexResult<Self::LayoutData> {
        vortex_ensure_eq!(
            args.children.nchildren(),
            2,
            "LegacyStatsLayout expects exactly 2 children (data, zones)"
        );
        let stats_table_dtype = match &metadata.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => legacy_stats_table_dtype(args.dtype, stats),
            ZoneMapSchema::AggregateFns(aggregate_fns) => {
                aggregate_stats_table_dtype(args.dtype, aggregate_fns)
            }
        };
        args.children.child(0, args.dtype)?;
        args.children.child(1, &stats_table_dtype)?;
        Ok(ZonedData {
            zone_len: metadata.zone_len as usize,
            zone_map_schema: metadata.zone_map_schema.clone(),
            stats_table_dtype,
        })
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            1 => Ok(layout.stats_table_dtype.clone()),
            _ => vortex_bail!("Invalid child index: {idx}"),
        }
    }

    fn child_type(_layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
            _ => vortex_panic!("Invalid child index: {idx}"),
        }
    }

    fn new_reader(
        layout: &Layout<Self>,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        layout.zoned_reader(name, segment_source, session, ctx)
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        zoned_plan(layout)
    }
}

/// Plans a zoned or legacy stats layout. Both share a child shape: transparent data, auxiliary
/// zones.
///
/// Unoptimized, the plan reads only its data; the optimizer rewrites a statistics predicate over
/// it into a pruning plan. Without zones or statistics it plans the data child directly.
fn zoned_plan<V: VTable<LayoutData = ZonedData>>(layout: &Layout<V>) -> VortexResult<PlanRef> {
    let metadata = layout.data();
    // Without zones, or with a zone table holding no statistics, nothing can be pruned.
    let no_stats = metadata
        .stats_table_dtype()
        .as_struct_fields_opt()
        .is_none_or(|fields| fields.nfields() == 0);
    if metadata.zone_len() == 0 || no_stats {
        let data = layout
            .slot(0)?
            .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?;
        return data.new_plan();
    }
    let slots = slots_from_layout_slots(&layout.to_layout(), [0, 1]);
    let zone_len = u64::try_from(metadata.zone_len())?;
    // A legacy table is converted to the aggregate schema when the plan is optimized.
    Ok(match metadata.legacy_stats() {
        Some(stats) => LegacyStatsPlanEncoding::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            zone_len,
            Arc::clone(stats),
        )
        .into_plan(),
        None => ZonedPlan::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            zone_len,
            metadata.aggregate_fns(),
        )
        .into_plan(),
    })
}

impl LegacyStatsLayout {
    /// Create a legacy `vortex.stats` layout from a data child, a zone-map child, a zone length,
    /// and the stats stored in the zone map.
    ///
    /// Write this layout only for readers that do not know `vortex.zoned`.
    pub(crate) fn try_new(
        data: LayoutRef,
        zones: LayoutRef,
        zone_len: NonZeroUsize,
        stats: Arc<[Stat]>,
    ) -> VortexResult<Self> {
        let expected_dtype = legacy_stats_table_dtype(data.dtype(), &stats);
        if zones.dtype() != &expected_dtype {
            vortex_bail!(
                "Invalid legacy zone map layout: zones dtype {} does not match expected dtype {}",
                zones.dtype(),
                expected_dtype
            );
        }

        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        Ok(LayoutParts::new(
            LegacyStats,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![data, zones]),
            ZonedData {
                zone_len: zone_len.get(),
                zone_map_schema: ZoneMapSchema::LegacyStats(stats),
                stats_table_dtype: expected_dtype,
            },
        )
        .into_typed())
    }

    fn zoned_reader(
        &self,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        if self.zone_len == 0 {
            return self
                .slot(0)?
                .vortex_expect("ZonedLayout always has a data child")
                .new_reader(name, segment_source, session, ctx);
        }

        Ok(Arc::new(ZonedReader::try_new(
            self.clone(),
            self.nzones(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )?))
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }

    /// Returns display names for the zone-map aggregates stored by this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        present_aggregates(&self.zone_map_schema)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ZoneMapSchema {
    LegacyStats(Arc<[Stat]>),
    AggregateFns(Arc<[AggregateFnRef]>),
}

impl ZonedLayout {
    /// Create a zoned layout from a data child, a zone-map child, a zone length, and the aggregate
    /// functions stored in the zone map.
    pub fn try_new(
        data: LayoutRef,
        zones: LayoutRef,
        zone_len: NonZeroUsize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> VortexResult<Self> {
        let expected_dtype = aggregate_stats_table_dtype(data.dtype(), &aggregate_fns);
        if zones.dtype() != &expected_dtype {
            vortex_bail!("Invalid zone map layout: zones dtype does not match expected dtype");
        }

        // Verify that every aggregate is serializable.
        aggregate_specs_from_fns(&aggregate_fns)?;

        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        Ok(LayoutParts::new(
            Zoned,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![data, zones]),
            ZonedData {
                zone_len: zone_len.get(),
                zone_map_schema: ZoneMapSchema::AggregateFns(aggregate_fns),
                stats_table_dtype: expected_dtype,
            },
        )
        .into_typed())
    }

    pub fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// Returns display names for the zone-map aggregates stored by this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        present_aggregates(&self.zone_map_schema)
    }

    /// Builds a reader for a zoned layout, bypassing [`ZonedReader`] when the zone map is empty
    /// (`zone_len == 0`) and reading the data child directly, since there is nothing to prune with.
    /// This covers both legacy zero-length zones and layouts whose aggregates the session cannot
    /// reconstruct.
    fn zoned_reader(
        &self,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
        ctx: &LayoutReaderContext,
    ) -> VortexResult<LayoutReaderRef> {
        if self.zone_len == 0 {
            return self
                .slot(0)?
                .vortex_expect("ZonedLayout always has a data child")
                .new_reader(name, segment_source, session, ctx);
        }

        Ok(Arc::new(ZonedReader::try_new(
            self.clone(),
            self.nzones(),
            name,
            segment_source,
            session.clone(),
            ctx.clone(),
        )?))
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }
}

impl ZonedData {
    /// The stats a legacy zone table stores, or `None` when its fields are aggregate states.
    pub(crate) fn legacy_stats(&self) -> Option<&Arc<[Stat]>> {
        match &self.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => Some(stats),
            ZoneMapSchema::AggregateFns(_) => None,
        }
    }

    pub(crate) fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The dtype of the zone table.
    pub(crate) fn stats_table_dtype(&self) -> &DType {
        &self.stats_table_dtype
    }

    /// Estimates the heap bytes of the state that a built zone map derives from its metadata: the
    /// stats-table dtype and the stats or aggregate functions it holds.
    pub(crate) fn zone_map_state_bytes<'a>(
        &'a self,
        footprint: &mut StatisticsFootprint<'a>,
    ) -> usize {
        let schema_bytes = match &self.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => size_of_val(stats.as_ref()),
            ZoneMapSchema::AggregateFns(aggregate_fns) => aggregate_fns.iter().fold(
                size_of_val(aggregate_fns.as_ref()),
                |bytes, aggregate_fn| {
                    bytes.saturating_add(footprint.add_aggregate_fn(aggregate_fn))
                },
            ),
        };

        footprint
            .add_dtype(&self.stats_table_dtype)
            .saturating_add(schema_bytes)
    }

    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        match &self.zone_map_schema {
            ZoneMapSchema::LegacyStats(stats) => stats
                .iter()
                .filter_map(Stat::aggregate_fn)
                .collect::<Vec<_>>()
                .into(),
            ZoneMapSchema::AggregateFns(aggregate_fns) => Arc::clone(aggregate_fns),
        }
    }
}

/// Projects the bytes that [`ZonedData::zone_map_state_bytes`] measures once a zone map with
/// `aggregate_count` stats or aggregate functions is built, so that the state of a lazy zone map
/// can be estimated without building it.
///
/// The projection covers the built-in aggregates. Plugin aggregates with large options can exceed
/// it.
pub(crate) fn projected_zone_map_state_bytes(aggregate_count: usize) -> usize {
    // Each aggregate adds a stats-table field (its name, dtype, and state dtype) and an aggregate
    // function. These values cover the built-in aggregates on primitive, decimal, string, and
    // struct columns, with the least margin for the bounded min and max of a string column.
    // `test_projected_zone_map_state_covers_built_state` fails if they fall below the built state.
    const BASE_BYTES: usize = 256;
    const BYTES_PER_AGGREGATE: usize = 256;

    BASE_BYTES.saturating_add(aggregate_count.saturating_mul(BYTES_PER_AGGREGATE))
}

fn present_aggregates(schema: &ZoneMapSchema) -> Arc<[String]> {
    match schema {
        ZoneMapSchema::LegacyStats(stats) => stats
            .iter()
            .filter_map(Stat::aggregate_fn)
            .map(|aggregate_fn| aggregate_fn.to_string())
            .collect::<Vec<_>>()
            .into(),
        ZoneMapSchema::AggregateFns(aggregate_fns) => aggregate_fns
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .into(),
    }
}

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

impl DeserializeMetadata for ZonedMetadata {
    type Output = Self;

    fn deserialize(metadata: &[u8]) -> VortexResult<Self::Output> {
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

impl SerializeMetadata for ZonedMetadata {
    fn serialize(self) -> Vec<u8> {
        let proto = ZonedMetadataProto {
            zone_len: self.zone_len,
            aggregate_specs: self.aggregate_specs.to_vec(),
        };
        let mut metadata = vec![ZONED_METADATA_PROTO_VERSION];
        metadata.extend(proto.encode_to_vec());
        metadata
    }
}

impl DeserializeMetadata for LegacyStatsMetadata {
    type Output = Self;

    fn deserialize(metadata: &[u8]) -> VortexResult<Self::Output> {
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

impl SerializeMetadata for LegacyStatsMetadata {
    fn serialize(self) -> Vec<u8> {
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

#[cfg(test)]
mod tests {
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
    use crate::LayoutBuildContext;
    use crate::LayoutContext;
    use crate::VerifiedLayout;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
    use crate::layouts::zoned::schema::aggregate_state_dtype;
    use crate::layouts::zoned::schema::default_bounded_stat_max_bytes;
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
    fn assert_projection_covers_built_state<V: VTable<LayoutData = ZonedData>>(
        layout: &Layout<V>,
        projected_state_bytes: fn(&[u8]) -> usize,
    ) -> VortexResult<()> {
        let built = layout
            .data()
            .zone_map_state_bytes(&mut StatisticsFootprint::default());
        let projected = projected_state_bytes(&V::metadata(layout).serialize());

        assert!(
            projected >= built,
            "{} {}: projected {projected} < built {built}",
            layout.vtable().id(),
            layout.dtype(),
        );

        let session = VortexSession::empty().with::<LayoutSession>();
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
            layout.vtable().id(),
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

        let layout = <LegacyStats as VTable>::build(
            &LegacyStatsLayoutEncoding,
            &dtype,
            0,
            &LegacyStatsMetadata {
                zone_len: 0,
                zone_map_schema: ZoneMapSchema::LegacyStats(Arc::new([])),
            },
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

        let result = <Zoned as VTable>::build(
            &ZonedLayoutEncoding,
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            0,
            &metadata,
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

        let layout = <Zoned as VTable>::build(
            &ZonedLayoutEncoding,
            &dtype,
            0,
            &metadata,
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

        let result = <Zoned as VTable>::build(
            &ZonedLayoutEncoding,
            &dtype,
            0,
            &metadata,
            vec![],
            children.as_ref(),
            &build_ctx,
        );

        assert!(result.is_err());
    }
}
