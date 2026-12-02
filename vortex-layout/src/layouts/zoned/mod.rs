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
mod plugin;
mod pruning;
mod reader;
mod schema;
mod spec;
pub mod writer;
pub mod zone_map;

use std::num::NonZeroUsize;
use std::sync::Arc;

pub(crate) use builder::AggregateStatsAccumulator;
pub(crate) use legacy_builder::LegacyStatsAccumulator;
pub(crate) use legacy_builder::legacy_stat_values;
pub use plugin::ZonedPlugin;
pub use plugin::zoned_v2_id;
use prost::Message;
pub use schema::MAX_IS_TRUNCATED;
pub use schema::MIN_IS_TRUNCATED;
pub(crate) use schema::default_bounded_stat_max_bytes;
pub(crate) use schema::legacy_stats_to_aggregates;
pub use spec::ZoneMapSpec;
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
use crate::layouts::zoned::reader::ZonedReader;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::lowering::LegacyStats as LegacyStatsPlanEncoding;
use crate::lowering::ZoneMapPlan;
use crate::lowering::ZoneMaps as ZoneMapsPlanEncoding;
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

/// Zoned-layout-specific data: the zone maps of the layout, in the order a reader evaluates
/// them. There is at least one, and zone map `i` is child `i + 1`.
#[derive(Clone, Debug)]
pub struct ZonedData {
    zone_maps: Arc<[ZoneMapSpec]>,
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

    /// The metadata of `vortex.zoned`, which holds one zone map. A layout with several is written
    /// as `vortex.zoned.v2` by [`ZonedPlugin`].
    fn metadata(layout: &Layout<Self>) -> Self::Metadata {
        let [zone_map] = &*layout.zone_maps else {
            vortex_panic!(
                "vortex.zoned holds one zone map, cannot serialize {}",
                layout.zone_maps.len()
            )
        };
        ZonedMetadata {
            zone_len: u32::try_from(zone_map.zone_len).vortex_expect("Invalid zone length"),
            aggregate_specs: match &zone_map.schema {
                ZoneMapSchema::AggregateFns(aggregate_fns) => {
                    aggregate_specs_from_fns(aggregate_fns).vortex_expect(
                        "aggregate functions should be validated as serializable during build",
                    )
                }
                ZoneMapSchema::Unknown(aggregate_specs) => Arc::clone(aggregate_specs),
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
            return ZonedData::try_new(vec![ZoneMapSpec::unknown(
                args.dtype,
                metadata.zone_len as usize,
                Arc::clone(&metadata.aggregate_specs),
            )]);
        };
        aggregate_specs_from_fns(&aggregate_fns)?;
        let stats_table_dtype = aggregate_stats_table_dtype(args.dtype, &aggregate_fns);
        args.children.child(0, args.dtype)?;
        args.children.child(1, &stats_table_dtype)?;
        ZonedData::try_new(vec![ZoneMapSpec {
            zone_len: metadata.zone_len as usize,
            schema: ZoneMapSchema::AggregateFns(aggregate_fns),
            table_dtype: stats_table_dtype,
        }])
    }

    /// The data and the zone maps. A `vortex.zoned.v2` layout may have children after them,
    /// which are ignored.
    fn nslots(layout: &Layout<Self>) -> usize {
        1 + layout.zone_maps.len()
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        ZonedData::child_dtype(layout, idx)
    }

    fn child_type(layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
            _ if idx <= layout.zone_maps.len() => {
                LayoutChildType::Auxiliary(format!("zones.{}", idx - 1).into())
            }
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
        let zone_map = layout.first_zone_map();
        LegacyStatsMetadata {
            zone_len: u32::try_from(zone_map.zone_len).vortex_expect("Invalid zone length"),
            zone_map_schema: zone_map.schema.clone(),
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
            ZoneMapSchema::Unknown(_) => aggregate_stats_table_dtype(args.dtype, &[]),
        };
        args.children.child(0, args.dtype)?;
        args.children.child(1, &stats_table_dtype)?;
        ZonedData::try_new(vec![ZoneMapSpec {
            zone_len: metadata.zone_len as usize,
            schema: metadata.zone_map_schema.clone(),
            table_dtype: stats_table_dtype,
        }])
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        ZonedData::child_dtype(layout, idx)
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

/// Plans a zoned layout with several zone maps: its data with every zone table that the session
/// can read and that holds a statistic.
///
/// With one such table it is the plan of a layout with one zone map, and with none it is the
/// plan of the data child.
fn zone_maps_plan<V: VTable<LayoutData = ZonedData>>(layout: &Layout<V>) -> VortexResult<PlanRef> {
    let metadata = layout.data();
    let has_stats = |table_dtype: &DType| {
        table_dtype
            .as_struct_fields_opt()
            .is_some_and(|fields| fields.nfields() > 0)
    };

    let mut children = Vec::new();
    let mut zone_maps = Vec::new();
    for (index, zone_map) in metadata.zone_maps().iter().enumerate() {
        if zone_map.is_readable() && has_stats(zone_map.table_dtype()) {
            children.push(index + 1);
            zone_maps.push(ZoneMapPlan {
                zone_len: u64::try_from(zone_map.zone_len())?,
                table_dtype: zone_map.table_dtype().clone(),
                aggregate_fns: zone_map.schema.aggregate_fns(),
            });
        }
    }

    let slots = slots_from_layout_slots(
        &layout.to_layout(),
        [0].into_iter().chain(children.iter().copied()),
    );
    Ok(match zone_maps.len() {
        0 => layout
            .slot(0)?
            .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?
            .new_plan()?,
        1 => {
            let zone_map = zone_maps.remove(0);
            ZonedPlan::from_slots(
                layout.dtype().clone(),
                layout.row_count(),
                slots,
                zone_map.zone_len,
                zone_map.aggregate_fns,
            )
            .into_plan()
        }
        _ => ZoneMapsPlanEncoding::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            zone_maps.into(),
        )
        .into_plan(),
    })
}

/// Plans a zoned or legacy stats layout. Both share a child shape: transparent data, auxiliary
/// zones.
///
/// Unoptimized, the plan reads only its data; the optimizer rewrites a statistics predicate over
/// it into a pruning plan. Without zones or statistics it plans the data child directly.
fn zoned_plan<V: VTable<LayoutData = ZonedData>>(layout: &Layout<V>) -> VortexResult<PlanRef> {
    let metadata = layout.data();
    if metadata.zone_maps().len() > 1 {
        return zone_maps_plan(layout);
    }
    // Without zones, or with a zone table holding no statistics, nothing can be pruned.
    let no_stats = metadata
        .stats_table_dtype()
        .as_struct_fields_opt()
        .is_none_or(|fields| fields.nfields() == 0);
    if !metadata.first_zone_map().is_readable() || no_stats {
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
            ZonedData::try_new(vec![ZoneMapSpec {
                zone_len: zone_len.get(),
                schema: ZoneMapSchema::LegacyStats(stats),
                table_dtype: expected_dtype,
            }])?,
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
        if !self.first_zone_map().is_readable() {
            return self
                .slot(0)?
                .vortex_expect("ZonedLayout always has a data child")
                .new_reader(name, segment_source, session, ctx);
        }

        Ok(Arc::new(ZonedReader::try_new(
            self.clone(),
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
        present_aggregates(&self.first_zone_map().schema)
    }
}

/// What the table of a zone map stores for each zone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ZoneMapSchema {
    /// The fixed statistics of a legacy `vortex.stats` table.
    LegacyStats(Arc<[Stat]>),
    /// The partials of aggregates that the session knows.
    AggregateFns(Arc<[AggregateFnRef]>),
    /// Aggregates that the session does not know, as they were read. The zone map is never read,
    /// and keeps its place and its specs so that the layout is written back unchanged.
    Unknown(Arc<[pb::AggregateFn]>),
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
            ZonedData::try_new(vec![ZoneMapSpec {
                zone_len: zone_len.get(),
                schema: ZoneMapSchema::AggregateFns(aggregate_fns),
                table_dtype: expected_dtype,
            }])?,
        )
        .into_typed())
    }

    /// The zone length of the first zone map. See [`Self::zone_maps`] for all of them.
    pub fn zone_len(&self) -> usize {
        self.first_zone_map().zone_len
    }

    /// Returns display names for the zone-map aggregates stored by this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        present_aggregates(&self.first_zone_map().schema)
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
        // Without a zone map that the session can read, there is nothing to prune with.
        if !self.zone_maps().iter().any(ZoneMapSpec::is_readable) {
            return self
                .slot(0)?
                .vortex_expect("ZonedLayout always has a data child")
                .new_reader(name, segment_source, session, ctx);
        }

        Ok(Arc::new(ZonedReader::try_new(
            self.clone(),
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
    /// The data of a zoned layout whose zone maps are `zone_maps`, in child order.
    pub(crate) fn try_new(zone_maps: Vec<ZoneMapSpec>) -> VortexResult<Self> {
        vortex_ensure!(
            !zone_maps.is_empty(),
            "a zoned layout needs at least one zone map"
        );
        Ok(Self {
            zone_maps: zone_maps.into(),
        })
    }

    /// The zone maps, in the order a reader evaluates them. Zone map `i` is child `i + 1`.
    pub(crate) fn zone_maps(&self) -> &[ZoneMapSpec] {
        &self.zone_maps
    }

    /// The first zone map, which is all that a `vortex.zoned` or `vortex.stats` layout holds.
    pub(crate) fn first_zone_map(&self) -> &ZoneMapSpec {
        &self.zone_maps[0]
    }

    /// The dtype of child `idx`: the data, or the table of zone map `idx - 1`.
    fn child_dtype<V: VTable<LayoutData = Self>>(
        layout: &Layout<V>,
        idx: usize,
    ) -> VortexResult<DType> {
        if idx == 0 {
            return Ok(layout.dtype().clone());
        }
        match layout.zone_maps.get(idx - 1) {
            Some(zone_map) => Ok(zone_map.table_dtype.clone()),
            None => vortex_bail!("Invalid child index: {idx}"),
        }
    }

    /// The stats that the first zone table stores if it is a legacy one, or `None` when its
    /// fields are aggregate states.
    pub(crate) fn legacy_stats(&self) -> Option<&Arc<[Stat]>> {
        match &self.first_zone_map().schema {
            ZoneMapSchema::LegacyStats(stats) => Some(stats),
            ZoneMapSchema::AggregateFns(_) | ZoneMapSchema::Unknown(_) => None,
        }
    }

    /// The zone length of the first zone map.
    pub(crate) fn zone_len(&self) -> usize {
        self.first_zone_map().zone_len
    }

    /// The dtype of the first zone table.
    pub(crate) fn stats_table_dtype(&self) -> &DType {
        &self.first_zone_map().table_dtype
    }

    /// The aggregates of the first zone map, which are none if the session does not know them.
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        self.first_zone_map().schema.aggregate_fns()
    }
}

impl ZoneMapSchema {
    /// The aggregates whose states the table holds, which are none if the session does not know
    /// them.
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        match self {
            Self::LegacyStats(stats) => stats
                .iter()
                .filter_map(Stat::aggregate_fn)
                .collect::<Vec<_>>()
                .into(),
            Self::AggregateFns(aggregate_fns) => Arc::clone(aggregate_fns),
            Self::Unknown(_) => Arc::new([]),
        }
    }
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
        ZoneMapSchema::Unknown(_) => Arc::new([]),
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

const ZONED_METADATA_PROTO_VERSION: u8 = 1;

#[derive(Clone, PartialEq, Message)]
struct ZonedMetadataProto {
    #[prost(uint32, tag = "1")]
    zone_len: u32,
    #[prost(message, repeated, tag = "2")]
    aggregate_specs: Vec<pb::AggregateFn>,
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
            ZoneMapSchema::AggregateFns(_) | ZoneMapSchema::Unknown(_) => {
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
    use vortex_array::stats::as_stat_bitset_bytes;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::LayoutBuildContext;
    use crate::children::OwnedLayoutChildren;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomFilter;
    use crate::layouts::zoned::aggregates::bloom_filter::BloomOptions;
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

        assert_eq!(layout.zone_len(), 0);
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

        // An unknown aggregate disables zoned pruning while leaving the data child readable, so
        // the index is ignored rather than turned into a hard read error. The zone map keeps what
        // was read, so the layout is written back unchanged.
        let [zone_map] = layout.zone_maps() else {
            vortex_bail!("vortex.zoned holds one zone map");
        };
        assert!(!zone_map.is_readable());
        assert_eq!(zone_map.zone_len(), 8);
        assert_eq!(
            zone_map.schema,
            ZoneMapSchema::Unknown(metadata.aggregate_specs)
        );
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
