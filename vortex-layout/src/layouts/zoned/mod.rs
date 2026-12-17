//! Zoned layouts wrap a data layout with auxiliary per-zone statistics layouts: its zone maps.
//!
//! The zoned layout tree has these children:
//! - a transparent `data` child containing the underlying column data
//! - one auxiliary child for each zone map, named `zones_0`, `zones_1` and so on, containing one
//!   row of aggregate statistics per zone
//!
//! Each zone map has its own zone length and aggregates, so cheap statistics can cover short
//! zones while larger ones cover long zones. The metadata stores, for each zone map, the logical
//! zone length in rows plus the aggregate functions present in its auxiliary table, and for the
//! layout whether the zone statistics describe the logical column under nullable ancestors (see
//! [`ZonedMetadata`]). During scans, pruning evaluates a falsification predicate against the zones
//! children and only forwards surviving rows to the underlying `data` child.
//!
//! In memory the layout has the ID [`zoned_v2_id`]. A layout with one zone map is written as
//! `vortex.zoned` ([`zoned_v1_id`]), and a layout with several as `vortex.zoned.v2`.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub mod aggregates;
mod builder;
pub(crate) mod legacy_stats;
mod plugin;
mod pruning;
mod reader;
mod schema;
#[cfg(test)]
mod tests;
pub mod writer;
pub mod zone_map;

use std::num::NonZeroUsize;
use std::sync::Arc;

pub(crate) use builder::AggregateStatsAccumulator;
pub use legacy_stats::LegacyStats;
pub use legacy_stats::LegacyStatsData;
pub use legacy_stats::LegacyStatsLayout;
pub use legacy_stats::LegacyStatsLayoutEncoding;
pub use legacy_stats::LegacyStatsMetadata;
pub use legacy_stats::MAX_IS_TRUNCATED;
pub use legacy_stats::MIN_IS_TRUNCATED;
pub use plugin::ZonedMetadata;
pub use plugin::zoned_v1_id;
pub use plugin::zoned_v2_id;
pub(crate) use schema::default_bounded_stat_max_bytes;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_expr::root;
pub use vortex_scan::execution::zone_map::ZoneMapSpec;
use vortex_session::VortexSession;

use crate::Layout;
use crate::LayoutChildType;
use crate::LayoutId;
use crate::LayoutParts;
use crate::LayoutReaderContext;
use crate::LayoutReaderRef;
use crate::LayoutRef;
use crate::VTable;
use crate::children::OwnedLayoutChildren;
use crate::layouts::zoned::reader::ZonedReader;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::try_aggregate_fns_from_specs;
use crate::lowering::slots_from_layout_slots;
use crate::plan::physical::PlanRef;
use crate::plan::physical::ZonedPlan;
use crate::segments::SegmentSource;

/// Zoned layout vtable.
#[derive(Clone, Debug)]
pub struct Zoned;

/// Backwards-compatible plugin name.
pub use Zoned as ZonedLayoutEncoding;

/// Zoned-layout-specific data: the zone maps of the layout.
#[derive(Clone, Debug)]
pub struct ZonedData {
    /// The zone maps in child order: the table of zone map `i` is child `i + 1`. There is at
    /// least one.
    ///
    /// A zone map has no aggregates when the session does not know one of those that the
    /// metadata stores.
    zone_maps: Arc<[ZoneMapSpec]>,
    /// For each zone map, the aggregates as the file stores them if the session does not know one
    /// of them, so that the layout is written back with the metadata it was read with.
    unknown_aggregates: Arc<[Option<Arc<[pb::AggregateFn]>>]>,
    /// Whether the zone statistics describe the logical column under nullable ancestors.
    logical_stats: bool,
}

impl ZonedData {
    /// The data of a layout with `zone_maps`, of which there must be at least one.
    pub(super) fn try_new(
        zone_maps: impl Into<Arc<[ZoneMapSpec]>>,
        logical_stats: bool,
    ) -> VortexResult<Self> {
        let zone_maps = zone_maps.into();
        vortex_ensure!(!zone_maps.is_empty(), "Zoned layout needs a zone map");
        Ok(Self {
            unknown_aggregates: zone_maps.iter().map(|_| None).collect(),
            zone_maps,
            logical_stats,
        })
    }

    /// The data of a layout as a file stores it: over a column of `column_dtype`, with the zone
    /// length and the aggregates of each zone map in child order.
    ///
    /// If the session does not know an aggregate of a zone map but allows unknown plugins, the
    /// zone map has no aggregates and is not [readable](ZoneMapSpec::is_readable): the dtype of
    /// its table is unknown too, so an empty table stands in for it.
    pub(super) fn from_stored(
        column_dtype: &DType,
        zone_maps: impl IntoIterator<Item = (usize, Arc<[pb::AggregateFn]>)>,
        logical_stats: bool,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let mut specs = Vec::new();
        let mut unknown_aggregates = Vec::new();
        for (zone_len, aggregate_specs) in zone_maps {
            // A legacy writer could store aggregates that no longer support the logical type.
            // Without every state dtype we cannot reconstruct this table. Keep the data and any
            // other zone maps readable, and retain the original specs for serialization.
            let aggregate_fns =
                try_aggregate_fns_from_specs(&aggregate_specs, session)?.filter(|fns| {
                    fns.iter()
                        .all(|aggregate| aggregate.state_dtype(column_dtype).is_some())
                });
            unknown_aggregates.push(aggregate_fns.is_none().then_some(aggregate_specs));
            let aggregate_fns = aggregate_fns.unwrap_or_else(|| Arc::new([]));
            specs.push(ZoneMapSpec::new(column_dtype, zone_len, aggregate_fns));
        }
        let mut data = Self::try_new(specs, logical_stats)?;
        data.unknown_aggregates = unknown_aggregates.into();
        Ok(data)
    }

    /// Whether the session knows every aggregate that zone map `idx` stores, and so the dtype of
    /// its table.
    pub(super) fn has_known_aggregates(&self, idx: usize) -> bool {
        self.unknown_aggregates[idx].is_none()
    }

    /// The aggregates of zone map `idx` as a file stores them, in field order.
    ///
    /// Errors if an aggregate cannot be serialized.
    pub(super) fn aggregate_specs(&self, idx: usize) -> VortexResult<Arc<[pb::AggregateFn]>> {
        match &self.unknown_aggregates[idx] {
            Some(aggregate_specs) => Ok(Arc::clone(aggregate_specs)),
            None => aggregate_specs_from_fns(self.zone_maps[idx].aggregate_fns()),
        }
    }
}

impl std::fmt::Display for ZonedData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (idx, zone_map) in self.zone_maps.iter().enumerate() {
            if idx > 0 {
                write!(f, "; ")?;
            }
            write!(
                f,
                "zone_len: {}, aggregates: [{}]",
                zone_map.zone_len(),
                present_aggregates(zone_map.aggregate_fns()).join(", ")
            )?;
        }
        Ok(())
    }
}

/// A layout annotating a data child with per-zone statistics.
pub type ZonedLayout = Layout<Zoned>;

impl VTable for Zoned {
    type LayoutData = ZonedData;

    fn id(&self) -> LayoutId {
        zoned_v2_id()
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            _ => match layout.zone_maps.get(idx - 1) {
                Some(zone_map) => Ok(zone_map.table_dtype().clone()),
                None => vortex_bail!("Invalid child index: {idx}"),
            },
        }
    }

    /// A file may hold children after the tables of the zone maps, which are not read.
    fn nslots(layout: &Layout<Self>) -> usize {
        1 + layout.zone_maps.len()
    }

    fn child_type(layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            _ if idx <= layout.zone_maps.len() => {
                LayoutChildType::Auxiliary(format!("zones_{}", idx - 1).into())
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
        // Each zone table already has the schema of its zone map, so it is read as it is.
        ZonedReader::new_reader(
            layout,
            &layout.zone_maps,
            &root(),
            name,
            segment_source,
            session,
            ctx,
        )
    }

    /// Plans the data with the table of every zone map a plan can prune with.
    ///
    /// Unoptimized, the plan reads only its data; the optimizer rewrites a statistics predicate
    /// over it into pruning plans. Without zones or statistics it plans the data child directly.
    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        // The table of zone map `i` is child `i + 1`.
        let mut children = vec![0];
        let mut zone_maps = Vec::new();
        for (idx, zone_map) in layout.zone_maps.iter().enumerate() {
            if zone_map.is_readable() {
                children.push(idx + 1);
                zone_maps.push(zone_map.clone());
            }
        }
        if zone_maps.is_empty() {
            return layout
                .slot(0)?
                .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?
                .new_plan();
        }
        Ok(ZonedPlan::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots_from_layout_slots(&layout.to_layout(), children),
            zone_maps.into(),
        )?
        .into_plan())
    }
}

impl ZonedLayout {
    /// Create a zoned layout from a data child, a zone-map child, a zone length, and the aggregate
    /// functions stored in the zone map.
    ///
    /// The zone map must describe the logical column: rows that a nullable ancestor nulls out
    /// count as null, as [`ZonedStrategy`] writes them. The layout records this in its metadata.
    ///
    /// [`ZonedStrategy`]: crate::layouts::zoned::writer::ZonedStrategy
    pub fn try_new(
        data: LayoutRef,
        zones: LayoutRef,
        zone_len: NonZeroUsize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> VortexResult<Self> {
        Self::try_new_with_zone_maps(data, [(zones, zone_len, aggregate_fns)])
    }

    /// Create a zoned layout from a data child and its zone maps, each a zone-map child, its zone
    /// length, and the aggregate functions it stores.
    ///
    /// Readers and plans prune with every zone map. A layout with several is written as
    /// `vortex.zoned.v2`, which readers of `vortex.zoned` do not read.
    ///
    /// Errors if a zone-map child does not have the dtype of its zone map's table, or one row for
    /// each zone.
    pub(crate) fn try_new_with_zone_maps(
        data: LayoutRef,
        zone_maps: impl IntoIterator<Item = (LayoutRef, NonZeroUsize, Arc<[AggregateFnRef]>)>,
    ) -> VortexResult<Self> {
        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        let mut children = vec![data];
        let mut specs = Vec::new();
        for (zones, zone_len, aggregate_fns) in zone_maps {
            let zone_map = ZoneMapSpec::new(&dtype, zone_len.get(), aggregate_fns);
            if zones.dtype() != zone_map.table_dtype() {
                vortex_bail!("Invalid zone map layout: zones dtype does not match expected dtype");
            }
            vortex_ensure_eq!(
                zones.row_count(),
                row_count.div_ceil(zone_len.get() as u64),
                "Zone table does not have one row for each zone of {zone_len} rows"
            );

            // Verify that every aggregate is serializable.
            aggregate_specs_from_fns(zone_map.aggregate_fns())?;

            children.push(zones);
            specs.push(zone_map);
        }
        Ok(LayoutParts::new(
            Zoned,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(children),
            ZonedData::try_new(specs, true)?,
        )
        .into_typed())
    }

    /// The zone maps of the layout, of which there is at least one. The table of zone map `i` is
    /// child `i + 1`.
    pub fn zone_maps(&self) -> &[ZoneMapSpec] {
        &self.zone_maps
    }

    /// Returns display names for the aggregates stored by the zone maps of this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        self.zone_maps
            .iter()
            .flat_map(|zone_map| zone_map.aggregate_fns().iter())
            .map(ToString::to_string)
            .collect()
    }
}

fn present_aggregates(aggregate_fns: &[AggregateFnRef]) -> Arc<[String]> {
    aggregate_fns.iter().map(ToString::to_string).collect()
}
