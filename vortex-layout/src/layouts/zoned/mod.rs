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
pub(crate) mod legacy_stats;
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
pub use legacy_stats::LegacyStats;
pub use legacy_stats::LegacyStatsData;
pub use legacy_stats::LegacyStatsLayout;
pub use legacy_stats::LegacyStatsLayoutEncoding;
pub use legacy_stats::LegacyStatsMetadata;
pub use legacy_stats::MAX_IS_TRUNCATED;
pub use legacy_stats::MIN_IS_TRUNCATED;
pub use plugin::ZonedMetadata;
pub(crate) use schema::default_bounded_stat_max_bytes;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::proto::expr as pb;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_expr::root;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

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
use crate::layouts::zoned::spec::ZoneMapSpec;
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
    /// The zone maps in child order: the table of zone map `i` is child `i + 1`.
    ///
    /// Each has its own zone length and aggregates. The metadata stores one zone map, so a layout
    /// that a file holds or that [`ZonedStrategy`](writer::ZonedStrategy) writes has exactly one.
    zone_maps: Arc<[ZoneMapEntry]>,
}

/// One zone map in the list of a zoned layout: the spec that a reader prunes with, and the
/// aggregates as the metadata stores them.
#[derive(Clone, Debug)]
struct ZoneMapEntry {
    /// The zone map to prune with. It has no aggregates when the session does not know one of
    /// `aggregate_specs`.
    spec: ZoneMapSpec,
    /// The aggregates of the zone table as the metadata stores them, which is how the layout
    /// writes them back.
    aggregate_specs: Arc<[pb::AggregateFn]>,
}

impl ZonedData {
    /// The data of a layout with one zone map, which stores `aggregate_specs`.
    fn new(spec: ZoneMapSpec, aggregate_specs: Arc<[pb::AggregateFn]>) -> Self {
        Self {
            zone_maps: Arc::new([ZoneMapEntry {
                spec,
                aggregate_specs,
            }]),
        }
    }

    /// The zone map of a layout that has exactly one.
    ///
    /// Plans and the metadata handle one zone map, so they fail on a layout with several instead
    /// of ignoring the others.
    fn only_zone_map(&self) -> VortexResult<&ZoneMapEntry> {
        match self.zone_maps.as_ref() {
            [zone_map] => Ok(zone_map),
            zone_maps => vortex_bail!(
                "Zoned layout has {} zone maps, expected exactly one",
                zone_maps.len()
            ),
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
                zone_map.spec.zone_len(),
                present_aggregates(zone_map.spec.aggregate_fns()).join(", ")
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
        static ID: CachedId = CachedId::new("vortex.zoned");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        match idx {
            0 => Ok(layout.dtype().clone()),
            _ => match layout.zone_maps.get(idx - 1) {
                Some(zone_map) => Ok(zone_map.spec.table_dtype().clone()),
                None => vortex_bail!("Invalid child index: {idx}"),
            },
        }
    }

    fn child_type(layout: &Layout<Self>, idx: usize) -> LayoutChildType {
        match idx {
            0 => LayoutChildType::Transparent("data".into()),
            1 => LayoutChildType::Auxiliary("zones".into()),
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
            layout.zone_maps.iter().map(|zone_map| &zone_map.spec),
            &root(),
            name,
            segment_source,
            session,
            ctx,
        )
    }

    /// Unoptimized, the plan reads only its data; the optimizer rewrites a statistics predicate
    /// over it into a pruning plan. Without zones or statistics it plans the data child directly.
    ///
    /// A [`ZonedPlan`] holds one zone map, so a layout with several has no plan yet.
    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        let zone_map = &layout.only_zone_map()?.spec;
        if !zone_map.is_readable() {
            let data = layout
                .slot(0)?
                .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?;
            return data.new_plan();
        }
        let slots = slots_from_layout_slots(&layout.to_layout(), [0, 1]);
        Ok(ZonedPlan::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            u64::try_from(zone_map.zone_len())?,
            Arc::clone(zone_map.aggregate_fns()),
        )
        .into_plan())
    }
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
        Self::try_new_with_zone_maps(data, [(zones, zone_len, aggregate_fns)])
    }

    /// Create a zoned layout from a data child and its zone maps, each a zone-map child, its zone
    /// length, and the aggregate functions it stores.
    ///
    /// A reader prunes with every zone map. A layout with several can be neither planned nor
    /// serialized yet.
    pub(crate) fn try_new_with_zone_maps(
        data: LayoutRef,
        zone_maps: impl IntoIterator<Item = (LayoutRef, NonZeroUsize, Arc<[AggregateFnRef]>)>,
    ) -> VortexResult<Self> {
        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        let mut children = vec![data];
        let mut specs = Vec::new();
        for (zones, zone_len, aggregate_fns) in zone_maps {
            let spec = ZoneMapSpec::new(&dtype, zone_len.get(), aggregate_fns);
            if zones.dtype() != spec.table_dtype() {
                vortex_bail!("Invalid zone map layout: zones dtype does not match expected dtype");
            }

            // Every aggregate must be serializable.
            let aggregate_specs = aggregate_specs_from_fns(spec.aggregate_fns())?;

            children.push(zones);
            specs.push(ZoneMapEntry {
                spec,
                aggregate_specs,
            });
        }
        vortex_ensure!(!specs.is_empty(), "Zoned layout needs a zone map");

        Ok(LayoutParts::new(
            Zoned,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(children),
            ZonedData {
                zone_maps: specs.into(),
            },
        )
        .into_typed())
    }

    /// The zone length of the layout's zone map.
    ///
    /// # Panics
    ///
    /// Panics if the layout has several zone maps, each with its own zone length.
    pub fn zone_len(&self) -> usize {
        self.only_zone_map()
            .vortex_expect("zone_len of a zoned layout with several zone maps")
            .spec
            .zone_len()
    }

    /// Returns display names for the zone-map aggregates stored by this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        self.zone_maps
            .iter()
            .flat_map(|zone_map| zone_map.spec.aggregate_fns().iter())
            .map(ToString::to_string)
            .collect()
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }
}

fn present_aggregates(aggregate_fns: &[AggregateFnRef]) -> Arc<[String]> {
    aggregate_fns.iter().map(ToString::to_string).collect()
}
