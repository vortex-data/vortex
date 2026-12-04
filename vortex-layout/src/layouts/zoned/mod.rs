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
pub use plugin::LegacyStatsMetadata;
pub use plugin::ZonedMetadata;
pub use schema::MAX_IS_TRUNCATED;
pub use schema::MIN_IS_TRUNCATED;
pub(crate) use schema::default_bounded_stat_max_bytes;
pub(crate) use schema::legacy_stats_to_aggregates;
pub use spec::ZoneMapSpec;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::proto::expr as pb;
use vortex_array::stats::Stat;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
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

/// Zoned-layout-specific data: the specifications of the zone maps the layout holds, in the order
/// by which a reader evaluates them.
#[derive(Clone, Debug)]
pub struct ZonedData {
    /// The specifications that describe each zone map. It must be the case that
    /// `zone_map_specs.len() >= 1`. Zone map `i` is child `i + 1`.
    zone_map_specs: Arc<[ZoneMapSpec]>,
}

impl std::fmt::Display for ZonedData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (idx, zone_map) in self.zone_map_specs.iter().enumerate() {
            if idx > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{zone_map}")?;
        }
        Ok(())
    }
}

/// A layout annotating a data child with per-zone statistics.
pub type ZonedLayout = Layout<Zoned>;
/// A legacy `vortex.stats` layout using the same runtime data.
pub type LegacyStatsLayout = Layout<LegacyStats>;

impl VTable for Zoned {
    type LayoutData = ZonedData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.zoned");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        // Child 0 is the data, and child `i + 1` is the table of zone map `i`.
        if idx == 0 {
            return Ok(layout.dtype().clone());
        }
        match layout.zone_map_specs.get(idx - 1) {
            Some(zone_map) => Ok(zone_map.child_dtype()),
            None => vortex_bail!("Invalid child index: {idx}"),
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
        zoned_reader(layout, name, segment_source, session, ctx)
    }

    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        zoned_plan(layout)
    }
}

impl VTable for LegacyStats {
    type LayoutData = ZonedData;

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.stats");
        *ID
    }

    fn child_dtype(layout: &Layout<Self>, idx: usize) -> VortexResult<DType> {
        // Child 0 is the data, and child `i + 1` is the table of zone map `i`.
        if idx == 0 {
            return Ok(layout.dtype().clone());
        }
        match layout.zone_map_specs.get(idx - 1) {
            Some(zone_map) => Ok(zone_map.child_dtype()),
            None => vortex_bail!("Invalid child index: {idx}"),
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
        zoned_reader(layout, name, segment_source, session, ctx)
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
    let zone_map = layout.data().only_zone_map()?;
    let data_plan = || -> VortexResult<PlanRef> {
        layout
            .slot(0)?
            .ok_or_else(|| vortex_err!("Zoned layout has no data child"))?
            .new_plan()
    };
    // Without zones, or with a zone table holding no statistics, nothing can be pruned.
    let has_stats = zone_map
        .table_dtype()
        .and_then(DType::as_struct_fields_opt)
        .is_some_and(|fields| fields.nfields() > 0);
    let Some(zone_len) = zone_map.nonzero_zone_len().filter(|_| has_stats) else {
        return data_plan();
    };
    let slots = slots_from_layout_slots(&layout.to_layout(), [0, 1]);
    match zone_map.schema() {
        // A legacy table is converted to the aggregate schema when the plan is optimized.
        ZoneMapSchema::LegacyStats(stats) => Ok(LegacyStatsPlanEncoding::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            zone_len.get(),
            Arc::clone(stats),
        )
        .into_plan()),
        ZoneMapSchema::AggregateFns(aggregate_fns) => Ok(ZonedPlan::from_slots(
            layout.dtype().clone(),
            layout.row_count(),
            slots,
            zone_len.get(),
            Arc::clone(aggregate_fns),
        )
        .into_plan()),
        // The session does not know one of the aggregates, so there is nothing to prune with.
        ZoneMapSchema::Unresolved(_) => data_plan(),
    }
}

/// Builds a reader for a zoned or legacy stats layout.
///
/// When the zone map is not [readable](ZoneMapSpec::is_readable) there is nothing to prune with,
/// so this bypasses [`ZonedReader`] and reads the data child directly. This covers both legacy
/// zero-length zones and layouts whose aggregates the session cannot reconstruct.
fn zoned_reader<V: VTable<LayoutData = ZonedData>>(
    layout: &Layout<V>,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    session: &VortexSession,
    ctx: &LayoutReaderContext,
) -> VortexResult<LayoutReaderRef> {
    if !layout.data().only_zone_map()?.is_readable() {
        return layout
            .slot(0)?
            .vortex_expect("ZonedLayout always has a data child")
            .new_reader(name, segment_source, session, ctx);
    }

    Ok(Arc::new(ZonedReader::try_new(
        layout.clone(),
        name,
        segment_source,
        session.clone(),
        ctx.clone(),
    )?))
}

impl<V: VTable<LayoutData = ZonedData>> Layout<V> {
    /// The zone maps of this layout, in the order by which a reader evaluates them. Zone map `i`
    /// is child `i + 1`.
    pub fn zone_maps(&self) -> &[ZoneMapSpec] {
        &self.data().zone_map_specs
    }

    /// Returns display names for the zone-map aggregates stored by this layout.
    pub fn present_aggregates(&self) -> Arc<[String]> {
        self.zone_maps()
            .iter()
            .flat_map(ZoneMapSpec::aggregate_names)
            .collect()
    }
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
        let zone_map = ZoneMapSpec::legacy(data.dtype(), zone_len.get(), stats);
        let expected_dtype = zone_map.child_dtype();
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
            ZonedData::new(zone_map),
        )
        .into_typed())
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }
}

/// What the table of a zone map stores for each zone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ZoneMapSchema {
    /// The fixed statistics of a legacy `vortex.stats` table.
    LegacyStats(Arc<[Stat]>),
    /// The partials of aggregates that the session knows.
    AggregateFns(Arc<[AggregateFnRef]>),
    /// The partials of aggregates of which the session does not know at least one, as the file
    /// stores them. The zone map cannot be read, but it can be written back unchanged.
    Unresolved(Arc<[pb::AggregateFn]>),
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
        // Verify that every aggregate is serializable.
        aggregate_specs_from_fns(&aggregate_fns)?;

        let zone_map = ZoneMapSpec::aggregates(data.dtype(), zone_len.get(), aggregate_fns);
        if zones.dtype() != &zone_map.child_dtype() {
            vortex_bail!("Invalid zone map layout: zones dtype does not match expected dtype");
        }

        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        Ok(LayoutParts::new(
            Zoned,
            dtype,
            row_count,
            Vec::new(),
            OwnedLayoutChildren::layout_children(vec![data, zones]),
            ZonedData::new(zone_map),
        )
        .into_typed())
    }

    pub fn nzones(&self) -> usize {
        usize::try_from(self.children().child_row_count(1))
            .vortex_expect("Invalid number of zones, cannot handle more than usize zones")
    }
}

impl ZonedData {
    /// The data of a zoned layout with one zone map, which is all that `vortex.zoned` and
    /// `vortex.stats` can hold.
    pub(crate) fn new(zone_map: ZoneMapSpec) -> Self {
        Self {
            zone_map_specs: Arc::new([zone_map]),
        }
    }

    /// The zone map of a layout that holds exactly one, which is all that `vortex.zoned` and
    /// `vortex.stats` store and all that the reader and the planner prune with.
    ///
    /// Errors for a layout that holds several, so that code that handles one zone map cannot
    /// silently ignore the others.
    pub(crate) fn only_zone_map(&self) -> VortexResult<&ZoneMapSpec> {
        match &*self.zone_map_specs {
            [zone_map] => Ok(zone_map),
            zone_maps => vortex_bail!(
                "Zoned layout holds {} zone maps, but only one is supported",
                zone_maps.len()
            ),
        }
    }
}
