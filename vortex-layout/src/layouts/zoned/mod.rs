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
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;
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

/// Zoned-layout-specific data: the zone maps of the layout. There is at least one, and zone map
/// `i` is child `i + 1`.
#[derive(Clone, Debug)]
pub struct ZonedData {
    zone_maps: Arc<[ZoneMapSpec]>,
}

impl std::fmt::Display for ZonedData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "zone_len: {}, aggregates: [{}]",
            self.zone_len(),
            present_aggregates(&self.first_zone_map().schema).join(", ")
        )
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
        ZonedData::child_dtype(layout, idx)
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

    fn id(&self) -> LayoutId {
        static ID: CachedId = CachedId::new("vortex.stats");
        *ID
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
            ZonedData::new(ZoneMapSpec {
                zone_len: zone_len.get(),
                schema: ZoneMapSchema::LegacyStats(stats),
                table_dtype: expected_dtype,
            }),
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
            ZonedData::new(ZoneMapSpec {
                zone_len: zone_len.get(),
                schema: ZoneMapSchema::AggregateFns(aggregate_fns),
                table_dtype: expected_dtype,
            }),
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
        if !self.first_zone_map().is_readable() {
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
    /// The data of a zoned layout with one zone map, which is all that `vortex.zoned` and
    /// `vortex.stats` can hold.
    pub(crate) fn new(zone_map: ZoneMapSpec) -> Self {
        Self {
            zone_maps: Arc::new([zone_map]),
        }
    }

    /// The zone maps. Zone map `i` is child `i + 1`.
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
            ZoneMapSchema::AggregateFns(_) => None,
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

    /// The aggregates of the first zone map.
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        match &self.first_zone_map().schema {
            ZoneMapSchema::LegacyStats(stats) => stats
                .iter()
                .filter_map(Stat::aggregate_fn)
                .collect::<Vec<_>>()
                .into(),
            ZoneMapSchema::AggregateFns(aggregate_fns) => Arc::clone(aggregate_fns),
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
    }
}
