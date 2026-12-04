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
mod legacy_stats;
mod plugin;
mod pruning;
mod reader;
mod schema;
pub mod writer;
pub mod zone_map;

use std::num::NonZeroUsize;
use std::sync::Arc;

pub(crate) use builder::AggregateStatsAccumulator;
pub use legacy_stats::LegacyStats;
pub(crate) use legacy_stats::LegacyStatsAccumulator;
pub use legacy_stats::LegacyStatsData;
pub use legacy_stats::LegacyStatsLayout;
pub use legacy_stats::LegacyStatsLayoutEncoding;
pub use legacy_stats::LegacyStatsMetadata;
pub use legacy_stats::MAX_IS_TRUNCATED;
pub use legacy_stats::MIN_IS_TRUNCATED;
pub(crate) use legacy_stats::legacy_stat_values;
pub(crate) use legacy_stats::legacy_stats_to_aggregates;
pub use plugin::ZonedMetadata;
pub(crate) use schema::default_bounded_stat_max_bytes;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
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
use crate::layouts::zoned::reader::ZoneMapRead;
use crate::layouts::zoned::reader::ZonedReader;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::lowering::slots_from_layout_slots;
use crate::plan::physical::PlanRef;
use crate::plan::physical::ZonedPlan;
use crate::segments::SegmentSource;

/// Zoned layout vtable.
#[derive(Clone, Debug)]
pub struct Zoned;

/// Backwards-compatible plugin name.
pub use Zoned as ZonedLayoutEncoding;

/// Zoned-layout-specific data.
#[derive(Clone, Debug)]
pub struct ZonedData {
    zone_len: usize,
    /// The aggregates the zone table stores, in field order.
    aggregate_fns: Arc<[AggregateFnRef]>,
    stats_table_dtype: DType,
}

impl std::fmt::Display for ZonedData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "zone_len: {}, aggregates: [{}]",
            self.zone_len,
            present_aggregates(&self.aggregate_fns).join(", ")
        )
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

    /// Unoptimized, the plan reads only its data; the optimizer rewrites a statistics predicate
    /// over it into a pruning plan. Without zones or statistics it plans the data child directly.
    fn new_plan(layout: &Layout<Self>) -> VortexResult<PlanRef> {
        let no_stats = layout
            .stats_table_dtype
            .as_struct_fields_opt()
            .is_none_or(|fields| fields.nfields() == 0);
        if layout.zone_len == 0 || no_stats {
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
            u64::try_from(layout.zone_len)?,
            Arc::clone(&layout.aggregate_fns),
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
                aggregate_fns,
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
        present_aggregates(&self.aggregate_fns)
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
            ZoneMapRead {
                zone_len: self.zone_len,
                aggregate_fns: self.aggregate_fns(),
                zones_projection: root(),
            },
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
    pub(crate) fn aggregate_fns(&self) -> Arc<[AggregateFnRef]> {
        Arc::clone(&self.aggregate_fns)
    }
}

fn present_aggregates(aggregate_fns: &[AggregateFnRef]) -> Arc<[String]> {
    aggregate_fns.iter().map(ToString::to_string).collect()
}
