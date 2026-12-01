// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The zone maps of a zoned layout.
//!
//! Each zone map is a table with its own zone length and aggregates. The zone lengths are
//! independent of each other, so cheap statistics such as min and max can cover short zones while
//! larger ones such as Bloom filters cover long zones. The [plugin](super::plugin) decides how
//! such a layout is written.

use std::num::NonZeroUsize;
use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;

use crate::LayoutParts;
use crate::LayoutRef;
use crate::children::layout_children;
use crate::layouts::zoned::ZoneMapSchema;
use crate::layouts::zoned::Zoned;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::schema::aggregate_specs_from_fns;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;

/// One zone map of a zoned layout: its zone length and what its table stores for each zone.
#[derive(Clone, Debug)]
pub struct ZoneMapSpec {
    pub(super) zone_len: usize,
    pub(super) schema: ZoneMapSchema,
    pub(super) table_dtype: DType,
}

impl ZoneMapSpec {
    /// Describes a zone map over a column of `column_dtype`, with zones of `zone_len` rows that
    /// each store the partials of `aggregate_fns`.
    ///
    /// Errors if an aggregate cannot be serialized.
    pub fn try_new(
        column_dtype: &DType,
        zone_len: NonZeroUsize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> VortexResult<Self> {
        aggregate_specs_from_fns(&aggregate_fns)?;
        Ok(Self {
            zone_len: zone_len.get(),
            table_dtype: aggregate_stats_table_dtype(column_dtype, &aggregate_fns),
            schema: ZoneMapSchema::AggregateFns(aggregate_fns),
        })
    }

    /// Describes a zone map over a column of `column_dtype` whose aggregates the session does
    /// not know.
    ///
    /// The dtype of its table is unknown too. The table is never read, so an empty table stands
    /// in for it.
    pub(super) fn unknown(
        column_dtype: &DType,
        zone_len: usize,
        aggregate_specs: Arc<[pb::AggregateFn]>,
    ) -> Self {
        Self {
            zone_len,
            schema: ZoneMapSchema::Unknown(aggregate_specs),
            table_dtype: aggregate_stats_table_dtype(column_dtype, &[]),
        }
    }

    /// The number of rows in each zone, except possibly the last.
    pub fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The aggregates the zone map stores, or `None` if the session does not know one of them.
    pub fn aggregate_fns(&self) -> Option<&Arc<[AggregateFnRef]>> {
        match &self.schema {
            ZoneMapSchema::AggregateFns(aggregate_fns) => Some(aggregate_fns),
            ZoneMapSchema::LegacyStats(_) | ZoneMapSchema::Unknown(_) => None,
        }
    }

    /// The dtype of the zone map's table: one field of partials for each aggregate.
    pub fn table_dtype(&self) -> &DType {
        &self.table_dtype
    }

    /// Whether a reader can prune with this zone map: the session knows what its table stores,
    /// and its zones have rows. Old files can hold a zero zone length.
    pub fn is_readable(&self) -> bool {
        self.zone_len > 0 && !matches!(self.schema, ZoneMapSchema::Unknown(_))
    }

    /// The aggregates as they are written, which for unknown aggregates is as they were read.
    pub(super) fn aggregate_specs(&self) -> VortexResult<Arc<[pb::AggregateFn]>> {
        match &self.schema {
            ZoneMapSchema::AggregateFns(aggregate_fns) => aggregate_specs_from_fns(aggregate_fns),
            ZoneMapSchema::Unknown(aggregate_specs) => Ok(Arc::clone(aggregate_specs)),
            ZoneMapSchema::LegacyStats(_) => {
                vortex_bail!("legacy stats have no aggregate specs")
            }
        }
    }

    /// Checks that a zone table of `table_row_count` rows covers `row_count` rows of data.
    pub(super) fn validate(&self, row_count: u64, table_row_count: u64) -> VortexResult<()> {
        let zone_len = self.zone_len;
        vortex_ensure_eq!(
            table_row_count,
            row_count.div_ceil(zone_len as u64),
            "a zone map must cover {row_count} rows with {zone_len}-row zones"
        );
        Ok(())
    }
}

impl ZonedLayout {
    /// Creates a zoned layout from a data child and several zone maps, each a spec with the
    /// layout of its table. A reader evaluates the zone maps in this order.
    ///
    /// The zone lengths are independent of each other.
    pub fn try_new_zone_maps(
        data: LayoutRef,
        zone_maps: Vec<(ZoneMapSpec, LayoutRef)>,
    ) -> VortexResult<Self> {
        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        let mut specs = Vec::with_capacity(zone_maps.len());
        let mut children = Vec::with_capacity(1 + zone_maps.len());
        children.push(data);
        for (spec, table) in zone_maps {
            let Some(aggregate_fns) = spec.aggregate_fns() else {
                vortex_bail!("a zone map has an aggregate that the session does not know");
            };
            vortex_ensure_eq!(
                table.dtype(),
                &aggregate_stats_table_dtype(&dtype, aggregate_fns),
                "a zone table does not have the dtype of its aggregates"
            );
            spec.validate(row_count, table.row_count())?;
            specs.push(spec);
            children.push(table);
        }
        Ok(LayoutParts::new(
            Zoned,
            dtype,
            row_count,
            Vec::new(),
            layout_children(children),
            ZonedData::try_new(specs)?,
        )
        .into_typed())
    }

    /// The zone maps of this layout, in evaluation order. Zone map `i` is child `i + 1`.
    pub fn zone_maps(&self) -> &[ZoneMapSpec] {
        ZonedData::zone_maps(self)
    }
}
