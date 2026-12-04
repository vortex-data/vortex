// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The zone maps of a zoned layout.
//!
//! Each zone map is a table with its own zone length and aggregates, so the mapping from rows to
//! zones belongs to the zone map rather than to the layout.

use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::proto::expr as pb;
use vortex_array::stats::Stat;

use crate::layouts::zoned::ZoneMapSchema;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::schema::legacy_stats_table_dtype;

/// One zone map of a zoned layout: its zone length and what its table stores for each zone.
///
/// A spec describes the zone map as the file stores it, whether or not this session can prune
/// with it: see [`Self::is_readable`].
#[derive(Clone, Debug)]
pub struct ZoneMapSpec {
    zone_len: usize,
    schema: ZoneMapSchema,
    /// `None` for a [`ZoneMapSchema::Unresolved`] schema: the dtype follows from the aggregates.
    table_dtype: Option<DType>,
}

impl ZoneMapSpec {
    /// Describes a zone map over a column of `column_dtype` whose table stores the partials of
    /// `aggregate_fns`.
    pub(super) fn aggregates(
        column_dtype: &DType,
        zone_len: usize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> Self {
        Self {
            zone_len,
            table_dtype: Some(aggregate_stats_table_dtype(column_dtype, &aggregate_fns)),
            schema: ZoneMapSchema::AggregateFns(aggregate_fns),
        }
    }

    /// Describes a legacy zone map over a column of `column_dtype` whose table stores `stats`.
    pub(super) fn legacy(column_dtype: &DType, zone_len: usize, stats: Arc<[Stat]>) -> Self {
        Self {
            zone_len,
            table_dtype: Some(legacy_stats_table_dtype(column_dtype, &stats)),
            schema: ZoneMapSchema::LegacyStats(stats),
        }
    }

    /// Describes a zone map that stores `aggregate_specs`, of which the session does not know at
    /// least one.
    ///
    /// A reader cannot prune with it, but it keeps its zone length and its aggregates as the file
    /// stores them, so writing the layout again loses nothing.
    pub(super) fn unresolved(zone_len: usize, aggregate_specs: Arc<[pb::AggregateFn]>) -> Self {
        Self {
            zone_len,
            table_dtype: None,
            schema: ZoneMapSchema::Unresolved(aggregate_specs),
        }
    }

    /// The number of rows in each zone, except possibly the last. It is zero in some old files,
    /// whose zone maps no reader can prune with.
    pub fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The aggregates whose partials the zone map stores for each zone, or `None` when the
    /// session does not know one of them.
    ///
    /// For a legacy table of fixed statistics, these are the aggregates of its statistics.
    pub fn aggregate_fns(&self) -> Option<Arc<[AggregateFnRef]>> {
        match &self.schema {
            ZoneMapSchema::LegacyStats(stats) => {
                Some(stats.iter().filter_map(Stat::aggregate_fn).collect())
            }
            ZoneMapSchema::AggregateFns(aggregate_fns) => Some(Arc::clone(aggregate_fns)),
            ZoneMapSchema::Unresolved(_) => None,
        }
    }

    /// The dtype of the zone map's table, or `None` when the session does not know one of the
    /// aggregates: the dtype of the table follows from them.
    pub fn table_dtype(&self) -> Option<&DType> {
        self.table_dtype.as_ref()
    }

    /// Whether a reader can prune with this zone map: its zones have rows, and the session knows
    /// its aggregates.
    pub fn is_readable(&self) -> bool {
        self.nonzero_zone_len().is_some() && !matches!(self.schema, ZoneMapSchema::Unresolved(_))
    }

    /// The zone length for a reader to divide by, or `None` when the zones have no rows.
    pub(crate) fn nonzero_zone_len(&self) -> Option<NonZeroU64> {
        NonZeroU64::new(self.zone_len as u64)
    }

    /// What the table stores for each zone.
    pub(super) fn schema(&self) -> &ZoneMapSchema {
        &self.schema
    }

    /// The dtype of the layout child that holds the table.
    ///
    /// A layout needs a dtype for each of its children. The dtype of a table of unknown
    /// aggregates is unknown, and the table is never read, so an empty table stands in for it.
    pub(super) fn child_dtype(&self) -> DType {
        self.table_dtype
            .clone()
            .unwrap_or_else(|| DType::Struct(StructFields::empty(), Nullability::NonNullable))
    }

    /// Display names of the aggregates that the zone map stores.
    pub(super) fn aggregate_names(&self) -> Vec<String> {
        match &self.schema {
            ZoneMapSchema::LegacyStats(stats) => stats
                .iter()
                .filter_map(Stat::aggregate_fn)
                .map(|aggregate_fn| aggregate_fn.to_string())
                .collect(),
            ZoneMapSchema::AggregateFns(aggregate_fns) => {
                aggregate_fns.iter().map(ToString::to_string).collect()
            }
            ZoneMapSchema::Unresolved(aggregate_specs) => {
                aggregate_specs.iter().map(|spec| spec.id.clone()).collect()
            }
        }
    }
}

impl fmt::Display for ZoneMapSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "zone_len: {}, aggregates: [{}]",
            self.zone_len,
            self.aggregate_names().join(", ")
        )
    }
}
