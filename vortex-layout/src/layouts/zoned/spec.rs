// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The zone maps of a zoned layout.
//!
//! Each zone map is a table with its own zone length and aggregates, so the mapping from rows to
//! zones belongs to the zone map rather than to the layout.

use std::ops::Range;
use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;

use crate::layouts::zoned::ZoneMapSchema;
use crate::layouts::zoned::ZonedData;
use crate::layouts::zoned::ZonedLayout;
use crate::layouts::zoned::schema::aggregate_stats_table_dtype;

/// One zone map of a zoned layout: its zone length and what its table stores for each zone.
#[derive(Clone, Debug)]
pub struct ZoneMapSpec {
    pub(super) zone_len: usize,
    pub(super) schema: ZoneMapSchema,
    pub(super) table_dtype: DType,
}

impl ZoneMapSpec {
    /// Describes a zone map over a column of `column_dtype` that a reader cannot prune with,
    /// because the session does not know one of its aggregates.
    ///
    /// The dtype of its table is unknown too. The table is never read, so an empty table stands
    /// in for it.
    pub(super) fn unreadable(column_dtype: &DType) -> Self {
        Self {
            zone_len: 0,
            schema: ZoneMapSchema::AggregateFns(Arc::new([])),
            table_dtype: aggregate_stats_table_dtype(column_dtype, &[]),
        }
    }

    /// The number of rows in each zone, except possibly the last.
    pub fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The aggregates the zone map stores, or `None` for a legacy table of fixed statistics.
    pub fn aggregate_fns(&self) -> Option<&Arc<[AggregateFnRef]>> {
        match &self.schema {
            ZoneMapSchema::AggregateFns(aggregate_fns) => Some(aggregate_fns),
            ZoneMapSchema::LegacyStats(_) => None,
        }
    }

    /// The dtype of the zone map's table: one field of partials for each aggregate.
    pub fn table_dtype(&self) -> &DType {
        &self.table_dtype
    }

    /// Whether a reader can prune with this zone map: its zones have rows. A zone map has a zero
    /// zone length in some old files, and when the session does not know one of its aggregates.
    pub fn is_readable(&self) -> bool {
        self.zone_len > 0
    }

    /// The number of zones that cover `row_count` rows.
    ///
    /// The zone map must be [readable](Self::is_readable).
    pub fn zone_count(&self, row_count: u64) -> u64 {
        row_count.div_ceil(self.zone_len as u64)
    }

    /// The zones that hold the rows of `row_range`.
    ///
    /// The zone map must be [readable](Self::is_readable).
    pub fn zone_range(&self, row_range: &Range<u64>) -> Range<u64> {
        let zone_len = self.zone_len as u64;
        (row_range.start / zone_len)..row_range.end.div_ceil(zone_len)
    }

    /// The index of the first row of zone `zone_idx` in a column of `row_count` rows, which is
    /// `row_count` for a zone past the end.
    pub fn first_row_offset(&self, zone_idx: u64, row_count: u64) -> u64 {
        zone_idx
            .saturating_mul(self.zone_len as u64)
            .min(row_count)
    }
}

impl ZonedLayout {
    /// The zone maps of this layout. Zone map `i` is child `i + 1`.
    pub fn zone_maps(&self) -> &[ZoneMapSpec] {
        ZonedData::zone_maps(self)
    }
}
