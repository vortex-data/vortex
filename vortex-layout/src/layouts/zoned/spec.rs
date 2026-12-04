// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The description of a zone map: what a reader prunes with.

use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;

use crate::layouts::zoned::schema::aggregate_stats_table_dtype;

/// One zone map of a layout: its zone length and the aggregates its table stores for each zone.
#[derive(Clone, Debug)]
pub(super) struct ZoneMapSpec {
    zone_len: usize,
    aggregate_fns: Arc<[AggregateFnRef]>,
    table_dtype: DType,
}

impl ZoneMapSpec {
    /// Describes a zone map over a column of `column_dtype`, whose table stores `aggregate_fns`
    /// in field order for each zone of `zone_len` rows.
    pub(super) fn new(
        column_dtype: &DType,
        zone_len: usize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> Self {
        Self {
            zone_len,
            table_dtype: aggregate_stats_table_dtype(column_dtype, &aggregate_fns),
            aggregate_fns,
        }
    }

    /// Describes a zone map over a column of `column_dtype` that a reader cannot prune with,
    /// because the session does not know one of its aggregates.
    ///
    /// The dtype of its table is unknown too. The table is never read, so an empty table stands
    /// in for it.
    pub(super) fn unreadable(column_dtype: &DType) -> Self {
        Self::new(column_dtype, 0, Arc::new([]))
    }

    /// The number of rows in each zone, except possibly the last.
    pub(super) fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The aggregates the table stores, in field order.
    pub(super) fn aggregate_fns(&self) -> &Arc<[AggregateFnRef]> {
        &self.aggregate_fns
    }

    /// The dtype of the table: one field of states for each aggregate.
    pub(super) fn table_dtype(&self) -> &DType {
        &self.table_dtype
    }

    /// Whether a reader can prune with this zone map: its zones have rows and its table has
    /// aggregates. A zone map has a zero zone length in some old files, and when it is
    /// [unreadable](Self::unreadable).
    pub(super) fn is_readable(&self) -> bool {
        self.zone_len > 0 && !self.aggregate_fns.is_empty()
    }
}
