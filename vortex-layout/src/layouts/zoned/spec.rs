// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The description of a zone map: what a reader prunes with.

use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_expr::BoundExpression;
use vortex_expr::stats::bind::binds_any_stat;

use crate::layouts::zoned::schema::aggregate_stats_table_dtype;
use crate::layouts::zoned::zone_map::ZoneMapStatsBinder;

/// One zone map of a layout: its zone length and the aggregates its table stores for each zone.
#[derive(Clone, Debug)]
pub struct ZoneMapSpec {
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

    /// The number of rows in each zone, except possibly the last.
    pub fn zone_len(&self) -> usize {
        self.zone_len
    }

    /// The aggregates the table stores, in field order.
    pub fn aggregate_fns(&self) -> &Arc<[AggregateFnRef]> {
        &self.aggregate_fns
    }

    /// The dtype of the table: one field of states for each aggregate.
    pub(super) fn table_dtype(&self) -> &DType {
        &self.table_dtype
    }

    /// Whether a reader or a plan can prune with this zone map: its zones have rows and its
    /// table has fields.
    ///
    /// A zone map has a zero zone length in some old files. Its table has no fields when it
    /// stores no aggregates, or none that has a state for the column.
    pub(super) fn is_readable(&self) -> bool {
        self.zone_len > 0
            && self
                .table_dtype
                .as_struct_fields_opt()
                .is_some_and(|fields| fields.nfields() > 0)
    }

    /// Whether the table stores a statistic that `predicate` reads, where `predicate` is a
    /// pruning predicate over a column of `column_dtype`.
    ///
    /// A zone map that stores none proves nothing about `predicate`, so its table need not be
    /// read. Only the schema of the table decides this.
    pub(super) fn stores_stat_of(
        &self,
        column_dtype: &DType,
        predicate: &BoundExpression,
    ) -> VortexResult<bool> {
        let binder = ZoneMapStatsBinder {
            column_dtype,
            table_dtype: &self.table_dtype,
            aggregate_fns: &self.aggregate_fns,
        };
        binds_any_stat(predicate, &binder)
    }
}
