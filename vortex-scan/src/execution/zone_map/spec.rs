// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The description of a zone map: what a scan prunes with.

use std::cell::RefCell;
use std::iter::once;
use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_expr::stats::bind::binds_any_stat;
use vortex_expr::stats::bind::try_bind_stats;

use super::ZoneMapStatsBinder;
use super::aggregate_stats_table_dtype;
use super::row_count_field_name;

/// One zone map of a column: its zone length and the aggregates its table stores for each zone.
#[derive(Clone, Debug)]
pub struct ZoneMapSpec {
    zone_len: usize,
    aggregate_fns: Arc<[AggregateFnRef]>,
    table_dtype: DType,
    scope_dtype: DType,
    row_count_field: FieldName,
}

impl ZoneMapSpec {
    /// Describes a zone map over a column of `column_dtype`, whose table stores `aggregate_fns`
    /// in field order for each zone of `zone_len` rows.
    pub fn new(
        column_dtype: &DType,
        zone_len: usize,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> Self {
        let table_dtype = aggregate_stats_table_dtype(column_dtype, &aggregate_fns);
        // Match the scope that ZoneMap builds when it reads the table.
        let fields = table_dtype.as_struct_fields();
        let row_count_field = row_count_field_name(fields);
        let names = fields
            .names()
            .iter()
            .cloned()
            .chain(once(row_count_field.clone()));
        let types = fields.fields().chain(once(PType::U64.into()));
        let scope_dtype = DType::Struct(
            StructFields::new(names.collect(), types.collect()),
            table_dtype.nullability(),
        );
        Self {
            zone_len,
            aggregate_fns,
            table_dtype,
            scope_dtype,
            row_count_field,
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
    pub fn table_dtype(&self) -> &DType {
        &self.table_dtype
    }

    /// Whether a reader or a plan can prune with this zone map: its zones have rows and its
    /// table has fields.
    ///
    /// A zone map has a zero zone length in some old files. Its table has no fields when it
    /// stores no aggregates, or none that has a state for the column.
    pub fn is_readable(&self) -> bool {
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
    pub fn stores_stat_of(
        &self,
        column_dtype: &DType,
        predicate: &BoundExpression,
    ) -> VortexResult<bool> {
        binds_any_stat(predicate, &self.binder(column_dtype))
    }

    /// Binds the statistics that `predicate` reads to the fields of the table, where `predicate`
    /// is a pruning predicate over a column of `column_dtype`. A statistic the table does not
    /// store is bound as missing.
    ///
    /// Returns `None` if the table stores none of them, as [`Self::stores_stat_of`] tells without
    /// binding. Otherwise the result is evaluated with
    /// [`ZoneMap::prune_lowered`](super::ZoneMap::prune_lowered).
    pub fn try_lower_stats(
        &self,
        column_dtype: &DType,
        predicate: BoundExpression,
    ) -> VortexResult<Option<BoundExpression>> {
        try_bind_stats(predicate, &self.binder(column_dtype))
    }

    fn binder<'a>(&'a self, column_dtype: &'a DType) -> ZoneMapStatsBinder<'a> {
        ZoneMapStatsBinder {
            column_dtype,
            table_dtype: &self.table_dtype,
            scope_dtype: &self.scope_dtype,
            row_count_field: &self.row_count_field,
            bound: RefCell::default(),
            aggregate_fns: &self.aggregate_fns,
        }
    }
}
