// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The schema of a legacy `vortex.stats` zone table and its conversion to the aggregate schema of
//! `vortex.zoned`.

use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::stats::Stat;
use vortex_expr::Expression;
use vortex_expr::cast;
use vortex_expr::get_item;
use vortex_expr::pack;
use vortex_expr::root;

use crate::layouts::zoned::schema::aggregate_state_dtype;

pub const MAX_IS_TRUNCATED: &str = "max_is_truncated";
pub const MIN_IS_TRUNCATED: &str = "min_is_truncated";

/// Returns the dtype of a legacy zone table holding `present_stats` of a `column_dtype` column.
///
/// The table holds one column for each stat, in [`Stat`] order. A `max` or `min` column has a
/// `max_is_truncated` or `min_is_truncated` column after it.
pub(crate) fn legacy_stats_table_dtype(column_dtype: &DType, present_stats: &[Stat]) -> DType {
    assert!(present_stats.is_sorted(), "Stats must be sorted");
    DType::Struct(
        StructFields::from_iter(
            present_stats
                .iter()
                .filter_map(|stat| {
                    stat.dtype(column_dtype)
                        .or_else(|| {
                            // Backward compat: older files may have stored stats (e.g. Sum)
                            // for extension types by resolving through the storage dtype.
                            if let DType::Extension(ext) = column_dtype {
                                stat.dtype(ext.storage_dtype())
                            } else {
                                None
                            }
                        })
                        .map(|dtype| (stat, dtype.as_nullable()))
                })
                .flat_map(|(stat, dtype)| match stat {
                    Stat::Max => vec![
                        (stat.name(), dtype),
                        (MAX_IS_TRUNCATED, DType::Bool(Nullability::NonNullable)),
                    ],
                    Stat::Min => vec![
                        (stat.name(), dtype),
                        (MIN_IS_TRUNCATED, DType::Bool(Nullability::NonNullable)),
                    ],
                    _ => vec![(stat.name(), dtype)],
                }),
        ),
        Nullability::NonNullable,
    )
}

/// Converts a legacy stats table of `table_dtype`, holding `stats` of a `column_dtype` column, to
/// the aggregate stats-table schema.
///
/// Returns the aggregate functions the converted table holds, in field order, and the expression
/// over the legacy table producing it. A stat with no aggregate function, absent from the table,
/// or stored with a dtype other than its aggregate's state, is left out: pruning only loses it.
/// Truncation flags are dropped, as the legacy reader ignores them: a truncated max or min still
/// bounds its zone.
pub(crate) fn legacy_stats_to_aggregates(
    column_dtype: &DType,
    table_dtype: &DType,
    stats: &[Stat],
) -> (Arc<[AggregateFnRef]>, Expression) {
    let fields = table_dtype.as_struct_fields_opt();
    let mut aggregate_fns = Vec::with_capacity(stats.len());
    let mut elements = Vec::with_capacity(stats.len());
    for stat in stats {
        let Some(aggregate_fn) = stat.aggregate_fn() else {
            continue;
        };
        let Some(stored) = fields.and_then(|fields| fields.field(stat.name())) else {
            continue;
        };
        let Some(state) = aggregate_state_dtype(column_dtype, &aggregate_fn) else {
            continue;
        };
        let state = state.as_nullable();
        if !stored.eq_ignore_nullability(&state) {
            continue;
        }
        let value = get_item(stat.name(), root());
        let value = if stored == state {
            value
        } else {
            cast(value, state)
        };
        elements.push((aggregate_fn.to_string(), value));
        aggregate_fns.push(aggregate_fn);
    }
    (
        aggregate_fns.into(),
        pack(elements, Nullability::NonNullable),
    )
}

#[cfg(test)]
mod tests {
    use vortex_array::dtype::PType;
    use vortex_temporal::datetime::Date;
    use vortex_temporal::datetime::TimeUnit;

    use super::*;

    #[test]
    fn stats_table_dtype_adds_truncation_flags() {
        let dtype = legacy_stats_table_dtype(
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            &[Stat::Max, Stat::Min, Stat::Sum],
        );

        assert_eq!(
            dtype.as_struct_fields().names().as_ref(),
            &[
                Stat::Max.name(),
                MAX_IS_TRUNCATED,
                Stat::Min.name(),
                MIN_IS_TRUNCATED,
                Stat::Sum.name(),
            ]
        );
    }

    #[test]
    fn stats_table_dtype_uses_storage_dtype_for_extensions() {
        let dtype = DType::Extension(Date::new(TimeUnit::Days, Nullability::NonNullable).erased());
        let stats_dtype = legacy_stats_table_dtype(&dtype, &[Stat::Max, Stat::Min]);

        assert_eq!(
            stats_dtype.as_struct_fields().names().as_ref(),
            &[
                Stat::Max.name(),
                MAX_IS_TRUNCATED,
                Stat::Min.name(),
                MIN_IS_TRUNCATED,
            ]
        );
    }
}
