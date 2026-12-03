//! Evaluation of per-zone statistics during scans.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cell::RefCell;
use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnSatisfaction;
use vortex_array::aggregate_fn::fns::all_nan::AllNan;
use vortex_array::aggregate_fn::fns::all_non_nan::AllNonNan;
use vortex_array::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex_array::aggregate_fn::fns::all_null::AllNull;
use vortex_array::aggregate_fn::fns::bounded_max::BOUNDED_MAX_BOUND;
use vortex_array::aggregate_fn::fns::bounded_max::BoundedMax;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::stats::Stat;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_expr::ArrayExprExt;
use vortex_expr::Expression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::eq;
use vortex_expr::get_item;
use vortex_expr::lambda::row_count::RowCount;
use vortex_expr::lit;
use vortex_expr::root;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_mask::Mask;
use vortex_session::VortexSession;

/// A zone map containing statistics for a column.
/// Each row of the zone map corresponds to a chunk of the column.
///
/// Note that it's possible for the zone map to have no statistics.
#[derive(Clone)]
pub struct ZoneMap {
    // The dtype of the data column this zone map describes.
    column_dtype: DType,
    // The struct array backing the zone map
    array: StructArray,
    // Aggregate functions stored in the zone map, ordered by their stats-table fields.
    aggregate_fns: Arc<[AggregateFnRef]>,
    // Resolved stats-table column name for each entry of `aggregate_fns`, if present.
    aggregate_field_names: Arc<[Option<FieldName>]>,
    // Stats table with the per-zone row-count column appended.
    scope: StructArray,
    // Name of the row-count column in `scope`.
    row_count_field: FieldName,
}

impl ZoneMap {
    /// Create [`ZoneMap`] of given column_dtype from given array. Validates that the array matches expected
    /// structure for given list of stats.
    pub fn try_new(
        column_dtype: DType,
        array: StructArray,
        aggregate_fns: Arc<[AggregateFnRef]>,
        zone_len: u64,
        row_count: u64,
    ) -> VortexResult<Self> {
        let expected_dtype = aggregate_stats_table_dtype(&column_dtype, &aggregate_fns);
        if &expected_dtype != array.dtype() {
            vortex_bail!("Array dtype does not match expected zone map dtype: {expected_dtype}");
        }

        // SAFETY: We checked that the array matches the expected stats-table schema.
        unsafe { Self::new_unchecked(column_dtype, array, aggregate_fns, zone_len, row_count) }
    }

    /// Constructs a zone map with an already validated statistics table.
    ///
    /// # Safety
    /// The table fields must hold valid statistics for `column_dtype` and `aggregate_fns`.
    unsafe fn new_unchecked(
        column_dtype: DType,
        array: StructArray,
        aggregate_fns: Arc<[AggregateFnRef]>,
        zone_len: u64,
        row_count: u64,
    ) -> VortexResult<Self> {
        let (scope, row_count_field) = pruning_scope(&array, zone_len, row_count)?;
        let aggregate_field_names = aggregate_fns
            .iter()
            .map(|aggregate_fn| {
                let field_name = FieldName::from(aggregate_fn.to_string());
                array
                    .unmasked_field_by_name_opt(&field_name)
                    .is_some()
                    .then_some(field_name)
            })
            .collect();

        Ok(Self {
            column_dtype,
            array,
            aggregate_fns,
            aggregate_field_names,
            scope,
            row_count_field,
        })
    }

    /// Apply a pruning predicate to this zone map.
    ///
    /// `predicate` should be a stats rewrite expression such as the result of
    /// [`BoundExpressionPruneExt::falsify`]. The returned mask has one value per zone, where
    /// `true` means the zone cannot contain matching rows and can be skipped.
    ///
    /// Row-count placeholders are resolved during lowering against a per-zone column that
    /// [`pruning_scope`] materializes, so the lowered predicate is directly evaluable.
    ///
    /// [`BoundExpressionPruneExt::falsify`]: vortex_expr::stats::rewrite::BoundExpressionPruneExt::falsify
    pub fn prune(
        &self,
        predicate: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Mask> {
        let predicate = self.lower_stats(predicate.clone())?;
        self.prune_lowered(&predicate, session)
    }

    /// Apply a predicate that [`Self::lower_stats`] already lowered to this zone map's
    /// pruning scope.
    ///
    /// Lowering depends only on the column and scope dtypes, so callers that evaluate
    /// the same predicate many times lower it once and call this function for each evaluation.
    pub fn prune_lowered(
        &self,
        predicate: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Mask> {
        if let Some(scalar) = predicate.as_opt::<Literal>() {
            let len = self.scope.len();
            return Ok(match scalar.as_bool().value() {
                Some(true) => Mask::new_true(len),
                Some(false) | None => Mask::new_false(len),
            });
        }

        let mut ctx = session.create_execution_ctx();
        let applied = self.scope.clone().into_array().apply_bound(predicate)?;
        null_as_false_mask(applied, &mut ctx)
    }

    /// Rewrite the stats references in `predicate` into expressions over the pruning scope.
    pub fn lower_stats(&self, predicate: BoundExpression) -> VortexResult<BoundExpression> {
        let binder = ZoneMapStatsBinder {
            zone_map: self,
            scope_dtype: self.scope.dtype(),
            bound: RefCell::default(),
        };
        bind_stats(predicate, &binder)
    }
}

/// Append a per-zone row-count column to the stats table under a collision-free field name.
fn pruning_scope(
    array: &StructArray,
    zone_len: u64,
    row_count: u64,
) -> VortexResult<(StructArray, FieldName)> {
    let row_counts = row_count_array(zone_len, row_count, array.len())?;
    let row_count_field = row_count_field_name(array.struct_fields());
    let scope = array
        .with_column(row_count_field.clone(), row_counts)
        .vortex_expect("row-count column matches the stats table length");

    Ok((scope, row_count_field))
}

/// Pick a column name unused by `stats_fields` (`StructFields` resolves duplicates to the first).
fn row_count_field_name(stats_fields: &StructFields) -> FieldName {
    if stats_fields.find(ROW_COUNT_FIELD).is_none() {
        return FieldName::from(ROW_COUNT_FIELD);
    }

    let mut name = String::from(ROW_COUNT_FIELD);
    while stats_fields.find(&name).is_some() {
        name.push('_');
    }
    FieldName::from(name)
}

const ROW_COUNT_FIELD: &str = "row_count";

/// This is equivalent to `fill_null(false)?.execute::<Mask>(ctx)`.
/// However, in the case of very frequend and very short operations the cost of
/// filling nulls and then canonicalizing is greater than canonicalizing and
/// then intersecting the bitbuffer.
fn null_as_false_mask(array: ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Mask> {
    if !array.dtype().is_nullable() {
        return array.execute::<Mask>(ctx);
    }
    let len = array.len();
    Ok(match array.execute::<Columnar>(ctx)? {
        Columnar::Constant(c) => Mask::new(len, c.scalar().as_bool().value().unwrap_or(false)),
        Columnar::Canonical(c) => {
            let bool = c.into_array().execute::<BoolArray>(ctx)?;
            match bool.as_ref().validity()? {
                Validity::NonNullable | Validity::AllValid => {
                    Mask::from_buffer(bool.into_bit_buffer())
                }
                Validity::AllInvalid => Mask::new_false(len),
                Validity::Array(v) => {
                    let validity_bits = v.execute::<BoolArray>(ctx)?.into_bit_buffer();
                    Mask::from_buffer(bool.into_bit_buffer() & &validity_bits)
                }
            }
        }
    })
}

struct ZoneMapStatsBinder<'a> {
    zone_map: &'a ZoneMap,
    scope_dtype: &'a DType,
    // Per-pass cache of lowered aggregates to avoid re-binding repeated stats.
    bound: RefCell<Vec<(AggregateFnRef, Option<BoundExpression>)>>,
}

impl StatBinder for ZoneMapStatsBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        _stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        if !input.is_root() {
            return Ok(None);
        }
        vortex_ensure_eq!(
            input.dtype(),
            &self.zone_map.column_dtype,
            "Stats predicate root dtype does not match zone-map column dtype"
        );

        if let Some((_, cached)) = self
            .bound
            .borrow()
            .iter()
            .find(|(cached_fn, _)| cached_fn == aggregate_fn)
        {
            return Ok(cached.clone());
        }

        let bound = self.bind_aggregate_uncached(aggregate_fn)?;
        self.bound
            .borrow_mut()
            .push((aggregate_fn.clone(), bound.clone()));
        Ok(bound)
    }

    fn bind_row_count(&self) -> VortexResult<Option<BoundExpression>> {
        get_item(self.zone_map.row_count_field.clone(), root())
            .bind(self.scope_dtype)
            .map(Some)
    }
}

impl ZoneMapStatsBinder<'_> {
    fn bind_aggregate_uncached(
        &self,
        aggregate_fn: &AggregateFnRef,
    ) -> VortexResult<Option<BoundExpression>> {
        if let Some(stat_expr) = self.zone_map.aggregate_field_expr(aggregate_fn) {
            return Ok(Some(self.bind_target(stat_expr)?));
        }

        if aggregate_fn.is::<AllNull>() {
            return self
                .zone_map
                .stat_field_expr(Stat::NullCount)
                .map(|null_count| self.bind_target(eq(null_count, row_count_expr())))
                .transpose();
        }

        if aggregate_fn.is::<AllNonNull>() {
            return self
                .zone_map
                .stat_field_expr(Stat::NullCount)
                .map(|null_count| self.bind_target(eq(null_count, lit(0u64))))
                .transpose();
        }

        if aggregate_fn.is::<AllNan>() {
            return self
                .zone_map
                .stat_field_expr(Stat::NaNCount)
                .map(|nan_count| self.bind_target(eq(nan_count, row_count_expr())))
                .transpose();
        }

        if aggregate_fn.is::<AllNonNan>() {
            return self
                .zone_map
                .stat_field_expr(Stat::NaNCount)
                .map(|nan_count| self.bind_target(eq(nan_count, lit(0u64))))
                .transpose();
        }

        if let Some(stat) = Stat::from_aggregate_fn(aggregate_fn) {
            return self
                .zone_map
                .stat_field_expr(stat)
                .map(|expr| self.bind_target(expr))
                .transpose();
        }

        Ok(None)
    }

    fn bind_target(&self, expr: Expression) -> VortexResult<BoundExpression> {
        expr.bind(self.scope_dtype)
    }
}

impl ZoneMap {
    fn aggregate_field_expr(&self, requested: &AggregateFnRef) -> Option<Expression> {
        // Fast path: match a stored aggregate directly without formatting its display name.
        if let Some(field_name) = self.stored_field_name(requested) {
            return Some(aggregate_result_expr(
                requested,
                get_item(field_name.clone(), root()),
            ));
        }

        let field_name = requested.to_string();
        if self.array.unmasked_field_by_name_opt(&field_name).is_some() {
            return Some(aggregate_result_expr(
                requested,
                get_item(field_name, root()),
            ));
        }

        let mut approximate = None;
        for (stored, field_name) in self.stored_fields() {
            match stored.can_satisfy(requested) {
                AggregateFnSatisfaction::Exact => {
                    return Some(aggregate_result_expr(
                        stored,
                        get_item(field_name.clone(), root()),
                    ));
                }
                AggregateFnSatisfaction::Approximate => {
                    approximate = Some(aggregate_result_expr(
                        stored,
                        get_item(field_name.clone(), root()),
                    ));
                }
                AggregateFnSatisfaction::No => {}
            }
        }

        approximate
    }

    fn stored_field_name(&self, requested: &AggregateFnRef) -> Option<&FieldName> {
        self.stored_fields()
            .find(|(stored, _)| *stored == requested)
            .map(|(_, field_name)| field_name)
    }

    fn stored_fields(&self) -> impl Iterator<Item = (&AggregateFnRef, &FieldName)> {
        self.aggregate_fns
            .iter()
            .zip(self.aggregate_field_names.iter())
            .filter_map(|(stored, field_name)| Some((stored, field_name.as_ref()?)))
    }

    fn stat_field_expr(&self, stat: Stat) -> Option<Expression> {
        stat.aggregate_fn()
            .and_then(|aggregate_fn| self.aggregate_field_expr(&aggregate_fn))
    }
}

fn aggregate_result_expr(stored: &AggregateFnRef, state_expr: Expression) -> Expression {
    if stored.is::<BoundedMax>() {
        get_item(BOUNDED_MAX_BOUND, state_expr)
    } else {
        state_expr
    }
}

fn row_count_expr() -> Expression {
    RowCount.new_expr(EmptyOptions, [])
}

/// Build per-zone row counts for a zone map.
///
/// `zone_len` is the nominal zone size; only the final zone may be shorter. The
/// result is a [`ConstantArray`] for uniform zone sizes, otherwise a two-run
/// run-end encoded array whose trailing run carries the final zone length.
///
/// All three arguments come from the file — `zone_len` from the zoned layout's metadata,
/// `row_count` from the layout node, `num_zones` from the zone map's own length — and nothing ties
/// them together, so a file may declare more zone coverage than the layout has rows.
fn row_count_array(zone_len: u64, row_count: u64, num_zones: usize) -> VortexResult<ArrayRef> {
    if num_zones == 0 {
        return Ok(ConstantArray::new(0u64, 0).into_array());
    }

    let leading_rows = zone_len.saturating_mul((num_zones as u64) - 1);
    let Some(last_zone_len) = row_count.checked_sub(leading_rows) else {
        vortex_bail!(
            "Zone map declares {num_zones} zones of {zone_len} rows, which is more than the \
             {row_count} rows of the layout"
        );
    };
    if num_zones == 1 || last_zone_len == zone_len {
        return Ok(ConstantArray::new(last_zone_len, num_zones).into_array());
    }

    let ends = unsafe {
        PrimitiveArray::new_unchecked(
            buffer![num_zones as u64 - 1, num_zones as u64],
            Validity::NonNullable,
        )
    }
    .into_array();
    let values = unsafe {
        PrimitiveArray::new_unchecked(buffer![zone_len, last_zone_len], Validity::NonNullable)
    }
    .into_array();

    // SAFETY: `ends` are strictly increasing, terminate at `num_zones`, and align one-to-one
    // with the non-null run values.
    Ok(unsafe { RunEnd::new_unchecked(ends, values, 0, num_zones) }.into_array())
}

/// Return the auxiliary stats-table schema for a zoned layout.
fn aggregate_stats_table_dtype(column_dtype: &DType, aggregate_fns: &[AggregateFnRef]) -> DType {
    DType::Struct(
        StructFields::from_iter(aggregate_fns.iter().filter_map(|aggregate_fn| {
            aggregate_state_dtype(column_dtype, aggregate_fn)
                .map(|dtype| (aggregate_fn.to_string(), dtype.as_nullable()))
        })),
        Nullability::NonNullable,
    )
}

/// Returns an aggregate state dtype, resolving extension storage types when needed.
fn aggregate_state_dtype(column_dtype: &DType, aggregate_fn: &AggregateFnRef) -> Option<DType> {
    aggregate_fn.state_dtype(column_dtype).or_else(|| {
        if let DType::Extension(ext) = column_dtype {
            aggregate_fn.state_dtype(ext.storage_dtype())
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests;
