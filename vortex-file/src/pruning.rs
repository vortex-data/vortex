// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::NullArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::bound::lit;
use vortex_expr::lambda::row_count::substitute_row_count;
use vortex_expr::stats::bind::StatBinder;
use vortex_expr::stats::bind::bind_stats;
use vortex_expr::stats::rewrite::BoundExpressionPruneExt;
use vortex_functions::variant_get::VariantGet;
use vortex_functions::variant_get::VariantPathElement;
use vortex_layout::LayoutRef;
use vortex_layout::layouts::variant::resolve_variant_field_stats;
use vortex_session::VortexSession;

use crate::FileStatistics;

pub(crate) fn is_falsified_by_file_stats(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: Option<&FileStatistics>,
    layout: Option<&LayoutRef>,
    session: &VortexSession,
) -> VortexResult<bool> {
    if file_stats.is_none() && layout.is_none() {
        return Ok(false);
    }
    let Some(pruning_expr) = expr.falsify(session)? else {
        return Ok(false);
    };

    evaluate_file_stats_proof(pruning_expr, row_count, file_stats, layout, session)
}

pub(crate) fn is_satisfied_by_file_stats(
    expr: &BoundExpression,
    row_count: u64,
    file_stats: Option<&FileStatistics>,
    layout: Option<&LayoutRef>,
    session: &VortexSession,
) -> VortexResult<bool> {
    if file_stats.is_none() && layout.is_none() {
        return Ok(false);
    }
    let Some(proof) = expr.satisfy(session)? else {
        return Ok(false);
    };
    evaluate_file_stats_proof(proof, row_count, file_stats, layout, session)
}

fn evaluate_file_stats_proof(
    pruning_expr: BoundExpression,
    row_count: u64,
    file_stats: Option<&FileStatistics>,
    layout: Option<&LayoutRef>,
    session: &VortexSession,
) -> VortexResult<bool> {
    let binder = FileStatsBinder { file_stats, layout };
    let pruning_expr = bind_stats(pruning_expr, &binder)?;

    if let Some(result) = pruning_expr.as_opt::<Literal>() {
        return Ok(result.as_bool().value() == Some(true));
    }

    let pruning = NullArray::new(1).into_array().apply_bound(&pruning_expr)?;
    let row_count_replacement = ConstantArray::new(row_count, pruning.len()).into_array();
    let pruning = substitute_row_count(pruning, &row_count_replacement)?;

    let mut ctx = session.create_execution_ctx();
    let result = pruning
        .execute::<Canonical>(&mut ctx)?
        .into_bool()
        .into_array()
        .execute_scalar(0, &mut ctx)?;

    Ok(result.as_bool().value() == Some(true))
}

struct FileStatsBinder<'a> {
    file_stats: Option<&'a FileStatistics>,
    layout: Option<&'a LayoutRef>,
}

impl StatBinder for FileStatsBinder<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        let Some((field_path, via_variant_get)) = direct_field_path(input) else {
            return Ok(None);
        };
        Ok(self.aggregate_ref(
            &field_path,
            via_variant_get.then(|| input.dtype()),
            aggregate_fn,
            stat_dtype,
        ))
    }
}

impl FileStatsBinder<'_> {
    /// Binds `aggregate_fn` to the value of the file aggregate that best satisfies it. Pruning
    /// only needs a bound, so an approximate value (e.g. a byte-bounded max for `max`) works too.
    fn aggregate_ref(
        &self,
        field_path: &FieldPath,
        variant_output_dtype: Option<&DType>,
        aggregate_fn: &AggregateFnRef,
        stat_dtype: &DType,
    ) -> Option<BoundExpression> {
        let value = if let Some(expected_dtype) = variant_output_dtype {
            let layout = self.layout?;
            let (aggregates, field_dtype) =
                resolve_variant_field_stats(layout, field_path).ok()??;
            // VariantGet returns NULL rather than casting on a type mismatch, so only bind
            // shredded Variant stats when the extracted dtype matches the shredded field's base dtype.
            if expected_dtype.with_nullability(Nullability::Nullable)
                != field_dtype.with_nullability(Nullability::Nullable)
            {
                return None;
            }
            aggregates.get(aggregate_fn).into_inner()?
        } else {
            let (aggregates, _) = self.file_stats?.get_by_path(field_path)?;
            aggregates.get(aggregate_fn).into_inner()?
        };
        let value = if value.dtype() == stat_dtype {
            value
        } else {
            value.cast(stat_dtype).ok()?
        };
        Some(lit(value))
    }
}

fn direct_field_path(expr: &BoundExpression) -> Option<(FieldPath, bool)> {
    if expr.is_root() {
        return Some((FieldPath::root(), false));
    }

    if expr.is::<Cast>() {
        return direct_field_path(expr.child(0));
    }

    if let Some(vg) = expr.as_opt::<VariantGet>() {
        let (mut path, _) = direct_field_path(expr.child(0))?;
        for elem in vg.path().elements() {
            match elem {
                VariantPathElement::Field(name) => path = path.push(name.clone()),
                VariantPathElement::Index(_) => return None,
            }
        }
        return Some((path, true));
    }

    let field_name = expr.as_opt::<GetItem>()?;
    direct_field_path(expr.child(0)).map(|(path, via_vg)| (path.push(field_name.clone()), via_vg))
}
