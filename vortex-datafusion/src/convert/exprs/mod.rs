// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts DataFusion physical expressions for native Vortex evaluation.
//!
//! Unsupported expressions stay in DataFusion. Comparison and membership literals retain their own
//! extension metadata, or inherit missing metadata from the operand they are compared with. This
//! supplies the logical dtype that Vortex requires without adding implicit casts.

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use datafusion_common::Result as DFResult;
use datafusion_common::exec_datafusion_err;
use datafusion_common::tree_node::Transformed as DFTransformed;
use datafusion_common::tree_node::TreeNode;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_plan::expressions as df_expr;
use itertools::Itertools;
use vortex::VortexSessionDefault;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::expr::Expression;
use vortex::expr::get_item;
use vortex::expr::pack;
use vortex::expr::root;
use vortex::layout::layouts::row_idx;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;

use self::convertible::ConversionRule;
use self::convertible::ConvertibleCtx;
use self::convertible::default_convert_recursive;
use crate::row_index::RowIndex;

pub mod convertible;
mod struct_pruning;

pub(crate) use struct_pruning::ReadColumns;

/// Result of splitting a projection into Vortex expressions and leftover DataFusion projections.
pub struct ProcessedProjection {
    /// Projection evaluated by the Vortex scan.
    pub scan_projection: Expression,
    /// Arrow reference types and metadata for the scan output.
    pub scan_reference_schema: Schema,
    /// Projection evaluated by DataFusion after the Vortex scan.
    pub leftover_projection: ProjectionExprs,
}

/// Trait for converting DataFusion expressions to Vortex ones.
///
/// Custom converters implement a single schema-aware decision. Conversion should preserve
/// DataFusion values, nulls, and evaluation errors; see [`DefaultExpressionConverter`] for
/// the arithmetic exception. Unsupported expressions remain in DataFusion, including when a
/// file's schema adapter introduces them.
///
/// With the default expression adapter, a file scan may convert exact filters and projections
/// against a schema that holds only the columns, and the struct children read through `get_field`,
/// that they read. Dynamic filters are converted against the whole logical file schema. A converter
/// that depends on columns an expression does not reference must decline the expression, or the
/// scan must use a custom expression adapter, which keeps the whole schemas.
///
/// # Implementing a custom converter
///
/// ```
/// use std::sync::Arc;
///
/// use arrow_schema::Schema;
/// use datafusion_common::Result as DFResult;
/// use datafusion_physical_expr::PhysicalExpr;
/// use vortex::expr::Expression;
/// use vortex_datafusion::convert::DefaultExpressionConverter;
/// use vortex_datafusion::convert::ExpressionConverter;
///
/// struct CustomExpressionConverter(DefaultExpressionConverter);
///
/// impl ExpressionConverter for CustomExpressionConverter {
///     fn try_convert(
///         &self,
///         expr: &Arc<dyn PhysicalExpr>,
///         schema: &Schema,
///     ) -> DFResult<Option<Expression>> {
///         self.0.try_convert(expr, schema)
///     }
/// }
///
/// let _converter: Arc<dyn ExpressionConverter> = Arc::new(CustomExpressionConverter(
///     DefaultExpressionConverter::default(),
/// ));
/// ```
pub trait ExpressionConverter: Send + Sync {
    /// Convert an expression for native evaluation against this schema.
    ///
    /// Returns None for valid but unsupported expressions. Malformed expressions and
    /// conversion failures return errors. Callers must retain unsupported exact predicates
    /// for DataFusion evaluation.
    fn try_convert(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>>;

    /// Convert a positive advisory filter. Overrides must filter conservatively
    /// and introduce no new value errors, including on unused encoded values.
    fn try_convert_dynamic(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        Ok(self.try_convert(expr, schema)?.filter(is_infallible))
    }

    /// Split a projection into Vortex expressions that can be pushed down and leftover
    /// DataFusion projections that need to be evaluated after the scan.
    ///
    /// If any expression is unsupported, evaluate the complete projection in DataFusion
    /// over deduplicated raw inputs, as [`no_pushdown_projection`] does. This avoids mixing
    /// input names with output aliases.
    ///
    /// [`no_pushdown_projection`]: ExpressionConverter::no_pushdown_projection
    fn split_projection(
        &self,
        source_projection: ProjectionExprs,
        input_schema: &Schema,
        output_schema: &Schema,
    ) -> DFResult<ProcessedProjection> {
        // Duplicate output names cannot identify native pack fields unambiguously.
        if !source_projection
            .iter()
            .map(|projection| &projection.alias)
            .all_unique()
        {
            return self.no_pushdown_projection(source_projection, input_schema);
        }
        // The scan evaluates each distinct expression once. DataFusion can ask for the same
        // expression under several aliases, such as a `variant_get` that it hoists out of both a
        // filter and a group key.
        let output_fields = output_schema.fields();
        let mut scan_projection: Vec<(String, Expression)> = Vec::new();
        let mut scan_indices: Vec<usize> = Vec::new();
        let mut leftover_projection = Vec::with_capacity(source_projection.as_ref().len());
        for (idx, projection) in source_projection.as_ref().iter().enumerate() {
            let Some(expr) = self.try_convert(&projection.expr, input_schema)? else {
                return self.no_pushdown_projection(source_projection, input_schema);
            };
            let output_type = output_fields[idx].data_type();
            let scan_idx = match scan_projection.iter().zip(&scan_indices).position(
                |((_, scan), &scan_field_idx)| {
                    *scan == expr && output_fields[scan_field_idx].data_type() == output_type
                },
            ) {
                Some(scan_idx) => scan_idx,
                None => {
                    scan_indices.push(idx);
                    scan_projection.push((projection.alias.clone(), expr));
                    scan_projection.len() - 1
                }
            };
            leftover_projection.push(ProjectionExpr::new(
                Arc::new(df_expr::Column::new(&scan_projection[scan_idx].0, scan_idx)),
                projection.alias.clone(),
            ));
        }
        // The output schema names its fields after the projection aliases.
        Ok(ProcessedProjection {
            scan_projection: pack(scan_projection, Nullability::NonNullable),
            scan_reference_schema: output_schema.project(&scan_indices)?,
            leftover_projection: ProjectionExprs::new(leftover_projection),
        })
    }

    /// Create a projection that reads only the required columns without pushing down
    /// any expressions. All projection logic is applied after the scan.
    ///
    /// A struct column that the projection reads only through field access keeps only the
    /// children it reads.
    fn no_pushdown_projection(
        &self,
        source_projection: ProjectionExprs,
        input_schema: &Schema,
    ) -> DFResult<ProcessedProjection> {
        raw_projection(input_schema, source_projection, None)
    }
}

/// Read the raw columns that `source_projection` and `residual_filter` reference, and any
/// physical row index that the projection needs, without involving custom expression
/// conversion. DataFusion evaluates both expressions on the scan output.
///
/// A struct column that the expressions read only through [`get_field`] keeps only the children
/// on those field paths, as [`struct_pruning`] describes. Row-index leaves become scan columns.
///
/// [`get_field`]: datafusion_functions::core::getfield::GetFieldFunc
pub(crate) fn raw_projection(
    input_schema: &Schema,
    source_projection: ProjectionExprs,
    residual_filter: Option<&Arc<dyn PhysicalExpr>>,
) -> DFResult<ProcessedProjection> {
    let exprs = source_projection
        .iter()
        .map(|projection| &projection.expr)
        .chain(residual_filter);
    let column_uses = struct_pruning::column_uses(exprs, input_schema)?;
    let (mut scan_columns, mut fields): (Vec<_>, Vec<_>) = column_uses
        .iter()
        .map(|(&column_idx, column_use)| {
            let field = &input_schema.fields()[column_idx];
            let read = get_item(field.name().as_str(), root());
            let (read, field) = struct_pruning::prune_read(read, field, column_use);
            ((field.name().clone(), read), field)
        })
        .unzip();

    // Use a private, collision-free scan field, independently of output aliases.
    let mut row_index_name = "__vortex_row_index".to_owned();
    while input_schema.field_with_name(&row_index_name).is_ok() {
        row_index_name.push('_');
    }
    let row_index_idx = scan_columns.len();
    let mut needs_row_index = false;
    let leftover_projection = source_projection.try_map_exprs(|expr| {
        expr.transform_up(|expr| {
            if expr.is::<RowIndex>() {
                needs_row_index = true;
                Ok(DFTransformed::yes(
                    Arc::new(df_expr::Column::new(&row_index_name, row_index_idx))
                        as Arc<dyn PhysicalExpr>,
                ))
            } else {
                Ok(DFTransformed::no(expr))
            }
        })
        .map(|transformed| transformed.data)
    })?;

    if needs_row_index {
        scan_columns.push((row_index_name.clone(), row_idx::row_idx()));
        fields.push(Arc::new(Field::new(
            row_index_name,
            DataType::UInt64,
            false,
        )));
    }

    Ok(ProcessedProjection {
        scan_projection: pack(scan_columns, Nullability::NonNullable),
        scan_reference_schema: Schema::new_with_metadata(fields, input_schema.metadata().clone()),
        leftover_projection,
    })
}

/// The default [`ExpressionConverter`] implementation.
///
/// Supported arithmetic is pushed down using Vortex semantics, including its checked
/// integer arithmetic. Matching DataFusion's overflow behavior is deferred to a future patch.
/// This difference is accepted for both filters and projections. Nested struct field access
/// matches DataFusion: a null parent produces a null child on both sides.
/// Field access through an extension can run natively when Arrow exposes its Vortex storage and
/// the selected field exports without plugins.
/// Searched `CASE WHEN` expressions preserve short-circuit evaluation: conditions and
/// branch values only execute on the rows that reach them, including fallible branches.
/// Other expressions require compatible SQL semantics or remain in DataFusion.
pub struct DefaultExpressionConverter {
    /// Session used to resolve Arrow → Vortex dtypes through the extension
    /// plugin registry, so registered extension types (e.g. UUID ⇄
    /// `FixedSizeBinary[16]`) convert correctly instead of hitting the static,
    /// non-plugin-aware `DType::from_arrow`.
    session: VortexSession,
    rules: Vec<Box<dyn ConversionRule>>,
}

impl Default for DefaultExpressionConverter {
    fn default() -> Self {
        Self::new(VortexSession::default())
    }
}

impl DefaultExpressionConverter {
    /// Create a converter that resolves Arrow extension types using `session`'s
    /// dtype registry.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            rules: Vec::new(),
        }
    }

    /// Add a fallback rule for nodes the built-ins cannot convert.
    ///
    /// Fallback rules run in registration order at any node, including inside lambda bodies.
    /// The first fallback rule that returns a step selects the children. Those children use
    /// the same converter in their scoped contexts.
    ///
    /// ```
    /// use datafusion_functions::core::coalesce::CoalesceFunc;
    /// use vortex_datafusion::convert::ConversionStep;
    /// use vortex_datafusion::convert::DefaultExpressionConverter;
    /// use vortex_datafusion::convert::scalar_udf;
    ///
    /// let _converter = DefaultExpressionConverter::default().with_rule(
    ///     scalar_udf::<CoalesceFunc>(|call, _ctx| {
    ///         Ok(match call.args() {
    ///             [input] => Some(ConversionStep::identity(input)),
    ///             _ => None,
    ///         })
    ///     }),
    /// );
    /// ```
    pub fn with_rule(mut self, rule: impl ConversionRule + 'static) -> Self {
        self.rules.push(Box::new(rule));
        self
    }

    fn convert_tree(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<Expression>> {
        let recur =
            |expr: &Arc<dyn PhysicalExpr>, ctx: &ConvertibleCtx<'_>, type_hint: Option<&Field>| {
                self.convert_tree(expr, ctx, type_hint)
            };
        if let Some(converted) = default_convert_recursive(expr, ctx, type_hint, recur)? {
            return Ok(Some(converted));
        }
        for rule in &self.rules {
            if let Some(step) = rule.recognize(expr, ctx, type_hint)? {
                return step.convert_recursive(ctx, recur);
            }
        }
        Ok(None)
    }

    /// Convert `expr` and check that it returns the dtype DataFusion expects.
    fn convert_checked(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        let ctx = ConvertibleCtx::new(schema, &self.session);
        let columns = collect_columns(expr);
        let mut column_indices = Vec::with_capacity(columns.len());
        for column in columns {
            column_field(&column, schema)?;
            column_indices.push(column.index());
        }
        column_indices.sort_unstable();
        column_indices.dedup();
        let Ok(input_dtype) = self
            .session
            .arrow()
            .from_arrow_schema(&schema.project(&column_indices)?)
        else {
            return Ok(None);
        };

        let Some(converted) = self.convert_tree(expr, &ctx, None)? else {
            return Ok(None);
        };
        // `return_field` names the field by formatting the whole expression. For the IN list of a
        // hash join filter, with thousands of keys, that costs more than the conversion. A
        // predicate has no field metadata, so its type and nullability are enough.
        let expected_dtype = if expr.data_type(schema)? == DataType::Boolean {
            DType::Bool(expr.nullable(schema)?.into())
        } else {
            let Some(dtype) = ctx.arrow_dtype(expr.return_field(schema)?.as_ref())? else {
                return Ok(None);
            };
            dtype
        };
        let matches = converted
            .return_dtype(&input_dtype)
            .is_ok_and(|dtype| dtype.eq_ignore_nullability(&expected_dtype));
        Ok(matches.then_some(converted))
    }
}

impl ExpressionConverter for DefaultExpressionConverter {
    fn try_convert(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        // We currently do not support pushdown of dynamic expressions in DF.
        // See issue: https://github.com/vortex-data/vortex/issues/4034
        if DynamicFilterTracking::classify(expr).contains_dynamic_filter() {
            return Ok(None);
        }
        self.convert_checked(expr, schema)
    }
}

/// Whether evaluating `expr` cannot fail, so Vortex may evaluate it on rows DataFusion skips.
pub(crate) fn is_infallible(expr: &Expression) -> bool {
    expr.as_scalar()
        .is_none_or(|scalar_fn| scalar_fn.signature().is_infallible())
        && expr.children().iter().all(is_infallible)
}

fn column_field<'a>(column: &df_expr::Column, schema: &'a Schema) -> DFResult<&'a Field> {
    schema
        .fields()
        .get(column.index())
        .map(Arc::as_ref)
        .ok_or_else(|| exec_datafusion_err!("Column {column} is out of bounds"))
}

#[cfg(test)]
mod tests;
