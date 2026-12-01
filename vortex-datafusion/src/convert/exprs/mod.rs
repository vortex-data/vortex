// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts DataFusion physical expressions into mixed Vortex/DF evaluation.
//!
//! Eligible non-native fragments run in a typed DF callback inside the Vortex scan.
//! Comparison and membership literals retain their own extension metadata, or inherit
//! missing metadata from the operand they are compared with. This supplies the logical
//! dtype that Vortex requires without adding implicit casts.

mod fallback;
#[cfg(test)]
pub(crate) mod mixed_tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::extension::EXTENSION_TYPE_METADATA_KEY;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use datafusion_common::DataFusionError;
use datafusion_common::HashMap;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::exec_datafusion_err;
use datafusion_common::format::DEFAULT_FORMAT_OPTIONS;
use datafusion_common::tree_node::Transformed as DFTransformed;
use datafusion_common::tree_node::TreeNode;
use datafusion_expr::Operator as DFOperator;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_functions::string::contains::ContainsFunc;
use datafusion_functions::string::ends_with::EndsWithFunc;
use datafusion_functions::string::lower::LowerFunc;
use datafusion_functions::string::octet_length::OctetLengthFunc;
use datafusion_functions::string::starts_with::StartsWithFunc;
use datafusion_functions::unicode::strpos::StrposFunc;
use datafusion_functions_nested::array_sum::ArraySum;
use datafusion_functions_nested::array_transform::ArrayTransform;
use datafusion_functions_nested::length::ArrayLength;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::HigherOrderFunctionExpr;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_plan::expressions as df_expr;
use itertools::Itertools;
use parking_lot::Mutex;
use vortex::VortexSessionDefault;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::array::VortexSessionExecute;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::StructFields;
use vortex::expr::Expression;
use vortex::expr::Lambda;
use vortex::expr::ScalarFnExprExt;
use vortex::expr::binary;
use vortex::expr::byte_length;
use vortex::expr::cast;
use vortex::expr::change_time_unit;
use vortex::expr::compare_with_mode;
use vortex::expr::ext_storage;
use vortex::expr::get_item;
use vortex::expr::in_list_of_with_mode;
use vortex::expr::is_not_null;
use vortex::expr::is_null;
use vortex::expr::list_length;
use vortex::expr::list_sum_opts;
use vortex::expr::list_transform;
use vortex::expr::lit;
use vortex::expr::lower;
use vortex::expr::nested_case_when;
use vortex::expr::not;
use vortex::expr::pack;
use vortex::expr::root;
use vortex::expr::strpos;
use vortex::expr::traversal::NodeExt;
use vortex::expr::traversal::Transformed;
use vortex::expr::var;
use vortex::expr::variant_get;
use vortex::extension::datetime::TemporalRounding;
use vortex::extension::datetime::Timestamp;
use vortex::functions::like::Like;
use vortex::functions::like::LikeOptions;
use vortex::functions::variant_get::VariantPath;
use vortex::functions::variant_get::VariantPathElement;
use vortex::layout::layouts::row_idx;
use vortex::scalar::NumericOperator;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::operators::BinaryOperator;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::scalar_fn::builtin::operators::FloatOrder;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

use self::fallback::compatible as native_compatible;
use self::fallback::eager as evaluates_children_eagerly;
use self::fallback::lower as lower_df_expression;
use crate::df_expression::eligible;
use crate::df_expression::has_explicit_column_dependencies;
use crate::row_index::RowIndex;

/// The comparison semantics of DataFusion: `-0.0 = +0.0`, and other floats compare by their bits.
const DATAFUSION_MODE: CompareMode = CompareMode::new(FloatOrder::ZerosEqual);
/// Name of the Variant extraction function of datafusion-variant.
const TRY_VARIANT_GET: &str = "try_variant_get";

/// Returns whether Vortex's `variant_get` converts a Variant value to `dtype` as Arrow's Variant
/// conversion does, which datafusion-variant uses. Nested targets stay in DataFusion.
fn converts_as_arrow(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Bool(_) | DType::Primitive(..) | DType::Decimal(..) | DType::Utf8(_)
    )
}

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
/// DataFusion values, nulls, and evaluation errors. Unsupported expressions remain in
/// DataFusion, including when a file's schema adapter introduces them.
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
    /// over deduplicated raw inputs. This avoids mixing input names with output aliases.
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
    fn no_pushdown_projection(
        &self,
        source_projection: ProjectionExprs,
        input_schema: &Schema,
    ) -> DFResult<ProcessedProjection> {
        raw_projection(
            &source_projection.column_indices(),
            input_schema,
            source_projection,
        )
    }
}

/// Read raw columns and any physical row index needed by the leftover projection,
/// without involving custom expression conversion. Replace row-index leaves with scan columns.
pub(crate) fn raw_projection(
    indices: &[usize],
    input_schema: &Schema,
    source_projection: ProjectionExprs,
) -> DFResult<ProcessedProjection> {
    let schema = input_schema.project(indices)?;
    let mut scan_columns = schema
        .fields()
        .iter()
        .map(|field| {
            (
                field.name().clone(),
                get_item(field.name().as_str(), root()),
            )
        })
        .collect_vec();
    // Use a private, collision-free scan field, independently of output aliases.
    let mut row_index_name = "__vortex_row_index".to_owned();
    while input_schema.field_with_name(&row_index_name).is_ok() {
        row_index_name.push('_');
    }
    let mut needs_row_index = false;
    let leftover_projection = source_projection.try_map_exprs(|expr| {
        expr.transform_up(|expr| {
            if expr.is::<RowIndex>() {
                needs_row_index = true;
                Ok(DFTransformed::yes(
                    Arc::new(df_expr::Column::new(&row_index_name, indices.len()))
                        as Arc<dyn PhysicalExpr>,
                ))
            } else {
                Ok(DFTransformed::no(expr))
            }
        })
        .map(|transformed| transformed.data)
    })?;
    let mut fields = schema.fields().to_vec();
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
        scan_reference_schema: Schema::new_with_metadata(fields, schema.metadata().clone()),
        leftover_projection,
    })
}

/// Why an expression was not converted.
enum Unconverted {
    /// A valid expression that Vortex cannot evaluate; it stays in DataFusion.
    Unsupported,
    /// A malformed expression or a failed conversion.
    Failed(DataFusionError),
}

impl From<DataFusionError> for Unconverted {
    fn from(error: DataFusionError) -> Self {
        Self::Failed(error)
    }
}

/// Conversion result where `?` propagates both unsupported expressions and errors.
type Conversion<T> = Result<T, Unconverted>;

/// The default [`ExpressionConverter`] implementation.
///
/// Compatible subtrees execute natively. Other synchronous, non-volatile fragments
/// use a typed DataFusion callback, including integer arithmetic that can wrap.
/// Field access through an extension can run natively when Arrow exposes its Vortex storage and
/// the selected field exports without plugins.
/// Searched `CASE WHEN` expressions preserve short-circuit evaluation: conditions and
/// branch values only execute on the rows that reach them, including fallible branches.
/// Other expressions require compatible SQL semantics or remain in DataFusion.
#[derive(Clone)]
pub struct DefaultExpressionConverter {
    /// Session used to resolve Arrow → Vortex dtypes through the extension
    /// plugin registry, so registered extension types (e.g. UUID ⇄
    /// `FixedSizeBinary[16]`) convert correctly instead of hitting the static,
    /// non-plugin-aware `DType::from_arrow`.
    session: VortexSession,
    /// What `$` is in the expressions this converts.
    scope: Scope,
    df_fallback: bool,
    native_cache: Option<Arc<Mutex<NativeCache>>>,
}

fn validate_columns(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Conversion<Vec<usize>> {
    let columns = collect_columns(expr);
    let mut column_indices = Vec::with_capacity(columns.len());
    for column in columns {
        let field = schema.fields().get(column.index()).ok_or_else(|| {
            exec_datafusion_err!(
                "Column {}@{} is out of bounds",
                column.name(),
                column.index()
            )
        })?;
        if field.name() != column.name() {
            return Err(exec_datafusion_err!(
                "Column {}@{} refers to field {}",
                column.name(),
                column.index(),
                field.name()
            )
            .into());
        }
        if schema
            .fields()
            .iter()
            .filter(|field| field.name() == column.name())
            .count()
            != 1
        {
            return Err(Unconverted::Unsupported);
        }
        column_indices.push(column.index());
    }
    column_indices.sort_unstable();
    column_indices.dedup();
    Ok(column_indices)
}

type NativeCache = HashMap<(usize, usize, bool), (Arc<dyn PhysicalExpr>, Option<Expression>)>;

/// What `$` is where an expression is converted.
#[derive(Clone)]
enum Scope {
    /// Outside any lambda, the scan's columns: a column `c` reads `$.c`.
    Global,
    /// A lambda's parameters: a parameter `x` reads `$.x`, as Vortex runs a lambda's body. Vortex
    /// lambdas can't read columns yet.
    Lambda(StructFields),
}

impl Default for DefaultExpressionConverter {
    fn default() -> Self {
        Self::new(VortexSession::default())
    }
}

impl DefaultExpressionConverter {
    fn native_only(&self) -> Self {
        Self {
            df_fallback: false,
            ..self.clone()
        }
    }
    fn conversion_context(&self) -> Self {
        Self {
            native_cache: Some(Arc::new(Mutex::new(HashMap::default()))),
            ..self.clone()
        }
    }

    /// Create a converter that resolves Arrow extension types using `session`'s
    /// dtype registry.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            scope: Scope::Global,
            df_fallback: true,
            native_cache: None,
        }
    }

    /// Resolve an Arrow field through the session registry; unknown types are unsupported.
    fn arrow_dtype(&self, field: &Field) -> Conversion<DType> {
        self.session
            .arrow()
            .from_arrow_field(field)
            .map_err(|_| Unconverted::Unsupported)
    }

    /// Convert `expr` and check that it returns the dtype DataFusion expects.
    fn convert_checked(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> Conversion<Expression> {
        self.memoized_native(expr, schema, true, || {
            self.convert_checked_uncached(expr, schema)
        })
    }

    fn convert_checked_uncached(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> Conversion<Expression> {
        let column_indices = validate_columns(expr, schema)?;
        let projected;
        let input_schema = if !self.df_fallback || has_explicit_column_dependencies(expr) {
            projected = schema.project(&column_indices).map_err(DataFusionError::from)?;
            &projected
        } else {
            schema
        };
        let input_dtype = self
            .session
            .arrow()
            .from_arrow_schema(input_schema)
            .map_err(|_| Unconverted::Unsupported)?;
        let converted = self.convert_expr(expr, schema, &input_dtype)?;
        // Preserve extension metadata even for Boolean outputs.
        let expected_dtype = self.arrow_dtype(expr.return_field(schema)?.as_ref())?;
        if !converted_dtype(&converted, &input_dtype)?.eq_ignore_nullability(&expected_dtype) {
            return Err(Unconverted::Unsupported);
        }
        Ok(converted)
    }

    fn convert_expr(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        self.memoized_native(expr, schema, false, || {
            self.convert_expr_uncached(expr, schema, input_dtype)
        })
    }

    fn memoized_native(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        checked: bool,
        convert: impl FnOnce() -> Conversion<Expression>,
    ) -> Conversion<Expression> {
        let cache = if !self.df_fallback && matches!(self.scope, Scope::Global) {
            self.native_cache.as_ref()
        } else {
            None
        };
        let key = (
            Arc::as_ptr(expr) as *const () as usize,
            schema as *const Schema as usize,
            checked,
        );
        if let Some(cache) = cache
            && let Some((_, cached)) = cache.lock().get(&key)
        {
            return cached.clone().ok_or(Unconverted::Unsupported);
        }
        let result = convert();
        if let Some(cache) = cache {
            let value = match &result {
                Ok(value) => Some(value.clone()),
                Err(Unconverted::Unsupported) => None,
                Err(_) => return result,
            };
            cache.lock().insert(key, (Arc::clone(expr), value));
        }
        result
    }

    fn convert_expr_uncached(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let mut result = if !native_compatible(expr, schema)? {
            Err(Unconverted::Unsupported)
        } else if self.df_fallback && !evaluates_children_eagerly(expr) {
            self.native_only()
                .convert_native_expr(expr, schema, input_dtype)
        } else {
            self.convert_native_expr(expr, schema, input_dtype)
        };
        if let Ok(converted) = &result {
            let expected = self.arrow_dtype(expr.return_field(schema)?.as_ref())?;
            if !converted_dtype(converted, input_dtype)?.eq_ignore_nullability(&expected) {
                result = Err(Unconverted::Unsupported);
            }
        }
        match result {
            Err(Unconverted::Unsupported)
                if self.df_fallback && matches!(self.scope, Scope::Global) =>
            {
                lower_df_expression(self, expr, schema, false)
            }
            other => other,
        }
    }

    fn convert_native_expr(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        if expr.is::<RowIndex>() {
            return Ok(row_idx::row_idx());
        }
        if let Some(binary_expr) = expr.downcast_ref::<df_expr::BinaryExpr>() {
            let operator =
                try_operator_from_df(binary_expr.op()).ok_or(Unconverted::Unsupported)?;
            let boolean_operator = matches!(operator, BinaryOperator::Boolean(_));
            let left_type = binary_expr.left().data_type(schema)?;
            let right_type = binary_expr.right().data_type(schema)?;
            let bitwise_floats = compares_float_bits(&left_type, &right_type)?;

            if boolean_operator {
                if left_type != DataType::Boolean || right_type != DataType::Boolean {
                    return Err(exec_datafusion_err!(
                        "Boolean operator requires Boolean operands: {expr}"
                    )
                    .into());
                }
            } else if !supported_data_types(&left_type) || !supported_data_types(&right_type) {
                return Err(Unconverted::Unsupported);
            }
            let left = self.convert_binary_operand(
                binary_expr.left(),
                binary_expr.right(),
                operator,
                schema,
                input_dtype,
            )?;
            let right = self.convert_binary_operand(
                binary_expr.right(),
                binary_expr.left(),
                operator,
                schema,
                input_dtype,
            )?;

            // DataFusion may evaluate the RHS only on rows selected by the LHS.
            if boolean_operator && !(is_infallible(&left) && is_infallible(&right)) {
                return Err(Unconverted::Unsupported);
            }
            if !converted_dtype(&left, input_dtype)?
                .eq_ignore_nullability(&converted_dtype(&right, input_dtype)?)
            {
                return Err(Unconverted::Unsupported);
            }
            if bitwise_floats && let BinaryOperator::Compare(operator) = operator {
                let dtype = converted_dtype(&left, input_dtype)?;
                let constant = right
                    .as_opt::<Literal>()
                    .or_else(|| left.as_opt::<Literal>());

                if !DATAFUSION_MODE.agrees_with_total_order(operator, &dtype, constant) {
                    return Err(Unconverted::Unsupported);
                }
            }

            return Ok(match operator {
                BinaryOperator::Compare(operator) => {
                    compare_with_mode(operator, DATAFUSION_MODE, left, right)
                }
                operator => binary(operator, left, right),
            });
        }

        if let Some(col_expr) = expr.downcast_ref::<df_expr::Column>() {
            return match self.scope {
                Scope::Global => Ok(get_item(col_expr.name(), root())),
                Scope::Lambda(_) => Err(Unconverted::Unsupported),
            };
        }

        if let Some(variable) = expr.downcast_ref::<df_expr::LambdaVariable>() {
            return match &self.scope {
                Scope::Lambda(params) if params.find(variable.name()).is_some() => {
                    Ok(get_item(variable.name(), root()))
                }
                // Outside any lambda, or a parameter of an enclosing lambda, which Vortex lambdas
                // can't read yet.
                _ => Err(Unconverted::Unsupported),
            };
        }

        if let Some(function) = expr.downcast_ref::<HigherOrderFunctionExpr>() {
            let function_impl: &dyn std::any::Any = function.fun().inner().as_ref();
            if function_impl.downcast_ref::<ArrayTransform>().is_some() {
                return self.convert_array_transform(function, schema, input_dtype);
            }
            return Err(Unconverted::Unsupported);
        }

        if let Some(literal) = expr.downcast_ref::<df_expr::Literal>() {
            let field = literal.return_field(schema)?;

            return Ok(lit(self.import_literal(literal, &field)?));
        }

        if let Some(cast_expr) = expr.downcast_ref::<df_expr::CastExpr>() {
            let pushdown = classify_cast(cast_expr, schema)?;
            let child = self.convert_expr(cast_expr.expr(), schema, input_dtype)?;
            // DataFusion casts preserve input nulls even when the target field is declared
            // non-nullable. Match the expression's runtime nullability rather than narrowing
            // to the target field's metadata.
            let cast_dtype = self
                .arrow_dtype(cast_expr.target_field())?
                .with_nullability(Nullability::from(cast_expr.nullable(schema)?));
            let child_dtype = converted_dtype(&child, input_dtype)?;
            return match pushdown {
                // Matching Arrow types do not imply matching Vortex dtypes, e.g. for extensions.
                CastPushdown::Drop if child_dtype.eq_ignore_nullability(&cast_dtype) => Ok(child),
                CastPushdown::Drop => Err(Unconverted::Unsupported),
                CastPushdown::Keep => {
                    // Matching Arrow storage types do not imply matching extension semantics.
                    if (child_dtype.is_extension() || cast_dtype.is_extension())
                        && !child_dtype.eq_ignore_nullability(&cast_dtype)
                    {
                        return Err(Unconverted::Unsupported);
                    }
                    Ok(cast(child, cast_dtype))
                }
                CastPushdown::FromTimestamp => {
                    convert_timestamp_cast(child, &child_dtype, &cast_dtype)
                }
            };
        }

        if let Some(not_expr) = expr.downcast_ref::<df_expr::NotExpr>() {
            if not_expr.arg().data_type(schema)? != DataType::Boolean {
                return Err(exec_datafusion_err!("NOT requires a Boolean operand: {expr}").into());
            }
            return Ok(not(self.convert_expr(
                not_expr.arg(),
                schema,
                input_dtype,
            )?));
        }

        if let Some(is_null_expr) = expr.downcast_ref::<df_expr::IsNullExpr>() {
            let arg = self.convert_expr(is_null_expr.arg(), schema, input_dtype)?;
            return Ok(is_null(arg));
        }

        if let Some(is_not_null_expr) = expr.downcast_ref::<df_expr::IsNotNullExpr>() {
            let arg = self.convert_expr(is_not_null_expr.arg(), schema, input_dtype)?;
            return Ok(is_not_null(arg));
        }

        if let Some(like) = expr.downcast_ref::<df_expr::LikeExpr>() {
            // Dictionary-encoded strings convert to Utf8 too.
            let child = self.convert_string(like.expr(), schema, input_dtype)?;
            let pattern = self.convert_string(like.pattern(), schema, input_dtype)?;
            return Ok(Like.new_expr(
                LikeOptions {
                    negated: like.negated(),
                    case_insensitive: like.case_insensitive(),
                },
                [child, pattern],
            ));
        }

        if let Some(in_list) = expr.downcast_ref::<df_expr::InListExpr>() {
            return self.convert_in_list(in_list, schema, input_dtype);
        }

        if let Some(scalar_fn) = expr.downcast_ref::<ScalarFunctionExpr>() {
            return self.convert_scalar_function(scalar_fn, schema, input_dtype);
        }

        if let Some(case_expr) = expr.downcast_ref::<df_expr::CaseExpr>() {
            return self.convert_case_expr(case_expr, schema, input_dtype);
        }

        Err(Unconverted::Unsupported)
    }

    /// Converts a binary operand, using the other operand's field to type comparison literals.
    ///
    /// Arithmetic and Boolean operands convert independently. They do not accept extension dtypes,
    /// so the other operand cannot supply an expected extension type for their literals.
    fn convert_binary_operand(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        other: &Arc<dyn PhysicalExpr>,
        operator: BinaryOperator,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        if matches!(operator, BinaryOperator::Compare(_))
            && let Some(literal) = expr.downcast_ref::<df_expr::Literal>()
        {
            let field = other.return_field(schema)?;
            let scalar = self.import_literal_for_operand(literal, &field, schema)?;

            return Ok(lit(scalar));
        }

        self.convert_expr(expr, schema, input_dtype)
    }

    /// Imports a literal, using `operand_field` only when the literal has no extension metadata.
    ///
    /// The literal keeps its Arrow dtype, so different storage types or timestamp units still fail
    /// the comparison's dtype check. Explicit metadata, including an unknown extension, is preserved.
    /// The inherited extension name and payload both come from `operand_field`, including an absent
    /// payload, so the import cannot combine metadata from two different types.
    fn import_literal_for_operand(
        &self,
        literal: &df_expr::Literal,
        operand_field: &Field,
        schema: &Schema,
    ) -> Conversion<Scalar> {
        let field = literal.return_field(schema)?;
        if field.extension_type_name().is_some() || operand_field.extension_type_name().is_none() {
            return self.import_literal(literal, &field);
        }

        let mut field = field.as_ref().clone();
        for key in [EXTENSION_TYPE_NAME_KEY, EXTENSION_TYPE_METADATA_KEY] {
            field.metadata_mut().remove(key);
            if let Some(value) = operand_field.metadata().get(key) {
                field.metadata_mut().insert(key, value.clone());
            }
        }

        self.import_literal(literal, &field)
    }

    /// Imports one scalar through the session's Arrow plugins, preserving `field`'s metadata.
    ///
    /// A literal that the plugins reject stays in DataFusion, including when a plugin accepts the
    /// field but rejects the value.
    ///
    /// Check that literals with extension metadata or a nested importer export back to the same
    /// Arrow value. An importer can map several Arrow values to one Vortex value, such as every
    /// non-zero `arrow.bool8` to true. DataFusion still distinguishes the original values.
    fn import_literal(&self, literal: &df_expr::Literal, field: &Field) -> Conversion<Scalar> {
        let array = literal.value().to_array()?;
        if array.len() != 1 {
            return Err(exec_datafusion_err!(
                "Literal must contain exactly one value, got {}",
                array.len()
            )
            .into());
        }

        self.arrow_dtype(field)?;

        let mut ctx = self.session.create_execution_ctx();
        let imported = self
            .session
            .arrow()
            .from_arrow_array(Arc::clone(&array), field)
            .map_err(|_| Unconverted::Unsupported)?;

        if field.extension_type_name().is_some()
            || !self.session.arrow().imports_without_plugins(field)
        {
            let exported = imported
                .clone()
                .execute_arrow(Some(field), &mut ctx)
                .map_err(|_| Unconverted::Unsupported)?;

            if exported.to_data() != array.to_data() {
                return Err(Unconverted::Unsupported);
            }
        }

        imported.execute_scalar(0, &mut ctx).map_err(|error| {
            Unconverted::Failed(DataFusionError::External(Box::new(
                error.with_context(format!("Failed to convert literal {literal}")),
            )))
        })
    }

    /// Converts a string argument of a string function.
    fn convert_string(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let converted = self.convert_expr(expr, schema, input_dtype)?;
        if !converted_dtype(&converted, input_dtype)?.is_utf8() {
            return Err(Unconverted::Unsupported);
        }
        Ok(converted)
    }

    fn convert_in_list(
        &self,
        in_list: &df_expr::InListExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let value_type = in_list.expr().data_type(schema)?;
        if in_list.is_empty()
            || !in_list
                .list()
                .iter()
                .all(|expr| expr.is::<df_expr::Literal>())
            || !supported_data_types(&value_type)
        {
            return Err(Unconverted::Unsupported);
        }
        // DataFusion reads the nulls of a run-end encoded list from its physical validity, which
        // is always empty, so it ignores a NULL element that SQL, and Vortex, do not.
        if matches!(value_type, DataType::RunEndEncoded(..))
            && in_list.list().iter().any(|element| {
                element
                    .downcast_ref::<df_expr::Literal>()
                    .is_some_and(|literal| literal.value().is_null())
            })
        {
            return Err(Unconverted::Unsupported);
        }
        let value = self.convert_expr(in_list.expr(), schema, input_dtype)?;
        // Boolean rewrites may skip evaluating the input, particularly for all-null lists.
        if !is_infallible(&value) {
            return Err(Unconverted::Unsupported);
        }
        let value_dtype = converted_dtype(&value, input_dtype)?;
        let value_field = in_list.expr().return_field(schema)?;

        // The list of a hash join filter holds every build-side key, which repeat. Each element
        // converts through Arrow, so equal values with equal metadata are converted once.
        let literals = in_list
            .list()
            .iter()
            .map(|element| {
                element
                    .downcast_ref::<df_expr::Literal>()
                    .cloned()
                    .ok_or(Unconverted::Unsupported)
            })
            .collect::<Conversion<Vec<_>>>()?;
        let elements = literals
            .into_iter()
            .unique()
            .map(|literal| self.import_literal_for_operand(&literal, &value_field, schema))
            .collect::<Conversion<Vec<_>>>()?;

        // DataFusion's `IN` makes `-0.0` equal to `+0.0` and otherwise compares the bits of
        // floats, so a `NaN` matches only the same `NaN`. That is `FloatOrder::ZerosEqual`, the
        // order of `DATAFUSION_MODE`.
        //
        // An element of another type than the value declines the pushdown: no implicit casts.
        let membership = in_list_of_with_mode(value, value_dtype, elements, DATAFUSION_MODE)
            .map_err(|_| Unconverted::Unsupported)?;
        Ok(if in_list.negated() {
            not(membership)
        } else {
            membership
        })
    }

    fn convert_scalar_function(
        &self,
        scalar_fn: &ScalarFunctionExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        if ScalarFunctionExpr::try_downcast_func::<LowerFunc>(scalar_fn).is_some() {
            let [input] = scalar_fn.args() else {
                return Err(exec_datafusion_err!("lower requires exactly one argument").into());
            };
            return Ok(lower(self.convert_string(input, schema, input_dtype)?));
        }

        if ScalarFunctionExpr::try_downcast_func::<StrposFunc>(scalar_fn).is_some() {
            let [input, search] = scalar_fn.args() else {
                return Err(exec_datafusion_err!("strpos requires exactly two arguments").into());
            };
            let position = strpos(
                self.convert_string(input, schema, input_dtype)?,
                self.convert_string(search, schema, input_dtype)?,
            );
            return match scalar_fn.return_type() {
                DataType::Int64 => Ok(position),
                // DataFusion only returns Int32 for strings with 32-bit offsets, whose positions
                // fit.
                DataType::Int32 => {
                    let nullability = converted_dtype(&position, input_dtype)?.nullability();
                    Ok(cast(position, DType::Primitive(PType::I32, nullability)))
                }
                _ => Err(Unconverted::Unsupported),
            };
        }

        let like_pattern: Option<fn(&str) -> String> =
            if ScalarFunctionExpr::try_downcast_func::<ContainsFunc>(scalar_fn).is_some() {
                Some(|needle| format!("%{needle}%"))
            } else if ScalarFunctionExpr::try_downcast_func::<StartsWithFunc>(scalar_fn).is_some() {
                Some(|needle| format!("{needle}%"))
            } else if ScalarFunctionExpr::try_downcast_func::<EndsWithFunc>(scalar_fn).is_some() {
                Some(|needle| format!("%{needle}"))
            } else {
                None
            };
        if let Some(like_pattern) = like_pattern {
            let [input, needle] = scalar_fn.args() else {
                return Err(exec_datafusion_err!(
                    "{} requires exactly two arguments",
                    scalar_fn.name()
                )
                .into());
            };
            // Only a literal needle becomes a LIKE pattern that encodings and stats can use.
            let Some(Some(needle)) = needle
                .downcast_ref::<df_expr::Literal>()
                .and_then(|literal| literal.value().try_as_str())
            else {
                return Err(Unconverted::Unsupported);
            };
            return Ok(Like.new_expr(
                LikeOptions::default(),
                [
                    self.convert_string(input, schema, input_dtype)?,
                    lit(like_pattern(&escape_like(needle))),
                ],
            ));
        }

        if ScalarFunctionExpr::try_downcast_func::<GetFieldFunc>(scalar_fn).is_some() {
            return self.convert_get_field(scalar_fn, schema, input_dtype);
        }

        if ScalarFunctionExpr::try_downcast_func::<ArraySum>(scalar_fn).is_some() {
            return self.convert_array_sum(scalar_fn, schema, input_dtype);
        }

        if scalar_fn.name() == TRY_VARIANT_GET {
            return self.convert_variant_get(scalar_fn, schema, input_dtype);
        }

        let (input, length): (_, fn(Expression) -> Expression) =
            if ScalarFunctionExpr::try_downcast_func::<OctetLengthFunc>(scalar_fn).is_some() {
                let [input] = scalar_fn.args() else {
                    return Err(
                        exec_datafusion_err!("octet_length requires exactly one argument").into(),
                    );
                };
                let data_type = input.data_type(schema)?;
                let data_type = match &data_type {
                    DataType::Dictionary(_, value) => value.as_ref(),
                    data_type => data_type,
                };
                if !data_type.is_binary() && !data_type.is_string() {
                    return Err(Unconverted::Unsupported);
                }
                (input, byte_length)
            } else if ScalarFunctionExpr::try_downcast_func::<ArrayLength>(scalar_fn).is_some() {
                let input = array_length_input(scalar_fn)?.ok_or(Unconverted::Unsupported)?;
                if !matches!(
                    input.data_type(schema)?,
                    DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _)
                ) {
                    return Err(Unconverted::Unsupported);
                }
                (input, list_length)
            } else {
                return Err(Unconverted::Unsupported);
            };
        let input = self.convert_expr(input, schema, input_dtype)?;
        let return_dtype = self.arrow_dtype(&Field::new(
            "",
            scalar_fn.return_type().clone(),
            scalar_fn.nullable(),
        ))?;
        Ok(cast(length(input), return_dtype))
    }

    /// Converts `get_field` to a chain of `get_item` reads.
    ///
    /// DataFusion can flatten nested access into one call, so `outer.inner.leaf` can arrive as
    /// `get_field(outer, "inner", "leaf")`.
    ///
    /// Vortex extension types are opaque, so `get_item` cannot read into an extension value until
    /// `ext_storage` exposes its storage. The converter can add that `ext_storage` without breaking
    /// the opacity, because DataFusion already reads the storage: an Arrow extension type is only
    /// metadata on its storage field, and `get_field` reads that field like any other struct. Both
    /// sides read the same values only when Vortex exports the parent as exactly its storage, which
    /// [`exports_extension_storage`] checks.
    ///
    /// A plugin can choose how to export the selected field. Keep that read in DataFusion when
    /// traversing extension storage. Two exporters can preserve order within their own outputs
    /// and still encode equal values differently. Raw exporters of plain values can also change
    /// their order.
    ///
    /// [`exports_extension_storage`]: vortex_arrow::ArrowSession::exports_extension_storage
    fn convert_get_field(
        &self,
        scalar_fn: &ScalarFunctionExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let [source, paths @ ..] = scalar_fn.args() else {
            return Err(exec_datafusion_err!("get_field requires a source and field path").into());
        };

        if paths.is_empty() {
            return Err(exec_datafusion_err!("get_field requires a field path").into());
        }

        // Keep the Arrow field of each step, because its metadata decides how Vortex exports it.
        let source_field = source.return_field(schema)?;
        let mut field = source_field.as_ref();
        let mut steps = Vec::with_capacity(paths.len());
        for path in paths {
            let name = path
                .downcast_ref::<df_expr::Literal>()
                .and_then(|literal| literal.value().try_as_str().flatten())
                .ok_or_else(|| {
                    exec_datafusion_err!("get_field path must be a non-null string literal")
                })?;
            let DataType::Struct(fields) = field.data_type() else {
                return Err(Unconverted::Unsupported);
            };
            let (_, child_field) = fields
                .find(name)
                .ok_or_else(|| exec_datafusion_err!("get_field references missing field {name}"))?;
            steps.push((field, name));
            field = child_field.as_ref();
        }

        let mut read = self.convert_expr(source, schema, input_dtype)?;
        let mut reads_extension_storage = false;
        for (parent_field, name) in steps {
            // Check the Vortex dtype instead of the Arrow extension name, because the session
            // imports an unknown extension name as a plain struct that `get_item` reads directly.
            if let DType::Extension(ext_dtype) = converted_dtype(&read, input_dtype)? {
                if !self
                    .session
                    .arrow()
                    .exports_extension_storage(&ext_dtype, parent_field)
                {
                    return Err(Unconverted::Unsupported);
                }

                read = ext_storage(read);
                reads_extension_storage = true;
            }
            read = get_item(name, read);
        }

        if reads_extension_storage && !self.session.arrow().exports_without_plugins(field) {
            return Err(Unconverted::Unsupported);
        }

        Ok(read)
    }

    /// Converts `try_variant_get(variant, path, type)` to the Vortex `variant_get`, so that the
    /// scan reads a shredded path from its typed column instead of materializing the whole Variant.
    ///
    /// The function is matched by name, because it is not part of DataFusion: it has the contract
    /// of [datafusion-variant], where `try_variant_get` returns null for a missing path or a value
    /// that does not cast to the requested type (`CastOptions { safe: true }`), matching Vortex's
    /// `variant_get` extraction. `variant_get` raises an error on failed casts (`safe: false`) and
    /// is left in DataFusion.
    ///
    /// Only a path of plain object fields (`$.field(.field)*`) converts, and only to a type that
    /// [`converts_as_arrow`] accepts. The type is the return type of the call: the type its third
    /// argument names, or the target of a `TRY_CAST` that datafusion-variant rewrote to the form
    /// with two arguments.
    ///
    /// [datafusion-variant]: https://github.com/datafusion-contrib/datafusion-variant
    fn convert_variant_get(
        &self,
        scalar_fn: &ScalarFunctionExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let ([input, path] | [input, path, _]) = scalar_fn.args() else {
            return Err(Unconverted::Unsupported);
        };
        let Some(Some(path)) = path
            .downcast_ref::<df_expr::Literal>()
            .map(|literal| literal.value().try_as_str().flatten())
        else {
            return Err(Unconverted::Unsupported);
        };
        let Some(fields) = path.strip_prefix("$.") else {
            return Err(Unconverted::Unsupported);
        };
        let is_field = |field: &str| {
            !field.is_empty() && field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        if !fields.split('.').all(is_field) {
            return Err(Unconverted::Unsupported);
        }
        let path = fields
            .split('.')
            .map(VariantPathElement::field)
            .collect::<VariantPath>();

        let input = self.convert_expr(input, schema, input_dtype)?;
        if !converted_dtype(&input, input_dtype)?.is_variant() {
            return Err(Unconverted::Unsupported);
        }
        // The return field keeps the extension metadata of a Variant type hint, which the return
        // type drops.
        let return_dtype = self
            .arrow_dtype(scalar_fn.return_field(schema)?.as_ref())?
            .as_nullable();
        if !converts_as_arrow(&return_dtype) {
            return Err(Unconverted::Unsupported);
        }

        Ok(variant_get(input, path, Some(return_dtype)))
    }

    /// Converts `array_sum` to `list_sum`.
    ///
    /// DataFusion casts the list to `List<Float64>`, then adds each list's valid elements in
    /// order: an empty or all-null list sums to null and a NaN poisons the sum. `list_sum` with
    /// `include_nans` adds the cast elements the same way.
    fn convert_array_sum(
        &self,
        scalar_fn: &ScalarFunctionExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let [input] = scalar_fn.args() else {
            return Err(exec_datafusion_err!("array_sum requires exactly one argument").into());
        };
        let list = self.convert_expr(input, schema, input_dtype)?;
        Ok(list_sum_opts(list, NumericalAggregateOpts::include_nans()))
    }

    /// Converts `array_transform` to `list_transform`.
    ///
    /// The body is converted in the lambda's scope, where it may read only its one parameter, the
    /// element.
    fn convert_array_transform(
        &self,
        function: &HigherOrderFunctionExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        let [list, lambda] = function.args() else {
            return Err(
                exec_datafusion_err!("array_transform requires a list and a lambda").into(),
            );
        };
        let Some(lambda) = lambda.downcast_ref::<df_expr::LambdaExpr>() else {
            return Err(Unconverted::Unsupported);
        };
        let [param] = lambda.params() else {
            return Err(Unconverted::Unsupported);
        };
        let list = self.convert_expr(list, schema, input_dtype)?;
        let DType::List(element, _) = converted_dtype(&list, input_dtype)? else {
            return Err(Unconverted::Unsupported);
        };
        let params = StructFields::from_iter([(param.as_str(), element.as_ref().clone())]);
        let inputs = DType::Struct(params.clone(), Nullability::NonNullable);
        let body_converter = Self {
            session: self.session.clone(),
            scope: Scope::Lambda(params),
            df_fallback: false,
            native_cache: None,
        };
        // DataFusion also types the body against the outer schema: a lambda variable carries its
        // own field.
        let body = body_converter.convert_expr(lambda.body(), schema, &inputs)?;
        let lambda = Lambda::new([param.as_str()], read_params(body)?)
            .map_err(|_| Unconverted::Unsupported)?;
        Ok(list_transform(list, lambda))
    }

    fn convert_case_expr(
        &self,
        case_expr: &df_expr::CaseExpr,
        schema: &Schema,
        input_dtype: &DType,
    ) -> Conversion<Expression> {
        // Only the searched form (CASE WHEN cond THEN value ...) is supported.
        if case_expr.expr().is_some() {
            return Err(Unconverted::Unsupported);
        }
        let mut pairs = Vec::with_capacity(case_expr.when_then_expr().len());
        for (when_expr, then_expr) in case_expr.when_then_expr() {
            if when_expr.data_type(schema)? != DataType::Boolean {
                return Err(exec_datafusion_err!("CASE WHEN must be Boolean").into());
            }
            let condition = self.convert_expr(when_expr, schema, input_dtype)?;
            let value = self.convert_expr(then_expr, schema, input_dtype)?;
            pairs.push((condition, value));
        }
        let else_value = case_expr
            .else_expr()
            .map(|e| self.convert_expr(e, schema, input_dtype))
            .transpose()?;
        // CASE evaluates conditions on remaining rows and values only on selected rows,
        // so fallible children retain DataFusion's short-circuit behavior.
        Ok(nested_case_when(pairs, else_value))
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
        let converter = if eligible(expr) {
            self.conversion_context()
        } else {
            self.native_only().conversion_context()
        };
        match converter.convert_checked(expr, schema) {
            Ok(converted) => Ok(Some(converted)),
            Err(Unconverted::Unsupported) => Ok(None),
            Err(Unconverted::Failed(error)) => Err(error),
        }
    }
    fn try_convert_dynamic(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        if !eligible(expr) || expr.data_type(schema)? != DataType::Boolean {
            return Ok(None);
        }
        let converter = self.conversion_context();
        match converter.convert_checked(expr, schema) {
            Ok(value) if is_infallible(&value) => return Ok(Some(value)),
            Err(Unconverted::Failed(error)) => return Err(error),
            _ => {}
        }
        match lower_df_expression(&converter, expr, schema, true) {
            Ok(value) => Ok(Some(value)),
            Err(Unconverted::Unsupported) => Ok(None),
            Err(Unconverted::Failed(error)) => Err(error),
        }
    }
}

/// Whether evaluating `expr` cannot fail, so Vortex may evaluate it on rows DataFusion skips.
pub(crate) fn is_infallible(expr: &Expression) -> bool {
    expr.as_scalar()
        .is_none_or(|scalar_fn| scalar_fn.signature().is_infallible())
        && expr.children().iter().all(is_infallible)
}

/// Escapes the LIKE wildcards and escape character in `literal`.
fn escape_like(literal: &str) -> String {
    let mut escaped = String::with_capacity(literal.len());
    for c in literal.chars() {
        if matches!(c, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// The Vortex return dtype of a converted expression; unresolvable dtypes are unsupported.
fn converted_dtype(expr: &Expression, input_dtype: &DType) -> Conversion<DType> {
    expr.return_dtype(input_dtype)
        .map_err(|_| Unconverted::Unsupported)
}

/// Turns a body converted in a lambda's scope, where `$.x` is the parameter `x`, into a lambda's
/// body, which reads it as `@x`.
fn read_params(body: Expression) -> Conversion<Expression> {
    body.transform_down(|node| {
        if let Some(name) = node.as_opt::<GetItem>()
            && node.child(0).is_root()
        {
            return Ok(Transformed::yes(var(name.clone())));
        }
        Ok(Transformed::no(node))
    })
    .map(Transformed::into_inner)
    .map_err(|_| Unconverted::Unsupported)
}

/// How a supported DataFusion cast is converted.
enum CastPushdown {
    /// The Arrow cast cannot fail and keeps the Vortex dtype, so the converter omits it.
    Drop,
    /// The cast becomes a Vortex `cast`.
    Keep,
    /// The cast starts from a timestamp, and [`convert_timestamp_cast`] picks the conversion from
    /// the Vortex dtypes, which carry the units and time zones.
    FromTimestamp,
}

/// Classifies a cast for pushdown; unsupported casts stay in DataFusion.
fn classify_cast(cast: &df_expr::CastExpr, schema: &Schema) -> Conversion<CastPushdown> {
    let options = cast.cast_options();
    if options.safe || options.format_options != DEFAULT_FORMAT_OPTIONS {
        return Err(Unconverted::Unsupported);
    }
    let source = cast.expr().data_type(schema)?;
    let target = cast.cast_type();
    // A timestamp cast to the same type takes `classify_cast_types`, which drops it.
    if matches!(source, DataType::Timestamp(..))
        && matches!(target, DataType::Int64 | DataType::Timestamp(..))
        && source != *target
    {
        return Ok(CastPushdown::FromTimestamp);
    }
    classify_cast_types(&source, target)
}

fn classify_cast_types(source: &DataType, target: &DataType) -> Conversion<CastPushdown> {
    use DataType::*;
    Ok(match (source, target) {
        _ if source == target => CastPushdown::Drop,
        // Views preserve narrow-offset strings without concatenating their values.
        (Utf8, Utf8View) => CastPushdown::Drop,
        // Decoding to views does not concatenate dictionary values into a narrow offset buffer.
        (Dictionary(_, values), Utf8View) if matches!(values.as_ref(), Utf8 | Utf8View) => {
            CastPushdown::Drop
        }
        // Run expansion gathers dictionary keys, then decodes them directly to views.
        (RunEndEncoded(run_ends, values), Utf8View)
            if matches!(run_ends.data_type(), Int16 | Int32)
                && matches!(values.data_type(), Dictionary(_, strings) if matches!(strings.as_ref(), Utf8 | Utf8View)) =>
        {
            CastPushdown::Drop
        }
        // Arrow expands runs by gathering with `Int32` indices, which fit Int16/Int32 run ends.
        // Gathering a dictionary only moves keys and reuses the values, so nothing can overflow.
        (RunEndEncoded(run_ends, values), Dictionary(..))
            if matches!(run_ends.data_type(), Int16 | Int32) && values.data_type() == target =>
        {
            CastPushdown::Drop
        }
        (Int8, Int16 | Int32 | Int64)
        | (Int16, Int32 | Int64)
        | (Int32, Int64)
        | (UInt8, UInt16 | UInt32 | UInt64 | Int16 | Int32 | Int64)
        | (UInt16, UInt32 | UInt64 | Int32 | Int64)
        | (UInt32, UInt64 | Int64)
        | (Float32, Float64) => CastPushdown::Keep,
        // Arrow and Vortex both convert with `as f64`: integers round to nearest and never fail,
        // booleans become 1.0 or 0.0.
        (Boolean | Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64, Float64) => {
            CastPushdown::Keep
        }
        // A list cast casts each element. Vortex has no `FixedSizeList` to `List` cast.
        (List(from) | LargeList(from), List(to) | LargeList(to))
            if to.is_nullable() || !from.is_nullable() =>
        {
            classify_cast_types(from.data_type(), to.data_type())?
        }
        _ => return Err(Unconverted::Unsupported),
    })
}

/// Converts a cast from a timestamp into the temporal function that returns the same values as
/// Arrow's cast. Any other cast stays in DataFusion.
///
/// The Vortex dtypes decide, because matching Arrow types do not imply matching Vortex dtypes.
/// The result keeps the nullability of `child` when DataFusion declares the cast nullable over a
/// non-nullable column, as the [`CastPushdown::Drop`] arm does. DataFusion's schema adapter
/// declares such a cast when a table field is nullable but the file column is not.
fn convert_timestamp_cast(
    child: Expression,
    child_dtype: &DType,
    cast_dtype: &DType,
) -> Conversion<Expression> {
    let Some(source) = child_dtype
        .as_extension_opt()
        .and_then(|ext| ext.metadata_opt::<Timestamp>())
    else {
        return Err(Unconverted::Unsupported);
    };

    // Arrow's cast to `Int64` returns the stored count without scaling it.
    if matches!(cast_dtype, DType::Primitive(PType::I64, _)) {
        return Ok(ext_storage(child));
    }

    let Some(target) = cast_dtype
        .as_extension_opt()
        .and_then(|ext| ext.metadata_opt::<Timestamp>())
    else {
        return Err(Unconverted::Unsupported);
    };

    // Arrow truncates the count toward zero when it casts to a coarser unit in the same zone. The
    // Vortex `TimeUnit` orders units from `Nanoseconds` to `Days`, so a coarser unit is greater.
    if source.tz == target.tz && target.unit > source.unit {
        return Ok(change_time_unit(
            child,
            target.unit,
            TemporalRounding::TowardZero,
        ));
    }

    Err(Unconverted::Unsupported)
}

fn try_operator_from_df(value: &DFOperator) -> Option<BinaryOperator> {
    match value {
        DFOperator::Eq => Some(BinaryOperator::Compare(CompareOperator::Eq)),
        DFOperator::NotEq => Some(BinaryOperator::Compare(CompareOperator::NotEq)),
        DFOperator::Lt => Some(BinaryOperator::Compare(CompareOperator::Lt)),
        DFOperator::LtEq => Some(BinaryOperator::Compare(CompareOperator::Lte)),
        DFOperator::Gt => Some(BinaryOperator::Compare(CompareOperator::Gt)),
        DFOperator::GtEq => Some(BinaryOperator::Compare(CompareOperator::Gte)),
        DFOperator::And => Some(BinaryOperator::Boolean(BooleanOperator::And)),
        DFOperator::Or => Some(BinaryOperator::Boolean(BooleanOperator::Or)),
        DFOperator::Plus => Some(BinaryOperator::Numeric(NumericOperator::Add)),
        DFOperator::Minus => Some(BinaryOperator::Numeric(NumericOperator::Sub)),
        DFOperator::Multiply => Some(BinaryOperator::Numeric(NumericOperator::Mul)),
        DFOperator::Divide => Some(BinaryOperator::Numeric(NumericOperator::Div)),
        DFOperator::IsDistinctFrom
        | DFOperator::IsNotDistinctFrom
        | DFOperator::RegexMatch
        | DFOperator::RegexIMatch
        | DFOperator::RegexNotMatch
        | DFOperator::RegexNotIMatch
        | DFOperator::LikeMatch
        | DFOperator::ILikeMatch
        | DFOperator::NotLikeMatch
        | DFOperator::NotILikeMatch
        | DFOperator::BitwiseAnd
        | DFOperator::BitwiseOr
        | DFOperator::BitwiseXor
        | DFOperator::BitwiseShiftRight
        | DFOperator::BitwiseShiftLeft
        | DFOperator::StringConcat
        | DFOperator::AtArrow
        | DFOperator::ArrowAt
        | DFOperator::Modulo
        | DFOperator::Arrow
        | DFOperator::LongArrow
        | DFOperator::HashArrow
        | DFOperator::HashLongArrow
        | DFOperator::AtAt
        | DFOperator::IntegerDivide
        | DFOperator::HashMinus
        | DFOperator::AtQuestion
        | DFOperator::Question
        | DFOperator::QuestionAnd
        | DFOperator::QuestionPipe
        | DFOperator::Colon => None,
    }
}

/// Returns whether DataFusion compares the bits of the floats in operands of these types.
///
/// DataFusion replaces `-0.0` with `+0.0` in float arrays and scalars, then compares in total
/// order. This is [`DATAFUSION_MODE`]. DataFusion does not replace the zeros in the values of a
/// dictionary or of a run-end encoded array, so it compares the bits of two such operands. A
/// comparison in [`DATAFUSION_MODE`] gives the same result only for a constant that is not a
/// zero. A comparison of one such operand with a plain float has no Vortex mode, and stays in
/// DataFusion.
fn compares_float_bits(left: &DataType, right: &DataType) -> Conversion<bool> {
    fn is_encoded_float(data_type: &DataType, encoded: bool) -> bool {
        match data_type {
            DataType::Dictionary(_, values) => is_encoded_float(values, true),
            DataType::RunEndEncoded(_, values) => is_encoded_float(values.data_type(), true),
            other => encoded && other.is_floating(),
        }
    }

    match (
        is_encoded_float(left, false),
        is_encoded_float(right, false),
    ) {
        (false, false) => Ok(false),
        (true, true) => Ok(true),
        (true, false) | (false, true) => Err(Unconverted::Unsupported),
    }
}

fn supported_data_types(dt: &DataType) -> bool {
    use DataType::*;

    // For dictionary and run-end encoded types, check if the value type is supported. Arrow's
    // comparison kernels only unwrap run-end encoding as the outermost layer.
    match dt {
        Dictionary(_, value_type) => {
            return !matches!(value_type.as_ref(), RunEndEncoded(..))
                && supported_data_types(value_type.as_ref());
        }
        RunEndEncoded(_, values) => {
            return !matches!(values.data_type(), RunEndEncoded(..))
                && supported_data_types(values.data_type());
        }
        _ => {}
    }

    let is_supported = dt.is_null()
        || dt.is_numeric()
        || dt.is_binary()
        || dt.is_string()
        || matches!(
            dt,
            Boolean | Date32 | Date64 | Timestamp(_, _) | Time32(_) | Time64(_) | Duration(_)
        );

    if !is_supported {
        tracing::debug!("DataFusion data type {dt:?} is not supported");
    }

    is_supported
}

/// Returns the list argument of an `array_length` call that can be rewritten to `list_length`:
/// the single-argument form `array_length(arr)` or the equivalent explicit first dimension
/// `array_length(arr, 1)`. Other dimensions are unsupported (`None`); other arities are errors.
fn array_length_input(scalar_fn: &ScalarFunctionExpr) -> DFResult<Option<&Arc<dyn PhysicalExpr>>> {
    match scalar_fn.args() {
        [input] => Ok(Some(input)),
        [input, dimension]
            if dimension
                .downcast_ref::<df_expr::Literal>()
                .is_some_and(|literal| matches!(literal.value(), ScalarValue::Int64(Some(1)))) =>
        {
            Ok(Some(input))
        }
        [_, _] => Ok(None),
        _ => Err(exec_datafusion_err!(
            "array_length requires one or two arguments"
        )),
    }
}

#[cfg(test)]
mod tests;
