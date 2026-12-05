// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result;
use std::str::FromStr;

use tracing::debug;
use vortex::aggregate_fn::Accumulator;
use vortex::aggregate_fn::DynAccumulator;
use vortex::aggregate_fn::EmptyOptions as AggregateEmptyOptions;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::aggregate_fn::combined::PairOptions;
use vortex::aggregate_fn::fns::count::Count;
use vortex::aggregate_fn::fns::first::First;
use vortex::aggregate_fn::fns::max::Max;
use vortex::aggregate_fn::fns::mean::Mean;
use vortex::aggregate_fn::fns::min::Min;
use vortex::aggregate_fn::fns::sum_v2::SumV2;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::error::vortex_ensure_eq;
use vortex::expr::Expression;
use vortex::expr::ScalarFnExprExt;
use vortex::expr::and;
use vortex::expr::and_collect;
use vortex::expr::byte_length;
use vortex::expr::cast;
use vortex::expr::col;
use vortex::expr::convert_time_zone;
use vortex::expr::get_item;
use vortex::expr::in_list_of_with_mode;
use vortex::expr::is_not_null;
use vortex::expr::is_null;
use vortex::expr::list_length;
use vortex::expr::lit;
use vortex::expr::not;
use vortex::expr::or;
use vortex::expr::or_collect;
use vortex::expr::root;
use vortex::extension::datetime::AnyTemporal;
use vortex::extension::datetime::TemporalMetadata;
use vortex::functions::between::Between;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex::functions::like::Like;
use vortex::functions::like::LikeOptions;
use vortex::layout::layouts::row_idx::row_idx;
use vortex::scalar::Scalar;
use vortex::scalar_fn::EmptyOptions as ScalarEmptyOptions;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex_spatial::extension::LineString;
use vortex_spatial::extension::MultiLineString;
use vortex_spatial::extension::MultiPoint;
use vortex_spatial::extension::MultiPolygon;
use vortex_spatial::extension::Point;
use vortex_spatial::extension::Polygon;
use vortex_spatial::extension::WellKnownBinary;
use vortex_spatial::extension::native_geometry_scalar_from_wkb;
use vortex_spatial::scalar_fn::contains::SpatialContains;
use vortex_spatial::scalar_fn::distance::SpatialDistance;
use vortex_spatial::scalar_fn::intersects::SpatialIntersects;

use crate::SESSION;
use crate::convert::compare::between_with_mode;
use crate::convert::compare::compare;
use crate::convert::compare::compare_mode;
use crate::convert::dtype::FromLogicalType;
use crate::convert::table_filter::dynamic_filter_expr;
use crate::cpp::DUCKDB_TYPE;
use crate::cpp::DUCKDB_VX_EXPR_TYPE;
use crate::duckdb;
use crate::duckdb::BoundFunction;
use crate::duckdb::BoundOperator;
use crate::duckdb::ExpressionClass;
use crate::duckdb::ExpressionClass::BoundBetween;
use crate::duckdb::ExpressionClass::BoundCast;
use crate::duckdb::ExpressionClass::BoundColumnRef;
use crate::duckdb::ExpressionClass::BoundComparison;
use crate::duckdb::ExpressionClass::BoundConjunction;
use crate::duckdb::ExpressionClass::BoundConstant;
use crate::duckdb::ExpressionClass::BoundRef;
use crate::duckdb::ExpressionRef;
use crate::duckdb::ExtractedValue;
use crate::projection::DuckdbField;

fn from_bound_str(value: &ExpressionRef) -> Option<String> {
    let BoundConstant(constant) = value.as_class()? else {
        return None;
    };
    match constant.value.extract() {
        ExtractedValue::Varchar(string) => Some(string.as_str().to_owned()),
        _ => None,
    }
}

/// The constant pattern of a `contains`/`prefix`/`suffix` call over a string.
fn string_matcher_pattern(children: &[&ExpressionRef]) -> Option<String> {
    match children {
        [value, pattern]
            if value.return_type().as_type_id() == DUCKDB_TYPE::DUCKDB_TYPE_VARCHAR =>
        {
            from_bound_str(pattern)
        }
        _ => None,
    }
}

/// Escape each of `chars` in `pattern` with `\`, the escape character of Vortex LIKE.
fn escape_like(pattern: &str, chars: &[char]) -> String {
    let mut escaped = String::with_capacity(pattern.len());
    for c in pattern.chars() {
        if chars.contains(&c) {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// Whether the expression's return type is a `LIST` or fixed-size `ARRAY`.
fn returns_a_list(expr: &ExpressionRef) -> bool {
    matches!(
        expr.return_type().as_type_id(),
        DUCKDB_TYPE::DUCKDB_TYPE_LIST | DUCKDB_TYPE::DUCKDB_TYPE_ARRAY
    )
}

/// Struct field table filters skip `can_push_expression`, so fail rather than drop them.
fn unsupported_struct_access(ctx: ConvertCtx<'_>, what: &str) -> VortexResult<Option<Expression>> {
    if ctx.col_sub.is_some() {
        vortex_bail!("{what} is not supported");
    }
    Ok(None)
}

/// Wrap `expr` in `list_length`. Since vortex `list_length` returns u64 but duckdb equivalents
/// return i64, we must cast as well.
fn build_list_length(expr: Expression, nullability: Nullability) -> Expression {
    cast(list_length(expr), DType::Primitive(PType::I64, nullability))
}

/// Read an `f64` from a constant expression (the `ST_DWithin` radius); `None` for non-constants.
fn from_bound_f64(value: &ExpressionRef) -> VortexResult<Option<f64>> {
    match value.as_class().vortex_expect("unknown class") {
        BoundConstant(constant) => Ok(Some(f64::try_from(&Scalar::try_from(constant.value)?)?)),
        _ => Ok(None),
    }
}

/// Context threaded through expression conversion.
#[derive(Clone, Copy)]
struct ConvertCtx<'a> {
    /// Substituted for `BoundRef` references when converting scan-scoped table filters.
    col_sub: Option<&'a Expression>,
    /// The scan's fields, when known.
    fields: Option<&'a [DuckdbField]>,
    /// The dtype of the scan scope that converted expressions bind against.
    scope_dtype: &'a DType,
}

/// Normalizes a zoned timestamp expression whose time zone is not `"UTC"` to `"UTC"`.
///
/// Exporting a zoned Vortex timestamp to DuckDB erases its per-column time zone because DuckDB's
/// `TIMESTAMPTZ` and `TIMESTAMP_TZ_NS` store zone-less UTC instants, so DuckDB constants and
/// dynamic filter values always convert to `"UTC"`. Wrapping non-UTC zoned column references with
/// [`convert_time_zone`] mirrors that erasure on the filter side so pushed comparisons, `IN` lists,
/// and dynamic filters bind in `"UTC"`.
pub(super) fn normalize_time_zone(expr: Expression, scope_dtype: &DType) -> Expression {
    let Ok(dtype) = expr.return_dtype(scope_dtype) else {
        return expr;
    };

    let Some(TemporalMetadata::Timestamp(_, Some(tz))) = dtype
        .as_extension_opt()
        .and_then(|ext| ext.metadata_opt::<AnyTemporal>())
    else {
        return expr;
    };

    if tz.as_ref() == "UTC" {
        return expr;
    }

    convert_time_zone(expr, "UTC")
}

/// Whether `name` is a non-nullable native geometry column of the scan. The pushed spatial kernels
/// reject nullable operands and cannot evaluate `vortex.st.wkb` columns, which also surface to
/// DuckDB as `GEOMETRY`.
fn is_native_spatial_column(fields: Option<&[DuckdbField]>, name: &str) -> bool {
    fields
        .into_iter()
        .flatten()
        .filter(|field| field.name == name && !field.dtype.is_nullable())
        .any(|field| match field.dtype.as_extension_opt() {
            Some(ext) => {
                ext.is::<Point>()
                    || ext.is::<LineString>()
                    || ext.is::<MultiPoint>()
                    || ext.is::<Polygon>()
                    || ext.is::<MultiLineString>()
                    || ext.is::<MultiPolygon>()
            }
            None => false,
        })
}

/// Lower a spatial operand: a `GEOMETRY` literal arrives as WKB, decoded once to its native type so the
/// pushed `SpatialDistance` stays native; a column must be native geometry. `None` skips the push.
fn spatial_operand(value: &ExpressionRef, ctx: ConvertCtx<'_>) -> VortexResult<Option<Expression>> {
    match value.as_class() {
        Some(BoundConstant(constant)) => {
            let scalar = Scalar::try_from(constant.value)?;
            let DType::Extension(ext_dtype) = scalar.dtype() else {
                return Ok(None);
            };
            let Some(wkb_metadata) = ext_dtype.metadata_opt::<WellKnownBinary>() else {
                return Ok(None);
            };
            let Some(value) = scalar.value() else {
                return Ok(None);
            };
            let bytes = value.as_binary().as_slice();
            Ok(native_geometry_scalar_from_wkb(bytes, wkb_metadata.get_crs(), &SESSION)?.map(lit))
        }
        Some(BoundColumnRef(col_ref))
            if is_native_spatial_column(ctx.fields, col_ref.name.as_ref()) =>
        {
            try_from_expression_inner(value, ctx)
        }
        _ => Ok(None),
    }
}

/// Lower all geometry operands of a spatial function. Returns `None`, skipping the push, when any
/// operand is neither a constant geometry nor a native geometry column.
fn spatial_operands(
    children: &[&ExpressionRef],
    ctx: ConvertCtx<'_>,
) -> VortexResult<Option<Vec<Expression>>> {
    children
        .iter()
        .map(|child| spatial_operand(child, ctx))
        .collect()
}

/// Lower spatial UDFs to native Vortex spatial operations so the work runs in the scan. `None` otherwise.
fn try_from_spatial_function(
    name: &str,
    func: &BoundFunction,
    ctx: ConvertCtx<'_>,
) -> VortexResult<Option<Expression>> {
    let children: Vec<_> = func.children().collect();
    let expr = match name.to_ascii_lowercase().as_str() {
        // DuckDB's spatial extension folds the radius of `ST_DWithin` into bind data; the override
        // (cpp/spatial_overrides.cpp) keeps it visible here as `children[2]`.
        "st_dwithin" => {
            if children.len() != 3 {
                return Ok(None);
            }
            let Some(operands) = spatial_operands(&children[..2], ctx)? else {
                return Ok(None);
            };
            // A non-constant radius is left for DuckDB to evaluate.
            let Some(distance) = from_bound_f64(children[2])? else {
                return Ok(None);
            };
            let spatial_distance = SpatialDistance.new_expr(ScalarEmptyOptions, operands);
            Compare.new_expr(
                CompareOperator::Lte.into(),
                [spatial_distance, lit(distance)],
            )
        }
        "st_distance" => {
            if children.len() != 2 {
                return Ok(None);
            }
            let Some(operands) = spatial_operands(&children, ctx)? else {
                return Ok(None);
            };
            SpatialDistance.new_expr(ScalarEmptyOptions, operands)
        }
        "st_intersects" => {
            if children.len() != 2 {
                return Ok(None);
            }
            let Some(operands) = spatial_operands(&children, ctx)? else {
                return Ok(None);
            };
            SpatialIntersects.new_expr(ScalarEmptyOptions, operands)
        }
        containment @ ("st_contains" | "st_within") => {
            if children.len() != 2 {
                return Ok(None);
            }
            let Some(mut operands) = spatial_operands(&children, ctx)? else {
                return Ok(None);
            };
            // `st_within(a, b)` is `st_contains(b, a)`; both lower to the contains kernel.
            if containment == "st_within" {
                operands.swap(0, 1);
            }
            SpatialContains.new_expr(ScalarEmptyOptions, operands)
        }
        _ => return Ok(None),
    };

    Ok(Some(expr))
}

fn try_from_bound_function(
    func: &BoundFunction,
    ctx: ConvertCtx<'_>,
) -> VortexResult<Option<Expression>> {
    if let Some(child) = func.optional() {
        return try_from_expression_inner(child, ctx).or_else(|_| Ok(None));
    };
    if let Some(dynamic) = func.dynamic() {
        let children: Vec<_> = func.children().collect();
        vortex_ensure_eq!(children.len(), 1);
        let dtype = DType::from_logical_type(children[0].return_type(), Nullability::Nullable)?;
        let Some(child) = try_from_expression_inner(children[0], ctx)? else {
            return Ok(None);
        };
        return Ok(Some(dynamic_filter_expr(dynamic, dtype, child)?));
    }

    let expr = match func.scalar_function.name() {
        "strlen" => {
            let children: Vec<_> = func.children().collect();
            vortex_ensure_eq!(children.len(), 1);
            let Some(col) = try_from_expression_inner(children[0], ctx)? else {
                return Ok(None);
            };
            let col = byte_length(col);
            // byte_length returns u64, strlen expects i64.
            // At this point we don't know column's dtype so we ultimately
            // set it to be nullable.
            let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
            cast(col, dtype)
        }
        "struct_extract" => {
            let children: Vec<_> = func.children().collect();
            vortex_ensure_eq!(children.len(), 2);
            let Some(child) = try_from_expression_inner(children[0], ctx)? else {
                return Ok(None);
            };
            let Some(field) = from_bound_str(children[1]) else {
                return unsupported_struct_access(ctx, "struct_extract with a non-string key");
            };
            normalize_time_zone(get_item(field, child), ctx.scope_dtype)
        }
        "struct_extract_at" => return unsupported_struct_access(ctx, "struct_extract_at"),
        like @ ("~~" | "!~~") => {
            let children: Vec<_> = func.children().collect();
            vortex_ensure_eq!(children.len(), 2);
            let Some(pattern) = from_bound_str(children[1]) else {
                return Ok(None);
            };
            let Some(string) = try_from_expression_inner(children[0], ctx)? else {
                return Ok(None);
            };
            let opts = LikeOptions {
                negated: like == "!~~",
                case_insensitive: false,
            };
            Like.new_expr(opts, [string, lit(escape_like(&pattern, &['\\']))])
        }
        matchers @ ("contains" | "prefix" | "suffix") => {
            let children: Vec<_> = func.children().collect();
            let Some(pattern) = string_matcher_pattern(&children) else {
                return Ok(None);
            };
            let Some(value) = try_from_expression_inner(children[0], ctx)? else {
                return Ok(None);
            };
            let pattern = escape_like(&pattern, &['%', '_', '\\']);
            let pattern = match matchers {
                "contains" => format!("%{pattern}%"),
                "prefix" => format!("{pattern}%"),
                "suffix" => format!("%{pattern}"),
                _ => unreachable!(),
            };
            Like.new_expr(LikeOptions::default(), [value, lit(pattern)])
        }
        "array_length" => {
            let children = func.children().collect::<Vec<_>>();
            // Only accept array_length(expr) rather than array_length(expr, dim).
            if children.len() != 1 {
                return Ok(None);
            }
            let Some(col) = try_from_expression_inner(children[0], ctx)? else {
                return Ok(None);
            };

            // We don't know the column's nullability here
            build_list_length(col, Nullability::Nullable)
        }
        // len/length semantics depend on the return type of underlying expr.
        "len" | "length" => {
            let children: Vec<_> = func.children().collect();
            vortex_ensure_eq!(children.len(), 1);
            let child = children[0];

            if returns_a_list(child) {
                let Some(col) = try_from_expression_inner(child, ctx)? else {
                    return Ok(None);
                };

                // We don't know the column's nullability here
                let list_len_expr = build_list_length(col, Nullability::Nullable);
                return Ok(Some(list_len_expr));
            } else {
                return Ok(None);
            }
        }
        name => return try_from_spatial_function(name, func, ctx),
    };

    Ok(Some(expr))
}

pub fn try_from_bound_expression(
    value: &ExpressionRef,
    fields: &[DuckdbField],
    scope_dtype: &DType,
) -> VortexResult<Option<Expression>> {
    try_from_expression_inner(
        value,
        ConvertCtx {
            col_sub: None,
            fields: Some(fields),
            scope_dtype,
        },
    )
}

pub(super) fn try_from_bound_expression_with_col_sub(
    value: &ExpressionRef,
    col_sub: &Expression,
    scope_dtype: &DType,
) -> VortexResult<Option<Expression>> {
    // No fields: scan-time table filters never carry spatial functions, because
    // `can_push_expression` refuses them.
    try_from_expression_inner(
        value,
        ConvertCtx {
            col_sub: Some(col_sub),
            fields: None,
            scope_dtype,
        },
    )
}

fn is_supported_length_alias(func: &BoundFunction) -> bool {
    let children: Vec<_> = func.children().collect();
    children.len() == 1 && returns_a_list(children[0])
}

/// Lower `IS NOT DISTINCT FROM`, which unlike `=` is never NULL.
///
/// The equality compares operands of `dtype` with the float semantics of DuckDB.
fn not_distinct_from(dtype: &DType, left: Expression, right: Expression) -> Expression {
    // TODO(ayush): use NULL-safe equality once `eq` has a mode for it.
    let both_null = and(is_null(left.clone()), is_null(right.clone()));
    let both_equal = and(
        and(is_not_null(left.clone()), is_not_null(right.clone())),
        compare(CompareOperator::Eq, dtype, left, right),
    );
    or(both_null, both_equal)
}

// DuckDB can truncate a timestamp from nanoseconds to microseconds. Vortex requires an explicit
// rounding mode for that conversion, and this check has only the DuckDB types. DuckDB and Vortex
// also round casts from floats to integers differently.
// TODO(connor): Send extension literals from the DuckDB and DataFusion converters, and map
// truncating DuckDB casts to named functions, as the DataFusion converter does for timestamps
// (item RU3 of https://github.com/vortex-data/vortex/issues/11114).
fn can_push_cast(cast: &duckdb::BoundCast<'_>, target: &duckdb::LogicalTypeRef) -> bool {
    !cast.is_try && target.is_primitive_integer() && cast.child.return_type().is_primitive_integer()
}

// Called before DuckDB turns a filter that pushdown_complex_filter declined into a
// table filter. Comparisons of a column or struct field with a constant are pushed
// without this check.
// As we support complex filter pushdown, Duckdb pushes expressions to Vortex.
// However, it doesn't know what type of expressions we can handle. Here we list
// all expressions that are guaranteed to be converted to Vortex expressions.
//
// Returning true removes the filter from DuckDB's plan, so try_from_table_filter
// must convert it.
//
// Example: we don't support substr() expression so we tell Duckdb we can't
// push it.
// Example: we support CAST but not TRY_CAST.
// Example: optional filters may fail to parse on our side (we return
// Ok(None)), so we don't allow pushing these.
pub fn can_push_expression(value: &ExpressionRef) -> bool {
    let Some(class) = value.as_class() else {
        return false;
    };
    match class {
        BoundColumnRef(_) => true,
        BoundConstant(_) => true,
        BoundCast(cast) => {
            can_push_cast(&cast, value.return_type()) && can_push_expression(cast.child)
        }
        BoundRef => true,
        BoundComparison(comp) => can_push_expression(comp.left) && can_push_expression(comp.right),
        BoundBetween(between) => {
            can_push_expression(between.input)
                && can_push_expression(between.lower)
                && can_push_expression(between.upper)
        }
        BoundConjunction(conj) => conj.children().all(can_push_expression),
        ExpressionClass::BoundFunction(func) => {
            let children: Vec<_> = func.children().collect();
            let supported = match func.scalar_function.name() {
                "~~" | "!~~" => children.len() == 2 && from_bound_str(children[1]).is_some(),
                "strlen" => true,
                "struct_extract" => children.len() == 2 && from_bound_str(children[1]).is_some(),
                "contains" | "prefix" | "suffix" => string_matcher_pattern(&children).is_some(),
                "array_length" => children.len() == 1,
                "len" | "length" => is_supported_length_alias(&func),
                // Spatial functions are absent on purpose: they push only via
                // `pushdown_complex_filter`, which has the scan's fields to verify the geometry
                // columns are native.
                _ => false,
            };
            supported && children.into_iter().all(can_push_expression)
        }
        ExpressionClass::BoundOperator(op) => {
            if matches!(
                op.op,
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_IN
                    | DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_NOT_IN
            ) {
                let mut children = op.children();
                return children.next().is_some_and(can_push_expression)
                    && children.all(|child| matches!(child.as_class(), Some(BoundConstant(_))));
            }
            if !matches!(
                op.op,
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_NOT
                    | DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NULL
                    | DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NOT_NULL
            ) {
                return false;
            }
            op.children().all(can_push_expression)
        }
        ExpressionClass::BoundAggregate(_) => false,
    }
}

/// Applies `list_length` expression to a duckdb field
fn list_length_on_field(field: &DuckdbField) -> Expression {
    let col = get_item(field.name.as_str(), root());

    build_list_length(col, field.dtype.nullability())
}

pub fn try_from_projection_expression(
    value: &ExpressionRef,
    field: &DuckdbField,
) -> VortexResult<Option<Expression>> {
    let Some(class) = value.as_class() else {
        return Ok(None);
    };
    Ok(match class {
        ExpressionClass::BoundFunction(func) => {
            match func.scalar_function.name() {
                "strlen" => {
                    let col = byte_length(get_item(field.name.as_str(), root()));
                    // byte_length returns u64, strlen expects i64
                    let dtype = DType::Primitive(PType::I64, field.dtype.nullability());
                    let col = cast(col, dtype);
                    Some(col)
                }
                "array_length" => {
                    // Only accept array_length(expr) rather than array_length(expr, dim).
                    (func.children().count() == 1).then(|| list_length_on_field(field))
                }
                // len/length have different semantics depending on field dtype.
                "len" | "length" => {
                    matches!(field.dtype, DType::List(..) | DType::FixedSizeList(..))
                        .then(|| list_length_on_field(field))
                }
                _ => None,
            }
        }
        BoundCast(c) => {
            let target = value.return_type();
            if !can_push_cast(&c, target) {
                None
            } else {
                let dtype = DType::from_logical_type(target, field.dtype.nullability())?;
                let col = get_item(field.name.as_str(), root());
                Some(cast(col, dtype))
            }
        }
        _ => None,
    })
}

/// Aggregations we have pushed down in Vortex
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushedAggregate {
    Min,
    Max,
    Sum,
    Mean,
    // Also used for ANY_VALUE() which is allowed by definition
    First,
    // Valid values in column
    Count,
}

impl Display for PushedAggregate {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            PushedAggregate::Min => f.write_str("min"),
            PushedAggregate::Max => f.write_str("max"),
            PushedAggregate::Sum => f.write_str("sum"),
            PushedAggregate::Mean => f.write_str("mean"),
            PushedAggregate::First => f.write_str("first"),
            PushedAggregate::Count => f.write_str("count"),
        }
    }
}

impl FromStr for PushedAggregate {
    type Err = VortexError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Ok(match s {
            "min" => PushedAggregate::Min,
            "max" => PushedAggregate::Max,
            "sum" => PushedAggregate::Sum,
            "mean" => PushedAggregate::Mean,
            "first" => PushedAggregate::First,
            "count" => PushedAggregate::Count,
            _ => vortex_bail!("unknown pushed aggregate: {s}"),
        })
    }
}

impl PushedAggregate {
    pub fn build(self, dtype: DType) -> VortexResult<Box<dyn DynAccumulator>> {
        let opts = if dtype.is_float() {
            // duckdb treats nan as a real value, vortex defaults skip nans
            NumericalAggregateOpts::include_nans()
        } else {
            NumericalAggregateOpts::default()
        };
        Ok(match self {
            Self::Min => Box::new(Accumulator::try_new(Min, opts, dtype)?),
            Self::Max => Box::new(Accumulator::try_new(Max, opts, dtype)?),
            Self::Sum => Box::new(Accumulator::try_new(SumV2, opts, dtype)?),
            Self::Mean => Box::new(Accumulator::try_new(
                Mean::combined(),
                PairOptions(opts, opts),
                dtype,
            )?),
            Self::First => Box::new(Accumulator::try_new(First, AggregateEmptyOptions, dtype)?),
            Self::Count => Box::new(Accumulator::try_new(Count, opts, dtype)?),
        })
    }
}

/// Check if this is an aggregate function we can handle in Vortex
pub fn try_from_projection_aggregate(
    expr: &ExpressionRef,
) -> VortexResult<Option<PushedAggregate>> {
    let Some(expr) = expr.as_class() else {
        return Ok(None);
    };
    let ExpressionClass::BoundAggregate(agg) = expr else {
        return Ok(None);
    };
    Ok(Some(match agg.aggregate_function.name() {
        "min" => PushedAggregate::Min,
        "max" => PushedAggregate::Max,
        "sum" | "sum_no_overflow" => PushedAggregate::Sum,
        "avg" | "mean" => PushedAggregate::Mean,
        "first" | "any_value" => PushedAggregate::First,
        "count" => PushedAggregate::Count,
        _ => return Ok(None),
    }))
}

// If you want to add support for other expressions, also change
// can_push_expression
fn try_from_expression_inner(
    value: &ExpressionRef,
    ctx: ConvertCtx<'_>,
) -> VortexResult<Option<Expression>> {
    let Some(class) = value.as_class() else {
        debug!(
            class_id = ?value.as_class_id(),
            "unknown expression class id"
        );
        return Ok(None);
    };
    Ok(Some(match class {
        BoundRef => {
            let Some(col) = ctx.col_sub else {
                vortex_bail!("BoundRef requested but no column supplied");
            };
            col.clone()
        }
        BoundColumnRef(col_ref) => {
            let name = col_ref.name.as_ref();
            if name == "file_row_number" {
                return Ok(Some(row_idx()));
            }

            // Duckdb generates some columns (e.g. hive partitions) after we
            // load file data, so filters on these columns can't be evaluated
            if ctx
                .fields
                .is_some_and(|fields| !fields.iter().any(|field| field.name == name))
            {
                return Ok(None);
            }
            normalize_time_zone(col(name), ctx.scope_dtype)
        }
        BoundConstant(const_) => lit(Scalar::try_from(const_.value)?),
        BoundComparison(comparison) => {
            let dtype = operand_dtype(comparison.left);

            let Some(left) = try_from_expression_inner(comparison.left, ctx)? else {
                return Ok(None);
            };
            let Some(right) = try_from_expression_inner(comparison.right, ctx)? else {
                return Ok(None);
            };

            match comparison.op {
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_NOT_DISTINCT_FROM => {
                    not_distinct_from(&dtype, left, right)
                }
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_DISTINCT_FROM => {
                    not(not_distinct_from(&dtype, left, right))
                }
                op => compare(CompareOperator::try_from(op)?, &dtype, left, right),
            }
        }
        BoundBetween(between) => return try_from_between(&between, ctx),
        ExpressionClass::BoundOperator(operator) => match operator.op {
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_NOT
            | DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NULL
            | DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NOT_NULL => {
                let children: Vec<_> = operator.children().collect();
                vortex_ensure_eq!(children.len(), 1);
                let Some(child) = try_from_expression_inner(children[0], ctx)? else {
                    return Ok(None);
                };
                match operator.op {
                    DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_NOT => not(child),
                    DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NULL => is_null(child),
                    DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_OPERATOR_IS_NOT_NULL => {
                        is_not_null(child)
                    }
                    _ => unreachable!(),
                }
            }
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_IN => {
                return try_from_compare_in(operator, ctx, false);
            }
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_NOT_IN => {
                return try_from_compare_in(operator, ctx, true);
            }
            _ => {
                debug!(op=?operator.op, "cannot push down operator");
                return Ok(None);
            }
        },
        ExpressionClass::BoundFunction(func) => {
            return try_from_bound_function(&func, ctx);
        }
        BoundCast(cast_inner) => {
            let target = value.return_type();
            if !can_push_cast(&cast_inner, target) {
                return Ok(None);
            }
            let Some(child) = try_from_expression_inner(cast_inner.child, ctx)? else {
                return Ok(None);
            };
            // We don't know the column's nullability here
            let dtype = DType::from_logical_type(target, Nullability::Nullable)?;
            cast(child, dtype)
        }
        BoundConjunction(conj) => {
            let Some(children) = conj
                .children()
                .map(|c| try_from_expression_inner(c, ctx))
                .collect::<VortexResult<Option<Vec<_>>>>()?
            else {
                return Ok(None);
            };
            match conj.op {
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_CONJUNCTION_AND => {
                    and_collect(children).vortex_expect("cannot be empty")
                }
                DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_CONJUNCTION_OR => {
                    or_collect(children).vortex_expect("cannot be empty")
                }
                _ => {
                    vortex_bail!("unexpected operator {:?} in bound conjunction", conj.op)
                }
            }
        }
        ExpressionClass::BoundAggregate(_) => return Ok(None),
    }))
}

/// Returns the dtype of a comparison operand, or [`DType::Null`] when it has no Vortex dtype. The
/// dtype only selects the float semantics of the comparison.
fn operand_dtype(operand: &ExpressionRef) -> DType {
    DType::from_logical_type(operand.return_type(), Nullability::Nullable).unwrap_or(DType::Null)
}

fn try_from_between(
    between: &duckdb::BoundBetween<'_>,
    ctx: ConvertCtx<'_>,
) -> VortexResult<Option<Expression>> {
    let Some(array) = try_from_expression_inner(between.input, ctx)? else {
        return Ok(None);
    };
    let Some(lower) = try_from_expression_inner(between.lower, ctx)? else {
        return Ok(None);
    };
    let Some(upper) = try_from_expression_inner(between.upper, ctx)? else {
        return Ok(None);
    };

    let dtype = operand_dtype(between.input);
    let mode = compare_mode(&dtype);
    if !mode.is_total_order() {
        return Ok(Some(between_with_mode(
            mode,
            array,
            lower,
            between.lower_inclusive,
            upper,
            between.upper_inclusive,
        )));
    }

    let strict = |inclusive: bool| {
        if inclusive {
            StrictComparison::NonStrict
        } else {
            StrictComparison::Strict
        }
    };

    Ok(Some(Between.new_expr(
        BetweenOptions {
            lower_strict: strict(between.lower_inclusive),
            upper_strict: strict(between.upper_inclusive),
        },
        [array, lower, upper],
    )))
}

fn try_from_compare_in(
    operator: BoundOperator,
    ctx: ConvertCtx<'_>,
    not_in: bool,
) -> VortexResult<Option<Expression>> {
    // First child is element, rest form the list.
    let children: Vec<_> = operator.children().collect();
    assert!(children.len() >= 2);
    let Some(element) = try_from_expression_inner(children[0], ctx)? else {
        return Ok(None);
    };

    let Some(list_elements) = children
        .iter()
        .skip(1)
        .map(|c| {
            let Some(value) = try_from_expression_inner(c, ctx)? else {
                return Ok(None);
            };
            Ok(value.as_opt::<Literal>().cloned())
        })
        .collect::<VortexResult<Option<Vec<_>>>>()?
    else {
        return Ok(None);
    };
    let element_dtype = list_elements[0].dtype().clone();
    let mode = compare_mode(&element_dtype);
    let expr = in_list_of_with_mode(element, element_dtype, list_elements, mode)?;
    Ok(Some(if not_in { not(expr) } else { expr }))
}

impl TryFrom<DUCKDB_VX_EXPR_TYPE> for CompareOperator {
    type Error = VortexError;

    fn try_from(value: DUCKDB_VX_EXPR_TYPE) -> VortexResult<Self> {
        Ok(match value {
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_INVALID => {
                vortex_bail!("invalid expression")
            }
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_EQUAL => CompareOperator::Eq,
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_NOTEQUAL => CompareOperator::NotEq,
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_LESSTHAN => CompareOperator::Lt,
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_GREATERTHAN => CompareOperator::Gt,
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_LESSTHANOREQUALTO => {
                CompareOperator::Lte
            }
            DUCKDB_VX_EXPR_TYPE::DUCKDB_VX_EXPR_TYPE_COMPARE_GREATERTHANOREQUALTO => {
                CompareOperator::Gte
            }
            _ => vortex_bail!("cannot convert {:?}", value),
        })
    }
}
