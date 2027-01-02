// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Recognition and construction of each supported expression.

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::exec_datafusion_err;
use datafusion_common::format::DEFAULT_FORMAT_OPTIONS;
use datafusion_expr::Operator as DFOperator;
use datafusion_expr::ScalarUDFImpl;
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
use datafusion_physical_expr::HigherOrderFunctionExpr;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_plan::expressions as df_expr;
use itertools::Itertools;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::dtype::DType;
use vortex::dtype::FieldName;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::StructFields;
use vortex::error::VortexExpect;
use vortex::error::vortex_panic;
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
use vortex_arrow::ArrowSessionExt;

use super::BuiltInConverter;
use super::Child;
use super::ConversionStep;
use super::Convertible;
use super::ConvertibleCtx;
use super::ConvertibleFixedArity;
use super::convert_children;
use crate::convert::exprs::column_field;
use crate::convert::exprs::is_infallible;
use crate::row_index::RowIndex;

type Ctx<'a> = ConvertibleCtx<'a>;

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

macro_rules! built_in_rules {
    ($dispatch:ident) => {
        $dispatch! {
            ConvertRowIndex,
            ConvertBinary,
            ConvertColumn,
            ConvertLambdaVariable,
            ConvertLiteral,
            ConvertCast,
            ConvertTryCast,
            ConvertNot,
            ConvertIsNull,
            ConvertIsNotNull,
            ConvertLike,
            ConvertInList,
            ConvertGetField,
            ConvertOctetLength,
            ConvertArrayLength,
            ConvertLower,
            ConvertStrpos,
            ConvertContains,
            ConvertStartsWith,
            ConvertEndsWith,
            ConvertArraySum,
            ConvertTryVariantGet,
            ConvertArrayTransform,
            ConvertCase,
        }
    };
}

/// Recognize a node using the first matching built-in rule.
pub fn default_convert<'a>(
    expr: &'a PhysicalExprRef,
    ctx: &Ctx<'_>,
    type_hint: Option<&Field>,
) -> DFResult<Option<ConversionStep<'a>>> {
    macro_rules! dispatch {
        ($($rule:ident,)*) => {
            $(
                if let Some(step) = $rule::recognize(expr, ctx, type_hint)? {
                    return Ok(Some(step));
                }
            )*
        };
    }

    built_in_rules!(dispatch);
    Ok(None)
}

/// Convert a node with the built-in rules and the caller's recursion.
///
/// Inputs borrow from `expr`, and construction state stays on the stack.
/// Each child is passed to `recur` with its own context.
pub fn default_convert_recursive<'a>(
    expr: &'a PhysicalExprRef,
    ctx: &Ctx<'_>,
    type_hint: Option<&Field>,
    mut recur: impl FnMut(
        &'a PhysicalExprRef,
        &ConvertibleCtx<'_>,
        Option<&Field>,
    ) -> DFResult<Option<Expression>>,
) -> DFResult<Option<Expression>> {
    macro_rules! dispatch {
        ($($rule:ident,)*) => {
            $(
                if let Some((children, state)) = $rule::recognize_builtin(expr, ctx, type_hint)? {
                    return match convert_children(&children, ctx, &mut recur)? {
                        Some(children) => state.construct(children, ctx),
                        None => Ok(None),
                    };
                }
            )*
        };
    }

    built_in_rules!(dispatch);
    Ok(None)
}

/// Convert a DataFusion row index to the native Vortex row index expression.
pub struct ConvertRowIndex;

impl<'a> ConvertibleFixedArity<'a> for ConvertRowIndex {
    type DF = RowIndex;
    type Children = [Expression; 0];

    fn convert_fixed(
        _expr: &'a Self::DF,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        Ok(Some((Vec::new(), Self)))
    }

    fn construct_fixed(self, []: [Expression; 0], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(row_idx::row_idx()))
    }
}

/// Matching and construction state used by [`ConvertBinary`].
pub struct ConvertBinary {
    operator: BinaryOperator,
    bitwise_floats: bool,
    left: Option<(df_expr::Literal, FieldRef)>,
    right: Option<(df_expr::Literal, FieldRef)>,
}

impl<'a> BuiltInConverter<'a> for ConvertBinary {
    type DF = df_expr::BinaryExpr;

    fn convert(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some(operator) = try_operator_from_df(expr.op()) else {
            return Ok(None);
        };
        let left_type = expr.left().data_type(ctx.schema)?;
        let right_type = expr.right().data_type(ctx.schema)?;
        let Some(bitwise_floats) = compares_float_bits(&left_type, &right_type) else {
            return Ok(None);
        };

        if matches!(operator, BinaryOperator::Boolean(_))
            && !(left_type == DataType::Boolean && right_type == DataType::Boolean)
        {
            return Err(exec_datafusion_err!(
                "Boolean operator requires Boolean operands: {expr}"
            ));
        }

        if !supported_data_types(&left_type) || !supported_data_types(&right_type) {
            return Ok(None);
        }

        // Vortex numeric arithmetic always checks for integer overflow. DataFusion's `+`, `-`,
        // and `*` wrap on integer overflow unless `fail_on_overflow` is enabled; decline
        // wrapping integer arithmetic so DataFusion evaluates it with wrapping semantics.
        if matches!(
            operator,
            BinaryOperator::Numeric(
                NumericOperator::Add | NumericOperator::Sub | NumericOperator::Mul
            )
        ) && (is_integer_data_type(&left_type) || is_integer_data_type(&right_type))
            && !binary_fails_on_overflow(expr)
        {
            return Ok(None);
        }

        if !matches!(operator, BinaryOperator::Compare(_)) {
            let children = vec![Child::new(expr.left()), Child::new(expr.right())];
            let convertible = ConvertBinary {
                operator,
                bitwise_floats,
                left: None,
                right: None,
            };
            return Ok(Some((children, convertible)));
        }

        let left_lit = recognize_literal(expr.left(), expr.right(), ctx.schema)?;
        let right_lit = recognize_literal(expr.right(), expr.left(), ctx.schema)?;

        let (children, left, right) = match (left_lit, right_lit) {
            (Some(_), Some(_)) => {
                vortex_panic!("Both binary operands cannot inherit extension metadata")
            }
            (Some(left), None) => (vec![Child::new(expr.right())], Some(left), None),
            (None, Some(right)) => (vec![Child::new(expr.left())], None, Some(right)),
            (None, None) => (
                vec![Child::new(expr.left()), Child::new(expr.right())],
                None,
                None,
            ),
        };

        let convertible = ConvertBinary {
            operator,
            bitwise_floats,
            left,
            right,
        };
        Ok(Some((children, convertible)))
    }

    fn construct(self, children: Vec<Expression>, ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self {
            operator,
            bitwise_floats,
            left,
            right,
        } = self;

        let n = children.len();
        let (left, right) = match (left, right) {
            (None, None) => {
                let Ok([left, right]) = <[_; 2]>::try_from(children) else {
                    return Err(exec_datafusion_err!(
                        "Wrong number of converted binary operands: {n}"
                    ));
                };
                (left, right)
            }
            (None, Some(right)) => {
                let Ok([left]) = <[_; 1]>::try_from(children) else {
                    return Err(exec_datafusion_err!(
                        "Wrong number of converted binary operands: {n}"
                    ));
                };
                let Some(right) = ctx.import_literal(&right.0, Some(&right.1))? else {
                    return Ok(None);
                };
                let right = lit(right);
                (left, right)
            }
            (Some(left), None) => {
                let Ok([right]) = <[_; 1]>::try_from(children) else {
                    return Err(exec_datafusion_err!(
                        "Wrong number of converted binary operands: {n}"
                    ));
                };
                let Some(left) = ctx.import_literal(&left.0, Some(&left.1))? else {
                    return Ok(None);
                };
                let left = lit(left);
                (left, right)
            }
            (Some(_), Some(_)) => {
                vortex_panic!("Both binary operands cannot inherit extension metadata")
            }
        };

        // DataFusion may evaluate the RHS only on rows selected by the LHS.
        if matches!(operator, BinaryOperator::Boolean(_))
            && !(is_infallible(&left) && is_infallible(&right))
        {
            return Ok(None);
        }
        let Some(dtype) = ctx.node_dtype(&left)? else {
            return Ok(None);
        };
        let Some(right_dtype) = ctx.node_dtype(&right)? else {
            return Ok(None);
        };
        if !dtype.eq_ignore_nullability(&right_dtype) {
            return Ok(None);
        }

        Ok(Some(match operator {
            BinaryOperator::Compare(operator) => {
                if bitwise_floats {
                    let constant = right
                        .as_opt::<Literal>()
                        .or_else(|| left.as_opt::<Literal>());
                    if !DATAFUSION_MODE.agrees_with_total_order(operator, &dtype, constant) {
                        return Ok(None);
                    }
                }
                compare_with_mode(operator, DATAFUSION_MODE, left, right)
            }
            operator => binary(operator, left, right),
        }))
    }
}

fn recognize_literal(
    expr: &PhysicalExprRef,
    other: &PhysicalExprRef,
    schema: &Schema,
) -> DFResult<Option<(df_expr::Literal, FieldRef)>> {
    if let Some(literal) = expr.downcast_ref::<df_expr::Literal>()
        && literal
            .return_field(schema)?
            .extension_type_name()
            .is_none()
    {
        let field = other.return_field(schema)?;
        if field.extension_type_name().is_some() {
            return Ok(Some((literal.clone(), field)));
        }
    }

    Ok(None)
}

/// Convert a DataFusion column reference.
pub struct ConvertColumn {
    name: FieldName,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertColumn {
    type DF = df_expr::Column;
    type Children = [Expression; 0];

    fn convert_fixed(
        expr: &'a df_expr::Column,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if ctx.scope.is_some() {
            return Ok(None);
        }
        let field = column_field(expr, ctx.schema)?;
        // DataFusion selects by index. A Vortex field lookup picks the first matching name.
        if ctx.schema.index_of(field.name()).ok() != Some(expr.index()) {
            return Ok(None);
        }
        let name = FieldName::from(field.name().as_str());
        Ok(Some((Vec::new(), Self { name })))
    }

    fn construct_fixed(self, []: [Expression; 0], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self { name } = self;
        Ok(Some(get_item(name, root())))
    }
}

/// Convert a lambda parameter reference within the supplied scope.
pub struct ConvertLambdaVariable<'a> {
    name: &'a str,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertLambdaVariable<'a> {
    type DF = df_expr::LambdaVariable;
    type Children = [Expression; 0];

    fn convert_fixed(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some(params) = ctx.scope else {
            return Ok(None);
        };
        if params.find(expr.name()).is_none() {
            return Ok(None);
        }
        let name = expr.name();
        Ok(Some((Vec::new(), Self { name })))
    }

    fn construct_fixed(self, []: [Expression; 0], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self { name } = self;
        Ok(Some(get_item(name, root())))
    }
}

/// Import a DataFusion literal through the session's Arrow plugins.
pub struct ConvertLiteral {
    scalar: Scalar,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertLiteral {
    type DF = df_expr::Literal;
    type Children = [Expression; 0];

    fn convert_fixed(
        expr: &'a Self::DF,
        ctx: &Ctx,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let scalar = ctx.import_literal(expr, type_hint)?;
        Ok(scalar.map(|scalar| (Vec::new(), Self { scalar })))
    }

    fn construct_fixed(self, []: [Expression; 0], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(lit(self.scalar)))
    }
}

/// Convert a supported DataFusion cast.
pub struct ConvertCast {
    pushdown: CastPushdown,
    dtype: DType,
}

/// How a supported DataFusion cast is converted.
enum CastPushdown {
    /// The Arrow cast cannot fail and keeps the Vortex dtype, so the converter omits it.
    Drop,
    /// The cast becomes a Vortex `cast`.
    Keep,
    /// The cast starts from a timestamp, so its Vortex dtype determines the conversion.
    FromTimestamp,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertCast {
    type DF = df_expr::CastExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a df_expr::CastExpr,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some(pushdown) = classify_cast(expr, ctx.schema)? else {
            return Ok(None);
        };
        // DataFusion casts preserve input nulls even when the target field is declared
        // non-nullable. Match the expression's runtime nullability rather than narrowing
        // to the target field's metadata.
        let Some(dtype) = ctx.arrow_dtype(expr.target_field())? else {
            return Ok(None);
        };
        let dtype = dtype.with_nullability(Nullability::from(expr.nullable(ctx.schema)?));
        Ok(Some((
            vec![Child::new(expr.expr())],
            Self { pushdown, dtype },
        )))
    }

    fn construct_fixed(self, [child]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        construct_cast(self.pushdown, self.dtype, child, ctx)
    }
}

/// Convert a provably infallible DataFusion `TRY_CAST`.
///
/// When a cast cannot fail on any input value, `TRY_CAST` is semantically identical to `CAST`.
/// Fallible `TRY_CAST` expressions stay in DataFusion.
pub struct ConvertTryCast {
    pushdown: CastPushdown,
    dtype: DType,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertTryCast {
    type DF = df_expr::TryCastExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a df_expr::TryCastExpr,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let source = expr.expr().data_type(ctx.schema)?;
        let target = expr.cast_type();
        // `LargeList -> List` can fail with offset overflow when total elements exceed `i32::MAX`.
        if narrows_list_offsets(&source, target) {
            return Ok(None);
        }
        let Some(pushdown) = classify_infallible_cast(&source, target) else {
            return Ok(None);
        };
        let return_field = expr.return_field(ctx.schema)?;
        let Some(dtype) = ctx.arrow_dtype(return_field.as_ref())? else {
            return Ok(None);
        };
        let dtype = dtype.with_nullability(Nullability::from(expr.nullable(ctx.schema)?));
        Ok(Some((
            vec![Child::new(expr.expr())],
            Self { pushdown, dtype },
        )))
    }

    fn construct_fixed(self, [child]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        construct_cast(self.pushdown, self.dtype, child, ctx)
    }
}

fn construct_cast(
    pushdown: CastPushdown,
    dtype: DType,
    child: Expression,
    ctx: &Ctx,
) -> DFResult<Option<Expression>> {
    let Some(child_dtype) = ctx.node_dtype(&child)? else {
        return Ok(None);
    };
    let dtype_already_matches = child_dtype.eq_ignore_nullability(&dtype);
    match pushdown {
        // Matching Arrow types do not imply matching Vortex dtypes, e.g. for extensions.
        CastPushdown::Drop if dtype_already_matches => Ok(Some(child)),
        CastPushdown::Drop => Ok(None),
        CastPushdown::Keep => {
            let either_is_extension = child_dtype.is_extension() || dtype.is_extension();
            // Matching storage types do not imply matching extension semantics.
            if either_is_extension && !dtype_already_matches {
                return Ok(None);
            }
            Ok(Some(cast(child, dtype)))
        }
        CastPushdown::FromTimestamp => Ok(convert_timestamp_cast(child, &child_dtype, &dtype)),
    }
}

/// Classifies a cast for pushdown; unsupported casts stay in DataFusion.
fn classify_cast(cast: &df_expr::CastExpr, schema: &Schema) -> DFResult<Option<CastPushdown>> {
    let options = cast.cast_options();
    if options.safe || options.format_options != DEFAULT_FORMAT_OPTIONS {
        return Ok(None);
    }
    let source = cast.expr().data_type(schema)?;
    Ok(classify_infallible_cast(&source, cast.cast_type()))
}

fn classify_infallible_cast(source: &DataType, target: &DataType) -> Option<CastPushdown> {
    // A timestamp cast to the same type takes `classify_cast_types`, which drops it.
    if matches!(source, DataType::Timestamp(..))
        && matches!(target, DataType::Int64 | DataType::Timestamp(..))
        && source != target
    {
        return Some(CastPushdown::FromTimestamp);
    }
    classify_cast_types(source, target)
}

fn classify_cast_types(source: &DataType, target: &DataType) -> Option<CastPushdown> {
    use DataType::*;
    Some(match (source, target) {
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
        // Increasing scale without reducing integer digits keeps every decimal value in range.
        (
            Decimal32(p1, s1) | Decimal64(p1, s1) | Decimal128(p1, s1) | Decimal256(p1, s1),
            Decimal32(p2, s2) | Decimal64(p2, s2) | Decimal128(p2, s2) | Decimal256(p2, s2),
        ) if is_valid_arrow_decimal_precision(source)
            && is_valid_arrow_decimal_precision(target)
            && s2 >= s1
            && i16::from(*p2) - i16::from(*s2) >= i16::from(*p1) - i16::from(*s1) =>
        {
            CastPushdown::Keep
        }
        // A list cast casts each element. Vortex has no `FixedSizeList` to `List` cast.
        (List(from) | LargeList(from), List(to) | LargeList(to))
            if to.is_nullable() || !from.is_nullable() =>
        {
            classify_cast_types(from.data_type(), to.data_type())?
        }
        _ => return None,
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
) -> Option<Expression> {
    let source = child_dtype
        .as_extension_opt()?
        .metadata_opt::<Timestamp>()?;

    // Arrow's cast to `Int64` returns the stored count without scaling it.
    if matches!(cast_dtype, DType::Primitive(PType::I64, _)) {
        return Some(ext_storage(child));
    }

    let target = cast_dtype.as_extension_opt()?.metadata_opt::<Timestamp>()?;

    // Arrow truncates the count toward zero when it casts to a coarser unit in the same zone. The
    // Vortex `TimeUnit` orders units from `Nanoseconds` to `Days`, so a coarser unit is greater.
    if source.tz == target.tz && target.unit > source.unit {
        return Some(change_time_unit(
            child,
            target.unit,
            TemporalRounding::TowardZero,
        ));
    }

    None
}

/// Convert a Boolean negation.
pub struct ConvertNot;

impl<'a> ConvertibleFixedArity<'a> for ConvertNot {
    type DF = df_expr::NotExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if expr.arg().data_type(ctx.schema)? != DataType::Boolean {
            return Err(exec_datafusion_err!(
                "NOT requires a Boolean operand: {expr}"
            ));
        }
        Ok(Some((vec![Child::new(expr.arg())], Self)))
    }

    fn construct_fixed(self, [arg]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(not(arg)))
    }
}

/// Convert an IS NULL predicate.
pub struct ConvertIsNull;

impl<'a> ConvertibleFixedArity<'a> for ConvertIsNull {
    type DF = df_expr::IsNullExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a Self::DF,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        Ok(Some((vec![Child::new(expr.arg())], Self)))
    }

    fn construct_fixed(self, [arg]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(is_null(arg)))
    }
}

/// Convert an IS NOT NULL predicate.
pub struct ConvertIsNotNull;

impl<'a> ConvertibleFixedArity<'a> for ConvertIsNotNull {
    type DF = df_expr::IsNotNullExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a Self::DF,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        Ok(Some((vec![Child::new(expr.arg())], Self)))
    }

    fn construct_fixed(self, [arg]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(is_not_null(arg)))
    }
}

/// Convert LIKE and ILIKE expressions.
pub struct ConvertLike {
    options: LikeOptions,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertLike {
    type DF = df_expr::LikeExpr;
    type Children = [Expression; 2];

    fn convert_fixed(
        expr: &'a Self::DF,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let options = LikeOptions {
            negated: expr.negated(),
            case_insensitive: expr.case_insensitive(),
        };
        Ok(Some((
            vec![Child::new(expr.expr()), Child::new(expr.pattern())],
            Self { options },
        )))
    }

    fn construct_fixed(
        self,
        [child, pattern]: [Expression; 2],
        ctx: &Ctx,
    ) -> DFResult<Option<Expression>> {
        let Self { options } = self;
        if !is_string(&child, ctx)? || !is_string(&pattern, ctx)? {
            return Ok(None);
        }
        Ok(Some(Like.new_expr(options, [child, pattern])))
    }
}

/// Matching and construction state used by [`ConvertInList`].
pub struct ConvertInList {
    negated: bool,
    elements: Option<Vec<Scalar>>,
    n_children: usize,
}

impl<'a> BuiltInConverter<'a> for ConvertInList {
    type DF = df_expr::InListExpr;

    fn convert(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let value_type = expr.expr().data_type(ctx.schema)?;
        if expr.is_empty() || !supported_data_types(&value_type) {
            return Ok(None);
        }

        let literals = expr
            .list()
            .iter()
            .map(|element| element.downcast_ref::<df_expr::Literal>());
        let run_end_encoded = matches!(value_type, DataType::RunEndEncoded(..));
        // DataFusion reads the nulls of a run-end encoded list from its physical validity, which
        // is always empty, so it ignores a NULL element that SQL, and Vortex, do not.
        if literals.clone().any(|literal| {
            literal.is_none_or(|literal| run_end_encoded && literal.value().is_null())
        }) {
            return Ok(None);
        }
        let field = expr.expr().return_field(ctx.schema)?;

        // The needle provides extension metadata that DataFusion often omits from its literals.
        // A hash join filter can repeat build-side keys, so import each distinct literal once.
        let elements = literals
            .flatten()
            .unique()
            .map(|literal| ctx.import_literal(literal, Some(&field)))
            .collect::<DFResult<Option<Vec<_>>>>()?;

        let mut children = vec![Child::new(expr.expr())];
        if elements.is_none() {
            children.extend(expr.list().iter().map(|literal| Child {
                type_hint: Some(Arc::clone(&field)),
                ..Child::new(literal)
            }));
        }
        let convertible = Self {
            negated: expr.negated(),
            elements,
            n_children: children.len(),
        };
        Ok(Some((children, convertible)))
    }

    fn construct(self, children: Vec<Expression>, ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self {
            negated,
            elements,
            n_children,
        } = self;

        let n = children.len();
        if n_children != n {
            return Err(exec_datafusion_err!(
                "Expected {n_children} converted children, found {n}"
            ));
        }

        let mut children = children.into_iter();
        let value = children.next().vortex_expect("checked length above");
        if !is_infallible(&value) {
            return Ok(None);
        }
        let Some(value_dtype) = ctx.node_dtype(&value)? else {
            return Ok(None);
        };

        let elements = if let Some(literals) = elements {
            literals
        } else {
            let literals = children
                .map(|expr| expr.as_opt::<Literal>().cloned())
                .collect::<Option<Vec<_>>>();
            let Some(literals) = literals else {
                return Ok(None);
            };
            literals
        };
        // DataFusion's IN treats the two signed zeros as equal and otherwise compares float bits.
        let Ok(membership) = in_list_of_with_mode(value, value_dtype, elements, DATAFUSION_MODE)
        else {
            return Ok(None);
        };
        Ok(Some(if negated { not(membership) } else { membership }))
    }
}

/// Convert field access, capturing literal field names as configuration.
pub struct ConvertGetField<'a> {
    steps: Vec<(FieldRef, &'a str)>,
    field: FieldRef,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertGetField<'a> {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<GetFieldFunc>() {
            return Ok(None);
        }
        // DataFusion flattens nested field access into one call with multiple path arguments:
        // `outer.inner.leaf` can arrive as `get_field(outer, "inner", "leaf")`.
        let [source, paths @ ..] = expr.args() else {
            return Err(exec_datafusion_err!(
                "get_field requires a source and field path"
            ));
        };
        if paths.is_empty() {
            return Err(exec_datafusion_err!("get_field requires a field path"));
        }
        // Keep the Arrow field of each step, because its metadata decides how Vortex exports it.
        let mut field = source.return_field(ctx.schema)?;
        let mut steps = Vec::with_capacity(paths.len());
        for path in paths {
            let Some(name) = path
                .downcast_ref::<df_expr::Literal>()
                .and_then(|literal| literal.value().try_as_str().flatten())
            else {
                return Err(exec_datafusion_err!(
                    "get_field path must be a non-null string literal"
                ));
            };
            let DataType::Struct(fields) = field.data_type() else {
                return Ok(None);
            };
            let Some((_, child_field)) = fields.find(name) else {
                return Err(exec_datafusion_err!(
                    "get_field references missing field {name}"
                ));
            };
            let child_field = Arc::clone(child_field);
            steps.push((field, name));
            field = child_field;
        }
        Ok(Some((vec![Child::new(source)], Self { steps, field })))
    }

    fn construct_fixed(
        self,
        [mut source]: [Expression; 1],
        ctx: &Ctx,
    ) -> DFResult<Option<Expression>> {
        let Self { steps, field } = self;
        let mut reads_extension_storage = false;
        for (parent_field, name) in steps {
            // Check the Vortex dtype instead of the Arrow extension name, because the session
            // imports an unknown extension name as a plain struct that `get_item` reads directly.
            let Some(dtype) = ctx.node_dtype(&source)? else {
                return Ok(None);
            };
            if let DType::Extension(ext_dtype) = dtype {
                if !ctx
                    .session
                    .arrow()
                    .exports_extension_storage(&ext_dtype, &parent_field)
                {
                    return Ok(None);
                }
                source = ext_storage(source);
                reads_extension_storage = true;
            }
            source = get_item(name, source);
        }

        // The input dtype check does not inspect extension storage. Reject a field from storage
        // if its dtype is unsupported or a plugin could encode equal values differently.
        if reads_extension_storage
            && (ctx.arrow_dtype(&field)?.is_none()
                || !ctx.session.arrow().exports_without_plugins(&field))
        {
            return Ok(None);
        }

        Ok(Some(source))
    }
}

/// Convert the typed `try_variant_get` of [datafusion-variant] to native Variant extraction.
/// The function returns null for missing paths and failed casts. Plain object field paths
/// and targets that convert as Arrow does can run in the scan.
///
/// [datafusion-variant]: https://github.com/datafusion-contrib/datafusion-variant
pub struct ConvertTryVariantGet<'a> {
    expr: &'a ScalarFunctionExpr,
    path: VariantPath,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertTryVariantGet<'a> {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a Self::DF,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if expr.name() != TRY_VARIANT_GET {
            return Ok(None);
        }
        let ([input, path] | [input, path, _]) = expr.args() else {
            return Ok(None);
        };
        let Some(fields) = path
            .downcast_ref::<df_expr::Literal>()
            .and_then(|literal| literal.value().try_as_str().flatten())
            .and_then(|path| path.strip_prefix("$."))
        else {
            return Ok(None);
        };
        let is_field = |field: &str| {
            !field.is_empty() && field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        if !fields.split('.').all(is_field) {
            return Ok(None);
        }
        let path = fields.split('.').map(VariantPathElement::field).collect();
        Ok(Some((vec![Child::new(input)], Self { expr, path })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        if !ctx
            .node_dtype(&input)?
            .is_some_and(|dtype| dtype.is_variant())
        {
            return Ok(None);
        }
        // The return field keeps extension metadata, including metadata from a Variant type hint.
        let field = self.expr.return_field(ctx.schema)?;
        let Some(dtype) = ctx.arrow_dtype(&field)? else {
            return Ok(None);
        };
        if !converts_as_arrow(&dtype) {
            return Ok(None);
        }
        Ok(Some(variant_get(
            input,
            self.path,
            Some(dtype.as_nullable()),
        )))
    }
}

/// Convert octet_length to the native byte length expression.
pub struct ConvertOctetLength {
    dtype: DType,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertOctetLength {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<OctetLengthFunc>() {
            return Ok(None);
        }
        let [input] = expr.args() else {
            return Err(exec_datafusion_err!(
                "octet_length requires exactly one argument"
            ));
        };
        let data_type = input.data_type(ctx.schema)?;
        let data_type = match &data_type {
            DataType::Dictionary(_, value) => value.as_ref(),
            data_type => data_type,
        };
        if !matches!(
            data_type,
            DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
        ) {
            return Ok(None);
        }

        let field = Field::new("", expr.return_type().clone(), expr.nullable());
        let Some(dtype) = ctx.arrow_dtype(&field)? else {
            return Ok(None);
        };
        Ok(Some((vec![Child::new(input)], Self { dtype })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self { dtype } = self;
        Ok(Some(cast(byte_length(input), dtype)))
    }
}

/// Convert supported array_length calls to native list length.
pub struct ConvertArrayLength {
    dtype: DType,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertArrayLength {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<ArrayLength>() {
            return Ok(None);
        }
        let Some(input) = array_length_input(expr)? else {
            return Ok(None);
        };
        let input_dtype = input.data_type(ctx.schema)?;
        if !matches!(
            input_dtype,
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _)
        ) {
            return Ok(None);
        }
        let field = Field::new("", expr.return_type().clone(), expr.nullable());
        let Some(dtype) = ctx.arrow_dtype(&field)? else {
            return Ok(None);
        };
        Ok(Some((vec![Child::new(input)], Self { dtype })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self { dtype } = self;
        Ok(Some(cast(list_length(input), dtype)))
    }
}

/// Convert lower on string expressions.
pub struct ConvertLower;

impl<'a> ConvertibleFixedArity<'a> for ConvertLower {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<LowerFunc>() {
            return Ok(None);
        }
        let [input] = expr.args() else {
            return Err(exec_datafusion_err!("lower requires exactly one argument"));
        };
        Ok(Some((vec![Child::new(input)], Self)))
    }

    fn construct_fixed(self, [input]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        if !is_string(&input, ctx)? {
            return Ok(None);
        }
        Ok(Some(lower(input)))
    }
}

/// Convert strpos, preserving the DataFusion return width.
pub struct ConvertStrpos {
    narrow: bool,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertStrpos {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 2];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<StrposFunc>() {
            return Ok(None);
        }
        let [input, search] = expr.args() else {
            return Err(exec_datafusion_err!(
                "strpos requires exactly two arguments"
            ));
        };
        let narrow = match expr.return_type() {
            DataType::Int32 => true,
            DataType::Int64 => false,
            _ => return Ok(None),
        };
        Ok(Some((
            vec![Child::new(input), Child::new(search)],
            Self { narrow },
        )))
    }

    fn construct_fixed(
        self,
        [input, search]: [Expression; 2],
        ctx: &Ctx,
    ) -> DFResult<Option<Expression>> {
        let Self { narrow } = self;
        if !is_string(&input, ctx)? || !is_string(&search, ctx)? {
            return Ok(None);
        }
        let position = strpos(input, search);
        if narrow {
            // DataFusion only returns Int32 for strings with 32-bit offsets, whose positions fit.
            let Some(dtype) = ctx.node_dtype(&position)? else {
                return Ok(None);
            };
            Ok(Some(cast(
                position,
                DType::Primitive(PType::I32, dtype.nullability()),
            )))
        } else {
            Ok(Some(position))
        }
    }
}

fn convert_like_pattern<'a, F: ScalarUDFImpl>(
    expr: &'a ScalarFunctionExpr,
    make_pattern: impl FnOnce(&str) -> String,
) -> DFResult<Option<(Vec<Child<'a>>, String)>> {
    if !expr.fun().inner().is::<F>() {
        return Ok(None);
    }
    let [input, needle] = expr.args() else {
        return Err(exec_datafusion_err!(
            "{} requires exactly two arguments",
            expr.name()
        ));
    };
    // Only a literal needle becomes a LIKE pattern that encodings and stats can use.
    let Some(Some(needle)) = needle
        .downcast_ref::<df_expr::Literal>()
        .and_then(|literal| literal.value().try_as_str())
    else {
        return Ok(None);
    };
    let pattern = make_pattern(&escape_like(needle));
    Ok(Some((vec![Child::new(input)], pattern)))
}

fn construct_like_pattern(
    pattern: String,
    input: Expression,
    ctx: &Ctx,
) -> DFResult<Option<Expression>> {
    if !is_string(&input, ctx)? {
        return Ok(None);
    }
    Ok(Some(
        Like.new_expr(LikeOptions::default(), [input, lit(pattern)]),
    ))
}

/// Convert contains with a literal needle to a native LIKE expression.
pub struct ConvertContains {
    pattern: String,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertContains {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some((children, pattern)) =
            convert_like_pattern::<ContainsFunc>(expr, |needle| format!("%{needle}%"))?
        else {
            return Ok(None);
        };
        Ok(Some((children, Self { pattern })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        construct_like_pattern(self.pattern, input, ctx)
    }
}

/// Convert starts_with with a literal needle to a native LIKE expression.
pub struct ConvertStartsWith {
    pattern: String,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertStartsWith {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some((children, pattern)) =
            convert_like_pattern::<StartsWithFunc>(expr, |needle| format!("{needle}%"))?
        else {
            return Ok(None);
        };
        Ok(Some((children, Self { pattern })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        construct_like_pattern(self.pattern, input, ctx)
    }
}

/// Convert ends_with with a literal needle to a native LIKE expression.
pub struct ConvertEndsWith {
    pattern: String,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertEndsWith {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some((children, pattern)) =
            convert_like_pattern::<EndsWithFunc>(expr, |needle| format!("%{needle}"))?
        else {
            return Ok(None);
        };
        Ok(Some((children, Self { pattern })))
    }

    fn construct_fixed(self, [input]: [Expression; 1], ctx: &Ctx) -> DFResult<Option<Expression>> {
        construct_like_pattern(self.pattern, input, ctx)
    }
}

/// Convert array_sum with matching null and NaN handling.
///
/// DataFusion casts the list to `List<Float64>`, then adds each list's valid elements in
/// order: an empty or all-null list sums to null and a NaN poisons the sum. `list_sum` with
/// `include_nans` adds the cast elements the same way.
pub struct ConvertArraySum;

impl<'a> ConvertibleFixedArity<'a> for ConvertArraySum {
    type DF = ScalarFunctionExpr;
    type Children = [Expression; 1];

    fn convert_fixed(
        expr: &'a ScalarFunctionExpr,
        _ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if !expr.fun().inner().is::<ArraySum>() {
            return Ok(None);
        }
        let [input] = expr.args() else {
            return Err(exec_datafusion_err!(
                "array_sum requires exactly one argument"
            ));
        };
        Ok(Some((vec![Child::new(input)], Self)))
    }

    fn construct_fixed(self, [input]: [Expression; 1], _ctx: &Ctx) -> DFResult<Option<Expression>> {
        Ok(Some(list_sum_opts(
            input,
            NumericalAggregateOpts::include_nans(),
        )))
    }
}

/// Convert an array transform, selecting its lambda body in a separate parameter scope.
pub struct ConvertArrayTransform<'a> {
    param: &'a str,
    element_dtype: DType,
}

impl<'a> ConvertibleFixedArity<'a> for ConvertArrayTransform<'a> {
    type DF = HigherOrderFunctionExpr;
    type Children = [Expression; 2];

    fn convert_fixed(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let function_impl: &dyn std::any::Any = expr.fun().inner().as_ref();
        if !function_impl.is::<ArrayTransform>() {
            return Ok(None);
        }
        let [list, lambda] = expr.args() else {
            return Err(exec_datafusion_err!(
                "array_transform requires a list and a lambda"
            ));
        };
        let Some(lambda) = lambda.downcast_ref::<df_expr::LambdaExpr>() else {
            return Ok(None);
        };
        let [param] = lambda.params() else {
            return Ok(None);
        };
        let field = list.return_field(ctx.schema)?;
        let Some(DType::List(element, _)) = ctx.arrow_dtype(&field)? else {
            return Ok(None);
        };
        let element_dtype = element.as_ref().clone();
        let scope = StructFields::from_iter([(param.as_str(), element_dtype.clone())]);
        Ok(Some((
            vec![
                Child::new(list),
                Child {
                    new_scope: Some(scope),
                    ..Child::new(lambda.body())
                },
            ],
            Self {
                param,
                element_dtype,
            },
        )))
    }

    fn construct_fixed(
        self,
        [list, body]: [Expression; 2],
        ctx: &Ctx,
    ) -> DFResult<Option<Expression>> {
        let Some(DType::List(element, _)) = ctx.node_dtype(&list)? else {
            return Ok(None);
        };
        // The caller may substitute the list, but the body was converted in the selected scope.
        if !element.eq_ignore_nullability(&self.element_dtype) {
            return Ok(None);
        }
        // Within a lambda, `$.x` names its parameter; the native lambda reads it as `@x`.
        let Ok(body) = body
            .transform_down(|node| {
                if let Some(name) = node.as_opt::<GetItem>()
                    && node.child(0).is_root()
                {
                    return Ok(Transformed::yes(var(name.clone())));
                }
                Ok(Transformed::no(node))
            })
            .map(Transformed::into_inner)
        else {
            return Ok(None);
        };
        let Ok(lambda) = Lambda::new([self.param], body) else {
            return Ok(None);
        };
        Ok(Some(list_transform(list, lambda)))
    }
}

/// Matching and construction state used by [`ConvertCase`].
pub struct ConvertCase {
    num_pairs: usize,
    n_children: usize,
}

impl<'a> BuiltInConverter<'a> for ConvertCase {
    type DF = df_expr::CaseExpr;

    fn convert(
        expr: &'a Self::DF,
        ctx: &Ctx,
        _type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        if expr.expr().is_some() {
            return Ok(None);
        }
        let num_pairs = expr.when_then_expr().len();
        let mut children = Vec::with_capacity(num_pairs * 2 + 1);
        for (condition, value) in expr.when_then_expr() {
            if condition.data_type(ctx.schema)? != DataType::Boolean {
                return Err(exec_datafusion_err!("CASE WHEN must be Boolean"));
            }
            children.extend([Child::new(condition), Child::new(value)]);
        }
        children.extend(expr.else_expr().into_iter().map(Child::new));
        let n_children = children.len();
        Ok(Some((
            children,
            Self {
                num_pairs,
                n_children,
            },
        )))
    }

    fn construct(self, children: Vec<Expression>, _ctx: &Ctx) -> DFResult<Option<Expression>> {
        let Self {
            num_pairs,
            n_children,
        } = self;
        let n = children.len();
        if n != n_children {
            return Err(exec_datafusion_err!(
                "Expected {n_children} converted children, found {n}"
            ));
        }
        let mut children = children.into_iter();
        let pairs = children.by_ref().take(num_pairs * 2).tuples().collect_vec();
        let otherwise = children.next();
        // CASE evaluates conditions on remaining rows and values only on selected rows,
        // so fallible children retain DataFusion's short-circuit behavior.
        Ok(Some(nested_case_when(pairs, otherwise)))
    }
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

fn is_string(expr: &Expression, ctx: &Ctx) -> DFResult<bool> {
    Ok(ctx.node_dtype(expr)?.is_some_and(|dtype| dtype.is_utf8()))
}

fn is_integer_data_type(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, values) => is_integer_data_type(values),
        DataType::RunEndEncoded(_, values) => is_integer_data_type(values.data_type()),
        other => other.is_integer(),
    }
}

fn is_valid_arrow_decimal_precision(dt: &DataType) -> bool {
    let (p, s, max_p) = match dt {
        DataType::Decimal32(p, s) => (*p, *s, arrow_schema::DECIMAL32_MAX_PRECISION),
        DataType::Decimal64(p, s) => (*p, *s, arrow_schema::DECIMAL64_MAX_PRECISION),
        DataType::Decimal128(p, s) => (*p, *s, arrow_schema::DECIMAL128_MAX_PRECISION),
        DataType::Decimal256(p, s) => (*p, *s, arrow_schema::DECIMAL256_MAX_PRECISION),
        _ => return false,
    };
    (1..=max_p).contains(&p) && i16::from(s) <= i16::from(p)
}

fn narrows_list_offsets(source: &DataType, target: &DataType) -> bool {
    match (source, target) {
        (DataType::LargeList(_), DataType::List(_)) => true,
        (
            DataType::List(from) | DataType::LargeList(from),
            DataType::List(to) | DataType::LargeList(to),
        ) => narrows_list_offsets(from.data_type(), to.data_type()),
        _ => false,
    }
}

/// Returns whether DataFusion's `BinaryExpr` has `fail_on_overflow` enabled.
///
/// `BinaryExpr::fail_on_overflow` is private in `datafusion-physical-expr`, but `PartialEq`
/// compares it and `with_fail_on_overflow` sets it.
fn binary_fails_on_overflow(expr: &df_expr::BinaryExpr) -> bool {
    expr.clone().with_fail_on_overflow(true) == *expr
}

pub(in crate::convert::exprs) fn try_operator_from_df(
    value: &DFOperator,
) -> Option<BinaryOperator> {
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
fn compares_float_bits(left: &DataType, right: &DataType) -> Option<bool> {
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
        (false, false) => Some(false),
        (true, true) => Some(true),
        (true, false) | (false, true) => None,
    }
}

pub(in crate::convert::exprs) fn supported_data_types(dt: &DataType) -> bool {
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
fn array_length_input(scalar_fn: &ScalarFunctionExpr) -> DFResult<Option<&PhysicalExprRef>> {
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
