// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use substrait::proto::Expression as ProtoExpr;
use substrait::proto::FunctionArgument;
use substrait::proto::Type;
use substrait::proto::expression::FieldReference;
use substrait::proto::expression::RexType;
use substrait::proto::expression::ScalarFunction;
use substrait::proto::expression::SingularOrList;
use substrait::proto::expression::field_reference::ReferenceType::DirectReference;
use substrait::proto::expression::field_reference::RootType;
use substrait::proto::expression::reference_segment::ReferenceType::StructField;
use substrait::proto::function_argument::ArgType;
use substrait::proto::r#type::Kind;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::builtin::operators::FloatOrder;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_expr as expr;
use vortex_expr::Expression;
use vortex_functions::expr::is_null;
use vortex_functions::expr::list_contains;
use vortex_temporal::datetime::TimeUnit;

use crate::Decoder;
use crate::unsupported;

const EXTENSIONS: &str = "https://github.com/substrait-io/substrait/blob/main/extensions/";
const BOOLEAN: &str = "functions_boolean.yaml";
const COMPARISON: &str = "functions_comparison.yaml";
const ARITHMETIC: &str = "functions_arithmetic.yaml";

impl Decoder<'_> {
    pub(super) fn expression(&self, node: &ProtoExpr) -> VortexResult<Expression> {
        match &node.rex_type {
            Some(RexType::Literal(value)) => Ok(expr::lit(self.literal(value)?)),
            Some(RexType::Selection(field)) => {
                let index = field_index(field)?;
                let base = self
                    .base
                    .ok_or_else(|| vortex_err!("Missing Substrait schema"))?;
                // NamedStruct stores names in depth-first order, including nested fields.
                let offset = match &base.r#struct {
                    Some(fields) => {
                        let preceding = fields
                            .types
                            .get(..index)
                            .ok_or_else(|| vortex_err!("Invalid field index {index}"))?;
                        preceding.iter().map(nested_names).sum::<usize>()
                    }
                    None => 0,
                };
                let name = base
                    .names
                    .get(index + offset)
                    .ok_or_else(|| vortex_err!("Invalid field index {index}"))?;
                Ok(expr::col(name.as_str()))
            }
            Some(RexType::ScalarFunction(call)) => self.function(call),
            Some(RexType::SingularOrList(list)) => self.membership(list),
            Some(_) => Err(unsupported("expression")),
            None => vortex_bail!("Missing Substrait expression"),
        }
    }

    fn function(&self, call: &ScalarFunction) -> VortexResult<Expression> {
        let &(uri, name) = self
            .functions
            .get(&call.function_reference)
            .ok_or_else(|| {
                vortex_err!(
                    "Unknown Substrait function anchor {}",
                    call.function_reference
                )
            })?;
        let family = uri
            .strip_prefix(EXTENSIONS)
            .ok_or_else(|| unsupported(format!("extension URI {uri}")))?;
        match call.arguments.as_slice() {
            [arg] => {
                let child = self.expression(argument(arg)?)?;
                match (family, name) {
                    (BOOLEAN, "not") => Ok(expr::not(child)),
                    (COMPARISON, "is_null") => Ok(is_null(child)),
                    (COMPARISON, "is_not_null") => Ok(expr::is_not_null(child)),
                    _ => Err(unsupported(format!("unary function {family}/{name}"))),
                }
            }
            [lhs, rhs] => {
                let (lhs, rhs) = (argument(lhs)?, argument(rhs)?);
                let left = self.operand(lhs, rhs)?;
                let right = self.operand(rhs, lhs)?;
                binary(family, name, left, right)
            }
            _ => Err(unsupported(format!("argument count for {name}"))),
        }
    }

    fn operand(&self, node: &ProtoExpr, other: &ProtoExpr) -> VortexResult<Expression> {
        if let Some(RexType::Literal(value)) = &node.rex_type {
            return Ok(expr::lit(
                self.literal_with_unit(value, utc_unit(self.field_type(other)?))?,
            ));
        }
        self.expression(node)
    }

    fn field_type(&self, node: &ProtoExpr) -> VortexResult<Option<&Type>> {
        let Some(RexType::Selection(field)) = &node.rex_type else {
            return Ok(None);
        };
        let index = field_index(field)?;
        Ok(self
            .base
            .and_then(|s| s.r#struct.as_ref())
            .and_then(|s| s.types.get(index)))
    }

    fn membership(&self, list: &SingularOrList) -> VortexResult<Expression> {
        let needle = list
            .value
            .as_ref()
            .ok_or_else(|| vortex_err!("Missing Substrait IN value"))?;
        let field = self.field_type(needle)?;
        let unit = utc_unit(field);
        let mut values = Vec::with_capacity(list.options.len());
        for option in &list.options {
            let Some(RexType::Literal(literal)) = &option.rex_type else {
                return Err(unsupported("non-literal IN option"));
            };
            let value = self.literal_with_unit(literal, unit)?;
            // Substrait does not encode PyArrow's skip_nulls setting.
            if value.is_null() {
                return Err(unsupported("IN list containing null"));
            }
            values.push(value);
        }
        let field_type = field.map(|ty| self.dtype(ty, false)).transpose()?;
        let set = membership_set(values, field_type)?;
        // PyArrow compares float bits for membership and returns false for a null needle.
        let contains = list_contains(expr::lit(set), self.expression(needle)?);
        Ok(expr::fill_null(contains, expr::lit(false)))
    }
}

// PyArrow writes legacy UTC literals in microseconds but keeps the original
// field precision in the ExtendedExpression's base schema.
fn utc_unit(field: Option<&Type>) -> Option<TimeUnit> {
    let Kind::PrecisionTimestampTz(ty) = field?.kind.as_ref()? else {
        return None;
    };
    match ty.precision {
        0 => Some(TimeUnit::Seconds),
        3 => Some(TimeUnit::Milliseconds),
        _ => None,
    }
}

fn membership_set(mut values: Vec<Scalar>, field: Option<DType>) -> VortexResult<Scalar> {
    let Some(first) = values.first() else {
        let ty = field.ok_or_else(|| unsupported("empty IN list without a field"))?;
        return Ok(Scalar::list_empty(ty.into(), Nullability::NonNullable));
    };
    let member = first.dtype();
    if values.iter().any(|v| v.dtype() != member) {
        return Err(unsupported("IN list with mixed types"));
    }
    // PyArrow encodes Python numbers at their own width, then casts the set to the field.
    let element = field
        .filter(|ty| (member.is_int() && ty.is_primitive()) || (member.is_float() && ty.is_float()))
        .unwrap_or_else(|| member.clone());
    if &element != member {
        for value in &mut values {
            *value = value.cast(&element)?;
        }
    }
    Ok(Scalar::list(element, values, Nullability::NonNullable))
}

fn binary(
    family: &str,
    name: &str,
    left: Expression,
    right: Expression,
) -> VortexResult<Expression> {
    let op = match (family, name) {
        (BOOLEAN, "and") => return Ok(expr::and(left, right)),
        (BOOLEAN, "or") => return Ok(expr::or(left, right)),
        (BOOLEAN, "xor") => return Ok(expr::not_eq(left, right)),
        (ARITHMETIC, "add") => return Ok(expr::numeric(NumericOperator::Add, left, right)),
        (ARITHMETIC, "subtract") => return Ok(expr::numeric(NumericOperator::Sub, left, right)),
        (ARITHMETIC, "multiply") => return Ok(expr::numeric(NumericOperator::Mul, left, right)),
        (ARITHMETIC, "divide") => return Ok(expr::numeric(NumericOperator::Div, left, right)),
        (COMPARISON, "equal") => CompareOperator::Eq,
        (COMPARISON, "not_equal") => CompareOperator::NotEq,
        (COMPARISON, "lt") => CompareOperator::Lt,
        (COMPARISON, "lte") => CompareOperator::Lte,
        (COMPARISON, "gt") => CompareOperator::Gt,
        (COMPARISON, "gte") => CompareOperator::Gte,
        _ => return Err(unsupported(format!("binary function {family}/{name}"))),
    };
    let mode = CompareMode::new(FloatOrder::Ieee754);
    Ok(expr::compare_with_mode(op, mode, left, right))
}

fn argument(arg: &FunctionArgument) -> VortexResult<&ProtoExpr> {
    match &arg.arg_type {
        Some(ArgType::Value(value)) => Ok(value),
        _ => Err(unsupported("non-value function argument")),
    }
}

fn field_index(field: &FieldReference) -> VortexResult<usize> {
    if !matches!(&field.root_type, Some(RootType::RootReference(_)) | None) {
        return Err(unsupported("non-root field reference"));
    }
    if let Some(DirectReference(segment)) = &field.reference_type
        && let Some(StructField(field)) = &segment.reference_type
        && field.child.is_none()
    {
        return Ok(usize::try_from(field.field)?);
    }
    Err(unsupported("nested or masked field reference"))
}

fn nested_names(ty: &Type) -> usize {
    match &ty.kind {
        Some(Kind::Struct(s)) => s.types.iter().map(|t| 1 + nested_names(t)).sum(),
        Some(Kind::List(l)) => l.r#type.as_deref().map_or(0, nested_names),
        Some(Kind::Map(m)) => {
            m.key.as_deref().map_or(0, nested_names) + m.value.as_deref().map_or(0, nested_names)
        }
        _ => 0,
    }
}
