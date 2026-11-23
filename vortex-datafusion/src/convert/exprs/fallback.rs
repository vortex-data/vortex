// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Execute unsupported DF regions with their original input bindings.

use std::sync::Arc;

use arrow_schema::Schema;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_plan::expressions::BinaryExpr;
use datafusion_physical_plan::expressions::CastExpr;
use datafusion_physical_plan::expressions::Column;
use datafusion_physical_plan::expressions::IsNotNullExpr;
use datafusion_physical_plan::expressions::IsNullExpr;
use datafusion_physical_plan::expressions::Literal;
use datafusion_physical_plan::expressions::NegativeExpr;
use datafusion_physical_plan::expressions::NotExpr;
use datafusion_physical_plan::expressions::TryCastExpr;
use datafusion_physical_plan::joins::HashExpr;
use datafusion_physical_plan::joins::HashTableLookupExpr;
use vortex::expr::Expression;

use super::Conversion;
use super::DefaultExpressionConverter;
use super::Unconverted;
use crate::df_expression::raw_expression;

pub(super) fn eager(expression: &Arc<dyn PhysicalExpr>) -> bool {
    expression.is::<Column>() || expression.is::<Literal>() || expression.is::<CastExpr>()
        || expression.is::<TryCastExpr>() || expression.is::<NegativeExpr>()
        || expression.is::<NotExpr>() || expression.is::<IsNullExpr>() || expression.is::<IsNotNullExpr>()
        // These concrete DF implementations evaluate all children over the input batch.
        || expression.is::<ScalarFunctionExpr>() || expression.is::<HashExpr>() || expression.is::<HashTableLookupExpr>()
        || expression.downcast_ref::<BinaryExpr>().is_some_and(|binary| !matches!(binary.op(), Operator::And | Operator::Or))
}

pub(super) fn compatible(expression: &Arc<dyn PhysicalExpr>, schema: &Schema) -> Conversion<bool> {
    if let Some(binary) = expression.downcast_ref::<BinaryExpr>() {
        let left = binary.left().data_type(schema)?;
        let right = binary.right().data_type(schema)?;
        // DF may wrap integer arithmetic; the Vortex operation is checked. DF does
        // not expose that expression option, so preserve either behavior in DF.
        if matches!(
            binary.op(),
            Operator::Plus | Operator::Minus | Operator::Multiply
        ) && (left.is_integer() || right.is_integer())
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn lower(
    converter: &DefaultExpressionConverter,
    expression: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
    advisory: bool,
) -> Conversion<Expression> {
    raw_expression(Arc::clone(expression), schema, &converter.session, advisory)?
        .ok_or(Unconverted::Unsupported)
}
