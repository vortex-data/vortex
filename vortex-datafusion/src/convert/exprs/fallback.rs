// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DataFusion evaluation contracts used when selecting fallback regions.

use arrow_schema::DataType;
use arrow_schema::Schema;
use datafusion_common::Result as DFResult;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_plan::expressions as df_expr;
use vortex::dtype::DType;
use vortex::dtype::Nullability;

use super::convertible::ConvertibleCtx;

pub(super) fn eager(expr: &PhysicalExprRef) -> bool {
    // These DataFusion implementations evaluate their children over the full input batch.
    expr.is::<df_expr::CastExpr>()
        || expr.is::<df_expr::TryCastExpr>()
        || expr.is::<df_expr::NotExpr>()
        || expr.is::<df_expr::IsNullExpr>()
        || expr.is::<df_expr::IsNotNullExpr>()
        || expr.is::<ScalarFunctionExpr>()
        || expr
            .downcast_ref::<df_expr::BinaryExpr>()
            .is_some_and(|binary| !matches!(binary.op(), Operator::And | Operator::Or))
}

pub(super) fn native_compatible(expr: &PhysicalExprRef, schema: &Schema) -> DFResult<bool> {
    let Some(binary) = expr.downcast_ref::<df_expr::BinaryExpr>() else {
        return Ok(true);
    };
    if !matches!(
        binary.op(),
        Operator::Plus | Operator::Minus | Operator::Multiply
    ) {
        return Ok(true);
    }
    // DataFusion may wrap integer arithmetic. Vortex checks it, and the DataFusion overflow
    // mode is private, so these expressions must use DataFusion.
    Ok(!binary.left().data_type(schema)?.is_integer()
        && !binary.right().data_type(schema)?.is_integer())
}

pub(super) fn output_dtype(
    expr: &PhysicalExprRef,
    ctx: &ConvertibleCtx<'_>,
) -> DFResult<Option<DType>> {
    // These comparison and predicate nodes use the default metadata-free return_field.
    // Avoid formatting the whole expression, especially an IN list for a join filter.
    // Only the logical dtype matters here because the caller compares ignoring nullability.
    if expr.is::<df_expr::InListExpr>()
        || expr.is::<df_expr::LikeExpr>()
        || expr.is::<df_expr::IsNullExpr>()
        || expr.is::<df_expr::IsNotNullExpr>()
        || (expr.is::<df_expr::BinaryExpr>() && expr.data_type(ctx.schema)? == DataType::Boolean)
    {
        return Ok(Some(DType::Bool(Nullability::NonNullable)));
    }
    ctx.arrow_dtype(expr.return_field(ctx.schema)?.as_ref())
}
