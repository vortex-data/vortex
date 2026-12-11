// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion_common::ScalarValue;
use datafusion_expr::Operator as DFOperator;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::conjunction_opt;
use datafusion_physical_expr::expressions::BinaryExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::expressions::Literal;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr_common::physical_expr::snapshot_generation;
use datafusion_physical_expr_common::physical_expr::snapshot_physical_expr;
use itertools::Either;
use itertools::Itertools;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexResult;
use vortex::expr::BoundExpression;
use vortex::expr::Expression;
use vortex::expr::boolean;
use vortex::expr::dynamic_expression;
use vortex::expr::get_item;
use vortex::expr::lit;
use vortex::expr::pack;
use vortex::expr::root;
use vortex::expr::transform::replace;
use vortex::functions::between::find_between;
use vortex::functions::dynamic_expression::DynamicExpressionSource;
use vortex::functions::dynamic_expression::input_field_name;
use vortex::scalar_fn::builtin::operators::BooleanOperator;

use super::residual::ResidualPredicates;
use crate::convert::ExpressionConverter;

/// A dynamic filter of a scan's predicate, as the expressions that the scan evaluates.
#[derive(Clone)]
pub(crate) struct DynamicFilterParts {
    /// The conjuncts that Vortex evaluates.
    pub(crate) converted: Expression,
    /// The conjuncts that DataFusion evaluates, for a scan to evaluate after every converted
    /// part: a hash table lookup costs far more per row than the bounds of a join's keys.
    pub(crate) residual: Option<Expression>,
}

pub(crate) fn convert_dynamic_filter(
    expression: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    converter: Arc<dyn ExpressionConverter>,
) -> DynamicFilterParts {
    if let Ok(Some(converted)) = converter.try_convert_dynamic(&expression, &schema) {
        return DynamicFilterParts {
            converted,
            residual: None,
        };
    }
    if expression.is::<DynamicFilterPhysicalExpr>() {
        let (converted, residual) = dynamic_filter_parts(expression, schema, converter);
        return DynamicFilterParts {
            converted,
            residual: Some(residual),
        };
    }
    DynamicFilterParts {
        converted: convert_nested(expression, schema, converter),
        residual: None,
    }
}

fn convert_nested(
    expression: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    converter: Arc<dyn ExpressionConverter>,
) -> Expression {
    // A converter can retain a comparison whose producer guarantees a fixed shape.
    if let Ok(Some(converted)) = converter.try_convert_dynamic(&expression, &schema) {
        return converted;
    }

    // AND/OR preserve a conservative true fallback for unsupported children; NOT does not.
    if let Some(expr) = expression.downcast_ref::<BinaryExpr>() {
        let operator = match expr.op() {
            DFOperator::And => Some(BooleanOperator::And),
            DFOperator::Or => Some(BooleanOperator::Or),
            _ => None,
        };
        if let Some(operator) = operator {
            return boolean(
                operator,
                convert_nested(
                    Arc::clone(expr.left()),
                    Arc::clone(&schema),
                    Arc::clone(&converter),
                ),
                convert_nested(Arc::clone(expr.right()), schema, converter),
            );
        }
    }
    if !DynamicFilterTracking::classify(&expression).contains_dynamic_filter() {
        return lit(true);
    }
    let (converted, residual) = dynamic_filter_parts(expression, schema, converter);
    boolean(BooleanOperator::And, converted, residual)
}

/// The converted and residual parts of a DataFusion dynamic filter, as two dynamic expressions.
fn dynamic_filter_parts(
    expression: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    converter: Arc<dyn ExpressionConverter>,
) -> (Expression, Expression) {
    // A DataFusion dynamic filter may replace its entire body, regardless of its current shape.
    let mut columns = collect_columns(&expression).into_iter().collect::<Vec<_>>();
    columns.sort_unstable_by_key(|column| column.index());
    let inputs = columns
        .iter()
        .map(|column| get_item(column.name(), root()))
        .collect::<Vec<_>>();
    let scope_projection = pack(
        columns
            .iter()
            .enumerate()
            .map(|(idx, column)| (column.name(), get_item(input_field_name(idx), root()))),
        Nullability::NonNullable,
    );
    let part = |part| {
        dynamic_expression(
            Arc::new(DataFusionDynamicFilter {
                expression: Arc::clone(&expression),
                schema: Arc::clone(&schema),
                scope_projection: scope_projection.clone(),
                converter: Arc::clone(&converter),
                part,
            }),
            inputs.clone(),
        )
    };
    (part(Part::Converted), part(Part::Residual(Arc::default())))
}

/// Which conjuncts of a DataFusion dynamic filter a [`DataFusionDynamicFilter`] evaluates.
enum Part {
    /// Those that Vortex can convert.
    Converted,
    /// Those that it cannot, evaluated by DataFusion while they remove enough rows.
    Residual(Arc<ResidualPredicates>),
}

struct DataFusionDynamicFilter {
    expression: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    scope_projection: Expression,
    converter: Arc<dyn ExpressionConverter>,
    part: Part,
}

impl fmt::Debug for DataFusionDynamicFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.expression, f)
    }
}

impl fmt::Display for DataFusionDynamicFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.expression, f)
    }
}

impl DynamicExpressionSource for DataFusionDynamicFilter {
    fn generation(&self) -> u64 {
        snapshot_generation(&self.expression)
    }

    fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
        let (converted, residual) = snapshot_physical_expr(Arc::clone(&self.expression))
            .map(|snapshot| self.split_conjuncts(&snapshot))
            .unwrap_or_default();
        let expression = match &self.part {
            Part::Converted => converted,
            Part::Residual(predicates) => {
                residual.and_then(|residual| predicates.expression(residual, &self.schema))
            }
        };
        // The producing DataFusion operator retains exact enforcement of every conjunct.
        let expression = expression.map_or_else(
            || lit(true),
            |expr| replace(expr, &root(), self.scope_projection.clone()),
        );
        // A join bounds its probe keys from both sides. Each comparison would decode the keys
        // again, while a between decodes them once.
        find_between(expression.bind(scope)?)
    }
}

impl DataFusionDynamicFilter {
    /// Splits the conjuncts of `snapshot` into the conjunction of those that Vortex can evaluate,
    /// converted, and the conjunction of those that it cannot.
    ///
    /// A join's dynamic filter bounds the probe side's keys and tests them against the build side
    /// with a hash table lookup, which has no Vortex equivalent. The scan evaluates such a residual
    /// with DataFusion, and the join enforces the keys exactly.
    fn split_conjuncts(
        &self,
        snapshot: &Arc<dyn PhysicalExpr>,
    ) -> (Option<Expression>, Option<Arc<dyn PhysicalExpr>>) {
        let (converted, residual): (Vec<_>, Vec<_>) = split_conjunction(snapshot)
            .into_iter()
            .partition_map(|conjunct| {
                match self.converter.try_convert_dynamic(conjunct, &self.schema) {
                    Ok(Some(converted)) => Either::Left(converted),
                    _ => Either::Right(conjunct),
                }
            });
        (
            converted
                .into_iter()
                .reduce(|left, right| boolean(BooleanOperator::And, left, right)),
            conjunction_opt(
                residual
                    .into_iter()
                    .filter(|conjunct| !is_true(conjunct))
                    .cloned(),
            ),
        )
    }
}

/// Whether `expression` is `true`, as a dynamic filter is until its producer sets it. Evaluated as
/// a residual, it would keep every row and stop the residuals of the generations that follow.
fn is_true(expression: &Arc<dyn PhysicalExpr>) -> bool {
    expression
        .downcast_ref::<Literal>()
        .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use datafusion_common::ScalarValue;
    use datafusion_expr::Operator as DFOperator;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::BinaryExpr;
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_expr::expressions::Literal;
    use datafusion_physical_expr::expressions::NoOp;
    use vortex::VortexSessionDefault;
    use vortex::array::ArrayRef;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::StructArray;
    use vortex::arrow::ExecuteArrowExt;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::expr::ArrayExprExt;
    use vortex::expr::BoundExpression;
    use vortex::expr::Expression;
    use vortex::expr::root;
    use vortex::functions::between::Between;
    use vortex::functions::dynamic_expression::DynamicExpressionSource;
    use vortex::session::VortexSession;

    use super::DataFusionDynamicFilter;
    use super::Part;
    use crate::convert::exprs::DefaultExpressionConverter;
    use crate::v2::residual::SAMPLE_ROWS;
    use crate::v2::residual::register_residual_predicate;

    fn and(left: Arc<dyn PhysicalExpr>, right: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, DFOperator::And, right))
    }

    fn at_least(value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("key", 0)),
            DFOperator::GtEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(value)))),
        ))
    }

    fn at_most(value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("key", 0)),
            DFOperator::LtEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(value)))),
        ))
    }

    /// `key % 2 = 1`, which Vortex does not convert.
    fn is_odd() -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("key", 0)),
                DFOperator::Modulo,
                Arc::new(Literal::new(ScalarValue::Int32(Some(2)))),
            )),
            DFOperator::Eq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
        ))
    }

    fn filter(expression: Arc<dyn PhysicalExpr>, part: Part) -> DataFusionDynamicFilter {
        DataFusionDynamicFilter {
            expression,
            schema: Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)])),
            scope_projection: root(),
            converter: Arc::new(DefaultExpressionConverter::default()),
            part,
        }
    }

    /// The part of `expression` that Vortex converts.
    fn converted(expression: Arc<dyn PhysicalExpr>) -> DataFusionDynamicFilter {
        filter(expression, Part::Converted)
    }

    /// The part of `expression` that DataFusion evaluates.
    fn residual(expression: Arc<dyn PhysicalExpr>) -> DataFusionDynamicFilter {
        filter(expression, Part::Residual(Arc::default()))
    }

    fn is_disabled(filter: &DataFusionDynamicFilter) -> bool {
        match &filter.part {
            Part::Converted => false,
            Part::Residual(predicates) => predicates.is_disabled(),
        }
    }

    fn convert(expression: Arc<dyn PhysicalExpr>) -> Option<Expression> {
        converted(Arc::clone(&expression))
            .split_conjuncts(&expression)
            .0
    }

    /// A struct with a `key` column of `keys`.
    fn input(keys: impl IntoIterator<Item = Option<i32>>) -> VortexResult<ArrayRef> {
        Ok(StructArray::from_fields(&[(
            "key",
            PrimitiveArray::from_option_iter(keys).into_array(),
        )])?
        .into_array())
    }

    /// Which rows of `keys` the current predicate of `filter` keeps.
    fn keeps(
        filter: &DataFusionDynamicFilter,
        keys: impl IntoIterator<Item = Option<i32>>,
    ) -> VortexResult<Vec<bool>> {
        let input = input(keys)?;
        let predicate = filter.current(input.dtype())?;
        kept(input, &predicate)
    }

    /// Which rows of `input` `predicate` keeps.
    fn kept(input: ArrayRef, predicate: &BoundExpression) -> VortexResult<Vec<bool>> {
        let session = VortexSession::default();
        register_residual_predicate(&session);
        let mut ctx = session.create_execution_ctx();
        let result = input
            .apply_bound(predicate)?
            .execute_arrow(None, &mut ctx)?;
        Ok(result
            .as_boolean()
            .iter()
            .map(|kept| kept == Some(true))
            .collect())
    }

    #[test]
    fn splits_converted_and_unconvertible_conjuncts() -> VortexResult<()> {
        let filter = and(at_least(2), is_odd());
        let keys = [1, 2, 3, 4, 5].map(Some);
        assert_eq!(
            keeps(&converted(Arc::clone(&filter)), keys)?,
            [false, true, true, true, true]
        );
        assert_eq!(
            keeps(&residual(filter), keys)?,
            [true, false, true, false, true]
        );
        Ok(())
    }

    #[test]
    fn removes_rows_where_a_residual_is_null() -> VortexResult<()> {
        assert_eq!(keeps(&residual(is_odd()), [Some(1), None])?, [true, false]);
        Ok(())
    }

    #[test]
    fn residual_stops_once_it_keeps_most_rows() -> VortexResult<()> {
        let filter = residual(is_odd());
        let two = input([Some(2)])?;
        let bound = filter.current(two.dtype())?;
        // Keeping half of the sampled rows, it continues.
        keeps(&filter, (0..).take(SAMPLE_ROWS).map(Some))?;
        assert_eq!(kept(two.clone(), &bound)?, [false]);

        keeps(&filter, (1..).step_by(2).take(SAMPLE_ROWS).map(Some))?;
        // A predicate bound before the residual stopped keeps every row too.
        assert_eq!(kept(two, &bound)?, [true]);
        assert_eq!(keeps(&filter, [Some(2)])?, [true]);
        Ok(())
    }

    #[test]
    fn failing_residual_keeps_every_row_and_stops() -> VortexResult<()> {
        let filter = residual(Arc::new(NoOp::new()));
        assert_eq!(keeps(&filter, [Some(1), Some(2)])?, [true, true]);
        assert!(is_disabled(&filter));
        Ok(())
    }

    #[test]
    fn keeps_bounds_beside_an_unsupported_conjunct() {
        let converted = convert(and(at_least(1), Arc::new(NoOp::new())));
        assert_eq!(converted, convert(at_least(1)));
        assert_ne!(converted, None);
    }

    #[test]
    fn converts_nothing_without_a_supported_conjunct() {
        assert_eq!(convert(Arc::new(NoOp::new())), None);
    }

    #[test]
    fn merges_key_bounds_into_a_between() -> VortexResult<()> {
        let scope = DType::struct_(
            [(
                "key",
                DType::Primitive(PType::I32, Nullability::NonNullable),
            )],
            Nullability::NonNullable,
        );
        let current = converted(and(at_least(1), at_most(5))).current(&scope)?;
        assert!(current.is::<Between>(), "{current}");
        Ok(())
    }
}
