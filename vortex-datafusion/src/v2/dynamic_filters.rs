// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::sync::Arc;

use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use datafusion_expr::Operator as DFOperator;
use datafusion_physical_expr::DynamicFilterTracking;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::BinaryExpr;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::split_conjunction;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr_common::physical_expr::snapshot_generation;
use datafusion_physical_expr_common::physical_expr::snapshot_physical_expr;
use vortex::dtype::DType;
use vortex::dtype::FieldName;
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
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::operators::BooleanOperator;

use crate::convert::ExpressionConverter;
use crate::df_expression::has_explicit_column_dependencies;

pub(crate) fn convert_dynamic_filter(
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
                convert_dynamic_filter(
                    Arc::clone(expr.left()),
                    Arc::clone(&schema),
                    Arc::clone(&converter),
                ),
                convert_dynamic_filter(Arc::clone(expr.right()), schema, converter),
            );
        }
    }
    if !DynamicFilterTracking::classify(&expression).contains_dynamic_filter() {
        return lit(true);
    }

    let narrowed_fields = declared_filter_fields(&expression, &schema);
    let fields = narrowed_fields.clone().unwrap_or_else(|| {
        schema
            .fields()
            .iter()
            .map(|field| FieldName::from(field.name().as_str()))
            .collect()
    });
    let inputs = fields
        .iter()
        .cloned()
        .map(|name| get_item(name, root()))
        .collect::<Vec<_>>();
    let scope_projection = pack(
        fields
            .into_iter()
            .enumerate()
            .map(|(idx, name)| (name, get_item(input_field_name(idx), root()))),
        Nullability::NonNullable,
    );
    dynamic_expression(
        Arc::new(DataFusionDynamicFilter {
            expression,
            schema,
            scope_projection,
            converter,
            narrowed_fields,
        }),
        inputs,
    )
}

fn declared_filter_fields(
    expression: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Option<Vec<FieldName>> {
    // The live filter declares the inputs for every snapshot, including updates to an initially
    // constant predicate. Other expressions can have undeclared dependencies.
    if !expression.is::<DynamicFilterPhysicalExpr>()
        || !expression
            .children()
            .into_iter()
            .all(has_explicit_column_dependencies)
    {
        return None;
    }

    let mut columns: Vec<_> = collect_columns(expression).into_iter().collect();
    if columns.is_empty() || columns.len() >= schema.fields().len() {
        return None;
    }
    if columns.iter().any(|column| {
        schema
            .fields()
            .get(column.index())
            .is_none_or(|field| field.name() != column.name())
            || schema
                .fields()
                .iter()
                .filter(|field| field.name() == column.name())
                .take(2)
                .count()
                != 1
    }) {
        return None;
    }
    columns.sort_unstable_by_key(Column::index);
    Some(
        columns
            .iter()
            .map(|column| FieldName::from(column.name()))
            .collect(),
    )
}

fn reads_only_fields(expression: &Expression, fields: &[FieldName]) -> bool {
    if expression.is_root() {
        return false;
    }
    if let Some(name) = expression.as_opt::<GetItem>()
        && expression.child(0).is_root()
    {
        return fields.contains(name);
    }
    expression
        .children()
        .iter()
        .all(|child| reads_only_fields(child, fields))
}

struct DataFusionDynamicFilter {
    expression: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    scope_projection: Expression,
    converter: Arc<dyn ExpressionConverter>,
    narrowed_fields: Option<Vec<FieldName>>,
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
        let converted = snapshot_physical_expr(Arc::clone(&self.expression))
            .ok()
            .and_then(|snapshot| self.convert_conjuncts(&snapshot));
        // The producing DataFusion operator retains exact enforcement when conversion fails.
        let expression = converted.map_or_else(
            || lit(true),
            |expr| replace(expr, &root(), self.scope_projection.clone()),
        );
        // A join bounds its probe keys from both sides. Each comparison would decode the keys
        // again, while a between decodes them once.
        match expression.bind(scope) {
            Ok(bound) => find_between(bound),
            Err(_) if self.narrowed_fields.is_some() => lit(true).bind(scope),
            Err(error) => Err(error),
        }
    }
}

impl DataFusionDynamicFilter {
    /// Converts each conjunct of `snapshot` that Vortex can evaluate.
    ///
    /// A join's dynamic filter bounds the probe side's keys and tests them against the build side
    /// with a hash table lookup, which has no Vortex equivalent. Dropping a conjunct only widens
    /// the filter, and the join enforces the keys exactly.
    fn convert_conjuncts(&self, snapshot: &Arc<dyn PhysicalExpr>) -> Option<Expression> {
        split_conjunction(snapshot)
            .into_iter()
            .filter_map(|conjunct| {
                self.converter
                    .try_convert_dynamic(conjunct, &self.schema)
                    .ok()
                    .flatten()
            })
            .filter(|conjunct| {
                // A converter can use extra columns or the whole input struct. Skip those
                // conjuncts when the scan has only the declared fields available.
                self.narrowed_fields
                    .as_ref()
                    .is_none_or(|fields| reads_only_fields(conjunct, fields))
            })
            .reduce(|left, right| boolean(BooleanOperator::And, left, right))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use datafusion_common::ScalarValue;
    use datafusion_expr::Operator as DFOperator;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::BinaryExpr;
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
    use datafusion_physical_expr::expressions::Literal;
    use datafusion_physical_expr::expressions::NoOp;
    use datafusion_physical_expr::expressions::lit as df_lit;
    use vortex::VortexSessionDefault;
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::StructArray;
    use vortex::array::assert_arrays_eq;
    use vortex::buffer::buffer;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::error::VortexResult;
    use vortex::expr::ArrayExprExt;
    use vortex::expr::Expression;
    use vortex::expr::get_item;
    use vortex::expr::root;
    use vortex::functions::between::Between;
    use vortex::functions::dynamic_expression::DynamicExpressionSource;
    use vortex::session::VortexSession;

    use super::DataFusionDynamicFilter;
    use super::convert_dynamic_filter;
    use crate::convert::exprs::DefaultExpressionConverter;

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

    fn filter(expression: Arc<dyn PhysicalExpr>) -> DataFusionDynamicFilter {
        let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)]));
        DataFusionDynamicFilter {
            expression,
            schema,
            scope_projection: root(),
            converter: Arc::new(DefaultExpressionConverter::default()),
            narrowed_fields: None,
        }
    }

    fn convert(expression: Arc<dyn PhysicalExpr>) -> Option<Expression> {
        filter(Arc::clone(&expression)).convert_conjuncts(&expression)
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
    fn uses_declared_input_for_updated_df_predicate() -> anyhow::Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("unused_before", DataType::Int32, false),
            Field::new("key", DataType::Int32, false),
            Field::new("unused_after", DataType::Int32, false),
        ]));
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("key", 1));
        let dynamic = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&key)],
            df_lit(true),
        ));
        let filter = convert_dynamic_filter(
            Arc::clone(&dynamic) as Arc<dyn PhysicalExpr>,
            schema,
            Arc::new(DefaultExpressionConverter::default()),
        );
        assert_eq!(filter.children(), &[get_item("key", root())]);

        let input = StructArray::from_fields(&[("key", buffer![1i32, 2i32, 3i32].into_array())])?
            .into_array();
        let bound = filter.bind(input.dtype())?;
        let mut ctx = VortexSession::default().create_execution_ctx();
        assert_arrays_eq!(
            input.clone().apply_bound(&bound)?,
            BoolArray::from_iter([Some(true), Some(true), Some(true)]),
            &mut ctx
        );

        let modulo = Arc::new(BinaryExpr::new(key, DFOperator::Modulo, df_lit(2i32)));
        dynamic.update(Arc::new(BinaryExpr::new(
            modulo,
            DFOperator::Eq,
            df_lit(1i32),
        )))?;
        assert_arrays_eq!(
            input.apply_bound(&bound)?,
            BoolArray::from_iter([Some(true), Some(false), Some(true)]),
            &mut ctx
        );
        Ok(())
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
        let current = filter(and(at_least(1), at_most(5))).current(&scope)?;
        assert!(current.is::<Between>(), "{current}");
        Ok(())
    }
}
