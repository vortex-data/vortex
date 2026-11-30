// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::DictionaryArray;
use arrow_array::FixedSizeBinaryArray;
use arrow_array::Float64Array;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::ListArray;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::UInt32Array;
use arrow_array::types::Int64Type;
use arrow_array::types::UInt32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::IntervalUnit;
use arrow_schema::Metadata;
use arrow_schema::Schema;
use arrow_schema::TimeUnit as ArrowTimeUnit;
use arrow_schema::extension::EXTENSION_TYPE_METADATA_KEY;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use arrow_schema::extension::Uuid as ArrowUuid;
use datafusion::common::DFSchema;
use datafusion::execution::context::ExecutionProps;
use datafusion::logical_expr::simplify::SimplifyContext;
use datafusion::optimizer::simplify_expressions::ExprSimplifier;
use datafusion::physical_expr::create_physical_expr;
use datafusion::prelude::SessionContext;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::buffer::NullBuffer;
use datafusion_common::arrow::buffer::OffsetBuffer;
use datafusion_common::arrow::compute::cast;
use datafusion_common::arrow::datatypes::i256 as arrow_i256;
use datafusion_common::config::ConfigOptions;
use datafusion_common::metadata::FieldMetadata;
use datafusion_expr::HigherOrderUDF;
use datafusion_expr::Operator as DFOperator;
use datafusion_expr::ScalarUDF;
use datafusion_functions::core::coalesce::CoalesceFunc;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_plan::expressions as df_expr;
use datafusion_physical_plan::expressions::BinaryExpr as DFBinaryExpr;
use datafusion_physical_plan::expressions::Column as DFColumn;
use datafusion_physical_plan::expressions::Literal as DFLiteral;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray as VortexStructArray;
use vortex::array::builtins::ArrayBuiltins;
use vortex::dtype::DecimalDType;
use vortex::dtype::PType;
use vortex::dtype::extension::ExtDTypeRef;
use vortex::dtype::session::DTypeSessionExt;
use vortex::encodings::uuid::Uuid;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;
use vortex::expr::ArrayExprExt;
use vortex::expr::between;
use vortex::expr::proto::ExprSerializeProtoExt;
use vortex::extension::datetime::TimeUnit;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex::functions::list_contains::ListContains;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::numeric::Numeric;
use vortex::session::registry::CachedId;
use vortex::session::registry::Id;
use vortex_array::assert_arrays_eq;
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowExportVTable;
use vortex_arrow::ArrowImport;
use vortex_arrow::ArrowImportVTable;
use vortex_arrow::ArrowSession;

use super::*;
use crate::common_tests::ANY_STORAGE_ID;
use crate::common_tests::AnyStorage;
use crate::convert::TryToDataFusion;

fn test_schema() -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
        Field::new("active", DataType::Boolean, false),
        Field::new(
            "created_at",
            DataType::Timestamp(ArrowTimeUnit::Millisecond, None),
            true,
        ),
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ])
}

fn array_length_expr(args: Vec<Arc<dyn PhysicalExpr>>, schema: &Schema) -> Arc<dyn PhysicalExpr> {
    Arc::new(
        ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(ArrayLength::new())),
            args,
            schema,
            Arc::new(ConfigOptions::new()),
        )
        .unwrap(),
    )
}

fn array_transform_expr(
    list: Arc<dyn PhysicalExpr>,
    param: &str,
    index: usize,
    body: impl FnOnce(Arc<dyn PhysicalExpr>) -> DFResult<Arc<dyn PhysicalExpr>>,
    schema: &Schema,
) -> DFResult<Arc<dyn PhysicalExpr>> {
    let (DataType::List(element) | DataType::LargeList(element)) = list.data_type(schema)? else {
        return Err(exec_datafusion_err!("array_transform requires a list"));
    };
    let variable = Arc::new(df_expr::LambdaVariable::new(
        index,
        Arc::new(element.as_ref().clone().with_name(param)),
    ));
    let lambda = df_expr::LambdaExpr::try_new(vec![param.to_string()], body(variable)?)?;
    Ok(Arc::new(HigherOrderFunctionExpr::try_new_with_schema(
        Arc::new(HigherOrderUDF::new_from_impl(ArrayTransform::new())),
        vec![list, Arc::new(lambda)],
        schema,
        Arc::new(ConfigOptions::new()),
    )?))
}

fn get_field_expr(
    source: Arc<dyn PhysicalExpr>,
    path: &[&str],
    schema: &Schema,
) -> DFResult<Arc<dyn PhysicalExpr>> {
    let mut args = vec![source];
    args.extend(path.iter().map(|name| {
        Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
            (*name).into(),
        )))) as Arc<dyn PhysicalExpr>
    }));
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        args,
        schema,
        Arc::new(ConfigOptions::new()),
    )?))
}

fn converts(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> DFResult<bool> {
    Ok(DefaultExpressionConverter::default()
        .try_convert(expr, schema)?
        .is_some())
}

fn convert(expr: Arc<dyn PhysicalExpr>, schema: &Schema) -> DFResult<Expression> {
    DefaultExpressionConverter::default()
        .try_convert(&expr, schema)?
        .ok_or_else(|| exec_datafusion_err!("Expected native conversion for {expr}"))
}

fn convert_literal(expr: Arc<dyn PhysicalExpr>) -> anyhow::Result<Scalar> {
    convert(expr, &Schema::empty())?
        .as_opt::<Literal>()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Expected a literal expression"))
}

fn int_literals(values: impl IntoIterator<Item = Option<i32>>) -> Vec<Arc<dyn PhysicalExpr>> {
    values
        .into_iter()
        .map(|value| Arc::new(df_expr::Literal::new(ScalarValue::Int32(value))) as _)
        .collect()
}

fn dict_utf8(key: DataType) -> DataType {
    DataType::Dictionary(Box::new(key), Box::new(DataType::Utf8))
}

fn ree_dict_utf8(run_ends: DataType) -> DataType {
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", run_ends, false)),
        Arc::new(Field::new("values", dict_utf8(DataType::UInt32), true)),
    )
}

fn ree_utf8(run_ends: DataType) -> DataType {
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", run_ends, false)),
        Arc::new(Field::new("values", DataType::Utf8, true)),
    )
}

fn contains_cast(expr: &Expression) -> bool {
    expr.is::<Cast>() || expr.children().iter().any(contains_cast)
}

fn plan_predicate(predicate: &str, schema: &Schema) -> DFResult<Arc<dyn PhysicalExpr>> {
    let df_schema = DFSchema::try_from(schema.clone())?;
    plan_expr(
        SessionContext::new().parse_sql_expr(predicate, &df_schema)?,
        schema,
    )
}

fn plan_expr(
    expr: datafusion::logical_expr::Expr,
    schema: &Schema,
) -> DFResult<Arc<dyn PhysicalExpr>> {
    let df_schema = Arc::new(DFSchema::try_from(schema.clone())?);
    let simplifier = ExprSimplifier::new(
        SimplifyContext::builder()
            .with_schema(Arc::clone(&df_schema))
            .build(),
    );
    let expr = simplifier.simplify(simplifier.coerce(expr, &df_schema)?)?;
    create_physical_expr(
        &expr,
        &df_schema,
        &ExecutionProps::new(),
        &Default::default(),
    )
}

fn assert_native_matches_with_session(
    session: &VortexSession,
    expr: Arc<dyn PhysicalExpr>,
    batch: RecordBatch,
    check_constant: bool,
) -> anyhow::Result<()> {
    let converted = DefaultExpressionConverter::new(session.clone())
        .try_convert(&expr, &batch.schema())?
        .ok_or_else(|| anyhow::anyhow!("Expected native conversion for {expr}"))?;
    let modes: &[bool] = if check_constant {
        &[false, true]
    } else {
        &[false]
    };
    for &constant in modes {
        let batches = if constant {
            (0..batch.num_rows()).map(|i| batch.slice(i, 1)).collect()
        } else {
            vec![batch.clone()]
        };
        for batch in batches {
            let mut ctx = session.create_execution_ctx();
            let mut input = session
                .arrow()
                .from_arrow_record_batch(batch.clone(), &batch.schema())?;
            if constant {
                input = ConstantArray::new(input.execute_scalar(0, &mut ctx)?, 1).into_array();
            }
            let actual = input
                .apply(&converted)?
                .execute::<Canonical>(&mut ctx)
                .map(IntoArray::into_array);
            let expected = expr
                .evaluate(&batch)
                .and_then(|value| value.into_array(batch.num_rows()));
            match (actual, expected) {
                (Ok(actual), Ok(expected)) => {
                    let expected = session
                        .arrow()
                        .from_arrow_array(expected, expr.return_field(&batch.schema())?.as_ref())?;
                    let actual_dtype = actual.dtype().as_nullable();
                    let expected_dtype = expected.dtype().as_nullable();
                    assert_arrays_eq!(
                        actual.cast(actual_dtype)?,
                        expected.cast(expected_dtype)?,
                        &mut ctx
                    );
                }
                (Err(_), Err(_)) => {}
                (actual, expected) => anyhow::bail!(
                    "Evaluation mismatch for {expr}: Vortex {actual:?}, DataFusion {expected:?}"
                ),
            }
        }
    }
    Ok(())
}

fn assert_native_matches(expr: Arc<dyn PhysicalExpr>, batch: RecordBatch) -> anyhow::Result<()> {
    assert_native_matches_with_session(&VortexSession::default(), expr, batch, true)
}

#[test]
fn test_row_index_conversion_and_raw_projection() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "__vortex_row_index",
        DataType::Int32,
        false,
    )]);
    let expr = crate::row_index();
    assert_eq!(expr.data_type(&schema)?, DataType::UInt64);
    assert!(!expr.nullable(&schema)?);
    assert!(expr.is_volatile_node());
    assert!(expr.children().is_empty());
    assert!(
        expr.evaluate(&RecordBatch::new_empty(Arc::new(schema.clone())))
            .is_err()
    );
    assert!(
        Arc::clone(&expr)
            .with_new_children(vec![Arc::clone(&expr)])
            .is_err()
    );
    assert!(Arc::ptr_eq(
        &Arc::clone(&expr).with_new_children(vec![])?,
        &expr
    ));
    let converter = DefaultExpressionConverter::default();
    assert_eq!(
        converter.try_convert(&expr, &schema)?,
        Some(row_idx::row_idx())
    );

    // A nested row-index leaf must be rewritten even when its output alias collides
    // with a real file column and projection pushdown is disabled.
    let nested: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        expr,
        DFOperator::Plus,
        Arc::new(df_expr::Literal::new(ScalarValue::UInt64(Some(1)))),
    ));
    let processed = converter.no_pushdown_projection(
        vec![ProjectionExpr::new(nested, "__vortex_row_index")].into(),
        &schema,
    )?;
    assert_eq!(
        processed.scan_reference_schema.field(0).name(),
        "__vortex_row_index_"
    );
    assert_eq!(
        processed.scan_reference_schema.field(0).data_type(),
        &DataType::UInt64
    );
    assert!(!processed.scan_reference_schema.field(0).is_nullable());
    let columns = collect_columns(&processed.leftover_projection.as_ref()[0].expr);
    assert_eq!(columns.len(), 1);
    assert_eq!(
        columns.iter().next().expect("row-index column").name(),
        "__vortex_row_index_"
    );
    Ok(())
}

struct FailingConverter;

impl ExpressionConverter for FailingConverter {
    fn try_convert(
        &self,
        _expr: &Arc<dyn PhysicalExpr>,
        _schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        Err(exec_datafusion_err!("Expression conversion must not run"))
    }
}

#[test]
fn test_duplicate_aliases_fall_back_before_conversion() -> DFResult<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("b", 1)),
                DFOperator::Plus,
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
            )),
            "duplicate",
        ),
        ProjectionExpr::new(Arc::new(df_expr::Column::new("a", 0)), "duplicate"),
        ProjectionExpr::new(Arc::new(df_expr::Column::new("b", 1)), "duplicate"),
    ]);
    let output_schema = projection.project_schema(&schema)?;
    let processed =
        FailingConverter.split_projection(projection.clone(), &schema, &output_schema)?;
    assert_eq!(
        processed.scan_projection,
        pack(
            [("a", get_item("a", root())), ("b", get_item("b", root()))],
            Nullability::NonNullable,
        )
    );
    assert_eq!(processed.scan_reference_schema, schema);
    assert_eq!(processed.leftover_projection, projection);
    Ok(())
}

#[test]
fn test_operator_and_data_type_support() {
    for (df_op, expected) in [
        (
            DFOperator::Eq,
            Some(BinaryOperator::Compare(CompareOperator::Eq)),
        ),
        (
            DFOperator::NotEq,
            Some(BinaryOperator::Compare(CompareOperator::NotEq)),
        ),
        (
            DFOperator::Lt,
            Some(BinaryOperator::Compare(CompareOperator::Lt)),
        ),
        (
            DFOperator::LtEq,
            Some(BinaryOperator::Compare(CompareOperator::Lte)),
        ),
        (
            DFOperator::Gt,
            Some(BinaryOperator::Compare(CompareOperator::Gt)),
        ),
        (
            DFOperator::GtEq,
            Some(BinaryOperator::Compare(CompareOperator::Gte)),
        ),
        (
            DFOperator::And,
            Some(BinaryOperator::Boolean(BooleanOperator::And)),
        ),
        (
            DFOperator::Or,
            Some(BinaryOperator::Boolean(BooleanOperator::Or)),
        ),
        (
            DFOperator::Plus,
            Some(BinaryOperator::Numeric(NumericOperator::Add)),
        ),
        (
            DFOperator::Minus,
            Some(BinaryOperator::Numeric(NumericOperator::Sub)),
        ),
        (
            DFOperator::Multiply,
            Some(BinaryOperator::Numeric(NumericOperator::Mul)),
        ),
        (
            DFOperator::Divide,
            Some(BinaryOperator::Numeric(NumericOperator::Div)),
        ),
        (DFOperator::Modulo, None),
        (DFOperator::BitwiseAnd, None),
        (DFOperator::RegexMatch, None),
        (DFOperator::LikeMatch, None),
    ] {
        assert_eq!(try_operator_from_df(&df_op), expected, "{df_op:?}");
    }

    let list_i32 = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
    for (data_type, expected) in [
        (DataType::Null, true),
        (DataType::Boolean, true),
        (DataType::Int8, true),
        (DataType::Int16, true),
        (DataType::Int32, true),
        (DataType::Int64, true),
        (DataType::UInt8, true),
        (DataType::UInt16, true),
        (DataType::UInt32, true),
        (DataType::UInt64, true),
        (DataType::Float32, true),
        (DataType::Float64, true),
        (DataType::Utf8, true),
        (DataType::Utf8View, true),
        (DataType::Binary, true),
        (DataType::BinaryView, true),
        (DataType::Date32, true),
        (DataType::Date64, true),
        (DataType::Timestamp(ArrowTimeUnit::Millisecond, None), true),
        (
            DataType::Timestamp(ArrowTimeUnit::Microsecond, Some(Arc::from("UTC"))),
            true,
        ),
        (DataType::Time32(ArrowTimeUnit::Second), true),
        (DataType::Time64(ArrowTimeUnit::Nanosecond), true),
        (list_i32.clone(), false),
        (
            DataType::Struct(vec![Field::new("field", DataType::Int32, true)].into()),
            false,
        ),
        (dict_utf8(DataType::UInt32), true),
        (
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Int32)),
            true,
        ),
        (
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(list_i32.clone())),
            false,
        ),
        (ree_utf8(DataType::Int32), true),
        (
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", list_i32, true)),
            ),
            false,
        ),
        (ree_dict_utf8(DataType::Int32), true),
        (
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", ree_utf8(DataType::Int32), true)),
            ),
            false,
        ),
        (
            DataType::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(ree_utf8(DataType::Int32)),
            ),
            false,
        ),
    ] {
        assert_eq!(supported_data_types(&data_type), expected, "{data_type:?}");
    }
}

#[test]
fn test_in_list_ast_and_arrow_types() -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));

    // Set lookup + negation.
    for negated in [false, true] {
        let expr = Arc::new(df_expr::InListExpr::try_new(
            Arc::new(df_expr::Column::new("a", 0)),
            int_literals([Some(1), Some(3), Some(7)]),
            negated,
            &schema,
        )?);
        let list = Scalar::list(
            Arc::clone(&element_dtype),
            vec![1i32.into(), 3i32.into(), 7i32.into()],
            Nullability::NonNullable,
        );
        let membership = vortex::expr::in_list(get_item("a", root()), lit(list));
        let expected = if negated { not(membership) } else { membership };
        assert_eq!(convert(expr, &schema)?, expected);
    }

    // Deduplication preserves a single null and sorted unique values.
    let dedup = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(7), None, Some(1), Some(7), None, Some(1)]),
        false,
        &schema,
    )?);
    let dedup_list = Scalar::list(
        Arc::new(DType::Primitive(PType::I32, Nullability::Nullable)),
        vec![
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Scalar::from(Some(1i32)),
            Scalar::from(Some(7i32)),
        ],
        Nullability::NonNullable,
    );
    assert_eq!(
        convert(dedup, &schema)?,
        vortex::expr::in_list(get_item("a", root()), lit(dedup_list))
    );

    // Contiguous integer IN-list rewrites to BETWEEN.
    let contiguous = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(3), Some(1), Some(2), Some(2)]),
        false,
        &schema,
    )?);
    assert_eq!(
        convert(contiguous, &schema)?,
        between(
            get_item("a", root()),
            lit(1i32),
            lit(3i32),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
        )
    );

    // `try_new_from_array` converts to set lookup for Utf8 and Utf8View.
    for data_type in [DataType::Utf8, DataType::Utf8View] {
        let s = Schema::new(vec![Field::new("a", data_type.clone(), true)]);
        let values = cast(
            &StringArray::from(vec![Some("x"), None, Some("y"), Some("x")]),
            &data_type,
        )?;
        let expr = Arc::new(df_expr::InListExpr::try_new_from_array(
            Arc::new(df_expr::Column::new("a", 0)),
            values,
            false,
            &s,
        )?);
        let converted = convert(expr, &s)?;
        assert!(converted.is::<ListContains>(), "got {converted}");
    }

    // Large (1024-element) IN-list matches DataFusion.
    let session = VortexSession::default();
    let large_batch =
        arrow_array::record_batch!(("a", Int32, vec![Some(0), Some(1023), Some(1024), None]))?;
    for negated in [false, true] {
        let expr = Arc::new(df_expr::InListExpr::try_new(
            Arc::new(df_expr::Column::new("a", 0)),
            int_literals((0..1024).map(Some)),
            negated,
            &large_batch.schema(),
        )?);
        assert_native_matches_with_session(&session, expr, large_batch.clone(), false)?;
    }

    // Untyped `ScalarValue::Null` in IN-list (not coerced by SQL) matches DataFusion.
    let untyped_null_batch =
        arrow_array::record_batch!(("a", Int32, vec![Some(1), Some(2), None]))?;
    for negated in [false, true] {
        for mixed in [false, true] {
            for literal_input in [false, true] {
                let mut list: Vec<Arc<dyn PhysicalExpr>> =
                    vec![Arc::new(df_expr::Literal::new(ScalarValue::Null))];
                if mixed {
                    list.push(Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))));
                }
                let value: Arc<dyn PhysicalExpr> = if literal_input {
                    Arc::new(df_expr::Literal::new(ScalarValue::Int32(None)))
                } else {
                    Arc::new(df_expr::Column::new("a", 0))
                };
                let expr = Arc::new(df_expr::InListExpr::try_new(
                    value,
                    list,
                    negated,
                    &untyped_null_batch.schema(),
                )?);
                assert_native_matches_with_session(
                    &session,
                    expr,
                    untyped_null_batch.clone(),
                    true,
                )?;
            }
        }
    }

    // All supported Arrow ScalarValue data types (including Decimal32/64/256 & Dictionary).
    let type_cases = [
        (
            ScalarValue::Boolean(Some(true)),
            ScalarValue::Boolean(Some(false)),
        ),
        (
            ScalarValue::UInt64(Some(u64::MAX)),
            ScalarValue::UInt64(Some(0)),
        ),
        (
            ScalarValue::Utf8(Some("a".into())),
            ScalarValue::Utf8(Some("b".into())),
        ),
        (
            ScalarValue::Utf8View(Some("a".into())),
            ScalarValue::Utf8View(Some("b".into())),
        ),
        (
            ScalarValue::LargeUtf8(Some("a".into())),
            ScalarValue::LargeUtf8(Some("b".into())),
        ),
        (
            ScalarValue::Binary(Some(vec![0])),
            ScalarValue::Binary(Some(vec![1])),
        ),
        (
            ScalarValue::BinaryView(Some(vec![0])),
            ScalarValue::BinaryView(Some(vec![1])),
        ),
        (
            ScalarValue::LargeBinary(Some(vec![0])),
            ScalarValue::LargeBinary(Some(vec![1])),
        ),
        (
            ScalarValue::Decimal32(Some(1234), 5, 2),
            ScalarValue::Decimal32(Some(5678), 5, 2),
        ),
        (
            ScalarValue::Decimal64(Some(1234), 10, 2),
            ScalarValue::Decimal64(Some(5678), 10, 2),
        ),
        (
            ScalarValue::Decimal128(Some(1234), 20, 2),
            ScalarValue::Decimal128(Some(5678), 20, 2),
        ),
        (
            ScalarValue::Decimal256(Some(arrow_i256::from_i128(1234)), 50, 2),
            ScalarValue::Decimal256(Some(arrow_i256::from_i128(5678)), 50, 2),
        ),
        (ScalarValue::Date32(Some(1)), ScalarValue::Date32(Some(2))),
        (
            ScalarValue::Time64Microsecond(Some(1)),
            ScalarValue::Time64Microsecond(Some(2)),
        ),
        (
            ScalarValue::TimestampNanosecond(Some(1), Some("UTC".into())),
            ScalarValue::TimestampNanosecond(Some(2), Some("UTC".into())),
        ),
        (
            ScalarValue::Dictionary(
                Box::new(DataType::Int8),
                Box::new(ScalarValue::Utf8(Some("a".into()))),
            ),
            ScalarValue::Dictionary(
                Box::new(DataType::Int8),
                Box::new(ScalarValue::Utf8(Some("b".into()))),
            ),
        ),
    ];
    for (member, absent) in type_cases {
        let null = ScalarValue::try_new_null(&member.data_type())?;
        let batch = RecordBatch::try_from_iter([(
            "a",
            ScalarValue::iter_to_array([member.clone(), absent, null.clone()])?,
        )])?;
        for negated in [false, true] {
            let expr = Arc::new(df_expr::InListExpr::try_new(
                Arc::new(df_expr::Column::new("a", 0)),
                vec![
                    Arc::new(df_expr::Literal::new(member.clone())),
                    Arc::new(df_expr::Literal::new(null.clone())),
                ],
                negated,
                &batch.schema(),
            )?);
            assert_native_matches_with_session(&session, expr, batch.clone(), false)?;
        }
    }

    // Float IN-list with both zeros and non-canonical NaN bit payloads.
    assert_float_in_list_matches_datafusion(&session)?;
    for zero in [0.0f64, -0.0f64] {
        let fschema = Schema::new(vec![Field::new("value", DataType::Float64, false)]);
        let expr = Arc::new(df_expr::InListExpr::try_new(
            Arc::new(df_expr::Column::new("value", 0)),
            vec![
                Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(zero)))),
                Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(1.0)))),
            ],
            false,
            &fschema,
        )?) as Arc<dyn PhysicalExpr>;
        let converted = convert(expr, &fschema)?;
        let mut ctx = session.create_execution_ctx();
        let values = VortexStructArray::from_fields(&[(
            "value",
            PrimitiveArray::from_iter([-0.0f64, 0.0, 1.0, 2.0]).into_array(),
        )])?
        .into_array();
        assert_arrays_eq!(
            values.apply(&converted)?,
            BoolArray::from_iter([true, true, true, false]),
            &mut ctx
        );
    }

    Ok(())
}

fn assert_float_in_list_matches_datafusion(session: &VortexSession) -> anyhow::Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Float64,
        true,
    )]));
    let values = Float64Array::from(vec![
        Some(-0.0),
        Some(0.0),
        Some(f64::NAN),
        Some(-f64::NAN),
        Some(1.0),
        None,
    ]);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)])?;
    for len in [2, 8] {
        for negated in [false, true] {
            let list = [1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0][..len]
                .iter()
                .map(|value| {
                    Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(*value))))
                        as Arc<dyn PhysicalExpr>
                })
                .collect();
            let expr = Arc::new(df_expr::InListExpr::try_new(
                Arc::new(df_expr::Column::new("value", 0)),
                list,
                negated,
                &schema,
            )?);
            assert_native_matches_with_session(session, expr, batch.clone(), true)?;
        }
    }
    Ok(())
}

#[test]
fn test_literal_conversion_round_trip() -> anyhow::Result<()> {
    let round_trip_values = [
        ScalarValue::Null,
        ScalarValue::Boolean(Some(true)),
        ScalarValue::Boolean(Some(false)),
        ScalarValue::UInt32(Some(42)),
        ScalarValue::Int32(Some(-42)),
        ScalarValue::Int64(Some(-123)),
        ScalarValue::Float64(Some(2.5)),
        ScalarValue::Utf8(Some("test string".into())),
        ScalarValue::Binary(Some(vec![1, 2, 3])),
        ScalarValue::Decimal32(Some(1234), 5, 2),
        ScalarValue::Decimal64(Some(12345), 10, 2),
        ScalarValue::Decimal128(Some(12345), 20, 2),
        ScalarValue::Decimal256(Some(arrow_i256::from_i128(12345)), 50, 10),
        ScalarValue::Date32(Some(18628)),
        ScalarValue::Date64(Some(1609459200000)),
        ScalarValue::Time32Second(Some(3661)),
        ScalarValue::Time32Millisecond(Some(3661000)),
        ScalarValue::Time64Microsecond(Some(3661000000)),
        ScalarValue::Time64Nanosecond(Some(3661000000000)),
        ScalarValue::TimestampSecond(Some(1609459200), None),
        ScalarValue::TimestampMillisecond(Some(1609459200000), None),
        ScalarValue::TimestampMicrosecond(Some(1609459200000000), None),
        ScalarValue::TimestampNanosecond(Some(1609459200000000000), None),
        ScalarValue::TimestampNanosecond(Some(1609459200000000000), Some("UTC".into())),
    ];
    for value in round_trip_values {
        for null in [false, true] {
            let value = if null {
                ScalarValue::try_from(&value.data_type())?
            } else {
                value.clone()
            };
            let converted = convert_literal(Arc::new(df_expr::Literal::new(value.clone())))?;
            assert_eq!(converted.is_null(), value.is_null());
            assert_eq!(converted.try_to_df()?, value);
        }
    }

    let storage_variants = [
        (
            ScalarValue::Utf8View(Some("test string".into())),
            Scalar::from("test string"),
        ),
        (
            ScalarValue::LargeUtf8(Some("test string".into())),
            Scalar::from("test string"),
        ),
        (
            ScalarValue::BinaryView(Some(vec![1, 2, 3])),
            Scalar::binary(vec![1, 2, 3], Nullability::NonNullable),
        ),
        (
            ScalarValue::LargeBinary(Some(vec![1, 2, 3])),
            Scalar::binary(vec![1, 2, 3], Nullability::NonNullable),
        ),
        (
            ScalarValue::Dictionary(
                Box::new(DataType::Int8),
                Box::new(ScalarValue::Utf8(Some("test string".into()))),
            ),
            Scalar::from("test string"),
        ),
    ];
    for (value, expected) in storage_variants {
        for null in [false, true] {
            let (value, expected) = if null {
                (
                    ScalarValue::try_from(&value.data_type())?,
                    Scalar::null(expected.dtype().as_nullable()),
                )
            } else {
                (value.clone(), expected.clone())
            };
            let converted = convert_literal(Arc::new(df_expr::Literal::new(value)))?;
            assert!(
                converted.eq_ignore_nullability(&expected),
                "{converted} != {expected}"
            );
        }
    }
    Ok(())
}

const REJECT_VALUE_EXTENSION_NAME: &str = "test.reject_value";
static REJECT_VALUE_ID: CachedId = CachedId::new(REJECT_VALUE_EXTENSION_NAME);

#[derive(Debug)]
struct ValueRejectingImporter;

impl ArrowImportVTable for ValueRejectingImporter {
    fn arrow_ext_id(&self) -> Id {
        *REJECT_VALUE_ID
    }

    fn from_arrow_field(
        &self,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<Option<DType>> {
        session
            .from_arrow_datatype(field.data_type(), field.is_nullable().into())
            .map(Some)
    }

    fn from_arrow_array(
        &self,
        _array: ArrowArrayRef,
        _field: &Field,
        _dtype: &DType,
        _session: &ArrowSession,
    ) -> VortexResult<ArrowImport> {
        vortex_bail!("{REJECT_VALUE_EXTENSION_NAME} rejects every value")
    }
}

const ABSOLUTE_EXTENSION_NAME: &str = "test.absolute";
static ABSOLUTE_ID: CachedId = CachedId::new(ABSOLUTE_EXTENSION_NAME);

#[derive(Debug)]
struct AbsoluteValueImporter;

impl ArrowImportVTable for AbsoluteValueImporter {
    fn arrow_ext_id(&self) -> Id {
        *ABSOLUTE_ID
    }

    fn from_arrow_field(
        &self,
        field: &Field,
        session: &ArrowSession,
    ) -> VortexResult<Option<DType>> {
        session
            .from_arrow_datatype(field.data_type(), field.is_nullable().into())
            .map(Some)
    }

    fn from_arrow_array(
        &self,
        array: ArrowArrayRef,
        field: &Field,
        _dtype: &DType,
        session: &ArrowSession,
    ) -> VortexResult<ArrowImport> {
        let Some(values) = array.as_any().downcast_ref::<Int32Array>() else {
            vortex_bail!(
                "{ABSOLUTE_EXTENSION_NAME} imports Int32, got {}",
                array.data_type()
            );
        };
        let absolute: Int32Array = values.unary(i32::wrapping_abs);
        session
            .from_arrow_array(Arc::new(absolute), field.is_nullable())
            .map(ArrowImport::Imported)
    }
}

#[test]
fn test_extension_literal_metadata_and_importers() -> anyhow::Result<()> {
    let expected_storage = Scalar::fixed_size_list(
        DType::Primitive(PType::U8, Nullability::NonNullable),
        b"0123456789abcdef"
            .iter()
            .copied()
            .map(Scalar::from)
            .collect(),
        Nullability::NonNullable,
    );

    // Top-level and struct-child UUID literals preserve extension metadata.
    for null in [false, true] {
        let mut id_field = Field::new("id", DataType::FixedSizeBinary(16), false);
        id_field.try_with_extension_type(ArrowUuid)?;
        let fields = vec![Arc::new(id_field)].into();
        let array = if null {
            StructArray::new_null(fields, 1)
        } else {
            let ids = FixedSizeBinaryArray::try_from_iter([*b"0123456789abcdef"].into_iter())?;
            StructArray::try_new(fields, vec![Arc::new(ids)], None)?
        };
        let converted = convert_literal(Arc::new(df_expr::Literal::new(ScalarValue::Struct(
            Arc::new(array),
        ))))?;
        assert_eq!(converted.is_null(), null);
        let id_dtype = converted
            .dtype()
            .as_struct_fields()
            .field_by_index(0)
            .ok_or_else(|| anyhow::anyhow!("Expected id field"))?;
        assert!(id_dtype.as_extension().is::<Uuid>());
        assert!(!id_dtype.is_nullable());
        if !null {
            let id = converted
                .as_struct()
                .field("id")
                .ok_or_else(|| anyhow::anyhow!("Expected id value"))?;
            assert_eq!(id.as_extension().to_storage_scalar(), expected_storage);
        }

        let mut field = Field::new("id", DataType::FixedSizeBinary(16), null);
        field.try_with_extension_type(ArrowUuid)?;
        let value = ScalarValue::FixedSizeBinary(16, (!null).then(|| b"0123456789abcdef".to_vec()));
        let converted = convert_literal(Arc::new(df_expr::Literal::new_with_metadata(
            value,
            Some(FieldMetadata::new_from_field(&field)),
        )))?;
        assert_eq!(converted.is_null(), null);
        assert!(converted.dtype().as_extension().is::<Uuid>());
        assert_eq!(converted.dtype().is_nullable(), null);
        if !null {
            assert_eq!(
                converted.as_extension().to_storage_scalar(),
                expected_storage
            );
        }
    }

    // Importer rejecting value stays in DataFusion.
    let session = VortexSession::default();
    session
        .arrow()
        .register_importer(Arc::new(ValueRejectingImporter));
    let reject_field =
        Field::new("v", DataType::Int32, false).with_metadata(Metadata::from_iter([(
            EXTENSION_TYPE_NAME_KEY.to_string(),
            REJECT_VALUE_EXTENSION_NAME.to_string(),
        )]));
    let reject_lit: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new_with_metadata(
        ScalarValue::Int32(Some(1)),
        Some(FieldMetadata::new_from_field(&reject_field)),
    ));
    assert!(
        DefaultExpressionConverter::new(session)
            .try_convert(&reject_lit, &Schema::empty())?
            .is_none()
    );

    // Lossy importer converts only when value round-trips identically (top-level and nested).
    let abs_session = VortexSession::default();
    abs_session
        .arrow()
        .register_importer(Arc::new(AbsoluteValueImporter));
    let abs_converter = DefaultExpressionConverter::new(abs_session);
    let abs_field = Field::new("v", DataType::Int32, false).with_metadata(Metadata::from_iter([(
        EXTENSION_TYPE_NAME_KEY.to_string(),
        ABSOLUTE_EXTENSION_NAME.to_string(),
    )]));
    for (value, expect_native) in [(1, true), (-1, false)] {
        for nested in [false, true] {
            let literal: Arc<dyn PhysicalExpr> = if nested {
                let structure = StructArray::try_new(
                    vec![abs_field.clone()].into(),
                    vec![Arc::new(Int32Array::from(vec![value]))],
                    None,
                )?;
                Arc::new(df_expr::Literal::new(ScalarValue::Struct(Arc::new(
                    structure,
                ))))
            } else {
                Arc::new(df_expr::Literal::new_with_metadata(
                    ScalarValue::Int32(Some(value)),
                    Some(FieldMetadata::new_from_field(&abs_field)),
                ))
            };
            assert_eq!(
                abs_converter
                    .try_convert(&literal, &Schema::empty())?
                    .is_some(),
                expect_native
            );
        }
    }

    // Comparison / membership must not overwrite unregistered literal extension metadata.
    let mut uuid_field = Field::new("id", DataType::FixedSizeBinary(16), true);
    uuid_field.try_with_extension_type(ArrowUuid)?;
    let uuid_schema = Schema::new(vec![uuid_field.clone()]);
    let raw_bytes = ScalarValue::FixedSizeBinary(16, Some(b"0123456789abcdef".to_vec()));
    let valid_lit = Arc::new(df_expr::Literal::new_with_metadata(
        raw_bytes.clone(),
        Some(FieldMetadata::new_from_field(&uuid_field)),
    )) as Arc<dyn PhysicalExpr>;
    let mut bad_field = uuid_field.clone();
    bad_field
        .metadata_mut()
        .insert("ARROW:extension:name", "unregistered.extension");
    let bad_lit = Arc::new(df_expr::Literal::new_with_metadata(
        raw_bytes,
        Some(FieldMetadata::new_from_field(&bad_field)),
    )) as Arc<dyn PhysicalExpr>;
    let col: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("id", 0));
    let cmp: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&col),
        DFOperator::Eq,
        Arc::clone(&bad_lit),
    ));
    let mem: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::clone(&col),
        vec![valid_lit, bad_lit],
        false,
        &uuid_schema,
    )?);
    assert!(!converts(&cmp, &uuid_schema)?);
    assert!(!converts(&mem, &uuid_schema)?);

    // Comparison inherits complete extension metadata when literal carries only unrelated metadata.
    let mut non_null_uuid = Field::new("id", DataType::FixedSizeBinary(16), false);
    non_null_uuid.try_with_extension_type(ArrowUuid)?;
    let bytes = *b"0123456789abcdef";
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![non_null_uuid.clone()])),
        vec![Arc::new(FixedSizeBinaryArray::try_from_iter(
            [bytes].into_iter(),
        )?)],
    )?;
    let mut lit_field = non_null_uuid;
    lit_field.metadata_mut().remove(EXTENSION_TYPE_NAME_KEY);
    lit_field
        .metadata_mut()
        .insert(EXTENSION_TYPE_METADATA_KEY, "unrelated payload");
    let predicate = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("id", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new_with_metadata(
            ScalarValue::FixedSizeBinary(16, Some(bytes.to_vec())),
            Some(FieldMetadata::new_from_field(&lit_field)),
        )),
    ));
    assert_native_matches(predicate, batch)?;

    // Cast to UUID resolves via dtype extension registry instead of static DType::from_arrow.
    let uuid_cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new_with_target_field(
        col,
        Arc::new(uuid_field),
        None,
    ));
    assert!(converts(&uuid_cast, &uuid_schema)?);

    // Mismatched timestamp unit literal must not convert.
    let ts_schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Millisecond, None),
        true,
    )]);
    let ts_pred: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("ts", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::TimestampNanosecond(
            Some(1_000_000),
            None,
        ))),
    ));
    assert!(!converts(&ts_pred, &ts_schema)?);
    Ok(())
}

#[test]
fn test_float_comparison_and_like_conversion() -> anyhow::Result<()> {
    // Plain float comparison uses ZerosEqual mode.
    let f64_schema = Schema::new(vec![Field::new("value", DataType::Float64, false)]);
    let lt_zero: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("value", 0)),
        DFOperator::Lt,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    ));
    assert_eq!(
        convert(lt_zero, &f64_schema)?,
        compare_with_mode(
            CompareOperator::Lt,
            CompareMode::new(FloatOrder::ZerosEqual),
            get_item("value", root()),
            lit(0.0f64),
        )
    );

    // Dictionary and REE<Dict> float comparisons with 0.0 stay in DataFusion.
    let dict_schema = Schema::new(vec![Field::new(
        "value",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64)),
        false,
    )]);
    let dict_eq_zero: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("value", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    ));
    assert!(!converts(&dict_eq_zero, &dict_schema)?);

    let ree_dict_f64 = DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new(
            "values",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64)),
            true,
        )),
    );
    let ree_schema = Schema::new(vec![
        Field::new("a", ree_dict_f64.clone(), true),
        Field::new("b", ree_dict_f64, true),
    ]);
    let ree_col_eq: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Column::new("b", 1)),
    ));
    let ree_lit_eq: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    ));
    assert!(!converts(&ree_col_eq, &ree_schema)?);
    assert!(!converts(&ree_lit_eq, &ree_schema)?);

    // LIKE / ILIKE options and non-nullable cast over nullable input.
    let text_schema = Schema::new(vec![Field::new("text_col", DataType::Utf8, true)]);
    let pattern = Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
        "test%".to_string(),
    )))) as Arc<dyn PhysicalExpr>;
    for negated in [false, true] {
        for case_insensitive in [false, true] {
            let like_expr = df_expr::LikeExpr::new(
                negated,
                case_insensitive,
                Arc::new(df_expr::Column::new("text_col", 0)),
                Arc::clone(&pattern),
            );
            let result = convert(Arc::new(like_expr), &text_schema)?;
            assert_eq!(
                result.as_::<Like>(),
                &LikeOptions {
                    negated,
                    case_insensitive,
                }
            );
        }
    }

    let batch = arrow_array::record_batch!((
        "text_col",
        Utf8View,
        vec![Some("google"), None, Some("example")]
    ))?;
    let cast_non_null = Arc::new(df_expr::CastExpr::new_with_target_field(
        Arc::new(df_expr::Column::new("text_col", 0)),
        Arc::new(Field::new("text_col", DataType::Utf8View, false)),
        None,
    )) as Arc<dyn PhysicalExpr>;
    let like = Arc::new(df_expr::LikeExpr::new(
        false,
        false,
        cast_non_null,
        Arc::new(df_expr::Literal::new(ScalarValue::Utf8View(Some(
            "%google%".to_string(),
        )))),
    ));
    assert_native_matches(like, batch)
}

#[test]
fn test_unreferenced_unsupported_fields_and_extension_columns() -> DFResult<()> {
    for unsupported in [
        DataType::Interval(IntervalUnit::YearMonth),
        DataType::FixedSizeBinary(16),
        DataType::Decimal32(1, 2),
        DataType::Decimal64(1, 2),
        DataType::Decimal128(1, 2),
        DataType::Decimal256(1, 2),
    ] {
        let schema = Schema::new(vec![
            Field::new("unsupported", unsupported, true),
            Field::new("id", DataType::Int32, false),
        ]);
        let ref_expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::IsNotNullExpr::new(Arc::new(
            df_expr::Column::new("unsupported", 0),
        )));
        assert!(!converts(&ref_expr, &schema)?);

        let unref_expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("id", 1)),
            DFOperator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))),
        ));
        assert_eq!(
            convert(unref_expr, &schema)?,
            Compare.new_expr(
                CompareOperator::Eq.into(),
                [get_item("id", root()), lit(42i32)]
            ),
        );
    }

    // Literal ignores unreferenced malformed decimal.
    let bad_schema = Schema::new(vec![Field::new(
        "invalid",
        DataType::Decimal128(1, 2),
        true,
    )]);
    let lit_expr: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42))));
    assert_eq!(convert(lit_expr, &bad_schema)?, lit(42i32));

    // Projection ignores unreferenced unsupported field.
    let proj_schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "unsupported",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        ),
        Field::new("b", DataType::Int32, false),
    ]);
    let projection = ProjectionExprs::from(vec![ProjectionExpr::new(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("b", 2)),
            DFOperator::Plus,
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                DFOperator::Plus,
                Arc::new(df_expr::Column::new("b", 2)),
            )),
        )),
        "sum",
    )]);
    let output_schema = projection.project_schema(&proj_schema)?;
    let processed = DefaultExpressionConverter::default().split_projection(
        projection,
        &proj_schema,
        &output_schema,
    )?;
    let a = get_item("a", root());
    let b = get_item("b", root());
    assert_eq!(
        processed.scan_projection,
        pack(
            [(
                "sum",
                Numeric.new_expr(
                    NumericOperator::Add,
                    [b.clone(), Numeric.new_expr(NumericOperator::Add, [a, b])]
                )
            )],
            Nullability::NonNullable,
        ),
    );
    assert_eq!(processed.scan_reference_schema, output_schema);

    // Referenced UUID column (flat and nested) converts cleanly alongside unreferenced unsupported field.
    for nested in [false, true] {
        let mut uuid_field = Field::new("id", DataType::FixedSizeBinary(16), true);
        uuid_field.try_with_extension_type(ArrowUuid)?;
        let field = if nested {
            Field::new("nested", DataType::Struct(vec![uuid_field].into()), false)
        } else {
            uuid_field
        };
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new(field.name(), 1));
        let expected = get_item(field.name().as_str(), root());
        let schema = Schema::new(vec![
            Field::new("unsupported", DataType::FixedSizeBinary(16), true),
            field,
        ]);
        assert_eq!(convert(expr, &schema)?, expected);
    }
    Ok(())
}

#[test]
fn test_unsupported_expr_fallbacks() -> anyhow::Result<()> {
    let schema = test_schema();
    let id: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("id", 0));
    let name: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("name", 1));
    let tags: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("tags", 5));
    let lit42: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42))));
    let modulo: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&id),
        DFOperator::Modulo,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
    ));

    // Supported sanity checks.
    assert!(converts(&id, &schema)?);
    assert!(converts(&tags, &schema)?);
    assert!(converts(&lit42, &schema)?);
    assert!(converts(
        &array_length_expr(
            vec![
                Arc::clone(&tags),
                Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(1)))),
            ],
            &schema,
        ),
        &schema,
    )?);

    // Cast over modulo, unsupported literals, operators, operands, and dimensions.
    assert!(!converts(
        &(Arc::new(df_expr::CastExpr::new(
            Arc::clone(&modulo),
            DataType::Int64,
            None
        )) as _),
        &schema,
    )?);
    for value in [
        ScalarValue::IntervalYearMonth(Some(1)),
        ScalarValue::FixedSizeBinary(5, Some(vec![1, 2, 3, 4, 5])),
        ScalarValue::FixedSizeBinary(5, None),
    ] {
        assert!(!converts(
            &(Arc::new(df_expr::Literal::new(value)) as _),
            &schema
        )?);
    }
    assert!(!converts(
        &(Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&id),
            DFOperator::AtQuestion,
            Arc::clone(&lit42),
        )) as _),
        &schema,
    )?);
    assert!(!converts(
        &(Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&tags),
            DFOperator::Eq,
            Arc::clone(&lit42),
        )) as _),
        &schema,
    )?);
    assert!(!converts(
        &(Arc::new(df_expr::LikeExpr::new(
            false,
            false,
            Arc::clone(&tags),
            Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some("a%".into())))),
        )) as _),
        &schema,
    )?);
    assert!(!converts(
        &(Arc::new(ScalarFunctionExpr::new(
            "octet_length",
            Arc::new(ScalarUDF::from(OctetLengthFunc::new())),
            vec![Arc::clone(&tags)],
            Arc::new(Field::new("octet_length", DataType::Int32, true)),
            Arc::new(ConfigOptions::new()),
        )) as _),
        &schema,
    )?);
    assert!(!converts(
        &(Arc::new(ScalarFunctionExpr::new(
            "array_length",
            Arc::new(ScalarUDF::from(ArrayLength::new())),
            vec![Arc::clone(&name)],
            Arc::new(Field::new("array_length", DataType::UInt64, true)),
            Arc::new(ConfigOptions::new()),
        )) as _),
        &schema,
    )?);
    for dim in [
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(2)))) as Arc<dyn PhysicalExpr>,
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(0)))),
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(-1)))),
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(None))),
        Arc::new(df_expr::CastExpr::new(
            Arc::clone(&id),
            DataType::Int64,
            None,
        )),
    ] {
        assert!(!converts(
            &array_length_expr(vec![Arc::clone(&tags), dim], &schema),
            &schema,
        )?);
    }

    // Unsupported IN-lists (empty, column member, unsupported/fallible input, unsupported type).
    for nonempty in [false, true] {
        for negated in [false, true] {
            let list = if nonempty {
                vec![Arc::clone(&id)]
            } else {
                vec![]
            };
            let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
                Arc::clone(&id),
                list,
                negated,
                &schema,
            )?);
            assert!(!converts(&expr, &schema)?);
        }
    }
    let batch = arrow_array::record_batch!(("a", Int32, vec![0, 1]))?;
    for op in [DFOperator::Modulo, DFOperator::Divide] {
        for negated in [false, true] {
            let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
                Arc::new(df_expr::BinaryExpr::new(
                    Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(12)))),
                    op,
                    Arc::new(df_expr::Column::new("a", 0)),
                )),
                vec![Arc::new(df_expr::Literal::new(ScalarValue::Null))],
                negated,
                &batch.schema(),
            )?);
            assert!(expr.evaluate(&batch).is_err());
            assert!(!converts(&expr, &batch.schema())?);
        }
    }
    let interval: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(
        ScalarValue::IntervalYearMonth(Some(1)),
    ));
    let interval_in: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::clone(&interval),
        vec![interval],
        false,
        &Schema::empty(),
    )?);
    assert!(!converts(&interval_in, &Schema::empty())?);
    Ok(())
}

#[test]
fn test_unsupported_cast_case_and_nested_fallbacks() -> anyhow::Result<()> {
    // Unsupported casts, safe CastOptions, and list casts.
    let a_schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let a_col: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    for target in [
        DataType::Int8,
        DataType::UInt32,
        DataType::Utf8,
        DataType::Decimal128(10, 2),
    ] {
        assert!(!converts(
            &(Arc::new(df_expr::CastExpr::new(Arc::clone(&a_col), target, None)) as _),
            &a_schema,
        )?);
    }
    assert!(!converts(
        &(Arc::new(df_expr::CastExpr::new(
            Arc::clone(&a_col),
            DataType::Int64,
            Some(datafusion_common::arrow::compute::CastOptions {
                safe: true,
                format_options: DEFAULT_FORMAT_OPTIONS,
            }),
        )) as _),
        &a_schema,
    )?);
    for (source, target) in [
        (
            DataType::new_fixed_size_list(DataType::Int32, 2, true),
            DataType::new_list(DataType::Float64, true),
        ),
        (
            DataType::new_list(DataType::Int32, true),
            DataType::new_list(DataType::Float64, false),
        ),
        (
            DataType::new_list(DataType::Utf8, true),
            DataType::new_list(DataType::Float64, true),
        ),
    ] {
        let s = Schema::new(vec![Field::new("xs", source, true)]);
        assert!(!converts(
            &(Arc::new(df_expr::CastExpr::new(
                Arc::new(df_expr::Column::new("xs", 0)),
                target,
                None,
            )) as _),
            &s,
        )?);
    }

    // CASE/NOT unsupported children, simple CASE, and fallible boolean RHS.
    let zero: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0))));
    let a_mod: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&a_col),
        DFOperator::Modulo,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
    ));
    for child in [0usize, 1, 2] {
        let cond: Arc<dyn PhysicalExpr> = if child == 0 {
            Arc::new(df_expr::IsNullExpr::new(Arc::clone(&a_mod)))
        } else {
            Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(true))))
        };
        let then = if child == 1 {
            Arc::clone(&a_mod)
        } else {
            Arc::clone(&zero)
        };
        let otherwise = if child == 2 {
            Arc::clone(&a_mod)
        } else {
            Arc::clone(&zero)
        };
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
            None,
            vec![(cond, then)],
            Some(otherwise),
        )?);
        assert!(!converts(&expr, &a_schema)?);
    }
    let one: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1))));
    let simple_case: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        Some(Arc::clone(&one)),
        vec![(Arc::clone(&one), one)],
        None,
    )?);
    assert!(!converts(&simple_case, &Schema::empty())?);
    let not_unsupported: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::new(
        df_expr::IsNullExpr::new(a_mod),
    )));
    assert!(!converts(&not_unsupported, &a_schema)?);

    let rhs_batch = arrow_array::record_batch!(("a", Int32, vec![0, 0, 0, 0, 2]))?;
    for (operator, comparison) in [
        (DFOperator::And, DFOperator::NotEq),
        (DFOperator::Or, DFOperator::Eq),
    ] {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::clone(&a_col),
                comparison,
                Arc::clone(&zero),
            )),
            operator,
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::BinaryExpr::new(
                    Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(12)))),
                    DFOperator::Divide,
                    Arc::clone(&a_col),
                )),
                DFOperator::Gt,
                Arc::clone(&zero),
            )),
        ));
        expr.evaluate(&rhs_batch)?;
        assert!(!converts(&expr, &rhs_batch.schema())?);
    }

    // String match with non-literal column needle falls back.
    let needle_schema = Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("needle", DataType::Utf8, true),
    ]);
    for sql in [
        "contains(s, needle)",
        "starts_with(s, needle)",
        "ends_with(s, needle)",
    ] {
        assert!(!converts(
            &plan_predicate(sql, &needle_schema)?,
            &needle_schema
        )?);
    }

    // Nested functions reject unknown children; DynamicFilter skips column identity validation.
    for list in [false, true] {
        let input_type = if list {
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
        } else {
            DataType::Struct(vec![Field::new("leaf", DataType::Int32, true)].into())
        };
        let field = Arc::new(Field::new("a", input_type, true));
        let s = Schema::new(vec![Arc::clone(&field)]);
        let unknown: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "coalesce",
            Arc::new(ScalarUDF::from(CoalesceFunc::new())),
            vec![Arc::new(df_expr::Column::new("a", 0))],
            field,
            Arc::new(ConfigOptions::new()),
        ));
        let expr = if list {
            array_length_expr(vec![unknown], &s)
        } else {
            get_field_expr(unknown, &["leaf"], &s)?
        };
        assert!(!converts(&expr, &s)?);
    }

    let dyn_schema = Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
    ]);
    let mismatched_col: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 1));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&mismatched_col, &dyn_schema)
            .is_err()
    );
    let dyn_expr: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![mismatched_col],
        Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(true)))),
    ));
    assert!(!converts(&dyn_expr, &dyn_schema)?);

    // array_transform reading an outer column or outer lambda parameter falls back.
    let lambda_schema = Schema::new(vec![
        Field::new(
            "xss",
            DataType::new_list(DataType::new_list(DataType::Int64, true), true),
            true,
        ),
        Field::new(
            "xs",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
        Field::new("x", DataType::Int64, true),
    ]);
    let reads_col = array_transform_expr(
        Arc::new(df_expr::Column::new("xs", 1)),
        "x",
        3,
        |x| {
            Ok(Arc::new(df_expr::BinaryExpr::new(
                x,
                DFOperator::Plus,
                Arc::new(df_expr::Column::new("x", 2)),
            )))
        },
        &lambda_schema,
    )?;
    let reads_outer = array_transform_expr(
        Arc::new(df_expr::Column::new("xss", 0)),
        "x",
        3,
        |x| array_transform_expr(Arc::clone(&x), "y", 4, |_| Ok(x), &lambda_schema),
        &lambda_schema,
    )?;
    assert!(!converts(&reads_col, &lambda_schema)?);
    assert!(!converts(&reads_outer, &lambda_schema)?);
    Ok(())
}

#[test]
fn test_malformed_expr_errors() -> DFResult<()> {
    let converter = DefaultExpressionConverter::default();
    let schema = test_schema();

    // Unknown column.
    let missing_col: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("nonexistent", 99));
    assert!(converter.try_convert(&missing_col, &schema).is_err());

    // Invalid arity for octet_length / array_length.
    let null_lit: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Null));
    for (func, arity) in [
        (ScalarUDF::from(OctetLengthFunc::new()), 0usize),
        (ScalarUDF::from(OctetLengthFunc::new()), 2),
        (ScalarUDF::from(ArrayLength::new()), 0),
        (ScalarUDF::from(ArrayLength::new()), 3),
    ] {
        let name = func.name().to_owned();
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            &name,
            Arc::new(func),
            vec![Arc::clone(&null_lit); arity],
            Arc::new(Field::new("", DataType::Int64, true)),
            Arc::new(ConfigOptions::new()),
        ));
        assert!(converter.try_convert(&expr, &Schema::empty()).is_err());
    }

    // Malformed IN-list literal.
    let dec_schema = Schema::new(vec![Field::new("a", DataType::Decimal128(10, 2), false)]);
    let col: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let in_list = Arc::new(df_expr::InListExpr::try_new(
        Arc::clone(&col),
        vec![Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
            Some(1),
            10,
            2,
        )))],
        false,
        &dec_schema,
    )?)
    .with_new_children(vec![
        col,
        Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
            Some(1),
            0,
            0,
        ))),
    ])?;
    assert!(converter.try_convert(&in_list, &dec_schema).is_err());

    // Malformed get_field shapes.
    let struct_schema = Schema::new(vec![Field::new(
        "a",
        DataType::Struct(vec![Field::new("leaf", DataType::Int32, true)].into()),
        true,
    )]);
    let scol: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    for args in [
        vec![],
        vec![Arc::clone(&scol)],
        vec![
            Arc::clone(&scol),
            Arc::new(df_expr::Literal::new(ScalarValue::Utf8(None))),
        ],
        vec![Arc::clone(&scol), Arc::clone(&scol)],
        vec![
            Arc::clone(&scol),
            Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
                "missing".into(),
            )))),
        ],
    ] {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "get_field",
            Arc::new(ScalarUDF::from(GetFieldFunc::new())),
            args,
            Arc::new(Field::new("", DataType::Int32, true)),
            Arc::new(ConfigOptions::new()),
        ));
        assert!(converter.try_convert(&expr, &struct_schema).is_err());
    }

    // Non-boolean NOT / CASE, malformed decimal literal, and invalid struct literal row counts.
    let one: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1))));
    let bad_not: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::clone(&one)));
    let bad_case: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(Arc::clone(&one), one)],
        None,
    )?);
    let bad_dec: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
        Some(1),
        0,
        0,
    )));
    assert!(converter.try_convert(&bad_not, &Schema::empty()).is_err());
    assert!(converter.try_convert(&bad_case, &Schema::empty()).is_err());
    assert!(converter.try_convert(&bad_dec, &Schema::empty()).is_err());
    for len in [0usize, 2] {
        let bad_struct: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(
            ScalarValue::Struct(Arc::new(StructArray::new_empty_fields(len, None))),
        ));
        assert!(
            converter
                .try_convert(&bad_struct, &Schema::empty())
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn test_string_functions_on_encodings_and_proto() -> anyhow::Result<()> {
    let strings = StringArray::from(vec![
        Some("GrEaT-LaKeS"),
        Some("ΟΣ"),
        Some("İÉx%_\\"),
        Some("aXb"),
        Some(""),
        None,
        Some("prefix"),
        Some("suffix"),
        Some("%_\\HEAD"),
        Some("XX\\head"),
        Some(""),
    ]);
    let needles = StringArray::from(vec![
        Some("great"),
        Some("ς"),
        Some("%_\\"),
        Some("_"),
        Some(""),
        Some(""),
        None,
        Some("fix"),
        Some("%_\\"),
        Some("%_\\"),
        Some("x"),
    ]);
    let make_batch = |values: ArrowArrayRef| -> anyhow::Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", values.data_type().clone(), true),
            Field::new("needle", DataType::Utf8, true),
        ]));
        Ok(RecordBatch::try_new(
            schema,
            vec![values, Arc::new(needles.clone())],
        )?)
    };

    let dictionary = DictionaryArray::<UInt32Type>::from_iter(strings.iter());
    let runs = cast(&dictionary, &ree_dict_utf8(DataType::Int32))?;
    let session = VortexSession::default();

    // Proto roundtrip + Dictionary decline vs explicit Utf8View cast + REE<Dict> evaluation.
    let cases = [
        ("lower({input})", true),
        ("lower({input}) = 'great-lakes'", true),
        ("strpos(lower({input}), needle) > 0", false),
        ("contains(lower({input}), '%_\\')", false),
        ("starts_with(lower({input}), '%_\\')", false),
        ("ends_with(lower({input}), '%_\\')", false),
    ];
    for (sql_template, converts_dict) in cases {
        for cast_to_view in [false, true] {
            let sql = sql_template.replace(
                "{input}",
                if cast_to_view {
                    "arrow_cast(s, 'Utf8View')"
                } else {
                    "s"
                },
            );
            for values in [
                Arc::new(dictionary.clone()) as ArrowArrayRef,
                Arc::clone(&runs),
            ] {
                let is_dict = matches!(values.data_type(), DataType::Dictionary(..));
                let batch = make_batch(values)?;
                let expr = plan_predicate(&sql, &batch.schema())?;
                expr.evaluate(&batch)?.into_array(batch.num_rows())?;
                if is_dict && !cast_to_view && !converts_dict {
                    assert!(!converts(&expr, &batch.schema())?, "{sql}: {expr}");
                    continue;
                }
                let native = convert(Arc::clone(&expr), &batch.schema())?;
                let serialized = native.serialize_proto()?;
                assert_eq!(Expression::from_proto(&serialized, &session)?, native);
                assert_native_matches_with_session(&session, expr, batch, true)?;
            }
        }
    }

    // Uncast dictionary arguments (without planner-inserted decoding casts).
    let dict_batch = make_batch(Arc::new(dictionary))?;
    let decoded = make_batch(Arc::new(strings))?;
    let mut ctx = session.create_execution_ctx();
    let dict_vx = session
        .arrow()
        .from_arrow_record_batch(dict_batch.clone(), &dict_batch.schema())?;
    for (function, needle, sql) in [
        (ScalarUDF::from(LowerFunc::new()), None, "lower(s)"),
        (
            ScalarUDF::from(StrposFunc::new()),
            Some("x"),
            "strpos(s, 'x')",
        ),
        (
            ScalarUDF::from(ContainsFunc::new()),
            Some("%_\\"),
            "contains(s, '%_\\')",
        ),
        (
            ScalarUDF::from(StartsWithFunc::new()),
            Some("GrEaT"),
            "starts_with(s, 'GrEaT')",
        ),
        (
            ScalarUDF::from(EndsWithFunc::new()),
            Some("fix"),
            "ends_with(s, 'fix')",
        ),
    ] {
        let mut args = vec![df_expr::col("s", &dict_batch.schema())?];
        args.extend(needle.map(df_expr::lit));
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            Arc::new(function),
            args,
            &dict_batch.schema(),
            Arc::new(ConfigOptions::new()),
        )?);
        let native = convert(expr, &dict_batch.schema())?;
        let actual = dict_vx.clone().apply(&native)?;
        let expected_expr = plan_predicate(sql, &decoded.schema())?;
        let expected = expected_expr
            .evaluate(&decoded)?
            .into_array(decoded.num_rows())?;
        let expected = session.arrow().from_arrow_array(
            expected,
            expected_expr.return_field(&decoded.schema())?.as_ref(),
        )?;
        assert_arrays_eq!(actual, expected, &mut ctx);
    }

    // LargeUtf8 strpos pushes down to Vortex's Int64 branch (convert/exprs/mod.rs).
    let large_schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::LargeUtf8, true),
        Field::new("needle", DataType::LargeUtf8, true),
    ]));
    let large_batch = RecordBatch::try_new(
        Arc::clone(&large_schema),
        vec![
            Arc::new(arrow_array::LargeStringArray::from(vec![
                Some("é📊hello"),
                None,
                Some(""),
            ])),
            Arc::new(arrow_array::LargeStringArray::from(vec![
                Some("h"),
                Some(""),
                Some("x"),
            ])),
        ],
    )?;
    let large_expr = plan_predicate("strpos(s, needle)", &large_schema)?;
    assert_eq!(
        large_expr.return_field(&large_schema)?.data_type(),
        &DataType::Int64
    );
    assert_native_matches_with_session(&session, large_expr, large_batch, true)?;

    Ok(())
}

#[test]
fn test_encoding_cast_conversion_rules() -> DFResult<()> {
    // Coerced string comparisons drop encoding casts (#10634).
    let schema = Schema::new(vec![
        Field::new("ree_dict", ree_dict_utf8(DataType::Int32), true),
        Field::new("dict", dict_utf8(DataType::UInt32), true),
        Field::new("plain", DataType::Utf8, true),
    ]);
    for predicate in [
        "ree_dict = 'x'",
        "ree_dict = 'x' OR ree_dict = 'y'",
        "ree_dict IN ('x', 'y', 'z')",
        "dict = 'x'",
        "plain = 'x'",
    ] {
        let converted = convert(plan_predicate(predicate, &schema)?, &schema)?;
        assert!(
            !contains_cast(&converted),
            "{predicate}: {}",
            converted.display_tree()
        );
    }

    // Infallible encoding casts are dropped.
    for (source, target) in [
        (ree_dict_utf8(DataType::Int32), dict_utf8(DataType::UInt32)),
        (ree_dict_utf8(DataType::Int16), dict_utf8(DataType::UInt32)),
        (
            ree_dict_utf8(DataType::Int64),
            ree_dict_utf8(DataType::Int64),
        ),
        (DataType::Int32, DataType::Int32),
        (DataType::Utf8, DataType::Utf8View),
        (dict_utf8(DataType::UInt32), DataType::Utf8View),
        (ree_dict_utf8(DataType::Int32), DataType::Utf8View),
        (ree_dict_utf8(DataType::Int16), DataType::Utf8View),
    ] {
        let s = Schema::new(vec![Field::new("a", source.clone(), true)]);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            target.clone(),
            None,
        ));
        let converted = convert(expr, &s)?;
        assert!(!contains_cast(&converted), "{source:?} -> {target:?}");
    }

    // Fallible encoding casts stay in DataFusion.
    for (source, target) in [
        (ree_dict_utf8(DataType::Int64), dict_utf8(DataType::UInt32)),
        (ree_dict_utf8(DataType::Int32), dict_utf8(DataType::UInt8)),
        (ree_dict_utf8(DataType::Int32), DataType::Utf8),
        (ree_utf8(DataType::Int32), DataType::Utf8),
        (dict_utf8(DataType::UInt32), dict_utf8(DataType::UInt8)),
        (dict_utf8(DataType::UInt32), DataType::Utf8),
        (DataType::Utf8, dict_utf8(DataType::UInt8)),
        (DataType::LargeUtf8, DataType::Utf8),
        (DataType::LargeUtf8, DataType::Utf8View),
        (DataType::Utf8View, DataType::Utf8),
        (ree_utf8(DataType::Int32), DataType::Utf8View),
        (ree_dict_utf8(DataType::Int64), DataType::Utf8View),
        (
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::LargeUtf8)),
            DataType::Utf8View,
        ),
    ] {
        let s = Schema::new(vec![Field::new("a", source.clone(), true)]);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            target.clone(),
            None,
        ));
        assert!(!converts(&expr, &s)?, "{source:?} -> {target:?}");
    }
    Ok(())
}

/// Filters on dictionary and run-end encoded Arrow columns match DataFusion across type families
/// (plain SQL column comparisons are covered in `vortex-sqllogictest/slt/datafusion/`).
#[test]
fn test_encoded_comparison_matches_datafusion() -> anyhow::Result<()> {
    let session = VortexSession::default();
    let value_types = [
        DataType::Int8,
        DataType::Int32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float64,
        DataType::Decimal128(10, 2),
        DataType::Decimal256(20, 2),
        DataType::Boolean,
        DataType::Date32,
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, None),
        DataType::Timestamp(ArrowTimeUnit::Millisecond, Some("UTC".into())),
        DataType::Time32(ArrowTimeUnit::Second),
        DataType::Time64(ArrowTimeUnit::Nanosecond),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Binary,
        DataType::BinaryView,
    ];

    for value_type in value_types {
        let distinct = if value_type.is_string() || value_type.is_binary() {
            cast(
                &StringArray::from(vec!["x", "y", "unused", "other"]),
                &value_type,
            )?
        } else {
            let ints = Int64Array::from(vec![1, 2, 3, 4]);
            cast(&ints, &value_type)
                .or_else(|_| cast(&cast(&ints, &DataType::Int32)?, &value_type))?
        };
        let dictionary = DictionaryArray::<UInt32Type>::try_new(
            UInt32Array::from(vec![Some(0), Some(0), None, Some(1), Some(1), Some(0)]),
            distinct,
        )?;
        let unused = ScalarValue::try_from_array(dictionary.values(), 2)?;
        let other = ScalarValue::try_from_array(dictionary.values(), 3)?;
        let plain = cast(&dictionary, &value_type)?;
        let first = ScalarValue::try_from_array(&plain, 0)?;
        let second = ScalarValue::try_from_array(&plain, 3)?;
        let null = ScalarValue::try_from(&value_type)?;

        for encoding in ["dictionary", "ree_int16", "ree_int32", "ree_int64"] {
            if value_type == DataType::Boolean && encoding == "dictionary" {
                continue;
            }
            let encoded = match encoding {
                "dictionary" => Arc::new(dictionary.clone()) as ArrowArrayRef,
                "ree_int16" | "ree_int32" | "ree_int64" => {
                    let run_ends = match encoding {
                        "ree_int16" => DataType::Int16,
                        "ree_int32" => DataType::Int32,
                        _ => DataType::Int64,
                    };
                    cast(
                        &plain,
                        &DataType::RunEndEncoded(
                            Arc::new(Field::new("run_ends", run_ends, false)),
                            Arc::new(Field::new("values", value_type.clone(), true)),
                        ),
                    )?
                }
                _ => unreachable!(),
            };
            let schema = Arc::new(Schema::new(vec![Field::new(
                "c",
                encoded.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![encoded])?;

            let column = || datafusion::logical_expr::col("c");
            let literal = |value: &ScalarValue| datafusion::logical_expr::lit(value.clone());
            let check_constants = encoding == "ree_int32";
            for predicate in [
                column().eq(literal(&first)),
                column().not_eq(literal(&first)),
                column().lt(literal(&second)),
                column().gt_eq(literal(&second)),
                literal(&first).lt(column()),
                column()
                    .eq(literal(&first))
                    .or(column().eq(literal(&second))),
            ] {
                let expr = plan_expr(predicate, &schema)?;
                expr.evaluate(&batch)?;
                assert_native_matches_with_session(&session, expr, batch.clone(), check_constants)?;
            }

            for last in [&second, &null] {
                for negated in [false, true] {
                    let list = [&first, &unused, &other, last].map(literal).to_vec();
                    let expr = plan_expr(column().in_list(list, negated), &schema)?;
                    assert!(expr.downcast_ref::<df_expr::InListExpr>().is_some());
                    expr.evaluate(&batch)?;
                    if last.is_null() && encoding.starts_with("ree") {
                        let converted = DefaultExpressionConverter::new(session.clone())
                            .try_convert(&expr, &schema)?;
                        assert!(converted.is_none(), "{expr} should stay in DataFusion");
                    } else {
                        assert_native_matches_with_session(
                            &session,
                            expr,
                            batch.clone(),
                            check_constants,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_integer_arithmetic_overflow_mode() -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let batch = arrow_array::record_batch!(
        ("a", Int32, vec![Some(-12), Some(0), Some(12), None]),
        ("b", Int32, vec![-2, 2, 2, 0])
    )?;
    let session = VortexSession::default();
    for op in [
        DFOperator::Plus,
        DFOperator::Minus,
        DFOperator::Multiply,
        DFOperator::Divide,
    ] {
        for checked in [false, true] {
            let pushdown_expr: Arc<dyn PhysicalExpr> = Arc::new(
                df_expr::BinaryExpr::new(
                    Arc::new(df_expr::Column::new("a", 0)),
                    op,
                    Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
                )
                .with_fail_on_overflow(checked),
            );
            assert!(converts(&pushdown_expr, &schema)?);

            let eval_expr: Arc<dyn PhysicalExpr> = Arc::new(
                df_expr::BinaryExpr::new(
                    Arc::new(df_expr::Column::new("a", 0)),
                    op,
                    Arc::new(df_expr::Column::new("b", 1)),
                )
                .with_fail_on_overflow(checked),
            );
            assert_native_matches_with_session(&session, eval_expr, batch.clone(), true)?;
        }
    }
    Ok(())
}

fn point_dtype(nullable: bool) -> VortexResult<ExtDTypeRef> {
    let coordinate = DType::Primitive(PType::I32, Nullability::NonNullable);
    let storage = DType::struct_(
        [("x", coordinate.clone()), ("y", coordinate)],
        nullable.into(),
    );
    AnyStorage::dtype(storage)
}

fn point_batch(session: &VortexSession) -> anyhow::Result<RecordBatch> {
    let point = session
        .arrow()
        .to_arrow_field("point", &DType::Extension(point_dtype(true)?))?;
    let DataType::Struct(fields) = point.data_type() else {
        anyhow::bail!("Expected point storage as a struct, got {point}");
    };
    let points: ArrowArrayRef = Arc::new(StructArray::try_new(
        fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
            Arc::new(Int32Array::from(vec![11, 21, 31, 41])),
        ],
        Some(NullBuffer::from(vec![true, false, true, true])),
    )?);
    let outer = StructArray::try_new(
        vec![point.clone()].into(),
        vec![Arc::clone(&points)],
        Some(NullBuffer::from(vec![true, true, false, true])),
    )?;
    let schema = Schema::new(vec![
        point,
        Field::new("outer", outer.data_type().clone(), true),
    ]);
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![points, Arc::new(outer)],
    )?)
}

#[derive(Debug)]
struct DecliningExporter(Id);

impl ArrowExportVTable for DecliningExporter {
    fn arrow_ext_id(&self) -> Id {
        self.0
    }

    fn vortex_id(&self) -> Id {
        self.0
    }

    fn to_arrow_field(
        &self,
        _name: &str,
        _dtype: &DType,
        _session: &ArrowSession,
    ) -> VortexResult<Option<Field>> {
        Ok(None)
    }

    fn execute_arrow(
        &self,
        array: ArrayRef,
        _target: &Field,
        _options: &ArrowExportOptions,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrowExport> {
        Ok(ArrowExport::Unsupported(array))
    }
}

static RAW_CHILD_EXPORTER_ID: CachedId = CachedId::new("test.raw_child_exporter");

fn assert_native_nested_get_field() -> anyhow::Result<()> {
    let cases = [
        (None, None, vec![Some(10), Some(20), Some(30), Some(40)]),
        (
            Some(vec![true; 4]),
            Some(vec![true; 4]),
            vec![Some(10), Some(20), Some(30), Some(40)],
        ),
        (
            Some(vec![true, false, true, true]),
            None,
            vec![Some(10), None, Some(30), Some(40)],
        ),
        (
            None,
            Some(vec![true, true, false, true]),
            vec![Some(10), Some(20), None, Some(40)],
        ),
        (
            Some(vec![true, false, true, true]),
            Some(vec![true, true, false, true]),
            vec![Some(10), None, None, Some(40)],
        ),
    ];
    let session = VortexSession::default();
    for (outer_validity, inner_validity, base_expected) in cases {
        for nullable_leaf in [false, true] {
            for flattened in [false, true] {
                let mut expected = base_expected.clone();
                let parents_all_valid = expected.iter().all(Option::is_some);
                let mut values = vec![Some(10), Some(20), Some(30), Some(40)];
                if nullable_leaf {
                    values[3] = None;
                    expected[3] = None;
                }
                let inner = Arc::new(StructArray::new(
                    vec![Field::new("leaf", DataType::Int32, nullable_leaf)].into(),
                    vec![Arc::new(Int32Array::from(values))],
                    inner_validity.clone().map(NullBuffer::from),
                ));
                let outer = Arc::new(StructArray::new(
                    vec![Field::new(
                        "inner",
                        inner.data_type().clone(),
                        inner_validity.is_some(),
                    )]
                    .into(),
                    vec![inner],
                    outer_validity.clone().map(NullBuffer::from),
                ));
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "outer",
                    outer.data_type().clone(),
                    outer_validity.is_some(),
                )]));
                let batch = RecordBatch::try_new(schema, vec![outer])?;
                let source = Arc::new(df_expr::Column::new("outer", 0));
                let expr = if flattened {
                    get_field_expr(source, &["inner", "leaf"], &batch.schema())?
                } else {
                    get_field_expr(
                        get_field_expr(source, &["inner"], &batch.schema())?,
                        &["leaf"],
                        &batch.schema(),
                    )?
                };
                let converted = convert(Arc::clone(&expr), &batch.schema())?;
                assert_eq!(
                    converted,
                    get_item("leaf", get_item("inner", get_item("outer", root())))
                );
                if parents_all_valid {
                    assert_native_matches_with_session(&session, expr, batch, true)?;
                } else {
                    let input = session
                        .arrow()
                        .from_arrow_record_batch(batch.clone(), &batch.schema())?;
                    assert_arrays_eq!(
                        input.apply(&converted)?,
                        PrimitiveArray::from_option_iter(expected),
                        &mut session.create_execution_ctx()
                    );
                }
            }
        }
    }
    Ok(())
}

fn assert_native_list_cast_to_float64() -> anyhow::Result<()> {
    let lists = ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(-1), None, Some((1 << 53) + 1)]),
        Some(vec![]),
        None,
        Some(vec![Some(0), Some(1)]),
    ]);
    for element in [
        DataType::Boolean,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt64,
    ] {
        for large in [false, true] {
            let list_type = |el: DataType| {
                let item = Arc::new(Field::new("item", el, true));
                if large {
                    DataType::LargeList(item)
                } else {
                    DataType::List(item)
                }
            };
            let batch =
                RecordBatch::try_from_iter([("xs", cast(&lists, &list_type(element.clone()))?)])?;
            assert_native_matches(
                Arc::new(df_expr::CastExpr::new(
                    Arc::new(df_expr::Column::new("xs", 0)),
                    list_type(DataType::Float64),
                    None,
                )),
                batch,
            )?;
        }
    }
    Ok(())
}

fn assert_native_division_and_case_null_conditions() -> anyhow::Result<()> {
    // Integer division ordinary, division by zero, and i32::MIN / -1 overflow (ConstantArray + error parity).
    for (values, denominators) in [
        (
            vec![Some(i32::MIN), Some(i32::MAX), Some(-1), Some(0), None],
            vec![2, 2, 2, 2, 0],
        ),
        (vec![Some(1)], vec![0]),
        (vec![Some(i32::MIN)], vec![-1]),
    ] {
        let batch = arrow_array::record_batch!(("a", Int32, values), ("b", Int32, denominators))?;
        assert_native_matches(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                DFOperator::Divide,
                Arc::new(df_expr::Column::new("b", 1)),
            )),
            batch,
        )?;
    }

    // CASE null-condition evaluation parity (including ConstantArray slices).
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(1), None, Some(3)]))?;
    let a: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let expr = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::clone(&a),
                DFOperator::Gt,
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
            )) as Arc<dyn PhysicalExpr>,
            a,
        )],
        None,
    )?);
    assert_native_matches(expr, batch)
}

#[test]
fn test_get_field_extension_storage_and_plugins() -> anyhow::Result<()> {
    assert_native_nested_get_field()?;

    // Registered extension reads through `ext_storage`; unregistered falls back to plain `get_item`.
    for (column, path, chained, expected) in [
        (
            "point",
            &["x"][..],
            false,
            [Some(10), None, Some(30), Some(40)],
        ),
        (
            "outer",
            &["point", "x"][..],
            false,
            [Some(10), None, None, Some(40)],
        ),
        (
            "outer",
            &["point", "x"][..],
            true,
            [Some(10), None, None, Some(40)],
        ),
    ] {
        for registered in [false, true] {
            let session = VortexSession::default();
            if registered {
                session.dtypes().register(AnyStorage);
            }
            let batch = point_batch(&session)?;
            let schema = batch.schema();
            let source = Arc::new(df_expr::Column::new(column, schema.index_of(column)?));
            let expr = if chained {
                let (first, rest) = path.split_at(1);
                get_field_expr(get_field_expr(source, first, &schema)?, rest, &schema)?
            } else {
                get_field_expr(source, path, &schema)?
            };
            let converted = DefaultExpressionConverter::new(session.clone())
                .try_convert(&expr, &schema)?
                .ok_or_else(|| anyhow::anyhow!("Expected native conversion for {expr}"))?;
            let point = if column == "point" {
                get_item("point", root())
            } else {
                get_item("point", get_item("outer", root()))
            };
            let point = if registered {
                ext_storage(point)
            } else {
                point
            };
            assert_eq!(converted, get_item("x", point));
            let input = session.arrow().from_arrow_record_batch(batch, &schema)?;
            assert_arrays_eq!(
                input.apply(&converted)?,
                PrimitiveArray::from_option_iter(expected),
                &mut session.create_execution_ctx()
            );
        }
    }

    // Plugin-exported extension parent stays in DataFusion.
    for (column, path) in [("point", &["x"][..]), ("outer", &["point", "x"][..])] {
        let session = VortexSession::default();
        session.dtypes().register(AnyStorage);
        let batch = point_batch(&session)?;
        session
            .arrow()
            .register_exporter(Arc::new(DecliningExporter(*ANY_STORAGE_ID)));
        let schema = batch.schema();
        let source = Arc::new(df_expr::Column::new(column, schema.index_of(column)?));
        let expr = get_field_expr(source, path, &schema)?;
        assert!(
            DefaultExpressionConverter::new(session)
                .try_convert(&expr, &schema)?
                .is_none()
        );
    }

    // Plugin-exported child inside extension struct stays in DataFusion.
    for extension_child in [true, false] {
        let session = VortexSession::default();
        session.dtypes().register(AnyStorage);
        let child = if extension_child {
            let mut child = Field::new("child", DataType::FixedSizeBinary(16), false);
            child.try_with_extension_type(ArrowUuid)?;
            child
        } else {
            session
                .arrow()
                .register_exporter(Arc::new(DecliningExporter(*RAW_CHILD_EXPORTER_ID)));
            Field::new("child", DataType::Int32, false).with_metadata(Metadata::from_iter([(
                EXTENSION_TYPE_NAME_KEY.to_string(),
                RAW_CHILD_EXPORTER_ID.to_string(),
            )]))
        };
        let child_dtype = session.arrow().from_arrow_field(&child)?;
        let storage = DType::struct_([("child", child_dtype)], Nullability::NonNullable);
        let holder = DType::Extension(AnyStorage::dtype(storage)?);
        let holder_field = session
            .arrow()
            .to_arrow_field("holder", &holder)?
            .with_data_type(DataType::Struct(vec![child].into()));
        let schema = Schema::new(vec![holder_field]);
        let expr = get_field_expr(
            Arc::new(df_expr::Column::new("holder", 0)),
            &["child"],
            &schema,
        )?;
        assert!(
            DefaultExpressionConverter::new(session)
                .try_convert(&expr, &schema)?
                .is_none()
        );
    }
    Ok(())
}

/// `100 / x` never sees the zero under a null list, as DataFusion drops the values under nulls.
#[test]
fn test_native_array_transform_skips_values_under_null_lists() -> anyhow::Result<()> {
    let lists = ListArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, true)),
        OffsetBuffer::from_lengths([2, 1, 1]),
        Arc::new(Int64Array::from(vec![1, 2, 0, 4])),
        Some(NullBuffer::from(vec![true, false, true])),
    )?;
    let batch = RecordBatch::try_from_iter([("xs", Arc::new(lists) as ArrowArrayRef)])?;
    let schema = batch.schema();
    let expr = array_transform_expr(
        Arc::new(df_expr::Column::new("xs", 0)),
        "x",
        1,
        |x| {
            Ok(Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(100)))),
                DFOperator::Divide,
                x,
            )))
        },
        &schema,
    )?;
    expr.evaluate(&batch)?;
    assert_native_matches(expr, batch)?;
    assert_native_list_cast_to_float64()?;
    assert_native_division_and_case_null_conditions()
}

#[test]
fn test_timestamp_cast_pushdown() -> DFResult<()> {
    let timestamp_ms =
        |zone: Option<&str>| DataType::Timestamp(ArrowTimeUnit::Millisecond, zone.map(Into::into));
    let ts_to_ms = || {
        change_time_unit(
            get_item("ts", root()),
            TimeUnit::Milliseconds,
            TemporalRounding::TowardZero,
        )
    };
    let schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
        true,
    )]);
    for (target, expected) in [
        (DataType::Int64, Some(ext_storage(get_item("ts", root())))),
        (timestamp_ms(Some("UTC")), Some(ts_to_ms())),
        (timestamp_ms(Some("+01:00")), None),
        (timestamp_ms(None), None),
        (
            DataType::Timestamp(ArrowTimeUnit::Nanosecond, Some("UTC".into())),
            None,
        ),
        (
            DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
            Some(get_item("ts", root())),
        ),
        (DataType::Int32, None),
    ] {
        let cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("ts", 0)),
            target,
            None,
        ));
        assert_eq!(
            DefaultExpressionConverter::default().try_convert(&cast, &schema)?,
            expected
        );
    }

    // Schema adapter cast from non-nullable file column to nullable table field.
    let non_null_schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
        false,
    )]);
    let adapter_cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new_with_target_field(
        Arc::new(df_expr::Column::new("ts", 0)),
        Arc::new(Field::new("ts", timestamp_ms(Some("UTC")), true)),
        None,
    ));
    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&adapter_cast, &non_null_schema)?,
        Some(ts_to_ms())
    );
    Ok(())
}

struct ExactConverter(DefaultExpressionConverter);

impl ExpressionConverter for ExactConverter {
    fn try_convert(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        schema: &Schema,
    ) -> DFResult<Option<Expression>> {
        self.0.try_convert(expr, schema)
    }
}

#[test]
fn advisory_conversion_default_requires_infallible_evaluation() -> DFResult<()> {
    let converter = ExactConverter(DefaultExpressionConverter::default());
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let column: Arc<dyn PhysicalExpr> = Arc::new(DFColumn::new("a", 0));
    let comparison: Arc<dyn PhysicalExpr> = Arc::new(DFBinaryExpr::new(
        Arc::clone(&column),
        DFOperator::Eq,
        Arc::new(DFLiteral::new(ScalarValue::Int32(Some(1)))),
    ));
    assert!(
        converter
            .try_convert_dynamic(&comparison, &schema)?
            .is_some()
    );

    let arithmetic_comparison: Arc<dyn PhysicalExpr> = Arc::new(DFBinaryExpr::new(
        Arc::new(DFBinaryExpr::new(
            column,
            DFOperator::Plus,
            Arc::new(DFLiteral::new(ScalarValue::Int32(Some(1)))),
        )),
        DFOperator::Eq,
        Arc::new(DFLiteral::new(ScalarValue::Int32(Some(1)))),
    ));
    assert!(
        converter
            .try_convert(&arithmetic_comparison, &schema)?
            .is_some()
    );
    assert!(
        converter
            .try_convert_dynamic(&arithmetic_comparison, &schema)?
            .is_none()
    );
    Ok(())
}

#[test]
fn test_projection_dedup_and_distinct_arrow_types() -> anyhow::Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);
    let column = |name: &str, index| Arc::new(df_expr::Column::new(name, index));
    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(column("b", 1), "first"),
        ProjectionExpr::new(column("a", 0), "other"),
        ProjectionExpr::new(column("b", 1), "second"),
    ]);
    let output_schema = projection.project_schema(&schema)?;
    let processed = DefaultExpressionConverter::default().split_projection(
        projection,
        &schema,
        &output_schema,
    )?;
    assert_eq!(
        processed.scan_projection,
        pack(
            [
                ("first", get_item("b", root())),
                ("other", get_item("a", root())),
            ],
            Nullability::NonNullable,
        ),
    );
    assert_eq!(
        processed.scan_reference_schema,
        output_schema.project(&[0, 1])?
    );
    assert_eq!(
        processed.leftover_projection,
        ProjectionExprs::from(vec![
            ProjectionExpr::new(column("first", 0), "first"),
            ProjectionExpr::new(column("other", 1), "other"),
            ProjectionExpr::new(column("first", 0), "second"),
        ]),
    );

    // Distinct Arrow types (Utf8 vs Utf8View) over the same column stay separate.
    let s_schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
    let col = Arc::new(df_expr::Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
    let view = Arc::new(df_expr::CastExpr::new(
        Arc::clone(&col),
        DataType::Utf8View,
        None,
    )) as Arc<dyn PhysicalExpr>;
    let s_proj = ProjectionExprs::from(vec![
        ProjectionExpr::new(col, "plain"),
        ProjectionExpr::new(view, "view"),
    ]);
    let s_out = s_proj.project_schema(&s_schema)?;
    let s_processed =
        DefaultExpressionConverter::default().split_projection(s_proj, &s_schema, &s_out)?;
    assert_eq!(
        s_processed.scan_projection,
        pack(
            [
                ("plain", get_item("s", root())),
                ("view", get_item("s", root())),
            ],
            Nullability::NonNullable,
        ),
    );
    assert_eq!(s_processed.scan_reference_schema, s_out);
    Ok(())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct TestVariantGet {
    name: &'static str,
    signature: datafusion_expr::Signature,
    return_type: DataType,
}

impl datafusion_expr::ScalarUDFImpl for TestVariantGet {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &datafusion_expr::Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        Ok(self.return_type.clone())
    }

    fn invoke_with_args(
        &self,
        _args: datafusion_expr::ScalarFunctionArgs,
    ) -> DFResult<datafusion_expr::ColumnarValue> {
        Err(exec_datafusion_err!(
            "the conversion never invokes {}",
            self.name
        ))
    }
}

fn variant_get_call(
    fn_name: &'static str,
    path: &str,
    type_hint: Option<&str>,
    return_type: DataType,
) -> anyhow::Result<(Schema, Arc<dyn PhysicalExpr>)> {
    let session = VortexSession::default();
    let schema =
        Schema::new(vec![session.arrow().to_arrow_field(
            "data",
            &DType::Variant(Nullability::NonNullable),
        )?]);
    let literal = |value: &str| -> Arc<dyn PhysicalExpr> {
        Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
            value.to_string(),
        ))))
    };
    let mut args: Vec<Arc<dyn PhysicalExpr>> =
        vec![Arc::new(df_expr::Column::new("data", 0)), literal(path)];
    args.extend(type_hint.map(literal));

    let function = TestVariantGet {
        name: fn_name,
        signature: datafusion_expr::Signature::any(
            args.len(),
            datafusion_expr::Volatility::Immutable,
        ),
        return_type,
    };
    let expr = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(function)),
        args,
        &schema,
        Arc::new(ConfigOptions::new()),
    )?);
    Ok((schema, expr))
}

#[test]
fn test_variant_get_conversion_and_fallbacks() -> anyhow::Result<()> {
    let converter = DefaultExpressionConverter::default();

    // Nested dot path converts natively.
    let (schema, expr) = variant_get_call(
        "try_variant_get",
        "$.commit.collection",
        Some("VARCHAR"),
        DataType::Utf8View,
    )?;
    assert_eq!(
        converter.try_convert(&expr, &schema)?,
        Some(variant_get(
            get_item("data", root()),
            VariantPath::new([
                VariantPathElement::field("commit"),
                VariantPathElement::field("collection"),
            ]),
            Some(DType::Utf8(Nullability::Nullable)),
        )),
    );

    // Rewritten TRY_CAST without explicit type hint converts natively.
    let (schema, expr) = variant_get_call("try_variant_get", "$.a", None, DataType::Int64)?;
    assert_eq!(
        converter.try_convert(&expr, &schema)?,
        Some(variant_get(
            get_item("data", root()),
            VariantPath::field("a"),
            Some(DType::Primitive(PType::I64, Nullability::Nullable)),
        )),
    );

    // Supported scalar return types.
    for (return_type, expected) in [
        (DataType::Boolean, DType::Bool(Nullability::Nullable)),
        (
            DataType::Int64,
            DType::Primitive(PType::I64, Nullability::Nullable),
        ),
        (
            DataType::Float64,
            DType::Primitive(PType::F64, Nullability::Nullable),
        ),
        (
            DataType::Decimal128(12, 2),
            DType::Decimal(DecimalDType::new(12, 2), Nullability::Nullable),
        ),
        (DataType::Utf8, DType::Utf8(Nullability::Nullable)),
    ] {
        let (schema, expr) =
            variant_get_call("try_variant_get", "$.a", Some("VARCHAR"), return_type)?;
        assert_eq!(
            converter.try_convert(&expr, &schema)?,
            Some(variant_get(
                get_item("data", root()),
                VariantPath::field("a"),
                Some(expected),
            )),
        );
    }

    // Unsupported paths, strict variant_get, and nested return types stay in DataFusion.
    for path in [
        "commit.collection",
        "$.posts[0]",
        "$['a.b']",
        "$.commit..collection",
        "$",
        "$.",
        "",
    ] {
        let (schema, expr) =
            variant_get_call("try_variant_get", path, Some("VARCHAR"), DataType::Utf8View)?;
        assert_eq!(converter.try_convert(&expr, &schema)?, None, "{path}");
    }
    let (schema, strict) = variant_get_call(
        "variant_get",
        "$.commit.collection",
        Some("VARCHAR"),
        DataType::Utf8View,
    )?;
    assert_eq!(converter.try_convert(&strict, &schema)?, None);

    for nested_type in [
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        DataType::Struct(vec![Field::new("b", DataType::Int64, true)].into()),
    ] {
        let (schema, expr) =
            variant_get_call("try_variant_get", "$.a", Some("VARCHAR"), nested_type)?;
        assert_eq!(converter.try_convert(&expr, &schema)?, None);
    }
    Ok(())
}
