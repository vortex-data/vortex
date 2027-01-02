// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::BooleanArray;
use arrow_array::DictionaryArray;
use arrow_array::FixedSizeBinaryArray;
use arrow_array::Float64Array;
use arrow_array::Int8Array;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::ListArray;
use arrow_array::RecordBatch;
use arrow_array::RunArray;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::UInt8Array;
use arrow_array::UInt32Array;
use arrow_array::UInt64Array;
use arrow_array::types::Float64Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_array::types::UInt32Type;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::IntervalUnit;
use arrow_schema::Metadata;
use arrow_schema::Schema;
use arrow_schema::TimeUnit as ArrowTimeUnit;
use arrow_schema::UnionFields;
use arrow_schema::UnionMode;
use arrow_schema::extension::EXTENSION_TYPE_METADATA_KEY;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use arrow_schema::extension::Json as ArrowJson;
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
use datafusion_common::format::DEFAULT_FORMAT_OPTIONS;
use datafusion_common::metadata::FieldMetadata;
use datafusion_expr::HigherOrderUDF;
use datafusion_expr::Operator as DFOperator;
use datafusion_expr::ScalarUDF;
use datafusion_functions::core::coalesce::CoalesceFunc;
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
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_plan::expressions as df_expr;
use datafusion_physical_plan::expressions::BinaryExpr as DFBinaryExpr;
use datafusion_physical_plan::expressions::Column as DFColumn;
use datafusion_physical_plan::expressions::Literal as DFLiteral;
use insta::assert_snapshot;
use rstest::rstest;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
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
use vortex::expr::ScalarFnExprExt;
use vortex::expr::between;
use vortex::expr::change_time_unit;
use vortex::expr::compare_with_mode;
use vortex::expr::ext_storage;
use vortex::expr::is_null;
use vortex::expr::lit;
use vortex::expr::nested_case_when;
use vortex::expr::not;
use vortex::expr::proto::ExprSerializeProtoExt;
use vortex::expr::variant_get;
use vortex::extension::datetime::TemporalRounding;
use vortex::extension::datetime::TimeUnit;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex::functions::like::Like;
use vortex::functions::like::LikeOptions;
use vortex::functions::list_contains::InList;
use vortex::functions::variant_get::VariantPath;
use vortex::functions::variant_get::VariantPathElement;
use vortex::scalar::NumericOperator;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::cast::Cast;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::numeric::Numeric;
use vortex::scalar_fn::builtin::operators::BinaryOperator;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::scalar_fn::builtin::operators::FloatOrder;
use vortex::session::registry::CachedId;
use vortex::session::registry::Id;
use vortex_array::assert_arrays_eq;
use vortex_arrow::ArrowExport;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowExportVTable;
use vortex_arrow::ArrowImport;
use vortex_arrow::ArrowImportVTable;
use vortex_arrow::ArrowSession;

use super::convertible::supported_data_types;
use super::convertible::try_operator_from_df;
use super::*;
use crate::common_tests::ANY_STORAGE_ID;
use crate::common_tests::AnyStorage;
use crate::common_tests::TestSessionContext;
use crate::convert::ConversionRule;
use crate::convert::ConversionStep;
use crate::convert::ConvertArrayTransform;
use crate::convert::ConvertCase;
use crate::convert::ConvertColumn;
use crate::convert::ConvertIsNull;
use crate::convert::ConvertNot;
use crate::convert::ConvertOctetLength;
use crate::convert::Convertible;
use crate::convert::ConvertibleCtx as Ctx;
use crate::convert::TryToDataFusion;
use crate::convert::default_convert;
use crate::convert::default_convert_recursive;
use crate::convert::scalar_udf;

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

#[test]
fn test_comparison_pushdown_requires_the_operator_claim() -> anyhow::Result<()> {
    let session = VortexSession::default();
    vortex_json::initialize(&session);
    let converter = DefaultExpressionConverter::new(session);

    let mut json = Field::new("document", DataType::Utf8, false);
    json.try_with_extension_type(ArrowJson::default())?;
    let schema = Schema::new(vec![
        json,
        Field::new(
            "timestamp",
            DataType::Timestamp(ArrowTimeUnit::Millisecond, None),
            false,
        ),
    ]);

    let json_compare: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("document", 0)),
        DFOperator::Eq,
        df_expr::lit(r#"{"a":1}"#),
    ));
    assert!(converter.try_convert(&json_compare, &schema)?.is_none());

    let timestamp_compare: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("timestamp", 1)),
        DFOperator::Lt,
        df_expr::lit(ScalarValue::TimestampMillisecond(Some(1500), None)),
    ));
    assert!(
        converter
            .try_convert(&timestamp_compare, &schema)?
            .is_some()
    );

    Ok(())
}

#[rstest::fixture]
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

fn octet_length_expr(input: Arc<dyn PhysicalExpr>, schema: &Schema) -> Arc<dyn PhysicalExpr> {
    Arc::new(
        ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(OctetLengthFunc::new())),
            vec![input],
            schema,
            Arc::new(ConfigOptions::new()),
        )
        .unwrap(),
    )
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

/// Plans `array_sum(list)` as DataFusion does, casting the list to the `Float64` list type that
/// `array_sum` coerces it to.
fn array_sum_expr(list: Arc<dyn PhysicalExpr>, schema: &Schema) -> DFResult<Arc<dyn PhysicalExpr>> {
    let function = ScalarUDF::from(ArraySum::new());
    let list_type = list.data_type(schema)?;
    let coerced = function
        .coerce_types(std::slice::from_ref(&list_type))?
        .remove(0);
    let list = if coerced == list_type {
        list
    } else {
        Arc::new(df_expr::CastExpr::new(list, coerced, None))
    };
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(function),
        vec![list],
        schema,
        Arc::new(ConfigOptions::new()),
    )?))
}

/// Plans `array_transform(list, (param) -> body)` as DataFusion does: the parameter is the list's
/// element field, numbered after the columns of `schema` and any enclosing lambda's parameters.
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

/// Whether the default converter accepts `expr` for native evaluation against `schema`.
fn converts(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> DFResult<bool> {
    Ok(DefaultExpressionConverter::default()
        .try_convert(expr, schema)?
        .is_some())
}

/// Convert `expr` natively, failing the test if the converter declines it.
fn convert(expr: Arc<dyn PhysicalExpr>, schema: &Schema) -> DFResult<Expression> {
    DefaultExpressionConverter::default()
        .try_convert(&expr, schema)?
        .ok_or_else(|| exec_datafusion_err!("Expected native conversion for {expr}"))
}

/// Convert an `IN` list expression and compare native evaluation against DataFusion.
fn assert_in_list_matches(
    value: Arc<dyn PhysicalExpr>,
    list: Vec<Arc<dyn PhysicalExpr>>,
    negated: bool,
    batch: RecordBatch,
) -> anyhow::Result<()> {
    let expr = df_expr::InListExpr::try_new(value, list, negated, &batch.schema())?;
    expr.evaluate(&batch)?;
    assert_native_matches(Arc::new(expr), batch)
}

fn int_literals(values: impl IntoIterator<Item = Option<i32>>) -> Vec<Arc<dyn PhysicalExpr>> {
    values
        .into_iter()
        .map(|value| Arc::new(df_expr::Literal::new(ScalarValue::Int32(value))) as _)
        .collect()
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

#[rstest]
fn test_predicate_rejects_cast_over_modulo(test_schema: Schema) -> DFResult<()> {
    let modulo = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("id", 0)),
        DFOperator::Modulo,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
    ));
    let expr: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::CastExpr::new(modulo, DataType::Int64, None));
    assert!(!converts(&expr, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::empty(false)]
#[case::column(true)]
fn test_predicate_rejects_unsupported_in_list(
    test_schema: Schema,
    #[case] nonempty: bool,
    #[values(false, true)] negated: bool,
) -> DFResult<()> {
    let column: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("id", 0));
    let list = if nonempty {
        vec![Arc::clone(&column)]
    } else {
        vec![]
    };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        column,
        list,
        negated,
        &test_schema,
    )?);
    assert!(!converts(&expr, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::values(vec![Some(1), Some(3)])]
#[case::with_null(vec![Some(1), None])]
#[case::null_only(vec![None])]
#[case::singleton(vec![Some(1)])]
#[case::duplicates(vec![Some(1), Some(1), None, None])]
fn test_native_in_list(
    #[case] list: Vec<Option<i32>>,
    #[values(false, true)] negated: bool,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(1), Some(2), Some(3), None]))?;
    assert_in_list_matches(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals(list),
        negated,
        batch,
    )
}

#[rstest]
#[case::boolean(ScalarValue::Boolean(Some(true)), ScalarValue::Boolean(Some(false)))]
#[case::unsigned(ScalarValue::UInt64(Some(u64::MAX)), ScalarValue::UInt64(Some(0)))]
#[case::utf8(ScalarValue::Utf8(Some("a".into())), ScalarValue::Utf8(Some("b".into())))]
#[case::utf8_view(ScalarValue::Utf8View(Some("a".into())), ScalarValue::Utf8View(Some("b".into())))]
#[case::large_utf8(ScalarValue::LargeUtf8(Some("a".into())), ScalarValue::LargeUtf8(Some("b".into())))]
#[case::binary(ScalarValue::Binary(Some(vec![0])), ScalarValue::Binary(Some(vec![1])))]
#[case::binary_view(ScalarValue::BinaryView(Some(vec![0])), ScalarValue::BinaryView(Some(vec![1])))]
#[case::large_binary(ScalarValue::LargeBinary(Some(vec![0])), ScalarValue::LargeBinary(Some(vec![1])))]
#[case::fixed_size_binary(
    ScalarValue::FixedSizeBinary(2, Some(vec![0, 255])),
    ScalarValue::FixedSizeBinary(2, Some(vec![128, 0]))
)]
#[case::decimal32(
    ScalarValue::Decimal32(Some(1234), 5, 2),
    ScalarValue::Decimal32(Some(5678), 5, 2)
)]
#[case::decimal64(
    ScalarValue::Decimal64(Some(1234), 10, 2),
    ScalarValue::Decimal64(Some(5678), 10, 2)
)]
#[case::decimal128(
    ScalarValue::Decimal128(Some(1234), 20, 2),
    ScalarValue::Decimal128(Some(5678), 20, 2)
)]
#[case::decimal256(
    ScalarValue::Decimal256(Some(arrow_i256::from_i128(1234)), 50, 2),
    ScalarValue::Decimal256(Some(arrow_i256::from_i128(5678)), 50, 2)
)]
#[case::date(ScalarValue::Date32(Some(1)), ScalarValue::Date32(Some(2)))]
#[case::time(
    ScalarValue::Time64Microsecond(Some(1)),
    ScalarValue::Time64Microsecond(Some(2))
)]
#[case::timestamp(ScalarValue::TimestampNanosecond(Some(1), Some("UTC".into())), ScalarValue::TimestampNanosecond(Some(2), Some("UTC".into())))]
#[case::dictionary(ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(ScalarValue::Utf8(Some("a".into())))), ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(ScalarValue::Utf8(Some("b".into())))))]
fn test_native_in_list_data_types(
    #[case] member: ScalarValue,
    #[case] absent: ScalarValue,
    #[values(false, true)] negated: bool,
) -> anyhow::Result<()> {
    let null = ScalarValue::try_new_null(&member.data_type())?;
    let batch = RecordBatch::try_from_iter([(
        "a",
        ScalarValue::iter_to_array([member.clone(), absent, null.clone()])?,
    )])?;
    assert_in_list_matches(
        Arc::new(df_expr::Column::new("a", 0)),
        vec![
            Arc::new(df_expr::Literal::new(member)),
            Arc::new(df_expr::Literal::new(null)),
        ],
        negated,
        batch,
    )
}

#[rstest]
#[case::byte_order(
    DFOperator::Lt,
    ScalarValue::FixedSizeBinary(2, Some(vec![0x80, 0])),
    ScalarValue::FixedSizeBinary(2, Some(vec![0x7f, 0xff])),
)]
#[case::zero_width(
    DFOperator::Eq,
    ScalarValue::FixedSizeBinary(0, Some(Vec::new())),
    ScalarValue::FixedSizeBinary(0, Some(Vec::new()))
)]
fn test_fixed_size_binary_comparison_pushdown(
    #[case] op: DFOperator,
    #[case] literal: ScalarValue,
    #[case] value: ScalarValue,
) -> anyhow::Result<()> {
    let null = ScalarValue::try_new_null(&value.data_type())?;
    let array = ScalarValue::iter_to_array([value, null, literal.clone()])?;
    let batch = RecordBatch::try_from_iter([("a", array)])?;

    let expr = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        op,
        Arc::new(df_expr::Literal::new(literal)),
    ));

    // The comparison helper also accepts matching errors. These comparisons must succeed.
    expr.evaluate(&batch)?;

    assert_native_matches(expr, batch)
}

#[rstest]
fn test_native_in_list_untyped_null(
    #[values(false, true)] negated: bool,
    #[values(false, true)] mixed: bool,
    #[values(false, true)] literal_input: bool,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(1), Some(2), None]))?;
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
    assert_in_list_matches(value, list, negated, batch)
}

#[rstest]
fn test_native_in_list_large(#[values(false, true)] negated: bool) -> anyhow::Result<()> {
    let batch =
        arrow_array::record_batch!(("a", Int32, vec![Some(0), Some(1023), Some(1024), None]))?;
    assert_in_list_matches(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals((0..1024).map(Some)),
        negated,
        batch,
    )
}

#[rstest]
fn test_in_list_converts_to_set_lookup(#[values(false, true)] negated: bool) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(1), Some(3), Some(7)]),
        negated,
        &schema,
    )?);
    let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::NonNullable));
    let list = Scalar::list(
        element_dtype,
        vec![1i32.into(), 3i32.into(), 7i32.into()],
        Nullability::NonNullable,
    );
    let membership = vortex::expr::in_list(get_item("a", root()), lit(list));
    let expected = if negated { not(membership) } else { membership };

    assert_eq!(convert(expr, &schema)?, expected);
    Ok(())
}

#[test]
fn test_in_list_drops_repeated_elements() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(7), None, Some(1), Some(7), None, Some(1)]),
        false,
        &schema,
    )?);
    let element_dtype = Arc::new(DType::Primitive(PType::I32, Nullability::Nullable));
    let list = Scalar::list(
        element_dtype,
        vec![
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            Scalar::from(Some(1i32)),
            Scalar::from(Some(7i32)),
        ],
        Nullability::NonNullable,
    );

    assert_eq!(
        convert(expr, &schema)?,
        vortex::expr::in_list(get_item("a", root()), lit(list))
    );
    Ok(())
}

#[test]
fn test_contiguous_in_list_converts_to_between() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(3), Some(1), Some(2), Some(2)]),
        false,
        &schema,
    )?);
    let options = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };
    assert_eq!(
        convert(expr, &schema)?,
        between(get_item("a", root()), lit(1i32), lit(3i32), options)
    );
    Ok(())
}

#[rstest]
#[case::utf8(DataType::Utf8)]
#[case::utf8_view(DataType::Utf8View)]
fn test_in_list_from_array_converts_to_set_lookup(#[case] data_type: DataType) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", data_type.clone(), true)]);
    let values = cast(
        &StringArray::from(vec![Some("x"), None, Some("y"), Some("x")]),
        &data_type,
    )?;
    let expr = Arc::new(df_expr::InListExpr::try_new_from_array(
        Arc::new(df_expr::Column::new("a", 0)),
        values,
        false,
        &schema,
    )?);
    let converted = convert(expr, &schema)?;
    assert!(
        converted.is::<InList>(),
        "expected a set lookup, got {converted}"
    );
    Ok(())
}

#[rstest]
fn test_native_in_list_float(
    #[values(false, true)] negated: bool,
    #[values(DataType::Float32, DataType::Float64)] data_type: DataType,
    #[values(-0.0, 0.0)] zero: f64,
) -> anyhow::Result<()> {
    let values = [
        Some(-0.0),
        Some(0.0),
        Some(f64::NAN),
        Some(f64::from_bits(f64::NAN.to_bits() + (1 << 29))),
        Some(f64::INFINITY),
        None,
    ];
    let scalar = |value| ScalarValue::Float64(value).cast_to(&data_type);
    let batch = RecordBatch::try_from_iter([(
        "a",
        ScalarValue::iter_to_array(
            values
                .into_iter()
                .map(scalar)
                .collect::<DFResult<Vec<_>>>()?,
        )?,
    )])?;
    assert_in_list_matches(
        Arc::new(df_expr::Column::new("a", 0)),
        // The list holds one zero and the values hold both: DataFusion makes the zeros equal,
        // and so must the pushed list.
        vec![
            Arc::new(df_expr::Literal::new(scalar(Some(zero))?)),
            Arc::new(df_expr::Literal::new(scalar(Some(f64::INFINITY))?)),
            Arc::new(df_expr::Literal::new(scalar(Some(f64::NAN))?)),
        ],
        negated,
        batch,
    )
}

#[rstest]
#[case::unsupported(DFOperator::Modulo)]
#[case::fallible(DFOperator::Divide)]
fn test_in_list_unsupported_input(
    #[case] operator: DFOperator,
    #[values(false, true)] negated: bool,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![0, 1]))?;
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(12)))),
            operator,
            Arc::new(df_expr::Column::new("a", 0)),
        )),
        vec![Arc::new(df_expr::Literal::new(ScalarValue::Null))],
        negated,
        &batch.schema(),
    )?);
    assert!(expr.evaluate(&batch).is_err());
    assert!(!converts(&expr, &batch.schema())?);
    Ok(())
}

#[test]
fn test_in_list_unsupported_type() -> DFResult<()> {
    let value: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(
        ScalarValue::IntervalYearMonth(Some(1)),
    ));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::clone(&value),
        vec![value],
        false,
        &Schema::empty(),
    )?);
    assert!(!converts(&expr, &Schema::empty())?);
    Ok(())
}

#[test]
fn test_in_list_malformed_literal() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Decimal128(10, 2), false)]);
    let column: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let expr = Arc::new(df_expr::InListExpr::try_new(
        Arc::clone(&column),
        vec![Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
            Some(1),
            10,
            2,
        )))],
        false,
        &schema,
    )?);
    let expr = expr.with_new_children(vec![
        column,
        Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
            Some(1),
            0,
            0,
        ))),
    ])?;
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &schema)
            .is_err()
    );
    Ok(())
}

#[rstest]
#[case::eq(DFOperator::Eq, BinaryOperator::Compare(CompareOperator::Eq))]
#[case::not_eq(DFOperator::NotEq, BinaryOperator::Compare(CompareOperator::NotEq))]
#[case::lt(DFOperator::Lt, BinaryOperator::Compare(CompareOperator::Lt))]
#[case::lte(DFOperator::LtEq, BinaryOperator::Compare(CompareOperator::Lte))]
#[case::gt(DFOperator::Gt, BinaryOperator::Compare(CompareOperator::Gt))]
#[case::gte(DFOperator::GtEq, BinaryOperator::Compare(CompareOperator::Gte))]
#[case::and(DFOperator::And, BinaryOperator::Boolean(BooleanOperator::And))]
#[case::or(DFOperator::Or, BinaryOperator::Boolean(BooleanOperator::Or))]
#[case::plus(DFOperator::Plus, BinaryOperator::Numeric(NumericOperator::Add))]
#[case::plus(DFOperator::Minus, BinaryOperator::Numeric(NumericOperator::Sub))]
#[case::plus(DFOperator::Multiply, BinaryOperator::Numeric(NumericOperator::Mul))]
#[case::plus(DFOperator::Divide, BinaryOperator::Numeric(NumericOperator::Div))]
fn test_operator_conversion_supported(
    #[case] df_op: DFOperator,
    #[case] expected_vortex_op: BinaryOperator,
) {
    assert_eq!(try_operator_from_df(&df_op), Some(expected_vortex_op));
}

#[rstest]
#[case::modulo(DFOperator::Modulo)]
#[case::bitwise_and(DFOperator::BitwiseAnd)]
#[case::regex_match(DFOperator::RegexMatch)]
#[case::like_match(DFOperator::LikeMatch)]
fn test_operator_conversion_unsupported(#[case] df_op: DFOperator) {
    assert!(try_operator_from_df(&df_op).is_none());
}

#[test]
fn test_expr_from_df_column() -> DFResult<()> {
    let col_expr = df_expr::Column::new("test_column", 0);
    let result = convert(
        Arc::new(col_expr),
        &Schema::new(vec![Field::new("test_column", DataType::Int32, false)]),
    )?;

    assert_snapshot!(result.display_tree().to_string(), @r"
    vortex.get_item(test_column)
    └── input: vortex.root()
    ");
    Ok(())
}

#[test]
fn test_expr_from_df_literal() -> DFResult<()> {
    let literal_expr = df_expr::Literal::new(ScalarValue::Int32(Some(42)));
    let result = convert(Arc::new(literal_expr), &Schema::empty())?;

    assert_snapshot!(result.display_tree().to_string(), @"vortex.literal(42i32)");
    Ok(())
}

fn convert_literal(expr: Arc<dyn PhysicalExpr>) -> anyhow::Result<Scalar> {
    convert(expr, &Schema::empty())?
        .as_opt::<Literal>()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Expected a literal expression"))
}

#[rstest]
#[case::null(ScalarValue::Null)]
#[case::boolean(ScalarValue::Boolean(Some(true)))]
#[case::false_value(ScalarValue::Boolean(Some(false)))]
#[case::u32(ScalarValue::UInt32(Some(42)))]
#[case::i32(ScalarValue::Int32(Some(-42)))]
#[case::i64(ScalarValue::Int64(Some(-123)))]
#[case::f64(ScalarValue::Float64(Some(2.5)))]
#[case::utf8(ScalarValue::Utf8(Some("test string".into())))]
#[case::binary(ScalarValue::Binary(Some(vec![1, 2, 3])))]
#[case::fixed_size_binary(ScalarValue::FixedSizeBinary(3, Some(vec![1, 2, 3])))]
#[case::zero_width_binary(ScalarValue::FixedSizeBinary(0, Some(Vec::new())))]
#[case::decimal32(ScalarValue::Decimal32(Some(1234), 5, 2))]
#[case::decimal64(ScalarValue::Decimal64(Some(12345), 10, 2))]
#[case::decimal128(ScalarValue::Decimal128(Some(12345), 20, 2))]
#[case::decimal256(ScalarValue::Decimal256(Some(arrow_i256::from_i128(12345)), 50, 10))]
#[case::date32(ScalarValue::Date32(Some(18628)))]
#[case::date64(ScalarValue::Date64(Some(1609459200000)))]
#[case::time32_second(ScalarValue::Time32Second(Some(3661)))]
#[case::time32_millisecond(ScalarValue::Time32Millisecond(Some(3661000)))]
#[case::time64_microsecond(ScalarValue::Time64Microsecond(Some(3661000000)))]
#[case::time64_nanosecond(ScalarValue::Time64Nanosecond(Some(3661000000000)))]
#[case::timestamp_second(ScalarValue::TimestampSecond(Some(1609459200), None))]
#[case::timestamp_millisecond(ScalarValue::TimestampMillisecond(Some(1609459200000), None))]
#[case::timestamp_microsecond(ScalarValue::TimestampMicrosecond(Some(1609459200000000), None))]
#[case::timestamp_nanosecond(ScalarValue::TimestampNanosecond(Some(1609459200000000000), None))]
#[case::timestamp_timezone(ScalarValue::TimestampNanosecond(Some(1609459200000000000), Some("UTC".into())))]
fn test_literal_round_trip(
    #[case] value: ScalarValue,
    #[values(false, true)] null: bool,
) -> anyhow::Result<()> {
    let value = if null {
        ScalarValue::try_from(&value.data_type())?
    } else {
        value
    };
    let converted = convert_literal(Arc::new(df_expr::Literal::new(value.clone())))?;
    assert_eq!(converted.is_null(), value.is_null());

    let converted = converted.try_to_df()?;
    assert_eq!(converted.data_type(), value.data_type());
    assert_eq!(converted, value);

    Ok(())
}

#[rstest]
#[case::utf8_view(ScalarValue::Utf8View(Some("test string".into())), Scalar::from("test string"))]
#[case::large_utf8(ScalarValue::LargeUtf8(Some("test string".into())), Scalar::from("test string"))]
#[case::binary_view(ScalarValue::BinaryView(Some(vec![1, 2, 3])), Scalar::binary(vec![1, 2, 3], Nullability::NonNullable))]
#[case::large_binary(ScalarValue::LargeBinary(Some(vec![1, 2, 3])), Scalar::binary(vec![1, 2, 3], Nullability::NonNullable))]
#[case::dictionary(ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(ScalarValue::Utf8(Some("test string".into())))), Scalar::from("test string"))]
fn test_literal_storage_variants(
    #[case] value: ScalarValue,
    #[case] expected: Scalar,
    #[values(false, true)] null: bool,
) -> anyhow::Result<()> {
    let (value, expected) = if null {
        (
            ScalarValue::try_from(&value.data_type())?,
            Scalar::null(expected.dtype().as_nullable()),
        )
    } else {
        (value, expected)
    };
    let converted = convert_literal(Arc::new(df_expr::Literal::new(value)))?;
    assert!(
        converted.eq_ignore_nullability(&expected),
        "{converted} != {expected}"
    );
    Ok(())
}

#[rstest]
fn test_struct_literal_preserves_extension_child(
    #[values(false, true)] null: bool,
) -> anyhow::Result<()> {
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
        .ok_or_else(|| anyhow::anyhow!("Expected the id field"))?;
    assert!(id_dtype.as_extension().is::<Uuid>());
    assert!(!id_dtype.is_nullable());
    if !null {
        let id = converted
            .as_struct()
            .field("id")
            .ok_or_else(|| anyhow::anyhow!("Expected id value"))?;
        assert_eq!(
            id.as_extension().to_storage_scalar(),
            Scalar::fixed_size_list(
                DType::Primitive(PType::U8, Nullability::NonNullable),
                b"0123456789abcdef"
                    .iter()
                    .copied()
                    .map(Scalar::from)
                    .collect(),
                Nullability::NonNullable,
            )
        );
    }
    Ok(())
}

#[rstest]
fn test_literal_preserves_extension_metadata(
    #[values(false, true)] null: bool,
) -> anyhow::Result<()> {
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
            Scalar::fixed_size_list(
                DType::Primitive(PType::U8, Nullability::NonNullable),
                b"0123456789abcdef"
                    .iter()
                    .copied()
                    .map(Scalar::from)
                    .collect(),
                Nullability::NonNullable,
            )
        );
    }
    Ok(())
}

const REJECT_VALUE_EXTENSION_NAME: &str = "test.reject_value";

static REJECT_VALUE_ID: CachedId = CachedId::new(REJECT_VALUE_EXTENSION_NAME);

/// An Arrow importer that accepts every field with its extension name and rejects every value.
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

/// A literal whose field an Arrow importer accepts but whose value it rejects stays in DataFusion
/// instead of failing the conversion.
#[test]
fn test_literal_rejected_by_importer_is_unsupported() -> anyhow::Result<()> {
    let session = VortexSession::default();
    session
        .arrow()
        .register_importer(Arc::new(ValueRejectingImporter));
    let field = Field::new("v", DataType::Int32, false).with_metadata(Metadata::from_iter([(
        EXTENSION_TYPE_NAME_KEY.to_string(),
        REJECT_VALUE_EXTENSION_NAME.to_string(),
    )]));
    let literal = Arc::new(df_expr::Literal::new_with_metadata(
        ScalarValue::Int32(Some(1)),
        Some(FieldMetadata::new_from_field(&field)),
    )) as Arc<dyn PhysicalExpr>;

    let converted =
        DefaultExpressionConverter::new(session).try_convert(&literal, &Schema::empty())?;
    assert!(converted.is_none());
    Ok(())
}

const ABSOLUTE_EXTENSION_NAME: &str = "test.absolute";

static ABSOLUTE_ID: CachedId = CachedId::new(ABSOLUTE_EXTENSION_NAME);

/// An Arrow importer that imports every `Int32` as its absolute value, so two Arrow values can
/// import as one Vortex value.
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

/// A literal with an importer converts only if it exports back to its own Arrow value.
///
/// DataFusion distinguishes `1` from `-1`, but both import as `1`, including in a struct child.
#[rstest]
#[case::keeps_value(1, true)]
#[case::changes_value(-1, false)]
fn test_literal_importer_must_round_trip(
    #[case] value: i32,
    #[case] expect_native: bool,
    #[values(false, true)] nested: bool,
) -> anyhow::Result<()> {
    let session = VortexSession::default();
    session
        .arrow()
        .register_importer(Arc::new(AbsoluteValueImporter));
    let field = Field::new("v", DataType::Int32, false).with_metadata(Metadata::from_iter([(
        EXTENSION_TYPE_NAME_KEY.to_string(),
        ABSOLUTE_EXTENSION_NAME.to_string(),
    )]));
    let literal = if nested {
        let structure = StructArray::try_new(
            vec![field].into(),
            vec![Arc::new(Int32Array::from(vec![value]))],
            None,
        )?;
        df_expr::Literal::new(ScalarValue::Struct(Arc::new(structure)))
    } else {
        df_expr::Literal::new_with_metadata(
            ScalarValue::Int32(Some(value)),
            Some(FieldMetadata::new_from_field(&field)),
        )
    };
    let literal: Arc<dyn PhysicalExpr> = Arc::new(literal);

    let converted =
        DefaultExpressionConverter::new(session).try_convert(&literal, &Schema::empty())?;
    assert_eq!(converted.is_some(), expect_native);
    Ok(())
}

#[rstest]
#[case::comparison(false)]
#[case::membership(true)]
fn test_comparison_literal_metadata_is_not_replaced(
    #[case] membership: bool,
) -> anyhow::Result<()> {
    let mut field = Field::new("id", DataType::FixedSizeBinary(16), true);
    field.try_with_extension_type(ArrowUuid)?;
    let schema = Schema::new(vec![field.clone()]);
    let value = ScalarValue::FixedSizeBinary(16, Some(b"0123456789abcdef".to_vec()));
    let valid = Arc::new(df_expr::Literal::new_with_metadata(
        value.clone(),
        Some(FieldMetadata::new_from_field(&field)),
    )) as Arc<dyn PhysicalExpr>;
    field
        .metadata_mut()
        .insert("ARROW:extension:name", "unregistered.extension");
    let invalid = Arc::new(df_expr::Literal::new_with_metadata(
        value,
        Some(FieldMetadata::new_from_field(&field)),
    )) as Arc<dyn PhysicalExpr>;
    let column = Arc::new(df_expr::Column::new("id", 0)) as Arc<dyn PhysicalExpr>;
    let predicate = if membership {
        Arc::new(df_expr::InListExpr::try_new(
            column,
            vec![valid, invalid],
            false,
            &schema,
        )?) as Arc<dyn PhysicalExpr>
    } else {
        Arc::new(df_expr::BinaryExpr::new(column, DFOperator::Eq, invalid))
    };

    assert!(!converts(&predicate, &schema)?);

    Ok(())
}

#[rstest]
fn test_comparison_inherits_complete_extension_metadata(
    #[values(false, true)] membership: bool,
) -> anyhow::Result<()> {
    let mut field = Field::new("id", DataType::FixedSizeBinary(16), false);
    field.try_with_extension_type(ArrowUuid)?;
    let bytes = *b"0123456789abcdef";
    let values = FixedSizeBinaryArray::try_from_iter([bytes].into_iter())?;
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![field.clone()])),
        vec![Arc::new(values)],
    )?;

    let mut literal_field = field;
    literal_field.metadata_mut().remove(EXTENSION_TYPE_NAME_KEY);
    literal_field
        .metadata_mut()
        .insert(EXTENSION_TYPE_METADATA_KEY, "unrelated payload");
    let literal = df_expr::Literal::new_with_metadata(
        ScalarValue::FixedSizeBinary(16, Some(bytes.to_vec())),
        Some(FieldMetadata::new_from_field(&literal_field)),
    );
    let column: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("id", 0));
    let literal: Arc<dyn PhysicalExpr> = Arc::new(literal);
    let predicate: Arc<dyn PhysicalExpr> = if membership {
        Arc::new(df_expr::InListExpr::try_new(
            column,
            vec![literal],
            false,
            &batch.schema(),
        )?)
    } else {
        Arc::new(df_expr::BinaryExpr::new(column, DFOperator::Eq, literal))
    };

    assert_native_matches(predicate, batch)
}

#[test]
fn test_comparison_literal_keeps_timestamp_units() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Millisecond, None),
        true,
    )]);
    let predicate = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("ts", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::TimestampNanosecond(
            Some(1_000_000),
            None,
        ))),
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&predicate, &schema)?);

    Ok(())
}

#[test]
fn test_expr_from_df_binary() -> DFResult<()> {
    let left = Arc::new(df_expr::Column::new("left", 0)) as Arc<dyn PhysicalExpr>;
    let right =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>;
    let binary_expr = df_expr::BinaryExpr::new(left, DFOperator::Eq, right);

    let result = convert(
        Arc::new(binary_expr),
        &Schema::new(vec![Field::new("left", DataType::Int32, false)]),
    )?;

    assert_snapshot!(result.display_tree().to_string(), @r"
    vortex.compare(=)
    ├── lhs: vortex.get_item(left)
    │   └── input: vortex.root()
    └── rhs: vortex.literal(42i32)
    ");
    Ok(())
}

/// DataFusion compares floats in total order after it replaces `-0.0` with `+0.0`, so a pushed
/// float comparison makes the zeros equal.
#[test]
fn test_float_comparison_uses_datafusion_compare_mode() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("value", DataType::Float64, false)]);
    let expr = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("value", 0)),
        DFOperator::Lt,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    )) as Arc<dyn PhysicalExpr>;

    assert_eq!(
        convert(expr, &schema)?,
        compare_with_mode(
            CompareOperator::Lt,
            CompareMode::new(FloatOrder::ZerosEqual),
            get_item("value", root()),
            lit(0.0f64)
        ),
    );
    Ok(())
}

/// DataFusion does not replace `-0.0` in the values of a dictionary, but replaces it in a plain
/// float, so their comparison stays in DataFusion.
#[test]
fn test_dictionary_float_comparison_is_unsupported() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "value",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64)),
        false,
    )]);
    let expr = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("value", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&expr, &schema)?);
    Ok(())
}

/// Nested encodings over floats (such as a run-end encoded dictionary) still compare float bits
/// in DataFusion, so comparisons that can distinguish `-0.0` from `+0.0` stay in DataFusion.
#[test]
fn test_ree_dictionary_float_comparison_is_unsupported() -> DFResult<()> {
    let ree_dict = DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new(
            "values",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64)),
            true,
        )),
    );
    let schema = Schema::new(vec![
        Field::new("a", ree_dict.clone(), true),
        Field::new("b", ree_dict, true),
    ]);

    let col_eq_col = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Column::new("b", 1)),
    )) as Arc<dyn PhysicalExpr>;
    assert!(!converts(&col_eq_col, &schema)?);

    let col_eq_plain_zero = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(0.0)))),
    )) as Arc<dyn PhysicalExpr>;
    assert!(!converts(&col_eq_plain_zero, &schema)?);

    Ok(())
}

/// A float list without a zero gives the rows that DataFusion gives, for a list of any length.
#[rstest]
fn test_float_in_list_matches_datafusion(
    #[values(2, 8)] len: usize,
    #[values(false, true)] negated: bool,
) -> anyhow::Result<()> {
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

    assert_native_matches(expr, batch)
}

/// A pushed list that holds one float zero matches both zeros, as DataFusion's `IN` does.
#[rstest]
fn test_float_in_list_makes_zeros_equal(#[values(0.0, -0.0)] zero: f64) -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("value", DataType::Float64, false)]);
    let expr = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("value", 0)),
        vec![
            Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(zero)))),
            Arc::new(df_expr::Literal::new(ScalarValue::Float64(Some(1.0)))),
        ],
        false,
        &schema,
    )?) as Arc<dyn PhysicalExpr>;
    let converted = convert(expr, &schema)?;

    let session = VortexSession::default();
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
    Ok(())
}

#[rstest]
#[case::like_normal(false, false)]
#[case::like_negated(true, false)]
#[case::like_case_insensitive(false, true)]
#[case::like_negated_case_insensitive(true, true)]
fn test_expr_from_df_like(#[case] negated: bool, #[case] case_insensitive: bool) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("text_col", 0)) as Arc<dyn PhysicalExpr>;
    let pattern = Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
        "test%".to_string(),
    )))) as Arc<dyn PhysicalExpr>;
    let like_expr = df_expr::LikeExpr::new(negated, case_insensitive, expr, pattern);

    let result = convert(
        Arc::new(like_expr),
        &Schema::new(vec![Field::new("text_col", DataType::Utf8, true)]),
    )?;
    let like_opts = result.as_::<Like>();
    assert_eq!(
        like_opts,
        &LikeOptions {
            negated,
            case_insensitive
        }
    );
    Ok(())
}

#[test]
fn test_like_preserves_nullable_input_through_non_nullable_cast() -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!((
        "text_col",
        Utf8View,
        vec![Some("google"), None, Some("example")]
    ))?;
    let column = Arc::new(df_expr::Column::new("text_col", 0)) as Arc<dyn PhysicalExpr>;
    let cast = Arc::new(df_expr::CastExpr::new_with_target_field(
        column,
        Arc::new(Field::new("text_col", DataType::Utf8View, false)),
        None,
    )) as Arc<dyn PhysicalExpr>;
    let pattern = Arc::new(df_expr::Literal::new(ScalarValue::Utf8View(Some(
        "%google%".to_string(),
    )))) as Arc<dyn PhysicalExpr>;
    let like = Arc::new(df_expr::LikeExpr::new(false, false, cast, pattern));

    assert_native_matches(like, batch)
}

#[rstest]
fn test_expr_from_df_octet_length(test_schema: Schema) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("name", 1)) as Arc<dyn PhysicalExpr>;
    let octet_length = octet_length_expr(expr, &test_schema);

    let result = convert(octet_length, &test_schema)?;

    assert_snapshot!(result.display_tree().to_string(), @r"
    vortex.cast(i32?)
    └── input: vortex.byte_length()
        └── input: vortex.get_item(name)
            └── input: vortex.root()
    ");
    Ok(())
}

#[rstest]
fn test_expr_from_df_array_length(test_schema: Schema) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let array_length = array_length_expr(vec![expr], &test_schema);

    let result = convert(array_length, &test_schema)?;

    assert_snapshot!(result.display_tree().to_string(), @r"
    vortex.cast(u64?)
    └── input: vortex.list.length()
        └── input: vortex.get_item(tags)
            └── input: vortex.root()
    ");
    Ok(())
}

#[rstest]
// Supported types
#[case::null(DataType::Null, true)]
#[case::boolean(DataType::Boolean, true)]
#[case::int8(DataType::Int8, true)]
#[case::int16(DataType::Int16, true)]
#[case::int32(DataType::Int32, true)]
#[case::int64(DataType::Int64, true)]
#[case::uint8(DataType::UInt8, true)]
#[case::uint16(DataType::UInt16, true)]
#[case::uint32(DataType::UInt32, true)]
#[case::uint64(DataType::UInt64, true)]
#[case::float32(DataType::Float32, true)]
#[case::float64(DataType::Float64, true)]
#[case::utf8(DataType::Utf8, true)]
#[case::utf8_view(DataType::Utf8View, true)]
#[case::binary(DataType::Binary, true)]
#[case::fixed_size_binary(DataType::FixedSizeBinary(16), true)]
#[case::binary_view(DataType::BinaryView, true)]
#[case::date32(DataType::Date32, true)]
#[case::date64(DataType::Date64, true)]
#[case::timestamp_ms(DataType::Timestamp(ArrowTimeUnit::Millisecond, None), true)]
#[case::timestamp_us(
    DataType::Timestamp(ArrowTimeUnit::Microsecond, Some(Arc::from("UTC"))),
    true
)]
#[case::time32_s(DataType::Time32(ArrowTimeUnit::Second), true)]
#[case::time64_ns(DataType::Time64(ArrowTimeUnit::Nanosecond), true)]
#[case::fixed_size_binary(DataType::FixedSizeBinary(3), true)]
// Unsupported types
#[case::list(
    DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
    false
)]
#[case::struct_type(DataType::Struct(vec![Field::new("field", DataType::Int32, true)].into()
), false)]
// Dictionary types - should be supported if value type is supported
#[case::dict_utf8(
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
    true
)]
#[case::dict_int32(
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Int32)),
    true
)]
#[case::dict_unsupported(
    DataType::Dictionary(
        Box::new(DataType::UInt32),
        Box::new(DataType::List(Arc::new(Field::new("item", DataType::Int32, true))))
    ),
    false
)]
// Run-end encoded types - should be supported if value type is supported
#[case::ree_utf8(ree_utf8(DataType::Int32), true)]
#[case::ree_unsupported(
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new(
            "values",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true
        ))
    ),
    false
)]
#[case::ree_dict_utf8(
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new(
            "values",
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
            true
        ))
    ),
    true
)]
// Arrow's comparison kernels only unwrap run-end encoding as the outermost layer.
#[case::ree_of_ree(
    DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new("values", ree_utf8(DataType::Int32), true))
    ),
    false
)]
#[case::dict_of_ree(
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(ree_utf8(DataType::Int32))),
    false
)]
fn test_supported_data_types(#[case] data_type: DataType, #[case] expected: bool) {
    assert_eq!(supported_data_types(&data_type), expected);
}

#[rstest]
fn test_can_be_pushed_down_column_supported(test_schema: Schema) -> DFResult<()> {
    let col_expr = Arc::new(df_expr::Column::new("id", 0)) as Arc<dyn PhysicalExpr>;

    assert!(converts(&col_expr, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::interval(DataType::Interval(IntervalUnit::YearMonth))]
#[case::decimal32(DataType::Decimal32(1, 2))]
#[case::decimal64(DataType::Decimal64(1, 2))]
#[case::decimal128(DataType::Decimal128(1, 2))]
#[case::decimal256(DataType::Decimal256(1, 2))]
fn test_unsupported_field_is_declined_only_when_referenced(
    #[case] unsupported: DataType,
    #[values(false, true)] referenced: bool,
) -> DFResult<()> {
    let schema = Schema::new(vec![
        Field::new("unsupported", unsupported, true),
        Field::new("id", DataType::Int32, false),
    ]);
    if referenced {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::IsNotNullExpr::new(Arc::new(
            df_expr::Column::new("unsupported", 0),
        )));
        assert!(!converts(&expr, &schema)?);
    } else {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("id", 1)),
            DFOperator::Eq,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))),
        ));
        assert_eq!(
            convert(expr, &schema)?,
            Compare.new_expr(
                CompareOperator::Eq.into(),
                [get_item("id", root()), lit(42i32)]
            ),
        );
    }
    Ok(())
}

#[test]
fn test_literal_ignores_unreferenced_malformed_decimal() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "invalid",
        DataType::Decimal128(1, 2),
        true,
    )]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42))));
    assert_eq!(convert(expr, &schema)?, lit(42i32));
    Ok(())
}

#[test]
fn test_projection_ignores_unreferenced_unsupported_field() -> DFResult<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "unsupported",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        ),
        Field::new("b", DataType::Int32, false),
    ]);
    let projection = ProjectionExprs::from(vec![ProjectionExpr::new(
        Arc::new(
            df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("b", 2)),
                DFOperator::Plus,
                Arc::new(
                    df_expr::BinaryExpr::new(
                        Arc::new(df_expr::Column::new("a", 0)),
                        DFOperator::Plus,
                        Arc::new(df_expr::Column::new("b", 2)),
                    )
                    .with_fail_on_overflow(true),
                ),
            )
            .with_fail_on_overflow(true),
        ),
        "sum",
    )]);
    let output_schema = projection.project_schema(&schema)?;
    let processed = DefaultExpressionConverter::default().split_projection(
        projection,
        &schema,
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
    assert_eq!(
        processed.leftover_projection,
        ProjectionExprs::from(vec![ProjectionExpr::new(
            Arc::new(df_expr::Column::new("sum", 0)),
            "sum",
        )]),
    );
    Ok(())
}

#[rstest]
fn test_referenced_field_preserves_extension_metadata(
    #[values(false, true)] nested: bool,
) -> DFResult<()> {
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
        Field::new(
            "unsupported",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        ),
        field,
    ]);
    assert_eq!(convert(expr, &schema)?, expected);
    Ok(())
}

#[rstest]
fn test_nested_column_conversion(test_schema: Schema) -> DFResult<()> {
    let col_expr = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;

    assert!(converts(&col_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_column_not_found(test_schema: Schema) {
    let col_expr = Arc::new(df_expr::Column::new("nonexistent", 99)) as Arc<dyn PhysicalExpr>;

    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&col_expr, &test_schema)
            .is_err()
    );
}

#[rstest]
fn test_can_be_pushed_down_literal_supported(test_schema: Schema) -> DFResult<()> {
    let lit_expr =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>;

    assert!(converts(&lit_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_literal_unsupported(test_schema: Schema) -> DFResult<()> {
    let value = ScalarValue::IntervalYearMonth(Some(1));
    let lit_expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(value));

    assert!(!converts(&lit_expr, &test_schema)?);

    Ok(())
}

fn dictionary_scalar(value: ScalarValue) -> ScalarValue {
    ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(value))
}

fn run_end_encoded_scalar(value: ScalarValue) -> ScalarValue {
    ScalarValue::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int16, false)),
        Arc::new(Field::new("values", value.data_type(), true)),
        Box::new(value),
    )
}

fn union_scalar(value: ScalarValue) -> DFResult<ScalarValue> {
    let fields = UnionFields::try_new([0], [Field::new("value", value.data_type(), true)])?;
    Ok(ScalarValue::Union(
        Some((0, Box::new(value))),
        fields,
        UnionMode::Sparse,
    ))
}

#[rstest]
#[case::negative_width(ScalarValue::FixedSizeBinary(-1, None), "non-negative fixed-size binary width, got -1")]
#[case::incorrect_length(ScalarValue::FixedSizeBinary(2, Some(vec![0])), "payload of 2 bytes, got 1")]
fn test_fixed_size_binary_literal_rejects_invalid_input(
    #[case] value: ScalarValue,
    #[case] expected_error: &str,
) -> DFResult<()> {
    let values = [
        value.clone(),
        dictionary_scalar(value.clone()),
        run_end_encoded_scalar(value.clone()),
        dictionary_scalar(run_end_encoded_scalar(value.clone())),
        union_scalar(value)?,
    ];
    let converter = DefaultExpressionConverter::default();
    let schema = Schema::empty();

    for value in values {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(value));
        let error = converter.try_convert(&expr, &schema).unwrap_err();

        assert!(error.to_string().contains(expected_error), "{error}");
    }

    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_binary_supported(test_schema: Schema) -> DFResult<()> {
    let left = Arc::new(df_expr::Column::new("id", 0)) as Arc<dyn PhysicalExpr>;
    let right =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>;
    let binary_expr =
        Arc::new(df_expr::BinaryExpr::new(left, DFOperator::Eq, right)) as Arc<dyn PhysicalExpr>;

    assert!(converts(&binary_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_binary_unsupported_operator(test_schema: Schema) -> DFResult<()> {
    let left = Arc::new(df_expr::Column::new("id", 0)) as Arc<dyn PhysicalExpr>;
    let right =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>;
    let binary_expr = Arc::new(df_expr::BinaryExpr::new(
        left,
        DFOperator::AtQuestion,
        right,
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&binary_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_binary_unsupported_operand(test_schema: Schema) -> DFResult<()> {
    let left = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let right =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>;
    let binary_expr =
        Arc::new(df_expr::BinaryExpr::new(left, DFOperator::Eq, right)) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&binary_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_like_supported(test_schema: Schema) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("name", 1)) as Arc<dyn PhysicalExpr>;
    let pattern = Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
        "test%".to_string(),
    )))) as Arc<dyn PhysicalExpr>;
    let like_expr =
        Arc::new(df_expr::LikeExpr::new(false, false, expr, pattern)) as Arc<dyn PhysicalExpr>;

    assert!(converts(&like_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_like_unsupported_operand(test_schema: Schema) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let pattern = Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
        "test%".to_string(),
    )))) as Arc<dyn PhysicalExpr>;
    let like_expr =
        Arc::new(df_expr::LikeExpr::new(false, false, expr, pattern)) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&like_expr, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_octet_length_unsupported_operand(test_schema: Schema) -> DFResult<()> {
    let expr = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let octet_length = Arc::new(ScalarFunctionExpr::new(
        "octet_length",
        Arc::new(ScalarUDF::from(OctetLengthFunc::new())),
        vec![expr],
        Arc::new(Field::new("octet_length", DataType::Int32, true)),
        Arc::new(ConfigOptions::new()),
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&octet_length, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::plain(DataType::FixedSizeBinary(2))]
#[case::dictionary(DataType::Dictionary(
    Box::new(DataType::Int8),
    Box::new(DataType::FixedSizeBinary(2)),
))]
fn test_octet_length_recognizer_declines_fixed_size_binary(
    #[case] dtype: DataType,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("key", dtype, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "octet_length",
        Arc::new(ScalarUDF::from(OctetLengthFunc::new())),
        vec![Arc::new(df_expr::Column::new("key", 0))],
        Arc::new(Field::new("octet_length", DataType::Int32, true)),
        Arc::new(ConfigOptions::new()),
    ));
    let session = VortexSession::default();
    let ctx = Ctx::new(&schema, &session);

    assert!(ConvertOctetLength::recognize(&expr, &ctx, None)?.is_none());

    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_array_length_unsupported_operand(test_schema: Schema) -> DFResult<()> {
    // `array_length` over a non-list column cannot be pushed down.
    let expr = Arc::new(df_expr::Column::new("name", 1)) as Arc<dyn PhysicalExpr>;
    let array_length = Arc::new(ScalarFunctionExpr::new(
        "array_length",
        Arc::new(ScalarUDF::from(ArrayLength::new())),
        vec![expr],
        Arc::new(Field::new("array_length", DataType::UInt64, true)),
        Arc::new(ConfigOptions::new()),
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&array_length, &test_schema)?);
    Ok(())
}

#[rstest]
fn test_can_be_pushed_down_array_length_dimension_one_supported(
    test_schema: Schema,
) -> DFResult<()> {
    // `array_length(arr, 1)` is the first-dimension length, equivalent to `list_length`.
    let list = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let dimension =
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(1)))) as Arc<dyn PhysicalExpr>;
    let array_length = array_length_expr(vec![list, dimension], &test_schema);

    assert!(converts(&array_length, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::higher(Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(2)))))]
#[case::zero(Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(0)))))]
#[case::negative(Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(-1)))))]
#[case::null(Arc::new(df_expr::Literal::new(ScalarValue::Int64(None))))]
#[case::dynamic(Arc::new(df_expr::CastExpr::new(
    Arc::new(df_expr::Column::new("id", 0)),
    DataType::Int64,
    None,
)))]
fn test_can_be_pushed_down_array_length_higher_dimension_not_supported(
    test_schema: Schema,
    #[case] dimension: Arc<dyn PhysicalExpr>,
) -> DFResult<()> {
    let list = Arc::new(df_expr::Column::new("tags", 5)) as Arc<dyn PhysicalExpr>;
    let array_length = array_length_expr(vec![list, dimension], &test_schema);
    assert!(!converts(&array_length, &test_schema)?);
    Ok(())
}

#[rstest]
#[case::octet_zero(OctetLengthFunc::new().into(), 0)]
#[case::octet_two(OctetLengthFunc::new().into(), 2)]
#[case::array_zero(ArrayLength::new().into(), 0)]
#[case::array_three(ArrayLength::new().into(), 3)]
fn test_length_function_invalid_arity(#[case] function: ScalarUDF, #[case] arity: usize) {
    let input = Arc::new(df_expr::Literal::new(ScalarValue::Null)) as Arc<dyn PhysicalExpr>;
    let name = function.name().to_owned();
    let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        &name,
        Arc::new(function),
        vec![input; arity],
        Arc::new(Field::new("", DataType::Int64, true)),
        Arc::new(ConfigOptions::new()),
    ));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &Schema::empty())
            .is_err()
    );
}

// https://github.com/vortex-data/vortex/issues/6211
#[tokio::test]
async fn test_cast_int_to_string() -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();

    ctx.session
        .sql(r#"copy (select 1 as id) to 'example.vortex'"#)
        .await?
        .show()
        .await?;

    let batches = ctx
        .session
        .sql(r#"select cast(id as string) as sid from 'example.vortex' where id > 0"#)
        .await?
        .collect()
        .await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let actual = ScalarValue::try_from_array(batches[0].column(0).as_ref(), 0)?;
    assert!(
        matches!(&actual, ScalarValue::Utf8(Some(value)) | ScalarValue::Utf8View(Some(value)) if value == "1")
    );

    let batches = ctx
        .session
        .sql(r#"select id from 'example.vortex' where cast (id as string) == '1'"#)
        .await?
        .collect()
        .await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let actual = ScalarValue::try_from_array(batches[0].column(0).as_ref(), 0)?;
    assert_eq!(actual, ScalarValue::Int64(Some(1)));

    // This fails as it pushes string cast to the scan
    let batches = ctx
        .session
        .sql(r#"select cast(id as string) from 'example.vortex'"#)
        .await?
        .collect()
        .await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let actual = ScalarValue::try_from_array(batches[0].column(0).as_ref(), 0)?;
    assert!(
        matches!(&actual, ScalarValue::Utf8(Some(value)) | ScalarValue::Utf8View(Some(value)) if value == "1")
    );

    Ok(())
}

/// A cast whose target is a UUID-tagged `FixedSizeBinary(16)` must resolve
/// through the dtype extension registry (UUID is registered on the default
/// session) instead of the static, non-plugin-aware `DType::from_arrow`,
/// which does not support `FixedSizeBinary` and previously panicked here.
#[test]
fn test_cast_to_uuid_resolves_via_registry() -> anyhow::Result<()> {
    let mut uuid_field = Field::new("id", DataType::FixedSizeBinary(16), true);
    uuid_field.try_with_extension_type(ArrowUuid)?;

    let child = Arc::new(df_expr::Column::new("id", 0)) as Arc<dyn PhysicalExpr>;
    let schema = Schema::new(vec![uuid_field.clone()]);
    let cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new_with_target_field(
        child,
        Arc::new(uuid_field),
        None,
    ));

    // Must convert without panicking — the static path would `unimplemented!()`.
    assert!(converts(&cast, &schema)?);
    Ok(())
}

/// Test that applying a CASE expression to an Arrow RecordBatch using DataFusion
/// matches the result of applying the converted Vortex expression.
#[test]
fn test_case_when_datafusion_vortex_equivalence() -> anyhow::Result<()> {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )])),
        vec![Arc::new(Int32Array::from(vec![1, 5, 10, 15, 20]))],
    )?;
    let value: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("value", 0));
    let int32 =
        |v| Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(v)))) as Arc<dyn PhysicalExpr>;
    let greater_than = |threshold| {
        Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&value),
            DFOperator::Gt,
            int32(threshold),
        )) as Arc<dyn PhysicalExpr>
    };

    // CASE WHEN value > 10 THEN 100 WHEN value > 5 THEN 50 ELSE 0 END
    let case_expr = df_expr::CaseExpr::try_new(
        None,
        vec![(greater_than(10), int32(100)), (greater_than(5), int32(50))],
        Some(int32(0)),
    )?;
    assert_native_matches(Arc::new(case_expr), batch)
}

fn assert_native_matches(expr: Arc<dyn PhysicalExpr>, batch: RecordBatch) -> anyhow::Result<()> {
    let session = VortexSession::default();
    let converted = DefaultExpressionConverter::new(session.clone())
        .try_convert(&expr, &batch.schema())?
        .ok_or_else(|| anyhow::anyhow!("Expected native conversion for {expr}"))?;
    for constant in [false, true] {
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
                    // CASE specializations can infer different nullability while producing
                    // identical values. Widen both sides without changing their nulls.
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

#[rstest]
#[case::ordinary(vec![Some(i32::MIN), Some(i32::MAX), Some(-1), Some(0), None], vec![2, 2, 2, 2, 0])]
#[case::zero(vec![Some(1)], vec![0])]
#[case::overflow(vec![Some(i32::MIN)], vec![-1])]
fn test_native_integer_division(
    #[case] values: Vec<Option<i32>>,
    #[case] denominators: Vec<i32>,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, values), ("b", Int32, denominators))?;
    assert_native_matches(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            DFOperator::Divide,
            Arc::new(df_expr::Column::new("b", 1)),
        )),
        batch,
    )
}

#[rstest]
#[case::add(DFOperator::Plus)]
#[case::sub(DFOperator::Minus)]
#[case::mul(DFOperator::Multiply)]
#[case::div(DFOperator::Divide)]
fn test_native_float_arithmetic(#[case] operator: DFOperator) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(
        (
            "a",
            Float64,
            vec![
                Some(f64::NAN),
                Some(f64::INFINITY),
                Some(-0.0),
                Some(f64::MAX),
                None
            ]
        ),
        ("b", Float64, vec![0.0, f64::NEG_INFINITY, 0.0, 2.0, 0.0])
    )?;
    assert_native_matches(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            operator,
            Arc::new(df_expr::Column::new("b", 1)),
        )),
        batch,
    )
}

#[rstest]
#[case::identity(DataType::Int32)]
#[case::widen(DataType::Int64)]
fn test_native_integer_cast(#[case] target: DataType) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!((
        "a",
        Int32,
        vec![Some(i32::MIN), Some(i32::MAX), Some(0), None]
    ))?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            target,
            None,
        )),
        batch,
    )
}

#[test]
fn test_native_float_cast() -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!((
        "a",
        Float32,
        vec![
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(-0.0),
            Some(f32::MAX),
            None
        ]
    ))?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            DataType::Float64,
            None,
        )),
        batch,
    )
}

#[rstest]
#[case::bool_to_f64(
    Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
    DataType::Float64
)]
#[case::i8_to_f64(
    Arc::new(Int8Array::from(vec![Some(i8::MIN), Some(i8::MAX), None])),
    DataType::Float64
)]
#[case::i64_to_f64(
    Arc::new(Int64Array::from(vec![Some(i64::MIN), Some(i64::MAX), Some((1 << 53) + 1), None])),
    DataType::Float64
)]
#[case::u64_to_f64(
    Arc::new(UInt64Array::from(vec![Some(u64::MAX), Some((1 << 53) + 1), None])),
    DataType::Float64
)]
#[case::u8_to_i16(
    Arc::new(UInt8Array::from(vec![Some(u8::MAX), Some(0), None])),
    DataType::Int16
)]
#[case::u32_to_i64(
    Arc::new(UInt32Array::from(vec![Some(u32::MAX), Some(0), None])),
    DataType::Int64
)]
fn test_native_numeric_cast(
    #[case] values: arrow_array::ArrayRef,
    #[case] target: DataType,
) -> anyhow::Result<()> {
    let batch = RecordBatch::try_from_iter([("a", values)])?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            target,
            None,
        )),
        batch,
    )
}

#[rstest]
fn test_native_list_cast_to_float64(
    #[values(DataType::Boolean, DataType::Int32, DataType::Int64, DataType::UInt64)]
    element: DataType,
    #[values(false, true)] large: bool,
) -> anyhow::Result<()> {
    let list_type = |element: DataType| {
        let item = Arc::new(Field::new("item", element, true));
        if large {
            DataType::LargeList(item)
        } else {
            DataType::List(item)
        }
    };
    let lists = ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(-1), None, Some((1 << 53) + 1)]),
        Some(vec![]),
        None,
        Some(vec![Some(0), Some(1)]),
    ]);
    let batch = RecordBatch::try_from_iter([("xs", cast(&lists, &list_type(element))?)])?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("xs", 0)),
            list_type(DataType::Float64),
            None,
        )),
        batch,
    )
}

#[rstest]
#[case::narrow(DataType::Int8)]
#[case::signedness(DataType::UInt32)]
#[case::string(DataType::Utf8)]
#[case::decimal(DataType::Decimal128(10, 2))]
fn test_cast_falls_back(#[case] target: DataType) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        target,
        None,
    ));
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[test]
fn test_cast_options_fall_back() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DataType::Int64,
        Some(datafusion_common::arrow::compute::CastOptions {
            safe: true,
            format_options: DEFAULT_FORMAT_OPTIONS,
        }),
    ));
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
#[case::fixed_size_list(
    DataType::new_fixed_size_list(DataType::Int32, 2, true),
    DataType::new_list(DataType::Float64, true)
)]
#[case::non_nullable_elements(
    DataType::new_list(DataType::Int32, true),
    DataType::new_list(DataType::Float64, false)
)]
#[case::string_elements(
    DataType::new_list(DataType::Utf8, true),
    DataType::new_list(DataType::Float64, true)
)]
fn test_list_cast_falls_back(#[case] source: DataType, #[case] target: DataType) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("xs", source, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("xs", 0)),
        target,
        None,
    ));
    assert!(!converts(&expr, &schema)?);
    Ok(())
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

/// Plans `predicate` as DataFusion does: type coercion, simplification, then physical planning.
fn plan_predicate(predicate: &str, schema: &Schema) -> DFResult<Arc<dyn PhysicalExpr>> {
    let df_schema = DFSchema::try_from(schema.clone())?;
    plan_expr(
        SessionContext::new().parse_sql_expr(predicate, &df_schema)?,
        schema,
    )
}

/// Plans a logical `expr` as DataFusion does: type coercion, simplification, then physical planning.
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

fn string_function_batch(values: arrow_array::ArrayRef) -> anyhow::Result<RecordBatch> {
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
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", values.data_type().clone(), true),
        Field::new("needle", DataType::Utf8, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![values, Arc::new(needles)],
    )?)
}

fn string_function_values() -> StringArray {
    StringArray::from(vec![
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
    ])
}

/// Checks both natural coercion and an explicit supported `Utf8View` cast across encodings.
/// The explicit cast exercises native dictionary evaluation even when natural coercion would
/// decode to `Utf8` and conversion must decline it. Actual SQL filter placement is tested in
/// `persistent::tests::test_string_function_filter_pushdown`.
#[rstest]
#[case::lower("lower({input})", true)]
#[case::equality("lower({input}) = 'great-lakes'", true)]
#[case::reverse_equality("'ος' = lower({input})", true)]
#[case::expanding_equality("lower({input}) = 'i̇éx%_\\'", true)]
#[case::null_equality("lower({input}) = NULL", true)]
#[case::membership("lower({input}) IN ('great-lakes', 'ος', NULL)", true)]
#[case::negated("lower({input}) NOT IN ('great-lakes', 'ος')", true)]
#[case::position("strpos(lower({input}), needle)", false)]
#[case::position_found("strpos(lower({input}), needle) > 0", false)]
#[case::position_literal("strpos(lower({input}), '%_\\') > 0", false)]
#[case::contains("contains({input}, 'X')", false)]
#[case::contains_lower("contains(lower({input}), 'great')", false)]
#[case::contains_negated("NOT contains(lower({input}), 'σ')", false)]
#[case::contains_wildcards("contains(lower({input}), '%_\\')", false)]
#[case::contains_empty("contains({input}, '')", false)]
#[case::prefix_wildcards("starts_with(lower({input}), '%_\\')", false)]
#[case::suffix("ends_with(lower({input}), 'fix')", false)]
#[case::suffix_wildcards("ends_with(lower({input}), '%_\\')", false)]
fn test_string_functions_match_datafusion(
    #[case] sql_template: &str,
    #[case] converts_dictionary: bool,
    #[values(false, true)] cast_to_view: bool,
) -> anyhow::Result<()> {
    let input = if cast_to_view {
        "arrow_cast(s, 'Utf8View')"
    } else {
        "s"
    };
    let sql = sql_template.replace("{input}", input);
    let strings = string_function_values();
    let dictionary = DictionaryArray::<UInt32Type>::from_iter(strings.iter());
    let runs = cast(&dictionary, &ree_dict_utf8(DataType::Int32))?;
    for values in [
        cast(&strings, &DataType::Utf8View)?,
        Arc::new(strings) as arrow_array::ArrayRef,
        Arc::new(dictionary),
        runs,
    ] {
        let dictionary = matches!(values.data_type(), DataType::Dictionary(..));
        let batch = string_function_batch(values)?;
        let expr = plan_predicate(&sql, &batch.schema())?;
        // These are valid inputs: an error from both engines must not count as agreement.
        expr.evaluate(&batch)?.into_array(batch.num_rows())?;
        if dictionary && !cast_to_view && !converts_dictionary {
            assert!(!converts(&expr, &batch.schema())?, "{sql}: {expr}");
            continue;
        }
        let native = convert(Arc::clone(&expr), &batch.schema())?;
        let session = VortexSession::default();
        let serialized = native.serialize_proto()?;
        assert_eq!(Expression::from_proto(&serialized, &session)?, native);
        assert_native_matches(expr, batch)?;
    }
    Ok(())
}

/// A non-literal needle cannot become a LIKE pattern, so DataFusion evaluates it.
#[rstest]
#[case::contains("contains(s, needle)")]
#[case::prefix("starts_with(s, needle)")]
#[case::suffix("ends_with(s, needle)")]
fn test_string_match_with_column_needle_is_not_converted(#[case] sql: &str) -> anyhow::Result<()> {
    let batch = string_function_batch(Arc::new(string_function_values()))?;
    let expr = plan_predicate(sql, &batch.schema())?;
    assert!(!converts(&expr, &batch.schema())?);
    Ok(())
}

/// Exercises native dictionary arguments without planner-inserted decoding casts. DataFusion
/// preserves dictionaries for `lower` today; the other functions need equivalent upstream
/// support. Compare native evaluation against DataFusion on decoded strings.
#[rstest]
#[case::lower(LowerFunc::new().into(), None, "lower(s)")]
#[case::strpos(StrposFunc::new().into(), Some("x"), "strpos(s, 'x')")]
#[case::contains(ContainsFunc::new().into(), Some("%_\\"), "contains(s, '%_\\')")]
#[case::prefix(StartsWithFunc::new().into(), Some("GrEaT"), "starts_with(s, 'GrEaT')")]
#[case::suffix(EndsWithFunc::new().into(), Some("fix"), "ends_with(s, 'fix')")]
fn test_string_function_on_uncast_dictionary(
    #[case] function: ScalarUDF,
    #[case] needle: Option<&str>,
    #[case] sql: &str,
) -> anyhow::Result<()> {
    let strings = string_function_values();
    let dictionary = string_function_batch(Arc::new(DictionaryArray::<UInt32Type>::from_iter(
        strings.iter(),
    )))?;
    let mut args = vec![df_expr::col("s", &dictionary.schema())?];
    args.extend(needle.map(df_expr::lit));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(function),
        args,
        &dictionary.schema(),
        Arc::new(ConfigOptions::new()),
    )?);
    let native = convert(expr, &dictionary.schema())?;

    let session = VortexSession::default();
    let mut ctx = session.create_execution_ctx();
    let actual = session
        .arrow()
        .from_arrow_record_batch(dictionary.clone(), &dictionary.schema())?
        .apply(&native)?;
    let decoded = string_function_batch(Arc::new(strings))?;
    let expected_expr = plan_predicate(sql, &decoded.schema())?;
    let expected = expected_expr
        .evaluate(&decoded)?
        .into_array(decoded.num_rows())?;
    let expected = session.arrow().from_arrow_array(
        expected,
        expected_expr.return_field(&decoded.schema())?.as_ref(),
    )?;
    assert_arrays_eq!(actual, expected, &mut ctx);
    Ok(())
}

#[test]
fn test_large_string_position_matches_datafusion() -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(
        ("s", LargeUtf8, vec![Some("é📊hello"), None, Some("")]),
        ("needle", LargeUtf8, vec![Some("h"), Some(""), Some("x")])
    )?;
    assert_native_matches(plan_predicate("strpos(s, needle)", &batch.schema())?, batch)
}

/// Regression test for #10634: coercion casts `REE<Dict<Utf8>>` columns to `Dict<Utf8>` before
/// comparing them, and the converter must drop that cast rather than decline the predicate.
#[rstest]
#[case::ree_eq("ree_dict = 'x'")]
#[case::ree_or("ree_dict = 'x' OR ree_dict = 'y'")]
#[case::ree_in("ree_dict IN ('x', 'y', 'z')")]
#[case::dict_eq("dict = 'x'")]
#[case::plain_eq("plain = 'x'")]
fn test_coerced_string_comparison_drops_encoding_cast(#[case] predicate: &str) -> DFResult<()> {
    let schema = Schema::new(vec![
        Field::new("ree_dict", ree_dict_utf8(DataType::Int32), true),
        Field::new("dict", dict_utf8(DataType::UInt32), true),
        Field::new("plain", DataType::Utf8, true),
    ]);
    let converted = convert(plan_predicate(predicate, &schema)?, &schema)?;
    assert!(!contains_cast(&converted), "{}", converted.display_tree());
    Ok(())
}

#[rstest]
#[case::ree_to_dict(ree_dict_utf8(DataType::Int32), dict_utf8(DataType::UInt32))]
#[case::ree_int16_run_ends(ree_dict_utf8(DataType::Int16), dict_utf8(DataType::UInt32))]
#[case::ree_identity(ree_dict_utf8(DataType::Int64), ree_dict_utf8(DataType::Int64))]
#[case::int_identity(DataType::Int32, DataType::Int32)]
#[case::utf8_view(DataType::Utf8, DataType::Utf8View)]
#[case::dictionary_view(dict_utf8(DataType::UInt32), DataType::Utf8View)]
#[case::ree_dictionary_view(ree_dict_utf8(DataType::Int32), DataType::Utf8View)]
#[case::ree_dictionary_view_int16(ree_dict_utf8(DataType::Int16), DataType::Utf8View)]
fn test_infallible_encoding_cast_is_dropped(
    #[case] source: DataType,
    #[case] target: DataType,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", source, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        target,
        None,
    ));
    let converted = convert(expr, &schema)?;
    assert!(!contains_cast(&converted), "{}", converted.display_tree());
    Ok(())
}

// Arrow expands runs with `Int32` indices and decodes offset-based values through `take`, which
// may overflow; key changes may overflow the target keys.
#[rstest]
#[case::ree_int64_run_ends(ree_dict_utf8(DataType::Int64), dict_utf8(DataType::UInt32))]
#[case::ree_narrow_keys(ree_dict_utf8(DataType::Int32), dict_utf8(DataType::UInt8))]
#[case::ree_decode(ree_dict_utf8(DataType::Int32), DataType::Utf8)]
#[case::ree_plain_utf8(ree_utf8(DataType::Int32), DataType::Utf8)]
#[case::dict_narrow_keys(dict_utf8(DataType::UInt32), dict_utf8(DataType::UInt8))]
#[case::dict_decode(dict_utf8(DataType::UInt32), DataType::Utf8)]
#[case::dict_encode(DataType::Utf8, dict_utf8(DataType::UInt8))]
#[case::large_utf8(DataType::LargeUtf8, DataType::Utf8)]
#[case::large_utf8_view(DataType::LargeUtf8, DataType::Utf8View)]
#[case::view_to_utf8(DataType::Utf8View, DataType::Utf8)]
#[case::ree_plain_view(ree_utf8(DataType::Int32), DataType::Utf8View)]
#[case::ree_int64_view(ree_dict_utf8(DataType::Int64), DataType::Utf8View)]
#[case::large_dictionary_view(
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::LargeUtf8)),
    DataType::Utf8View
)]
fn test_fallible_encoding_cast_falls_back(
    #[case] source: DataType,
    #[case] target: DataType,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", source, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        target,
        None,
    ));
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
#[case::eq("ree_dict = 'x'")]
#[case::not_eq("ree_dict <> 'x'")]
#[case::or("ree_dict = 'x' OR ree_dict = 'y'")]
#[case::in_list("ree_dict IN ('y', 'unused')")]
fn test_ree_dict_comparison_matches_datafusion(#[case] predicate: &str) -> anyhow::Result<()> {
    // Rows: x, x, NULL, y, y, x. The dictionary also holds a value no key references.
    let values = DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::from(vec![Some(0), None, Some(1), Some(0)]),
        Arc::new(StringArray::from(vec!["x", "y", "unused"])),
    )?;
    let ree = RunArray::<Int32Type>::try_new(&Int32Array::from(vec![2, 3, 5, 6]), &values)?;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "ree_dict",
        ree.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ree)])?;
    assert_native_matches(plan_predicate(predicate, &schema)?, batch)
}

/// Filters on plain, dictionary and run-end encoded columns of these value types evaluate the same
/// in Vortex as in DataFusion. Add a value type here when `supported_data_types` starts to accept
/// it.
#[rstest]
fn test_encoded_comparison_matches_datafusion(
    #[values(
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float32,
        DataType::Float64,
        DataType::Decimal128(10, 2),
        DataType::Decimal256(20, 2),
        DataType::Boolean,
        DataType::Date32,
        DataType::Date64,
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, None),
        DataType::Timestamp(ArrowTimeUnit::Millisecond, Some("UTC".into())),
        DataType::Time32(ArrowTimeUnit::Second),
        DataType::Time64(ArrowTimeUnit::Nanosecond),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView
    )]
    value_type: DataType,
    #[values("plain", "dictionary", "ree_int16", "ree_int32", "ree_int64")] encoding: &str,
) -> anyhow::Result<()> {
    // DataFusion casts the literal to the column's dictionary type, which Arrow cannot build for
    // Boolean values, so it cannot plan the comparison.
    if value_type == DataType::Boolean && encoding == "dictionary" {
        return Ok(());
    }
    let distinct = if value_type.is_string() || value_type.is_binary() {
        cast(
            &StringArray::from(vec!["x", "y", "unused", "other"]),
            &value_type,
        )?
    } else {
        // DataFusion compares the bits of encoded floats, so a comparison with a float zero is
        // not pushed down.
        let ints = Int64Array::from(vec![1, 2, 3, 4]);
        cast(&ints, &value_type).or_else(|_| cast(&cast(&ints, &DataType::Int32)?, &value_type))?
    };
    // Rows: v0, v0, NULL, v1, v1, v0. The dictionary also holds values no key references.
    let dictionary = DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::from(vec![Some(0), Some(0), None, Some(1), Some(1), Some(0)]),
        distinct,
    )?;
    let unused = ScalarValue::try_from_array(dictionary.values(), 2)?;
    let other = ScalarValue::try_from_array(dictionary.values(), 3)?;
    let plain = cast(&dictionary, &value_type)?;
    let run_ends = |run_ends: DataType| {
        cast(
            &plain,
            &DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", run_ends, false)),
                Arc::new(Field::new("values", value_type.clone(), true)),
            ),
        )
    };
    let encoded = match encoding {
        "plain" => Arc::clone(&plain),
        "dictionary" => Arc::new(dictionary) as arrow_array::ArrayRef,
        "ree_int16" => run_ends(DataType::Int16)?,
        "ree_int32" => run_ends(DataType::Int32)?,
        "ree_int64" => run_ends(DataType::Int64)?,
        _ => unreachable!(),
    };
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        encoded.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![encoded])?;

    let first = ScalarValue::try_from_array(&plain, 0)?;
    let second = ScalarValue::try_from_array(&plain, 3)?;
    let column = || datafusion::logical_expr::col("c");
    let literal = |value: &ScalarValue| datafusion::logical_expr::lit(value.clone());
    for predicate in [
        column().eq(literal(&first)),
        column().not_eq(literal(&first)),
        column().lt(literal(&second)),
        column().lt_eq(literal(&first)),
        column().gt(literal(&first)),
        column().gt_eq(literal(&second)),
        literal(&first).lt(column()),
        column()
            .eq(literal(&first))
            .and(column().not_eq(literal(&second))),
        column()
            .eq(literal(&first))
            .or(column().eq(literal(&second))),
    ] {
        let expr = plan_expr(predicate, &schema)?;
        expr.evaluate(&batch)?;
        assert_native_matches(expr, batch.clone())?;
    }

    // DataFusion rewrites a column IN list of up to three values into comparisons.
    let null = ScalarValue::try_from(&value_type)?;
    for last in [&second, &null] {
        for negated in [false, true] {
            let list = [&first, &unused, &other, last].map(literal).to_vec();
            let expr = plan_expr(column().in_list(list, negated), &schema)?;
            assert!(
                expr.downcast_ref::<df_expr::InListExpr>().is_some(),
                "{expr}"
            );
            expr.evaluate(&batch)?;
            if last.is_null() && encoding.starts_with("ree") {
                let converted = DefaultExpressionConverter::new(VortexSession::default())
                    .try_convert(&expr, &schema)?;
                assert!(converted.is_none(), "{expr} should stay in DataFusion");
            } else {
                assert_native_matches(expr, batch.clone())?;
            }
        }
    }
    Ok(())
}

#[rstest]
#[case::add(DFOperator::Plus, false)]
#[case::sub(DFOperator::Minus, false)]
#[case::mul(DFOperator::Multiply, false)]
#[case::div(DFOperator::Divide, true)]
fn test_integer_arithmetic_pushdown_respects_overflow_mode(
    #[case] op: DFOperator,
    #[case] converts_when_wrapping: bool,
    #[values(false, true)] checked: bool,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            op,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
        )
        .with_fail_on_overflow(checked),
    );
    let expected = checked || converts_when_wrapping;
    assert_eq!(converts(&expr, &schema)?, expected);
    Ok(())
}

#[rstest]
#[case::add(DFOperator::Plus)]
#[case::sub(DFOperator::Minus)]
#[case::mul(DFOperator::Multiply)]
#[case::div(DFOperator::Divide)]
fn test_native_integer_arithmetic(#[case] op: DFOperator) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(
        ("a", Int32, vec![Some(-12), Some(0), Some(12), None]),
        ("b", Int32, vec![-2, 2, 2, 0])
    )?;
    assert_native_matches(
        Arc::new(
            df_expr::BinaryExpr::new(
                Arc::new(df_expr::Column::new("a", 0)),
                op,
                Arc::new(df_expr::Column::new("b", 1)),
            )
            .with_fail_on_overflow(true),
        ),
        batch,
    )
}

#[rstest]
#[case::add(DFOperator::Plus, i32::MAX, 1)]
#[case::sub(DFOperator::Minus, i32::MIN, 1)]
#[case::mul(DFOperator::Multiply, i32::MAX, 2)]
fn test_integer_arithmetic_overflow_semantics(
    #[case] op: DFOperator,
    #[case] lhs: i32,
    #[case] rhs: i32,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(lhs), None]))?;
    let schema = batch.schema();
    let wrapping: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            op,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(rhs)))),
        )
        .with_fail_on_overflow(false),
    );
    // Wrapping integer arithmetic must stay in DataFusion rather than failing in Vortex.
    assert!(!converts(&wrapping, &schema)?);
    assert!(wrapping.evaluate(&batch).is_ok());

    let checked: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            op,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(rhs)))),
        )
        .with_fail_on_overflow(true),
    );
    // Checked integer arithmetic converts and fails on overflow in both engines.
    let session = VortexSession::default();
    let converted = DefaultExpressionConverter::new(session.clone())
        .try_convert(&checked, &schema)?
        .expect("checked integer arithmetic should convert");
    let mut ctx = session.create_execution_ctx();
    let input = session
        .arrow()
        .from_arrow_record_batch(batch.clone(), &schema)?;
    assert!(
        input
            .apply(&converted)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );
    assert!(checked.evaluate(&batch).is_err());
    Ok(())
}

#[test]
fn test_integer_arithmetic_unsigned_underflow_and_dictionary_overflow_mode() -> anyhow::Result<()> {
    // Unsigned underflow: 0u32 - 1u32 wraps when fail_on_overflow = false.
    let u32_batch = arrow_array::record_batch!(("a", UInt32, vec![Some(0u32), None]))?;
    let u32_schema = u32_batch.schema();
    let wrapping_sub: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            DFOperator::Minus,
            Arc::new(df_expr::Literal::new(ScalarValue::UInt32(Some(1)))),
        )
        .with_fail_on_overflow(false),
    );
    assert!(!converts(&wrapping_sub, &u32_schema)?);
    assert!(wrapping_sub.evaluate(&u32_batch).is_ok());

    let checked_sub: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            DFOperator::Minus,
            Arc::new(df_expr::Literal::new(ScalarValue::UInt32(Some(1)))),
        )
        .with_fail_on_overflow(true),
    );
    let session = VortexSession::default();
    let converted = DefaultExpressionConverter::new(session.clone())
        .try_convert(&checked_sub, &u32_schema)?
        .expect("checked unsigned subtraction should convert");
    let mut ctx = session.create_execution_ctx();
    let input = session
        .arrow()
        .from_arrow_record_batch(u32_batch.clone(), &u32_schema)?;
    assert!(
        input
            .apply(&converted)?
            .execute::<Canonical>(&mut ctx)
            .is_err()
    );
    assert!(checked_sub.evaluate(&u32_batch).is_err());

    // Dictionary-wrapped integer also respects fail_on_overflow.
    let dict_schema = Schema::new(vec![Field::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int32)),
        true,
    )]);
    let dict_wrapping: Arc<dyn PhysicalExpr> = Arc::new(
        df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("d", 0)),
            DFOperator::Plus,
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
        )
        .with_fail_on_overflow(false),
    );
    assert!(!converts(&dict_wrapping, &dict_schema)?);
    Ok(())
}

#[rstest]
#[case::int8_to_int16(DataType::Int8, DataType::Int16)]
#[case::int8_to_int32(DataType::Int8, DataType::Int32)]
#[case::int8_to_int64(DataType::Int8, DataType::Int64)]
#[case::uint8_to_uint64(DataType::UInt8, DataType::UInt64)]
#[case::uint8_to_int16(DataType::UInt8, DataType::Int16)]
#[case::float32_to_float64(DataType::Float32, DataType::Float64)]
#[case::same_type(DataType::Int32, DataType::Int32)]
fn test_try_cast_lossless_converts(
    #[case] source: DataType,
    #[case] target: DataType,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", source, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::TryCastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        target,
    ));
    assert!(converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
#[case::utf8_to_int32(DataType::Utf8, DataType::Int32)]
#[case::int64_to_int32(DataType::Int64, DataType::Int32)]
#[case::float64_to_int64(DataType::Float64, DataType::Int64)]
#[case::int32_to_uint32(DataType::Int32, DataType::UInt32)]
#[case::large_list_to_list(
    DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true))),
    DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
)]
fn test_try_cast_fallible_declined(
    #[case] source: DataType,
    #[case] target: DataType,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", source, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::TryCastExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        target,
    ));
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[test]
fn test_native_try_cast_matches_datafusion() -> anyhow::Result<()> {
    let batch = RecordBatch::try_from_iter([
        (
            "i8_col",
            Arc::new(Int8Array::from(vec![
                Some(i8::MIN),
                Some(0),
                Some(i8::MAX),
                None,
            ])) as arrow_array::ArrayRef,
        ),
        (
            "f32_col",
            Arc::new(arrow_array::Float32Array::from(vec![
                Some(-1.5),
                Some(0.0),
                Some(42.25),
                None,
            ])) as arrow_array::ArrayRef,
        ),
        (
            "non_null_i16",
            Arc::new(arrow_array::Int16Array::from(vec![-5, 0, 7, 42])) as arrow_array::ArrayRef,
        ),
        (
            "ts_ns",
            Arc::new(arrow_array::TimestampNanosecondArray::from(vec![
                Some(-1_500_000_000),
                Some(0),
                Some(2_999_999_999),
                None,
            ])) as arrow_array::ArrayRef,
        ),
    ])?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("i8_col", 0)),
            DataType::Int64,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("f32_col", 1)),
            DataType::Float64,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("i8_col", 0)),
            DataType::Int8,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("non_null_i16", 2)),
            DataType::Int64,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("ts_ns", 3)),
            DataType::Int64,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("ts_ns", 3)),
            DataType::Timestamp(arrow_schema::TimeUnit::Second, None),
        )),
        batch,
    )
}

#[test]
fn test_native_decimal32_decimal64_widening_cast() -> anyhow::Result<()> {
    let batch = RecordBatch::try_from_iter([
        (
            "d32",
            Arc::new(
                arrow_array::Decimal32Array::from(vec![Some(-1234), Some(0), Some(5678), None])
                    .with_precision_and_scale(5, 2)?,
            ) as arrow_array::ArrayRef,
        ),
        (
            "d64",
            Arc::new(
                arrow_array::Decimal64Array::from(vec![Some(-12345), Some(0), Some(67890), None])
                    .with_precision_and_scale(10, 2)?,
            ) as arrow_array::ArrayRef,
        ),
        (
            "d32_neg_scale",
            Arc::new(
                arrow_array::Decimal32Array::from(vec![Some(-12), Some(0), Some(34), None])
                    .with_precision_and_scale(5, -2)?,
            ) as arrow_array::ArrayRef,
        ),
        (
            "d128",
            Arc::new(
                arrow_array::Decimal128Array::from(vec![Some(-12345), Some(0), Some(67890), None])
                    .with_precision_and_scale(12, 2)?,
            ) as arrow_array::ArrayRef,
        ),
    ])?;
    let schema = batch.schema();

    // Widening casts convert and match DataFusion evaluation.
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("d32", 0)),
            DataType::Decimal64(10, 2),
            None,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("d32", 0)),
            DataType::Decimal64(10, 4),
            None,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("d64", 1)),
            DataType::Decimal128(20, 2),
            None,
        )),
        batch.clone(),
    )?;
    // Negative-scale widening, Decimal128 -> Decimal256, and widening via TryCastExpr.
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("d32_neg_scale", 2)),
            DataType::Decimal64(10, 3),
            None,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::CastExpr::new(
            Arc::new(df_expr::Column::new("d128", 3)),
            DataType::Decimal256(40, 2),
            None,
        )),
        batch.clone(),
    )?;
    assert_native_matches(
        Arc::new(df_expr::TryCastExpr::new(
            Arc::new(df_expr::Column::new("d32", 0)),
            DataType::Decimal64(10, 2),
        )),
        batch,
    )?;

    // Narrowing decimal casts stay in DataFusion.
    let narrowing: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("d64", 1)),
        DataType::Decimal32(5, 2),
        None,
    ));
    assert!(!converts(&narrowing, &schema)?);

    // Malformed Arrow decimal target precision (> variant max) stays in DataFusion.
    let malformed: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("d32", 0)),
        DataType::Decimal32(10, 2),
        None,
    ));
    assert!(!converts(&malformed, &schema)?);
    let malformed_try: Arc<dyn PhysicalExpr> = Arc::new(df_expr::TryCastExpr::new(
        Arc::new(df_expr::Column::new("d32", 0)),
        DataType::Decimal64(20, 2),
    ));
    assert!(!converts(&malformed_try, &schema)?);
    Ok(())
}

#[rstest]
#[case::add(DFOperator::Plus)]
#[case::sub(DFOperator::Minus)]
#[case::mul(DFOperator::Multiply)]
#[case::div(DFOperator::Divide)]
fn test_native_decimal_arithmetic(#[case] op: DFOperator) -> anyhow::Result<()> {
    let batch = RecordBatch::try_from_iter([
        (
            "a",
            Arc::new(
                arrow_array::Decimal128Array::from(vec![Some(-1200), Some(0), Some(1200), None])
                    .with_precision_and_scale(12, 2)?,
            ) as arrow_array::ArrayRef,
        ),
        (
            "b",
            Arc::new(
                arrow_array::Decimal128Array::from(vec![-200, 200, 200, 0])
                    .with_precision_and_scale(12, 2)?,
            ) as arrow_array::ArrayRef,
        ),
    ])?;
    assert_native_matches(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::Column::new("a", 0)),
            op,
            Arc::new(df_expr::Column::new("b", 1)),
        )),
        batch,
    )
}

#[rstest]
#[case::then_branch("then")]
#[case::else_branch("else")]
#[case::later_condition("when")]
#[case::no_else("no_else")]
#[case::selected_error("error")]
fn test_native_case_short_circuit(
    #[case] branch: &str,
    #[values(8, 512)] len: usize,
    #[values(false, true)] contiguous: bool,
) -> anyhow::Result<()> {
    let values = [Some(0), Some(2), None, Some(-2)];
    let values = (0..len)
        .map(|i| values[if contiguous { i / (len / 4) } else { i % 4 }])
        .collect::<Vec<_>>();
    let batch = arrow_array::record_batch!(("a", Int32, values))?;
    let a: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let literal = |value| {
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(value)))) as Arc<dyn PhysicalExpr>
    };
    let binary = |left, op, right| {
        Arc::new(df_expr::BinaryExpr::new(left, op, right)) as Arc<dyn PhysicalExpr>
    };
    let division = binary(literal(12), DFOperator::Divide, Arc::clone(&a));
    let is_zero = binary(Arc::clone(&a), DFOperator::Eq, literal(0));
    let (pairs, otherwise) = match branch {
        "then" | "no_else" => (
            vec![(binary(a, DFOperator::NotEq, literal(0)), division)],
            (branch == "then").then(|| literal(0)),
        ),
        "else" => (vec![(is_zero, literal(0))], Some(division)),
        "when" => (
            vec![
                (is_zero, literal(7)),
                (
                    binary(Arc::clone(&division), DFOperator::Gt, literal(0)),
                    division,
                ),
            ],
            Some(literal(0)),
        ),
        "error" => (vec![(is_zero, division)], Some(literal(0))),
        _ => unreachable!(),
    };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(None, pairs, otherwise)?);
    assert_eq!(expr.evaluate(&batch).is_err(), branch == "error");
    assert_native_matches(expr, batch)
}

#[rstest]
fn test_case_unsupported_child_falls_back(#[values(0, 1, 2)] child: usize) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let zero: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0))));
    let unsupported: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Modulo,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
    ));
    let condition: Arc<dyn PhysicalExpr> = if child == 0 {
        Arc::new(df_expr::IsNullExpr::new(Arc::clone(&unsupported)))
    } else {
        Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(true))))
    };
    let then = if child == 1 {
        Arc::clone(&unsupported)
    } else {
        Arc::clone(&zero)
    };
    let otherwise = if child == 2 { unsupported } else { zero };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(condition, then)],
        Some(otherwise),
    )?);
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
#[case::non_nullable(None, None, vec![Some(10), Some(20), Some(30), Some(40)])]
#[case::all_valid(
    Some(vec![true; 4]),
    Some(vec![true; 4]),
    vec![Some(10), Some(20), Some(30), Some(40)],
)]
#[case::null_outer(
    Some(vec![true, false, true, true]),
    None,
    vec![Some(10), None, Some(30), Some(40)],
)]
#[case::null_inner(
    None,
    Some(vec![true, true, false, true]),
    vec![Some(10), Some(20), None, Some(40)],
)]
#[case::null_outer_and_inner(
    Some(vec![true, false, true, true]),
    Some(vec![true, true, false, true]),
    vec![Some(10), None, None, Some(40)],
)]
fn test_native_nested_get_field(
    #[case] outer_validity: Option<Vec<bool>>,
    #[case] inner_validity: Option<Vec<bool>>,
    #[case] mut expected: Vec<Option<i32>>,
    #[values(false, true)] nullable_leaf: bool,
    #[values(false, true)] flattened: bool,
) -> anyhow::Result<()> {
    let parents_all_valid = expected.iter().all(Option::is_some);
    let nullable_outer = outer_validity.is_some();
    let nullable_inner = inner_validity.is_some();
    let mut values = vec![Some(10), Some(20), Some(30), Some(40)];
    if nullable_leaf {
        values[3] = None;
        expected[3] = None;
    }
    let inner = Arc::new(StructArray::new(
        vec![Field::new("leaf", DataType::Int32, nullable_leaf)].into(),
        vec![Arc::new(Int32Array::from(values))],
        inner_validity.map(NullBuffer::from),
    ));
    let outer = Arc::new(StructArray::new(
        vec![Field::new(
            "inner",
            inner.data_type().clone(),
            nullable_inner,
        )]
        .into(),
        vec![inner],
        outer_validity.map(NullBuffer::from),
    ));
    let schema = Arc::new(Schema::new(vec![Field::new(
        "outer",
        outer.data_type().clone(),
        nullable_outer,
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
        return assert_native_matches(expr, batch);
    }

    let session = VortexSession::default();
    let input = session
        .arrow()
        .from_arrow_record_batch(batch.clone(), &batch.schema())?;
    assert_arrays_eq!(
        input.apply(&converted)?,
        PrimitiveArray::from_option_iter(expected),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

/// An [`AnyStorage`] point over `Struct<x: i32, y: i32>`.
fn point_dtype(nullable: bool) -> VortexResult<ExtDTypeRef> {
    let coordinate = DType::Primitive(PType::I32, Nullability::NonNullable);
    let storage = DType::struct_(
        [("x", coordinate.clone()), ("y", coordinate)],
        nullable.into(),
    );

    AnyStorage::dtype(storage)
}

/// A batch with a `point` column and an `outer` struct around the same points, with the point
/// field that `session` infers.
///
/// `x` holds 10, 20, 30, and 40. `point` is null at index 1, and `outer` is null at index 2.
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

/// A registered extension reads its storage through `ext_storage`. The session imports an unknown
/// extension name as plain storage, so the same read is a plain `get_item` with the same values.
#[rstest]
#[case::column(   "point", &["x"],          false, [Some(10), None, Some(30), Some(40)])]
#[case::flattened("outer", &["point", "x"], false, [Some(10), None, None,     Some(40)])]
#[case::chained(  "outer", &["point", "x"], true,  [Some(10), None, None,     Some(40)])]
fn test_get_field_reads_extension_storage(
    #[case] column: &str,
    #[case] path: &[&str],
    #[case] chained: bool,
    #[case] expected: [Option<i32>; 4],
    #[values(false, true)] registered: bool,
) -> anyhow::Result<()> {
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
    Ok(())
}

/// Declines every array, so each export falls through to the Vortex-ID storage export.
///
/// The converter cannot know that before the export runs, so it treats the plugin as opaque.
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

#[rstest]
#[case::column("point", &["x"])]
#[case::nested("outer", &["point", "x"])]
fn test_get_field_on_plugin_export_stays_in_datafusion(
    #[case] column: &str,
    #[case] path: &[&str],
) -> anyhow::Result<()> {
    let session = VortexSession::default();
    session.dtypes().register(AnyStorage);
    let batch = point_batch(&session)?;
    session
        .arrow()
        .register_exporter(Arc::new(DecliningExporter(*ANY_STORAGE_ID)));

    // The plugin leaves the inferred field as it is, so the field alone does not show the plugin.
    let schema = batch.schema();
    let point = DType::Extension(point_dtype(true)?);
    assert_eq!(
        &session.arrow().to_arrow_field("point", &point)?,
        schema.field(0)
    );

    let source = Arc::new(df_expr::Column::new(column, schema.index_of(column)?));
    let expr = get_field_expr(source, path, &schema)?;
    let converter = DefaultExpressionConverter::new(session);
    assert!(converter.try_convert(&expr, &schema)?.is_none());
    Ok(())
}

#[rstest]
#[case::is_null(false)]
#[case::equality(true)]
fn test_fixed_size_binary_extension_storage_predicates(
    #[case] equality: bool,
) -> anyhow::Result<()> {
    let session = VortexSession::default();
    session.dtypes().register(AnyStorage);
    let bytes = DType::FixedSizeBinary(3, Nullability::Nullable);
    let storage = DType::struct_(
        [("a", bytes.clone()), ("b", bytes)],
        Nullability::NonNullable,
    );
    let holder = DType::Extension(AnyStorage::dtype(storage)?);
    let holder_field = session.arrow().to_arrow_field("holder", &holder)?;
    let DataType::Struct(fields) = holder_field.data_type() else {
        anyhow::bail!("Expected struct storage, got {}", holder_field.data_type());
    };
    let left_array = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        [Some(b"abc"), None, Some(b"def")].into_iter(),
        3,
    )?;
    let right_array = FixedSizeBinaryArray::try_from_iter([b"abc", b"abc", b"abc"].into_iter())?;
    let array = StructArray::try_new(
        fields.clone(),
        vec![Arc::new(left_array), Arc::new(right_array)],
        None,
    )?;
    let schema = Arc::new(Schema::new(vec![holder_field]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)])?;

    let source: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("holder", 0));
    let left = get_field_expr(Arc::clone(&source), &["a"], &schema)?;
    let predicate: Arc<dyn PhysicalExpr> = if equality {
        let right = get_field_expr(source, &["b"], &schema)?;
        Arc::new(df_expr::BinaryExpr::new(left, DFOperator::Eq, right))
    } else {
        Arc::new(df_expr::IsNullExpr::new(left))
    };
    let converter = DefaultExpressionConverter::new(session.clone());
    let converted = converter
        .try_convert(&predicate, &schema)?
        .ok_or_else(|| anyhow::anyhow!("Expected native conversion for {predicate}"))?;

    let expected = predicate.evaluate(&batch)?.into_array(batch.num_rows())?;
    let expected = session
        .arrow()
        .from_arrow_array(expected, predicate.return_field(&schema)?.as_ref())?;
    let input = session.arrow().from_arrow_record_batch(batch, &schema)?;

    assert_arrays_eq!(
        input.apply(&converted)?,
        expected,
        &mut session.create_execution_ctx()
    );

    Ok(())
}

static RAW_CHILD_EXPORTER_ID: CachedId = CachedId::new("test.raw_child_exporter");

#[rstest]
#[case::extension_child(true)]
#[case::plain_child(false)]
fn test_get_field_leaves_plugin_exported_child_in_datafusion(
    #[case] extension_child: bool,
) -> anyhow::Result<()> {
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
    assert!(
        session
            .arrow()
            .exports_extension_storage(holder.as_extension(), &holder_field)
    );
    let schema = Schema::new(vec![holder_field]);

    let source = Arc::new(df_expr::Column::new("holder", 0));
    let expr = get_field_expr(source, &["child"], &schema)?;
    let converter = DefaultExpressionConverter::new(session);
    assert!(converter.try_convert(&expr, &schema)?.is_none());
    Ok(())
}

#[rstest]
fn test_nested_functions_reject_unknown_children(
    #[values(false, true)] list: bool,
) -> DFResult<()> {
    let input_type = if list {
        DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
    } else {
        DataType::Struct(vec![Field::new("leaf", DataType::Int32, true)].into())
    };
    let field = Arc::new(Field::new("a", input_type, true));
    let schema = Schema::new(vec![Arc::clone(&field)]);
    let unknown: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "coalesce",
        Arc::new(ScalarUDF::from(CoalesceFunc::new())),
        vec![Arc::new(df_expr::Column::new("a", 0))],
        field,
        Arc::new(ConfigOptions::new()),
    ));
    let expr = if list {
        array_length_expr(vec![unknown], &schema)
    } else {
        Arc::new(ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(GetFieldFunc::new())),
            vec![
                unknown,
                Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
                    "leaf".into(),
                )))),
            ],
            &schema,
            Arc::new(ConfigOptions::new()),
        )?) as Arc<dyn PhysicalExpr>
    };
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
#[case::no_args(vec![])]
#[case::no_path(vec![Arc::new(df_expr::Column::new("a", 0)) as Arc<dyn PhysicalExpr>])]
#[case::null_path(vec![
    Arc::new(df_expr::Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
    Arc::new(df_expr::Literal::new(ScalarValue::Utf8(None))),
])]
#[case::column_path(vec![
    Arc::new(df_expr::Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
    Arc::new(df_expr::Column::new("a", 0)),
])]
#[case::missing_field(vec![
    Arc::new(df_expr::Column::new("a", 0)) as Arc<dyn PhysicalExpr>,
    Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some("missing".into())))),
])]
fn test_malformed_get_field_returns_error(
    #[case] args: Vec<Arc<dyn PhysicalExpr>>,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "a",
        DataType::Struct(vec![Field::new("leaf", DataType::Int32, true)].into()),
        true,
    )]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "get_field",
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        args,
        Arc::new(Field::new("", DataType::Int32, true)),
        Arc::new(ConfigOptions::new()),
    ));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &schema)
            .is_err()
    );
    Ok(())
}

#[rstest]
#[case::distinct_fields("b", Some(get_item("b", root())))]
#[case::duplicate_fields("a", None)]
fn test_column_conversion_uses_schema_index(
    #[case] indexed_field: &str,
    #[case] expected: Option<Expression>,
) -> DFResult<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new(indexed_field, DataType::Int32, true),
    ]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 1));
    let session = VortexSession::default();
    assert_eq!(
        convert_with_subset(&expr, &Ctx::new(&schema, &session), None)?,
        expected
    );
    assert_eq!(
        DefaultExpressionConverter::new(session).try_convert(&expr, &schema)?,
        expected
    );
    Ok(())
}

#[test]
fn test_column_bounds_validation_skips_dynamic_filters() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 1));
    let session = VortexSession::default();
    assert!(convert_with_subset(&expr, &Ctx::new(&schema, &session), None).is_err());
    assert!(
        DefaultExpressionConverter::new(session)
            .try_convert(&expr, &schema)
            .is_err()
    );
    let expr = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![expr],
        Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(true)))),
    )) as Arc<dyn PhysicalExpr>;

    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[rstest]
fn test_native_nested_list_length(
    #[values(false, true)] nullable_parent: bool,
) -> anyhow::Result<()> {
    let mut lists =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::Int32Builder::new());
    lists.values().append_value(1);
    lists.append(true);
    lists.append(true);
    lists.append(false);
    let lists = Arc::new(lists.finish());
    let field = Arc::new(Field::new("items", lists.data_type().clone(), true));
    let payload = Arc::new(StructArray::new(
        vec![field].into(),
        vec![lists],
        nullable_parent.then(|| NullBuffer::from(vec![true, false, true])),
    ));
    let schema = Arc::new(Schema::new(vec![Field::new(
        "payload",
        payload.data_type().clone(),
        nullable_parent,
    )]));
    let batch = RecordBatch::try_new(schema, vec![payload])?;
    let get_field: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        vec![
            Arc::new(df_expr::Column::new("payload", 0)),
            Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some(
                "items".into(),
            )))),
        ],
        &batch.schema(),
        Arc::new(ConfigOptions::new()),
    )?);
    let length = array_length_expr(vec![get_field], &batch.schema());
    if nullable_parent {
        let converted = convert(length, &batch.schema())?;
        let session = VortexSession::default();
        let input = session
            .arrow()
            .from_arrow_record_batch(batch.clone(), &batch.schema())?;
        assert_arrays_eq!(
            input.apply(&converted)?,
            PrimitiveArray::from_option_iter([Some(1u64), None, None]),
            &mut session.create_execution_ctx()
        );
        Ok(())
    } else {
        assert_native_matches(length, batch)
    }
}

#[rstest]
fn test_native_array_sum(
    #[values(DataType::Int64, DataType::Float64)] element: DataType,
) -> anyhow::Result<()> {
    let lists = ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(1), None, Some(2)]),
        Some(vec![]),
        Some(vec![None, None]),
        None,
        Some(vec![Some(0), Some(3)]),
        Some(vec![Some(i64::MAX), Some(i64::MAX)]),
        Some(vec![Some(1 << 53), Some(1), Some(1)]),
    ]);
    let data_type = DataType::new_list(element, true);
    let batch = RecordBatch::try_from_iter([("xs", cast(&lists, &data_type)?)])?;
    let expr = array_sum_expr(Arc::new(df_expr::Column::new("xs", 0)), &batch.schema())?;
    assert_native_matches(expr, batch)
}

#[test]
fn test_native_array_sum_nan() -> anyhow::Result<()> {
    let lists = ListArray::from_iter_primitive::<Float64Type, _, _>([Some(vec![
        Some(1.0),
        Some(f64::NAN),
    ])]);
    let batch = RecordBatch::try_from_iter([("xs", Arc::new(lists) as arrow_array::ArrayRef)])?;
    let schema = batch.schema();
    let converted = convert(
        array_sum_expr(Arc::new(df_expr::Column::new("xs", 0)), &schema)?,
        &schema,
    )?;
    let session = VortexSession::default();
    let sum = session
        .arrow()
        .from_arrow_record_batch(batch, &schema)?
        .apply(&converted)?
        .execute_scalar(0, &mut session.create_execution_ctx())?;
    assert!(
        sum.as_primitive()
            .typed_value::<f64>()
            .is_some_and(f64::is_nan)
    );
    Ok(())
}

/// `[[1, null, 2], [], [null, null], null, [0, 3]]` as the `xs` column.
fn int_lists() -> anyhow::Result<RecordBatch> {
    let lists = ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(1), None, Some(2)]),
        Some(vec![]),
        Some(vec![None, None]),
        None,
        Some(vec![Some(0), Some(3)]),
    ]);
    Ok(RecordBatch::try_from_iter([(
        "xs",
        Arc::new(lists) as arrow_array::ArrayRef,
    )])?)
}

fn is_not_null_body(x: Arc<dyn PhysicalExpr>) -> DFResult<Arc<dyn PhysicalExpr>> {
    Ok(Arc::new(df_expr::IsNotNullExpr::new(x)))
}

fn eq_zero_body(x: Arc<dyn PhysicalExpr>) -> DFResult<Arc<dyn PhysicalExpr>> {
    Ok(Arc::new(df_expr::BinaryExpr::new(
        x,
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(0)))),
    )))
}

fn plus_one_body(x: Arc<dyn PhysicalExpr>) -> DFResult<Arc<dyn PhysicalExpr>> {
    Ok(Arc::new(
        df_expr::BinaryExpr::new(
            x,
            DFOperator::Plus,
            Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(1)))),
        )
        .with_fail_on_overflow(true),
    ))
}

/// Builds a lambda body from its parameter.
type LambdaBody = fn(Arc<dyn PhysicalExpr>) -> DFResult<Arc<dyn PhysicalExpr>>;

#[rstest]
#[case::is_not_null(is_not_null_body)]
#[case::eq(eq_zero_body)]
#[case::plus(plus_one_body)]
fn test_native_array_transform(
    #[case] body: LambdaBody,
    #[values(false, true)] summed: bool,
) -> anyhow::Result<()> {
    let batch = int_lists()?;
    let schema = batch.schema();
    let xs = Arc::new(df_expr::Column::new("xs", 0));
    let mut expr = array_transform_expr(xs, "x", 1, body, &schema)?;
    if summed {
        expr = array_sum_expr(expr, &schema)?;
    }
    assert_native_matches(expr, batch)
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
    let batch = RecordBatch::try_from_iter([("xs", Arc::new(lists) as arrow_array::ArrayRef)])?;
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
    assert_native_matches(expr, batch)
}

/// `array_transform(xss, (x) -> array_transform(x, (y) -> y IS NOT NULL))`, and the same with the
/// inner parameter also named `x`, shadowing the outer one.
#[rstest]
#[case::distinct("y")]
#[case::shadowed("x")]
fn test_native_nested_array_transform(#[case] inner_param: &str) -> anyhow::Result<()> {
    let inner = ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(1), None]),
        Some(vec![]),
        None,
        Some(vec![Some(2)]),
    ]);
    let lists = ListArray::try_new(
        Arc::new(Field::new("item", inner.data_type().clone(), true)),
        OffsetBuffer::from_lengths([2, 0, 2]),
        Arc::new(inner),
        Some(NullBuffer::from(vec![true, true, false])),
    )?;
    let batch = RecordBatch::try_from_iter([("xss", Arc::new(lists) as arrow_array::ArrayRef)])?;
    let schema = batch.schema();
    let expr = array_transform_expr(
        Arc::new(df_expr::Column::new("xss", 0)),
        "x",
        1,
        |x| array_transform_expr(x, inner_param, 2, is_not_null_body, &schema),
        &schema,
    )?;
    assert_native_matches(expr, batch)
}

/// A body may read only its own parameter: a column, even one named like the parameter, or an
/// enclosing lambda's parameter keeps `array_transform` in DataFusion.
#[rstest]
#[case::column(false)]
#[case::outer_parameter(true)]
fn test_array_transform_reading_outside_falls_back(#[case] nested: bool) -> DFResult<()> {
    let element = Field::new("item", DataType::Int64, true);
    let schema = Schema::new(vec![
        Field::new(
            "xss",
            DataType::new_list(DataType::new_list(DataType::Int64, true), true),
            true,
        ),
        Field::new("xs", DataType::List(Arc::new(element)), true),
        Field::new("x", DataType::Int64, true),
    ]);
    let plus_column = |x: Arc<dyn PhysicalExpr>| -> DFResult<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(df_expr::BinaryExpr::new(
            x,
            DFOperator::Plus,
            Arc::new(df_expr::Column::new("x", 2)),
        )))
    };
    let expr = if nested {
        array_transform_expr(
            Arc::new(df_expr::Column::new("xss", 0)),
            "x",
            3,
            |x| array_transform_expr(Arc::clone(&x), "y", 4, |_| Ok(x), &schema),
            &schema,
        )?
    } else {
        array_transform_expr(
            Arc::new(df_expr::Column::new("xs", 1)),
            "x",
            3,
            plus_column,
            &schema,
        )?
    };
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[test]
fn test_native_case_null_conditions() -> anyhow::Result<()> {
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

#[rstest]
fn test_native_not(#[values(false, true)] nested: bool) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Boolean, vec![Some(true), Some(false), None]))?;
    let mut expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    if nested {
        expr = Arc::new(df_expr::NotExpr::new(expr));
    }
    assert_native_matches(Arc::new(df_expr::NotExpr::new(expr)), batch)
}

#[test]
fn test_not_unsupported_child_falls_back() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let modulo: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Modulo,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2)))),
    ));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::new(
        df_expr::IsNullExpr::new(modulo),
    )));
    assert!(!converts(&expr, &schema)?);
    Ok(())
}

#[test]
fn test_not_non_boolean_operand_returns_error() {
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::new(
        df_expr::Literal::new(ScalarValue::Int32(Some(1))),
    )));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &Schema::empty())
            .is_err()
    );
}

#[test]
fn test_simple_case_falls_back() -> DFResult<()> {
    let value =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))) as Arc<dyn PhysicalExpr>;
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        Some(Arc::clone(&value)),
        vec![(Arc::clone(&value), value)],
        None,
    )?);
    assert!(!converts(&expr, &Schema::empty())?);
    Ok(())
}

#[test]
fn test_case_non_boolean_condition_returns_error() -> DFResult<()> {
    let value =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))) as Arc<dyn PhysicalExpr>;
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(Arc::clone(&value), value)],
        None,
    )?);
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &Schema::empty())
            .is_err()
    );
    Ok(())
}

#[test]
fn test_malformed_literal_returns_error() {
    let value = ScalarValue::Decimal128(Some(1), 0, 0);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(value));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &Schema::empty())
            .is_err()
    );
}

#[rstest]
fn test_literal_invalid_row_count(#[values(0, 2)] len: usize) {
    let array = StructArray::new_empty_fields(len, None);
    let expr: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Struct(Arc::new(array))));
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &Schema::empty())
            .is_err()
    );
}

#[rstest]
#[case::and(DFOperator::And, DFOperator::NotEq)]
#[case::or(DFOperator::Or, DFOperator::Eq)]
fn test_fallible_boolean_rhs_is_residual(
    #[case] operator: DFOperator,
    #[case] comparison: DFOperator,
) -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![0, 0, 0, 0, 2]))?;
    let a: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let zero: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(0))));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::BinaryExpr::new(
            Arc::clone(&a),
            comparison,
            Arc::clone(&zero),
        )),
        operator,
        Arc::new(df_expr::BinaryExpr::new(
            Arc::new(df_expr::BinaryExpr::new(
                Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(12)))),
                DFOperator::Divide,
                a,
            )),
            DFOperator::Gt,
            zero,
        )),
    ));
    // DataFusion selects the one row that needs RHS evaluation at this selectivity.
    expr.evaluate(&batch)?;
    assert!(!converts(&expr, &batch.schema())?);
    Ok(())
}

fn timestamp_ms(zone: Option<&str>) -> DataType {
    DataType::Timestamp(ArrowTimeUnit::Millisecond, zone.map(Into::into))
}

fn ts_to_ms() -> Expression {
    change_time_unit(
        get_item("ts", root()),
        TimeUnit::Milliseconds,
        TemporalRounding::TowardZero,
    )
}

#[rstest]
#[case::raw_count(DataType::Int64, Some(ext_storage(get_item("ts", root()))))]
#[case::coarser_unit(timestamp_ms(Some("UTC")), Some(ts_to_ms()))]
#[case::coarser_unit_other_zone(timestamp_ms(Some("+01:00")), None)]
#[case::coarser_unit_no_zone(timestamp_ms(None), None)]
#[case::finer_unit(DataType::Timestamp(ArrowTimeUnit::Nanosecond, Some("UTC".into())), None)]
#[case::same_type(
    DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
    Some(get_item("ts", root())),
)]
#[case::other_integer(DataType::Int32, None)]
fn test_timestamp_cast_pushdown(
    #[case] target: DataType,
    #[case] expected: Option<Expression>,
) -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
        true,
    )]);
    // SQL plans a `CAST` as `CastExpr::new`, which keeps the nullability of the column.
    let cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new(
        Arc::new(df_expr::Column::new("ts", 0)),
        target,
        None,
    ));

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&cast, &schema)?,
        expected
    );
    Ok(())
}

/// DataFusion's schema adapter casts a file column to the table's field, which can be nullable
/// over a non-nullable file column. The conversion keeps the nullability of the column.
#[test]
fn test_timestamp_cast_from_schema_adapter() -> DFResult<()> {
    let schema = Schema::new(vec![Field::new(
        "ts",
        DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
        false,
    )]);
    let cast: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CastExpr::new_with_target_field(
        Arc::new(df_expr::Column::new("ts", 0)),
        Arc::new(Field::new("ts", timestamp_ms(Some("UTC")), true)),
        None,
    ));

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&cast, &schema)?,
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
        Arc::new(
            DFBinaryExpr::new(
                column,
                DFOperator::Plus,
                Arc::new(DFLiteral::new(ScalarValue::Int32(Some(1)))),
            )
            .with_fail_on_overflow(true),
        ),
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
fn test_projection_evaluates_duplicate_expressions_once() -> anyhow::Result<()> {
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
    Ok(())
}

#[test]
fn test_projection_keeps_distinct_arrow_types_separate() -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
    let column = Arc::new(df_expr::Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
    let view = Arc::new(df_expr::CastExpr::new(
        Arc::clone(&column),
        DataType::Utf8View,
        None,
    )) as Arc<dyn PhysicalExpr>;
    let projection = ProjectionExprs::from(vec![
        ProjectionExpr::new(column, "plain"),
        ProjectionExpr::new(view, "view"),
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
                ("plain", get_item("s", root())),
                ("view", get_item("s", root())),
            ],
            Nullability::NonNullable,
        ),
    );
    assert_eq!(processed.scan_reference_schema, output_schema);
    assert_eq!(
        processed.leftover_projection,
        ProjectionExprs::from(vec![
            ProjectionExpr::new(Arc::new(df_expr::Column::new("plain", 0)), "plain"),
            ProjectionExpr::new(Arc::new(df_expr::Column::new("view", 1)), "view"),
        ]),
    );
    Ok(())
}

/// A stand-in for `try_variant_get` / `variant_get` of datafusion-variant, which returns the
/// type its third argument names, or the target of the cast it was rewritten from. Only its name
/// and return type matter to the conversion.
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

/// A schema with one Variant column, `data`, and `fn_name(data, path, type)` over it, which
/// returns `return_type`.
fn variant_get_expr_named(
    fn_name: &'static str,
    path: &str,
    return_type: DataType,
) -> anyhow::Result<(Schema, Arc<dyn PhysicalExpr>)> {
    variant_get_call(fn_name, path, Some("VARCHAR"), return_type)
}

/// A schema with one Variant column, `data`, and `fn_name(data, path[, type_hint])` over it,
/// which returns `return_type`.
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

/// A schema with one Variant column, `data`, and `try_variant_get(data, path, 'VARCHAR')` over it.
fn variant_get_expr(path: &str) -> anyhow::Result<(Schema, Arc<dyn PhysicalExpr>)> {
    variant_get_expr_named("try_variant_get", path, DataType::Utf8View)
}

#[test]
fn test_variant_get_converts_to_native_extraction() -> anyhow::Result<()> {
    let (schema, expr) = variant_get_expr("$.commit.collection")?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        Some(variant_get(
            get_item("data", root()),
            VariantPath::new([
                VariantPathElement::field("commit"),
                VariantPathElement::field("collection"),
            ]),
            Some(DType::Utf8(Nullability::Nullable)),
        )),
    );
    Ok(())
}

#[rstest]
#[case::bare_path("commit.collection")]
#[case::list_index("$.posts[0]")]
#[case::quoted_field("$['a.b']")]
#[case::empty_field("$.commit..collection")]
#[case::root("$")]
#[case::root_dot("$.")]
#[case::empty("")]
fn test_variant_get_keeps_other_paths_in_datafusion(#[case] path: &str) -> anyhow::Result<()> {
    let (schema, expr) = variant_get_expr(path)?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        None,
    );
    Ok(())
}

#[test]
fn test_strict_variant_get_stays_in_datafusion() -> anyhow::Result<()> {
    let (schema, expr) =
        variant_get_expr_named("variant_get", "$.commit.collection", DataType::Utf8View)?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        None,
    );
    Ok(())
}

/// Vortex converts Booleans, numbers, decimals and strings as Arrow does, so these targets convert.
#[rstest]
#[case::boolean(DataType::Boolean, DType::Bool(Nullability::Nullable))]
#[case::integer(DataType::Int64, DType::Primitive(PType::I64, Nullability::Nullable))]
#[case::float(DataType::Float64, DType::Primitive(PType::F64, Nullability::Nullable))]
#[case::decimal(
    DataType::Decimal128(12, 2),
    DType::Decimal(DecimalDType::new(12, 2), Nullability::Nullable)
)]
#[case::string(DataType::Utf8, DType::Utf8(Nullability::Nullable))]
fn test_variant_get_converts_targets_that_convert_as_arrow(
    #[case] return_type: DataType,
    #[case] expected: DType,
) -> anyhow::Result<()> {
    let (schema, expr) = variant_get_expr_named("try_variant_get", "$.a", return_type)?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        Some(variant_get(
            get_item("data", root()),
            VariantPath::field("a"),
            Some(expected),
        )),
    );
    Ok(())
}

/// Nested targets stay in DataFusion.
#[rstest]
#[case::list(DataType::List(Arc::new(Field::new("item", DataType::Int64, true))))]
#[case::struct_(DataType::Struct(vec![Field::new("b", DataType::Int64, true)].into()))]
fn test_variant_get_keeps_nested_targets_in_datafusion(
    #[case] return_type: DataType,
) -> anyhow::Result<()> {
    let (schema, expr) = variant_get_expr_named("try_variant_get", "$.a", return_type)?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        None,
    );
    Ok(())
}

/// datafusion-variant rewrites `TRY_CAST(v:a AS BIGINT)` to `try_variant_get(v, '$.a')` that
/// returns the cast target, so the form without a type hint converts as the typed form does.
#[test]
fn test_variant_get_converts_the_rewritten_cast() -> anyhow::Result<()> {
    let (schema, expr) = variant_get_call("try_variant_get", "$.a", None, DataType::Int64)?;

    assert_eq!(
        DefaultExpressionConverter::default().try_convert(&expr, &schema)?,
        Some(variant_get(
            get_item("data", root()),
            VariantPath::field("a"),
            Some(DType::Primitive(PType::I64, Nullability::Nullable)),
        )),
    );
    Ok(())
}

fn coalesce_rule() -> impl ConversionRule {
    scalar_udf::<CoalesceFunc>(|call, _ctx| {
        Ok(match call.args() {
            [input] => Some(ConversionStep::identity(input)),
            _ => None,
        })
    })
}

fn convert_with_custom_coalesce(
    expr: &Arc<dyn PhysicalExpr>,
    ctx: &Ctx<'_>,
    type_hint: Option<&Field>,
    visited: &mut Vec<String>,
) -> DFResult<Option<Expression>> {
    visited.push(expr.to_string());
    if let Some(converted) =
        default_convert_recursive(expr, ctx, type_hint, |expr, ctx, type_hint| {
            convert_with_custom_coalesce(expr, ctx, type_hint, visited)
        })?
    {
        return Ok(Some(converted));
    }
    if let Some(scalar_fn) = expr.downcast_ref::<ScalarFunctionExpr>()
        && ScalarFunctionExpr::try_downcast_func::<CoalesceFunc>(scalar_fn).is_some()
        && let [input] = scalar_fn.args()
    {
        // A one-argument coalesce is the identity, including for null inputs.
        return convert_with_custom_coalesce(input, ctx, None, visited);
    }
    Ok(None)
}

#[test]
fn test_one_step_custom_child_under_native_parents() -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(1), None, Some(3)]))?;
    let schema = batch.schema();
    let column: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let custom: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(CoalesceFunc::new())),
        vec![Arc::clone(&column)],
        &schema,
        Arc::new(ConfigOptions::new()),
    )?);
    let one: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1))));
    let comparison: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&custom),
        DFOperator::Eq,
        Arc::clone(&one),
    ));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(comparison));
    let session = VortexSession::default();
    let converter = DefaultExpressionConverter::new(session.clone());
    assert!(converter.try_convert(&expr, &schema)?.is_none());
    assert!(
        default_convert_recursive(&custom, &Ctx::new(&schema, &session), None, |_, _, _| {
            Err(exec_datafusion_err!("Unsupported nodes must not recurse"))
        })?
        .is_none()
    );
    let mut visited = Vec::new();
    let converted =
        convert_with_custom_coalesce(&expr, &Ctx::new(&schema, &session), None, &mut visited)?
            .ok_or_else(|| exec_datafusion_err!("Expected custom conversion"))?;
    assert_eq!(
        visited,
        vec![
            expr.to_string(),
            expr.children()[0].to_string(),
            custom.to_string(),
            column.to_string(),
            one.to_string(),
        ]
    );
    assert_eq!(
        DefaultExpressionConverter::new(session.clone())
            .with_rule(coalesce_rule())
            .try_convert(&expr, &schema)?,
        Some(converted.clone()),
    );
    assert_eq!(
        converted,
        not(Compare.new_expr(
            CompareOperator::Eq.into(),
            [get_item("a", root()), lit(1i32)]
        ))
    );
    let input = session.arrow().from_arrow_record_batch(batch, &schema)?;
    assert_arrays_eq!(
        input.apply(&converted)?,
        BoolArray::from_iter([Some(false), None, Some(true)]),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[rstest]
fn test_registered_rule_follows_builtin(
    #[values(true, false)] supported_child: bool,
) -> DFResult<()> {
    let schema = Schema::empty();
    let options = Arc::new(ConfigOptions::new());
    let literal: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Utf8(Some("ABC".into()))));
    let child = if supported_child {
        literal
    } else {
        Arc::new(ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(CoalesceFunc::new())),
            vec![literal],
            &schema,
            Arc::clone(&options),
        )?)
    };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(LowerFunc::new())),
        vec![child],
        &schema,
        options,
    )?);
    let default = DefaultExpressionConverter::default();
    let built_in = default.try_convert(&expr, &schema)?;
    assert_eq!(built_in.is_some(), supported_child);
    let converter = default.with_rule(scalar_udf::<LowerFunc>(|_, _| {
        Ok(Some(ConversionStep::new(Vec::new(), |_, _| {
            Ok(Some(lit("abc")))
        })))
    }));

    let expected = built_in.unwrap_or_else(|| lit("abc"));
    assert_eq!(converter.try_convert(&expr, &schema)?, Some(expected));
    Ok(())
}

#[rstest]
fn test_one_step_selects_function_inputs(
    #[values(false, true)] length: bool,
) -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new(
        "a",
        if length {
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)))
        } else {
            DataType::Struct(vec![Field::new("leaf", DataType::Int32, true)].into())
        },
        true,
    )]);
    let source: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let expr = if length {
        array_length_expr(
            vec![
                Arc::clone(&source),
                Arc::new(df_expr::Literal::new(ScalarValue::Int64(Some(1)))),
            ],
            &schema,
        )
    } else {
        get_field_expr(Arc::clone(&source), &["leaf"], &schema)?
    };
    let session = VortexSession::default();
    let converter = DefaultExpressionConverter::new(session.clone());
    let mut selected = Vec::new();
    let parent_hint = Field::new("parent", DataType::Int32, false);
    let converted = default_convert_recursive(
        &expr,
        &Ctx::new(&schema, &session),
        Some(&parent_hint),
        |child, child_ctx, type_hint| {
            assert!(child_ctx.scope.is_none());
            assert!(type_hint.is_none());
            selected.push(child);
            Ok(Some(get_item("a", root())))
        },
    )?;
    assert_eq!(selected.len(), 1);
    assert!(Arc::ptr_eq(selected[0], &source));
    assert_eq!(converted, converter.try_convert(&expr, &schema)?);
    Ok(())
}

#[test]
fn test_one_step_imports_in_list_literals_before_traversal() -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        int_literals([Some(7), None, Some(1), Some(7), None, Some(1)]),
        false,
        &schema,
    )?);
    let session = VortexSession::default();
    let converter = DefaultExpressionConverter::new(session.clone());
    let mut selected = Vec::new();
    let converted = default_convert_recursive(
        &expr,
        &Ctx::new(&schema, &session),
        None,
        |child, child_ctx, type_hint| {
            assert!(child_ctx.scope.is_none());
            assert!(type_hint.is_none());
            selected.push(child);
            Ok(Some(convert(Arc::clone(child), &schema)?))
        },
    )?;
    assert_eq!(selected.len(), 1);
    let original_children = expr.children();
    for (selected, original) in selected.iter().zip(original_children) {
        assert!(Arc::ptr_eq(selected, original));
    }
    assert_eq!(converted, converter.try_convert(&expr, &schema)?);
    Ok(())
}

fn convert_hinted_float<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    _ctx: &Ctx<'_>,
    type_hint: Option<&Field>,
) -> DFResult<Option<ConversionStep<'a>>> {
    if !type_hint
        .is_some_and(|field| field.extension_type_name() == Some(REJECT_VALUE_EXTENSION_NAME))
    {
        return Ok(None);
    }
    let Some(ScalarValue::Float64(value)) = expr
        .downcast_ref::<df_expr::Literal>()
        .map(|literal| literal.value())
    else {
        return Ok(None);
    };
    let value = *value;
    Ok(Some(ConversionStep::new(Vec::new(), move |_, _| {
        Ok(Some(lit(value)))
    })))
}

#[rstest]
#[case::positive(vec![0.0], true)]
#[case::negative(vec![-0.0], true)]
#[case::both(vec![-0.0, 0.0], true)]
#[case::inherits_metadata(vec![0.0], false)]
fn test_one_step_in_list_custom_literals_preserve_signed_zero(
    #[case] zeros: Vec<f64>,
    #[case] literal_has_metadata: bool,
    #[values(false, true)] negated: bool,
) -> anyhow::Result<()> {
    let session = VortexSession::default();
    session
        .arrow()
        .register_importer(Arc::new(ValueRejectingImporter));
    let field = Field::new("a", DataType::Float64, false).with_metadata(Metadata::from_iter([(
        EXTENSION_TYPE_NAME_KEY.to_string(),
        REJECT_VALUE_EXTENSION_NAME.to_string(),
    )]));
    let schema = Schema::new(vec![field.clone()]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::InListExpr::try_new(
        Arc::new(df_expr::Column::new("a", 0)),
        zeros
            .iter()
            .map(|zero| {
                Arc::new(df_expr::Literal::new_with_metadata(
                    ScalarValue::Float64(Some(*zero)),
                    literal_has_metadata.then(|| FieldMetadata::new_from_field(&field)),
                )) as _
            })
            .collect(),
        negated,
        &schema,
    )?);
    assert!(
        DefaultExpressionConverter::new(session.clone())
            .try_convert(&expr, &schema)?
            .is_none()
    );

    let mut visited = 0;
    let ctx = Ctx::new(&schema, &session);
    let converted = default_convert_recursive(&expr, &ctx, None, |child, _ctx, type_hint| {
        visited += 1;
        if let Some(literal) = child.downcast_ref::<df_expr::Literal>() {
            assert_eq!(type_hint, Some(&field));
            let ScalarValue::Float64(value) = literal.value() else {
                panic!("Expected a float literal");
            };
            Ok(Some(lit(*value)))
        } else {
            assert!(type_hint.is_none());
            Ok(Some(get_item("a", root())))
        }
    })?
    .ok_or_else(|| exec_datafusion_err!("Expected custom IN-list conversion"))?;
    assert_eq!(visited, zeros.len() + 1);
    let registered =
        DefaultExpressionConverter::new(session.clone()).with_rule(convert_hinted_float);
    assert_eq!(
        registered.try_convert(&expr, &schema)?,
        Some(converted.clone())
    );

    let input = VortexStructArray::from_fields(&[(
        "a",
        PrimitiveArray::from_iter([-0.0f64, 0.0, 1.0]).into_array(),
    )])?
    .into_array();
    assert_arrays_eq!(
        input.apply(&converted)?,
        BoolArray::from_iter([!negated, !negated, negated]),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[rstest]
#[case::and(DFOperator::And)]
#[case::or(DFOperator::Or)]
fn test_one_step_constructor_declines_fallible_children(
    #[case] operator: DFOperator,
) -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Boolean, false)]);
    let column: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::clone(&column),
        operator,
        column,
    ));
    let session = VortexSession::default();
    let fallible = is_null(Numeric.new_expr(NumericOperator::Div, [lit(1i32), lit(0i32)]));
    let mut children = [get_item("a", root()), fallible].into_iter();
    assert!(
        default_convert_recursive(&expr, &Ctx::new(&schema, &session), None, |_, _, _| Ok(
            children.next()
        ))?
        .is_none()
    );
    Ok(())
}

#[rstest]
fn test_fixed_arity_converter_rejects_wrong_arity(
    #[values(0, 2)] arity: usize,
) -> anyhow::Result<()> {
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::new(
        df_expr::Literal::new(ScalarValue::Boolean(Some(true))),
    )));
    let session = VortexSession::default();
    let schema = Schema::empty();
    let ctx = Ctx::new(&schema, &session);
    let step = ConvertNot::recognize(&expr, &ctx, None)?.expect("Expected NOT converter");
    let error = step.finish(vec![lit(true); arity], &ctx).unwrap_err();
    assert!(error.to_string().contains("Cannot construct expression"));
    Ok(())
}

#[rstest]
fn test_one_step_case_child_order(#[values(false, true)] with_else: bool) -> anyhow::Result<()> {
    let condition: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(false))));
    let value: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1))));
    let otherwise: Arc<dyn PhysicalExpr> =
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(2))));
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(Arc::clone(&condition), Arc::clone(&value))],
        with_else.then(|| Arc::clone(&otherwise)),
    )?);
    let schema = Schema::empty();
    let session = VortexSession::default();
    let mut children = vec![lit(false), lit(1i32)];
    if with_else {
        children.push(lit(2i32));
    }
    let mut children = children.into_iter();
    let mut selected = Vec::new();
    let converted = default_convert_recursive(
        &expr,
        &Ctx::new(&schema, &session),
        None,
        |child, child_ctx, type_hint| {
            assert!(child_ctx.scope.is_none());
            assert!(type_hint.is_none());
            selected.push(child);
            Ok(children.next())
        },
    )?;
    assert_eq!(selected.len(), if with_else { 3 } else { 2 });
    assert!(Arc::ptr_eq(selected[0], &condition));
    assert!(Arc::ptr_eq(selected[1], &value));
    if with_else {
        assert!(Arc::ptr_eq(selected[2], &otherwise));
    }
    assert_eq!(
        converted,
        Some(nested_case_when(
            vec![(lit(false), lit(1i32))],
            with_else.then(|| lit(2i32)),
        )),
    );
    Ok(())
}

#[test]
fn test_one_step_ignores_unreferenced_unsupported_field() -> anyhow::Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new(
            "unreferenced",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        ),
    ]);
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("a", 0)),
        DFOperator::Eq,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))),
    ));
    let session = VortexSession::default();
    let converted =
        convert_with_custom_coalesce(&expr, &Ctx::new(&schema, &session), None, &mut Vec::new())?;
    assert_eq!(
        converted,
        Some(Compare.new_expr(
            CompareOperator::Eq.into(),
            [get_item("a", root()), lit(1i32)]
        ))
    );
    Ok(())
}

#[rstest]
fn test_variable_arity_converter_rejects_wrong_arity(
    #[values(1, 3)] arity: usize,
) -> anyhow::Result<()> {
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::CaseExpr::try_new(
        None,
        vec![(
            Arc::new(df_expr::Literal::new(ScalarValue::Boolean(Some(true)))),
            Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(1)))) as Arc<dyn PhysicalExpr>,
        )],
        None,
    )?);
    let session = VortexSession::default();
    let schema = Schema::empty();
    let ctx = Ctx::new(&schema, &session);
    let step = ConvertCase::recognize(&expr, &ctx, None)?.expect("Expected CASE converter");
    let error = step.finish(vec![lit(true); arity], &ctx).unwrap_err();
    assert!(error.to_string().contains("Expected 2 converted children"));
    Ok(())
}

fn convert_with_subset(
    expr: &Arc<dyn PhysicalExpr>,
    ctx: &Ctx<'_>,
    type_hint: Option<&Field>,
) -> DFResult<Option<Expression>> {
    if let Some(converted) =
        ConvertNot::convert_recursive(expr, ctx, type_hint, convert_with_subset)?
    {
        return Ok(Some(converted));
    }
    if let Some(converted) =
        ConvertIsNull::convert_recursive(expr, ctx, type_hint, convert_with_subset)?
    {
        return Ok(Some(converted));
    }
    ConvertColumn::convert_recursive(expr, ctx, type_hint, convert_with_subset)
}

#[test]
fn test_compose_public_converters_with_borrowed_inputs() -> anyhow::Result<()> {
    let batch = arrow_array::record_batch!(("a", Int32, vec![Some(1), None, Some(3)]))?;
    let schema = batch.schema();
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::NotExpr::new(Arc::new(
        df_expr::IsNullExpr::new(Arc::new(df_expr::Column::new("a", 0))),
    )));
    let session = VortexSession::default();
    let converted = convert_with_subset(&expr, &Ctx::new(&schema, &session), None)?
        .ok_or_else(|| exec_datafusion_err!("Expected subset conversion"))?;
    assert_eq!(converted, not(is_null(get_item("a", root()))));
    let input = session.arrow().from_arrow_record_batch(batch, &schema)?;
    assert_arrays_eq!(
        input.apply(&converted)?,
        BoolArray::from_iter([true, false, true]),
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn test_boxed_converter_borrows_expression_not_context() -> anyhow::Result<()> {
    let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
    let session = VortexSession::default();
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("a", 0));
    let step = default_convert(&expr, &Ctx::new(&schema, &session), None)?
        .expect("Expected column converter");
    assert!(step.children().is_empty());
    let converted = step.finish(Vec::new(), &Ctx::new(&schema, &session))?;
    assert_eq!(converted, Some(get_item("a", root())));
    Ok(())
}

#[test]
fn test_boxed_converter_preserves_conversion_errors() {
    let schema = Schema::empty();
    let session = VortexSession::default();
    let expr: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Literal::new(ScalarValue::Decimal128(
        Some(1),
        0,
        0,
    )));
    assert!(default_convert(&expr, &Ctx::new(&schema, &session), None).is_err());
}

#[rstest]
fn test_array_transform_selects_child_scopes(
    #[values(false, true)] boxed: bool,
) -> anyhow::Result<()> {
    let batch = int_lists()?;
    let schema = batch.schema();
    let session = VortexSession::default();
    let ctx = Ctx::new(&schema, &session);
    let expr = array_transform_expr(
        Arc::new(df_expr::Column::new("xs", 0)),
        "x",
        1,
        plus_one_body,
        &schema,
    )?;
    let converter = DefaultExpressionConverter::new(session.clone());
    let mut visited = Vec::new();
    let mut recur =
        |expr: &Arc<dyn PhysicalExpr>, child_ctx: &Ctx<'_>, type_hint: Option<&Field>| {
            assert!(type_hint.is_none());
            visited.push((Arc::clone(expr), child_ctx.scope.cloned()));
            converter.convert_tree(expr, child_ctx, type_hint)
        };
    let converted = if boxed {
        let step = default_convert(&expr, &ctx, None)?.expect("Expected array transform converter");
        let [list, body] = step.children() else {
            panic!("Expected a list and a lambda body");
        };
        assert!(list.new_scope.is_none());
        assert!(body.new_scope.is_some());
        let children = step
            .children()
            .iter()
            .map(|child| recur(child.expr, &child.context(&ctx), child.type_hint.as_deref()))
            .collect::<DFResult<Option<Vec<_>>>>()?
            .expect("Expected both children to convert");
        step.finish(children, &ctx)?
    } else {
        ConvertArrayTransform::convert_recursive(&expr, &ctx, None, recur)?
    };
    assert_eq!(converted, converter.try_convert(&expr, &schema)?);
    assert_eq!(visited.len(), 2);
    let function = expr.downcast_ref::<HigherOrderFunctionExpr>().unwrap();
    assert!(Arc::ptr_eq(&visited[0].0, &function.args()[0]));
    assert!(visited[0].1.is_none());
    let lambda = function.args()[1]
        .downcast_ref::<df_expr::LambdaExpr>()
        .unwrap();
    assert!(Arc::ptr_eq(&visited[1].0, lambda.body()));
    assert_eq!(
        visited[1].1.as_ref().unwrap().field("x"),
        Some(DType::Primitive(PType::I64, Nullability::Nullable)),
    );
    assert!(ctx.scope.is_none());
    Ok(())
}

#[test]
fn test_array_transform_custom_conversion_in_lambda_body() -> anyhow::Result<()> {
    let batch = int_lists()?;
    let schema = batch.schema();
    let session = VortexSession::default();
    let expr = array_transform_expr(
        Arc::new(df_expr::Column::new("xs", 0)),
        "x",
        1,
        |x| {
            Ok(Arc::new(ScalarFunctionExpr::try_new(
                Arc::new(ScalarUDF::from(CoalesceFunc::new())),
                vec![x],
                &schema,
                Arc::new(ConfigOptions::new()),
            )?))
        },
        &schema,
    )?;
    assert!(
        DefaultExpressionConverter::default()
            .try_convert(&expr, &schema)?
            .is_none()
    );
    let converted = DefaultExpressionConverter::new(session.clone())
        .with_rule(coalesce_rule())
        .try_convert(&expr, &schema)?
        .ok_or_else(|| exec_datafusion_err!("Expected custom lambda conversion"))?;
    let input = session.arrow().from_arrow_record_batch(batch, &schema)?;
    assert_arrays_eq!(
        input.clone().apply(&converted)?,
        input.apply(&get_item("xs", root()))?,
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[test]
fn test_array_transform_rejects_changed_list_element_type() -> anyhow::Result<()> {
    let batch = int_lists()?;
    let schema = batch.schema();
    let session = VortexSession::default();
    let ctx = Ctx::new(&schema, &session);
    let expr = array_transform_expr(
        Arc::new(df_expr::Column::new("xs", 0)),
        "x",
        1,
        plus_one_body,
        &schema,
    )?;
    let step = ConvertArrayTransform::recognize(&expr, &ctx, None)?
        .expect("Expected array transform converter");
    let replacement = Scalar::list(
        Arc::new(DType::Utf8(Nullability::NonNullable)),
        vec![Scalar::from("changed")],
        Nullability::NonNullable,
    );
    assert!(
        step.finish(vec![lit(replacement), get_item("x", root())], &ctx)?
            .is_none()
    );
    Ok(())
}
