// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use anyhow::anyhow;
use datafusion::arrow::array::Array;
use datafusion::arrow::array::DictionaryArray;
use datafusion::arrow::array::FixedSizeBinaryArray;
use datafusion::arrow::array::Int32Array;
use datafusion::arrow::array::Int64Array;
use datafusion::arrow::array::ListArray;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::array::RunArray;
use datafusion::arrow::array::StringArray;
use datafusion::arrow::array::TimestampNanosecondArray;
use datafusion::arrow::array::UInt32Array;
use datafusion::arrow::compute::CastOptions;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::datatypes::Field;
use datafusion::arrow::datatypes::Int32Type;
use datafusion::arrow::datatypes::Schema;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::datatypes::UInt32Type;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::provider::DefaultTableFactory;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use datafusion::prelude::SessionContext;
use datafusion_common::GetExt;
use datafusion_common::Result as DFResult;
use datafusion_common::ScalarValue;
use datafusion_common::arrow::compute::cast;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::config::ConfigOptions;
use datafusion_common::format::DEFAULT_FORMAT_OPTIONS;
use datafusion_common::stats::Precision;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_format::FileFormat;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_expr::Operator;
use datafusion_expr::ScalarUDF;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_adapter::PhysicalExprAdapter;
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::collect;
use datafusion_physical_plan::display::DisplayableExecutionPlan;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::metrics::Count;
use hegel::TestCase;
use hegel::generators as gs;
use insta::assert_snapshot;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path;
use parking_lot::Mutex;
use rstest::rstest;
use vortex::VortexSessionDefault;
use vortex::array::ArrayRef;
use vortex::array::EmptyMetadata;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::ChunkedArray;
use vortex::array::arrays::ExtensionArray;
use vortex::array::arrays::FixedSizeListArray;
use vortex::array::arrays::NullArray;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinArray;
use vortex::array::assert_arrays_eq;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::buffer::buffer;
use vortex::dtype::PType;
use vortex::dtype::extension::ExtDType;
use vortex::editions::CORE_2026_08_3;
use vortex::editions::EditionSessionExt;
use vortex::editions::PREVIEW;
use vortex::expr::Expression;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::VortexWrite;
use vortex::io::object_store::ObjectStoreReadAt;
use vortex::io::object_store::ObjectStoreWrite;
use vortex::io::runtime::Handle;
use vortex::layout::LayoutStrategy;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::layout::layouts::table::TableStrategy;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_json::Json;
use vortex_tensor::fixed_shape_tensor::FixedShapeTensor;
use vortex_tensor::fixed_shape_tensor::FixedShapeTensorMetadata;
use vortex_tensor::vector::ARROW_VECTOR_EXTENSION_NAME;
use vortex_tensor::vector::Vector;

use super::pruning::FilePruner;
use super::pruning::FilePruningCache;
use crate::VortexFormat;
use crate::VortexFormatFactory;
use crate::VortexSource;
use crate::common_tests::TestSessionContext;
use crate::convert::exprs::DefaultExpressionConverter;
use crate::convert::exprs::ExpressionConverter;
use crate::convert::exprs::ProcessedProjection;

#[rstest]
#[case::ordered_bytes(2, [Some(&[0x80, 0][..]), None, Some(&[0xff, 0])], &[0x80, 0])]
#[case::zero_width(0, [Some(&[][..]), None, Some(&[])], &[])]
#[tokio::test]
async fn test_fixed_size_binary_file_pruning(
    #[case] width: i32,
    #[case] values: [Option<&[u8]>; 3],
    #[case] expected_min: &[u8],
    #[values(false, true)] use_pruning_cache: bool,
) -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let session = VortexSession::default();
    session.enable_edition(PREVIEW)?;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "key",
        DataType::FixedSizeBinary(width),
        true,
    )]));
    let array = FixedSizeBinaryArray::try_from_sparse_iter_with_size(values.into_iter(), width)?;
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)])?;

    let path = Path::from("keys.vortex");
    let array = session.arrow().from_arrow_record_batch(batch, &schema)?;
    let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &path).await?;
    session
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let meta = ctx.store.head(&path).await?;
    let stats = VortexFormat::new(session)
        .infer_stats(&ctx.session.state(), &ctx.store, Arc::clone(&schema), &meta)
        .await?;

    let min = ScalarValue::FixedSizeBinary(width, Some(expected_min.to_vec()));
    let column = &stats.column_statistics[0];
    assert_eq!(column.null_count, Precision::Exact(1));
    assert_eq!(
        column.min_value.get_value().map(ScalarValue::data_type),
        Some(DataType::FixedSizeBinary(width))
    );
    assert_eq!(column.min_value, Precision::Exact(min.clone()));

    let file = PartitionedFile::from(meta).with_statistics(Arc::new(stats));

    for (op, should_prune) in [
        (Operator::Lt, true),  // No key is below the minimum.
        (Operator::Eq, false), // At least one key equals the minimum.
    ] {
        let filter = df_expr::binary(
            Arc::new(df_expr::Column::new("key", 0)),
            op,
            Arc::new(df_expr::Literal::new(min.clone())),
            &schema,
        )?;
        let errors = Count::new();
        let mut pruner = FilePruner::try_new(
            filter,
            &schema,
            &file,
            errors.clone(),
            use_pruning_cache.then(Arc::<FilePruningCache>::default),
        )
        .ok_or_else(|| anyhow!("expected a pruner for the inferred file statistics"))?;

        assert_eq!(pruner.should_prune_initial().await?, should_prune, "{op}");
        assert_eq!(errors.value(), 0);
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_public_row_index_filtered_projection(
    #[values(false, true)] scan_v2: bool,
    #[values(false, true)] projection_pushdown: bool,
    #[values(false, true)] residual: bool,
) -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let batch = RecordBatch::try_from_iter(vec![
        (
            "value",
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50, 60])) as Arc<dyn Array>,
        ),
        (
            "ts",
            Arc::new(arrow_array::TimestampMillisecondArray::from(vec![
                Some(1_000),
                Some(1_000),
                Some(2_000),
                Some(1_000),
                None,
                Some(1_000),
            ])) as Arc<dyn Array>,
        ),
    ])?;
    ctx.write_arrow_batch("row-index.vortex", &batch).await?;
    let unit = if residual {
        arrow_schema::TimeUnit::Microsecond
    } else {
        arrow_schema::TimeUnit::Millisecond
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("value", DataType::Int32, false),
        Field::new("ts", DataType::Timestamp(unit, None), true),
        Field::new("missing", DataType::Int32, true),
    ]));
    let source = VortexSource::new(TableSchema::from(schema), VortexSession::default())
        .with_options(crate::VortexTableOptions {
            scan_v2,
            projection_pushdown,
            ..Default::default()
        });
    let native: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("value", 0)),
        Operator::Gt,
        Arc::new(df_expr::Literal::new(ScalarValue::Int32(Some(10)))),
    ));
    // The per-file adapter introduces an unsupported temporal cast only in residual cases.
    let temporal: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
        Arc::new(df_expr::Column::new("ts", 1)),
        Operator::Eq,
        Arc::new(df_expr::Literal::new(if residual {
            ScalarValue::TimestampMicrosecond(Some(1_000_000), None)
        } else {
            ScalarValue::TimestampMillisecond(Some(1_000), None)
        })),
    ));
    let source = source
        .try_pushdown_filters(vec![native, temporal], &ConfigOptions::new())?
        .updated_node
        .expect("filters accepted");
    let projection: ProjectionExprs = vec![
        ProjectionExpr::new(crate::row_index(), "value"),
        ProjectionExpr::new(Arc::new(df_expr::Column::new("value", 0)), "aliased_value"),
        ProjectionExpr::new(Arc::new(df_expr::Column::new("missing", 2)), "missing"),
    ]
    .into();
    let source = source
        .try_pushdown_projection(&projection)?
        .expect("projection accepted");
    let meta = ctx.store.head(&"row-index.vortex".into()).await?;
    let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
        .with_file(PartitionedFile::new("row-index.vortex", meta.size))
        .build();
    let plan = DataSourceExec::from_data_source(config);
    let batches = collect(plan, ctx.session.task_ctx()).await?;
    let result = concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        result.column(0).as_ref(),
        &arrow_array::UInt64Array::from(vec![1, 3, 5])
    );
    assert_eq!(
        result.column(1).as_ref(),
        &Int32Array::from(vec![20, 40, 60])
    );
    assert_eq!(
        result.column(2).as_ref(),
        &Int32Array::from(vec![None, None, None])
    );
    assert!(!result.schema().field(0).is_nullable());
    Ok(())
}

fn make_session(
    object_store: Arc<dyn ObjectStore>,
    repartition_file_scans: bool,
    scan_v2: bool,
) -> SessionContext {
    let factory = Arc::new(
        VortexFormatFactory::new().with_options(crate::VortexTableOptions {
            scan_v2,
            ..Default::default()
        }),
    );

    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_repartition_file_scans(repartition_file_scans)
        .with_repartition_file_min_size(0);
    let mut state = SessionStateBuilder::new()
        .with_config(config)
        .with_default_features()
        .with_table_factory(
            factory.get_ext().to_uppercase(),
            Arc::new(DefaultTableFactory::new()),
        )
        .with_object_store(&url::Url::try_from("file://").unwrap(), object_store);

    if let Some(file_formats) = state.file_formats() {
        file_formats.push(factory as _);
    }

    SessionContext::new_with_state(state.build()).enable_url_table()
}

async fn count_query_partitions(ctx: &SessionContext, sql: &str) -> anyhow::Result<usize> {
    let explain = ctx.sql(&format!("EXPLAIN {sql}")).await?.collect().await?;
    let plan = pretty_format_batches(&explain)?.to_string();
    let marker = "DataSourceExec: file_groups={";
    let start = plan
        .find(marker)
        .ok_or_else(|| anyhow!("EXPLAIN plan did not contain a DataSourceExec"))?
        + marker.len();
    let partitions = plan[start..]
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect::<String>();

    Ok(partitions.parse()?)
}

fn batch_values(batches: &[RecordBatch]) -> Vec<i32> {
    let mut values = Vec::with_capacity(batches.iter().map(|batch| batch.num_rows()).sum());

    for batch in batches {
        let array = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("value column should be Int32");
        values.extend(array.values().iter().copied());
    }

    values
}

#[rstest]
#[tokio::test]
async fn test_query_file(#[values(Some(1), None)] limit: Option<usize>) -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();

    let session = VortexSession::default();

    let strings = ChunkedArray::from_iter([
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
        VarBinArray::from(vec!["ab", "foo", "bar", "baz"]).into_array(),
    ])
    .into_array();

    let numbers = ChunkedArray::from_iter([
        buffer![1u32, 2, 3, 4].into_array(),
        buffer![5u32, 6, 7, 8].into_array(),
    ])
    .into_array();

    let st = StructArray::try_new(
        ["strings", "numbers"].into(),
        vec![strings, numbers],
        8,
        Validity::NonNullable,
    )?;

    let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &"test.vortex".into()).await?;

    let summary = session
        .write_options()
        .write(&mut writer, st.into_array().to_array_stream())
        .await?;

    writer.shutdown().await?;

    assert_eq!(summary.row_count(), 8);

    let batches = ctx
        .session
        .sql("SELECT * from '/test.vortex'")
        .await?
        .limit(0, limit)?
        .collect()
        .await?;

    let mut seen = std::collections::BTreeSet::new();
    for batch in &batches {
        assert_eq!(batch.num_columns(), 2);
        for row in 0..batch.num_rows() {
            let number = ScalarValue::try_from_array(batch.column(1), row)?;
            let ScalarValue::UInt32(Some(number)) = number else {
                panic!("expected non-null UInt32");
            };
            assert!((1..=8).contains(&number));
            assert!(seen.insert(number), "duplicate row {number}");
            let expected = ["ab", "foo", "bar", "baz"][(number as usize - 1) % 4];
            assert_eq!(
                ScalarValue::try_from_array(batch.column(0), row)?,
                ScalarValue::Utf8View(Some(expected.to_owned()))
            );
        }
    }
    assert_eq!(seen.len(), limit.unwrap_or(8));

    Ok(())
}

#[tokio::test]
async fn test_addition_pushdown() -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();

    ctx.session
        .sql(
            "CREATE EXTERNAL TABLE written_data \
                    (a TINYINT NOT NULL) \
                STORED AS vortex \
                LOCATION '/test/'",
        )
        .await?;

    ctx.session
        .sql("INSERT INTO written_data VALUES (0), (1), (2), (3), (4)")
        .await?
        .collect()
        .await?;

    let result = ctx
        .session
        .sql("SELECT a, a + 5 as five, a + 6 as six FROM written_data WHERE a + 5 > 7")
        .await?
        .collect()
        .await?;

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +---+------+-----+
        | a | five | six |
        +---+------+-----+
        | 3 | 8    | 9   |
        | 4 | 9    | 10  |
        +---+------+-----+
        ");

    Ok(())
}

#[tokio::test]
async fn test_octet_length_pushdown() -> anyhow::Result<()> {
    let ctx = TestSessionContext::new(true);

    ctx.session
        .sql(
            "CREATE EXTERNAL TABLE written_strings \
                    (s VARCHAR NOT NULL) \
                STORED AS vortex \
                LOCATION '/strings/'",
        )
        .await?;

    ctx.session
        .sql("INSERT INTO written_strings VALUES ('a'), ('é'), ('abcd'), ('')")
        .await?
        .collect()
        .await?;

    let result = ctx
        .session
        .sql(
            "SELECT s, octet_length(s) AS len \
             FROM written_strings \
             WHERE octet_length(s) > 1 \
             ORDER BY s",
        )
        .await?
        .collect()
        .await?;

    assert_eq!(
        result[0].schema().field_with_name("len")?.data_type(),
        &DataType::Int32
    );
    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +------+-----+
        | s    | len |
        +------+-----+
        | abcd | 4   |
        | é    | 2   |
        +------+-----+
        ");

    Ok(())
}

/// The default converter, counting the projections it leaves wholly to DataFusion.
#[derive(Default)]
struct FallbackCounter {
    inner: DefaultExpressionConverter,
    fallbacks: AtomicUsize,
}

impl ExpressionConverter for FallbackCounter {
    fn try_convert(&self, expr: &PhysicalExprRef, schema: &Schema) -> DFResult<Option<Expression>> {
        self.inner.try_convert(expr, schema)
    }

    fn no_pushdown_projection(
        &self,
        source_projection: ProjectionExprs,
        input_schema: &Schema,
    ) -> DFResult<ProcessedProjection> {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
        self.inner
            .no_pushdown_projection(source_projection, input_schema)
    }
}

/// Lambdas that read only their parameter are pushed into the scan. A lambda that reads a column
/// keeps the whole projection in DataFusion, over the raw columns: lambda parameters are numbered
/// after the projection's input columns, so a reshaped scan output would break them (#10215).
#[tokio::test]
async fn test_lambda_projection_with_pushdown() -> anyhow::Result<()> {
    let converter = Arc::new(FallbackCounter::default());
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new()
            .with_options(crate::VortexTableOptions {
                projection_pushdown: true,
                ..Default::default()
            })
            .with_expression_converter(Arc::<FallbackCounter>::clone(&converter)),
    ));
    datafusion_functions_nested::register_all(&mut *ctx.session.state_ref().write())?;

    ctx.session
        .sql(
            "CREATE EXTERNAL TABLE written_lists \
                    (id INT NOT NULL, xs INT[]) \
                STORED AS vortex \
                LOCATION '/lists/'",
        )
        .await?;

    ctx.session
        .sql(
            "INSERT INTO written_lists VALUES \
                (1, make_array(1, NULL, 2)), \
                (2, make_array(0, 0))",
        )
        .await?
        .collect()
        .await?;

    ctx.session
        .sql("SET datafusion.sql_parser.dialect = 'duckdb'")
        .await?
        .collect()
        .await?;

    let result = ctx
        .session
        .sql(
            "SELECT id, \
                    array_sum(array_transform(xs, lambda x: x IS NOT NULL)) AS n_valid, \
                    array_sum(xs) AS total, \
                    array_transform(xs, lambda x: CAST(x AS DOUBLE) + 1.0) AS incremented \
             FROM written_lists \
             ORDER BY id",
        )
        .await?
        .collect()
        .await?;

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +----+---------+-------+--------------+
        | id | n_valid | total | incremented  |
        +----+---------+-------+--------------+
        | 1  | 2.0     | 3.0   | [2.0, , 3.0] |
        | 2  | 2.0     | 0.0   | [1.0, 1.0]   |
        +----+---------+-------+--------------+
        ");
    assert_eq!(converter.fallbacks.load(Ordering::Relaxed), 0);

    // A lambda that reads a column stays in DataFusion, and so does the rest of the projection.
    let result = ctx
        .session
        .sql(
            "SELECT id, \
                    array_sum(xs) AS total, \
                    array_transform(xs, lambda x: CAST(x AS DOUBLE) + CAST(id AS DOUBLE)) AS shifted \
             FROM written_lists \
             ORDER BY id",
        )
        .await?
        .collect()
        .await?;

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +----+-------+--------------+
        | id | total | shifted      |
        +----+-------+--------------+
        | 1  | 3.0   | [2.0, , 3.0] |
        | 2  | 0.0   | [2.0, 2.0]   |
        +----+-------+--------------+
        ");
    assert!(converter.fallbacks.load(Ordering::Relaxed) > 0);

    Ok(())
}

/// A filter on `array_transform` is evaluated by the Vortex scan when predicates are pushed down.
#[rstest]
#[tokio::test]
async fn test_lambda_filter(
    #[values(false, true)] pushdown: bool,
    #[values(false, true)] scan_v2: bool,
) -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        scan_v2,
        projection_pushdown: pushdown,
        predicate_pushdown: pushdown,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    datafusion_functions_nested::register_all(&mut *ctx.session.state_ref().write())?;
    ctx.session
        .sql("SET datafusion.sql_parser.dialect = 'duckdb'")
        .await?
        .collect()
        .await?;
    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(1), None, Some(2)]),
        Some(vec![Some(0), Some(0)]),
        None,
        Some(vec![]),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("xs", lists.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(lists),
        ],
    )?;
    ctx.write_arrow_batch("lists.vortex", &batch).await?;
    let table = ctx
        .table_provider("lists", "/lists.vortex", schema.as_ref().clone())
        .await?;
    ctx.session.register_table("lists", table)?;

    let df = ctx
        .session
        .sql(
            "SELECT id FROM lists \
             WHERE array_sum(array_transform(xs, lambda x: x + 1)) > 3 \
             ORDER BY id",
        )
        .await?;
    let plan = df.clone().create_physical_plan().await?;
    assert_eq!(
        filter_placement(plan.as_ref()).0,
        !pushdown,
        "{}",
        DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
    );
    assert_eq!(batch_values(&df.collect().await?), [0]);
    Ok(())
}

#[tokio::test]
async fn create_table_ordered_by() -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();

    // Vortex
    ctx.session
        .sql(
            "CREATE EXTERNAL TABLE my_tbl_vx \
                (c1 VARCHAR NOT NULL, c2 INT NOT NULL) \
                STORED AS vortex  \
                WITH ORDER (c1 ASC)
                LOCATION '/test/'",
        )
        .await?;

    ctx.session
        .sql("INSERT INTO my_tbl_vx VALUES ('air', 5), ('balloon', 42)")
        .await?
        .collect()
        .await?;

    ctx.session
        .sql("INSERT INTO my_tbl_vx VALUES ('zebra', 5)")
        .await?
        .collect()
        .await?;

    ctx.session
        .sql("INSERT INTO my_tbl_vx VALUES ('texas', 2000), ('alabama', 2000)")
        .await?
        .collect()
        .await?;

    let df = ctx
        .session
        .sql("SELECT * FROM my_tbl_vx ORDER BY c1 ASC limit 3")
        .await?;

    let physical_plan = ctx
        .session
        .state()
        .create_physical_plan(df.logical_plan())
        .await?;

    insta::assert_snapshot!(DisplayableExecutionPlan::new(physical_plan.as_ref())
                .tree_render().to_string(), @r"
        ┌───────────────────────────┐
        │  SortPreservingMergeExec  │
        │    --------------------   │
        │     c1 ASC NULLS LAST     │
        │                           │
        │          limit: 3         │
        └─────────────┬─────────────┘
        ┌─────────────┴─────────────┐
        │       DataSourceExec      │
        │    --------------------   │
        │          files: 3         │
        │       format: vortex      │
        └───────────────────────────┘
        ");

    let r = df.collect().await?;

    insta::assert_snapshot!(pretty_format_batches(&r)?.to_string(), @r"
        +---------+------+
        | c1      | c2   |
        +---------+------+
        | air     | 5    |
        | alabama | 2000 |
        | balloon | 42   |
        +---------+------+
        ");

    Ok(())
}

/// Doc example: demonstrates creating, writing, reading, and filtering a Vortex table.
#[tokio::test]
async fn doc_example() -> anyhow::Result<()> {
    // [setup]
    use std::sync::Arc;

    use datafusion::datasource::provider::DefaultTableFactory;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionContext;
    use datafusion_common::GetExt;
    use object_store::memory::InMemory;

    use crate::VortexFormatFactory;

    let factory = Arc::new(VortexFormatFactory::new());
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_table_factory(
            factory.get_ext().to_uppercase(),
            Arc::new(DefaultTableFactory::new()),
        )
        .with_file_formats(vec![factory])
        .build();
    let ctx = SessionContext::new_with_state(state).enable_url_table();
    // [setup]

    // Register an in-memory object store for the test.
    let store = Arc::new(InMemory::new());
    ctx.register_object_store(&url::Url::try_from("file://").unwrap(), store);

    // [create]
    ctx.sql(
        "CREATE EXTERNAL TABLE my_table \
                (name VARCHAR NOT NULL, age INT NOT NULL) \
            STORED AS vortex \
            LOCATION '/demo/'",
    )
    .await?;
    // [create]

    // [write]
    ctx.sql(
        "INSERT INTO my_table VALUES \
                ('Alice', 30), ('Bob', 25), ('Charlie', 35), ('Diana', 28)",
    )
    .await?
    .collect()
    .await?;
    // [write]

    // [query]
    let result = ctx
        .sql("SELECT name, age FROM my_table WHERE age > 28 ORDER BY age")
        .await?
        .collect()
        .await?;
    // [query]

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +---------+-----+
        | name    | age |
        +---------+-----+
        | Alice   | 30  |
        | Charlie | 35  |
        +---------+-----+
        ");

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_repartitioned_scan_matches_non_repartitioned_for_uneven_splits(
    #[values(false, true)] scan_v2: bool,
) -> anyhow::Result<()> {
    let store = Arc::new(InMemory::new()) as _;
    let session = VortexSession::default();
    let path = Path::parse("/split-aligned-repartition.vortex")?;

    let chunk_1_len = 2_000;
    let chunk_2_len = 5_000;
    let chunk_3_len = 6_000;
    let row_count = chunk_1_len + chunk_2_len + chunk_3_len;

    let chunk_1 = StructArray::try_new(
        ["value"].into(),
        vec![Buffer::from_iter(0_i32..chunk_1_len).into_array()],
        usize::try_from(chunk_1_len)?,
        Validity::NonNullable,
    )?;
    let chunk_2 = StructArray::try_new(
        ["value"].into(),
        vec![Buffer::from_iter(chunk_1_len..(chunk_1_len + chunk_2_len)).into_array()],
        usize::try_from(chunk_2_len)?,
        Validity::NonNullable,
    )?;
    let chunk_3 = StructArray::try_new(
        ["value"].into(),
        vec![Buffer::from_iter((chunk_1_len + chunk_2_len)..row_count).into_array()],
        usize::try_from(chunk_3_len)?,
        Validity::NonNullable,
    )?;
    let table = ChunkedArray::from_iter([
        chunk_1.into_array(),
        chunk_2.into_array(),
        chunk_3.into_array(),
    ])
    .into_array();
    let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
    let strategy: Arc<dyn LayoutStrategy> = Arc::new(TableStrategy::new(
        Arc::clone(&flat),
        Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
    ));

    let mut writer = ObjectStoreWrite::new(Arc::clone(&store), &path).await?;
    let summary = session
        .write_options()
        .with_strategy(strategy)
        .write(&mut writer, table.into_array().to_array_stream())
        .await?;
    writer.shutdown().await?;

    let reader = Arc::new(ObjectStoreReadAt::new(
        Arc::clone(&store),
        path.clone(),
        Handle::find().expect("tokio runtime should be available in tests"),
    ));
    let vxf = session
        .open_options()
        .with_file_size(summary.size())
        .open_read(reader)
        .await?;
    let split_ranges = vxf.splits()?;
    let split_lengths = split_ranges
        .iter()
        .map(|range| range.end - range.start)
        .collect::<Vec<_>>();

    assert!(split_ranges.len() > 1);
    assert!(
        split_lengths
            .windows(2)
            .any(|window| window[0] != window[1])
    );

    let serial_ctx = make_session(Arc::clone(&store), false, scan_v2);
    let repartitioned_ctx = make_session(Arc::clone(&store), true, scan_v2);
    let repartitioned_partitions = count_query_partitions(
        &repartitioned_ctx,
        "SELECT value FROM '/split-aligned-repartition.vortex'",
    )
    .await?;

    assert!(repartitioned_partitions > 1);

    let serial = serial_ctx
        .sql("SELECT value FROM '/split-aligned-repartition.vortex' ORDER BY value")
        .await?
        .collect()
        .await?;
    let repartitioned = repartitioned_ctx
        .sql("SELECT value FROM '/split-aligned-repartition.vortex' ORDER BY value")
        .await?
        .collect()
        .await?;
    let serial_values = batch_values(&serial);
    let repartitioned_values = batch_values(&repartitioned);
    let expected = (0_i32..row_count).collect::<Vec<_>>();

    assert_eq!(serial_values, expected);
    assert_eq!(repartitioned_values, serial_values);

    Ok(())
}

/// With a scan concurrency of 0, a V2 scan runs every chunk on its own run as another root. Each
/// root needs an IO session of its own: the run clears a root's session when the root retires, so
/// a shared session left the remaining chunks waiting for reads that were never issued.
#[tokio::test]
async fn v2_inline_chunks_read_through_their_own_sessions() -> anyhow::Result<()> {
    let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
    let session = VortexSession::default();
    let path = Path::parse("/inline-chunks.vortex")?;

    let chunk_len = 1_000_i32;
    let chunk_count = 4;
    let chunks = (0..chunk_count).map(|chunk| {
        let start = chunk * chunk_len;
        StructArray::try_new(
            ["value"].into(),
            vec![Buffer::from_iter(start..start + chunk_len).into_array()],
            usize::try_from(chunk_len).expect("chunk length is positive"),
            Validity::NonNullable,
        )
        .expect("chunk is a valid struct")
        .into_array()
    });
    let table = ChunkedArray::from_iter(chunks).into_array();
    let strategy: Arc<dyn LayoutStrategy> = Arc::new(TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
    ));
    let mut writer = ObjectStoreWrite::new(Arc::clone(&store), &path).await?;
    session
        .write_options()
        .with_strategy(strategy)
        .write(&mut writer, table.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let factory = Arc::new(
        VortexFormatFactory::new().with_options(crate::VortexTableOptions {
            scan_v2: true,
            scan_concurrency: Some(0),
            ..Default::default()
        }),
    );
    let mut state = SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_target_partitions(1))
        .with_default_features()
        .with_object_store(&url::Url::try_from("file://")?, store);
    if let Some(file_formats) = state.file_formats() {
        file_formats.push(factory as _);
    }
    let ctx = SessionContext::new_with_state(state.build()).enable_url_table();

    let batches = tokio::time::timeout(std::time::Duration::from_secs(60), async {
        ctx.sql("SELECT value FROM '/inline-chunks.vortex' ORDER BY value")
            .await?
            .collect()
            .await
    })
    .await
    .map_err(|_| anyhow!("inline V2 scan did not finish"))??;

    assert_eq!(
        batch_values(&batches),
        (0..chunk_count * chunk_len).collect::<Vec<_>>()
    );

    Ok(())
}

/// Roundtrip an `arrow.uuid` extension column through a Vortex file: write the column directly
/// via the session-aware Arrow→Vortex conversion, then `SELECT *` and assert both the field
/// metadata and the underlying values survive the trip.
#[tokio::test]
async fn arrow_uuid_extension_roundtrip() -> anyhow::Result<()> {
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Schema;
    use arrow_schema::extension::Uuid;
    use datafusion::arrow::array::FixedSizeBinaryArray;
    use datafusion::arrow::array::RecordBatch;
    use datafusion::assert_batches_sorted_eq;

    let ctx = TestSessionContext::default();
    let session = VortexSession::default();
    session.enable_edition(CORE_2026_08_3)?;

    let mut uuid_field = Field::new("id", DataType::FixedSizeBinary(16), false);
    uuid_field.try_with_extension_type(Uuid)?;
    let schema = Arc::new(Schema::new(vec![uuid_field]));

    let uuids = FixedSizeBinaryArray::try_from_iter(
        [*b"0123456789abcdef", *b"fedcba9876543210"].into_iter(),
    )?;
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(uuids)])?;
    let array = session.arrow().from_arrow_record_batch(batch, &schema)?;

    let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &"uuid.vortex".into()).await?;
    session
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let result = ctx
        .session
        .sql("SELECT * FROM '/uuid.vortex'")
        .await?
        .collect()
        .await?;

    assert!(
        result[0]
            .schema_ref()
            .field(0)
            .has_valid_extension_type::<Uuid>()
    );

    assert_batches_sorted_eq!(
        [
            "+----------------------------------+",
            "| id                               |",
            "+----------------------------------+",
            "| 30313233343536373839616263646566 |",
            "| 66656463626139383736353433323130 |",
            "+----------------------------------+",
        ],
        &result
    );

    Ok(())
}

/// Same as [`arrow_uuid_extension_roundtrip`] but with the `arrow.uuid` field nested inside a
/// top-level `Struct`, exercising recursive session-aware Field/Schema inference: if any layer
/// falls back to the non-plugin canonical path, the inner field loses its extension metadata.
#[tokio::test]
async fn arrow_uuid_extension_roundtrip_nested_struct() -> anyhow::Result<()> {
    use arrow_schema::DataType;
    use arrow_schema::Field;
    use arrow_schema::Fields;
    use arrow_schema::Schema;
    use arrow_schema::extension::Uuid;
    use datafusion::arrow::array::Array;
    use datafusion::arrow::array::FixedSizeBinaryArray;
    use datafusion::arrow::array::RecordBatch;
    use datafusion::arrow::array::StructArray as ArrowStructArray;
    use datafusion::assert_batches_sorted_eq;

    let ctx = TestSessionContext::default();
    let session = VortexSession::default();
    session.enable_edition(CORE_2026_08_3)?;

    let mut inner_uuid_field = Field::new("id", DataType::FixedSizeBinary(16), false);
    inner_uuid_field.try_with_extension_type(Uuid)?;
    let payload_fields = Fields::from(vec![inner_uuid_field]);
    let payload_field = Field::new("payload", DataType::Struct(payload_fields.clone()), false);
    let schema = Arc::new(Schema::new(vec![payload_field]));

    let uuids: Arc<dyn Array> = Arc::new(FixedSizeBinaryArray::try_from_iter(
        [*b"0123456789abcdef", *b"fedcba9876543210"].into_iter(),
    )?);
    let payload_array = ArrowStructArray::new(payload_fields, vec![uuids], None);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(payload_array)])?;
    let array = session.arrow().from_arrow_record_batch(batch, &schema)?;

    let mut writer =
        ObjectStoreWrite::new(Arc::clone(&ctx.store), &"uuid_struct.vortex".into()).await?;
    session
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let result = ctx
        .session
        .sql("SELECT payload FROM '/uuid_struct.vortex'")
        .await?
        .collect()
        .await?;

    let read_payload = result[0].schema_ref().field(0);
    let DataType::Struct(read_inner) = read_payload.data_type() else {
        panic!(
            "expected Struct payload, got {:?}",
            read_payload.data_type()
        );
    };
    assert!(read_inner[0].has_valid_extension_type::<Uuid>());

    assert_batches_sorted_eq!(
        [
            "+----------------------------------------+",
            "| payload                                |",
            "+----------------------------------------+",
            "| {id: 30313233343536373839616263646566} |",
            "| {id: 66656463626139383736353433323130} |",
            "+----------------------------------------+",
        ],
        &result
    );

    Ok(())
}

/// `Vector` is an extension type over `FixedSizeList` storage, so the physical schema must look
/// through the extension type to its storage.
#[tokio::test]
async fn test_scan_vector_column() -> anyhow::Result<()> {
    let session = VortexSession::default();
    vortex_tensor::initialize(&session);
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new_with_session(session.clone()),
    ));

    let elements = buffer![
        1.0f32, 2.0, 3.0, //
        4.0, 5.0, 6.0, //
    ]
    .into_array();
    let storage = FixedSizeListArray::try_new(elements, 3, Validity::NonNullable, 2)?;
    let vectors = Vector::try_new_vector_array(storage.into_array())?;
    let array = StructArray::from_fields(&[("embedding", vectors)])?.into_array();

    let mut writer =
        ObjectStoreWrite::new(Arc::clone(&ctx.store), &"vectors.vortex".into()).await?;
    session
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let result = ctx
        .session
        .sql("SELECT * FROM '/vectors.vortex'")
        .await?
        .collect()
        .await?;

    assert_eq!(
        result[0].schema().field(0).extension_type_name(),
        Some(ARROW_VECTOR_EXTENSION_NAME)
    );
    assert_snapshot!(pretty_format_batches(&result)?, @r"
    +-----------------+
    | embedding       |
    +-----------------+
    | [1.0, 2.0, 3.0] |
    | [4.0, 5.0, 6.0] |
    +-----------------+
    ");

    Ok(())
}

/// `FixedShapeTensor` has no Arrow plugin. A `COPY` still keeps its type, because the scan exports
/// its storage plus Arrow extension metadata, and the write uses that metadata to rebuild the type.
#[tokio::test]
async fn test_copy_fixed_shape_tensor_column() -> anyhow::Result<()> {
    let session = VortexSession::default();
    vortex_tensor::initialize(&session);
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new_with_session(session.clone()),
    ));

    let elements = buffer![
        1.0f32, 2.0, 3.0, 4.0, //
        5.0, 6.0, 7.0, 8.0, //
    ]
    .into_array();
    let storage = FixedSizeListArray::try_new(elements, 4, Validity::NonNullable, 2)?.into_array();
    let metadata = FixedShapeTensorMetadata::new(PType::F32, vec![2, 2]);
    let ext_dtype = ExtDType::<FixedShapeTensor>::try_new(metadata, storage.dtype().nullability())?;
    let tensors = ExtensionArray::try_new(ext_dtype.erased(), storage)?.into_array();
    let table = StructArray::from_fields(&[("tensor", tensors)])?.into_array();

    let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &"src.vortex".into()).await?;
    session
        .write_options()
        .write(&mut writer, table.to_array_stream())
        .await?;
    writer.shutdown().await?;

    ctx.session
        .sql("COPY (SELECT * FROM '/src.vortex') TO '/dst.vortex' STORED AS vortex")
        .await?
        .collect()
        .await?;

    let buffer = ctx.store.get(&"dst.vortex".into()).await?.bytes().await?;
    let copied = session
        .open_options()
        .open_buffer(buffer)?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(copied, table, &mut session.create_execution_ctx());

    Ok(())
}

/// Infer table `t` from a JSON file and a file containing `other`, both with column `value`, child
/// `s.b` holding the same strings, and plain columns `id` and `s.a`.
async fn json_table_with_other_file(other: ArrayRef) -> anyhow::Result<TestSessionContext> {
    let session = VortexSession::default();
    vortex_json::initialize(&session);
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new_with_session(session.clone()),
    ));

    let strings = VarBinArray::from(vec![r#"{"x":1}"#]).into_array();
    let json_dtype =
        ExtDType::<Json>::try_new(EmptyMetadata, strings.dtype().nullability())?.erased();
    let json = ExtensionArray::new(json_dtype, strings).into_array();

    for (path, column) in [("table/json.vortex", json), ("table/other.vortex", other)] {
        let id = buffer![1i32].into_array();
        let nested = StructArray::from_fields(&[("a", id.clone()), ("b", column.clone())])?;
        let array =
            StructArray::from_fields(&[("id", id), ("value", column), ("s", nested.into_array())])?
                .into_array();
        let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &path.into()).await?;
        session
            .write_options()
            .write(&mut writer, array.to_array_stream())
            .await?;
        writer.shutdown().await?;
    }

    ctx.session
        .sql("CREATE EXTERNAL TABLE t STORED AS vortex LOCATION '/table/'")
        .await?;

    Ok(ctx)
}

/// Inference retains JSON metadata when merging with plain strings. The plain file must still
/// fail to scan, even when its strings contain valid JSON.
#[tokio::test]
async fn test_scan_rejects_plain_file_in_extension_column() -> anyhow::Result<()> {
    let plain_strings = VarBinArray::from(vec![r#"{"x":2}"#]).into_array();
    let ctx = json_table_with_other_file(plain_strings).await?;

    let error = ctx
        .session
        .sql("SELECT * FROM t")
        .await?
        .collect()
        .await
        .expect_err("the plain file must not scan as Json");
    assert!(
        error.to_string().contains(
            "Failed to compute the physical schema of table/other.vortex: Execution error: Field value must name no Arrow extension type for Vortex DType utf8, got Arrow extension type arrow.json"
        ),
        "{error}"
    );

    Ok(())
}

/// The plain file scans for a query that reads neither `value` nor `s.b`, and still fails for a
/// query whose projection or filter reads either one.
#[tokio::test]
async fn test_scan_checks_only_read_columns_and_children() -> anyhow::Result<()> {
    let plain_strings = VarBinArray::from(vec![r#"{"x":2}"#]).into_array();
    let ctx = json_table_with_other_file(plain_strings).await?;

    for sql in ["SELECT id FROM t", "SELECT get_field(s, 'a') FROM t"] {
        let batches = ctx.session.sql(sql).await?.collect().await?;
        let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        assert_eq!(rows, 2, "{sql}");
    }

    for (sql, field) in [
        ("SELECT value FROM t", "value"),
        (
            "SELECT id FROM t WHERE character_length(value) > 0",
            "value",
        ),
        ("SELECT get_field(s, 'b') FROM t", "s.b"),
    ] {
        let error = ctx.session.sql(sql).await?.collect().await.expect_err(sql);
        assert!(
            error.to_string().contains(&format!(
                "Failed to compute the physical schema of table/other.vortex: Execution error: Field {field} must name no Arrow extension type"
            )),
            "{sql}: {error}"
        );
    }

    Ok(())
}

/// Scan `file` through `source` narrowed to `projection`, with `expr_adapter` if given.
async fn scan_projection(
    ctx: &TestSessionContext,
    source: &VortexSource,
    projection: &ProjectionExprs,
    file: &str,
    expr_adapter: Option<Arc<dyn PhysicalExprAdapterFactory>>,
) -> anyhow::Result<RecordBatch> {
    let source = source
        .try_pushdown_projection(projection)?
        .expect("projection accepted");
    let meta = ctx.store.head(&file.into()).await?;
    let config = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
        .with_file(PartitionedFile::new(file, meta.size))
        .with_expr_adapter(expr_adapter)
        .build();
    let plan = DataSourceExec::from_data_source(config);
    let schema = plan.schema();
    let batches = collect(plan, ctx.session.task_ctx()).await?;
    Ok(concat_batches(&schema, &batches)?)
}

/// Write `struct.vortex`, which stores `s: {a, b}` and `id`, and return a source over the table
/// `s: {a}, id`.
async fn struct_file_with_unread_child(
    ctx: &TestSessionContext,
) -> anyhow::Result<(SchemaRef, VortexSource)> {
    let a = Field::new("a", DataType::Int32, false);
    let b = Field::new("b", DataType::Int32, false);
    let stored = arrow_array::StructArray::new(
        vec![a.clone(), b].into(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![10, 20])),
        ],
        None,
    );
    let id = Field::new("id", DataType::Int32, false);
    let batch = RecordBatch::try_from_iter(vec![
        ("s", Arc::new(stored) as Arc<dyn Array>),
        (
            "id",
            Arc::new(Int32Array::from(vec![7, 8])) as Arc<dyn Array>,
        ),
    ])?;
    ctx.write_arrow_batch("struct.vortex", &batch).await?;

    let schema = Arc::new(Schema::new(vec![
        Field::new_struct("s", vec![a], false),
        id,
    ]));
    let source = VortexSource::new(
        TableSchema::from(Arc::clone(&schema)),
        VortexSession::default(),
    );
    Ok((schema, source))
}

/// Reading `s` whole and reading only `s.a` narrow the table's `s: {a}` to the same schema, but
/// prune the file's `s: {a, b}` differently. Projections of one source share its per-file schema
/// cache, so neither read may reuse the physical schema of the other, in either order.
#[rstest]
#[tokio::test]
async fn test_projections_of_one_source_keep_their_file_schemas(
    #[values(false, true)] whole_first: bool,
) -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let (schema, source) = struct_file_with_unread_child(&ctx).await?;
    let s: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("s", 0));
    let read_a = ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        vec![Arc::clone(&s), df_expr::lit("a")],
        &schema,
        Arc::new(ConfigOptions::new()),
    )?;
    let whole = ProjectionExprs::from_indices(&[0], &schema);
    let leaf = ProjectionExprs::from(vec![ProjectionExpr::new(Arc::new(read_a), "a")]);

    let a = Arc::new(Int32Array::from(vec![1, 2])) as Arc<dyn Array>;
    let whole_expected = RecordBatch::try_new(
        Arc::new(whole.project_schema(&schema)?),
        vec![Arc::new(arrow_array::StructArray::new(
            vec![Field::new("a", DataType::Int32, false)].into(),
            vec![Arc::clone(&a)],
            None,
        ))],
    )?;
    let leaf_expected = RecordBatch::try_new(Arc::new(leaf.project_schema(&schema)?), vec![a])?;

    let mut reads = vec![(whole, whole_expected), (leaf, leaf_expected)];
    if !whole_first {
        reads.reverse();
    }
    for (projection, expected) in reads {
        let result = scan_projection(&ctx, &source, &projection, "struct.vortex", None).await?;
        assert_eq!(result, expected, "{projection:?}");
    }

    Ok(())
}

/// Reading `s['a']` checks and converts only `a`, but an explicit cast of the whole struct still
/// converts every child: an unread child that fails the cast or the table's type check fails the
/// query, as it does when the query reads `s` whole.
#[rstest]
#[case::cast_overflows_unread_child(
    DataType::Int64,
    DataType::Int8,
    "While casting struct field 'b'"
)]
#[case::unread_child_mismatches_table(
    DataType::Utf8,
    DataType::Utf8,
    "Failed to compute the physical schema of cast.vortex: Execution error: Failed to convert dtype to arrow: Vortex DType is i64 which is not compatible with Utf8"
)]
#[tokio::test]
async fn test_explicit_struct_cast_converts_unread_children(
    #[case] table_b: DataType,
    #[case] cast_b: DataType,
    #[case] expected_error: &str,
    #[values(false, true)] projection_pushdown: bool,
    #[values(false, true)] scan_v2: bool,
) -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let stored = arrow_array::StructArray::new(
        vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]
        .into(),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![1000])),
        ],
        None,
    );
    let batch = RecordBatch::try_from_iter(vec![("s", Arc::new(stored) as Arc<dyn Array>)])?;
    ctx.write_arrow_batch("cast.vortex", &batch).await?;

    let schema = Arc::new(Schema::new(vec![Field::new_struct(
        "s",
        vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", table_b, false),
        ],
        false,
    )]));
    let source = VortexSource::new(
        TableSchema::from(Arc::clone(&schema)),
        VortexSession::default(),
    )
    .with_options(crate::VortexTableOptions {
        scan_v2,
        projection_pushdown,
        ..Default::default()
    });
    let read_a = |struct_expr: Arc<dyn PhysicalExpr>| -> anyhow::Result<ProjectionExprs> {
        let read: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(GetFieldFunc::new())),
            vec![struct_expr, df_expr::lit("a")],
            &schema,
            Arc::new(ConfigOptions::new()),
        )?);
        Ok(ProjectionExprs::from(vec![ProjectionExpr::new(read, "a")]))
    };
    let s: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("s", 0));
    let cast_type = DataType::Struct(
        vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", cast_b, false),
        ]
        .into(),
    );
    let cast_s = Arc::new(df_expr::CastExpr::new(Arc::clone(&s), cast_type, None));

    let field_read = scan_projection(&ctx, &source, &read_a(s)?, "cast.vortex", None).await?;
    assert_eq!(
        field_read.column(0).as_ref(),
        &Int64Array::from(vec![1]) as &dyn Array
    );

    let error = scan_projection(&ctx, &source, &read_a(cast_s)?, "cast.vortex", None)
        .await
        .expect_err("the cast converts the unread child");
    assert!(error.to_string().contains(expected_error), "{error}");

    Ok(())
}

/// An expression adapter factory that records the logical schema of each adapter it creates.
#[derive(Debug, Default)]
struct RecordingAdapterFactory {
    logical_schemas: Mutex<Vec<SchemaRef>>,
}

impl PhysicalExprAdapterFactory for RecordingAdapterFactory {
    fn create(
        &self,
        logical_file_schema: SchemaRef,
        physical_file_schema: SchemaRef,
    ) -> DFResult<Arc<dyn PhysicalExprAdapter>> {
        self.logical_schemas
            .lock()
            .push(Arc::clone(&logical_file_schema));
        DefaultPhysicalExprAdapterFactory.create(logical_file_schema, physical_file_schema)
    }
}

/// A custom adapter can rewrite an expression to read a column that it does not reference, so it
/// gets the whole table schema, even when the projection reads one child of one column.
#[tokio::test]
async fn test_custom_expr_adapter_gets_whole_table_schema() -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let (schema, source) = struct_file_with_unread_child(&ctx).await?;
    let s: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("s", 0));
    let read_a = ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        vec![s, df_expr::lit("a")],
        &schema,
        Arc::new(ConfigOptions::new()),
    )?;
    let leaf = ProjectionExprs::from(vec![ProjectionExpr::new(Arc::new(read_a), "a")]);
    let factory = Arc::new(RecordingAdapterFactory::default());

    let result = scan_projection(
        &ctx,
        &source,
        &leaf,
        "struct.vortex",
        Some(Arc::clone(&factory) as Arc<dyn PhysicalExprAdapterFactory>),
    )
    .await?;

    assert_eq!(
        result.column(0).as_ref(),
        &Int32Array::from(vec![1, 2]) as &dyn Array
    );
    let logical_schemas = factory.logical_schemas.lock();
    assert!(!logical_schemas.is_empty());
    for logical in logical_schemas.iter() {
        assert_eq!(logical, &schema);
    }

    Ok(())
}

/// The types a generated struct child can have in the table or in a file.
const CHILD_TYPES: [DataType; 3] = [DataType::Int32, DataType::Int64, DataType::Utf8];

/// Draws `rows` values of `data_type`, with nulls only when `nullable`.
fn draw_child_values(
    tc: &TestCase,
    data_type: &DataType,
    nullable: bool,
    rows: usize,
) -> Arc<dyn Array> {
    let valid = || !nullable || tc.draw(gs::weighted_booleans(0.8));
    match data_type {
        DataType::Int32 => Arc::new(
            (0..rows)
                .map(|_| valid().then(|| tc.draw(gs::integers::<i32>())))
                .collect::<Int32Array>(),
        ),
        DataType::Int64 => Arc::new(
            (0..rows)
                .map(|_| valid().then(|| tc.draw(gs::integers::<i64>())))
                .collect::<Int64Array>(),
        ),
        DataType::Utf8 => Arc::new(
            (0..rows)
                .map(|_| valid().then(|| tc.draw(gs::from_regex(r"-?[0-9]{1,3}|[a-z]{1,2}"))))
                .collect::<StringArray>(),
        ),
        other => unreachable!("no generator for {other}"),
    }
}

/// Writes the struct column `s` with `children` and parent `nulls` to `path`.
async fn write_struct_file(
    ctx: &TestSessionContext,
    path: &str,
    children: Vec<(Field, Arc<dyn Array>)>,
    nulls: Option<Vec<bool>>,
) -> anyhow::Result<()> {
    let (fields, columns): (Vec<_>, Vec<_>) = children.into_iter().unzip();
    let s = arrow_array::StructArray::try_new(fields.into(), columns, nulls.map(Into::into))?;
    let batch = RecordBatch::try_from_iter(vec![("s", Arc::new(s) as Arc<dyn Array>)])?;
    ctx.write_arrow_batch(path, &batch).await
}

/// Scans `path` over the table `s: {children}`, projecting `s[name]` for each of `reads` and
/// keeping the rows where `s[filter]` is not null. A residual filter wraps the read in a safe cast,
/// which Vortex does not convert, so DataFusion evaluates it on the scan output.
async fn scan_struct_reads(
    ctx: &TestSessionContext,
    path: &str,
    children: Vec<Field>,
    reads: &[&str],
    filter: Option<(&str, bool)>,
    options: crate::VortexTableOptions,
    expr_adapter: Option<Arc<dyn PhysicalExprAdapterFactory>>,
) -> anyhow::Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![Field::new_struct("s", children, true)]));
    let read = |key: &str| -> anyhow::Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(ScalarFunctionExpr::try_new(
            Arc::new(ScalarUDF::from(GetFieldFunc::new())),
            vec![Arc::new(df_expr::Column::new("s", 0)), df_expr::lit(key)],
            &schema,
            Arc::new(ConfigOptions::new()),
        )?))
    };
    let mut source = VortexSource::new(
        TableSchema::from(Arc::clone(&schema)),
        VortexSession::default(),
    )
    .with_options(options);
    if let Some((key, residual)) = filter {
        let mut filtered = read(key)?;
        if residual {
            let safe = CastOptions {
                safe: true,
                format_options: DEFAULT_FORMAT_OPTIONS,
            };
            filtered = Arc::new(df_expr::CastExpr::new(
                filtered,
                DataType::LargeUtf8,
                Some(safe),
            ));
        }
        let not_null = Arc::new(df_expr::IsNotNullExpr::new(filtered));
        let pushed = source
            .try_pushdown_filters(vec![not_null], &ConfigOptions::new())?
            .updated_node
            .expect("filter accepted");
        source = pushed
            .downcast_ref::<VortexSource>()
            .expect("Vortex source")
            .clone();
    }
    let projection = reads
        .iter()
        .enumerate()
        .map(|(i, key)| Ok(ProjectionExpr::new(read(key)?, format!("r{i}"))))
        .collect::<anyhow::Result<Vec<_>>>()?;
    scan_projection(
        ctx,
        &source,
        &ProjectionExprs::from(projection),
        path,
        expr_adapter,
    )
    .await
}

/// A scan with the default adapter reads only the struct children that its projection and filter
/// read, so it must behave like a scan with the whole-schema check of a file that stores only those
/// children: it fails exactly when that scan fails, and otherwise returns the same values.
fn check_narrowed_scan_matches_scan_of_read_children(tc: &TestCase) -> anyhow::Result<()> {
    let rows = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
    let width = tc.draw(gs::integers::<usize>().min_value(1).max_value(5));
    let mut table_children = Vec::with_capacity(width);
    // Each stored child with the index of the table child it stores, if any.
    let mut stored = Vec::new();
    for i in 0..width {
        let name = format!("c{i}");
        let table_type = tc.draw(gs::sampled_from(CHILD_TYPES.to_vec()));
        let table_nullable = tc.draw(gs::weighted_booleans(0.7));
        table_children.push(Field::new(&name, table_type.clone(), table_nullable));
        // Most stored children match the table, so that most scans get past the children they read.
        let (file_type, nullable) = match tc.draw(gs::integers::<u8>().max_value(4)) {
            0 => continue,
            1..=3 => (table_type, table_nullable && tc.draw(gs::booleans())),
            _ => (
                tc.draw(gs::sampled_from(CHILD_TYPES.to_vec())),
                tc.draw(gs::booleans()),
            ),
        };
        let values = draw_child_values(tc, &file_type, nullable, rows);
        stored.push((Some(i), Field::new(name, file_type, nullable), values));
    }
    for i in 0..tc.draw(gs::integers::<usize>().max_value(2)) {
        let file_type = tc.draw(gs::sampled_from(CHILD_TYPES.to_vec()));
        let values = draw_child_values(tc, &file_type, true, rows);
        stored.push((None, Field::new(format!("x{i}"), file_type, true), values));
    }
    if tc.draw(gs::booleans()) {
        stored.reverse();
    }
    let nulls = tc.draw(gs::booleans()).then(|| {
        (0..rows)
            .map(|_| tc.draw(gs::booleans()))
            .collect::<Vec<_>>()
    });
    let child = || gs::integers::<usize>().max_value(width - 1);
    let reads = tc.draw(gs::vecs(child()).min_size(1).max_size(3));
    let filter = tc.draw(gs::optional(child()));
    let residual = tc.draw(gs::booleans());
    let options = crate::VortexTableOptions {
        scan_v2: tc.draw(gs::booleans()),
        projection_pushdown: tc.draw(gs::booleans()),
        ..Default::default()
    };

    let is_read = |i: &usize| reads.contains(i) || filter == Some(*i);
    let read_stored = stored
        .iter()
        .filter(|(i, ..)| i.as_ref().is_some_and(is_read))
        .map(|(_, field, values)| (field.clone(), Arc::clone(values)))
        .collect::<Vec<_>>();
    // Vortex has no Arrow form for a struct without children.
    tc.assume(!read_stored.is_empty());
    let read_children = table_children
        .iter()
        .enumerate()
        .filter(|(i, _)| is_read(i))
        .map(|(_, field)| field.clone())
        .collect::<Vec<_>>();
    let read_names = reads
        .iter()
        .map(|&i| table_children[i].name().as_str())
        .collect::<Vec<_>>();
    let filter_name = filter.map(|i| (table_children[i].name().as_str(), residual));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let (narrowed, oracle) = runtime.block_on(async {
        let ctx = TestSessionContext::default();
        let all_stored = stored
            .iter()
            .map(|(_, field, values)| (field.clone(), Arc::clone(values)))
            .collect();
        write_struct_file(&ctx, "wide.vortex", all_stored, nulls.clone()).await?;
        write_struct_file(&ctx, "read.vortex", read_stored, nulls).await?;
        let narrowed = scan_struct_reads(
            &ctx,
            "wide.vortex",
            table_children.clone(),
            &read_names,
            filter_name,
            options.clone(),
            None,
        )
        .await;
        // A factory other than the default keeps the whole schemas.
        let whole_schema_check: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(RecordingAdapterFactory::default());
        let oracle = scan_struct_reads(
            &ctx,
            "read.vortex",
            read_children,
            &read_names,
            filter_name,
            options,
            Some(whole_schema_check),
        )
        .await;
        anyhow::Ok((narrowed, oracle))
    })?;

    match (narrowed, oracle) {
        (Ok(narrowed), Ok(oracle)) => assert_eq!(narrowed.columns(), oracle.columns()),
        (Err(_), Err(_)) => {}
        (narrowed, oracle) => {
            panic!("narrowed scan: {narrowed:?}, scan of read children: {oracle:?}")
        }
    }
    Ok(())
}

#[vortex_hegel::test(test_cases = 50, print_blob = true)]
fn hegel_narrowed_scan_matches_scan_of_read_children(tc: TestCase) {
    check_narrowed_scan_matches_scan_of_read_children(&tc)
        .expect("narrowed scan differential failed");
}

/// An all-null file can join a JSON table without inventing an extension identity for any value.
#[tokio::test]
async fn test_scan_null_file_in_extension_column() -> anyhow::Result<()> {
    let ctx = json_table_with_other_file(NullArray::new(1).into_array()).await?;

    let result = ctx
        .session
        .sql("SELECT value FROM t ORDER BY value NULLS FIRST")
        .await?
        .collect()
        .await?;

    assert_eq!(
        result[0].schema().field(0).extension_type_name(),
        Some("arrow.json")
    );
    assert_snapshot!(pretty_format_batches(&result)?, @r#"
    +---------+
    | value   |
    +---------+
    |         |
    | {"x":1} |
    +---------+
    "#);

    Ok(())
}

#[rstest]
#[case::modulo("id, a", "CAST(a % 2 AS BIGINT) = 0")]
#[case::in_list("id, a IN (1, 4, 5, 6, 7, NULL) AS member", "TRUE")]
#[case::not_in("id, a", "a NOT IN (1, 4, 5, 6, 7, 8)")]
#[case::null_list("id, a", "a NOT IN (1, 4, 5, 6, 7, NULL)")]
#[case::column_list("id, a", "a IN (b, 4, 5, 6, 7, 8)")]
// Overflow equivalence is deferred until Vortex matches DataFusion's arithmetic semantics.
#[case::add("id, a + CAST(1 AS INT) AS n", "id > 1")]
#[case::subtract("id, a - CAST(1 AS INT) AS n", "id > 1")]
#[case::multiply("id, a * CAST(2 AS INT) AS n", "id > 1")]
#[case::arithmetic_filter("id", "b * CAST(2 AS INT) = 4")]
#[case::narrow_cast("id, CAST(a AS TINYINT) AS n", "TRUE")]
#[case::case_branch("id, CASE WHEN b <> 0 THEN 12 / b ELSE 0 END AS n", "TRUE")]
#[case::case_filter("id", "CASE WHEN b <> 0 THEN 12 / b ELSE 0 END = 6")]
#[case::case_else("id, CASE WHEN b = 0 THEN 0 ELSE 12 / b END AS n", "TRUE")]
#[case::case_later_condition(
    "id, CASE WHEN b = 0 THEN 0 WHEN 12 / b > 1 THEN 12 / b ELSE 1 END AS n",
    "TRUE"
)]
#[case::case_no_else("id, CASE WHEN b <> 0 THEN 12 / b END AS n", "TRUE")]
#[case::case_selected_error("id, CASE WHEN b = 0 THEN 12 / b ELSE 0 END AS n", "TRUE")]
#[case::not("id, NOT (a IN (1, 2, NULL)) AS n", "NOT (a = b)")]
#[case::projection_alias("id, a + CAST(1 AS INT) AS a, abs(a) AS b", "id > 1")]
#[case::unprojected("id", "CAST(a AS VARCHAR) = '1'")]
#[case::decimal(
    "id, CAST(a AS DECIMAL(12, 2)) + CAST(b AS DECIMAL(12, 2)) AS n",
    "TRUE"
)]
#[tokio::test]
async fn test_predicate_memtable_oracle(
    #[case] projection: &str,
    #[case] predicate: &str,
    #[values(false, true)] pushdown: bool,
    #[values(false, true)] scan_v2: bool,
) -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        scan_v2,
        projection_pushdown: pushdown,
        predicate_pushdown: pushdown,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    let batch = arrow_array::record_batch!(
        ("id", Int32, vec![0, 1, 2, 3, 4, 5]),
        (
            "a",
            Int32,
            vec![
                Some(i32::MAX),
                Some(i32::MIN),
                Some(1),
                Some(2),
                None,
                Some(4)
            ]
        ),
        ("b", Int32, vec![0, 0, 1, 2, 0, 2])
    )?;
    ctx.write_arrow_batch("oracle.vortex", &batch).await?;
    let actual_table = ctx
        .table_provider("actual", "/oracle.vortex", batch.schema().as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual_table)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            batch.schema(),
            vec![vec![batch]],
        )?),
    )?;
    let actual = ctx
        .session
        .sql(&format!(
            "SELECT {projection} FROM actual WHERE {predicate} ORDER BY id"
        ))
        .await?;
    let expected = ctx
        .session
        .sql(&format!(
            "SELECT {projection} FROM oracle WHERE {predicate} ORDER BY id"
        ))
        .await?;
    assert_eq!(actual.schema().as_arrow(), expected.schema().as_arrow());
    let schema = Arc::new(expected.schema().as_arrow().clone());
    match (actual.collect().await, expected.collect().await) {
        (Ok(actual), Ok(expected)) => {
            let actual = concat_batches(&schema, &actual)?;
            let expected = concat_batches(&schema, &expected)?;
            assert_eq!(actual, expected);
        }
        (Err(_), Err(_)) => {}
        (actual, expected) => anyhow::bail!(
            "Vortex/MemTable mismatch for {projection} WHERE {predicate}: {actual:?} / {expected:?}"
        ),
    }
    Ok(())
}

/// Returns whether `plan` filters rows in DataFusion and whether a Vortex scan accepted a
/// predicate.
fn filter_placement(plan: &dyn ExecutionPlan) -> (bool, bool) {
    let mut in_datafusion = plan.downcast_ref::<FilterExec>().is_some();
    let mut in_scan = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        .and_then(|config| config.file_source.downcast_ref::<VortexSource>())
        .is_some_and(|source| source.predicate().is_some());
    for child in plan.children() {
        let (child_in_datafusion, child_in_scan) = filter_placement(child.as_ref());
        in_datafusion |= child_in_datafusion;
        in_scan |= child_in_scan;
    }
    (in_datafusion, in_scan)
}

#[rstest]
#[case::lower_eq("lower(labels) = 'comm_0'")]
#[case::lower_unicode("lower(labels) = 'ος_1'")]
#[case::contains("contains(labels, 'omm_')")]
#[case::contains_lower("contains(lower(labels), 'comm_')")]
#[case::contains_negated("NOT contains(labels, 'omm_')")]
#[case::strpos("strpos(labels, 'm_1') > 0")]
#[case::strpos_lower("strpos(lower(labels), 'm_1') > 0")]
#[case::ends_with("ends_with(labels, '_1')")]
#[case::starts_with("starts_with(labels, 'Comm')")]
#[tokio::test]
async fn test_string_function_filter_pushdown(
    #[case] predicate: &str,
    #[values("utf8", "view", "dictionary", "runs")] encoding: &str,
    #[values(false, true)] pushdown: bool,
) -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        predicate_pushdown: pushdown,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    let labels = DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::from(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            None,
            Some(5),
        ]),
        Arc::new(StringArray::from(vec![
            "comm_0", "Comm_1", "COMM_0", "other", "ΟΣ_1", "comm_1", "unused",
        ])),
    )?;
    let runs =
        RunArray::<Int32Type>::try_new(&Int32Array::from(vec![2, 5, 6, 8, 11, 13, 14]), &labels)?;
    let labels = cast(&runs, labels.data_type())?;
    let labels: Arc<dyn Array> = match encoding {
        "utf8" => cast(&labels, &DataType::Utf8)?,
        "view" => cast(&labels, &DataType::Utf8View)?,
        "dictionary" => labels,
        "runs" => Arc::new(runs),
        _ => unreachable!(),
    };
    let len = labels.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("labels", labels.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..i32::try_from(len)?)),
            labels,
        ],
    )?;
    ctx.write_arrow_batch("labels.vortex", &batch).await?;
    let actual_table = ctx
        .table_provider("actual", "/labels.vortex", schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual_table)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            schema,
            vec![vec![batch]],
        )?),
    )?;

    let query = |table: &str| format!("SELECT id FROM {table} WHERE {predicate} ORDER BY id");
    let actual = ctx.session.sql(&query("actual")).await?;
    let plan = actual.clone().create_physical_plan().await?;
    assert_eq!(
        filter_placement(plan.as_ref()),
        (!pushdown, pushdown),
        "{}",
        DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
    );
    let actual = batch_values(&actual.collect().await?);
    let expected = batch_values(&ctx.session.sql(&query("oracle")).await?.collect().await?);
    assert!(!expected.is_empty());
    assert!(expected.len() < len);
    assert_eq!(actual, expected);
    Ok(())
}

/// String comparisons on `REE<Dict<Utf8>>` (#10634) and `REE<Utf8>` columns are pushed into the
/// scan and return the same rows as DataFusion.
#[rstest]
#[case::eq("ree = 'x'")]
#[case::not_eq("ree <> 'x'")]
#[case::or("ree = 'x' OR ree = 'y'")]
#[case::in_list("ree IN ('y', 'unused')")]
#[case::and("ree = 'x' AND id > 1")]
#[tokio::test]
async fn test_ree_predicate_memtable_oracle(
    #[case] predicate: &str,
    #[values(false, true)] pushdown: bool,
    #[values(false, true)] dictionary: bool,
) -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        projection_pushdown: pushdown,
        predicate_pushdown: pushdown,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    // Rows: x, x, NULL, y, y, x. The dictionary also holds a value no key references.
    let values = DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::from(vec![Some(0), None, Some(1), Some(0)]),
        Arc::new(StringArray::from(vec!["x", "y", "unused"])),
    )?;
    let values: Arc<dyn Array> = if dictionary {
        Arc::new(values)
    } else {
        cast(&values, &DataType::Utf8)?
    };
    let ree = RunArray::<Int32Type>::try_new(&Int32Array::from(vec![2, 3, 5, 6]), values.as_ref())?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("ree", ree.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from_iter_values(0..6)), Arc::new(ree)],
    )?;
    ctx.write_arrow_batch("ree.vortex", &batch).await?;
    let actual_table = ctx
        .table_provider("actual", "/ree.vortex", schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual_table)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            schema,
            vec![vec![batch]],
        )?),
    )?;

    let query = |table: &str| format!("SELECT id FROM {table} WHERE {predicate} ORDER BY id");
    let actual = ctx.session.sql(&query("actual")).await?;
    let plan = actual.clone().create_physical_plan().await?;
    assert_eq!(
        filter_placement(plan.as_ref()),
        (!pushdown, pushdown),
        "{}",
        DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
    );
    let actual = actual.collect().await?;
    let expected = ctx.session.sql(&query("oracle")).await?.collect().await?;
    assert_eq!(batch_values(&actual), batch_values(&expected));
    Ok(())
}

/// Checks that each of `queries` returns the same rows from a Vortex file of `batch`, read as
/// `table_schema`, as from an in-memory table that holds `batch` cast to `table_schema` by Arrow.
/// Each query names its table `{table}`.
async fn assert_matches_memtable(
    batch: &RecordBatch,
    table_schema: Arc<Schema>,
    queries: &[&str],
) -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        projection_pushdown: true,
        predicate_pushdown: true,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    ctx.write_arrow_batch("data.vortex", batch).await?;
    let actual = ctx
        .table_provider("actual", "/data.vortex", table_schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual)?;

    let columns = batch
        .columns()
        .iter()
        .zip(table_schema.fields())
        .map(|(column, field)| cast(column, field.data_type()))
        .collect::<Result<Vec<_>, _>>()?;
    let oracle = RecordBatch::try_new(Arc::clone(&table_schema), columns)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            table_schema,
            vec![vec![oracle]],
        )?),
    )?;

    for query in queries {
        let actual = ctx.session.sql(&query.replace("{table}", "actual")).await?;
        let expected = ctx.session.sql(&query.replace("{table}", "oracle")).await?;
        let schema = Arc::new(expected.schema().as_arrow().clone());
        assert_eq!(
            concat_batches(&schema, &actual.collect().await?)?,
            concat_batches(&schema, &expected.collect().await?)?,
            "{query}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_timestamp_casts_match_memtable() -> anyhow::Result<()> {
    let naive = TimestampNanosecondArray::from(vec![
        Some(-750_000),      // Truncates to 0 ms, so the filter keeps it. A floor gives -1 ms.
        Some(0),             // The filter keeps the epoch.
        Some(1_000_000_000), // Truncates to 1,000 ms, so the filter drops it.
        None,                // The filter drops a null.
    ]);
    let aware = naive.clone().with_timezone("UTC");
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as Arc<dyn Array>,
        ),
        ("instant", Arc::new(aware)),
        ("local_time", Arc::new(naive)),
    ])?;

    // With a filter, DataFusion evaluates a computed projection after the scan, so the projection
    // gets its own query.
    assert_matches_memtable(
        &batch,
        batch.schema(),
        &[
            "SELECT id, CAST(instant AS BIGINT) AS ticks, CAST(local_time AS TIMESTAMP(3)) AS ms \
             FROM {table} ORDER BY id",
            "SELECT id FROM {table} \
             WHERE CAST(local_time AS TIMESTAMP(3)) = TIMESTAMP '1970-01-01 00:00:00' ORDER BY id",
        ],
    )
    .await
}

/// A table that declares a coarser, nullable timestamp over a non-nullable file column makes
/// DataFusion's schema adapter cast the file column on every read.
#[tokio::test]
async fn test_coarser_table_timestamp_matches_memtable() -> anyhow::Result<()> {
    let file_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "ts",
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        file_schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(TimestampNanosecondArray::from(vec![
                -750_000,      // Truncates to 0 ms, so the filter keeps it. A floor gives -1 ms.
                0,             // The filter keeps the epoch.
                1_000_000_000, // Truncates to 1,000 ms, so the filter drops it.
            ])),
        ],
    )?;
    let table_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "ts",
            DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, None),
            true,
        ),
    ]));

    assert_matches_memtable(
        &batch,
        table_schema,
        &["SELECT id, ts FROM {table} WHERE ts = TIMESTAMP '1970-01-01 00:00:00' ORDER BY id"],
    )
    .await
}

#[tokio::test]
async fn test_projection_keeps_utf8_and_utf8view_aliases_separate() -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        projection_pushdown: true,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec![
            Some("alpha"),
            None,
            Some("beta"),
        ]))],
    )?;
    ctx.write_arrow_batch("mixed_utf8.vortex", &batch).await?;
    let actual_table = ctx
        .table_provider("actual", "/mixed_utf8.vortex", schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual_table)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            schema,
            vec![vec![batch]],
        )?),
    )?;

    let query =
        |table: &str| format!("SELECT s AS plain, arrow_cast(s, 'Utf8View') AS view FROM {table}");
    let actual = ctx.session.sql(&query("actual")).await?.collect().await?;
    let expected = ctx.session.sql(&query("oracle")).await?.collect().await?;
    assert_eq!(actual, expected);
    Ok(())
}

/// The filter pins `lower(s)` to a literal, so the scan projects only that literal and no column.
/// The scan must still return one row for each row that passes the filter.
#[tokio::test]
async fn test_projection_folded_to_literal_keeps_filtered_rows() -> anyhow::Result<()> {
    let options = crate::VortexTableOptions {
        projection_pushdown: true,
        predicate_pushdown: true,
        ..Default::default()
    };
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec![
            Some("A"),
            Some("b"),
            None,
            Some("a"),
            Some("B"),
            Some("a"),
        ]))],
    )?;
    ctx.write_arrow_batch("folded.vortex", &batch).await?;
    let actual_table = ctx
        .table_provider("actual", "/folded.vortex", schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual_table)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            schema,
            vec![vec![batch]],
        )?),
    )?;

    let query = |table: &str| format!("SELECT lower(s) AS out FROM {table} WHERE lower(s) = 'a'");
    let actual = ctx.session.sql(&query("actual")).await?.collect().await?;
    let expected = ctx.session.sql(&query("oracle")).await?.collect().await?;

    assert_eq!(
        pretty_format_batches(&actual)?.to_string(),
        pretty_format_batches(&expected)?.to_string()
    );
    assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    Ok(())
}
