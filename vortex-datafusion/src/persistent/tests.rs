// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use anyhow::anyhow;
use arrow_schema::Fields;
use arrow_schema::extension::Uuid;
use datafusion::arrow::array::Array;
use datafusion::arrow::array::DictionaryArray;
use datafusion::arrow::array::FixedSizeBinaryArray;
use datafusion::arrow::array::Int32Array;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::array::RunArray;
use datafusion::arrow::array::StringArray;
use datafusion::arrow::array::StructArray as ArrowStructArray;
use datafusion::arrow::array::UInt32Array;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::datatypes::Field;
use datafusion::arrow::datatypes::Int32Type;
use datafusion::arrow::datatypes::Schema;
use datafusion::arrow::datatypes::UInt32Type;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::assert_batches_sorted_eq;
use datafusion::datasource::provider::DefaultTableFactory;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use datafusion::prelude::SessionContext;
use datafusion_common::GetExt;
use datafusion_common::Result as DFResult;
use datafusion_common::arrow::compute::cast;
use datafusion_common::arrow::compute::concat_batches;
use datafusion_common::config::ConfigOptions;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::collect;
use datafusion_physical_plan::display::DisplayableExecutionPlan;
use datafusion_physical_plan::filter::FilterExec;
use insta::assert_snapshot;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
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

use crate::VortexFormatFactory;
use crate::VortexSource;
use crate::common_tests::TestSessionContext;
use crate::convert::exprs::DefaultExpressionConverter;
use crate::convert::exprs::ExpressionConverter;
use crate::convert::exprs::ProcessedProjection;

#[tokio::test]
async fn test_public_row_index_filtered_projection() -> anyhow::Result<()> {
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
    let meta = ctx.store.head(&"row-index.vortex".into()).await?;

    for scan_v2 in [false, true] {
        for projection_pushdown in [false, true] {
            for residual in [false, true] {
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
                    Arc::new(df_expr::Literal::new(
                        datafusion_common::ScalarValue::Int32(Some(10)),
                    )),
                ));
                // The per-file adapter introduces an unsupported temporal cast only in residual cases.
                let temporal: Arc<dyn PhysicalExpr> = Arc::new(df_expr::BinaryExpr::new(
                    Arc::new(df_expr::Column::new("ts", 1)),
                    Operator::Eq,
                    Arc::new(df_expr::Literal::new(if residual {
                        datafusion_common::ScalarValue::TimestampMicrosecond(Some(1_000_000), None)
                    } else {
                        datafusion_common::ScalarValue::TimestampMillisecond(Some(1_000), None)
                    })),
                ));
                let source = source
                    .try_pushdown_filters(vec![native, temporal], &ConfigOptions::new())?
                    .updated_node
                    .expect("filters accepted");
                let projection: ProjectionExprs = vec![
                    ProjectionExpr::new(crate::row_index(), "value"),
                    ProjectionExpr::new(
                        Arc::new(df_expr::Column::new("value", 0)),
                        "aliased_value",
                    ),
                    ProjectionExpr::new(Arc::new(df_expr::Column::new("missing", 2)), "missing"),
                ]
                .into();
                let source = source
                    .try_pushdown_projection(&projection)?
                    .expect("projection accepted");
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
            }
        }
    }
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
                    array_transform(xs, lambda x: x + 1) AS incremented \
             FROM written_lists \
             ORDER BY id",
        )
        .await?
        .collect()
        .await?;

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +----+---------+-------+-------------+
        | id | n_valid | total | incremented |
        +----+---------+-------+-------------+
        | 1  | 2.0     | 3.0   | [2, , 3]    |
        | 2  | 2.0     | 0.0   | [1, 1]      |
        +----+---------+-------+-------------+
        ");
    assert_eq!(converter.fallbacks.load(Ordering::Relaxed), 0);

    // A lambda that reads a column stays in DataFusion, and so does the rest of the projection.
    let result = ctx
        .session
        .sql(
            "SELECT id, \
                    array_sum(xs) AS total, \
                    array_transform(xs, lambda x: x + id) AS shifted \
             FROM written_lists \
             ORDER BY id",
        )
        .await?
        .collect()
        .await?;

    assert_snapshot!(pretty_format_batches(&result)?, @r"
        +----+-------+----------+
        | id | total | shifted  |
        +----+-------+----------+
        | 1  | 3.0   | [2, , 3] |
        | 2  | 0.0   | [2, 2]   |
        +----+-------+----------+
        ");
    assert!(converter.fallbacks.load(Ordering::Relaxed) > 0);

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

async fn write_chunked_i32_table(
    session: &VortexSession,
    store: Arc<dyn ObjectStore>,
    path: &object_store::path::Path,
    chunk_lens: &[i32],
) -> anyhow::Result<(u64, i32)> {
    let mut start = 0i32;
    let mut chunks = Vec::with_capacity(chunk_lens.len());
    for &len in chunk_lens {
        let end = start + len;
        chunks.push(
            StructArray::try_new(
                ["value"].into(),
                vec![Buffer::from_iter(start..end).into_array()],
                usize::try_from(len)?,
                Validity::NonNullable,
            )?
            .into_array(),
        );
        start = end;
    }
    let table = ChunkedArray::from_iter(chunks).into_array();
    let strategy: Arc<dyn LayoutStrategy> = Arc::new(TableStrategy::new(
        Arc::new(FlatLayoutStrategy::default()),
        Arc::new(ChunkedLayoutStrategy::new(FlatLayoutStrategy::default())),
    ));
    let mut writer = ObjectStoreWrite::new(store, path).await?;
    let summary = session
        .write_options()
        .with_strategy(strategy)
        .write(&mut writer, table.to_array_stream())
        .await?;
    writer.shutdown().await?;
    Ok((summary.size(), start))
}

#[tokio::test]
async fn test_repartitioned_scan_matches_non_repartitioned_for_uneven_splits() -> anyhow::Result<()>
{
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let session = VortexSession::default();
    let path = object_store::path::Path::parse("/split-aligned-repartition.vortex")?;
    let (file_size, row_count) =
        write_chunked_i32_table(&session, Arc::clone(&store), &path, &[2_000, 5_000, 6_000])
            .await?;

    let reader = Arc::new(ObjectStoreReadAt::new(
        Arc::clone(&store),
        path,
        Handle::find().expect("tokio runtime should be available in tests"),
    ));
    let vxf = session
        .open_options()
        .with_file_size(file_size)
        .open_read(reader)
        .await?;
    let split_lengths: Vec<_> = vxf.splits()?.iter().map(|r| r.end - r.start).collect();
    assert!(split_lengths.len() > 1);
    assert!(split_lengths.windows(2).any(|w| w[0] != w[1]));

    for scan_v2 in [false, true] {
        let serial_ctx = make_session(Arc::clone(&store), false, scan_v2);
        let repartitioned_ctx = make_session(Arc::clone(&store), true, scan_v2);
        assert!(
            count_query_partitions(
                &repartitioned_ctx,
                "SELECT value FROM '/split-aligned-repartition.vortex'",
            )
            .await?
                > 1
        );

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
        assert_eq!(
            batch_values(&serial),
            (0_i32..row_count).collect::<Vec<_>>()
        );
        assert_eq!(batch_values(&repartitioned), batch_values(&serial));
    }
    Ok(())
}

/// With a scan concurrency of 0, a V2 scan runs every chunk on its own run as another root. Each
/// root needs an IO session of its own so retiring one root does not stall remaining chunks.
#[tokio::test]
async fn v2_inline_chunks_read_through_their_own_sessions() -> anyhow::Result<()> {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let session = VortexSession::default();
    let path = object_store::path::Path::parse("/inline-chunks.vortex")?;
    let (_, row_count) =
        write_chunked_i32_table(&session, Arc::clone(&store), &path, &[1_000; 4]).await?;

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
    assert_eq!(batch_values(&batches), (0..row_count).collect::<Vec<_>>());
    Ok(())
}

/// Roundtrip top-level and nested-struct `arrow.uuid` extension columns through a Vortex file,
/// verifying both extension metadata and values survive inference and scans.
#[tokio::test]
async fn arrow_uuid_extension_roundtrip() -> anyhow::Result<()> {
    let ctx = TestSessionContext::default();
    let session = VortexSession::default();
    session.enable_edition(CORE_2026_08_3)?;

    let mut uuid_field = Field::new("id", DataType::FixedSizeBinary(16), false);
    uuid_field.try_with_extension_type(Uuid)?;
    let payload_fields = Fields::from(vec![uuid_field.clone()]);
    let schema = Arc::new(Schema::new(vec![
        uuid_field,
        Field::new("payload", DataType::Struct(payload_fields.clone()), false),
    ]));

    let uuids: Arc<dyn Array> = Arc::new(FixedSizeBinaryArray::try_from_iter(
        [*b"0123456789abcdef", *b"fedcba9876543210"].into_iter(),
    )?);
    let payload = Arc::new(ArrowStructArray::new(
        payload_fields,
        vec![Arc::clone(&uuids)],
        None,
    ));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![uuids, payload])?;
    let array = session.arrow().from_arrow_record_batch(batch, &schema)?;

    let mut writer = ObjectStoreWrite::new(Arc::clone(&ctx.store), &"uuid.vortex".into()).await?;
    session
        .write_options()
        .write(&mut writer, array.to_array_stream())
        .await?;
    writer.shutdown().await?;

    let result = ctx
        .session
        .sql("SELECT id, payload FROM '/uuid.vortex'")
        .await?
        .collect()
        .await?;
    assert!(
        result[0]
            .schema_ref()
            .field(0)
            .has_valid_extension_type::<Uuid>()
    );
    let DataType::Struct(read_inner) = result[0].schema_ref().field(1).data_type() else {
        panic!("expected Struct payload");
    };
    assert!(read_inner[0].has_valid_extension_type::<Uuid>());
    assert_batches_sorted_eq!(
        [
            "+----------------------------------+----------------------------------------+",
            "| id                               | payload                                |",
            "+----------------------------------+----------------------------------------+",
            "| 30313233343536373839616263646566 | {id: 30313233343536373839616263646566} |",
            "| 66656463626139383736353433323130 | {id: 66656463626139383736353433323130} |",
            "+----------------------------------+----------------------------------------+",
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

/// Infer table `t` from a JSON file and a file containing `other`, both with column `value`.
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
        let array = StructArray::from_fields(&[("value", column)])?.into_array();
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

async fn register_vortex_and_oracle(
    batch: &RecordBatch,
    table_schema: Arc<Schema>,
    options: crate::VortexTableOptions,
) -> anyhow::Result<TestSessionContext> {
    let ctx = TestSessionContext::new_with_factory(Arc::new(
        VortexFormatFactory::new().with_options(options),
    ));
    ctx.write_arrow_batch("data.vortex", batch).await?;
    let actual = ctx
        .table_provider("actual", "/data.vortex", table_schema.as_ref().clone())
        .await?;
    ctx.session.register_table("actual", actual)?;
    ctx.session.register_table(
        "oracle",
        Arc::new(datafusion::datasource::MemTable::try_new(
            table_schema,
            vec![vec![batch.clone()]],
        )?),
    )?;
    Ok(ctx)
}

/// Verifies filter placement and MemTable equivalence for Arrow Dictionary and RunEndEncoded
/// string columns (encodings that SQL DDL cannot declare directly).
#[tokio::test]
async fn test_encoded_string_filter_pushdown_and_ree_oracle() -> anyhow::Result<()> {
    let dict_values = DictionaryArray::<UInt32Type>::try_new(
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
    let runs = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 5, 6, 8, 11, 13, 14]),
        &dict_values,
    )?;
    let dict_col = cast(&runs, dict_values.data_type())?;
    let ree_plain = RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 5, 6, 8, 11, 13, 14]),
        cast(&dict_values, &DataType::Utf8)?.as_ref(),
    )?;

    let string_fn_predicates = [
        ("lower(labels) = 'comm_0'", true),
        ("lower(labels) = 'ος_1'", true),
        ("contains(labels, 'omm_')", false),
        ("contains(lower(labels), 'comm_')", false),
        ("NOT contains(labels, 'omm_')", false),
        ("strpos(labels, 'm_1') > 0", false),
        ("strpos(lower(labels), 'm_1') > 0", false),
        ("ends_with(labels, '_1')", false),
        ("starts_with(labels, 'Comm')", false),
    ];
    let ree_comparison_predicates = [
        "labels = 'comm_0'",
        "labels <> 'comm_0'",
        "labels = 'comm_0' OR labels = 'other'",
        "labels IN ('other', 'unused')",
        "labels = 'comm_0' AND id > 0",
    ];

    let encodings: [(&str, Arc<dyn Array>); 3] = [
        ("dictionary", dict_col),
        ("ree_dict", Arc::new(runs)),
        ("ree_utf8", Arc::new(ree_plain)),
    ];

    for (encoding, labels) in encodings {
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
        let predicates: Vec<(&str, bool)> = match encoding {
            "dictionary" => string_fn_predicates.to_vec(),
            "ree_dict" => string_fn_predicates
                .iter()
                .map(|&(p, _)| (p, true))
                .chain(ree_comparison_predicates.iter().map(|&p| (p, true)))
                .collect(),
            "ree_utf8" => ree_comparison_predicates
                .iter()
                .map(|&p| (p, true))
                .collect(),
            _ => unreachable!(),
        };
        for pushdown in [false, true] {
            let ctx = register_vortex_and_oracle(
                &batch,
                Arc::clone(&schema),
                crate::VortexTableOptions {
                    projection_pushdown: pushdown,
                    predicate_pushdown: pushdown,
                    ..Default::default()
                },
            )
            .await?;
            for &(predicate, pushed_when_enabled) in &predicates {
                let query =
                    |table: &str| format!("SELECT id FROM {table} WHERE {predicate} ORDER BY id");
                let actual = ctx.session.sql(&query("actual")).await?;
                let plan = actual.clone().create_physical_plan().await?;
                let pushed = pushdown && pushed_when_enabled;
                assert_eq!(
                    filter_placement(plan.as_ref()),
                    (!pushed, pushed),
                    "{encoding} pushdown={pushdown} predicate={predicate}:\n{}",
                    DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
                );
                let actual = batch_values(&actual.collect().await?);
                let expected =
                    batch_values(&ctx.session.sql(&query("oracle")).await?.collect().await?);
                assert!(!expected.is_empty() && expected.len() < len);
                assert_eq!(actual, expected, "{encoding} predicate={predicate}");
            }
        }
    }
    Ok(())
}
