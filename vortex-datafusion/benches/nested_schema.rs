// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_array::Int32Array;
use arrow_array::RecordBatch;
use arrow_array::StructArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use datafusion::prelude::SessionContext;
use datafusion_common::config::ConfigOptions;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::cache::cache_manager::CachedFileMetadataEntry;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_execution::cache::default_cache::DefaultCache;
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_expr::ScalarUDF;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions as df_expr;
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::collect;
use divan::Bencher;
use mimalloc::MiMalloc;
use object_store::ObjectStore;
use object_store::memory::InMemory;
use object_store::path::Path;
use vortex::VortexSessionDefault;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::StructFields;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::file::WriteOptionsSessionExt;
use vortex::io::VortexWrite;
use vortex::io::object_store::ObjectStoreWrite;
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_datafusion::_benchmarking::calculate_physical_schema;
use vortex_datafusion::VortexSource;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

#[divan::bench(args = [8, 256])]
fn reconcile_nested_children(bencher: Bencher, width: usize) {
    let names: Vec<_> = (0..width).map(|i| format!("attribute.{i}")).collect();
    let children = names
        .iter()
        .map(|name| Field::new(name, DataType::Utf8, true))
        .collect::<Fields>();
    let reference = Schema::new(vec![Field::new_struct("attributes", children, false)]);
    let file_children = StructFields::from_iter(
        names
            .iter()
            .step_by(2)
            .map(|name| (name.as_str(), DType::Utf8(Nullability::Nullable))),
    );
    let attributes = DType::Struct(file_children, Nullability::NonNullable);
    let file = DType::Struct(
        StructFields::from_iter([("attributes", attributes)]),
        Nullability::NonNullable,
    );
    let session = VortexSession::empty();
    let arrow = session.arrow();
    bencher
        .with_inputs(|| (&file, &reference, &*arrow))
        .bench_values(|(file, reference, arrow)| {
            calculate_physical_schema(file, reference, arrow)
                .map_err(VortexError::external)
                .vortex_expect("valid nested schema")
        });
}

/// Struct widths for [`scan_one_nested_child`]. A scan of 4,096 children takes longer than the
/// 1 ms that a CodSpeed iteration may take, so it runs only locally.
#[cfg(not(codspeed))]
const SCAN_WIDTHS: &[usize] = &[8, 256, 4096];
#[cfg(codspeed)]
const SCAN_WIDTHS: &[usize] = &[8, 256];

/// Scan one child of a wide struct column from a file that stores every other child of the
/// table's struct, as a table whose files gain attributes over time does. The footer is cached, so
/// each scan opens the file as a new query over warm metadata would.
#[divan::bench(args = SCAN_WIDTHS)]
fn scan_one_nested_child(bencher: Bencher, width: usize) {
    const ROWS: usize = 64;
    const FILE: &str = "wide.vortex";
    // The file's second child, so that reading it by position instead of by name fails.
    const READ_CHILD: usize = 2;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(VortexError::external)
        .vortex_expect("tokio runtime");
    let session = runtime.block_on(async { VortexSession::default().with_tokio() });
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());

    let table_children = (0..width)
        .map(|i| Field::new(format!("attribute.{i}"), DataType::Int32, true))
        .collect::<Fields>();
    let table_schema = Arc::new(Schema::new(vec![Field::new_struct(
        "attributes",
        table_children.clone(),
        false,
    )]));
    let child_values = |child: usize| {
        let first = i32::try_from(child * ROWS).vortex_expect("child values fit in i32");
        let end = i32::try_from((child + 1) * ROWS).vortex_expect("child values fit in i32");
        first..end
    };
    let file_children = table_children
        .iter()
        .step_by(2)
        .cloned()
        .collect::<Fields>();
    let file_columns = (0..width)
        .step_by(2)
        .map(|child| Arc::new(Int32Array::from_iter_values(child_values(child))) as ArrayRef)
        .collect();
    let file_attributes = StructArray::new(file_children.clone(), file_columns, None);
    let file_schema = Arc::new(Schema::new(vec![Field::new_struct(
        "attributes",
        file_children,
        false,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&file_schema), vec![Arc::new(file_attributes)])
        .map_err(VortexError::external)
        .vortex_expect("file batch");
    let file_size = runtime.block_on(async {
        let array = session
            .arrow()
            .from_arrow_record_batch(batch, &file_schema)
            .vortex_expect("vortex array");
        let mut write = ObjectStoreWrite::new(Arc::clone(&store), &Path::from(FILE))
            .await
            .vortex_expect("open writer");
        let summary = session
            .write_options()
            .write(&mut write, array.to_array_stream())
            .await
            .vortex_expect("write file");
        write.shutdown().await.vortex_expect("close writer");
        summary.size()
    });

    let ctx = SessionContext::new();
    let store_url = ObjectStoreUrl::parse("memory://")
        .map_err(VortexError::external)
        .vortex_expect("store url");
    ctx.register_object_store(store_url.as_ref(), store);
    let footers: Arc<FileMetadataCache> = Arc::new(
        DefaultCache::<Path, CachedFileMetadataEntry>::new(64 * 1024 * 1024),
    );
    let attributes: Arc<dyn PhysicalExpr> = Arc::new(df_expr::Column::new("attributes", 0));
    let read = ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        vec![attributes, df_expr::lit(format!("attribute.{READ_CHILD}"))],
        &table_schema,
        Arc::new(ConfigOptions::new()),
    )
    .map_err(VortexError::external)
    .vortex_expect("get_field");
    let projection = ProjectionExprs::from(vec![ProjectionExpr::new(Arc::new(read), "value")]);

    let scan = || async {
        let source = VortexSource::new(
            TableSchema::from(Arc::clone(&table_schema)),
            session.clone(),
        )
        .with_file_metadata_cache(Arc::clone(&footers))
        .try_pushdown_projection(&projection)?
        .vortex_expect("projection accepted");
        let config = FileScanConfigBuilder::new(store_url.clone(), source)
            .with_file(PartitionedFile::new(FILE, file_size))
            .build();
        collect(DataSourceExec::from_data_source(config), ctx.task_ctx()).await
    };

    let values = runtime
        .block_on(scan())
        .map_err(VortexError::external)
        .vortex_expect("warm-up scan")
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .vortex_expect("Int32 values")
                .iter()
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        values,
        child_values(READ_CHILD).map(Some).collect::<Vec<_>>()
    );

    bencher.bench_local(|| {
        runtime
            .block_on(scan())
            .map_err(VortexError::external)
            .vortex_expect("scan")
    });
}
