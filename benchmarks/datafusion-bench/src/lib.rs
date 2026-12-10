// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

pub mod metrics;
pub mod tracer;
pub mod variant;

use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::common::tree_node::TreeNode;
use datafusion::config::ConfigOptions;
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::file_format::csv::CsvFormat;
use datafusion::datasource::file_format::parquet::ParquetFormat;
use datafusion::datasource::provider::DefaultTableFactory;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::cache::cache_manager::CacheManagerConfig;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::prelude::SessionConfig;
use datafusion::prelude::SessionContext;
use datafusion_common::GetExt;
use datafusion_common::Result as DFResult;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use object_store::ObjectStore;
use object_store::aws::AmazonS3Builder;
use object_store::gcp::GoogleCloudStorageBuilder;
use object_store::local::LocalFileSystem;
use url::Url;
use vortex_bench::Format;
use vortex_bench::SESSION;
use vortex_datafusion::VortexDistinctCountExec;
use vortex_datafusion::VortexFormat;
use vortex_datafusion::VortexFormatFactory;
use vortex_datafusion::VortexFusedDistinctExec;
use vortex_datafusion::VortexFusedSingleAggExec;
use vortex_datafusion::VortexPartialAggregateExec;
use vortex_datafusion::VortexTableOptions;
use vortex_datafusion::VortexTopKLateMaterializationExec;

/// Physical optimizer rule that fuses supported `Partial` `AggregateExec` nodes directly above a
/// Vortex V2 `DataSourceExec` into a dictionary-aware [`VortexPartialAggregateExec`].
#[derive(Debug)]
struct VortexAggregatePushdown;

impl PhysicalOptimizerRule for VortexAggregatePushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if std::env::var_os("VORTEX_DISABLE_AGG_PUSHDOWN").is_some() {
            return Ok(plan);
        }
        Ok(plan
            .transform_up(|node| {
                if let Some(agg) = node.downcast_ref::<AggregateExec>() {
                    if let Some(fused) = VortexPartialAggregateExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexFusedDistinctExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexFusedSingleAggExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexDistinctCountExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                }
                if std::env::var_os("VORTEX_DISABLE_TOPK_LATE_MAT").is_none() {
                    if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>()
                        && let Some(fused) =
                            VortexTopKLateMaterializationExec::try_from_sort_merge(merge)?
                    {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(sort) = node.downcast_ref::<SortExec>()
                        && let Some(fused) =
                            VortexTopKLateMaterializationExec::try_from_sort(sort)?
                    {
                        return Ok(Transformed::yes(fused));
                    }
                }
                if let Some(sort) = node.downcast_ref::<SortExec>()
                    && let Some(pushed) = VortexFusedSingleAggExec::try_push_top_k(sort)?
                {
                    return Ok(Transformed::yes(pushed));
                }
                Ok(Transformed::no(node))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "vortex_aggregate_pushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The file metadata cache budget, large enough to hold the footers of every benchmark dataset.
///
/// DataFusion's default of 50 MiB is smaller than the footers of some datasets, for example
/// ClickBench written with inline array nodes and the unstable encodings. Queries visit files in
/// the same order, so the LRU cache then evicts each footer before it is used again, and every
/// query parses all the footers again. The benchmarks would then measure footer parsing instead
/// of the scan.
const METADATA_CACHE_LIMIT: usize = 100 * 1024 * 1024;

#[expect(clippy::expect_used)]
pub fn get_session_context() -> SessionContext {
    let mut rt_builder = RuntimeEnvBuilder::new();

    rt_builder = rt_builder.with_cache_manager(
        CacheManagerConfig::default().with_metadata_cache_limit(METADATA_CACHE_LIMIT),
    );

    let rt = rt_builder
        .build_arc()
        .expect("could not build runtime environment");

    let factory = VortexFormatFactory::new().with_options(vortex_table_options());

    let mut session_state_builder = SessionStateBuilder::new()
        .with_config(SessionConfig::from_env().expect("shouldn't fail"))
        .with_runtime_env(rt)
        .with_default_features()
        .with_physical_optimizer_rule(Arc::new(VortexAggregatePushdown));

    if let Some(table_factories) = session_state_builder.table_factories() {
        table_factories.insert(
            GetExt::get_ext(&factory).to_uppercase(), // Has to be uppercase
            Arc::new(DefaultTableFactory::new()),
        );
    }

    if let Some(file_formats) = session_state_builder.file_formats() {
        file_formats.push(Arc::new(factory));
    }

    let session = SessionContext::new_with_state(session_state_builder.build());
    variant::register_variant_functions(&session);
    session
}

pub fn make_object_store(
    session: &SessionContext,
    source: &Url,
) -> anyhow::Result<Arc<dyn ObjectStore>> {
    match source.scheme() {
        "s3" => {
            let bucket_name = &source[url::Position::BeforeHost..url::Position::AfterHost];
            let s3 = Arc::new(
                AmazonS3Builder::from_env()
                    .with_bucket_name(bucket_name)
                    .build()?,
            );
            session.register_object_store(
                &Url::parse(&format!("s3://{bucket_name}/"))?,
                Arc::<object_store::aws::AmazonS3>::clone(&s3),
            );
            Ok(s3)
        }
        "gs" => {
            let bucket_name = &source[url::Position::BeforeHost..url::Position::AfterHost];
            let gcs = Arc::new(
                GoogleCloudStorageBuilder::from_env()
                    .with_bucket_name(bucket_name)
                    .build()?,
            );
            session.register_object_store(
                &Url::parse(&format!("gs://{bucket_name}/"))?,
                Arc::<object_store::gcp::GoogleCloudStorage>::clone(&gcs),
            );
            Ok(gcs)
        }
        _ => {
            let fs = Arc::new(LocalFileSystem::default());
            session
                .register_object_store(&Url::parse("file:/")?, Arc::<LocalFileSystem>::clone(&fs));
            Ok(fs)
        }
    }
}

pub fn format_to_df_format(format: Format, scan_v2: bool) -> anyhow::Result<Arc<dyn FileFormat>> {
    let mut options = vortex_table_options();
    options.scan_v2 = scan_v2;
    Ok(match format {
        Format::Csv => Arc::new(CsvFormat::default()) as _,
        Format::Parquet => Arc::new(ParquetFormat::new()),
        Format::OnDiskVortex | Format::VortexCompact | Format::VortexSpatialNative => {
            Arc::new(VortexFormat::new_with_options(SESSION.clone(), options))
        }
        Format::ArrowIpc | Format::OnDiskDuckDB | Format::Lance | Format::LitData => {
            anyhow::bail!("Format {format} cannot be turned into a DataFusion `FileFormat`")
        }
    })
}

fn vortex_table_options() -> VortexTableOptions {
    let mut opts = VortexTableOptions::default();

    opts.predicate_pushdown = true;
    opts.projection_pushdown = true;

    opts
}
