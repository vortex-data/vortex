// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Genuine Apache DataFusion SQL execution engine over Vortex files with column-scoped
//! `vortex.indexed` full-text search indexes.
//!
//! Zero hardcoded query logic and zero `fts.groups` assumptions:
//! - Every query is parsed from a real SQL string via `SessionContext::sql(sql)` and executed
//!   through DataFusion's logical planner, physical optimizer, `VortexFormat`/`VortexSource`,
//!   and Vortex's `vortex.indexed` + `vortex.zoned.v2` layout readers.
//! - Uses DataFusion's `FileMetadataCache` for Vortex footers ONLY (zero segment/data cache),
//!   and clears `FileMetadataCache` before cold try 0 so every cold run starts 100% cold.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::SchemaRef;
use chrono::{DateTime, Utc};
use datafusion::config::ConfigOptions;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::cache::cache_manager::CacheManagerConfig;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::Partitioning;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result as DFResult;
use datafusion_common::tree_node::{Transformed, TreeNode};
use object_store::ObjectStore;
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::ClientOptions;
use url::Url;
use vortex::VortexSessionDefault;
use vortex::editions::{EditionSessionExt, UNSTABLE};
use vortex::io::session::RuntimeSessionExt;
use vortex::session::VortexSession;
use vortex_datafusion::convert::DefaultExpressionConverter;
use vortex_datafusion::{
    VortexDateTruncAggExec, VortexFormat, VortexFusedSingleAggExec, VortexPartialAggregateExec,
    VortexTableOptions, VortexTopKExec, optimize_vortex_limit,
};

use crate::fts::register_fts_indexes;
use crate::fts_expr::{register_fts_udfs, with_fts_expression_rules};
use crate::s3_io::{CountingObjectStore, IoStats};

/// Default footer tail read size passed to `VortexTableOptions::footer_initial_read_size_bytes`.
pub const DEFAULT_TAIL_READ_BYTES: u64 = 4 * 1024 * 1024 + 512 * 1024;

/// General physical optimizer rule applying Vortex's DataFusion pushdowns:
/// - `VortexDateTruncAggExec` (`GROUP BY date_trunc(...)` + `COUNT(*)` via whole-file stats)
/// - `VortexPartialAggregateExec` (dictionary/constant-aware partial `GROUP BY` on Vortex chunks)
/// - `VortexFusedSingleAggExec` (fused single-column partial aggregate)
/// - `VortexTopKExec` (`ORDER BY col DESC/ASC LIMIT K` via file + zone-map Top-K pruning)
/// - `optimize_vortex_limit` (sequential file groups for small unordered `LIMIT K`)
#[derive(Debug)]
struct VortexHippodromeOptimizerRule;

impl PhysicalOptimizerRule for VortexHippodromeOptimizerRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_up(|node| {
                if let Some(agg) = node.downcast_ref::<AggregateExec>() {
                    if let Some(fused) = VortexDateTruncAggExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexPartialAggregateExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    if let Some(fused) = VortexFusedSingleAggExec::try_from_aggregate(agg)? {
                        return Ok(Transformed::yes(fused));
                    }
                    // When num_files < target_partitions, EnforceDistribution inserts
                    // `RepartitionExec(RoundRobinBatch)` between Partial `AggregateExec` and
                    // `DataSourceExec`. Unwrap it so Vortex's file-stats / dict-aware partial
                    // aggregate runs directly on the Vortex scan, then preserve output partitioning.
                    if let Some(repart) = agg.input().downcast_ref::<RepartitionExec>()
                        && matches!(repart.partitioning(), Partitioning::RoundRobinBatch(_))
                    {
                        let direct = Arc::clone(&node).replace_children(
                            vec![Arc::clone(repart.input())],
                            datafusion::physical_plan::ReplaceChildrenOptions::new(
                                datafusion::physical_plan::ChildrenPropertiesMode::Recompute,
                            ),
                        )?;
                        if let Some(direct_agg) = direct.downcast_ref::<AggregateExec>() {
                            let fused = if let Some(f) =
                                VortexDateTruncAggExec::try_from_aggregate(direct_agg)?
                            {
                                Some(f)
                            } else if let Some(f) =
                                VortexPartialAggregateExec::try_from_aggregate(direct_agg)?
                            {
                                Some(f)
                            } else {
                                VortexFusedSingleAggExec::try_from_aggregate(direct_agg)?
                            };
                            if let Some(fused) = fused {
                                let wrapped: Arc<dyn ExecutionPlan> = Arc::new(
                                    RepartitionExec::try_new(fused, repart.partitioning().clone())?,
                                );
                                return Ok(Transformed::yes(wrapped));
                            }
                        }
                    }
                }
                if let Some(topk) = VortexTopKExec::try_from_plan(&node)? {
                    return Ok(Transformed::yes(topk));
                }
                if let Some(limited) = optimize_vortex_limit(&node)? {
                    return Ok(Transformed::yes(limited));
                }
                if let Some(sort) = node.downcast_ref::<SortExec>()
                    && let Some(updated) = VortexFusedSingleAggExec::try_push_top_k(sort)?
                {
                    return Ok(Transformed::yes(updated));
                }
                Ok(Transformed::no(node))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "vortex_hippodrome_pushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Build an `(object_store_url, raw_object_store, listing_table_url)` tuple for DataFusion.
fn build_df_object_store(uri: &str) -> Result<(Url, Arc<dyn ObjectStore>, String)> {
    if uri.starts_with("s3://") {
        let url = Url::parse(uri).with_context(|| format!("invalid s3 uri: {uri}"))?;
        let bucket = url
            .host_str()
            .ok_or_else(|| anyhow::anyhow!("missing bucket in {uri}"))?;
        let prefix = url.path().trim_matches('/');
        let client_opts = ClientOptions::new()
            .with_pool_max_idle_per_host(128)
            .with_timeout(std::time::Duration::from_secs(60));
        let mut builder = AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .with_client_options(client_opts);
        if std::env::var("AWS_REGION").is_err() && std::env::var("AWS_DEFAULT_REGION").is_err() {
            builder = builder.with_region("us-east-1");
        }
        let store = builder
            .build()
            .with_context(|| format!("build AmazonS3 store for bucket {bucket}"))?;
        let store_url = Url::parse(&format!("s3://{bucket}"))?;
        let listing_url = if prefix.is_empty() {
            format!("s3://{bucket}/")
        } else {
            format!("s3://{bucket}/{prefix}/")
        };
        Ok((store_url, Arc::new(store), listing_url))
    } else {
        let path_str = uri.strip_prefix("file://").unwrap_or(uri);
        let abs = Path::new(path_str)
            .canonicalize()
            .with_context(|| format!("canonicalize local store path {path_str}"))?;
        let abs_str = abs.to_string_lossy();
        let store_url = Url::parse("file://")?;
        let listing_url = format!("file://{}/", abs_str.trim_end_matches('/'));
        Ok((store_url, Arc::new(LocalFileSystem::new()), listing_url))
    }
}

/// Genuine DataFusion SQL query engine registered over a Vortex `ListingTable` (`otel_logs`).
pub struct SqlEngine {
    pub ctx: SessionContext,
    pub stats: Arc<IoStats>,
}

impl SqlEngine {
    /// Construct a fresh DataFusion `SessionContext` wired with:
    /// - `VortexSession` (`UNSTABLE` + column-scoped `vortex.indexed` FTS indexes)
    /// - `VortexFormat` (`scan_v2 = true`, `predicate_pushdown = true`, FTS expression converter)
    /// - `CountingObjectStore` on `RuntimeEnv`
    /// - `VortexHippodromeOptimizerRule`
    /// - All 8 FTS SQL UDFs (`sb_term`, `sb_all`, `sb_any`, `sb_phrase`, `sb_prefix`, `sb_suffix`,
    ///   `sb_infix`, `sb_token_re`)
    /// - Table `otel_logs` pointing at `store_uri`
    ///
    /// Schema is inferred using a separate throwaway context (or cleared from `FileMetadataCache`)
    /// so Try 0 starts with an **100% empty footer cache**!
    pub async fn try_new(store_uri: &str, tail_read_bytes: u64) -> Result<Self> {
        let session = VortexSession::default().with_tokio();
        session.enable_edition(UNSTABLE)?;
        register_fts_indexes(&session);

        let (store_url, raw_store, listing_url_str) = build_df_object_store(store_uri)?;
        let stats = Arc::new(IoStats::default());
        let counting_store: Arc<dyn ObjectStore> =
            Arc::new(CountingObjectStore::new(Arc::clone(&raw_store), Arc::clone(&stats)));

        let mut vx_opts = VortexTableOptions::default();
        vx_opts.scan_v2 = true;
        vx_opts.predicate_pushdown = true;
        vx_opts.projection_pushdown = true;
        vx_opts.footer_initial_read_size_bytes = tail_read_bytes as usize;

        let expr_converter = Arc::new(with_fts_expression_rules(
            DefaultExpressionConverter::new(session.clone()),
        ));
        let format = Arc::new(
            VortexFormat::new_with_options(session.clone(), vx_opts)
                .with_expression_converter(expr_converter),
        );

        let table_url = ListingTableUrl::parse(&listing_url_str)?;
        let listing_options = ListingOptions::new(format).with_file_extension(".vortex");

        // Discover table schema once via an uncounted throwaway context so the timed context's
        // `FileMetadataCache` starts 100% empty for cold try 0!
        let schema: SchemaRef = {
            let probe_rt = RuntimeEnvBuilder::new().build_arc()?;
            probe_rt.register_object_store(&store_url, raw_store);
            let probe_state = SessionStateBuilder::new()
                .with_default_features()
                .with_runtime_env(probe_rt)
                .build();
            let probe_cfg = ListingTableConfig::new(table_url.clone())
                .with_listing_options(listing_options.clone())
                .infer_schema(&probe_state)
                .await?;
            probe_cfg
                .file_schema
                .ok_or_else(|| anyhow::anyhow!("failed to infer schema for {listing_url_str}"))?
        };

        // Build the timed SessionContext with CountingObjectStore + VortexHippodromeOptimizerRule.
        // Raise DataFusion's `FileMetadataCache` limit from 50 MiB -> 512 MiB so all 30 Vortex
        // footers stay cached on hot tries (still ZERO data/index segments cached!).
        let cache_cfg = CacheManagerConfig::default().with_metadata_cache_limit(512 * 1024 * 1024);
        let runtime_env = RuntimeEnvBuilder::new()
            .with_cache_manager(cache_cfg)
            .build_arc()?;
        runtime_env.register_object_store(&store_url, counting_store);

        let target_partitions = std::thread::available_parallelism()
            .map(|n| n.get() * 2)
            .unwrap_or(32)
            .max(32);
        let df_config = SessionConfig::new()
            .with_target_partitions(target_partitions)
            .with_repartition_aggregations(true)
            .with_repartition_file_scans(false)
            .with_collect_statistics(false);

        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_config(df_config)
            .with_runtime_env(runtime_env)
            .with_physical_optimizer_rule(Arc::new(VortexHippodromeOptimizerRule))
            .build();
        let ctx = SessionContext::new_with_state(state);
        register_fts_udfs(&ctx);

        let table_cfg = ListingTableConfig::new(table_url)
            .with_listing_options(listing_options)
            .with_schema(schema);
        let table = ListingTable::try_new(table_cfg)?;
        ctx.register_table("otel_logs", Arc::new(table))?;

        stats.reset();
        Ok(Self { ctx, stats })
    }

    /// Execute any SQL query string through DataFusion and collect all resulting `RecordBatch`es.
    pub async fn execute_sql(&self, sql: &str) -> Result<Vec<RecordBatch>> {
        let df = self
            .ctx
            .sql(sql)
            .await
            .with_context(|| format!("plan SQL: {sql}"))?;
        let batches = df
            .collect()
            .await
            .with_context(|| format!("execute SQL: {sql}"))?;
        Ok(batches)
    }

    /// Return the formatted physical plan (`EXPLAIN`) for any SQL query.
    pub async fn explain_sql(&self, sql: &str) -> Result<String> {
        let df = self
            .ctx
            .sql(&format!("EXPLAIN {sql}"))
            .await
            .with_context(|| format!("explain SQL: {sql}"))?;
        let batches = df.collect().await?;
        let mut out = String::new();
        for batch in &batches {
            let plan_types = batch.column(0).as_string::<i32>();
            let plans = batch.column(1).as_string::<i32>();
            for r in 0..batch.num_rows() {
                out.push_str(plan_types.value(r));
                out.push_str(":\n");
                out.push_str(plans.value(r));
                out.push('\n');
            }
        }
        Ok(out)
    }
}

/// Format an epoch-nanosecond UTC timestamp to match DuckDB / SearchBench log format.
pub fn format_timestamp_ns(ts_ns: i64) -> String {
    let secs = ts_ns.div_euclid(1_000_000_000);
    let nsec = ts_ns.rem_euclid(1_000_000_000) as u32;
    let dt = DateTime::<Utc>::from_timestamp(secs, nsec).unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    if nsec == 0 {
        dt.format("%Y-%m-%d %H:%M:%S+00:00").to_string()
    } else {
        let frac = format!("{nsec:09}");
        let trimmed = frac.trim_end_matches('0');
        format!("{}.{trimmed}+00:00", dt.format("%Y-%m-%d %H:%M:%S"))
    }
}

fn format_arrow_value(col: &dyn Array, row: usize) -> String {
    if col.is_null(row) {
        return "NULL".to_owned();
    }
    if let Some(a) = col.as_primitive_opt::<TimestampNanosecondType>() {
        return format_timestamp_ns(a.value(row));
    }
    if let Some(a) = col.as_primitive_opt::<TimestampMicrosecondType>() {
        return format_timestamp_ns(a.value(row).saturating_mul(1_000));
    }
    if let Some(a) = col.as_primitive_opt::<TimestampMillisecondType>() {
        return format_timestamp_ns(a.value(row).saturating_mul(1_000_000));
    }
    if let Some(a) = col.as_primitive_opt::<TimestampSecondType>() {
        return format_timestamp_ns(a.value(row).saturating_mul(1_000_000_000));
    }
    if let Some(a) = col.as_string_opt::<i32>() {
        return a.value(row).replace('\t', "\\t").replace('\n', "\\n");
    }
    if let Some(a) = col.as_string_view_opt() {
        return a.value(row).replace('\t', "\\t").replace('\n', "\\n");
    }
    if let Some(a) = col.as_string_opt::<i64>() {
        return a.value(row).replace('\t', "\\t").replace('\n', "\\n");
    }
    if let Some(a) = col.as_primitive_opt::<Int64Type>() {
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_primitive_opt::<UInt64Type>() {
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_primitive_opt::<Int32Type>() {
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_primitive_opt::<UInt32Type>() {
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_primitive_opt::<UInt8Type>() {
        return a.value(row).to_string();
    }
    datafusion_common::arrow::util::display::array_value_to_string(col, row)
        .unwrap_or_else(|_| "<err>".to_owned())
}

/// Format DataFusion `RecordBatch`es into the SearchBench TSV result block.
pub fn format_batches_log_block(qid: u32, batches: &[RecordBatch]) -> (usize, String) {
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let mut s = format!("===== Q{qid} (rows: {total_rows}) =====\n----- result -----\n");
    for batch in batches {
        let ncols = batch.num_columns();
        for r in 0..batch.num_rows() {
            for c in 0..ncols {
                if c > 0 {
                    s.push('\t');
                }
                s.push_str(&format_arrow_value(batch.column(c).as_ref(), r));
            }
            s.push('\n');
        }
    }
    (total_rows, s)
}

/// One benchmark SQL query entry (pure SQL string + benchmark ID/category metadata).
#[derive(Clone, Copy, Debug)]
pub struct SqlQuery {
    pub id: u32,
    pub category: &'static str,
    pub sql: &'static str,
}

/// All 57 common Hippodrome queries expressed purely as standard SQL strings!
pub fn all_57_queries() -> Vec<SqlQuery> {
    vec![
        // Count (28 queries: Q01-Q12, Q14-Q21, Q25-Q32)
        SqlQuery {
            id: 1,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_term("Body", 'error')"#,
        },
        SqlQuery {
            id: 2,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_term("Body", 'payment')"#,
        },
        SqlQuery {
            id: 3,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_all("Body", 'failed', 'order')"#,
        },
        SqlQuery {
            id: 4,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_all("Body", 'failed', 'charge', 'card', 'cache')"#,
        },
        SqlQuery {
            id: 5,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_all("Body", 'failed', 'send', 'order', 'confirmation', 'email', 'service', 'expected', 'post')"#,
        },
        SqlQuery {
            id: 6,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_any("Body", 'error', 'failed')"#,
        },
        SqlQuery {
            id: 7,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_any("Body", 'connection', 'request', 'conversion', 'post')"#,
        },
        SqlQuery {
            id: 8,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_any("Body", 'payment', 'exception', 'refused', 'send', 'confirmation', 'email', 'expected', 'deadline')"#,
        },
        SqlQuery {
            id: 9,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE (sb_all("Body", 'error', 'failed') OR sb_all("Body", 'error', 'charge') OR sb_all("Body", 'error', 'cache') OR sb_all("Body", 'failed', 'charge') OR sb_all("Body", 'failed', 'cache') OR sb_all("Body", 'charge', 'cache'))"#,
        },
        SqlQuery {
            id: 10,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_phrase("Body", 'place order')"#,
        },
        SqlQuery {
            id: 11,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_phrase("Body", 'failed to place order')"#,
        },
        SqlQuery {
            id: 12,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_phrase("Body", 'post to email service expected 200 got 500')"#,
        },
        SqlQuery {
            id: 14,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_phrase("Body", 'failed to place order') OR sb_term("Body", 'charge')"#,
        },
        SqlQuery {
            id: 15,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_phrase("Body", 'failed to place order') AND sb_term("Body", 'charge')"#,
        },
        SqlQuery {
            id: 16,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'charg')"#,
        },
        SqlQuery {
            id: 17,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'ord')"#,
        },
        SqlQuery {
            id: 18,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'conn')"#,
        },
        SqlQuery {
            id: 19,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_token_re("Body", 'c[a-z0-9]che')"#,
        },
        SqlQuery {
            id: 20,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'conn')"#,
        },
        SqlQuery {
            id: 21,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'charg')"#,
        },
        SqlQuery {
            id: 25,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_prefix("Body", 'conn')"#,
        },
        SqlQuery {
            id: 26,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_suffix("Body", 'tion')"#,
        },
        SqlQuery {
            id: 27,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_infix("Body", 'nnec')"#,
        },
        SqlQuery {
            id: 28,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_term("Body", 'error') AND NOT sb_term("Body", 'cache')"#,
        },
        SqlQuery {
            id: 29,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE sb_any("Body", 'error', 'failed') AND NOT sb_term("Body", 'charge')"#,
        },
        SqlQuery {
            id: 30,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_term("Body", 'error')"#,
        },
        SqlQuery {
            id: 31,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND "ServiceName" = 'frontend' AND sb_term("Body", 'failed')"#,
        },
        SqlQuery {
            id: 32,
            category: "count",
            sql: r#"SELECT count(*) FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_any("Body", 'payment', 'exception', 'refused', 'send', 'confirmation', 'email', 'expected', 'deadline')"#,
        },
        // Group By (13 queries: Q54-Q58, Q60-Q67)
        SqlQuery {
            id: 54,
            category: "group_by",
            sql: r#"SELECT "SeverityText", count(*) AS cnt FROM otel_logs WHERE sb_any("Body", 'error', 'failed') GROUP BY "SeverityText" ORDER BY cnt DESC"#,
        },
        SqlQuery {
            id: 55,
            category: "group_by",
            sql: r#"SELECT "SeverityText", count(*) AS cnt FROM otel_logs WHERE sb_term("Body", 'charge') GROUP BY "SeverityText" ORDER BY cnt DESC"#,
        },
        SqlQuery {
            id: 56,
            category: "group_by",
            sql: r#"SELECT "SeverityText", count(*) AS cnt FROM otel_logs WHERE sb_all("Body", 'failed', 'order') GROUP BY "SeverityText""#,
        },
        SqlQuery {
            id: 57,
            category: "group_by",
            sql: r#"SELECT "ScopeName", count(*) AS cnt FROM otel_logs WHERE sb_any("Body", 'error', 'failed') GROUP BY "ScopeName" ORDER BY cnt DESC LIMIT 20"#,
        },
        SqlQuery {
            id: 58,
            category: "group_by",
            sql: r#"SELECT "ScopeName", count(*) AS cnt FROM otel_logs WHERE sb_prefix("Body", 'charg') GROUP BY "ScopeName" ORDER BY cnt DESC LIMIT 20"#,
        },
        SqlQuery {
            id: 60,
            category: "group_by",
            sql: r#"SELECT "ScopeName", count(*) AS cnt FROM otel_logs WHERE sb_any("Body", 'error', 'failed') GROUP BY "ScopeName""#,
        },
        SqlQuery {
            id: 61,
            category: "group_by",
            sql: r#"SELECT date_trunc('minute', "Timestamp") AS m, count(*) AS cnt FROM otel_logs WHERE sb_term("Body", 'error') GROUP BY m ORDER BY m"#,
        },
        SqlQuery {
            id: 62,
            category: "group_by",
            sql: r#"SELECT date_trunc('minute', "Timestamp") AS m, count(*) AS cnt FROM otel_logs WHERE sb_all("Body", 'failed', 'order') GROUP BY m ORDER BY m"#,
        },
        SqlQuery {
            id: 63,
            category: "group_by",
            sql: r#"SELECT date_trunc('minute', "Timestamp") AS m, count(*) AS cnt FROM otel_logs WHERE sb_phrase("Body", 'failed to place order') GROUP BY m ORDER BY m"#,
        },
        SqlQuery {
            id: 64,
            category: "group_by",
            sql: r#"SELECT date_trunc('minute', "Timestamp") AS m, count(*) AS cnt FROM otel_logs WHERE sb_any("Body", 'error', 'failed', 'charge') GROUP BY m ORDER BY m"#,
        },
        SqlQuery {
            id: 65,
            category: "group_by",
            sql: r#"SELECT date_trunc('minute', "Timestamp") AS m, count(*) AS cnt FROM otel_logs WHERE sb_term("Body", 'error') GROUP BY m"#,
        },
        SqlQuery {
            id: 66,
            category: "group_by",
            sql: r#"SELECT "SeverityText", count(*) AS cnt FROM otel_logs WHERE "ServiceName" = 'frontend' AND sb_term("Body", 'failed') GROUP BY "SeverityText" ORDER BY cnt DESC"#,
        },
        SqlQuery {
            id: 67,
            category: "group_by",
            sql: r#"SELECT "SeverityText", "ScopeName", count(*) AS cnt FROM otel_logs WHERE sb_any("Body", 'error', 'failed') GROUP BY "SeverityText", "ScopeName" ORDER BY cnt DESC LIMIT 20"#,
        },
        // Recent Ordered (8 queries: Q68-Q75)
        SqlQuery {
            id: 68,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'checkout' AND sb_all("Body", 'failed', 'order') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 69,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "SeverityNumber" >= 13 AND sb_any("Body", 'error', 'failed', 'charge') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 70,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_term("Body", 'error') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 71,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_phrase("Body", 'failed to place order') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 72,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'payment' AND sb_term("Body", 'charge') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 73,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'cart' ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 74,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_prefix("Body", 'charg') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        SqlQuery {
            id: 75,
            category: "recent_ordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND sb_any("Body", 'connection', 'request', 'conversion') ORDER BY "Timestamp" DESC LIMIT 100"#,
        },
        // Recent Unordered (8 queries: Q76-Q83)
        SqlQuery {
            id: 76,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'checkout' AND sb_all("Body", 'failed', 'order') LIMIT 100"#,
        },
        SqlQuery {
            id: 77,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "SeverityNumber" >= 13 AND sb_any("Body", 'error', 'failed', 'charge') LIMIT 100"#,
        },
        SqlQuery {
            id: 78,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_term("Body", 'error') LIMIT 100"#,
        },
        SqlQuery {
            id: 79,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_phrase("Body", 'failed to place order') LIMIT 100"#,
        },
        SqlQuery {
            id: 80,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'payment' AND sb_term("Body", 'charge') LIMIT 100"#,
        },
        SqlQuery {
            id: 81,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND "ServiceName" = 'cart' LIMIT 100"#,
        },
        SqlQuery {
            id: 82,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 06:00:00+00:00' AND sb_prefix("Body", 'charg') LIMIT 100"#,
        },
        SqlQuery {
            id: 83,
            category: "recent_unordered",
            sql: r#"SELECT "Timestamp", "ServiceName", "SeverityText", "Body" FROM otel_logs WHERE "Timestamp" >= '2025-09-23 00:00:00+00:00' AND "Timestamp" <= '2025-09-23 00:30:00+00:00' AND sb_any("Body", 'connection', 'request', 'conversion') LIMIT 100"#,
        },
    ]
}
