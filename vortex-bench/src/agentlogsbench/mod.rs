// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [AgentLogsBench](https://velodb.github.io/agentlogsbench/): AI agent observability search and
//! analytics over a single `agent_observations` table with 22 promoted columns and a dynamic
//! `payload` Variant column.

mod data;

use std::fs;
use std::path::PathBuf;

use futures::StreamExt;
use futures::TryStreamExt;
use serde::Deserialize;
use tracing::info;
use url::Url;
use vortex::utils::parallelism::get_available_parallelism;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Engine;
use crate::TableSpec;
use crate::idempotent;
use crate::jsonbench::Shredding;
use crate::utils::file::resolve_data_url;
use crate::workspace_root;

#[derive(Debug, Deserialize)]
struct QueryContext {
    tenant: String,
    app: String,
    trace_id: String,
    release_ring: String,
    customer_tier: String,
    traffic_cluster: String,
    request_key: String,
    workflow_variant: String,
    start_date: String,
    end_date: String,
}

/// AgentLogsBench over `agent_observations`.
pub struct AgentLogsBenchBenchmark {
    data_url: Url,
    input_dir: PathBuf,
    scale_factor: String,
    shredding: Shredding,
}

impl AgentLogsBenchBenchmark {
    pub fn new(
        scale_factor: String,
        shredding: Shredding,
        input_dir: Option<String>,
        remote_data_dir: Option<String>,
    ) -> anyhow::Result<Self> {
        let data_url = resolve_data_url(
            remote_data_dir.as_deref(),
            &format!("agentlogsbench/{scale_factor}-{shredding}"),
        )?;
        let input_dir = input_dir
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(format!("/private/tmp/agentlogsbench-{scale_factor}")));
        Ok(Self {
            data_url,
            input_dir,
            scale_factor,
            shredding,
        })
    }

    fn parquet_dir(&self) -> anyhow::Result<PathBuf> {
        self.data_url
            .join("parquet/")?
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("failed to convert data URL to filesystem path"))
    }

    fn load_query_context(&self) -> anyhow::Result<QueryContext> {
        let candidates = [
            self.input_dir.join("query_context.json"),
            self.data_url
                .to_file_path()
                .map(|p| p.join("query_context.json"))
                .unwrap_or_default(),
        ];
        for path in candidates {
            if path.exists() {
                let text = fs::read_to_string(&path)?;
                return Ok(serde_json::from_str(&text)?);
            }
        }
        anyhow::bail!(
            "missing query_context.json in {}",
            self.input_dir.display()
        )
    }

    fn load_queries(&self, engine_name: &str) -> anyhow::Result<Vec<(usize, String)>> {
        let ctx = self.load_query_context()?;
        let queries_file = workspace_root()
            .join("vortex-bench")
            .join("sql")
            .join("agentlogsbench")
            .join(engine_name)
            .with_extension("sql");
        let contents = fs::read_to_string(queries_file)?;
        Ok(contents
            .split_terminator(';')
            .map(str::trim)
            .filter(|stmt| !stmt.is_empty())
            .enumerate()
            .map(|(idx, stmt)| {
                let rendered = stmt
                    .replace("__START_DATE__", &ctx.start_date)
                    .replace("__END_DATE__", &ctx.end_date)
                    .replace("__TENANT__", &ctx.tenant)
                    .replace("__APP__", &ctx.app)
                    .replace("__TRACE_ID__", &ctx.trace_id)
                    .replace("__RELEASE_RING__", &ctx.release_ring)
                    .replace("__CUSTOMER_TIER__", &ctx.customer_tier)
                    .replace("__TRAFFIC_CLUSTER__", &ctx.traffic_cluster)
                    .replace("__REQUEST_KEY__", &ctx.request_key)
                    .replace("__WORKFLOW_VARIANT__", &ctx.workflow_variant);
                (idx + 1, rendered)
            })
            .collect())
    }
}

#[async_trait::async_trait]
impl Benchmark for AgentLogsBenchBenchmark {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/agentlogsbench/datafusion.sql"
    }

    fn queries(&self) -> anyhow::Result<Vec<(usize, String)>> {
        self.queries_for_engine(Engine::DataFusion)
    }

    fn queries_for_engine(&self, engine: Engine) -> anyhow::Result<Vec<(usize, String)>> {
        match engine {
            Engine::DataFusion => self.load_queries("datafusion"),
            Engine::DuckDB | Engine::Vortex => {
                anyhow::bail!("agentlogsbench has no queries for the {engine} engine")
            }
        }
    }

    async fn generate_base_data(&self) -> anyhow::Result<()> {
        if self.data_url.scheme() != "file" {
            return Ok(());
        }

        let parquet_dir = self.parquet_dir()?;
        fs::create_dir_all(&parquet_dir)?;

        let mut inputs: Vec<PathBuf> = fs::read_dir(&self.input_dir)?
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .map(|e| e.path())
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.ends_with(".ndjson") || name.ends_with(".ndjson.gz")
            })
            .collect();
        inputs.sort();
        anyhow::ensure!(
            !inputs.is_empty(),
            "no .ndjson or .ndjson.gz shards found in {}",
            self.input_dir.display()
        );

        let missing: Vec<(PathBuf, PathBuf)> = inputs
            .into_iter()
            .enumerate()
            .map(|(i, src)| {
                let dst = parquet_dir.join(format!("agent_observations_{:04}.parquet", i + 1));
                (src, dst)
            })
            .filter(|(_, dst)| !dst.exists())
            .collect();

        if missing.is_empty() {
            return Ok(());
        }

        let concurrency = get_available_parallelism().unwrap_or(1);
        info!(
            "Converting {} AgentLogsBench NDJSON shards to Parquet with concurrency={concurrency}",
            missing.len()
        );
        futures::stream::iter(missing)
            .map(|(src, dst)| {
                tokio::task::spawn_blocking(move || {
                    idempotent(&dst, |tmp_path| {
                        info!("Converting {} to Parquet Variant", src.display());
                        data::convert_ndjson_to_parquet(&src, tmp_path)
                    })
                })
            })
            .buffer_unordered(concurrency)
            .map(|joined| joined?)
            .try_collect::<Vec<_>>()
            .await?;

        Ok(())
    }

    fn dataset(&self) -> BenchmarkDataset {
        BenchmarkDataset::AgentLogsBench {
            scale_factor: self.scale_factor.clone(),
            shredding: self.shredding,
        }
    }

    fn dataset_name(&self) -> &str {
        "agentlogsbench"
    }

    fn dataset_display(&self) -> String {
        format!(
            "agentlogsbench(sf={}, shredding={})",
            self.scale_factor, self.shredding
        )
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        vec![TableSpec::new("agent_observations", None)]
    }
}
