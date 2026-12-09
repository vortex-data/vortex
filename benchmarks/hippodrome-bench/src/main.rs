// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod fts;
mod fts_expr;
mod ingest;
mod queries;
mod s3_io;

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

use crate::queries::{
    DEFAULT_TAIL_READ_BYTES, SqlEngine, all_57_queries, format_batches_log_block,
};
use crate::s3_io::IoSnapshot;

#[derive(Parser, Debug)]
#[command(
    name = "vortex-hippodrome",
    about = "Vortex + DataFusion SearchBench / Hippodrome 1B S3 benchmark"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Ingest a sorted OTel Parquet file into 1-minute `.vortex` files with column-scoped FTS
    /// `vortex.indexed` on `Body`.
    Ingest {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: String,
        #[arg(long, default_value = "/tmp/vortex-hippodrome-work")]
        work_dir: PathBuf,
        #[arg(long)]
        report_json: Option<PathBuf>,
    },
    /// Execute an arbitrary SQL query string via DataFusion + Vortex (`otel_logs` table).
    Sql {
        #[arg(long)]
        store: String,
        #[arg(long)]
        sql: String,
        #[arg(long, default_value_t = false)]
        explain: bool,
        #[arg(long, default_value_t = DEFAULT_TAIL_READ_BYTES)]
        tail_bytes: u64,
    },
    /// Run a single benchmark query for N tries in a fresh process (cold try 1, hot tries 2..N).
    RunQuery {
        #[arg(long)]
        store: String,
        #[arg(long)]
        query: u32,
        #[arg(long, default_value_t = 3)]
        tries: usize,
        #[arg(long, default_value_t = DEFAULT_TAIL_READ_BYTES)]
        tail_bytes: u64,
        #[arg(long, default_value_t = false)]
        explain: bool,
    },
    /// Run all 57 Hippodrome queries, spawning a fresh process (+ optional drop_caches) per query.
    Bench {
        #[arg(long)]
        store: String,
        #[arg(long, default_value_t = 3)]
        tries: usize,
        #[arg(long, default_value_t = false)]
        drop_caches: bool,
        #[arg(long, default_value_t = DEFAULT_TAIL_READ_BYTES)]
        tail_bytes: u64,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        out_log: Option<PathBuf>,
        /// Optional comma-separated query IDs (e.g. "1,2,68"). Defaults to all 57.
        #[arg(long)]
        queries: Option<String>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct QueryRunRecord {
    query_id: u32,
    category: String,
    tries_ms: Vec<f64>,
    cold_ms: f64,
    hot_ms: f64,
    cold_io: IoSnapshot,
    hot_io: IoSnapshot,
    row_count: usize,
    result_log_block: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BenchSummary {
    store: String,
    tries: usize,
    drop_caches: bool,
    tail_bytes: u64,
    num_queries: usize,
    cold_geomean_ms: f64,
    hot_geomean_ms: f64,
    total_cold_gets: u64,
    total_cold_bytes: u64,
    total_hot_gets: u64,
    total_hot_bytes: u64,
    category_geomeans: Vec<CategorySummary>,
    queries: Vec<QueryRunRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CategorySummary {
    category: String,
    count: usize,
    cold_geomean_ms: f64,
    hot_geomean_ms: f64,
    cold_gets: u64,
    hot_gets: u64,
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-6).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Ingest {
            input,
            output,
            work_dir,
            report_json,
        } => {
            let report = ingest::run_ingest(&input, &output, &work_dir).await?;
            if let Some(p) = report_json {
                std::fs::write(&p, serde_json::to_string_pretty(&report)?)?;
            }
        }
        Cmd::Sql {
            store,
            sql,
            explain,
            tail_bytes,
        } => {
            let engine = SqlEngine::try_new(&store, tail_bytes).await?;
            if explain {
                eprintln!("{}", engine.explain_sql(&sql).await?);
            }
            engine.stats.reset();
            let t0 = Instant::now();
            let batches = engine.execute_sql(&sql).await?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let io = engine.stats.snapshot();
            let (rows, block) = format_batches_log_block(0, &batches);
            print!("{block}");
            eprintln!(
                "[sql] {rows} rows in {ms:.1} ms ({} GETs, {:.2} MiB)",
                io.get_requests,
                io.get_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        Cmd::RunQuery {
            store,
            query,
            tries,
            tail_bytes,
            explain,
        } => {
            let specs = all_57_queries();
            let spec = specs
                .iter()
                .find(|q| q.id == query)
                .ok_or_else(|| anyhow::anyhow!("unknown query id Q{query}"))?;

            let engine = SqlEngine::try_new(&store, tail_bytes).await?;
            if explain {
                eprintln!("{}", engine.explain_sql(spec.sql).await?);
            }

            let mut tries_ms = Vec::with_capacity(tries);
            let mut cold_io = IoSnapshot::default();
            let mut hot_io = IoSnapshot::default();
            let mut first_log = String::new();
            let mut row_count = 0usize;

            for t in 0..tries {
                engine.stats.reset();
                let t0 = Instant::now();
                let batches = engine.execute_sql(spec.sql).await?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let io = engine.stats.snapshot();
                tries_ms.push(ms);
                if t == 0 {
                    cold_io = io;
                    let (rc, block) = format_batches_log_block(spec.id, &batches);
                    row_count = rc;
                    first_log = block;
                } else if t == 1
                    || ms
                        < tries_ms[1..t]
                            .iter()
                            .copied()
                            .fold(f64::INFINITY, f64::min)
                {
                    hot_io = io;
                }
            }

            let cold_ms = tries_ms[0];
            let hot_ms = if tries_ms.len() > 1 {
                tries_ms[1..]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
            } else {
                cold_ms
            };

            let rec = QueryRunRecord {
                query_id: spec.id,
                category: spec.category.to_string(),
                tries_ms,
                cold_ms,
                hot_ms,
                cold_io,
                hot_io,
                row_count,
                result_log_block: first_log,
            };
            println!("{}", serde_json::to_string(&rec)?);
        }
        Cmd::Bench {
            store,
            tries,
            drop_caches,
            tail_bytes,
            out_json,
            out_log,
            queries: query_filter,
        } => {
            let all = all_57_queries();
            let selected: Vec<u32> = if let Some(list) = query_filter {
                list.split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().trim_start_matches('Q').parse::<u32>())
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                all.iter().map(|q| q.id).collect()
            };

            let exe = std::env::current_exe().context("resolve current_exe")?;
            let mut records = Vec::with_capacity(selected.len());
            let mut full_log = String::new();

            for qid in selected {
                if drop_caches {
                    let st = Command::new("sudo")
                        .args(["sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"])
                        .status()
                        .context("run drop_caches")?;
                    if !st.success() {
                        bail!("drop_caches failed with status {st}");
                    }
                }
                let out = Command::new(&exe)
                    .args([
                        "run-query",
                        "--store",
                        &store,
                        "--query",
                        &qid.to_string(),
                        "--tries",
                        &tries.to_string(),
                        "--tail-bytes",
                        &tail_bytes.to_string(),
                    ])
                    .output()
                    .with_context(|| format!("spawn run-query for Q{qid}"))?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    bail!("Q{qid} failed ({}):\n{stderr}", out.status);
                }
                let stdout = String::from_utf8(out.stdout)?;
                let line = stdout
                    .lines()
                    .rev()
                    .find(|l| l.starts_with('{'))
                    .ok_or_else(|| anyhow::anyhow!("missing JSON output for Q{qid}: {stdout}"))?;
                let rec: QueryRunRecord = serde_json::from_str(line)
                    .with_context(|| format!("parse JSON for Q{qid}: {line}"))?;
                eprintln!(
                    "Q{:02} [{:16}] cold={:7.1} ms ({:4} GETs, {:6.2} MiB) | hot={:7.1} ms ({:4} GETs, {:6.2} MiB) | rows={}",
                    rec.query_id,
                    rec.category,
                    rec.cold_ms,
                    rec.cold_io.get_requests,
                    rec.cold_io.get_bytes as f64 / (1024.0 * 1024.0),
                    rec.hot_ms,
                    rec.hot_io.get_requests,
                    rec.hot_io.get_bytes as f64 / (1024.0 * 1024.0),
                    rec.row_count,
                );
                full_log.push_str(&rec.result_log_block);
                records.push(rec);
            }

            let cold_vals: Vec<f64> = records.iter().map(|r| r.cold_ms).collect();
            let hot_vals: Vec<f64> = records.iter().map(|r| r.hot_ms).collect();
            let cold_gm = geomean(&cold_vals);
            let hot_gm = geomean(&hot_vals);
            let total_cold_gets: u64 = records.iter().map(|r| r.cold_io.get_requests).sum();
            let total_cold_bytes: u64 = records.iter().map(|r| r.cold_io.get_bytes).sum();
            let total_hot_gets: u64 = records.iter().map(|r| r.hot_io.get_requests).sum();
            let total_hot_bytes: u64 = records.iter().map(|r| r.hot_io.get_bytes).sum();

            let cats = ["count", "group_by", "recent_ordered", "recent_unordered"];
            let mut category_geomeans = Vec::new();
            for cat in cats {
                let sub: Vec<&QueryRunRecord> =
                    records.iter().filter(|r| r.category == cat).collect();
                if sub.is_empty() {
                    continue;
                }
                let c_gm = geomean(&sub.iter().map(|r| r.cold_ms).collect::<Vec<_>>());
                let h_gm = geomean(&sub.iter().map(|r| r.hot_ms).collect::<Vec<_>>());
                let c_gets: u64 = sub.iter().map(|r| r.cold_io.get_requests).sum();
                let h_gets: u64 = sub.iter().map(|r| r.hot_io.get_requests).sum();
                category_geomeans.push(CategorySummary {
                    category: cat.to_string(),
                    count: sub.len(),
                    cold_geomean_ms: c_gm,
                    hot_geomean_ms: h_gm,
                    cold_gets: c_gets,
                    hot_gets: h_gets,
                });
            }

            eprintln!("\n=== SUMMARY ({} queries) ===", records.len());
            eprintln!(
                "ALL:              cold geomean = {:7.1} ms ({} GETs, {:.2} GiB) | hot geomean = {:7.1} ms ({} GETs, {:.2} GiB)",
                cold_gm,
                total_cold_gets,
                total_cold_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                hot_gm,
                total_hot_gets,
                total_hot_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            for cs in &category_geomeans {
                eprintln!(
                    "{:17} ({:2}q) cold geomean = {:7.1} ms ({:5} GETs) | hot geomean = {:7.1} ms ({:5} GETs)",
                    cs.category,
                    cs.count,
                    cs.cold_geomean_ms,
                    cs.cold_gets,
                    cs.hot_geomean_ms,
                    cs.hot_gets,
                );
            }

            let summary = BenchSummary {
                store,
                tries,
                drop_caches,
                tail_bytes,
                num_queries: records.len(),
                cold_geomean_ms: cold_gm,
                hot_geomean_ms: hot_gm,
                total_cold_gets,
                total_cold_bytes,
                total_hot_gets,
                total_hot_bytes,
                category_geomeans,
                queries: records,
            };

            if let Some(p) = out_json {
                std::fs::write(&p, serde_json::to_string_pretty(&summary)?)?;
            }
            if let Some(p) = out_log {
                std::fs::write(&p, &full_log)?;
            }
        }
    }
    Ok(())
}
