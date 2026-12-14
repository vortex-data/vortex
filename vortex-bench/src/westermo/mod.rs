// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Westermo test system performance benchmark.
//!
//! Real Prometheus node_exporter metrics from nineteen test servers, sampled every 30 seconds for
//! a month: the Westermo test system performance data set
//! (<https://github.com/westermo/test-system-performance-dataset>, CC BY 4.0, by P E Strandberg
//! and Y Marklund). The CSVs are converted to Prometheus layout: one row per sample, labels in a
//! struct, rows sorted by label set and then by timestamp.

use anyhow::Result;
use url::Url;

use self::samples::SAMPLES_SCHEMA;
use self::samples::sample_batches;
use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::TableSpec;
use crate::datasets::data_downloads::download_many;
use crate::idempotent;
use crate::utils::file::resolve_data_url;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::prepare_parquet_dir;
use crate::utils::parquet::remove_stale_parquet;
use crate::utils::parquet::write_parquet_batches;

mod samples;
#[cfg(test)]
mod tests;

/// Commit of the upstream repository the CSVs are pinned to.
const DATASET_COMMIT: &str = "47e0ccdc10c30e86327d6eb828ed48d164469fd4";

/// The data set has one CSV per test system, `system-1.csv` to `system-19.csv`.
const NUM_SYSTEMS: usize = 19;

fn csv_url(system: usize) -> String {
    format!(
        "https://raw.githubusercontent.com/westermo/test-system-performance-dataset/{DATASET_COMMIT}/data/system-{system}.csv"
    )
}

const DATASET_NAME: &str = "westermo";
const TABLE_NAME: &str = "samples";

/// Benchmark over real Prometheus node_exporter metrics in Prometheus layout, exercising label
/// matchers, label metadata queries and time-bucketed aggregation.
pub struct WestermoBenchmark {
    data_url: Url,
    manage_layout: bool,
}

impl WestermoBenchmark {
    /// Use the pinned local inputs or a pre-generated dataset at a remote URL.
    pub fn new(remote_data_dir: Option<&str>) -> Result<Self> {
        Ok(Self {
            data_url: resolve_data_url(remote_data_dir, DATASET_NAME)?,
            manage_layout: remote_data_dir.is_none(),
        })
    }
}

#[async_trait::async_trait]
impl Benchmark for WestermoBenchmark {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/westermo.md"
    }

    /// Queries numbered from Q0 in `sql/westermo.sql` file order.
    fn queries(&self) -> Result<Vec<(usize, String)>> {
        Ok(include_str!("../../sql/westermo.sql")
            .split_terminator(';')
            .map(str::trim)
            .filter(|stmt| !stmt.is_empty())
            .map(str::to_string)
            .enumerate()
            .collect())
    }

    async fn generate_base_data(&self) -> Result<()> {
        if self.data_url.scheme() != "file" {
            return Ok(());
        }
        let base = self
            .data_url
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("Invalid Westermo URL"))?;
        let parquet_dir = base.join(Format::Parquet.name());
        let parquet_path = parquet_dir.join(format!("{TABLE_NAME}.parquet"));
        // The CI cache restores the Parquet file without the sibling layout marker.
        // Check the embedded layout version before preparing a fresh directory.
        if self.manage_layout {
            remove_stale_parquet(&parquet_path)?;
        }
        if parquet_path.exists() {
            return Ok(());
        }

        // Layout changes clear sibling directories. Only the default cache belongs to us.
        if self.manage_layout {
            prepare_parquet_dir(&parquet_dir, LOCAL_ROW_GROUP_ROWS)?;
        }
        let raw = base.join("raw");
        let downloads = (1..=NUM_SYSTEMS)
            .map(|system| (raw.join(format!("system-{system}.csv")), csv_url(system)));
        let inputs = download_many(downloads).await?;
        tokio::task::spawn_blocking(move || {
            idempotent(&parquet_path, |tmp_path| {
                tracing::info!(
                    path = %parquet_path.display(),
                    "converting Westermo CSVs to Prometheus layout"
                );
                let batches = sample_batches(&inputs)?;
                write_parquet_batches(tmp_path, batches, LOCAL_ROW_GROUP_ROWS)
            })
        })
        .await??;
        Ok(())
    }

    fn dataset(&self) -> BenchmarkDataset {
        BenchmarkDataset::Westermo
    }

    fn dataset_name(&self) -> &str {
        DATASET_NAME
    }

    fn dataset_display(&self) -> String {
        DATASET_NAME.to_string()
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        vec![TableSpec::new(TABLE_NAME, Some(SAMPLES_SCHEMA.clone()))]
    }

    #[expect(clippy::expect_used)]
    fn pattern(&self, _table_name: &str, format: Format) -> Option<glob::Pattern> {
        Some(
            format!("{TABLE_NAME}.{}", format.ext())
                .parse()
                .expect("valid glob pattern"),
        )
    }
}
