// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Westermo benchmark implementation.

use anyhow::Result;
use url::Url;

use super::data::NUM_SYSTEMS;
use super::data::csv_url;
use super::data::sample_batches;
use super::schema::SAMPLES_SCHEMA;
use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::TableSpec;
use crate::datasets::data_downloads::download_many;
use crate::idempotent;
use crate::utils::file::resolve_data_url;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::prepare_parquet_dir;
use crate::utils::parquet::write_parquet_batches;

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
        // Layout changes clear sibling directories. Only the default cache belongs to us.
        if self.manage_layout {
            prepare_parquet_dir(&parquet_dir, LOCAL_ROW_GROUP_ROWS)?;
        }
        let parquet_path = parquet_dir.join(format!("{TABLE_NAME}.parquet"));
        if parquet_path.exists() {
            return Ok(());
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

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[tokio::test]
    async fn preserves_existing_data_in_a_custom_directory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let parquet = dir.path().join("parquet");
        fs::create_dir(&parquet)?;
        let samples = parquet.join("samples.parquet");
        fs::write(&samples, b"existing samples")?;
        let sibling = dir.path().join("unrelated");
        fs::create_dir(&sibling)?;

        let url = Url::from_directory_path(dir.path()).expect("absolute temporary directory");
        let benchmark = WestermoBenchmark::new(Some(url.as_str()))?;
        benchmark.generate_base_data().await?;

        assert_eq!(fs::read(samples)?, b"existing samples");
        assert!(sibling.is_dir());
        Ok(())
    }

    #[test]
    fn westermo_query_ids_match_the_workload() -> Result<()> {
        let benchmark = WestermoBenchmark::new(None)?;
        let queries = benchmark.queries()?;
        assert_eq!(queries.len(), 15);
        for (id, sql) in queries {
            assert!(sql.contains(&format!("-- Q{id}:")));
        }
        Ok(())
    }
}
