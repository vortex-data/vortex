// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Westermo test system performance benchmark.
//!
//! Real Prometheus node_exporter metrics from nineteen test servers, sampled every 30 seconds for
//! a month: the Westermo test system performance data set
//! (<https://github.com/westermo/test-system-performance-dataset>, CC BY 4.0, by P E Strandberg
//! and Y Marklund). The CSVs are converted to Prometheus layout: one row per sample, labels in a
//! struct, rows sorted by label set and then by timestamp.

use std::path::PathBuf;

use anyhow::Result;
use url::Url;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::TableSpec;
use crate::conversions::parquet_to_vortex_chunks;
use crate::datasets::Dataset;
use crate::datasets::data_downloads::download_data;
use crate::utils::file::resolve_data_url;

#[cfg(test)]
mod tests;

const DATA_DIR: &str = "westermo/v1";
const SOURCE: &str = "https://pub-3ba949c0f0354ac18db1f0f14f0a2c52.r2.dev";
const DATASET_NAME: &str = "westermo";
const TABLE_NAME: &str = "samples";

/// Benchmark over real Prometheus node_exporter metrics in Prometheus layout, exercising label
/// matchers, label metadata queries and time-bucketed aggregation.
pub struct WestermoBenchmark {
    data_url: Url,
    local: bool,
}

impl WestermoBenchmark {
    /// Use the local Parquet cache or an existing dataset at a supplied URL.
    pub fn new(remote_data_dir: Option<&str>) -> Result<Self> {
        Ok(Self {
            data_url: resolve_data_url(remote_data_dir, DATA_DIR)?,
            local: remote_data_dir.is_none(),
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
        if self.local {
            self.to_parquet_path().await?;
        }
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
        vec![TableSpec::new(TABLE_NAME, None)]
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

#[async_trait::async_trait]
impl Dataset for WestermoBenchmark {
    fn name(&self) -> &str {
        DATASET_NAME
    }

    async fn to_vortex_array(&self, _ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        Ok(parquet_to_vortex_chunks(self.to_parquet_path().await?)
            .await?
            .into_array())
    }

    async fn to_parquet_path(&self) -> Result<PathBuf> {
        let base = self
            .data_url
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("Westermo compression needs a local directory"))?;
        let file = format!("{TABLE_NAME}.parquet");
        let path = base.join(Format::Parquet.name()).join(&file);
        if self.local {
            return download_data(path, format!("{SOURCE}/{DATA_DIR}/{file}")).await;
        }
        anyhow::ensure!(
            path.is_file(),
            "Missing Westermo input at {}",
            path.display()
        );
        Ok(path)
    }
}
