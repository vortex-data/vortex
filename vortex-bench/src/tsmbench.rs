// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! TSM-Bench's seven offline queries on the d1 sensor readings.

use anyhow::Result;
use url::Url;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::IdempotentPath;
use crate::TableSpec;
use crate::datasets::data_downloads::download_many;
use crate::utils::file::resolve_data_url;

const NAME: &str = "tsm-bench";
const DATA_DIR: &str = "tsm-bench/d1/v1";
const SOURCE: &str = "https://pub-3ba949c0f0354ac18db1f0f14f0a2c52.r2.dev";
const SHARDS: usize = 15;

/// TSM-Bench d1 has ten stations, each with 100 sensors sampled every ten seconds.
pub struct TsmBench {
    data_url: Url,
    local: bool,
}

impl TsmBench {
    /// Use the standard local cache or an existing dataset at a supplied URL.
    pub fn new(remote: Option<&str>) -> Result<Self> {
        Ok(Self {
            data_url: resolve_data_url(remote, DATA_DIR)?,
            local: remote.is_none(),
        })
    }
}

#[async_trait::async_trait]
impl Benchmark for TsmBench {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/tsm-bench.md"
    }

    fn queries(&self) -> Result<Vec<(usize, String)>> {
        Ok(include_str!("../sql/tsm-bench.sql")
            .split_terminator(';')
            .map(str::trim)
            .filter(|sql| !sql.is_empty())
            .map(str::to_owned)
            .enumerate()
            .collect())
    }

    async fn generate_base_data(&self) -> Result<()> {
        if !self.local {
            return Ok(());
        }
        let dir = DATA_DIR.to_data_path().join(Format::Parquet.name());
        download_many((0..SHARDS).map(|i| {
            let name = format!("d1_{i:02}.parquet");
            (dir.join(&name), format!("{SOURCE}/{DATA_DIR}/{name}"))
        }))
        .await?;
        Ok(())
    }

    fn expected_row_counts(&self) -> Option<Vec<usize>> {
        Some(vec![8640, 402, 1, 25, 17_279, 8640, 1])
    }

    fn dataset(&self) -> BenchmarkDataset {
        BenchmarkDataset::TsmBench
    }

    fn dataset_name(&self) -> &str {
        NAME
    }

    fn dataset_display(&self) -> String {
        NAME.to_owned()
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        vec![TableSpec::new("d1", None)]
    }
}
