// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! PolarSignals benchmark implementation.

use std::fs;
use std::sync::Arc;

use anyhow::Result;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use url::Url;

use super::data::generate_polarsignals_parquet;
use super::schema::STACKTRACES_SCHEMA;
use super::schema::label_fields;
use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::IdempotentPath;
use crate::TableSpec;
use crate::idempotent;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::prepare_parquet_dir;
use crate::workspace_root;

const FILE_NAME: &str = "stacktraces";

/// Benchmark modeled on PolarSignals profiling data to exercise scan-layer
/// performance (projection + filter pushdown) on deeply nested schemas.
pub struct PolarSignalsBenchmark {
    /// Base URL for the dataset location.
    pub data_url: Url,
    /// Scale factor (1 = 1M rows).
    pub scale_factor: usize,
    /// Total number of rows in the dataset.
    pub n_rows: usize,
    run_end_labels: bool,
}

impl PolarSignalsBenchmark {
    /// Creates a new PolarSignalsBenchmark.
    ///
    /// `scale_factor` of 1 produces 1M rows.
    pub fn new(scale_factor: usize) -> Result<Self> {
        let n_rows = scale_factor * 1_000_000;
        let data_path = "polarsignals".to_data_path().join(format!("{n_rows}/"));
        let data_url =
            Url::from_directory_path(data_path).map_err(|_| anyhow::anyhow!("bad data path"))?;

        Ok(Self {
            data_url,
            scale_factor,
            n_rows,
            run_end_labels: false,
        })
    }

    /// Benchmark label export to REE dictionaries instead of the normal SQL suite.
    pub fn with_run_end_labels(mut self, enabled: bool) -> Self {
        self.run_end_labels = enabled;
        self
    }

    fn parquet_path(&self) -> Result<std::path::PathBuf> {
        self.data_url
            .join("parquet/")?
            .join(&format!("{FILE_NAME}.parquet"))?
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("failed to convert data URL to filesystem path"))
    }
}

#[async_trait::async_trait]
impl Benchmark for PolarSignalsBenchmark {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/polarsignals.md"
    }

    fn queries(&self) -> Result<Vec<(usize, String)>> {
        if self.run_end_labels {
            return Ok(vec![(0, "SELECT labels FROM stacktraces".into())]);
        }
        let queries_file = workspace_root()
            .join("vortex-bench")
            .join("sql")
            .join("polarsignals")
            .with_extension("sql");
        let contents = fs::read_to_string(queries_file)?;
        Ok(contents
            .trim()
            .split_terminator(";")
            .map(str::to_string)
            .enumerate()
            .collect())
    }

    async fn generate_base_data(&self) -> Result<()> {
        if self.data_url.scheme() != "file" {
            anyhow::bail!(
                "unsupported URL scheme '{}' - only 'file://' URLs are supported",
                self.data_url.scheme()
            );
        }

        let n_rows = self.n_rows;
        let parquet_path = self.parquet_path()?;
        if let Some(parquet_dir) = parquet_path.parent() {
            prepare_parquet_dir(parquet_dir, LOCAL_ROW_GROUP_ROWS)?;
        }
        idempotent(&parquet_path, |tmp_path| {
            tracing::info!(
                n_rows,
                path = %parquet_path.display(),
                "generating PolarSignals parquet data"
            );
            generate_polarsignals_parquet(n_rows, tmp_path)
        })?;
        Ok(())
    }

    fn dataset(&self) -> BenchmarkDataset {
        if self.run_end_labels {
            BenchmarkDataset::PolarSignalsExport {
                n_rows: self.n_rows,
            }
        } else {
            BenchmarkDataset::PolarSignals {
                n_rows: self.n_rows,
            }
        }
    }

    fn dataset_name(&self) -> &str {
        if self.run_end_labels {
            "polarsignals-export"
        } else {
            "polarsignals"
        }
    }

    fn dataset_display(&self) -> String {
        format!("{}(sf={})", self.dataset_name(), self.scale_factor)
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        let mut fields = STACKTRACES_SCHEMA.fields().to_vec();
        if self.run_end_labels {
            let labels = label_fields()
                .iter()
                .map(|label| {
                    let run_ends = Arc::new(Field::new("run_ends", DataType::Int32, false));
                    let values = Arc::new(Field::new("values", label.data_type().clone(), true));
                    label
                        .as_ref()
                        .clone()
                        .with_data_type(DataType::RunEndEncoded(run_ends, values))
                })
                .collect();
            fields[0] = Arc::new(Field::new("labels", DataType::Struct(labels), false));
        }
        vec![TableSpec::new("stacktraces", Some(Schema::new(fields)))]
    }

    fn expected_row_counts(&self) -> Option<Vec<usize>> {
        self.run_end_labels.then(|| vec![self.n_rows])
    }

    #[expect(clippy::expect_used)]
    fn pattern(&self, _table_name: &str, format: Format) -> Option<glob::Pattern> {
        Some(
            format!("{FILE_NAME}.{}", format.ext())
                .parse()
                .expect("valid glob pattern"),
        )
    }
}
