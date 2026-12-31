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
use vortex::error::VortexExpect;

use super::data::generate_polarsignals_parquet;
use super::schema::STACKTRACES_SCHEMA;
use super::schema::label_fields;
use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::IdempotentPath;
use crate::TableSpec;
use crate::benchmark::SchemaSource;
use crate::idempotent;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::prepare_parquet_dir;
use crate::workspace_root;

const FILE_NAME: &str = "stacktraces";
const RUN_END_QUERY: usize = 13;

/// Benchmark modeled on PolarSignals profiling data to exercise scan-layer
/// performance (projection + filter pushdown) on deeply nested schemas.
pub struct PolarSignalsBenchmark {
    /// Base URL for the dataset location.
    pub data_url: Url,
    /// Scale factor (1 = 1M rows).
    pub scale_factor: usize,
    /// Total number of rows in the dataset.
    pub n_rows: usize,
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
        })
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

    fn validate_query_target(
        &self,
        queries: &[(usize, String)],
        format: Format,
        schema_source: SchemaSource,
    ) -> Result<()> {
        if queries.iter().any(|(idx, _)| *idx == RUN_END_QUERY) {
            anyhow::ensure!(
                schema_source == SchemaSource::TableSpec
                    && matches!(format, Format::OnDiskVortex | Format::VortexCompact),
                "PolarSignals Q13 requires Vortex through the file integration; exclude Q13 for other targets"
            );
        }
        Ok(())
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
        BenchmarkDataset::PolarSignals {
            n_rows: self.n_rows,
        }
    }

    fn dataset_name(&self) -> &str {
        "polarsignals"
    }

    fn dataset_display(&self) -> String {
        format!("polarsignals(sf={})", self.scale_factor)
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        let mut fields = STACKTRACES_SCHEMA.fields().to_vec();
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
        let labels_idx = STACKTRACES_SCHEMA
            .index_of("labels")
            .vortex_expect("stacktraces schema must contain labels");
        fields[labels_idx] = Arc::new(Field::new("labels", DataType::Struct(labels), false));
        vec![
            TableSpec::new("stacktraces", Some(STACKTRACES_SCHEMA.clone())),
            TableSpec::new("stacktraces_run_end", Some(Schema::new(fields))),
        ]
    }

    fn expected_row_count(&self, query_idx: usize) -> Option<usize> {
        (query_idx == RUN_END_QUERY).then_some(self.n_rows)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_joins_main_suite() -> Result<()> {
        let benchmark = PolarSignalsBenchmark::new(1)?;
        let queries = benchmark.queries()?;
        assert_eq!(queries.len(), 14);
        assert!(
            queries[13]
                .1
                .contains("SELECT labels FROM stacktraces_run_end")
        );
        let tables = benchmark.table_specs();
        assert_eq!(tables.len(), 2);
        assert_eq!(
            benchmark.pattern(tables[0].name, Format::OnDiskVortex),
            benchmark.pattern(tables[1].name, Format::OnDiskVortex)
        );
        let plain_labels = tables[0]
            .schema
            .as_ref()
            .unwrap()
            .field_with_name("labels")?;
        let encoded_labels = tables[1]
            .schema
            .as_ref()
            .unwrap()
            .field_with_name("labels")?;
        let DataType::Struct(plain) = plain_labels.data_type() else {
            panic!("expected labels struct")
        };
        let DataType::Struct(encoded) = encoded_labels.data_type() else {
            panic!("expected labels struct")
        };
        assert_eq!(plain.len(), encoded.len());
        for (plain, encoded) in plain.iter().zip(encoded) {
            let DataType::RunEndEncoded(ends, values) = encoded.data_type() else {
                panic!("expected run-end label")
            };
            assert_eq!(encoded.name(), plain.name());
            assert_eq!(ends.data_type(), &DataType::Int32);
            assert_eq!(values.data_type(), plain.data_type());
        }
        Ok(())
    }

    #[test]
    fn only_export_requires_vortex_with_explicit_schema() -> Result<()> {
        let benchmark = PolarSignalsBenchmark::new(1)?;
        let queries = benchmark.queries()?;
        for format in [Format::OnDiskVortex, Format::VortexCompact] {
            benchmark.validate_query_target(&queries, format, SchemaSource::TableSpec)?;
            assert!(
                benchmark
                    .validate_query_target(&queries, format, SchemaSource::Inferred)
                    .is_err()
            );
        }
        benchmark.validate_query_target(&queries[..13], Format::Parquet, SchemaSource::Inferred)?;
        assert!(
            benchmark
                .validate_query_target(&queries[13..], Format::Parquet, SchemaSource::TableSpec)
                .is_err()
        );
        Ok(())
    }
}
