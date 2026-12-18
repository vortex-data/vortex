// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A synthetic benchmark of list columns.
//!
//! Each table isolates one shape of list data (short, long and fixed, heavy-tailed, nested,
//! mostly null) and each query isolates one shape of read (everything, a contiguous range, a
//! point, scattered rows, lengths only, validity only). See `vortex-bench/sql/listbench.md`.

mod data;

use anyhow::Result;
pub use data::Table;
use url::Url;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::TableSpec;
use crate::idempotent;
use crate::utils::file::resolve_data_url;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::prepare_parquet_dir;

/// Query numbers are `100 * table index + shape`, so a table's queries stay together and a shape
/// keeps its number across tables.
const QUERIES_PER_TABLE: usize = 100;

/// The synthetic list benchmark.
pub struct ListBenchmark {
    data_url: Url,
    scale_factor: f64,
    tables: Vec<Table>,
}

impl ListBenchmark {
    /// Creates the benchmark at `scale_factor`, which multiplies every table's row count.
    ///
    /// `tables` restricts it to the named tables; `None` selects all of them.
    pub fn new(
        scale_factor: f64,
        tables: Option<&str>,
        remote_data_dir: Option<String>,
    ) -> Result<Self> {
        anyhow::ensure!(
            scale_factor > 0.0 && scale_factor.is_finite(),
            "scale factor must be positive, got {scale_factor}"
        );
        let tables = match tables {
            None => Table::ALL.to_vec(),
            Some(names) => names
                .split(',')
                .map(|name| {
                    Table::ALL
                        .into_iter()
                        .find(|table| table.name() == name.trim())
                        .ok_or_else(|| anyhow::anyhow!("unknown listbench table '{name}'"))
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let data_url = resolve_data_url(remote_data_dir.as_deref(), "listbench")?
            .join(&format!("sf{scale_factor}/"))?;
        Ok(Self {
            data_url,
            scale_factor,
            tables,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "saturating cast of a positive row count"
    )]
    fn rows(&self, table: Table) -> usize {
        ((table.base_rows() as f64 * self.scale_factor) as usize).max(1_000)
    }

    fn table_queries(&self, table: Table) -> Vec<(usize, String)> {
        let name = table.name();
        let point = self.rows(table) / 3;
        let mut queries = vec![
            (0, format!("SELECT v FROM {name}")),
            (
                1,
                format!("SELECT v FROM {name} WHERE pos >= 0.50 AND pos < 0.51"),
            ),
            (2, format!("SELECT v FROM {name} WHERE id = {point}")),
            (3, format!("SELECT v FROM {name} WHERE k = 7")),
            (4, format!("SELECT v FROM {name} WHERE k < 10")),
            (5, format!("SELECT v FROM {name} WHERE k < 100")),
            (6, format!("SELECT SUM(array_length(v)) FROM {name}")),
            (
                7,
                format!("SELECT SUM(array_length(v)) FROM {name} WHERE k < 10"),
            ),
            (8, format!("SELECT COUNT(*) FROM {name} WHERE v IS NULL")),
            (9, format!("SELECT v FROM {name} LIMIT 10")),
            (
                10,
                format!("SELECT id FROM {name} WHERE array_length(v) > 50"),
            ),
        ];
        if table.summable() {
            queries.push((20, format!("SELECT SUM(LIST_SUM(v)) FROM {name}")));
            queries.push((
                21,
                format!("SELECT SUM(LIST_SUM(v)) FROM {name} WHERE pos >= 0.50 AND pos < 0.51"),
            ));
        }
        if table == Table::Structs {
            queries.push((
                30,
                format!(
                    "SELECT name, COUNT(*) FROM (SELECT unnest(v)['name'] AS name FROM {name} \
                     WHERE k < 10) GROUP BY name"
                ),
            ));
            queries.push((
                31,
                format!(
                    "SELECT SUM(weight) FROM (SELECT unnest(v)['weight'] AS weight FROM {name})"
                ),
            ));
        }
        if table == Table::Events {
            // One leaf under one list, a sibling list, and a leaf under three lists.
            queries.push((
                40,
                format!("SELECT SUM(ts) FROM (SELECT unnest(v)['ts'] AS ts FROM {name})"),
            ));
            // Each unnest is its own subquery: DuckDB rejects nested unnest calls.
            queries.push((
                41,
                format!(
                    "SELECT tag, COUNT(*) FROM (SELECT unnest(tags) AS tag FROM \
                     (SELECT unnest(v)['tags'] AS tags FROM {name} WHERE k < 100)) GROUP BY tag"
                ),
            ));
            queries.push((
                42,
                format!(
                    "SELECT SUM(score) FROM (SELECT unnest(scores) AS score FROM \
                     (SELECT unnest(children)['scores'] AS scores FROM \
                     (SELECT unnest(v)['children'] AS children FROM {name} \
                     WHERE pos >= 0.50 AND pos < 0.60)))"
                ),
            ));
            queries.push((
                43,
                format!(
                    "SELECT SUM(x) FROM (SELECT unnest(v)['point']['x'] AS x FROM {name} \
                     WHERE k < 100)"
                ),
            ));
        }
        if matches!(table, Table::Short | Table::Strings) {
            queries.push((
                32,
                format!(
                    "SELECT e, COUNT(*) FROM (SELECT unnest(v) AS e FROM {name} WHERE k < 10) \
                     GROUP BY e"
                ),
            ));
        }
        queries
    }
}

#[async_trait::async_trait]
impl Benchmark for ListBenchmark {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/listbench.md"
    }

    fn queries(&self) -> Result<Vec<(usize, String)>> {
        Ok(self
            .tables
            .iter()
            .flat_map(|&table| {
                let base = QUERIES_PER_TABLE * Table::ALL.iter().position(|&t| t == table)?;
                Some(
                    self.table_queries(table)
                        .into_iter()
                        .map(move |(shape, sql)| (base + shape, sql)),
                )
            })
            .flatten()
            .collect())
    }

    async fn generate_base_data(&self) -> Result<()> {
        anyhow::ensure!(
            self.data_url.scheme() == "file",
            "listbench data can only be generated on local disk, not at {}",
            self.data_url
        );
        let parquet_dir = self
            .data_url
            .join("parquet/")?
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("failed to convert data URL to filesystem path"))?;
        prepare_parquet_dir(&parquet_dir, LOCAL_ROW_GROUP_ROWS)?;
        for &table in &self.tables {
            let n_rows = self.rows(table);
            let path = parquet_dir.join(format!("{}.parquet", table.name()));
            idempotent(&path, |tmp_path| {
                tracing::info!(n_rows, path = %path.display(), "generating listbench table");
                data::generate_parquet(table, n_rows, tmp_path)
            })?;
        }
        Ok(())
    }

    fn dataset(&self) -> BenchmarkDataset {
        BenchmarkDataset::ListBench {
            scale_factor: self.scale_factor.to_string(),
        }
    }

    fn dataset_name(&self) -> &str {
        "listbench"
    }

    fn dataset_display(&self) -> String {
        format!("listbench(sf={})", self.scale_factor)
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        self.tables
            .iter()
            .map(|table| TableSpec::new(table.name(), Some(table.schema().as_ref().clone())))
            .collect()
    }

    #[expect(clippy::expect_used)]
    fn pattern(&self, table_name: &str, format: Format) -> Option<glob::Pattern> {
        Some(
            format!("{table_name}.{}", format.ext())
                .parse()
                .expect("valid glob pattern"),
        )
    }
}
