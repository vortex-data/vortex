// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde::Serialize;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::error::vortex_panic;

use crate::clickbench::Flavor;
use crate::tpch_nested::Shape;

pub mod data_downloads;
pub mod feature_vectors;
pub mod nested_lists;
pub mod nested_structs;
pub mod sparse_wide;
pub mod struct_list_of_ints;
pub mod taxi_data;
pub mod tpch_l_comment;
pub mod tpch_sf1;

use std::path::PathBuf;

pub(crate) const DEFAULT_BENCHMARK_RUNNER_ID: &str = "unknown";

pub(crate) fn normalize_benchmark_runner_id(benchmark_runner: &str) -> String {
    let benchmark_runner = benchmark_runner.trim().replace('/', "_");
    if benchmark_runner.is_empty() {
        DEFAULT_BENCHMARK_RUNNER_ID.to_string()
    } else {
        benchmark_runner
    }
}

#[async_trait]
pub trait Dataset {
    fn name(&self) -> &str;

    /// Map this dataset to the v3 `(dataset, dataset_variant)` pair emitted
    /// in `compression_*` records.
    ///
    /// Default: `(name(), None)`. Override only when a suite needs a
    /// different dataset name on the wire than its `name()` returns. The
    /// query-side equivalent is documented on
    /// [`crate::v3::benchmark_dataset_dims`].
    fn v3_dataset_dims(&self) -> (&str, Option<&str>) {
        (self.name(), None)
    }

    async fn to_vortex_array(&self, ctx: &mut ExecutionCtx) -> Result<ArrayRef>;

    /// Get the path to the parquet file for this dataset.
    ///
    /// This method ensures the parquet file exists (downloading if necessary)
    /// and returns the path to it.
    async fn to_parquet_path(&self) -> Result<PathBuf>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BenchmarkDataset {
    #[serde(rename = "appian")]
    Appian,
    #[serde(rename = "tpch")]
    TpcH { scale_factor: String },
    #[serde(rename = "tpcds")]
    TpcDS { scale_factor: String },
    #[serde(rename = "tpch-nested")]
    TpcHNested { scale_factor: String, shape: Shape },
    #[serde(rename = "clickbench")]
    ClickBench {
        flavor: Flavor,
        /// How many partitioned files ran, when fewer than the complete dataset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        files: Option<u32>,
    },
    #[serde(rename = "clickbench-sorted")]
    ClickBenchSorted,
    #[serde(rename = "public-bi")]
    PublicBi { name: String },
    #[serde(rename = "spatialbench")]
    SpatialBench { scale_factor: String },
    #[serde(rename = "statpopgen")]
    StatPopGen { n_rows: u64 },
    #[serde(rename = "polarsignals")]
    PolarSignals { n_rows: usize },
    #[serde(rename = "listbench")]
    ListBench { scale_factor: String },
    #[serde(rename = "fineweb")]
    Fineweb,
    #[serde(rename = "gharchive")]
    GhArchive,
    #[serde(rename = "tsm-bench")]
    TsmBench,
    #[serde(rename = "job")]
    Job,
    #[serde(rename = "tsbs")]
    Tsbs,
    #[serde(rename = "vortex")]
    VortexQueries,
    #[serde(rename = "westermo")]
    Westermo,
}

impl BenchmarkDataset {
    pub fn name(&self) -> &str {
        match self {
            BenchmarkDataset::Appian => "appian",
            BenchmarkDataset::TpcH { .. } => "tpch",
            BenchmarkDataset::TpcDS { .. } => "tpcds",
            BenchmarkDataset::TpcHNested { .. } => "tpch-nested",
            BenchmarkDataset::ClickBench { .. } => "clickbench",
            BenchmarkDataset::ClickBenchSorted => "clickbench-sorted",
            BenchmarkDataset::PublicBi { .. } => "public-bi",
            BenchmarkDataset::SpatialBench { .. } => "spatialbench",
            BenchmarkDataset::StatPopGen { .. } => "statpopgen",
            BenchmarkDataset::PolarSignals { .. } => "polarsignals",
            BenchmarkDataset::ListBench { .. } => "listbench",
            BenchmarkDataset::Fineweb => "fineweb",
            BenchmarkDataset::GhArchive => "gharchive",
            BenchmarkDataset::TsmBench => "tsm-bench",
            BenchmarkDataset::Job => "job",
            BenchmarkDataset::Tsbs => "tsbs",
            BenchmarkDataset::VortexQueries => "vortex",
            BenchmarkDataset::Westermo => "westermo",
        }
    }
}

impl Display for BenchmarkDataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BenchmarkDataset::Appian => write!(f, "appian"),
            BenchmarkDataset::TpcH { scale_factor } => write!(f, "tpch(sf={scale_factor})"),
            BenchmarkDataset::TpcDS { scale_factor } => write!(f, "tpcds(sf={scale_factor})"),
            BenchmarkDataset::TpcHNested {
                scale_factor,
                shape,
            } => write!(f, "tpch-nested(sf={scale_factor}, shape={shape})"),
            BenchmarkDataset::ClickBench { flavor, files } => match (flavor, files) {
                (Flavor::Partitioned, Some(files)) => {
                    write!(f, "clickbench-partitioned(files={files})")
                }
                (Flavor::Partitioned, None) => write!(f, "clickbench-partitioned"),
                (Flavor::Single, _) => write!(f, "clickbench-single"),
            },
            BenchmarkDataset::ClickBenchSorted => write!(f, "clickbench-sorted"),
            BenchmarkDataset::PublicBi { name } => write!(f, "public-bi({name})"),
            BenchmarkDataset::SpatialBench { scale_factor } => {
                write!(f, "spatialbench(sf={scale_factor})")
            }
            BenchmarkDataset::StatPopGen { n_rows } => write!(f, "statpopgen(n_rows={n_rows})"),
            BenchmarkDataset::PolarSignals { n_rows } => {
                write!(f, "polarsignals(n_rows={n_rows})")
            }
            BenchmarkDataset::ListBench { scale_factor } => {
                write!(f, "listbench(sf={scale_factor})")
            }
            BenchmarkDataset::Fineweb => write!(f, "fineweb"),
            BenchmarkDataset::GhArchive => write!(f, "gharchive"),
            BenchmarkDataset::TsmBench => write!(f, "tsm-bench"),
            BenchmarkDataset::Job => write!(f, "job"),
            BenchmarkDataset::Tsbs => write!(f, "tsbs"),
            BenchmarkDataset::VortexQueries => write!(f, "vortex"),
            BenchmarkDataset::Westermo => write!(f, "westermo"),
        }
    }
}

const APPIAN_TABLES: &[&str] = &[
    "addressview",
    "categoryview",
    "creditcardview",
    "customerview",
    "orderitemnovelty_update",
    "orderitemview",
    "orderview",
    "productview",
    "taxrecordview",
];

impl BenchmarkDataset {
    pub fn tables(&self) -> &[&'static str] {
        match self {
            BenchmarkDataset::Appian => APPIAN_TABLES,
            BenchmarkDataset::TpcDS { .. } => &[
                "call_center",
                "catalog_sales",
                "customer_demographics",
                "income_band",
                "store_returns",
                "warehouse",
                "web_sales",
                "catalog_page",
                "customer",
                "date_dim",
                "inventory",
                "promotion",
                "ship_mode",
                "store_sales",
                "web_page",
                "web_site",
                "catalog_returns",
                "customer_address",
                "household_demographics",
                "item",
                "reason",
                "store",
                "time_dim",
                "web_returns",
            ],
            BenchmarkDataset::TpcH { .. } | BenchmarkDataset::TpcHNested { .. } => &[
                "customer", "lineitem", "nation", "orders", "part", "partsupp", "region",
                "supplier",
            ],
            BenchmarkDataset::ClickBench { .. } | BenchmarkDataset::ClickBenchSorted => &["hits"],
            BenchmarkDataset::PublicBi { .. } => {
                vortex_panic!("PublicBi table names are not implemented")
            }
            BenchmarkDataset::SpatialBench { .. } => &["trip", "building", "customer", "zone"],
            BenchmarkDataset::StatPopGen { .. } => &["statpopgen"],
            BenchmarkDataset::PolarSignals { .. } => &["stacktraces"],
            BenchmarkDataset::ListBench { .. } => &[
                "short",
                "fixed_long",
                "vectors",
                "heavy_tail",
                "structs",
                "strings",
                "sparse",
                "deep",
                "events",
                "docs",
                "multi_vec",
            ],
            BenchmarkDataset::Fineweb => &["fineweb"],
            BenchmarkDataset::GhArchive => &["events"],
            BenchmarkDataset::TsmBench => &["d1"],
            BenchmarkDataset::Job => crate::job::TABLES,
            BenchmarkDataset::Tsbs => &["cpu"],
            // See VortexBenchmark::table_specs
            BenchmarkDataset::VortexQueries => &[],
            BenchmarkDataset::Westermo => &["samples"],
        }
    }
}
