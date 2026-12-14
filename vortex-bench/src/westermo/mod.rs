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
use async_trait::async_trait;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;

use crate::IdempotentPath;
use crate::conversions::parquet_to_vortex_chunks;
use crate::datasets::Dataset;
use crate::datasets::data_downloads::download_many;
use crate::idempotent;

mod data;
mod schema;

pub struct Westermo;

fn csv_path(system: usize) -> PathBuf {
    "westermo/raw".to_data_path().join(format!("system-{system}.csv"))
}

#[async_trait]
impl Dataset for Westermo {
    fn name(&self) -> &str {
        "westermo"
    }

    async fn to_vortex_array(&self, _ctx: &mut ExecutionCtx) -> Result<ArrayRef> {
        Ok(parquet_to_vortex_chunks(self.to_parquet_path().await?).await?.into_array())
    }

    async fn to_parquet_path(&self) -> Result<PathBuf> {
        let path = "westermo/parquet/samples.parquet".to_data_path();
        if !path.exists() {
            let inputs = download_many(
                (1..=data::NUM_SYSTEMS).map(|i| (csv_path(i), data::csv_url(i))),
            ).await?;
            idempotent(&path, |tmp| data::convert_to_parquet(&inputs, tmp))?;
        }
        Ok(path)
    }
}

/// Diagnostic breakdown that keeps each server's series separate.
pub fn visit_series(mut visit: impl FnMut(&str, &[f64]) -> Result<()>) -> Result<()> {
    for system in 1..=data::NUM_SYSTEMS {
        data::visit_csv(&csv_path(system), &mut visit)?;
    }
    Ok(())
}
