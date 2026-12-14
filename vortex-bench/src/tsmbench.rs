// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! TSM-Bench's seven offline queries on the d1 sensor readings.

use std::fs::File;
use std::io;
use std::io::Read;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use arrow_csv::ReaderBuilder;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::TimeUnit;
use flate2::read::GzDecoder;
use parquet::arrow::ArrowWriter;
use tar::Archive;
use url::Url;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::IdempotentPath;
use crate::TableSpec;
use crate::datasets::data_downloads::download_many;
use crate::idempotent;
use crate::utils::file::resolve_data_url;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::parquet_writer_properties;
use crate::utils::parquet::remove_stale_parquet;

const NAME: &str = "tsm-bench";
const SOURCE: &str = "https://raw.githubusercontent.com/eXascaleInfolab/TSM-Bench/58f7f6a5319aa746bf4d45586d22d19156e9f00e/datasets/d1_splits";

/// TSM-Bench d1 has ten stations, each with 100 sensors sampled every ten seconds.
pub struct TsmBench {
    data_url: Url,
    local: bool,
}

impl TsmBench {
    /// Use the standard local cache or an existing dataset at a supplied URL.
    pub fn new(remote: Option<&str>) -> Result<Self> {
        Ok(Self {
            data_url: resolve_data_url(remote, NAME)?,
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
        let base = NAME.to_data_path();
        let output = base.join(Format::Parquet.name()).join("d1.parquet");
        remove_stale_parquet(&output)?;
        if output.is_file() {
            return Ok(());
        }

        // Upstream split one gzip archive into 37 pieces, aa through bk.
        let mut parts = download_many((0..37).map(|i| {
            let name = part_name(i);
            (base.join("raw").join(&name), format!("{SOURCE}/{name}"))
        }))
        .await?;
        // download_many returns completion order, but gzip needs archive order.
        parts.sort_unstable();
        tokio::task::spawn_blocking(move || idempotent(&output, |tmp| write_d1(&parts, tmp)))
            .await??;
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

fn part_name(i: u8) -> String {
    format!(
        "datasets_splits.{}{}",
        char::from(b'a' + i / 26),
        char::from(b'a' + i % 26)
    )
}

/// Stream the split archive into Parquet without staging an uncompressed CSV on disk.
fn write_d1(parts: &[PathBuf], output: &Path) -> Result<()> {
    let mut input: Box<dyn Read> = Box::new(io::empty());
    for path in parts {
        input = Box::new(input.chain(File::open(path)?));
    }
    let mut archive = Archive::new(GzDecoder::new(input));
    let mut entries = archive.entries()?;
    let csv = entries.next().context("empty TSM-Bench archive")??;
    ensure!(
        csv.path()?.as_ref() == Path::new("d1.csv"),
        "expected d1.csv in TSM-Bench archive"
    );

    let mut fields = vec![
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("id_station", DataType::Utf8, false),
    ];
    fields.extend((0..100).map(|i| Field::new(format!("s{i}"), DataType::Float64, false)));
    let schema = Arc::new(Schema::new(fields));
    let batches = ReaderBuilder::new(Arc::clone(&schema))
        .with_header(true)
        .with_header_validation(true)
        .with_batch_size(8192)
        .build(csv)?;
    let props = parquet_writer_properties()
        .set_max_row_group_row_count(Some(LOCAL_ROW_GROUP_ROWS))
        .build();
    let mut writer = ArrowWriter::try_new(File::create(output)?, schema, Some(props))?;
    for batch in batches {
        writer.write(&batch?)?;
    }
    // Read through the gzip trailer to verify its checksum before publishing the file.
    io::copy(&mut archive.into_inner(), &mut io::sink())?;
    writer.close()?;
    Ok(())
}
