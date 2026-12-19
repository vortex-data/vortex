// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The `cpu-only` use case of the [Time Series Benchmark Suite](https://github.com/timescale/tsbs).
//!
//! TSBS simulates CPU metrics for a fleet of hosts: one row per host every 10 seconds, ten host
//! tags and ten CPU usage metrics. This suite uses TSBS's canonical configuration of 4,000 hosts
//! over three days, and runs one query of each of its 15 DevOps query types.

use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::LazyLock;

use anyhow::Context;
use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::builder::Float64Builder;
use arrow_array::builder::StringBuilder;
use arrow_array::builder::TimestampMicrosecondBuilder;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use arrow_schema::TimeUnit;
use parquet::arrow::ArrowWriter;
use tracing::info;
use url::Url;

use crate::Benchmark;
use crate::BenchmarkDataset;
use crate::Format;
use crate::TableSpec;
use crate::utils::file::idempotent;
use crate::utils::file::resolve_data_url;
use crate::utils::parquet::LOCAL_ROW_GROUP_ROWS;
use crate::utils::parquet::parquet_writer_properties;
use crate::utils::parquet::prepare_parquet_dir;
use crate::utils::parquet::remove_stale_parquet;

const TSBS_NAME: &str = "tsbs";

/// TSBS commit the data generator is built from, pinned so the data cannot drift.
const TSBS_COMMIT: &str = "8323e59c74027b108f4ad5ec5d3e498b0101a02e";

/// Generator arguments. The queries in `sql/tsbs.sql` were generated for this exact configuration.
const GENERATOR_ARGS: &[&str] = &[
    "--use-case=cpu-only",
    "--seed=123",
    "--scale=4000",
    "--timestamp-start=2016-01-01T00:00:00Z",
    "--timestamp-end=2016-01-04T00:00:00Z",
    "--log-interval=10s",
    "--format=timescaledb",
];

/// 4,000 hosts with one reading every 10 seconds for three days, end exclusive.
const EXPECTED_ROWS: u64 = 4_000 * 3 * 24 * 60 * 6;

const TAGS: [&str; 10] = [
    "hostname",
    "region",
    "datacenter",
    "rack",
    "os",
    "arch",
    "team",
    "service",
    "service_version",
    "service_environment",
];

const METRICS: [&str; 10] = [
    "usage_user",
    "usage_system",
    "usage_idle",
    "usage_nice",
    "usage_iowait",
    "usage_irq",
    "usage_softirq",
    "usage_steal",
    "usage_guest",
    "usage_guest_nice",
];

/// The `cpu` table, typed as TSBS's TimescaleDB loader creates it: tags as text, metrics as
/// double precision.
static CPU_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let fields = [Field::new(
        "time",
        DataType::Timestamp(TimeUnit::Microsecond, None),
        false,
    )]
    .into_iter()
    .chain(
        TAGS.iter()
            .map(|tag| Field::new(*tag, DataType::Utf8, false)),
    )
    .chain(
        METRICS
            .iter()
            .map(|metric| Field::new(*metric, DataType::Float64, false)),
    )
    .collect::<Vec<_>>();
    Arc::new(Schema::new(fields))
});

/// TSBS `cpu-only` with the 15 DevOps queries.
pub struct TsbsBenchmark {
    data_url: Url,
    generate: bool,
}

impl TsbsBenchmark {
    /// A supplied data directory already contains the prepared files.
    pub fn new(remote_data_dir: Option<&str>) -> anyhow::Result<Self> {
        Ok(Self {
            data_url: resolve_data_url(remote_data_dir, TSBS_NAME)?,
            generate: remote_data_dir.is_none(),
        })
    }
}

#[async_trait::async_trait]
impl Benchmark for TsbsBenchmark {
    fn doc_path(&self) -> &'static str {
        "vortex-bench/sql/tsbs.md"
    }

    fn queries(&self) -> anyhow::Result<Vec<(usize, String)>> {
        Ok(include_str!("../../sql/tsbs.sql")
            .split_terminator(';')
            .map(str::trim)
            .filter(|sql| !sql.is_empty())
            .map(str::to_owned)
            .enumerate()
            .collect())
    }

    async fn generate_base_data(&self) -> anyhow::Result<()> {
        if !self.generate {
            return Ok(());
        }
        let dir = self
            .data_url
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("Invalid local data URL: {}", self.data_url))?
            .join(Format::Parquet.name());
        let path = dir.join("cpu.parquet");
        // The CI cache restores the Parquet file without the directory's layout marker.
        remove_stale_parquet(&path)?;
        if path.exists() {
            return Ok(());
        }
        prepare_parquet_dir(&dir, LOCAL_ROW_GROUP_ROWS)?;
        tokio::task::spawn_blocking(move || idempotent(&path, generate_cpu_parquet)).await??;
        Ok(())
    }

    fn dataset(&self) -> BenchmarkDataset {
        BenchmarkDataset::Tsbs
    }

    fn dataset_name(&self) -> &str {
        TSBS_NAME
    }

    fn dataset_display(&self) -> String {
        TSBS_NAME.to_string()
    }

    fn data_url(&self) -> &Url {
        &self.data_url
    }

    fn table_specs(&self) -> Vec<TableSpec> {
        vec![TableSpec::new("cpu", Some(CPU_SCHEMA.as_ref().clone()))]
    }
}

fn generate_cpu_parquet(path: &Path) -> anyhow::Result<()> {
    let properties = parquet_writer_properties()
        .set_max_row_group_row_count(Some(LOCAL_ROW_GROUP_ROWS))
        .build();
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&CPU_SCHEMA), Some(properties))?;

    info!("Generating TSBS cpu-only data with tsbs_generate_data at {TSBS_COMMIT}");
    let mut child = Command::new("go")
        .arg("run")
        .arg(format!(
            "github.com/timescale/tsbs/cmd/tsbs_generate_data@{TSBS_COMMIT}"
        ))
        // TSBS seeds math/rand globally. Keep rand.Seed effective on Go 1.24+.
        .env("GODEBUG", "randseednop=0")
        .args(GENERATOR_ARGS)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .context("Failed to run `go`. Generating TSBS data needs a Go toolchain on PATH")?;
    let stdout = child
        .stdout
        .take()
        .context("Failed to open tsbs_generate_data stdout")?;

    let result = parse_tsbs_output(BufReader::new(stdout), LOCAL_ROW_GROUP_ROWS, |batch| {
        writer.write(&batch)?;
        Ok(())
    });
    if result.is_err() {
        drop(child.kill());
    }
    let status = child.wait()?;
    let rows = result?;
    anyhow::ensure!(status.success(), "tsbs_generate_data failed with {status}");
    anyhow::ensure!(
        rows == EXPECTED_ROWS,
        "TSBS row-count mismatch: expected {EXPECTED_ROWS}, got {rows}"
    );

    writer.close()?;
    Ok(())
}

/// TSBS emits two header lines followed by one tags line and one CPU line per reading.
fn parse_tsbs_output(
    reader: impl BufRead,
    rows_per_batch: usize,
    mut on_batch: impl FnMut(RecordBatch) -> anyhow::Result<()>,
) -> anyhow::Result<u64> {
    let mut lines = reader
        .lines()
        .filter(|line| !matches!(line, Ok(s) if s.is_empty()));
    let tags_header = lines.next().context("Missing TSBS tags header")??;
    let cpu_header = lines.next().context("Missing TSBS CPU header")??;
    anyhow::ensure!(
        tags_header == format!("tags,{} string", TAGS.join(" string,")),
        "Unexpected TSBS tags header: {tags_header}"
    );
    anyhow::ensure!(
        cpu_header == format!("cpu,{}", METRICS.join(",")),
        "Unexpected TSBS CPU header: {cpu_header}"
    );

    let mut rows = 0;
    loop {
        let mut times = TimestampMicrosecondBuilder::with_capacity(rows_per_batch);
        let mut tags =
            TAGS.map(|_| StringBuilder::with_capacity(rows_per_batch, rows_per_batch * 16));
        let mut metrics = METRICS.map(|_| Float64Builder::with_capacity(rows_per_batch));
        for _ in 0..rows_per_batch {
            let Some(line) = lines.next().transpose()? else {
                break;
            };
            let mut pairs = line
                .strip_prefix("tags,")
                .context("Expected TSBS tags")?
                .split(',');
            for (tag, column) in TAGS.into_iter().zip(&mut tags) {
                let value = pairs
                    .next()
                    .and_then(|pair| pair.strip_prefix(tag))
                    .and_then(|suffix| suffix.strip_prefix('='))
                    .with_context(|| format!("Expected TSBS tag {tag}"))?;
                column.append_value(value);
            }
            anyhow::ensure!(pairs.next().is_none(), "Extra TSBS tag");

            let line = lines.next().context("Missing TSBS CPU reading")??;
            let mut values = line
                .strip_prefix("cpu,")
                .context("Expected TSBS CPU reading")?
                .split(',');
            let nanos = values
                .next()
                .context("Missing TSBS timestamp")?
                .parse::<i64>()?;
            times.append_value(nanos / 1_000);
            for column in &mut metrics {
                let value = values.next().context("Missing TSBS metric")?;
                column.append_value(value.parse::<f64>()?);
            }
            anyhow::ensure!(values.next().is_none(), "Extra TSBS metric");
        }

        let times = times.finish();
        let len = times.len();
        if len == 0 {
            break;
        }
        let columns = std::iter::once(Arc::new(times) as ArrayRef)
            .chain(tags.map(|mut builder| Arc::new(builder.finish()) as ArrayRef))
            .chain(metrics.map(|mut builder| Arc::new(builder.finish()) as ArrayRef))
            .collect();
        on_batch(RecordBatch::try_new(Arc::clone(&CPU_SCHEMA), columns)?)?;
        rows += len as u64;
        if len < rows_per_batch {
            break;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Float64Type;
    use arrow_array::types::TimestampMicrosecondType;

    use super::*;

    const SAMPLE: &str = "\
tags,hostname string,region string,datacenter string,rack string,os string,arch string,team string,service string,service_version string,service_environment string
cpu,usage_user,usage_system,usage_idle,usage_nice,usage_iowait,usage_irq,usage_softirq,usage_steal,usage_guest,usage_guest_nice

tags,hostname=host_0,region=eu-central-1,datacenter=eu-central-1a,rack=6,os=Ubuntu15.10,arch=x86,team=SF,service=19,service_version=1,service_environment=test
cpu,1451606400000000000,58,2,24,61,22,63,6,44,80,38
tags,hostname=host_1,region=us-west-1,datacenter=us-west-1a,rack=41,os=Ubuntu15.10,arch=x64,team=NYC,service=9,service_version=1,service_environment=staging
cpu,1451606400000000000,84,11,53,87,29,20,54,77,53,74
tags,hostname=host_0,region=eu-central-1,datacenter=eu-central-1a,rack=6,os=Ubuntu15.10,arch=x86,team=SF,service=19,service_version=1,service_environment=test
cpu,1451606410000000000,59,4,25,60,23,62,5,47,80,38
";

    #[test]
    fn parses_generator_output_into_cpu_batches() -> anyhow::Result<()> {
        let mut batches = Vec::new();
        let rows = parse_tsbs_output(SAMPLE.as_bytes(), 2, |batch| {
            batches.push(batch);
            Ok(())
        })?;

        assert_eq!(rows, 3);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].num_rows(), 2);
        assert_eq!(batches[1].num_rows(), 1);

        let time = batches[0]
            .column(0)
            .as_primitive::<TimestampMicrosecondType>();
        assert_eq!(time.value(0), 1_451_606_400_000_000);
        let hostname = batches[0].column_by_name("hostname").context("hostname")?;
        assert_eq!(hostname.as_string::<i32>().value(1), "host_1");
        let guest = batches[1]
            .column_by_name("usage_guest_nice")
            .context("usage_guest_nice")?;
        assert_eq!(guest.as_primitive::<Float64Type>().value(0), 38.0);
        Ok(())
    }

    #[test]
    fn rejects_unexpected_headers() {
        let sample = SAMPLE.replace("usage_user,usage_system", "usage_system,usage_user");
        assert!(parse_tsbs_output(sample.as_bytes(), 2, |_| Ok(())).is_err());
    }

    #[test]
    fn rejects_a_reading_without_its_own_tags() {
        let sample = format!("{SAMPLE}cpu,1451606420000000000,60,4,25,60,23,62,5,47,80,38");
        assert!(parse_tsbs_output(sample.as_bytes(), 2, |_| Ok(())).is_err());
    }
}
