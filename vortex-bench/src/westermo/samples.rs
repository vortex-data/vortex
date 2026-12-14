// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reshape the wide node_exporter CSVs into one Arrow batch per series.

use std::fs::File;
use std::io::Seek;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::LazyLock;

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use arrow_array::ArrayRef;
use arrow_array::DictionaryArray;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchIterator;
use arrow_array::RecordBatchReader;
use arrow_array::StringArray;
use arrow_array::StructArray;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::types::UInt32Type;
use arrow_csv::ReaderBuilder;
use arrow_csv::reader::Format;
use arrow_schema::ArrowError;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use arrow_schema::SchemaRef;
use arrow_select::concat::concat_batches;

/// Label names in Prometheus order: sorted by name, so `__name__` comes first.
const LABEL_NAMES: &[&str] = &["__name__", "instance", "job"];

/// The `job` label value. Every series in the data set was scraped from node_exporter.
pub(super) const JOB: &str = "node";

fn label_fields() -> Fields {
    LABEL_NAMES
        .iter()
        .map(|name| {
            Field::new(
                *name,
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                false,
            )
        })
        .collect()
}

/// One row per sample: the series labels, a timestamp and a float64 value.
///
/// `ts` is int64 milliseconds, the type Prometheus itself uses for sample timestamps. It also
/// keeps the queries portable across DataFusion and DuckDB, which spell timestamp literals and
/// time bucketing differently.
pub(super) static SAMPLES_SCHEMA: LazyLock<Schema> = LazyLock::new(|| {
    Schema::new(vec![
        Field::new("labels", DataType::Struct(label_fields()), false),
        Field::new("ts", DataType::Int64, false),
        Field::new("value", DataType::Float64, false),
    ])
});

struct Series {
    metric: String,
    instance: String,
    timestamps_ms: ArrayRef,
    values: ArrayRef,
}

fn read_system(path: &Path) -> Result<Vec<Series>> {
    let instance = path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("missing system name")?;
    let mut file = File::open(path)?;
    // Some systems omit sys-thermal. Read their own headers, but always use float64 for
    // metrics, even when the first readings happen to be integers.
    let format = Format::default().with_header(true);
    let (header, _) = format.infer_schema(&mut file, Some(0))?;
    let mut names = header.fields().iter().map(|field| field.name());
    ensure!(
        names.next().map(String::as_str) == Some("timestamp"),
        "expected timestamp column"
    );
    let mut fields = vec![Field::new("timestamp", DataType::Int64, false)];
    fields.extend(names.map(|name| Field::new(name, DataType::Float64, false)));
    let schema = Arc::new(Schema::new(fields));
    file.rewind()?;
    let reader = ReaderBuilder::new(Arc::clone(&schema))
        .with_format(format)
        .with_batch_size(128 * 1024)
        .build(file)?;
    let batches = reader.collect::<Result<Vec<_>, _>>()?;
    let table = concat_batches(&schema, &batches)?;
    let seconds = table.column(0).as_primitive::<Int64Type>();
    let millis: Int64Array = seconds.try_unary(|ts| {
        ts.checked_mul(1000)
            .context("timestamp overflows milliseconds")
    })?;
    let timestamps_ms: ArrayRef = Arc::new(millis);
    Ok(schema
        .fields()
        .iter()
        .zip(table.columns())
        .skip(1)
        .map(|(field, column)| Series {
            metric: field.name().replace('-', "_"),
            instance: instance.to_owned(),
            timestamps_ms: Arc::clone(&timestamps_ms),
            values: Arc::clone(column),
        })
        .collect())
}

impl Series {
    fn into_batch(self, schema: SchemaRef) -> Result<RecordBatch, ArrowError> {
        let keys = UInt32Array::from(vec![0; self.values.len()]);
        let labels = [self.metric.as_str(), self.instance.as_str(), JOB]
            .into_iter()
            .map(|value| -> Result<ArrayRef, ArrowError> {
                let dictionary = Arc::new(StringArray::from(vec![value]));
                Ok(Arc::new(DictionaryArray::<UInt32Type>::try_new(
                    keys.clone(),
                    dictionary,
                )?))
            })
            .collect::<Result<Vec<_>, ArrowError>>()?;
        let labels = StructArray::try_new(label_fields(), labels, None)?;
        RecordBatch::try_new(
            schema,
            vec![Arc::new(labels), self.timestamps_ms, self.values],
        )
    }
}

/// Read the per-system files in parallel and order series by their Prometheus label sets.
pub(super) fn sample_batches(inputs: &[PathBuf]) -> Result<impl RecordBatchReader> {
    let mut series = std::thread::scope(|scope| -> Result<Vec<Series>> {
        let handles = inputs
            .iter()
            .map(|path| {
                scope.spawn(move || {
                    read_system(path).with_context(|| format!("reading {}", path.display()))
                })
            })
            .collect::<Vec<_>>();
        let mut series = Vec::new();
        for handle in handles {
            series.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("CSV reader panicked"))??,
            );
        }
        Ok(series)
    })?;
    series.sort_by(|a, b| (&a.metric, &a.instance).cmp(&(&b.metric, &b.instance)));
    let schema = Arc::new(SAMPLES_SCHEMA.clone());
    let batch_schema = Arc::clone(&schema);
    let batches = series
        .into_iter()
        .map(move |s| s.into_batch(Arc::clone(&batch_schema)));
    Ok(RecordBatchIterator::new(batches, schema))
}
