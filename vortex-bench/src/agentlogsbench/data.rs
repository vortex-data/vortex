// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts AgentLogsBench NDJSON shards into Parquet files with 22 promoted columns plus a
//! dynamic `payload` Variant column.

use std::borrow::Cow;
use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_array::Date32Array;
use arrow_array::Float64Array;
use arrow_array::Int32Array;
use arrow_array::Int64Array;
use arrow_array::RecordBatch;
use arrow_array::StringArray;
use arrow_array::TimestampMicrosecondArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Schema;
use arrow_schema::TimeUnit;
use flate2::read::MultiGzDecoder;
use parquet::arrow::ArrowWriter;
use parquet_variant_compute::json_to_variant;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::utils::parquet::parquet_writer_properties;

/// Rows batched per Parquet row group.
const ROWS_PER_BATCH: usize = 65_536;

#[derive(Deserialize)]
struct RawObservation<'a> {
    #[serde(borrow)]
    event_time: &'a str,
    #[serde(borrow)]
    biz_date: &'a str,
    #[serde(borrow)]
    trace_id: &'a str,
    #[serde(borrow)]
    session_id: &'a str,
    #[serde(borrow)]
    observation_id: &'a str,
    #[serde(borrow)]
    parent_observation_id: Option<&'a str>,
    seq_no: i32,
    #[serde(borrow)]
    r#type: &'a str,
    #[serde(borrow)]
    status: &'a str,
    #[serde(borrow)]
    tenant: &'a str,
    #[serde(borrow)]
    app: &'a str,
    #[serde(borrow)]
    environment: &'a str,
    #[serde(borrow)]
    task_category: &'a str,
    #[serde(borrow)]
    trace_archetype: &'a str,
    #[serde(borrow)]
    model: &'a str,
    #[serde(borrow)]
    tool_name: Option<Cow<'a, str>>,
    #[serde(borrow)]
    input: Option<Cow<'a, str>>,
    #[serde(borrow)]
    output: Option<Cow<'a, str>>,
    input_tokens: i64,
    output_tokens: i64,
    total_cost: f64,
    latency_ms: i32,
    #[serde(borrow)]
    payload: &'a RawValue,
}

/// Converts a civil date `(year, month, day)` to days since Unix epoch (`1970-01-01`).
fn days_from_civil(year: i32, month: u32, day: u32) -> i32 {
    let y = year - i32::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32;
    let m = month;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i32) - 719_468
}

fn parse_date32(s: &str) -> anyhow::Result<i32> {
    let b = s.as_bytes();
    anyhow::ensure!(b.len() >= 10 && b[4] == b'-' && b[7] == b'-', "invalid date: {s}");
    let year: i32 = s[0..4].parse()?;
    let month: u32 = s[5..7].parse()?;
    let day: u32 = s[8..10].parse()?;
    Ok(days_from_civil(year, month, day))
}

fn parse_timestamp_micros(s: &str) -> anyhow::Result<i64> {
    let b = s.as_bytes();
    anyhow::ensure!(
        b.len() >= 19 && (b[10] == b' ' || b[10] == b'T') && b[13] == b':' && b[16] == b':',
        "invalid timestamp: {s}"
    );
    let days = i64::from(parse_date32(&s[0..10])?);
    let hour: i64 = s[11..13].parse()?;
    let minute: i64 = s[14..16].parse()?;
    let second: i64 = s[17..19].parse()?;
    let secs = days * 86_400 + hour * 3_600 + minute * 60 + second;
    Ok(secs * 1_000_000)
}

/// Converts an AgentLogsBench `.ndjson` or `.ndjson.gz` shard into a Parquet file.
pub(super) fn convert_ndjson_to_parquet(
    ndjson_path: &Path,
    parquet_path: &Path,
) -> anyhow::Result<()> {
    let file = File::open(ndjson_path)?;
    let reader: Box<dyn BufRead> = if ndjson_path
        .extension()
        .is_some_and(|ext| ext == "gz")
    {
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, file))
    };

    let mut writer: Option<ArrowWriter<File>> = None;
    let mut lines = Vec::with_capacity(ROWS_PER_BATCH);

    let mut flush = |lines: &mut Vec<String>| -> anyhow::Result<()> {
        let batch = build_batch(lines)?;
        lines.clear();
        let writer = match writer.as_mut() {
            Some(writer) => writer,
            None => {
                let properties = parquet_writer_properties()
                    .set_max_row_group_row_count(Some(ROWS_PER_BATCH))
                    .build();
                writer.insert(ArrowWriter::try_new(
                    File::create(parquet_path)?,
                    batch.schema(),
                    Some(properties),
                )?)
            }
        };
        writer.write(&batch)?;
        Ok(())
    };

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        lines.push(line);
        if lines.len() == ROWS_PER_BATCH {
            flush(&mut lines)?;
        }
    }
    if !lines.is_empty() {
        flush(&mut lines)?;
    }

    writer
        .ok_or_else(|| anyhow::anyhow!("{} holds no observations", ndjson_path.display()))?
        .close()?;
    Ok(())
}

fn build_batch(lines: &[String]) -> anyhow::Result<RecordBatch> {
    let n = lines.len();
    let mut event_time = Vec::with_capacity(n);
    let mut biz_date = Vec::with_capacity(n);
    let mut trace_id = Vec::with_capacity(n);
    let mut session_id = Vec::with_capacity(n);
    let mut observation_id = Vec::with_capacity(n);
    let mut parent_observation_id = Vec::with_capacity(n);
    let mut seq_no = Vec::with_capacity(n);
    let mut obs_type = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);
    let mut tenant = Vec::with_capacity(n);
    let mut app = Vec::with_capacity(n);
    let mut environment = Vec::with_capacity(n);
    let mut task_category = Vec::with_capacity(n);
    let mut trace_archetype = Vec::with_capacity(n);
    let mut model = Vec::with_capacity(n);
    let mut tool_name = Vec::with_capacity(n);
    let mut input = Vec::with_capacity(n);
    let mut output = Vec::with_capacity(n);
    let mut input_tokens = Vec::with_capacity(n);
    let mut output_tokens = Vec::with_capacity(n);
    let mut total_cost = Vec::with_capacity(n);
    let mut latency_ms = Vec::with_capacity(n);
    let mut payload_json = Vec::with_capacity(n);

    for line in lines {
        let row: RawObservation<'_> = serde_json::from_str(line)?;
        event_time.push(parse_timestamp_micros(row.event_time)?);
        biz_date.push(parse_date32(row.biz_date)?);
        trace_id.push(row.trace_id);
        session_id.push(row.session_id);
        observation_id.push(row.observation_id);
        parent_observation_id.push(row.parent_observation_id);
        seq_no.push(row.seq_no);
        obs_type.push(row.r#type);
        status.push(row.status);
        tenant.push(row.tenant);
        app.push(row.app);
        environment.push(row.environment);
        task_category.push(row.task_category);
        trace_archetype.push(row.trace_archetype);
        model.push(row.model);
        tool_name.push(row.tool_name);
        input.push(row.input);
        output.push(row.output);
        input_tokens.push(row.input_tokens);
        output_tokens.push(row.output_tokens);
        total_cost.push(row.total_cost);
        latency_ms.push(row.latency_ms);
        payload_json.push(row.payload.get());
    }

    let payload_strings: ArrayRef = Arc::new(StringArray::from(payload_json));
    let payload_variant = json_to_variant(&payload_strings)?;

    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("biz_date", DataType::Date32, false),
        Field::new("trace_id", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, false),
        Field::new("observation_id", DataType::Utf8, false),
        Field::new("parent_observation_id", DataType::Utf8, true),
        Field::new("seq_no", DataType::Int32, false),
        Field::new("type", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("tenant", DataType::Utf8, false),
        Field::new("app", DataType::Utf8, false),
        Field::new("environment", DataType::Utf8, false),
        Field::new("task_category", DataType::Utf8, false),
        Field::new("trace_archetype", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("tool_name", DataType::Utf8, true),
        Field::new("input", DataType::Utf8, true),
        Field::new("output", DataType::Utf8, true),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("total_cost", DataType::Float64, false),
        Field::new("latency_ms", DataType::Int32, false),
        payload_variant.field("payload"),
    ]));

    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from(event_time)),
        Arc::new(Date32Array::from(biz_date)),
        Arc::new(StringArray::from(trace_id)),
        Arc::new(StringArray::from(session_id)),
        Arc::new(StringArray::from(observation_id)),
        Arc::new(StringArray::from(parent_observation_id)),
        Arc::new(Int32Array::from(seq_no)),
        Arc::new(StringArray::from(obs_type)),
        Arc::new(StringArray::from(status)),
        Arc::new(StringArray::from(tenant)),
        Arc::new(StringArray::from(app)),
        Arc::new(StringArray::from(environment)),
        Arc::new(StringArray::from(task_category)),
        Arc::new(StringArray::from(trace_archetype)),
        Arc::new(StringArray::from(model)),
        Arc::new(StringArray::from_iter(tool_name.iter().map(|v| v.as_deref()))),
        Arc::new(StringArray::from_iter(input.iter().map(|v| v.as_deref()))),
        Arc::new(StringArray::from_iter(output.iter().map(|v| v.as_deref()))),
        Arc::new(Int64Array::from(input_tokens)),
        Arc::new(Int64Array::from(output_tokens)),
        Arc::new(Float64Array::from(total_cost)),
        Arc::new(Int32Array::from(latency_ms)),
        Arc::new(payload_variant.into_inner()),
    ];

    Ok(RecordBatch::try_new(schema, columns)?)
}
