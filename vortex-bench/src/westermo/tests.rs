// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs;

use arrow_array::Array;
use arrow_array::RecordBatchReader;
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::types::Int64Type;
use arrow_array::types::UInt32Type;
use arrow_ipc::reader::FileReader;
use rstest::rstest;

use super::samples::JOB;
use super::*;
use crate::parquet_copies::SizeFormat;
use crate::parquet_copies::write_size_format;

#[tokio::test]
async fn preserves_existing_data_in_a_custom_directory() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let parquet = dir.path().join("parquet");
    fs::create_dir(&parquet)?;
    let samples = parquet.join("samples.parquet");
    fs::write(&samples, b"existing samples")?;
    let sibling = dir.path().join("unrelated");
    fs::create_dir(&sibling)?;

    let url = Url::from_directory_path(dir.path()).expect("absolute temporary directory");
    let benchmark = WestermoBenchmark::new(Some(url.as_str()))?;
    benchmark.generate_base_data().await?;

    assert_eq!(fs::read(samples)?, b"existing samples");
    assert!(sibling.is_dir());
    Ok(())
}

#[test]
fn westermo_query_ids_match_the_workload() -> Result<()> {
    let benchmark = WestermoBenchmark::new(None)?;
    let queries = benchmark.queries()?;
    assert_eq!(queries.len(), 15);
    for (id, sql) in queries {
        assert!(sql.contains(&format!("-- Q{id}:")));
    }
    Ok(())
}

const CSV: &str = "timestamp,load-1m,sys-mem-total\n0,0.22,16662700032\n30,0.26,16662700032\n90,0.5,16662700032\n";

#[rstest]
#[case::short("0,0.1")]
#[case::one_extra("0,0.1,0.2,0.3")]
#[case::multiple_extra("0,0.1,0.2,0.3,0.4")]
#[case::trailing_comma("0,0.1,0.2,")]
fn rejects_wrong_row_width(#[case] row: &str) -> Result<()> {
    let csv = format!("timestamp,load-1m,load-5m\n{row}\n");
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("system-1.csv");
    fs::write(&path, csv)?;
    assert!(sample_batches(&[path]).is_err());
    Ok(())
}

#[test]
fn rejects_missing_timestamp_column() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("system-1.csv");
    fs::write(&path, "load-1m,load-5m\n0.1,0.2\n")?;
    assert!(sample_batches(&[path]).is_err());
    Ok(())
}

#[test]
fn sample_batches_follow_label_order_and_preserve_gaps() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let inputs = [
        dir.path().join("system-7.csv"),
        dir.path().join("system-1.csv"),
    ];
    for input in &inputs {
        fs::write(input, CSV)?;
    }
    let reader = sample_batches(&inputs)?;
    let schema = reader.schema();
    assert_eq!(schema.as_ref(), &*SAMPLES_SCHEMA);
    let batches = reader.collect::<Result<Vec<_>, _>>()?;
    let expected = [
        ("load_1m", "system-1"),
        ("load_1m", "system-7"),
        ("sys_mem_total", "system-1"),
        ("sys_mem_total", "system-7"),
    ];
    assert_eq!(batches.len(), expected.len());
    for (batch, (metric, instance)) in batches.iter().zip(expected) {
        assert_eq!(batch.schema(), schema);
        assert_eq!(batch.num_rows(), 3);
        let labels = batch.column(0).as_struct();
        for (column, label) in [metric, instance, JOB].into_iter().enumerate() {
            let dict = labels.column(column).as_dictionary::<UInt32Type>();
            let values = dict.values().as_string::<i32>();
            assert_eq!(values.len(), 1);
            assert_eq!(values.value(0), label);
        }
        let values = batch.column(2).as_primitive::<Float64Type>();
        let expected_values = if metric == "load_1m" {
            [0.22, 0.26, 0.5]
        } else {
            [16_662_700_032.0; 3]
        };
        assert_eq!(values.values().as_ref(), &expected_values);
        let ts = batch.column(1).as_primitive::<Int64Type>();
        assert_eq!(ts.values().as_ref(), &[0, 30_000, 90_000]);
    }
    Ok(())
}

#[test]
fn ipc_export_keeps_labels_when_row_group_dictionaries_change() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("system-1.csv");
    fs::write(&input, CSV)?;
    let parquet = dir.path().join("parquet");
    fs::create_dir(&parquet)?;
    write_parquet_batches(
        &parquet.join("samples.parquet"),
        sample_batches(&[input])?,
        3,
    )?;
    write_size_format(dir.path(), SizeFormat::ArrowIpc)?;

    let file = fs::File::open(dir.path().join("arrow-ipc/samples.arrow"))?;
    let mut metrics = Vec::new();
    for batch in FileReader::try_new(file, None)? {
        let batch = batch?;
        let labels = batch.column(0).as_struct();
        let names = labels.column(0).as_string::<i32>();
        metrics.extend(names.iter().flatten().map(str::to_owned));
    }
    assert_eq!(
        metrics,
        [
            "load_1m",
            "load_1m",
            "load_1m",
            "sys_mem_total",
            "sys_mem_total",
            "sys_mem_total"
        ]
    );
    Ok(())
}
