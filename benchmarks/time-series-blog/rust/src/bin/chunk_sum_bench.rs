// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use futures::TryStreamExt;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use vortex::VortexSessionDefault;
use vortex::editions::{EditionSessionExt, UNSTABLE};
use vortex::file::OpenOptionsSessionExt;
use vortex::io::session::RuntimeSessionExt;
use vortex::scan::ScanRequest;
use vortex::session::VortexSession;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::{Accumulator, DynAccumulator, NumericalAggregateOpts};
use vortex_array::arrays::PrimitiveArray;
use vortex_array::stats::Stat;
use vortex_array::{ArrayRef, VortexSessionExecute};
use vortex_expr::col;
use vortex_mask::Mask;

const WARMUP: usize = 10;
const ITERS: usize = 100;
const CHUNK_LEN: usize = 65_536;
const WIN_START: usize = 10_000;
const WIN_END: usize = 10_655;

fn clear_all_stats(arr: &ArrayRef) {
    arr.statistics().clear(Stat::Sum);
    arr.statistics().clear(Stat::Max);
    arr.statistics().clear(Stat::Min);
    for ch in arr.children() {
        clear_all_stats(&ch);
    }
}

fn bench<F: FnMut() -> Result<f64>>(dataset: &str, pct: &str, engine: &str, mut f: F) -> Result<()> {
    let mut last = 0.0;
    for _ in 0..WARMUP {
        last = f()?;
    }
    let mut times = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        last = f()?;
        times.push(t0.elapsed().as_nanos() as f64 / 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[ITERS / 2];
    println!("ds={dataset:14} pct={pct:4} engine={engine:24} median_us={med:8.2} sum={last:.4}");
    Ok(())
}

async fn load_first_64k_chunk(
    session: &VortexSession,
    path: &std::path::Path,
    col_name: &str,
) -> Result<ArrayRef> {
    let ds = session.open_options().open_path(path).await?.data_source()?;
    let stream = ds
        .scan(ScanRequest {
            projection: col(col_name),
            row_range: Some(0..(CHUNK_LEN as u64)),
            ordered: true,
            ..Default::default()
        })
        .await?
        .into_array_stream();
    let chunks: Vec<ArrayRef> = stream.try_collect().await?;
    assert_eq!(chunks.len(), 1);
    Ok(chunks.into_iter().next().unwrap())
}

fn vortex_sum(chunk: &ArrayRef, mask: Option<&Mask>, session: &VortexSession) -> Result<f64> {
    let mut ctx = session.create_execution_ctx();
    clear_all_stats(chunk);
    let mut acc = Accumulator::try_new(Sum, NumericalAggregateOpts::default(), chunk.dtype().clone())?;
    match mask {
        None => acc.accumulate(chunk, &mut ctx)?,
        Some(m) => {
            let filtered = chunk.filter(m.clone())?;
            acc.accumulate(&filtered, &mut ctx)?;
        }
    }
    Ok(acc.finish()?.as_primitive().typed_value::<f64>().unwrap_or(0.0))
}

fn build_single_chunk_parquet(vals: &[f64], compression: Compression) -> Result<bytes::Bytes> {
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("v", arrow_schema::DataType::Float64, false),
    ]));
    let arr = Arc::new(arrow_array::Float64Array::from(vals.to_vec()));
    let batch = arrow_array::RecordBatch::try_new(schema.clone(), vec![arr])?;
    let props = WriterProperties::builder()
        .set_compression(compression)
        .set_max_row_group_row_count(Some(CHUNK_LEN))
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(bytes::Bytes::from(buf))
}

fn parquet_sum(pq_bytes: &bytes::Bytes, range: Option<(usize, usize)>) -> Result<f64> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(pq_bytes.clone())?
        .with_batch_size(CHUNK_LEN)
        .build()?;
    let mut sum = 0.0f64;
    let mut row = 0usize;
    for batch in reader {
        let b = batch?;
        let vals = b.column(0).as_primitive::<Float64Type>().values();
        match range {
            None => {
                for &v in vals.iter() {
                    sum += v;
                }
            }
            Some((s, e)) => {
                let lo = s.saturating_sub(row);
                let hi = e.saturating_sub(row).min(vals.len());
                if lo < hi {
                    for &v in &vals[lo..hi] {
                        sum += v;
                    }
                }
            }
        }
        row += vals.len();
    }
    Ok(sum)
}

#[tokio::main]
async fn main() -> Result<()> {
    let out_dir = PathBuf::from(
        std::env::var("OUT_DIR").unwrap_or_else(|_| "benchmarks/time-series-blog/out".into()),
    );
    let session = VortexSession::default().with_tokio();
    session.enable_edition(UNSTABLE)?;

    let mut mask_bools = vec![false; CHUNK_LEN];
    for b in &mut mask_bools[WIN_START..WIN_END] {
        *b = true;
    }
    let mask_1pct = Mask::from_iter(mask_bools);

    let datasets = [
        ("air_quality", "temp"),
        ("crypto_1s", "close"),
        ("taxi_ts", "trip_distance"),
        ("devops_tsbs", "cpu_util_pct"),
    ];

    let mut ctx = session.create_execution_ctx();
    for (name, col_name) in datasets {
        let p_btr = out_dir.join(format!("{name}_btrblocks_no_cd.vortex"));
        let p_cd = out_dir.join(format!("{name}_btrblocks_with_cd.vortex"));
        let p_cmp = out_dir.join(format!("{name}_compact.vortex"));
        if !p_btr.exists() {
            eprintln!("Skipping {name}: run compress_bench first");
            continue;
        }
        println!("\n=== {name}.{col_name} (65,536 f64s = 512 KiB raw) ===");
        let c_btr = load_first_64k_chunk(&session, &p_btr, col_name).await?;
        let c_cd = load_first_64k_chunk(&session, &p_cd, col_name).await?;
        let c_cmp = load_first_64k_chunk(&session, &p_cmp, col_name).await?;

        let raw_prim = c_btr.clone().execute::<PrimitiveArray>(&mut ctx)?;
        let raw_vals = raw_prim.as_slice::<f64>();
        let pq_zstd3 = build_single_chunk_parquet(
            raw_vals,
            Compression::ZSTD(parquet::basic::ZstdLevel::try_new(3)?),
        )?;
        let pq_uncomp = build_single_chunk_parquet(raw_vals, Compression::UNCOMPRESSED)?;

        for (pct, mask_opt, range_opt) in [
            ("100%", None, None),
            ("1%", Some(&mask_1pct), Some((WIN_START, WIN_END))),
        ] {
            bench(name, pct, "vortex_btrblocks", || vortex_sum(&c_btr, mask_opt, &session))?;
            bench(name, pct, "vortex_btrblocks_cd", || vortex_sum(&c_cd, mask_opt, &session))?;
            bench(name, pct, "vortex_compact_pco", || vortex_sum(&c_cmp, mask_opt, &session))?;
            bench(name, pct, "parquet_zstd3", || parquet_sum(&pq_zstd3, range_opt))?;
            bench(name, pct, "parquet_uncomp", || parquet_sum(&pq_uncomp, range_opt))?;
        }
    }
    Ok(())
}
