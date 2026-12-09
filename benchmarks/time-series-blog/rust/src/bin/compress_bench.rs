// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use futures::StreamExt;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use vortex::VortexSessionDefault;
use vortex::array::stream::{ArrayStreamAdapter, ArrayStreamExt};
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::editions::{EditionSessionExt, UNSTABLE};
use vortex::error::vortex_err;
use vortex::file::{OpenOptionsSessionExt, WriteOptionsSessionExt, WriteStrategyBuilder};
use vortex::io::session::RuntimeSessionExt;
use vortex::scan::ScanRequest;
use vortex::session::VortexSession;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::{PrimitiveArray, StructArray};
use vortex_array::VortexSessionExecute;
use vortex_arrow::{ArrowSession, ArrowSessionExt};
use vortex_btrblocks::{CompressionSessionExt, SchemeExt};

async fn read_parquet_struct(session: &VortexSession, input: &Path) -> Result<StructArray> {
    let file = File::open(input).await?;
    let pq = ParquetRecordBatchStreamBuilder::new(file)
        .await?
        .with_batch_size(65_536);
    let dtype = session.arrow().from_arrow_schema(pq.schema().as_ref())?;
    let arrow_session = ArrowSession::clone(&session.arrow());
    let stream = pq
        .build()?
        .map(move |rb| {
            rb.map_err(|e| vortex_err!(External: e)).and_then(|rb| {
                let schema = rb.schema();
                arrow_session.from_arrow_record_batch(rb, &schema)
            })
        })
        .boxed();
    let arr = ArrayStreamAdapter::new(dtype, stream).read_all().await?;
    let mut ctx = session.create_execution_ctx();
    Ok(arr.execute::<StructArray>(&mut ctx)?)
}

async fn write_variant(
    session: &VortexSession,
    input: &Path,
    output: &Path,
    variant: &str,
) -> Result<(u64, u128)> {
    let t0 = Instant::now();
    let file = File::open(input).await?;
    let pq = ParquetRecordBatchStreamBuilder::new(file)
        .await?
        .with_batch_size(65_536);
    let dtype = session.arrow().from_arrow_schema(pq.schema().as_ref())?;
    let arrow_session = ArrowSession::clone(&session.arrow());
    let stream = pq
        .build()?
        .map(move |rb| {
            rb.map_err(|e| vortex_err!(External: e)).and_then(|rb| {
                let schema = rb.schema();
                arrow_session.from_arrow_record_batch(rb, &schema)
            })
        })
        .boxed();

    let mut sb = WriteStrategyBuilder::from_session(session).with_row_block_size(65_536);
    match variant {
        "btrblocks_no_cd" => {
            let excluded: Vec<_> = session
                .compression()
                .schemes()
                .into_iter()
                .filter(|s| {
                    let n = s.scheme_name().to_lowercase();
                    n.contains("pco") || n.contains("zstd") || n.contains("chunk_delta")
                })
                .map(|s| s.id())
                .collect();
            let comp = BtrBlocksCompressorBuilder::from_session(session).exclude_schemes(excluded);
            sb = sb.with_btrblocks_builder(comp);
        }
        "btrblocks_with_cd" => {
            let excluded: Vec<_> = session
                .compression()
                .schemes()
                .into_iter()
                .filter(|s| {
                    let n = s.scheme_name().to_lowercase();
                    n.contains("pco") || n.contains("zstd")
                })
                .map(|s| s.id())
                .collect();
            let comp = BtrBlocksCompressorBuilder::from_session(session).exclude_schemes(excluded);
            sb = sb.with_btrblocks_builder(comp);
        }
        "compact" => {
            let comp = BtrBlocksCompressorBuilder::from_session(session).with_compact();
            sb = sb.with_btrblocks_builder(comp);
        }
        other => anyhow::bail!("unknown variant {other}"),
    }

    let mut out = File::create(output).await?;
    session
        .write_options()
        .with_strategy(sb.build())
        .write(&mut out, ArrayStreamAdapter::new(dtype, stream))
        .await?;
    out.shutdown().await?;
    Ok((std::fs::metadata(output)?.len(), t0.elapsed().as_millis()))
}

async fn verify_lossless(
    session: &VortexSession,
    expected: &StructArray,
    vortex_path: &Path,
) -> Result<()> {
    let f = session.open_options().open_path(vortex_path).await?;
    let arr = f
        .data_source()?
        .scan(ScanRequest {
            ordered: true,
            ..Default::default()
        })
        .await?
        .into_array_stream()
        .read_all()
        .await?;
    let mut ctx = session.create_execution_ctx();
    let actual = arr.execute::<StructArray>(&mut ctx)?;
    assert_eq!(expected.len(), actual.len());
    for (i, fname) in expected.names().iter().enumerate() {
        let c_exp = expected.unmasked_field(i).clone();
        let c_act = actual.unmasked_field(i).clone();
        if c_exp.dtype().is_primitive() {
            let p_exp = c_exp.execute::<PrimitiveArray>(&mut ctx)?;
            let p_act = c_act.execute::<PrimitiveArray>(&mut ctx)?;
            assert_eq!(
                p_exp.buffer_handle().as_host().as_slice(),
                p_act.buffer_handle().as_host().as_slice(),
                "mismatch in column {fname}"
            );
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let data_dir = PathBuf::from(
        std::env::var("DATA_DIR").unwrap_or_else(|_| "benchmarks/time-series-blog/data".into()),
    );
    let out_dir = PathBuf::from(
        std::env::var("OUT_DIR").unwrap_or_else(|_| "benchmarks/time-series-blog/out".into()),
    );
    std::fs::create_dir_all(&out_dir)?;

    let session = VortexSession::default().with_tokio();
    session.enable_edition(UNSTABLE)?;

    for ds in ["air_quality", "crypto_1s", "taxi_ts", "devops_tsbs"] {
        let input = data_dir.join(format!("{ds}.parquet"));
        if !input.exists() {
            eprintln!("Skipping {ds}: {} not found", input.display());
            continue;
        }
        let expected = read_parquet_struct(&session, &input).await?;
        for variant in ["btrblocks_no_cd", "btrblocks_with_cd", "compact"] {
            let out_path = out_dir.join(format!("{ds}_{variant}.vortex"));
            let (bytes, ms) = write_variant(&session, &input, &out_path, variant).await?;
            verify_lossless(&session, &expected, &out_path).await?;
            println!(
                "ds={ds:12} variant={variant:18} mib={:6.2} bytes={bytes:10} write_ms={ms:5} [VERIFIED]",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    Ok(())
}
