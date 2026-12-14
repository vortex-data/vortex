// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole-file size comparison for the benchmark branch of #13177.

use std::fs::OpenOptions;
use std::io::Cursor;
use std::io::Write;
use std::sync::atomic::Ordering;

use std::time::Instant;

use anyhow::ensure;
use bytes::Bytes;
use compress_bench::vortex::VortexCompressor;
use vortex::encodings::alp::DECIMAL_SAMPLE_ONLY;
use vortex_bench::compress::Compressed;
use vortex_bench::compress::CompressedData;
use vortex_bench::compress::Compressor;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::editions::Edition;
use vortex::editions::EditionDeclaration;
use vortex::editions::EditionFamily;
use vortex::editions::EditionId;
use vortex::editions::EditionMember;
use vortex::editions::EditionSessionExt;
use vortex::encodings::alp::FLOAT_MULT_SERIALIZATIONS;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::session::VortexSession;
use vortex_bench::compress::Uncompressed;

struct Written {
    size: u64,
    columns: Vec<u64>,
    serializations: usize,
    encode_ms: f64,
    decode_ms: f64,
}

async fn write(
    session: &VortexSession,
    input: &Uncompressed,
    compact: bool,
    exclude: bool,
) -> anyhow::Result<Written> {
    input.reset();
    let mut builder = BtrBlocksCompressorBuilder::from_session(session);
    if compact {
        builder = builder.with_compact();
    }
    if exclude {
        builder = builder.without_float_mult();
    }
    let strategy = WriteStrategyBuilder::from_session(session)
        .with_btrblocks_builder(builder)
        .build();
    let mut buf = Vec::new();
    FLOAT_MULT_SERIALIZATIONS.store(0, Ordering::Relaxed);
    let start = Instant::now();
    let written = session.write_options()
        .with_strategy(strategy)
        .write(&mut Cursor::new(&mut buf), input.vortex()?.to_array_stream())
        .await?;
    let elapsed = start.elapsed();
    ensure!(written.size() == buf.len() as u64);
    let compressed = Compressed {
        size: written.size(),
        data: CompressedData::Bytes(Bytes::from(buf)),
        elapsed,
    };
    let read = VortexCompressor.decompress(&compressed).await?;
    Ok(Written {
        size: written.size(),
        columns: written.compressed_column_sizes()?,
        serializations: FLOAT_MULT_SERIALIZATIONS.load(Ordering::Relaxed),
        encode_ms: elapsed.as_secs_f64() * 1e3,
        decode_ms: read.as_secs_f64() * 1e3,
    })
}

const ID: EditionId = EditionId::new("floatmult", 2026, 12, 0);
static DECLARATION: EditionDeclaration = EditionDeclaration {
    edition: Edition {
        id: ID,
        immutable: false,
        min_library_version: None,
    },
    added: &[EditionMember::array(&"vortex.float_mult")],
};

pub async fn run(input: &Uncompressed, name: &str) -> anyhow::Result<()> {
    let baseline = vortex_bench::new_bench_session();
    let enabled = vortex_bench::new_bench_session();
    enabled.editions().declare_family(&EditionFamily {
        name: "floatmult",
        origin: "compress-bench",
        doc: "Allow only one additional serialized array ID for the paired measurement.",
    })?;
    enabled.register_edition(&DECLARATION)?;
    enabled.enable_edition(ID)?;

    for compact in [false, true] {
        let mode = if compact { "compact" } else { "standard" };
        // Same eligible IDs for listed, sample-only and on. Only the latter two change ALP.
        let listed = write(&enabled, input, compact, true).await?;
        DECIMAL_SAMPLE_ONLY.store(true, Ordering::Relaxed);
        let sampled = write(&enabled, input, compact, false).await?;
        DECIMAL_SAMPLE_ONLY.store(false, Ordering::Relaxed);
        ensure!(listed.serializations == 0 && sampled.serializations == 0);
        let mut trials = [Vec::new(), Vec::new()];
        for round in 0..6 {
            let first = round % 2;
            for idx in [first, 1 - first] {
                let session = if idx == 0 { &baseline } else { &enabled };
                let result = write(session, input, compact, false).await?;
                if round > 0 {
                    trials[idx].push(result);
                }
            }
        }
        let [off_runs, on_runs] = &trials;
        let off = &off_runs[0];
        let on = &on_runs[0];
        ensure!(off_runs.iter().all(|w| w.serializations == 0));
        for (arm, runs) in [("off", off_runs), ("on", on_runs)] {
            for run in runs {
                eprintln!("WestermoTrial {mode} {arm} {} {} {:.3} {:.3}", run.size,
                    run.serializations, run.encode_ms, run.decode_ms);
            }
        }
        let value_index = input.vortex()?.dtype().as_struct_fields_opt()
            .and_then(|fields| fields.names().find("value"))
            .ok_or_else(|| anyhow::anyhow!("missing value column"))?;
        let median = |runs: &[Written], f: fn(&Written) -> f64| {
            let mut times: Vec<_> = runs.iter().map(f).collect();
            times.sort_by(f64::total_cmp);
            times[2]
        };
        for (label, w) in [("off", off), ("listed", &listed), ("sample", &sampled), ("on", on)] {
            eprintln!("WestermoColumns {mode} {label} {:?}", w.columns);
        }
        let line = format!(
            "| {name} | {mode} | {} | {} | {} | {:+} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            off.size, listed.size, on.size, i128::from(on.size) - i128::from(off.size),
            on.serializations, sampled.size, off.columns[value_index], sampled.columns[value_index],
            on.columns[value_index], median(off_runs, |w| w.encode_ms), median(on_runs, |w| w.encode_ms),
            median(off_runs, |w| w.decode_ms), median(on_runs, |w| w.decode_ms),
        );
        eprintln!("FloatMultFile {line}");
        if let Some(path) = std::env::var_os("FLOAT_MULT_FILE_REPORT") {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

