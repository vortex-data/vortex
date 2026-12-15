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
use std::path::PathBuf;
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

pub async fn run(paths: &[PathBuf], name: &str) -> anyhow::Result<()> {
    let baseline = vortex_bench::new_bench_session();
    let enabled = vortex_bench::new_bench_session();
    enabled.editions().declare_family(&EditionFamily {
        name: "floatmult",
        origin: "compress-bench",
        doc: "Allow only one additional serialized array ID for the paired measurement.",
    })?;
    enabled.register_edition(&DECLARATION)?;
    enabled.enable_edition(ID)?;

    if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(file, "\n## Whole-file comparison\n")?;
        writeln!(file, "Summed across all shards. Listed permits the wire ID with selection disabled. Each shard has three alternating runs per mode. Times are sums of per-shard medians.\n")?;
        writeln!(file, "| Dataset | Writer | Files | Bytes off | Listed | Bytes on | Change | FloatMult serializer calls | Write off ms | Write on ms | Read off ms | Read on ms |")?;
        writeln!(file, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    }
    for compact in [false, true] {
        let mode = if compact { "compact" } else { "standard" };
        let mut sizes = [0u64; 3];
        let mut calls = 0;
        let mut enc = [0.0; 2];
        let mut dec = [0.0; 2];
        for (i, path) in paths.iter().enumerate() {
            let input = VortexCompressor.load(path).await?;
            let listed = write(&enabled, &input, compact, true).await?;
            ensure!(listed.serializations == 0);
            sizes[1] += listed.size;
            let mut trials = [Vec::new(), Vec::new()];
            for round in 0..3 {
                let first = (i + round) % 2;
                for idx in [first, 1 - first] {
                    let session = if idx == 0 { &baseline } else { &enabled };
                    let result = write(session, &input, compact, false).await?;
                    ensure!(idx == 1 || result.serializations == 0);
                    trials[idx].push(result);
                }
            }
            let median = |runs: &[Written], f: fn(&Written) -> f64| {
                let mut times: Vec<_> = runs.iter().map(f).collect();
                times.sort_by(f64::total_cmp);
                times[1]
            };
            for k in 0..2 {
                enc[k] += median(&trials[k], |w| w.encode_ms);
                dec[k] += median(&trials[k], |w| w.decode_ms);
            }
            let off = &trials[0][0];
            let on = &trials[1][0];
            calls += on.serializations;
            sizes[0] += off.size;
            sizes[2] += on.size;
            let fields = input.vortex()?.dtype().as_struct_fields_opt();
            let mut changes = Vec::new();
            for (j, (&before, &after)) in off.columns.iter().zip(&on.columns).enumerate() {
                if before != after {
                    let field = fields.as_ref().and_then(|f| f.names().get(j))
                        .map(|s| s.to_string()).unwrap_or_else(|| j.to_string());
                    changes.push(format!("{field} {:+}", i128::from(after) - i128::from(before)));
                }
            }
            eprintln!("FloatMultShard {name} {mode} {} {} {} {} {} [{}]",
                path.display(), off.size, listed.size, on.size, on.serializations, changes.join(", "));
        }
        let line = format!(
            "| {name} | {mode} | {} | {} | {} | {} | {:+} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            paths.len(), sizes[0], sizes[1], sizes[2], i128::from(sizes[2]) - i128::from(sizes[0]),
            calls, enc[0], enc[1], dec[0], dec[1]
        );
        eprintln!("FloatMultFile {line}");
        if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}
