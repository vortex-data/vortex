// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole-file size comparison for the benchmark branch of #13177.

use std::fs::OpenOptions;
use std::io::Cursor;
use std::io::Write;
use std::sync::atomic::Ordering;

use anyhow::ensure;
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
    let written = session.write_options()
        .with_strategy(strategy)
        .write(&mut Cursor::new(&mut buf), input.vortex()?.to_array_stream())
        .await?;
    ensure!(written.size() == buf.len() as u64);
    Ok(Written {
        size: written.size(),
        columns: written.compressed_column_sizes()?,
        serializations: FLOAT_MULT_SERIALIZATIONS.load(Ordering::Relaxed),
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

    if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(file, "\n## Whole-file sizes in bytes\n")?;
        writeln!(file, "Off uses the standard session. Listed registers the ID with selection disabled. On enables selection.\n")?;
        writeln!(file, "| Dataset | Writer | Off | Listed | On | Change | FloatMult serializer calls | Changed columns |")?;
        writeln!(file, "|---|---|---:|---:|---:|---:|---:|---|")?;
    }
    for compact in [false, true] {
        let mode = if compact { "compact" } else { "standard" };
        let off = write(&baseline, input, compact, false).await?;
        let listed = write(&enabled, input, compact, true).await?;
        let on = write(&enabled, input, compact, false).await?;
        ensure!(off.serializations == 0 && listed.serializations == 0);
        ensure!(off.columns.len() == on.columns.len());
        let fields = input.vortex()?.dtype().as_struct_fields_opt();
        let mut changes = Vec::new();
        for (i, (&before, &after)) in off.columns.iter().zip(&on.columns).enumerate() {
            if before != after {
                let field = fields.as_ref()
                    .and_then(|f| f.names().get(i))
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| i.to_string());
                changes.push(format!("{field} {:+}", i128::from(after) - i128::from(before)));
            }
        }
        let line = format!(
            "| {name} | {mode} | {} | {} | {} | {:+} | {} | {} |",
            off.size, listed.size, on.size, i128::from(on.size) - i128::from(off.size),
            on.serializations, changes.join(", ")
        );
        eprintln!("FloatMultFile {line}");
        if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{line}")?;
        }
    }
    Ok(())
}

