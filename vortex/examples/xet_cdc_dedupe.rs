// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Measures how well Vortex files deduplicate under Hugging Face Xet's content-defined
//! chunking, comparing the default write strategy against the experimental
//! content-defined chunking (CDC) write mode.
//!
//! Xet-backed storage (e.g. the Hugging Face Hub) splits every uploaded file into ~64 KiB
//! chunks with a GEAR rolling hash and stores each distinct chunk once. This example writes a
//! dataset, derives edited versions of it (append / insert / delete / update), writes each
//! version with both strategies, and reports the total size of distinct Xet chunks an upload
//! would need to add to the previous version.
//!
//! Run with: cargo run --release --example xet_cdc_dedupe
//!
//! Writes a JSON report with per-chunk maps to `target/xet_cdc_dedupe.json` (override with the
//! `XET_CDC_OUT` environment variable).

use std::borrow::Cow;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use gearhash::Hasher;
use vortex::VortexSessionDefault;
use vortex::array::IntoArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::buffer::ByteBufferMut;
use vortex::error::VortexResult;
use vortex::file::ContentDefinedChunkingOptions;
use vortex::file::OpenOptionsSessionExt;
use vortex::file::WriteOptionsSessionExt;
use vortex::file::WriteStrategyBuilder;
use vortex::session::VortexSession;
use vortex::utils::aliases::hash_set::HashSet;

const BASE_ROWS: usize = 1_500_000;
const CATEGORIES: [&str; 8] = [
    "checkout", "search", "browse", "login", "logout", "purchase", "refund", "support",
];

/// A tiny deterministic PRNG so the demo is reproducible without extra dependencies.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// One logical record. Edits keep untouched records bit-identical, the way dataset revisions
/// on a data hub usually do.
#[derive(Clone)]
struct Row {
    id: u64,
    timestamp: i64,
    category: &'static str,
    value: f64,
    payload: String,
}

fn make_rows(seed: u64, first_id: u64, count: usize) -> Vec<Row> {
    let mut rng = SplitMix64(seed);
    (0..count)
        .map(|i| {
            let r = rng.next();
            Row {
                id: first_id + i as u64,
                timestamp: 1_700_000_000_000
                    + (first_id + i as u64) as i64 * 1_000
                    + (r % 997) as i64,
                category: CATEGORIES[usize::try_from(r % CATEGORIES.len() as u64).unwrap_or(0)],
                // A float in [1, 2): high-entropy mantissa, realistic "measurement" column.
                value: f64::from_bits((r >> 12) | (1023u64 << 52)),
                payload: format!("evt-{:012x}", r & 0xFFFF_FFFF_FFFF),
            }
        })
        .collect()
}

fn to_struct_array(rows: &[Row]) -> VortexResult<StructArray> {
    StructArray::from_fields(&[
        (
            "id",
            PrimitiveArray::from_iter(rows.iter().map(|r| r.id)).into_array(),
        ),
        (
            "timestamp",
            PrimitiveArray::from_iter(rows.iter().map(|r| r.timestamp)).into_array(),
        ),
        (
            "category",
            VarBinViewArray::from_iter_str(rows.iter().map(|r| r.category)).into_array(),
        ),
        (
            "value",
            PrimitiveArray::from_iter(rows.iter().map(|r| r.value)).into_array(),
        ),
        (
            "payload",
            VarBinViewArray::from_iter_str(rows.iter().map(|r| r.payload.as_str())).into_array(),
        ),
    ])
}

async fn write_file(
    session: &VortexSession,
    cdc: bool,
    rows: &[Row],
) -> VortexResult<(Vec<u8>, Vec<u64>)> {
    let mut builder = WriteStrategyBuilder::from_session(session);
    if cdc {
        builder = builder.with_content_defined_chunking(ContentDefinedChunkingOptions::default());
    }
    let mut buf = ByteBufferMut::empty();
    let summary = session
        .write_options()
        .with_strategy(builder.build())
        .write(
            &mut buf,
            to_struct_array(rows)?.into_array().to_array_stream(),
        )
        .await?;
    let column_sizes = summary.compressed_column_sizes()?;
    Ok((buf.freeze().as_slice().to_vec(), column_sizes))
}

/// Split `data` into the chunks Xet stores it as: a GEAR rolling hash over the bytes, cut where
/// its top 16 bits are zero but at least 8 KiB and at most 128 KiB into a chunk, with the hash
/// reset after each cut. See <https://huggingface.co/docs/xet/chunking>.
fn xet_chunks(data: &[u8]) -> Vec<Range<usize>> {
    const MIN_CHUNK: usize = 8 * 1024;
    const MAX_CHUNK: usize = 128 * 1024;
    const BOUNDARY_MASK: u64 = 0xFFFF_0000_0000_0000;

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < data.len() {
        let mut end = data.len().min(start + MAX_CHUNK);
        if end - start >= MIN_CHUNK {
            // The first byte that may end a chunk is the one completing the minimum size; hash the
            // bytes before it without testing for a cut.
            let first_cut = start + MIN_CHUNK - 1;
            let mut hasher = Hasher::default();
            hasher.update(&data[start..first_cut]);
            if let Some(len) = hasher.next_match(&data[first_cut..end], BOUNDARY_MASK) {
                end = first_cut + len;
            }
        }
        chunks.push(start..end);
        start = end;
    }
    chunks
}

struct ChunkMap {
    /// (start, len, shared-with-the-other-version) per Xet chunk.
    chunks: Vec<(usize, usize, bool)>,
    shared_bytes: usize,
    total_bytes: usize,
}

/// Split `data` into Xet chunks and mark each chunk that also occurs in `other`.
fn chunk_map(data: &[u8], ranges: &[Range<usize>], other_chunk_set: &HashSet<&[u8]>) -> ChunkMap {
    let mut chunks = Vec::new();
    let mut shared_bytes = 0usize;
    for range in ranges {
        let shared = other_chunk_set.contains(&data[range.clone()]);
        if shared {
            shared_bytes += range.len();
        }
        chunks.push((range.start, range.len(), shared));
    }
    ChunkMap {
        chunks,
        shared_bytes,
        total_bytes: data.len(),
    }
}

/// Charge each new chunk once, but count all occurrences in the file size.
fn upload_stats(previous: &HashSet<&[u8]>, current: &HashSet<&[u8]>, total: usize) -> (usize, f64) {
    let uploaded = current
        .difference(previous)
        .map(|chunk| chunk.len())
        .sum::<usize>();
    let dedup = if total == 0 {
        0.0
    } else {
        100.0 * (total - uploaded) as f64 / total as f64
    };
    (uploaded, dedup)
}

fn chunk_set<'a>(data: &'a [u8], ranges: &[Range<usize>]) -> HashSet<&'a [u8]> {
    ranges.iter().map(|r| &data[r.clone()]).collect()
}

fn chunks_json(map: &ChunkMap) -> serde_json::Value {
    serde_json::Value::Array(
        map.chunks
            .iter()
            .map(|(start, len, shared)| serde_json::json!([start, len, u8::from(*shared)]))
            .collect(),
    )
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let session = VortexSession::default();

    println!("generating {BASE_ROWS} base rows...");
    let base = make_rows(42, 0, BASE_ROWS);
    // Materialize one edit at a time. Only edited scenarios clone the input rows.
    type Edit = fn(&mut Vec<Row>);
    let scenarios: [(&str, Option<Edit>); 5] = [
        ("rewrite", None),
        (
            "append 2%",
            Some(|rows| rows.extend(make_rows(43, BASE_ROWS as u64, BASE_ROWS / 50))),
        ),
        (
            "insert 10k @ 40%",
            Some(|rows| {
                let at = 2 * BASE_ROWS / 5;
                rows.splice(at..at, make_rows(44, BASE_ROWS as u64, 10_000));
            }),
        ),
        (
            "delete 10k @ 60%",
            Some(|rows| {
                let at = 3 * BASE_ROWS / 5;
                rows.drain(at..at + 10_000);
            }),
        ),
        (
            "update 10k @ 25%",
            Some(|rows| {
                let at = BASE_ROWS / 4;
                let mut rng = SplitMix64(45);
                for row in &mut rows[at..at + 10_000] {
                    row.value = f64::from_bits((rng.next() >> 12) | (1023u64 << 52));
                }
            }),
        ),
    ];

    let mut report = Vec::new();
    println!(
        "\n{:<10} {:<18} {:>9} {:>9} {:>12} {:>10}",
        "writer", "scenario", "v1", "v2", "new bytes", "deduped"
    );

    let dump_dir = std::env::var_os("XET_CDC_DUMP").map(PathBuf::from);
    if let Some(dir) = &dump_dir {
        fs::create_dir_all(dir)?;
    }
    for cdc in [false, true] {
        let writer_name = if cdc { "cdc" } else { "baseline" };
        let started = Instant::now();
        let (v1, v1_column_sizes) = write_file(&session, cdc, &base).await?;
        let write_secs = started.elapsed().as_secs_f64();
        let v1_ranges = xet_chunks(&v1);
        let v1_set = chunk_set(&v1, &v1_ranges);

        // Sanity: the written file must read back with the right number of rows.
        let row_count = session
            .open_options()
            .open_buffer(vortex::buffer::ByteBuffer::from(v1.clone()))?
            .row_count();
        assert_eq!(row_count, BASE_ROWS as u64);

        println!(
            "[{writer_name}] v1: {:.1} MiB written in {write_secs:.1}s",
            v1.len() as f64 / (1 << 20) as f64,
        );

        if let Some(dir) = &dump_dir {
            fs::write(dir.join(format!("{writer_name}_v1.vortex")), &v1)?;
        }

        for (name, edit) in scenarios {
            let mut rows = Cow::Borrowed(base.as_slice());
            if let Some(edit) = edit {
                edit(rows.to_mut());
            }
            let (v2, _) = write_file(&session, cdc, &rows).await?;
            drop(rows);
            if let Some(dir) = &dump_dir {
                let tag = name.replace(|c: char| !c.is_ascii_alphanumeric(), "_");
                fs::write(dir.join(format!("{writer_name}_v2_{tag}.vortex")), &v2)?;
            }

            let v2_ranges = xet_chunks(&v2);
            let v2_set = chunk_set(&v2, &v2_ranges);
            let v2_map = chunk_map(&v2, &v2_ranges, &v1_set);
            let v1_map = chunk_map(&v1, &v1_ranges, &v2_set);

            let (new_bytes, dedup_pct) = upload_stats(&v1_set, &v2_set, v2_map.total_bytes);
            println!(
                "{:<10} {:<18} {:>7.1}MB {:>7.1}MB {:>10.2}MB {:>9.1}%",
                writer_name,
                name,
                v1.len() as f64 / 1e6,
                v2.len() as f64 / 1e6,
                new_bytes as f64 / 1e6,
                dedup_pct,
            );

            report.push(serde_json::json!({
                "writer": writer_name,
                "scenario": name,
                "v1_bytes": v1.len(),
                "v2_bytes": v2.len(),
                "shared_bytes": v2_map.shared_bytes,
                "new_bytes": new_bytes,
                "dedup_pct": dedup_pct,
                "v1_column_sizes": v1_column_sizes,
                "v1_chunks": chunks_json(&v1_map),
                "v2_chunks": chunks_json(&v2_map),
            }));
        }
    }

    let out_path =
        std::env::var("XET_CDC_OUT").unwrap_or_else(|_| "target/xet_cdc_dedupe.json".to_string());
    if let Some(parent) = Path::new(&out_path)
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    println!("\nwrote chunk-level report to {out_path}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_new_chunks_upload_once() {
        let previous = chunk_set(b"old!", &[0..2, 2..4]);
        let data = b"old!XYXY";
        let ranges = [0..2, 2..4, 4..6, 6..8];
        let current = chunk_set(data, &ranges);
        let map = chunk_map(data, &ranges, &previous);
        assert_eq!(map.shared_bytes, 4);
        assert_eq!(map.total_bytes, 8);
        let (bytes, percentage) = upload_stats(&previous, &current, map.total_bytes);
        assert_eq!(bytes, 2);
        assert!((percentage - 75.0).abs() < f64::EPSILON);
    }

    #[test]
    fn xet_cut_positions() {
        // Reference offsets from the scalar GEAR recurrence with the Xet table.
        // The final three bytes give a match exactly at the first legal cut.
        let mut data = vec![0; 8192];
        data[8189..].copy_from_slice(&[2, 49, 251]);
        data.resize(8192 + 131072 + 7, 0);
        assert_eq!(xet_chunks(&data), [0..8192, 8192..139264, 139264..139271]);

        let mut rng = SplitMix64(10_000);
        let data: Vec<_> = (0..150_000).map(|_| rng.next().to_le_bytes()[0]).collect();
        assert_eq!(
            xet_chunks(&data),
            [
                0..34293,
                34293..59098,
                59098..83736,
                83736..143609,
                143609..150000
            ]
        );
    }
}
