// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMillisecondType, TimestampNanosecondType, UInt8Type,
};
use arrow_array::{
    ArrayRef as ArrowArrayRef, MapArray, PrimitiveArray as ArrowPrimitiveArray, RecordBatch,
    StringArray, StructArray as ArrowStructArray,
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, FieldRef, SchemaRef};
use futures::{StreamExt, stream};
use object_store::path::Path as ObjectPath;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::statistics::Statistics;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use vortex::VortexSessionDefault;
use vortex::array::stream::ArrayStreamAdapter;
use vortex::arrow::ArrowSessionExt;
use vortex::compressor::BtrBlocksCompressorBuilder;
use vortex::dtype::FieldPath;
use vortex::editions::{EditionSessionExt, UNSTABLE};
use vortex::file::{WriteOptionsSessionExt, WriteStrategyBuilder};
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutStrategy;
use vortex::layout::layouts::buffered::BufferedStrategy;
use vortex::layout::layouts::chunked::writer::ChunkedLayoutStrategy;
use vortex::layout::layouts::compressed::{CompressingStrategy, CompressorPlugin};
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex::layout::layouts::indexed::{Indexed, IndexedStrategy};
use vortex::layout::layouts::repartition::{RepartitionStrategy, RepartitionWriterOptions};
use vortex::layout::layouts::table::TableStrategy;
use vortex::session::VortexSession;

use crate::fts::{
    BuiltIndexedFts, IDX_POSTINGS_ID, IDX_TERM_BLOCKS_ID, IDX_TERMS_ID, IDX_TRIGRAM_DIR_ID,
    IDX_TRIGRAMS_ID, TERM_BLOCK_SIZE, build_indexed_fts_configs, register_fts_indexes,
};
use crate::s3_io::{build_object_store, upload_file_to_store};

const NS_PER_MIN: i64 = 60_000_000_000;
const WRITE_CHUNK_ROWS: usize = 65_536;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestPartReport {
    pub part_name: String,
    pub minute_bucket: i64,
    pub rows: u64,
    pub total_bytes: u64,
    pub postings_bytes: u64,
    pub terms_bytes: u64,
    pub trigrams_bytes: u64,
    pub header_bytes: u64,
    pub num_terms: usize,
    pub num_term_blocks: usize,
    pub build_secs: f64,
    pub upload_secs: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestReport {
    pub total_rows: u64,
    pub num_parts: usize,
    pub total_bytes: u64,
    pub total_postings_bytes: u64,
    pub total_terms_bytes: u64,
    pub total_trigrams_bytes: u64,
    pub total_header_bytes: u64,
    pub wall_secs: f64,
    pub cpu_secs: f64,
    pub parts: Vec<IngestPartReport>,
}

/// Read `rusage(RUSAGE_SELF)` user+sys CPU seconds.
pub fn process_cpu_secs() -> f64 {
    #[cfg(unix)]
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            let user = usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 * 1e-6;
            let sys = usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 * 1e-6;
            return user + sys;
        }
    }
    0.0
}

/// Compact representation of a loaded Parquet row-group slice for a single minute.
/// `ResourceAttributes` is stripped out of `batch` and replaced by `ra_ids` (dictionary IDs)
/// to cut RAM from ~33 GiB to ~12 GiB per 33M-row minute!
struct CompactSlice {
    /// Original 16-column batch with `ResourceAttributes` (col 10) replaced by an empty dummy or
    /// stored without col 10; we keep the 15 other columns in `cols`.
    cols: Vec<ArrowArrayRef>,
    /// Dictionary IDs into the minute-wide `ResourceAttributes` dictionary.
    ra_ids: Vec<u32>,
    len: usize,
}

/// Encoded `(key, value)` pairs for one unique `ResourceAttributes` entry.
type MapEntries = Vec<(String, String)>;

fn serialize_map_row(map: &MapArray, row: usize, scratch: &mut Vec<u8>) {
    scratch.clear();
    let offsets = map.value_offsets();
    let start = offsets[row] as usize;
    let end = offsets[row + 1] as usize;
    let keys = map.keys().as_string::<i32>();
    let vals = map.values().as_string::<i32>();
    for i in start..end {
        let k = keys.value(i).as_bytes();
        let v = vals.value(i).as_bytes();
        scratch.extend_from_slice(&(k.len() as u32).to_le_bytes());
        scratch.extend_from_slice(k);
        scratch.extend_from_slice(&(v.len() as u32).to_le_bytes());
        scratch.extend_from_slice(v);
    }
}

fn extract_map_row(map: &MapArray, row: usize) -> MapEntries {
    let offsets = map.value_offsets();
    let start = offsets[row] as usize;
    let end = offsets[row + 1] as usize;
    let keys = map.keys().as_string::<i32>();
    let vals = map.values().as_string::<i32>();
    let mut out = Vec::with_capacity(end - start);
    for i in start..end {
        out.push((keys.value(i).to_owned(), vals.value(i).to_owned()));
    }
    out
}

/// Build an interned lexicographically sorted dictionary + per-row IDs for a string column across slices.
fn intern_sorted_strings(
    slices: &[CompactSlice],
    col_idx: usize,
    total_rows: usize,
) -> (Vec<String>, Vec<u16>) {
    let mut map: FxHashMap<&str, u16> = FxHashMap::default();
    let mut unique: Vec<String> = Vec::new();
    let mut raw_ids: Vec<u16> = Vec::with_capacity(total_rows);

    for sl in slices {
        let arr = sl.cols[col_idx].as_string::<i32>();
        for r in 0..sl.len {
            let s = arr.value(r);
            let id = if let Some(&id) = map.get(s) {
                id
            } else {
                let id = unique.len() as u16;
                unique.push(s.to_owned());
                map.insert(s, id);
                id
            };
            raw_ids.push(id);
        }
    }

    // Reorder IDs so that ID order == lexicographical string order.
    let mut perm: Vec<usize> = (0..unique.len()).collect();
    perm.sort_by(|&a, &b| unique[a].cmp(&unique[b]));
    let mut remap = vec![0u16; unique.len()];
    let mut sorted_dict = Vec::with_capacity(unique.len());
    for (new_id, &old_id) in perm.iter().enumerate() {
        remap[old_id] = new_id as u16;
        sorted_dict.push(std::mem::take(&mut unique[old_id]));
    }
    for id in &mut raw_ids {
        *id = remap[*id as usize];
    }
    (sorted_dict, raw_ids)
}

/// Gather a sorted chunk of rows across all 16 columns in parallel into an Arrow `RecordBatch`.
fn gather_sorted_chunk(
    schema: &SchemaRef,
    slices: &[CompactSlice],
    row_loc: &[(u16, u32)],
    ra_dict: &[MapEntries],
    ra_col_idx: usize,
    chunk_order: &[u32],
) -> Result<RecordBatch> {
    let num_cols = schema.fields().len();
    let n = chunk_order.len();

    let arrays: Result<Vec<ArrowArrayRef>> = (0..num_cols)
        .into_par_iter()
        .map(|col_idx| -> Result<ArrowArrayRef> {
            let field = schema.field(col_idx);
            if col_idx == ra_col_idx {
                let DataType::Map(entries_field, keys_sorted) = field.data_type() else {
                    bail!("ResourceAttributes is not a Map");
                };
                return Ok(build_map_from_dict(
                    entries_field,
                    *keys_sorted,
                    slices,
                    row_loc,
                    ra_dict,
                    chunk_order,
                )?);
            }
            // Map schema col index to `sl.cols` index (col_idx if < ra_col_idx, else col_idx - 1).
            let stored_idx = if col_idx < ra_col_idx {
                col_idx
            } else {
                col_idx - 1
            };
            match field.data_type() {
                DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, tz) => {
                    let mut vals = Vec::with_capacity(n);
                    for &orig in chunk_order {
                        let (b, r) = row_loc[orig as usize];
                        let arr = slices[b as usize].cols[stored_idx]
                            .as_primitive::<TimestampNanosecondType>();
                        vals.push(arr.value(r as usize));
                    }
                    let arr = ArrowPrimitiveArray::<TimestampNanosecondType>::from(vals)
                        .with_timezone_opt(tz.clone());
                    Ok(Arc::new(arr))
                }
                DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, tz) => {
                    let mut vals = Vec::with_capacity(n);
                    for &orig in chunk_order {
                        let (b, r) = row_loc[orig as usize];
                        let arr = slices[b as usize].cols[stored_idx]
                            .as_primitive::<TimestampMillisecondType>();
                        vals.push(arr.value(r as usize));
                    }
                    let arr = ArrowPrimitiveArray::<TimestampMillisecondType>::from(vals)
                        .with_timezone_opt(tz.clone());
                    Ok(Arc::new(arr))
                }
                DataType::UInt8 => {
                    let mut vals = Vec::with_capacity(n);
                    for &orig in chunk_order {
                        let (b, r) = row_loc[orig as usize];
                        let arr = slices[b as usize].cols[stored_idx].as_primitive::<UInt8Type>();
                        vals.push(arr.value(r as usize));
                    }
                    Ok(Arc::new(ArrowPrimitiveArray::<UInt8Type>::from(vals)))
                }
                DataType::Utf8 => {
                    // Two-pass exact-capacity StringArray build (fast, no reallocs).
                    let mut total_bytes = 0usize;
                    for &orig in chunk_order {
                        let (b, r) = row_loc[orig as usize];
                        let arr = slices[b as usize].cols[stored_idx].as_string::<i32>();
                        total_bytes += arr.value(r as usize).len();
                    }
                    let mut offsets = Vec::with_capacity(n + 1);
                    let mut data = Vec::with_capacity(total_bytes);
                    offsets.push(0i32);
                    for &orig in chunk_order {
                        let (b, r) = row_loc[orig as usize];
                        let arr = slices[b as usize].cols[stored_idx].as_string::<i32>();
                        data.extend_from_slice(arr.value(r as usize).as_bytes());
                        offsets.push(data.len() as i32);
                    }
                    let arr = StringArray::try_new(
                        OffsetBuffer::new(ScalarBuffer::from(offsets)),
                        arrow_buffer::Buffer::from_vec(data),
                        None,
                    )?;
                    Ok(Arc::new(arr))
                }
                DataType::Map(entries_field, keys_sorted) => {
                    Ok(build_map_from_slices(
                        entries_field,
                        *keys_sorted,
                        slices,
                        stored_idx,
                        row_loc,
                        chunk_order,
                    )?)
                }
                other => bail!("unsupported Arrow type in OTel schema: {other:?}"),
            }
        })
        .collect();

    Ok(RecordBatch::try_new(Arc::clone(schema), arrays?)?)
}

fn build_map_from_dict(
    entries_field: &FieldRef,
    keys_sorted: bool,
    slices: &[CompactSlice],
    row_loc: &[(u16, u32)],
    ra_dict: &[MapEntries],
    chunk_order: &[u32],
) -> Result<ArrowArrayRef> {
    let DataType::Struct(entry_fields) = entries_field.data_type() else {
        bail!("map entries field is not Struct");
    };
    let n = chunk_order.len();
    let mut total_entries = 0usize;
    let mut total_k_bytes = 0usize;
    let mut total_v_bytes = 0usize;
    for &orig in chunk_order {
        let (b, r) = row_loc[orig as usize];
        let id = slices[b as usize].ra_ids[r as usize] as usize;
        let entries = &ra_dict[id];
        total_entries += entries.len();
        for (k, v) in entries {
            total_k_bytes += k.len();
            total_v_bytes += v.len();
        }
    }

    let mut map_offsets = Vec::with_capacity(n + 1);
    let mut k_offsets = Vec::with_capacity(total_entries + 1);
    let mut v_offsets = Vec::with_capacity(total_entries + 1);
    let mut k_data = Vec::with_capacity(total_k_bytes);
    let mut v_data = Vec::with_capacity(total_v_bytes);
    map_offsets.push(0i32);
    k_offsets.push(0i32);
    v_offsets.push(0i32);

    let mut cur_entries = 0i32;
    for &orig in chunk_order {
        let (b, r) = row_loc[orig as usize];
        let id = slices[b as usize].ra_ids[r as usize] as usize;
        for (k, v) in &ra_dict[id] {
            k_data.extend_from_slice(k.as_bytes());
            k_offsets.push(k_data.len() as i32);
            v_data.extend_from_slice(v.as_bytes());
            v_offsets.push(v_data.len() as i32);
            cur_entries += 1;
        }
        map_offsets.push(cur_entries);
    }

    let keys_arr: ArrowArrayRef = Arc::new(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(k_offsets)),
        arrow_buffer::Buffer::from_vec(k_data),
        None,
    )?);
    let vals_arr: ArrowArrayRef = Arc::new(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(v_offsets)),
        arrow_buffer::Buffer::from_vec(v_data),
        None,
    )?);
    let entries_struct =
        ArrowStructArray::try_new(entry_fields.clone(), vec![keys_arr, vals_arr], None)?;
    let map = MapArray::try_new(
        Arc::clone(entries_field),
        OffsetBuffer::new(ScalarBuffer::from(map_offsets)),
        entries_struct,
        None,
        keys_sorted,
    )?;
    Ok(Arc::new(map))
}

fn build_map_from_slices(
    entries_field: &FieldRef,
    keys_sorted: bool,
    slices: &[CompactSlice],
    stored_idx: usize,
    row_loc: &[(u16, u32)],
    chunk_order: &[u32],
) -> Result<ArrowArrayRef> {
    let DataType::Struct(entry_fields) = entries_field.data_type() else {
        bail!("map entries field is not Struct");
    };
    let n = chunk_order.len();
    let mut map_offsets = Vec::with_capacity(n + 1);
    let mut k_offsets = Vec::with_capacity(n * 4 + 1);
    let mut v_offsets = Vec::with_capacity(n * 4 + 1);
    let mut k_data = Vec::new();
    let mut v_data = Vec::new();
    map_offsets.push(0i32);
    k_offsets.push(0i32);
    v_offsets.push(0i32);

    let mut cur_entries = 0i32;
    for &orig in chunk_order {
        let (b, r) = row_loc[orig as usize];
        let m = slices[b as usize].cols[stored_idx].as_map();
        let offs = m.value_offsets();
        let s = offs[r as usize] as usize;
        let e = offs[r as usize + 1] as usize;
        let keys = m.keys().as_string::<i32>();
        let vals = m.values().as_string::<i32>();
        for i in s..e {
            k_data.extend_from_slice(keys.value(i).as_bytes());
            k_offsets.push(k_data.len() as i32);
            v_data.extend_from_slice(vals.value(i).as_bytes());
            v_offsets.push(v_data.len() as i32);
            cur_entries += 1;
        }
        map_offsets.push(cur_entries);
    }

    let keys_arr: ArrowArrayRef = Arc::new(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(k_offsets)),
        arrow_buffer::Buffer::from_vec(k_data),
        None,
    )?);
    let vals_arr: ArrowArrayRef = Arc::new(StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::from(v_offsets)),
        arrow_buffer::Buffer::from_vec(v_data),
        None,
    )?);
    let entries_struct =
        ArrowStructArray::try_new(entry_fields.clone(), vec![keys_arr, vals_arr], None)?;
    let map = MapArray::try_new(
        Arc::clone(entries_field),
        OffsetBuffer::new(ScalarBuffer::from(map_offsets)),
        entries_struct,
        None,
        keys_sorted,
    )?;
    Ok(Arc::new(map))
}

/// Ingest a sorted OTel Parquet file into 1-minute `.vortex` files with embedded FTS metadata
/// segments and `vortex.zoned.v2` whole-column + 8192-row zone maps.
pub async fn run_ingest(
    input_parquet: &Path,
    output_uri: &str,
    work_dir: &Path,
) -> Result<IngestReport> {
    let t_start = Instant::now();
    let cpu_start = process_cpu_secs();

    std::fs::create_dir_all(work_dir)?;
    let (store, prefix) = build_object_store(output_uri)?;

    // Inspect Parquet metadata and row-group Timestamp bounds.
    let file = File::open(input_parquet)
        .with_context(|| format!("open input parquet {}", input_parquet.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = Arc::clone(builder.schema());
    let metadata = Arc::clone(builder.metadata());

    let ts_col = schema.index_of("Timestamp")?;
    let sev_text_col = schema.index_of("SeverityText")?;
    let sev_num_col = schema.index_of("SeverityNumber")?;
    let svc_col = schema.index_of("ServiceName")?;
    let body_col = schema.index_of("Body")?;
    let ra_col = schema.index_of("ResourceAttributes")?;
    let scope_col = schema.index_of("ScopeName")?;

    let num_rgs = metadata.num_row_groups();
    let mut rg_bounds: Vec<(usize, i64, i64)> = Vec::with_capacity(num_rgs);
    let mut global_min = i64::MAX;
    let mut global_max = i64::MIN;
    for rg in 0..num_rgs {
        let stats = metadata
            .row_group(rg)
            .column(ts_col)
            .statistics()
            .ok_or_else(|| anyhow::anyhow!("missing Timestamp stats on row group {rg}"))?;
        let (mn, mx) = match stats {
            Statistics::Int64(s) => (*s.min_opt().unwrap(), *s.max_opt().unwrap()),
            _ => bail!("expected Int64 Timestamp statistics on row group {rg}"),
        };
        global_min = global_min.min(mn);
        global_max = global_max.max(mx);
        rg_bounds.push((rg, mn, mx));
    }

    let min_bucket = global_min.div_euclid(NS_PER_MIN);
    let max_bucket = global_max.div_euclid(NS_PER_MIN);
    let num_minutes = (max_bucket - min_bucket + 1) as usize;
    eprintln!(
        "[ingest] input={} rgs={} minutes={} ({min_bucket}..={max_bucket})",
        input_parquet.display(),
        num_rgs,
        num_minutes
    );

    // Initialize Vortex session with Tokio runtime, UNSTABLE (`vortex.zoned.v2`), and FTS index registry.
    let session = VortexSession::default().with_tokio();
    session.enable_edition(UNSTABLE)?;
    register_fts_indexes(&session);

    let mut upload_handles: Vec<tokio::task::JoinHandle<Result<(usize, f64, u64)>>> = Vec::new();
    let mut reports: Vec<IngestPartReport> = Vec::with_capacity(num_minutes);

    for (part_idx, minute_bucket) in (min_bucket..=max_bucket).enumerate() {
        let part_t0 = Instant::now();
        let min_ts = minute_bucket * NS_PER_MIN;
        let max_ts = (minute_bucket + 1) * NS_PER_MIN;

        let overlapping_rgs: Vec<usize> = rg_bounds
            .iter()
            .filter(|&&(_, mn, mx)| mx >= min_ts && mn < max_ts)
            .map(|&(rg, _, _)| rg)
            .collect();

        if overlapping_rgs.is_empty() {
            continue;
        }

        // 1. Read overlapping row groups in parallel, slicing boundary row groups to `[min_ts, max_ts)`.
        let raw_batches: Vec<RecordBatch> = overlapping_rgs
            .par_iter()
            .map(|&rg| -> Result<Vec<RecordBatch>> {
                let f = File::open(input_parquet)?;
                let reader = ParquetRecordBatchReaderBuilder::try_new(f)?
                    .with_row_groups(vec![rg])
                    .with_batch_size(256 * 1024)
                    .build()?;
                let mut out = Vec::new();
                for batch in reader {
                    let batch = batch?;
                    let ts_arr = batch
                        .column(ts_col)
                        .as_primitive::<TimestampNanosecondType>();
                    let vals = ts_arr.values();
                    let n = vals.len();
                    if n == 0 {
                        continue;
                    }
                    // Fast path: whole batch inside `[min_ts, max_ts)`.
                    if vals[0] >= min_ts && vals[n - 1] < max_ts {
                        out.push(batch);
                    } else if vals[n - 1] < min_ts || vals[0] >= max_ts {
                        continue;
                    } else {
                        // Data is strictly sorted by Timestamp: slice via partition_point!
                        let s = vals.partition_point(|&t| t < min_ts);
                        let e = vals.partition_point(|&t| t < max_ts);
                        if s < e {
                            out.push(batch.slice(s, e - s));
                        }
                    }
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();

        let total_rows: usize = raw_batches.iter().map(|b| b.num_rows()).sum();
        if total_rows == 0 {
            continue;
        }

        // 2. Intern `ResourceAttributes` across all loaded batches to drop ~21 GB -> ~130 MB!
        let mut ra_map: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let mut ra_dict: Vec<MapEntries> = Vec::new();
        let mut scratch = Vec::with_capacity(2048);
        let mut slices: Vec<CompactSlice> = Vec::with_capacity(raw_batches.len());
        let mut row_loc: Vec<(u16, u32)> = Vec::with_capacity(total_rows);

        for (b_idx, batch) in raw_batches.into_iter().enumerate() {
            let len = batch.num_rows();
            let ra_arr = batch.column(ra_col).as_map();
            let mut ra_ids = Vec::with_capacity(len);
            for r in 0..len {
                serialize_map_row(ra_arr, r, &mut scratch);
                let id = if let Some(&id) = ra_map.get(&scratch) {
                    id
                } else {
                    let id = ra_dict.len() as u32;
                    ra_dict.push(extract_map_row(ra_arr, r));
                    ra_map.insert(scratch.clone(), id);
                    id
                };
                ra_ids.push(id);
                row_loc.push((b_idx as u16, r as u32));
            }
            let mut cols = Vec::with_capacity(batch.num_columns() - 1);
            for (c_idx, col) in batch.columns().iter().enumerate() {
                if c_idx != ra_col {
                    cols.push(Arc::clone(col));
                }
            }
            slices.push(CompactSlice { cols, ra_ids, len });
        }
        drop(ra_map);

        let stored_idx = |col: usize| if col < ra_col { col } else { col - 1 };
        let s_ts = stored_idx(ts_col);
        let s_sev_text = stored_idx(sev_text_col);
        let s_sev_num = stored_idx(sev_num_col);
        let s_svc = stored_idx(svc_col);
        let s_body = stored_idx(body_col);
        let s_scope = stored_idx(scope_col);

        // 3. Extract flat sort keys & body slices (zero copy for Body strings!).
        let (_svc_dict, svc_ids) = intern_sorted_strings(&slices, s_svc, total_rows);
        let (_sev_dict, sev_ids) = intern_sorted_strings(&slices, s_sev_text, total_rows);
        let (_scope_dict, scope_ids) = intern_sorted_strings(&slices, s_scope, total_rows);

        let mut sev_nums = Vec::with_capacity(total_rows);
        let mut timestamps = Vec::with_capacity(total_rows);
        let mut bodies: Vec<&str> = Vec::with_capacity(total_rows);
        for sl in &slices {
            let sn = sl.cols[s_sev_num].as_primitive::<UInt8Type>();
            sev_nums.extend_from_slice(sn.values());
            let ts = sl.cols[s_ts].as_primitive::<TimestampNanosecondType>();
            timestamps.extend_from_slice(ts.values());
            let ba = sl.cols[s_body].as_string::<i32>();
            for r in 0..sl.len {
                bodies.push(ba.value(r));
            }
        }

        // 4. Parallel sort by `(ServiceName, SeverityText, SeverityNumber, ScopeName, Body, Timestamp DESC)`.
        let mut order: Vec<u32> = (0..total_rows as u32).collect();
        order.par_sort_unstable_by(|&a, &b| {
            let ai = a as usize;
            let bi = b as usize;
            svc_ids[ai]
                .cmp(&svc_ids[bi])
                .then_with(|| sev_ids[ai].cmp(&sev_ids[bi]))
                .then_with(|| sev_nums[ai].cmp(&sev_nums[bi]))
                .then_with(|| scope_ids[ai].cmp(&scope_ids[bi]))
                .then_with(|| bodies[ai].cmp(bodies[bi]))
                .then_with(|| timestamps[bi].cmp(&timestamps[ai]))
        });

        // 5. Build the 5 column-scoped `vortex.indexed` FTS tables from ONLY the sorted `Body`
        //    strings (zero schema assumptions, zero `fts.groups`).
        let sorted_bodies: Vec<&str> = order.par_iter().map(|&idx| bodies[idx as usize]).collect();
        let built_fts: BuiltIndexedFts = build_indexed_fts_configs(&sorted_bodies, &session)?;
        let num_terms = built_fts.num_terms;
        let num_term_blocks = built_fts.num_term_blocks;
        let num_posting_runs = built_fts.num_posting_runs;

        drop(sorted_bodies);
        drop(bodies);
        drop(svc_ids);
        drop(sev_ids);
        drop(scope_ids);
        drop(sev_nums);
        drop(timestamps);

        // 6. Write genuine `.vortex` file with a standard `TableLayout` root:
        //    - all columns use `vortex.zoned.v2` whole-column + 8192-row zone maps + BtrBlocks compact
        //    - ONLY the `Body` column is wrapped in `vortex.indexed` with its 5 FTS index children!
        let part_name = format!("part_{part_idx:02}.vortex");
        let local_path: PathBuf = work_dir.join(&part_name);

        let vortex_dtype = session.arrow().from_arrow_schema(&schema)?;
        let slices_arc = Arc::new(slices);
        let row_loc_arc = Arc::new(row_loc);
        let ra_dict_arc = Arc::new(ra_dict);
        let order_arc = Arc::new(order);
        let schema_clone = Arc::clone(&schema);
        let session_clone = session.clone();

        let num_chunks = total_rows.div_ceil(WRITE_CHUNK_ROWS);
        let chunk_stream = stream::iter(0..num_chunks).map(move |c_idx| {
            let start = c_idx * WRITE_CHUNK_ROWS;
            let end = ((c_idx + 1) * WRITE_CHUNK_ROWS).min(total_rows);
            let batch = gather_sorted_chunk(
                &schema_clone,
                &slices_arc,
                &row_loc_arc,
                &ra_dict_arc,
                ra_col,
                &order_arc[start..end],
            )
            .map_err(|e| vortex::error::vortex_err!("gather chunk {c_idx}: {e}"))?;
            session_clone
                .arrow()
                .from_arrow_record_batch(batch, &schema_clone)
        });
        let array_stream = ArrayStreamAdapter::new(vortex_dtype, chunk_stream);

        // Compact chunked Vortex layout strategy for the 5 `vortex.indexed` FTS children on `Body`
        // (no zone maps on index tables; 32 KiB buffer keeps sibling columns contiguous for 1 S3 GET!).
        let flat: Arc<dyn LayoutStrategy> = Arc::new(FlatLayoutStrategy::default());
        let idx_compressor: Arc<dyn CompressorPlugin> = Arc::new(
            BtrBlocksCompressorBuilder::from_session(&session)
                .with_compact()
                .disable_editions()
                .build(),
        );
        let idx_leaf: Arc<dyn LayoutStrategy> = Arc::new(RepartitionStrategy::new(
            CompressingStrategy::new(
                BufferedStrategy::new(ChunkedLayoutStrategy::new(Arc::clone(&flat)), 32 * 1024),
                idx_compressor,
            ),
            RepartitionWriterOptions {
                block_size_minimum: 16 * 1024,
                block_len_multiple: TERM_BLOCK_SIZE,
                block_size_target: Some(32 * 1024),
                canonicalize: true,
            },
        ));
        let idx_strategy: Arc<dyn LayoutStrategy> = Arc::new(TableStrategy::new(flat, idx_leaf));

        let body_compressor = BtrBlocksCompressorBuilder::from_session(&session)
            .with_compact()
            .disable_editions();
        let body_data_strategy = WriteStrategyBuilder::from_session(&session)
            .with_btrblocks_builder(body_compressor)
            .with_file_stats_zone_maps()
            .build();
        let body_indexed_strategy: Arc<dyn LayoutStrategy> = Arc::new(IndexedStrategy::new(
            body_data_strategy,
            idx_strategy,
            built_fts.configs,
        ));

        let data_compressor = BtrBlocksCompressorBuilder::from_session(&session)
            .with_compact()
            .disable_editions();
        let root_strategy: Arc<dyn LayoutStrategy> = WriteStrategyBuilder::from_session(&session)
            .with_btrblocks_builder(data_compressor)
            .with_file_stats_zone_maps()
            .with_field_writer(FieldPath::from_name("Body"), body_indexed_strategy)
            .build();

        let mut out_file = tokio::fs::File::create(&local_path).await?;
        let summary = session
            .write_options()
            .disable_editions()
            .with_strategy(root_strategy)
            .exclude_legacy_statistics()
            .write(&mut out_file, array_stream)
            .await?;
        drop(out_file);

        // Compute exact segment bytes per `vortex.indexed` child on the `Body` column!
        let seg_map = summary.footer().segment_map();
        let child_bytes = |layout: &vortex::layout::LayoutRef| -> Result<u64> {
            let mut sum = 0u64;
            layout.visit_layouts(|v| {
                for &sid in v.segment_ids() {
                    if let Some(spec) = seg_map.get(*sid as usize) {
                        sum += spec.length as u64;
                    }
                }
                Ok(())
            })?;
            Ok(sum)
        };
        let mut postings_bytes = 0u64;
        let mut terms_bytes = 0u64;
        let mut trigrams_bytes = 0u64;
        let mut header_bytes = 0u64;
        let root_children = summary.footer().layout().children()?;
        for col_layout in &root_children {
            if let Some(indexed) = col_layout.as_opt::<Indexed>() {
                let children = col_layout.children()?;
                for (i, spec) in indexed.indexes().iter().enumerate() {
                    let sz = child_bytes(&children[i + 1])?;
                    match spec.id().as_ref() {
                        IDX_POSTINGS_ID => postings_bytes = sz,
                        IDX_TERMS_ID => terms_bytes = sz,
                        IDX_TRIGRAMS_ID => trigrams_bytes = sz,
                        IDX_TERM_BLOCKS_ID | IDX_TRIGRAM_DIR_ID => header_bytes += sz,
                        _ => {}
                    }
                }
            }
        }

        let total_bytes = std::fs::metadata(&local_path)?.len();
        let build_secs = part_t0.elapsed().as_secs_f64();
        assert_eq!(summary.row_count(), total_rows as u64);

        eprintln!(
            "[ingest] built {part_name} (vortex.indexed): rows={total_rows} size={:.2} MiB (postings={:.2} terms={:.2} tri={:.2} dir={:.3} MiB, terms={num_terms}, runs={num_posting_runs}) in {build_secs:.1}s",
            total_bytes as f64 / (1024.0 * 1024.0),
            postings_bytes as f64 / (1024.0 * 1024.0),
            terms_bytes as f64 / (1024.0 * 1024.0),
            trigrams_bytes as f64 / (1024.0 * 1024.0),
            header_bytes as f64 / (1024.0 * 1024.0),
        );

        let report_idx = reports.len();
        reports.push(IngestPartReport {
            part_name: part_name.clone(),
            minute_bucket,
            rows: total_rows as u64,
            total_bytes,
            postings_bytes,
            terms_bytes,
            trigrams_bytes,
            header_bytes,
            num_terms,
            num_term_blocks,
            build_secs,
            upload_secs: 0.0,
        });

        // Pipeline upload to S3 (keep at most 2 concurrent uploads so local NVMe stays tidy).
        if upload_handles.len() >= 2 {
            let h = upload_handles.remove(0);
            let (idx, up_secs, _) = h.await??;
            reports[idx].upload_secs = up_secs;
        }

        let remote_path = if prefix.is_empty() {
            ObjectPath::from(part_name)
        } else {
            ObjectPath::from(format!("{prefix}/{part_name}"))
        };
        let store_clone = Arc::clone(&store);
        let local_clone = local_path.clone();
        upload_handles.push(tokio::spawn(async move {
            let ut0 = Instant::now();
            let sz = upload_file_to_store(&store_clone, &remote_path, &local_clone).await?;
            let _ = std::fs::remove_file(&local_clone);
            Ok((report_idx, ut0.elapsed().as_secs_f64(), sz))
        }));
    }

    for h in upload_handles {
        let (idx, up_secs, _) = h.await??;
        reports[idx].upload_secs = up_secs;
    }

    let wall_secs = t_start.elapsed().as_secs_f64();
    let cpu_secs = process_cpu_secs() - cpu_start;
    let total_rows: u64 = reports.iter().map(|r| r.rows).sum();
    let total_bytes: u64 = reports.iter().map(|r| r.total_bytes).sum();
    let total_postings_bytes: u64 = reports.iter().map(|r| r.postings_bytes).sum();
    let total_terms_bytes: u64 = reports.iter().map(|r| r.terms_bytes).sum();
    let total_trigrams_bytes: u64 = reports.iter().map(|r| r.trigrams_bytes).sum();
    let total_header_bytes: u64 = reports.iter().map(|r| r.header_bytes).sum();

    eprintln!(
        "[ingest] DONE: {} parts, {} rows, {:.2} GiB total (postings {:.2} GiB, terms {:.2} GiB, tri {:.2} MiB, hdr {:.2} MiB) in {:.1}s wall / {:.1}s CPU",
        reports.len(),
        total_rows,
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_postings_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_terms_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_trigrams_bytes as f64 / (1024.0 * 1024.0),
        total_header_bytes as f64 / (1024.0 * 1024.0),
        wall_secs,
        cpu_secs,
    );

    Ok(IngestReport {
        total_rows,
        num_parts: reports.len(),
        total_bytes,
        total_postings_bytes,
        total_terms_bytes,
        total_trigrams_bytes,
        total_header_bytes,
        wall_secs,
        cpu_secs,
        parts: reports,
    })
}
