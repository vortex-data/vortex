// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, TimestampNanosecondType, UInt32Type, UInt64Type};
use arrow_array::{Array, StructArray as ArrowStructArray};
use chrono::{DateTime, Utc};
use futures::future::try_join_all;
use object_store::ObjectStore;
use object_store::path::Path as ObjectPath;
use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::OnceCell;
use vortex::array::buffer::BufferHandle;
use vortex::array::memory::MemorySessionExt;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::{MaskFuture, VortexSessionExecute};
use vortex::arrow::ExecuteArrowExt;
use vortex::buffer::{Buffer, ByteBuffer};
use vortex::error::vortex_err;
use vortex::expr::{get_item, root, select};
use vortex::file::{DeserializeStep, Footer, OpenOptionsSessionExt, SegmentSpec, VortexFile};
use vortex::io::CoalesceConfig;
use vortex::io::object_store::ObjectStoreReadAt;
use vortex::io::segments::{SegmentFuture, SegmentId, SegmentSource};
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::layouts::indexed::Indexed;
use vortex::layout::layouts::zoned::Zoned;
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::segments::NoOpSegmentCache;
use vortex::layout::{LayoutReaderContext, LayoutRef};
use vortex::scan::selection::Selection;
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
use vortex::session::VortexSession;

use crate::fts::{
    FtsDirectory, FtsFileStatsOptions, IDX_GROUPS_ID, IDX_POSTINGS_ID, IDX_TERM_BLOCKS_ID,
    IDX_TERMS_ID, IDX_TRIGRAM_DIR_ID, IDX_TRIGRAMS_ID, PosRun, RunSet, TermEntry,
    decode_fts_directory_from_layouts, extract_overflow_list, extract_trigrams,
    find_prefix_in_block, find_term_in_block, phrase_step,
};
use crate::s3_io::CountingObjectStore;

pub const NS_PER_MIN: i64 = 60_000_000_000;
/// Single cold tail read size (covers main Vortex footer + `fts.groups`/`term_blocks`/`trigram_dir` in 1 GET!).
pub const DEFAULT_TAIL_READ_BYTES: u64 = 1024 * 1024;

/// Timestamp literals used in SearchBench queries (`2025-09-23` UTC).
/// 2025-09-23 00:00:00 UTC = 1_758_585_600 s.
pub const TS_2025_09_23_00_00_00: i64 = 1_758_585_600_000_000_000;
pub const TS_2025_09_23_00_30_00: i64 = TS_2025_09_23_00_00_00 + 30 * NS_PER_MIN;
pub const TS_2025_09_23_06_00_00: i64 = TS_2025_09_23_00_00_00 + 360 * NS_PER_MIN;

/// Ephemeral in-memory `SegmentSource` over the cold tail buffer, used ONLY during `open_part`
/// to decode the 3 tiny `vortex.indexed` directory children (`fts.groups`, `fts.term_blocks`,
/// `fts.trigram_dir`) via Vortex's own `ScanBuilder`, then immediately dropped!
struct TailSegmentSource {
    buf: ByteBuffer,
    buf_start: u64,
    segments: Arc<[SegmentSpec]>,
}

impl SegmentSource for TailSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let idx = *id as usize;
        let res = match self.segments.get(idx) {
            None => Err(vortex_err!("TailSegmentSource: unknown segment id {idx}")),
            Some(spec) => {
                if spec.offset < self.buf_start {
                    Err(vortex_err!(
                        "TailSegmentSource: segment {idx} at {} precedes tail buffer start {}",
                        spec.offset,
                        self.buf_start
                    ))
                } else {
                    let s = (spec.offset - self.buf_start) as usize;
                    let e = s + spec.length as usize;
                    if e > self.buf.len() {
                        Err(vortex_err!(
                            "TailSegmentSource: segment {idx} end {e} exceeds tail len {}",
                            self.buf.len()
                        ))
                    } else {
                        Ok(BufferHandle::new_host(
                            self.buf.slice_unaligned(s..e).aligned(spec.alignment),
                        ))
                    }
                }
            }
        };
        Box::pin(async move { res })
    }
}

fn min_segment_offset(layout: &LayoutRef, seg_map: &[SegmentSpec]) -> Result<Option<u64>> {
    let mut min_off: Option<u64> = None;
    layout.visit_layouts(|v| {
        for &sid in v.segment_ids() {
            if let Some(spec) = seg_map.get(*sid as usize) {
                min_off = Some(min_off.map_or(spec.offset, |cur| cur.min(spec.offset)));
            }
        }
        Ok(())
    })?;
    Ok(min_off)
}

/// Decoded Vortex `Footer` + `FtsDirectory` + `vortex.indexed` child layout handles for one file.
/// Holds ZERO segment/data/term/trigram/posting buffers (strict Hippodrome cold/hot rules!).
#[derive(Clone)]
pub struct OpenedPart {
    pub path: ObjectPath,
    pub file_size: u64,
    pub footer: Footer,
    pub header: Arc<FtsDirectory>,
    pub data_layout: LayoutRef,
    pub postings_layout: LayoutRef,
    pub terms_layout: LayoutRef,
    pub trigrams_layout: LayoutRef,
}

pub struct PartSlot {
    pub path: ObjectPath,
    pub file_size: u64,
    cell: OnceCell<Arc<OpenedPart>>,
}

pub struct QueryEngine {
    pub session: VortexSession,
    pub store: Arc<CountingObjectStore>,
    pub store_dyn: Arc<dyn ObjectStore>,
    pub parts: Vec<PartSlot>,
    pub tail_read_bytes: u64,
}

impl QueryEngine {
    pub fn new(
        session: VortexSession,
        store: Arc<CountingObjectStore>,
        parts: Vec<(ObjectPath, u64)>,
        tail_read_bytes: u64,
    ) -> Self {
        let store_dyn: Arc<dyn ObjectStore> = store.clone();
        let slots = parts
            .into_iter()
            .map(|(path, file_size)| PartSlot {
                path,
                file_size,
                cell: OnceCell::new(),
            })
            .collect();
        Self {
            session,
            store,
            store_dyn,
            parts: slots,
            tail_read_bytes,
        }
    }

    /// Open a single `.vortex` file's `Footer` + decode the 3 tiny `vortex.indexed` directory
    /// children (`fts.groups`, `fts.term_blocks`, `fts.trigram_dir`) in ONE cold tail range GET,
    /// then immediately drop the tail buffer so ZERO data segments are cached!
    pub async fn open_part(&self, idx: usize) -> Result<Arc<OpenedPart>> {
        let slot = &self.parts[idx];
        slot.cell
            .get_or_try_init(|| async {
                let file_size = slot.file_size;
                let read_len = self.tail_read_bytes.min(file_size);
                let tail_start = file_size - read_len;
                let tail_bytes = self
                    .store
                    .fetch_range(&slot.path, tail_start..file_size)
                    .await?;

                let mut deserializer =
                    Footer::deserializer(ByteBuffer::from(tail_bytes), self.session.clone())
                        .with_size(file_size);
                let footer = loop {
                    match deserializer.deserialize()? {
                        DeserializeStep::NeedMoreData { offset, len } => {
                            let more = self
                                .store
                                .fetch_range(&slot.path, offset..(offset + len as u64))
                                .await?;
                            deserializer.prefix_data(ByteBuffer::from(more));
                        }
                        DeserializeStep::NeedFileSize => {
                            unreachable!("file_size was provided")
                        }
                        DeserializeStep::Done(footer) => break footer,
                    }
                };

                let root_layout = footer.layout();
                let indexed = root_layout
                    .as_opt::<Indexed>()
                    .ok_or_else(|| anyhow!("{} root layout is not vortex.indexed", slot.path))?;
                let children = root_layout.children()?;
                let data_layout = children[0].clone();

                let mut postings_layout = None;
                let mut terms_layout = None;
                let mut trigrams_layout = None;
                let mut groups_layout = None;
                let mut term_blocks_layout = None;
                let mut trigram_dir_layout = None;
                let mut stats_opts = FtsFileStatsOptions::default();

                for (i, spec) in indexed.indexes().iter().enumerate() {
                    let child = children[i + 1].clone();
                    match spec.id().as_ref() {
                        IDX_POSTINGS_ID => postings_layout = Some(child),
                        IDX_TERMS_ID => terms_layout = Some(child),
                        IDX_TRIGRAMS_ID => trigrams_layout = Some(child),
                        IDX_GROUPS_ID => {
                            stats_opts = FtsFileStatsOptions::from_bytes(spec.options())?;
                            groups_layout = Some(child);
                        }
                        IDX_TERM_BLOCKS_ID => term_blocks_layout = Some(child),
                        IDX_TRIGRAM_DIR_ID => trigram_dir_layout = Some(child),
                        _ => {}
                    }
                }

                let postings_layout =
                    postings_layout.ok_or_else(|| anyhow!("missing {IDX_POSTINGS_ID}"))?;
                let terms_layout = terms_layout.ok_or_else(|| anyhow!("missing {IDX_TERMS_ID}"))?;
                let trigrams_layout =
                    trigrams_layout.ok_or_else(|| anyhow!("missing {IDX_TRIGRAMS_ID}"))?;
                let groups_layout =
                    groups_layout.ok_or_else(|| anyhow!("missing {IDX_GROUPS_ID}"))?;
                let term_blocks_layout =
                    term_blocks_layout.ok_or_else(|| anyhow!("missing {IDX_TERM_BLOCKS_ID}"))?;
                let trigram_dir_layout =
                    trigram_dir_layout.ok_or_else(|| anyhow!("missing {IDX_TRIGRAM_DIR_ID}"))?;

                let seg_map = footer.segment_map();
                let mut min_dir_off = u64::MAX;
                for dir_l in [&groups_layout, &term_blocks_layout, &trigram_dir_layout] {
                    if let Some(off) = min_segment_offset(dir_l, seg_map)? {
                        min_dir_off = min_dir_off.min(off);
                    }
                }

                let buf = deserializer.buffer();
                let buf_start = file_size - buf.len() as u64;

                let (full_buf, full_start) = if min_dir_off < buf_start {
                    let missing = self
                        .store
                        .fetch_range(&slot.path, min_dir_off..buf_start)
                        .await?;
                    let mut combined = Vec::with_capacity(missing.len() + buf.len());
                    combined.extend_from_slice(&missing);
                    combined.extend_from_slice(buf.as_slice());
                    (ByteBuffer::from(combined), min_dir_off)
                } else {
                    (buf.clone(), buf_start)
                };

                let tail_source: Arc<dyn SegmentSource> = Arc::new(TailSegmentSource {
                    buf: full_buf,
                    buf_start: full_start,
                    segments: Arc::clone(seg_map),
                });

                let header = decode_fts_directory_from_layouts(
                    &self.session,
                    &groups_layout,
                    &term_blocks_layout,
                    &trigram_dir_layout,
                    stats_opts,
                    Arc::clone(&tail_source),
                )
                .await?;

                // Explicitly drop tail buffer & temporary segment source!
                drop(tail_source);
                drop(deserializer);

                Ok(Arc::new(OpenedPart {
                    path: slot.path.clone(),
                    file_size,
                    footer,
                    header: Arc::new(header),
                    data_layout,
                    postings_layout,
                    terms_layout,
                    trigrams_layout,
                }))
            })
            .await
            .cloned()
    }

    /// Open all parts across all CPU cores via `tokio::spawn` (true multi-core footer + dir decode!).
    pub async fn open_all_parts(self: &Arc<Self>) -> Result<Vec<Arc<OpenedPart>>> {
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                tokio::spawn(async move { engine.open_part(i).await })
            })
            .collect();
        let joined = try_join_all(handles).await?;
        joined.into_iter().collect()
    }

    /// Construct a fresh `VortexFile` handle backed by `ObjectStoreReadAt` (64 KiB gap coalescing),
    /// `NoOpSegmentCache` (0 cached data segments!), and `CountingObjectStore`!
    async fn vortex_file(&self, part: &OpenedPart) -> Result<VortexFile> {
        let source = ObjectStoreReadAt::new_with_allocator(
            Arc::clone(&self.store_dyn),
            part.path.clone(),
            self.session.handle(),
            self.session.allocator(),
        )
        .with_coalesce_config(CoalesceConfig::new(64 * 1024, 8 * 1024 * 1024));
        let vf = self
            .session
            .open_options()
            .with_footer(part.footer.clone())
            .with_file_size(part.file_size)
            .with_segment_cache(Arc::new(NoOpSegmentCache))
            .open(Arc::new(source))
            .await?;
        Ok(vf)
    }

    /// Scan selected term blocks from `vortex.idx.fts.terms` in ONE single Vortex `ScanBuilder` scan!
    /// When `count_only == true`, projects ONLY `["term", "doc_freq"]` via Vortex column projection.
    async fn scan_term_blocks(
        &self,
        part: &OpenedPart,
        mut block_ids: Vec<usize>,
        count_only: bool,
    ) -> Result<FxHashMap<usize, Vec<TermEntry>>> {
        block_ids.sort_unstable();
        block_ids.dedup();
        if block_ids.is_empty() {
            return Ok(FxHashMap::default());
        }

        let vf = self.vortex_file(part).await?;
        let reader = part.terms_layout.new_reader(
            Arc::from(IDX_TERMS_ID),
            vf.segment_source(),
            &self.session,
            &LayoutReaderContext::default(),
        )?;

        let proj = if count_only {
            select(["term", "doc_freq"], root()).bind(part.terms_layout.dtype())?
        } else {
            select(
                ["term", "doc_freq", "posting_row_start", "posting_row_len"],
                root(),
            )
            .bind(part.terms_layout.dtype())?
        };

        let is_contiguous = block_ids.windows(2).all(|w| w[1] == w[0] + 1);
        let arr = if is_contiguous {
            let first = &part.header.term_blocks[block_ids[0]];
            let last = &part.header.term_blocks[*block_ids.last().unwrap()];
            let r_start = first.term_row_start as u64;
            let r_end = (last.term_row_start + last.term_row_len) as u64;
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_row_range(r_start..r_end)
                .into_array_stream()?
                .read_all()
                .await?
        } else {
            let mut tm = RoaringTreemap::new();
            for &bid in &block_ids {
                let tb = &part.header.term_blocks[bid];
                let s = tb.term_row_start as u64;
                let e = (tb.term_row_start + tb.term_row_len) as u64;
                tm.insert_range(s..e);
            }
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_selection(Selection::IncludeRoaring(tm))
                .into_array_stream()?
                .read_all()
                .await?
        };

        let mut ctx = self.session.create_execution_ctx();
        let arrow = arr.execute_arrow(None, &mut ctx)?;
        let st = arrow
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .ok_or_else(|| anyhow!("terms scan did not return StructArray"))?;

        let terms_col = st.column(0).as_ref();
        let dfs = st.column(1).as_primitive::<UInt32Type>().values();
        let p_starts = if !count_only {
            Some(st.column(2).as_primitive::<UInt64Type>().values())
        } else {
            None
        };
        let p_lens = if !count_only {
            Some(st.column(3).as_primitive::<UInt32Type>().values())
        } else {
            None
        };

        let mut out = FxHashMap::default();
        let mut offset = 0usize;
        for bid in block_ids {
            let len = part.header.term_blocks[bid].term_row_len as usize;
            let mut entries = Vec::with_capacity(len);
            for i in offset..offset + len {
                entries.push(TermEntry {
                    term: extract_str_at(terms_col, i)?.to_owned(),
                    doc_freq: dfs[i],
                    posting_row_start: p_starts.map_or(0, |s| s[i]),
                    posting_row_len: p_lens.map_or(0, |l| l[i]),
                });
            }
            offset += len;
            out.insert(bid, entries);
        }
        Ok(out)
    }

    async fn resolve_exact_terms(
        &self,
        part: &OpenedPart,
        terms: &[&str],
        count_only: bool,
    ) -> Result<Vec<Option<TermEntry>>> {
        let mut block_ids = Vec::with_capacity(terms.len());
        let mut term_to_bid = Vec::with_capacity(terms.len());
        for &t in terms {
            let bid = part.header.find_term_block(t);
            term_to_bid.push(bid);
            if let Some(b) = bid {
                block_ids.push(b);
            }
        }
        let blocks = self.scan_term_blocks(part, block_ids, count_only).await?;
        let mut out = Vec::with_capacity(terms.len());
        for (i, &t) in terms.iter().enumerate() {
            if let Some(bid) = term_to_bid[i] {
                if let Some(entries) = blocks.get(&bid) {
                    out.push(find_term_in_block(entries, t).cloned());
                    continue;
                }
            }
            out.push(None);
        }
        Ok(out)
    }

    async fn resolve_prefix_terms(
        &self,
        part: &OpenedPart,
        prefix: &str,
    ) -> Result<Vec<TermEntry>> {
        let range = part.header.find_prefix_blocks(prefix);
        if range.is_empty() {
            return Ok(Vec::new());
        }
        let bids: Vec<usize> = range.clone().collect();
        let blocks = self.scan_term_blocks(part, bids, false).await?;
        let mut matches = Vec::new();
        for bid in range {
            if let Some(entries) = blocks.get(&bid) {
                matches.extend_from_slice(find_prefix_in_block(entries, prefix));
            }
        }
        Ok(matches)
    }

    /// Resolve all terms matching a trigram-accelerated predicate by scanning `vortex.idx.fts.trigrams`
    /// and `vortex.idx.fts.terms` via genuine Vortex `ScanBuilder` scans!
    async fn resolve_trigram_terms<F>(
        &self,
        part: &OpenedPart,
        literal_for_trigrams: &str,
        optional_prefix: Option<&str>,
        predicate: F,
    ) -> Result<Vec<TermEntry>>
    where
        F: Fn(&str) -> bool,
    {
        let tris = extract_trigrams(literal_for_trigrams);
        if tris.is_empty() {
            bail!("trigram literal too short: {literal_for_trigrams}");
        }
        let mut tri_entries = Vec::with_capacity(tris.len());
        for tri in tris {
            let Some(te) = part.header.find_trigram(tri) else {
                return Ok(Vec::new());
            };
            if te.row_len == 0 {
                return Ok(Vec::new());
            }
            tri_entries.push(te);
        }
        tri_entries.sort_unstable_by_key(|e| e.row_start);

        let vf = self.vortex_file(part).await?;
        let reader = part.trigrams_layout.new_reader(
            Arc::from(IDX_TRIGRAMS_ID),
            vf.segment_source(),
            &self.session,
            &LayoutReaderContext::default(),
        )?;
        let proj = get_item("block_id", root()).bind(part.trigrams_layout.dtype())?;
        let arr = if tri_entries.len() == 1 {
            let s = tri_entries[0].row_start as u64;
            let e = (tri_entries[0].row_start + tri_entries[0].row_len) as u64;
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_row_range(s..e)
                .into_array_stream()?
                .read_all()
                .await?
        } else {
            let mut tm = RoaringTreemap::new();
            for te in &tri_entries {
                tm.insert_range((te.row_start as u64)..((te.row_start + te.row_len) as u64));
            }
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_selection(Selection::IncludeRoaring(tm))
                .into_array_stream()?
                .read_all()
                .await?
        };

        let mut ctx = self.session.create_execution_ctx();
        let arrow = arr.execute_arrow(None, &mut ctx)?;
        let all_bids = arrow.as_primitive::<UInt32Type>().values();

        let mut offset = 0usize;
        let first_len = tri_entries[0].row_len as usize;
        let mut cand: Vec<u32> = all_bids[offset..offset + first_len].to_vec();
        offset += first_len;
        for te in &tri_entries[1..] {
            let len = te.row_len as usize;
            let next = &all_bids[offset..offset + len];
            offset += len;
            cand = intersect_sorted_u32(&cand, next);
            if cand.is_empty() {
                return Ok(Vec::new());
            }
        }

        let prefix_range = optional_prefix.map(|p| part.header.find_prefix_blocks(p));
        let bids: Vec<usize> = cand
            .into_iter()
            .map(|b| b as usize)
            .filter(|b| match &prefix_range {
                Some(r) => r.contains(b),
                None => true,
            })
            .collect();
        if bids.is_empty() {
            return Ok(Vec::new());
        }

        let blocks = self.scan_term_blocks(part, bids.clone(), false).await?;
        let mut matches = Vec::new();
        for bid in bids {
            if let Some(entries) = blocks.get(&bid) {
                for e in entries {
                    if predicate(&e.term) {
                        matches.push(e.clone());
                    }
                }
            }
        }
        Ok(matches)
    }

    /// Scan non-positional `RunSet`s from `vortex.idx.fts.postings` via ONE single Vortex scan,
    /// projecting ONLY `["start", "len"]` (skipping `pos_mask` and `overflow_pos` on S3!).
    async fn scan_run_sets(
        &self,
        part: &OpenedPart,
        entries: &[TermEntry],
    ) -> Result<Vec<RunSet>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_unstable_by_key(|&i| entries[i].posting_row_start);

        let vf = self.vortex_file(part).await?;
        let reader = part.postings_layout.new_reader(
            Arc::from(IDX_POSTINGS_ID),
            vf.segment_source(),
            &self.session,
            &LayoutReaderContext::default(),
        )?;
        let proj = select(["start", "len"], root()).bind(part.postings_layout.dtype())?;

        let is_contiguous = order.windows(2).all(|w| {
            let a = &entries[w[0]];
            let b = &entries[w[1]];
            a.posting_row_start + a.posting_row_len as u64 == b.posting_row_start
        });

        let arr = if is_contiguous {
            let first = &entries[order[0]];
            let last = &entries[*order.last().unwrap()];
            let s = first.posting_row_start;
            let e = last.posting_row_start + last.posting_row_len as u64;
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_row_range(s..e)
                .into_array_stream()?
                .read_all()
                .await?
        } else {
            let mut tm = RoaringTreemap::new();
            for &idx in &order {
                let e = &entries[idx];
                tm.insert_range(e.posting_row_start..(e.posting_row_start + e.posting_row_len as u64));
            }
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_selection(Selection::IncludeRoaring(tm))
                .into_array_stream()?
                .read_all()
                .await?
        };

        let mut ctx = self.session.create_execution_ctx();
        let arrow = arr.execute_arrow(None, &mut ctx)?;
        let st = arrow
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .ok_or_else(|| anyhow!("postings scan did not return StructArray"))?;
        let starts = st.column(0).as_primitive::<UInt32Type>().values();
        let lens = st.column(1).as_primitive::<UInt32Type>().values();

        let mut out = vec![RunSet::empty(); entries.len()];
        let mut off = 0usize;
        for idx in order {
            let len = entries[idx].posting_row_len as usize;
            out[idx] = RunSet::from_start_len(&starts[off..off + len], &lens[off..off + len]);
            off += len;
        }
        Ok(out)
    }

    /// Scan positional `Vec<PosRun>`s from `vortex.idx.fts.postings` via ONE single Vortex scan,
    /// projecting `["start", "len", "pos_mask", "overflow_pos"]`.
    async fn scan_pos_runs(
        &self,
        part: &OpenedPart,
        entries: &[TermEntry],
    ) -> Result<Vec<Vec<PosRun>>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_unstable_by_key(|&i| entries[i].posting_row_start);

        let vf = self.vortex_file(part).await?;
        let reader = part.postings_layout.new_reader(
            Arc::from(IDX_POSTINGS_ID),
            vf.segment_source(),
            &self.session,
            &LayoutReaderContext::default(),
        )?;
        let proj =
            select(["start", "len", "pos_mask", "overflow_pos"], root()).bind(part.postings_layout.dtype())?;

        let is_contiguous = order.windows(2).all(|w| {
            let a = &entries[w[0]];
            let b = &entries[w[1]];
            a.posting_row_start + a.posting_row_len as u64 == b.posting_row_start
        });

        let arr = if is_contiguous {
            let first = &entries[order[0]];
            let last = &entries[*order.last().unwrap()];
            let s = first.posting_row_start;
            let e = last.posting_row_start + last.posting_row_len as u64;
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_row_range(s..e)
                .into_array_stream()?
                .read_all()
                .await?
        } else {
            let mut tm = RoaringTreemap::new();
            for &idx in &order {
                let e = &entries[idx];
                tm.insert_range(e.posting_row_start..(e.posting_row_start + e.posting_row_len as u64));
            }
            ScanBuilder::new(self.session.clone(), reader)
                .with_projection(proj)
                .with_selection(Selection::IncludeRoaring(tm))
                .into_array_stream()?
                .read_all()
                .await?
        };

        let mut ctx = self.session.create_execution_ctx();
        let arrow = arr.execute_arrow(None, &mut ctx)?;
        let st = arrow
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .ok_or_else(|| anyhow!("pos postings scan did not return StructArray"))?;
        let starts = st.column(0).as_primitive::<UInt32Type>().values();
        let lens = st.column(1).as_primitive::<UInt32Type>().values();
        let masks = st.column(2).as_primitive::<UInt64Type>().values();
        let ov_col = st.column(3).as_ref();

        let mut out: Vec<Vec<PosRun>> = vec![Vec::new(); entries.len()];
        let mut off = 0usize;
        for idx in order {
            let len = entries[idx].posting_row_len as usize;
            let mut runs = Vec::with_capacity(len);
            for i in off..off + len {
                let s = starts[i];
                let e = s + lens[i];
                let pos_mask = masks[i];
                let overflow = if (pos_mask & crate::fts::OVERFLOW_BIT) != 0 {
                    extract_overflow_list(ov_col, i)?
                } else {
                    Vec::new()
                };
                runs.push(PosRun {
                    start: s,
                    end: e,
                    pos_mask,
                    overflow,
                });
            }
            out[idx] = runs;
            off += len;
        }
        Ok(out)
    }

    async fn eval_body_count_or_runset(
        &self,
        part: &OpenedPart,
        filter: &BodyFilter,
        count_only: bool,
    ) -> Result<BodyEval> {
        match filter {
            BodyFilter::All => {
                if count_only {
                    Ok(BodyEval::Count(part.header.row_count as u64))
                } else {
                    Ok(BodyEval::Runs(RunSet::full(part.header.row_count)))
                }
            }
            BodyFilter::Term(t) => {
                let resolved = self.resolve_exact_terms(part, &[t], count_only).await?;
                let Some(entry) = &resolved[0] else {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                };
                if count_only {
                    return Ok(BodyEval::Count(entry.doc_freq as u64));
                }
                let mut sets = self.scan_run_sets(part, std::slice::from_ref(entry)).await?;
                Ok(BodyEval::Runs(sets.pop().unwrap_or_default()))
            }
            BodyFilter::And(terms) => {
                let resolved = self.resolve_exact_terms(part, terms, false).await?;
                let mut entries = Vec::with_capacity(terms.len());
                for opt in resolved {
                    let Some(e) = opt else {
                        return Ok(if count_only {
                            BodyEval::Count(0)
                        } else {
                            BodyEval::Runs(RunSet::empty())
                        });
                    };
                    entries.push(e);
                }
                entries.sort_by_key(|e| e.doc_freq);
                let sets = self.scan_run_sets(part, &entries).await?;
                let mut acc = sets[0].clone();
                for s in &sets[1..] {
                    acc = acc.intersect(s);
                    if acc.is_empty() {
                        break;
                    }
                }
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::Or(terms) => {
                let resolved = self.resolve_exact_terms(part, terms, false).await?;
                let entries: Vec<TermEntry> = resolved.into_iter().flatten().collect();
                if entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                if count_only && entries.len() == 1 {
                    return Ok(BodyEval::Count(entries[0].doc_freq as u64));
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::union_many(sets);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::MinMatch { terms, min_match } => {
                let resolved = self.resolve_exact_terms(part, terms, false).await?;
                let entries: Vec<TermEntry> = resolved.into_iter().flatten().collect();
                if entries.len() < *min_match {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::min_match(&sets, *min_match);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::Phrase(words) => {
                let rs = self.eval_phrase(part, words).await?;
                Ok(if count_only {
                    BodyEval::Count(rs.count())
                } else {
                    BodyEval::Runs(rs)
                })
            }
            BodyFilter::PhraseOrTerm { phrase, term } => {
                let mut all_terms: Vec<&str> = phrase.to_vec();
                all_terms.push(*term);
                let resolved = self.resolve_exact_terms(part, &all_terms, false).await?;
                let phrase_ok = resolved[..phrase.len()].iter().all(|o| o.is_some());
                let extra_opt = resolved[phrase.len()].clone();

                if !phrase_ok {
                    return match extra_opt {
                        None => Ok(if count_only {
                            BodyEval::Count(0)
                        } else {
                            BodyEval::Runs(RunSet::empty())
                        }),
                        Some(e) if count_only => Ok(BodyEval::Count(e.doc_freq as u64)),
                        Some(e) => {
                            let mut sets = self.scan_run_sets(part, &[e]).await?;
                            Ok(BodyEval::Runs(sets.pop().unwrap_or_default()))
                        }
                    };
                }

                let mut uniq_entries: Vec<TermEntry> = Vec::new();
                let mut map_idx = Vec::with_capacity(phrase.len() + 1);
                for o in &resolved[..phrase.len()] {
                    let e = o.clone().unwrap();
                    if let Some(p) = uniq_entries.iter().position(|u| u.term == e.term) {
                        map_idx.push(p);
                    } else {
                        map_idx.push(uniq_entries.len());
                        uniq_entries.push(e);
                    }
                }
                let extra_idx = if let Some(e) = extra_opt {
                    if let Some(p) = uniq_entries.iter().position(|u| u.term == e.term) {
                        Some(p)
                    } else {
                        let p = uniq_entries.len();
                        uniq_entries.push(e);
                        Some(p)
                    }
                } else {
                    None
                };

                let pos_lists = self.scan_pos_runs(part, &uniq_entries).await?;
                let mut cur = pos_lists[map_idx[0]].clone();
                for &u in &map_idx[1..] {
                    if cur.is_empty() {
                        break;
                    }
                    cur = phrase_step(&cur, &pos_lists[u]);
                }
                let phrase_rs = RunSet::from_pos_runs(&cur);
                let acc = if let Some(ei) = extra_idx {
                    phrase_rs.union(&RunSet::from_pos_runs(&pos_lists[ei]))
                } else {
                    phrase_rs
                };
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::PhraseAndTerm { phrase, term } => {
                let mut all_terms: Vec<&str> = phrase.to_vec();
                all_terms.push(*term);
                let resolved = self.resolve_exact_terms(part, &all_terms, false).await?;
                if resolved.iter().any(|o| o.is_none()) {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                let mut uniq_entries: Vec<TermEntry> = Vec::new();
                let mut map_idx = Vec::with_capacity(resolved.len());
                for o in resolved {
                    let e = o.unwrap();
                    if let Some(p) = uniq_entries.iter().position(|u| u.term == e.term) {
                        map_idx.push(p);
                    } else {
                        map_idx.push(uniq_entries.len());
                        uniq_entries.push(e);
                    }
                }
                let pos_lists = self.scan_pos_runs(part, &uniq_entries).await?;
                let mut cur = pos_lists[map_idx[0]].clone();
                for &u in &map_idx[1..phrase.len()] {
                    if cur.is_empty() {
                        break;
                    }
                    cur = phrase_step(&cur, &pos_lists[u]);
                }
                let phrase_rs = RunSet::from_pos_runs(&cur);
                let extra_rs = RunSet::from_pos_runs(&pos_lists[map_idx[phrase.len()]]);
                let acc = phrase_rs.intersect(&extra_rs);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::Prefix(p) => {
                let entries = self.resolve_prefix_terms(part, p).await?;
                if entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                if count_only && entries.len() == 1 {
                    return Ok(BodyEval::Count(entries[0].doc_freq as u64));
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::union_many(sets);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::Suffix(s) => {
                let suffix = *s;
                let entries = self
                    .resolve_trigram_terms(part, suffix, None, |tok| tok.ends_with(suffix))
                    .await?;
                if entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                if count_only && entries.len() == 1 {
                    return Ok(BodyEval::Count(entries[0].doc_freq as u64));
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::union_many(sets);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::Infix(sub) => {
                let needle = *sub;
                let entries = self
                    .resolve_trigram_terms(part, needle, None, |tok| tok.contains(needle))
                    .await?;
                if entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                if count_only && entries.len() == 1 {
                    return Ok(BodyEval::Count(entries[0].doc_freq as u64));
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::union_many(sets);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::RegexCChe => {
                let entries = self
                    .resolve_trigram_terms(part, "che", Some("c"), |tok| {
                        let b = tok.as_bytes();
                        b.len() == 5
                            && b[0] == b'c'
                            && b[1].is_ascii_alphanumeric()
                            && &b[2..] == b"che"
                    })
                    .await?;
                if entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                if count_only && entries.len() == 1 {
                    return Ok(BodyEval::Count(entries[0].doc_freq as u64));
                }
                let sets = self.scan_run_sets(part, &entries).await?;
                let acc = RunSet::union_many(sets);
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
            BodyFilter::AndNot { include_any, exclude } => {
                let mut all_terms: Vec<&str> = include_any.to_vec();
                all_terms.push(*exclude);
                let resolved = self.resolve_exact_terms(part, &all_terms, false).await?;
                let inc_entries: Vec<TermEntry> = resolved[..include_any.len()]
                    .iter()
                    .flatten()
                    .cloned()
                    .collect();
                if inc_entries.is_empty() {
                    return Ok(if count_only {
                        BodyEval::Count(0)
                    } else {
                        BodyEval::Runs(RunSet::empty())
                    });
                }
                let exc_opt = resolved[include_any.len()].clone();
                if exc_opt.is_none() && count_only && inc_entries.len() == 1 {
                    return Ok(BodyEval::Count(inc_entries[0].doc_freq as u64));
                }
                let mut all_entries = inc_entries;
                let has_exc = if let Some(e) = exc_opt {
                    all_entries.push(e);
                    true
                } else {
                    false
                };
                let mut sets = self.scan_run_sets(part, &all_entries).await?;
                let exc_rs = if has_exc {
                    Some(sets.pop().unwrap())
                } else {
                    None
                };
                let mut acc = RunSet::union_many(sets);
                if let Some(exc) = exc_rs {
                    acc = acc.difference(&exc);
                }
                Ok(if count_only {
                    BodyEval::Count(acc.count())
                } else {
                    BodyEval::Runs(acc)
                })
            }
        }
    }

    async fn eval_phrase(&self, part: &OpenedPart, words: &[&str]) -> Result<RunSet> {
        let mut uniq: Vec<&str> = Vec::new();
        let mut word_to_u: Vec<usize> = Vec::with_capacity(words.len());
        for &w in words {
            if let Some(pos) = uniq.iter().position(|&x| x == w) {
                word_to_u.push(pos);
            } else {
                word_to_u.push(uniq.len());
                uniq.push(w);
            }
        }
        let resolved = self.resolve_exact_terms(part, &uniq, false).await?;
        let mut entries = Vec::with_capacity(uniq.len());
        for opt in resolved {
            let Some(e) = opt else {
                return Ok(RunSet::empty());
            };
            entries.push(e);
        }
        let pos_lists = self.scan_pos_runs(part, &entries).await?;
        let mut cur = pos_lists[word_to_u[0]].clone();
        for &u in &word_to_u[1..] {
            if cur.is_empty() {
                return Ok(RunSet::empty());
            }
            cur = phrase_step(&cur, &pos_lists[u]);
        }
        Ok(RunSet::from_pos_runs(&cur))
    }

    async fn eval_part_runset(&self, part: &OpenedPart, q: &QuerySpec) -> Result<RunSet> {
        if let Some((lo, hi)) = q.ts_window {
            if part.header.max_ts < lo || part.header.min_ts > hi {
                return Ok(RunSet::empty());
            }
        }

        let group_rs = if q.service.is_some() || q.min_severity.is_some() {
            let rs = part.header.group_filter_runs(q.service, q.min_severity);
            if rs.is_empty() {
                return Ok(RunSet::empty());
            }
            Some(rs)
        } else {
            None
        };

        let body_rs = match self.eval_body_count_or_runset(part, &q.body, false).await? {
            BodyEval::Runs(r) => r,
            BodyEval::Count(_) => unreachable!(),
        };
        let mut rs = match group_rs {
            Some(g) => g.intersect(&body_rs),
            None => body_rs,
        };
        if rs.is_empty() {
            return Ok(rs);
        }

        if let Some((lo, hi)) = q.ts_window {
            if part.header.min_ts < lo || part.header.max_ts > hi {
                let rows: Vec<u64> = rs
                    .runs
                    .iter()
                    .flat_map(|&(s, e)| (s as u64)..(e as u64))
                    .collect();
                let ts_vals = self.read_timestamps_for_rows(part, &rows).await?;
                let mut filtered_runs: Vec<(u32, u32)> = Vec::new();
                for (&row, &ts) in rows.iter().zip(ts_vals.iter()) {
                    if ts >= lo && ts <= hi {
                        let r32 = row as u32;
                        if let Some(last) = filtered_runs.last_mut() {
                            if last.1 == r32 {
                                last.1 = r32 + 1;
                                continue;
                            }
                        }
                        filtered_runs.push((r32, r32 + 1));
                    }
                }
                rs = RunSet {
                    runs: filtered_runs,
                };
            }
        }
        Ok(rs)
    }

    /// Read the fine-grained `Timestamp` 8192-row zone map from child 0 (`data` `TableLayout`) ->
    /// `"Timestamp"` `vortex.zoned.v2` layout!
    async fn read_timestamp_zone_map(
        &self,
        part: &OpenedPart,
        vf: &VortexFile,
    ) -> Result<Option<(usize, Vec<i64>, Vec<i64>)>> {
        let data_layout = &part.data_layout;
        let Some(fields) = data_layout.dtype().as_struct_fields_opt() else {
            return Ok(None);
        };
        let Some(ts_idx) = fields.find("Timestamp") else {
            return Ok(None);
        };
        let ts_layout = data_layout.children()?[ts_idx].clone();
        let Some(zoned) = ts_layout.as_opt::<Zoned>() else {
            return Ok(None);
        };

        let Some((zm_idx, zm_spec)) = zoned
            .zone_maps()
            .iter()
            .enumerate()
            .min_by_key(|(_, spec)| spec.zone_len())
        else {
            return Ok(None);
        };
        let zone_len = zm_spec.zone_len();
        let zones_layout = ts_layout.children()?[zm_idx + 1].clone();
        let reader = zones_layout.new_reader(
            Arc::from("Timestamp.zones"),
            vf.segment_source(),
            &self.session,
            &LayoutReaderContext::default(),
        )?;
        let bound_root = root().bind(zones_layout.dtype())?;
        let arr = reader
            .projection_evaluation(
                &(0..zones_layout.row_count()),
                &bound_root,
                MaskFuture::new_true(zones_layout.row_count() as usize),
            )?
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st = arrow_arr
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .ok_or_else(|| anyhow!("zone table is not a StructArray"))?;

        let mut min_col = None;
        let mut max_col = None;
        for (i, field) in st.fields().iter().enumerate() {
            let name = field.name().to_ascii_lowercase();
            if name == "min" || name.ends_with(".min") || name.contains("min") {
                if !name.contains("null") && min_col.is_none() {
                    min_col = Some(st.column(i));
                }
            } else if (name == "max" || name.ends_with(".max") || name.contains("max"))
                && max_col.is_none()
            {
                max_col = Some(st.column(i));
            }
        }
        let (Some(min_arr), Some(max_arr)) = (min_col, max_col) else {
            return Ok(None);
        };
        let mins = extract_i64_values(min_arr.as_ref())?;
        let maxs = extract_i64_values(max_arr.as_ref())?;
        Ok(Some((zone_len, mins, maxs)))
    }

    async fn read_timestamps_for_rows(&self, part: &OpenedPart, rows: &[u64]) -> Result<Vec<i64>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let vf = self.vortex_file(part).await?;
        let proj = get_item("Timestamp", root()).bind(vf.dtype())?;
        let indices = StrictSortedBuffer::try_new(Buffer::copy_from(rows))?;
        let arr = vf
            .scan()?
            .with_projection(proj)
            .with_row_indices(indices)
            .into_array_stream()?
            .read_all()
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        extract_i64_values(arrow_arr.as_ref())
    }

    async fn materialize_recent_rows(
        &self,
        part: &OpenedPart,
        rows: &[u64],
    ) -> Result<Vec<RecentRow>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let vf = self.vortex_file(part).await?;
        let proj = select(["Timestamp", "ServiceName", "SeverityText", "Body"], root())
            .bind(vf.dtype())?;
        let indices = StrictSortedBuffer::try_new(Buffer::copy_from(rows))?;
        let arr = vf
            .scan()?
            .with_projection(proj)
            .with_row_indices(indices)
            .into_array_stream()?
            .read_all()
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st = arrow_arr
            .as_any()
            .downcast_ref::<ArrowStructArray>()
            .ok_or_else(|| anyhow!("projected recent scan did not return StructArray"))?;
        let ts_vals = extract_i64_values(st.column(0).as_ref())?;
        let svcs = extract_str_values(st.column(1).as_ref())?;
        let sevs = extract_str_values(st.column(2).as_ref())?;
        let bodies = extract_str_values(st.column(3).as_ref())?;

        let mut out = Vec::with_capacity(ts_vals.len());
        for i in 0..ts_vals.len() {
            out.push(RecentRow {
                timestamp_ns: ts_vals[i],
                service: svcs[i].clone(),
                severity: sevs[i].clone(),
                body: bodies[i].clone(),
            });
        }
        Ok(out)
    }

    pub async fn execute(self: &Arc<Self>, q: &QuerySpec) -> Result<QueryResult> {
        match q.kind {
            QueryKind::Count => self.exec_count(q).await,
            QueryKind::GroupBySeverity { ordered } => self.exec_group_by_severity(q, ordered).await,
            QueryKind::GroupByScope { ordered, limit } => {
                self.exec_group_by_scope(q, ordered, limit).await
            }
            QueryKind::GroupBySeverityScope { limit } => {
                self.exec_group_by_severity_scope(q, limit).await
            }
            QueryKind::GroupByMinute { ordered } => self.exec_group_by_minute(q, ordered).await,
            QueryKind::RecentOrdered { limit } => self.exec_recent_ordered(q, limit).await,
            QueryKind::RecentUnordered { limit } => self.exec_recent_unordered(q, limit).await,
        }
    }

    async fn exec_count(self: &Arc<Self>, q: &QuerySpec) -> Result<QueryResult> {
        // Fuse `open_part(i)` + per-part query execution inside ONE spawned task per file!
        // That way as soon as file `i`'s footer finishes downloading & decoding, file `i`
        // IMMEDIATELY issues its term/posting S3 GETs without waiting for the slowest of the 30 opens!
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                let q = q.clone();
                tokio::spawn(async move {
                    let part = engine.open_part(i).await?;
                    let fully_in_window = match q.ts_window {
                        None => true,
                        Some((lo, hi)) => {
                            if part.header.max_ts < lo || part.header.min_ts > hi {
                                return Ok::<u64, anyhow::Error>(0);
                            }
                            part.header.min_ts >= lo && part.header.max_ts <= hi
                        }
                    };
                    if fully_in_window && q.service.is_none() && q.min_severity.is_none() {
                        match engine.eval_body_count_or_runset(&part, &q.body, true).await? {
                            BodyEval::Count(c) => Ok(c),
                            BodyEval::Runs(r) => Ok(r.count()),
                        }
                    } else {
                        let rs = engine.eval_part_runset(&part, &q).await?;
                        Ok(rs.count())
                    }
                })
            })
            .collect();
        let counts: Vec<u64> = try_join_all(handles)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        Ok(QueryResult::Count(counts.into_iter().sum()))
    }

    async fn exec_group_by_severity(
        self: &Arc<Self>,
        q: &QuerySpec,
        _ordered: bool,
    ) -> Result<QueryResult> {
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                let q = q.clone();
                tokio::spawn(async move {
                    let part = engine.open_part(i).await?;
                    let rs = engine.eval_part_runset(&part, &q).await?;
                    let mut local: FxHashMap<u16, u64> = FxHashMap::default();
                    rs.count_by_group(&part.header.group_runs, |g, c| {
                        *local.entry(g.severity_id).or_default() += c;
                    });
                    let mut named = FxHashMap::default();
                    for (id, c) in local {
                        named.insert(part.header.severities[id as usize].clone(), c);
                    }
                    Ok::<_, anyhow::Error>(named)
                })
            })
            .collect();
        let partials: Vec<FxHashMap<String, u64>> = try_join_all(handles)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut merged: FxHashMap<String, u64> = FxHashMap::default();
        for p in partials {
            for (k, v) in p {
                *merged.entry(k).or_default() += v;
            }
        }
        let mut rows: Vec<(String, u64)> = merged.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(QueryResult::GroupBy1(rows))
    }

    async fn exec_group_by_scope(
        self: &Arc<Self>,
        q: &QuerySpec,
        _ordered: bool,
        limit: Option<usize>,
    ) -> Result<QueryResult> {
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                let q = q.clone();
                tokio::spawn(async move {
                    let part = engine.open_part(i).await?;
                    let rs = engine.eval_part_runset(&part, &q).await?;
                    let mut local: FxHashMap<u16, u64> = FxHashMap::default();
                    rs.count_by_group(&part.header.group_runs, |g, c| {
                        *local.entry(g.scope_id).or_default() += c;
                    });
                    let mut named = FxHashMap::default();
                    for (id, c) in local {
                        named.insert(part.header.scopes[id as usize].clone(), c);
                    }
                    Ok::<_, anyhow::Error>(named)
                })
            })
            .collect();
        let partials: Vec<FxHashMap<String, u64>> = try_join_all(handles)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut merged: FxHashMap<String, u64> = FxHashMap::default();
        for p in partials {
            for (k, v) in p {
                *merged.entry(k).or_default() += v;
            }
        }
        let mut rows: Vec<(String, u64)> = merged.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some(lim) = limit {
            rows.truncate(lim);
        }
        Ok(QueryResult::GroupBy1(rows))
    }

    async fn exec_group_by_severity_scope(
        self: &Arc<Self>,
        q: &QuerySpec,
        limit: usize,
    ) -> Result<QueryResult> {
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                let q = q.clone();
                tokio::spawn(async move {
                    let part = engine.open_part(i).await?;
                    let rs = engine.eval_part_runset(&part, &q).await?;
                    let mut local: FxHashMap<(u16, u16), u64> = FxHashMap::default();
                    rs.count_by_group(&part.header.group_runs, |g, c| {
                        *local.entry((g.severity_id, g.scope_id)).or_default() += c;
                    });
                    let mut named = FxHashMap::default();
                    for ((sev_id, scope_id), c) in local {
                        named.insert(
                            (
                                part.header.severities[sev_id as usize].clone(),
                                part.header.scopes[scope_id as usize].clone(),
                            ),
                            c,
                        );
                    }
                    Ok::<_, anyhow::Error>(named)
                })
            })
            .collect();
        let partials: Vec<FxHashMap<(String, String), u64>> = try_join_all(handles)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut merged: FxHashMap<(String, String), u64> = FxHashMap::default();
        for p in partials {
            for (k, v) in p {
                *merged.entry(k).or_default() += v;
            }
        }
        let mut rows: Vec<(String, String, u64)> =
            merged.into_iter().map(|((a, b), c)| (a, b, c)).collect();
        rows.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        rows.truncate(limit);
        Ok(QueryResult::GroupBy2(rows))
    }

    async fn exec_group_by_minute(
        self: &Arc<Self>,
        q: &QuerySpec,
        _ordered: bool,
    ) -> Result<QueryResult> {
        let handles: Vec<_> = (0..self.parts.len())
            .map(|i| {
                let engine = Arc::clone(self);
                let q = q.clone();
                tokio::spawn(async move {
                    let part = engine.open_part(i).await?;
                    let min_bucket = part.header.min_ts.div_euclid(NS_PER_MIN);
                    let max_bucket = part.header.max_ts.div_euclid(NS_PER_MIN);
                    if min_bucket == max_bucket {
                        let cnt = if q.service.is_none()
                            && q.min_severity.is_none()
                            && q.ts_window.is_none()
                        {
                            match engine.eval_body_count_or_runset(&part, &q.body, true).await? {
                                BodyEval::Count(c) => c,
                                BodyEval::Runs(r) => r.count(),
                            }
                        } else {
                            engine.eval_part_runset(&part, &q).await?.count()
                        };
                        if cnt > 0 {
                            return Ok::<_, anyhow::Error>(vec![(min_bucket * NS_PER_MIN, cnt)]);
                        }
                        return Ok(Vec::new());
                    }
                    let rs = engine.eval_part_runset(&part, &q).await?;
                    if rs.is_empty() {
                        return Ok(Vec::new());
                    }
                    let rows: Vec<u64> = rs
                        .runs
                        .iter()
                        .flat_map(|&(s, e)| (s as u64)..(e as u64))
                        .collect();
                    let ts_vals = engine.read_timestamps_for_rows(&part, &rows).await?;
                    let mut counts: FxHashMap<i64, u64> = FxHashMap::default();
                    for ts in ts_vals {
                        *counts.entry(ts.div_euclid(NS_PER_MIN) * NS_PER_MIN).or_default() += 1;
                    }
                    Ok(counts.into_iter().collect())
                })
            })
            .collect();
        let partials: Vec<Vec<(i64, u64)>> = try_join_all(handles)
            .await?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut map: BTreeMap<i64, u64> = BTreeMap::new();
        for vec in partials {
            for (m, c) in vec {
                *map.entry(m).or_default() += c;
            }
        }
        let rows: Vec<(String, u64)> = map
            .into_iter()
            .map(|(ts_ns, c)| (format_timestamp_ns(ts_ns), c))
            .collect();
        Ok(QueryResult::GroupBy1(rows))
    }

    async fn exec_recent_ordered(
        self: &Arc<Self>,
        q: &QuerySpec,
        limit: usize,
    ) -> Result<QueryResult> {
        let mut parts = self.open_all_parts().await?;
        if let Some((lo, hi)) = q.ts_window {
            parts.retain(|p| p.header.max_ts >= lo && p.header.min_ts <= hi);
        }
        parts.sort_by_key(|p| Reverse(p.header.max_ts));

        let mut global_top: Vec<(i64, usize, u32)> = Vec::new();

        for (p_idx, part) in parts.iter().enumerate() {
            if global_top.len() >= limit && global_top[limit - 1].0 >= part.header.max_ts {
                break;
            }
            let vf = self.vortex_file(part).await?;
            // Overlap FTS RunSet evaluation with reading the 8192-row Timestamp zone map!
            let (rs, zone_map_opt) = tokio::try_join!(
                self.eval_part_runset(part, q),
                self.read_timestamp_zone_map(part, &vf),
            )?;
            if rs.is_empty() {
                continue;
            }

            let threshold_init = if global_top.len() >= limit {
                Some(global_top[limit - 1].0)
            } else {
                None
            };

            if let Some((zone_len, zone_mins, zone_maxs)) = zone_map_opt {
                let (lo, hi) = q.ts_window.unwrap_or((i64::MIN, i64::MAX));
                let num_zones = zone_maxs.len();
                let mut cand_zones: Vec<(i64, usize)> = Vec::new();
                let mut z_seen = vec![false; num_zones];
                for &(s, e) in &rs.runs {
                    let z0 = (s as usize) / zone_len;
                    let z1 = ((e as usize).saturating_sub(1)) / zone_len;
                    for z in z0..=z1.min(num_zones - 1) {
                        if !z_seen[z] {
                            z_seen[z] = true;
                            let zmax = zone_maxs[z];
                            let zmin = zone_mins[z];
                            if zmax < lo || zmin > hi {
                                continue;
                            }
                            if let Some(th) = threshold_init {
                                if zmax <= th {
                                    continue;
                                }
                            }
                            cand_zones.push((zmax, z));
                        }
                    }
                }
                cand_zones.sort_unstable_by(|a, b| b.0.cmp(&a.0));

                let mut cursor = 0usize;
                let mut batch_sz = 16usize;
                while cursor < cand_zones.len() {
                    let cur_thresh = if global_top.len() >= limit {
                        Some(global_top[limit - 1].0)
                    } else {
                        None
                    };
                    if let Some(th) = cur_thresh {
                        if cand_zones[cursor].0 <= th {
                            break;
                        }
                    }
                    let end = (cursor + batch_sz).min(cand_zones.len());
                    let mut batch_zones: Vec<usize> = cand_zones[cursor..end]
                        .iter()
                        .filter(|&&(zmax, _)| cur_thresh.is_none_or(|th| zmax > th))
                        .map(|&(_, z)| z)
                        .collect();
                    cursor = end;
                    batch_sz = (batch_sz * 2).min(64);
                    if batch_zones.is_empty() {
                        break;
                    }
                    batch_zones.sort_unstable();

                    let mut batch_zone_runs: Vec<(u32, u32)> = Vec::with_capacity(batch_zones.len());
                    for z in batch_zones {
                        let zs = (z * zone_len) as u32;
                        let ze = (((z + 1) * zone_len) as u32).min(part.header.row_count);
                        if let Some(last) = batch_zone_runs.last_mut() {
                            if last.1 == zs {
                                last.1 = ze;
                                continue;
                            }
                        }
                        batch_zone_runs.push((zs, ze));
                    }
                    let sub_rs = rs.intersect(&RunSet {
                        runs: batch_zone_runs,
                    });
                    if sub_rs.is_empty() {
                        continue;
                    }
                    let row_ids: Vec<u64> = sub_rs
                        .runs
                        .iter()
                        .flat_map(|&(s, e)| (s as u64)..(e as u64))
                        .collect();
                    let ts_vals = self.read_timestamps_for_rows(part, &row_ids).await?;
                    let batch_thresh = if global_top.len() >= limit {
                        Some(global_top[limit - 1].0)
                    } else {
                        None
                    };
                    for (&row, &ts) in row_ids.iter().zip(ts_vals.iter()) {
                        if ts >= lo && ts <= hi && batch_thresh.is_none_or(|th| ts > th) {
                            global_top.push((ts, p_idx, row as u32));
                        }
                    }
                    global_top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                    global_top.truncate(limit);
                }
            } else {
                let (lo, hi) = q.ts_window.unwrap_or((i64::MIN, i64::MAX));
                let row_ids: Vec<u64> = rs
                    .runs
                    .iter()
                    .flat_map(|&(s, e)| (s as u64)..(e as u64))
                    .collect();
                let ts_vals = self.read_timestamps_for_rows(part, &row_ids).await?;
                for (&row, &ts) in row_ids.iter().zip(ts_vals.iter()) {
                    if ts >= lo && ts <= hi {
                        global_top.push((ts, p_idx, row as u32));
                    }
                }
                global_top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                global_top.truncate(limit);
            }
        }

        let mut by_part: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        for &(_, p_idx, row) in &global_top {
            by_part.entry(p_idx).or_default().push(row as u64);
        }
        let mut out_rows = Vec::with_capacity(global_top.len());
        for (p_idx, mut rows) in by_part {
            rows.sort_unstable();
            rows.dedup();
            let part = &parts[p_idx];
            let fetched = self.materialize_recent_rows(part, &rows).await?;
            out_rows.extend(fetched);
        }
        out_rows.sort_by(|a, b| b.timestamp_ns.cmp(&a.timestamp_ns));
        out_rows.truncate(limit);
        Ok(QueryResult::Recent(out_rows))
    }

    async fn exec_recent_unordered(&self, q: &QuerySpec, limit: usize) -> Result<QueryResult> {
        let mut out_rows = Vec::with_capacity(limit);
        for idx in 0..self.parts.len() {
            if out_rows.len() >= limit {
                break;
            }
            let part = self.open_part(idx).await?;
            let rs = self.eval_part_runset(&part, q).await?;
            if rs.is_empty() {
                continue;
            }
            let need = limit - out_rows.len();
            let row_ids: Vec<u64> = rs.take_first(need).into_iter().map(|r| r as u64).collect();
            let fetched = self.materialize_recent_rows(&part, &row_ids).await?;
            out_rows.extend(fetched);
        }
        out_rows.truncate(limit);
        Ok(QueryResult::Recent(out_rows))
    }
}

enum BodyEval {
    Count(u64),
    Runs(RunSet),
}

fn intersect_sorted_u32(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn extract_i64_values(arr: &dyn Array) -> Result<Vec<i64>> {
    if let Some(a) = arr.as_primitive_opt::<TimestampNanosecondType>() {
        return Ok(a.values().to_vec());
    }
    if let Some(a) = arr.as_primitive_opt::<Int64Type>() {
        return Ok(a.values().to_vec());
    }
    bail!(
        "expected Timestamp(ns) or Int64 array, got {:?}",
        arr.data_type()
    )
}

fn extract_str_at<'a>(arr: &'a dyn Array, idx: usize) -> Result<&'a str> {
    if let Some(a) = arr.as_string_opt::<i32>() {
        return Ok(a.value(idx));
    }
    if let Some(a) = arr.as_string_view_opt() {
        return Ok(a.value(idx));
    }
    if let Some(a) = arr.as_string_opt::<i64>() {
        return Ok(a.value(idx));
    }
    bail!("expected String/StringView array, got {:?}", arr.data_type())
}

fn extract_str_values(arr: &dyn Array) -> Result<Vec<String>> {
    if let Some(a) = arr.as_string_opt::<i32>() {
        return Ok((0..a.len()).map(|i| a.value(i).to_owned()).collect());
    }
    if let Some(a) = arr.as_string_view_opt() {
        return Ok((0..a.len()).map(|i| a.value(i).to_owned()).collect());
    }
    if let Some(a) = arr.as_string_opt::<i64>() {
        return Ok((0..a.len()).map(|i| a.value(i).to_owned()).collect());
    }
    bail!("expected String/StringView array, got {:?}", arr.data_type())
}

pub fn format_timestamp_ns(ts_ns: i64) -> String {
    let secs = ts_ns.div_euclid(1_000_000_000);
    let nsec = ts_ns.rem_euclid(1_000_000_000) as u32;
    let dt = DateTime::<Utc>::from_timestamp(secs, nsec).unwrap_or(DateTime::<Utc>::UNIX_EPOCH);
    if nsec == 0 {
        dt.format("%Y-%m-%d %H:%M:%S+00:00").to_string()
    } else {
        let frac = format!("{nsec:09}");
        let trimmed = frac.trim_end_matches('0');
        format!("{}.{trimmed}+00:00", dt.format("%Y-%m-%d %H:%M:%S"))
    }
}

#[derive(Clone, Debug)]
pub enum BodyFilter {
    All,
    Term(&'static str),
    And(&'static [&'static str]),
    Or(&'static [&'static str]),
    MinMatch {
        terms: &'static [&'static str],
        min_match: usize,
    },
    Phrase(&'static [&'static str]),
    PhraseOrTerm {
        phrase: &'static [&'static str],
        term: &'static str,
    },
    PhraseAndTerm {
        phrase: &'static [&'static str],
        term: &'static str,
    },
    Prefix(&'static str),
    Suffix(&'static str),
    Infix(&'static str),
    RegexCChe,
    AndNot {
        include_any: &'static [&'static str],
        exclude: &'static str,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum QueryKind {
    Count,
    GroupBySeverity { ordered: bool },
    GroupByScope { ordered: bool, limit: Option<usize> },
    GroupBySeverityScope { limit: usize },
    GroupByMinute { ordered: bool },
    RecentOrdered { limit: usize },
    RecentUnordered { limit: usize },
}

#[derive(Clone, Debug)]
pub struct QuerySpec {
    pub id: u32,
    pub category: &'static str,
    pub body: BodyFilter,
    pub service: Option<&'static str>,
    pub min_severity: Option<u8>,
    pub ts_window: Option<(i64, i64)>,
    pub kind: QueryKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecentRow {
    pub timestamp_ns: i64,
    pub service: String,
    pub severity: String,
    pub body: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum QueryResult {
    Count(u64),
    GroupBy1(Vec<(String, u64)>),
    GroupBy2(Vec<(String, String, u64)>),
    Recent(Vec<RecentRow>),
}

impl QueryResult {
    pub fn row_count(&self) -> usize {
        match self {
            Self::Count(_) => 1,
            Self::GroupBy1(v) => v.len(),
            Self::GroupBy2(v) => v.len(),
            Self::Recent(v) => v.len(),
        }
    }

    pub fn format_log_block(&self, qid: u32) -> String {
        let mut s = format!(
            "===== Q{qid} (rows: {}) =====\n----- result -----\n",
            self.row_count()
        );
        match self {
            Self::Count(c) => {
                s.push_str(&format!("{c}\n"));
            }
            Self::GroupBy1(v) => {
                for (k, c) in v {
                    s.push_str(&format!("{k}\t{c}\n"));
                }
            }
            Self::GroupBy2(v) => {
                for (k1, k2, c) in v {
                    s.push_str(&format!("{k1}\t{k2}\t{c}\n"));
                }
            }
            Self::Recent(v) => {
                for r in v {
                    let body_escaped = r.body.replace('\t', "\\t").replace('\n', "\\n");
                    s.push_str(&format!(
                        "{}\t{}\t{}\t{}\n",
                        format_timestamp_ns(r.timestamp_ns),
                        r.service,
                        r.severity,
                        body_escaped
                    ));
                }
            }
        }
        s
    }
}

/// All 57 common queries in Hippodrome (`Q01–Q12, Q14–Q21, Q25–Q32, Q54–Q58, Q60–Q83`).
pub fn all_57_queries() -> Vec<QuerySpec> {
    let w6h = Some((TS_2025_09_23_00_00_00, TS_2025_09_23_06_00_00));
    let w30m = Some((TS_2025_09_23_00_00_00, TS_2025_09_23_00_30_00));
    let q = |id, category, body, service, min_severity, ts_window, kind| QuerySpec {
        id,
        category,
        body,
        service,
        min_severity,
        ts_window,
        kind,
    };

    vec![
        // Count (28 queries: Q01-Q12, Q14-Q21, Q25-Q32)
        q(1, "count", BodyFilter::Term("error"), None, None, None, QueryKind::Count),
        q(2, "count", BodyFilter::Term("payment"), None, None, None, QueryKind::Count),
        q(3, "count", BodyFilter::And(&["failed", "order"]), None, None, None, QueryKind::Count),
        q(4, "count", BodyFilter::And(&["failed", "charge", "card", "cache"]), None, None, None, QueryKind::Count),
        q(5, "count", BodyFilter::And(&["failed", "send", "order", "confirmation", "email", "service", "expected", "post"]), None, None, None, QueryKind::Count),
        q(6, "count", BodyFilter::Or(&["error", "failed"]), None, None, None, QueryKind::Count),
        q(7, "count", BodyFilter::Or(&["connection", "request", "conversion", "post"]), None, None, None, QueryKind::Count),
        q(8, "count", BodyFilter::Or(&["payment", "exception", "refused", "send", "confirmation", "email", "expected", "deadline"]), None, None, None, QueryKind::Count),
        q(9, "count", BodyFilter::MinMatch { terms: &["error", "failed", "charge", "cache"], min_match: 2 }, None, None, None, QueryKind::Count),
        q(10, "count", BodyFilter::Phrase(&["place", "order"]), None, None, None, QueryKind::Count),
        q(11, "count", BodyFilter::Phrase(&["failed", "to", "place", "order"]), None, None, None, QueryKind::Count),
        q(12, "count", BodyFilter::Phrase(&["post", "to", "email", "service", "expected", "200", "got", "500"]), None, None, None, QueryKind::Count),
        q(14, "count", BodyFilter::PhraseOrTerm { phrase: &["failed", "to", "place", "order"], term: "charge" }, None, None, None, QueryKind::Count),
        q(15, "count", BodyFilter::PhraseAndTerm { phrase: &["failed", "to", "place", "order"], term: "charge" }, None, None, None, QueryKind::Count),
        q(16, "count", BodyFilter::Prefix("charg"), None, None, None, QueryKind::Count),
        q(17, "count", BodyFilter::Prefix("ord"), None, None, None, QueryKind::Count),
        q(18, "count", BodyFilter::Prefix("conn"), None, None, None, QueryKind::Count),
        q(19, "count", BodyFilter::RegexCChe, None, None, None, QueryKind::Count),
        q(20, "count", BodyFilter::Prefix("conn"), None, None, None, QueryKind::Count),
        q(21, "count", BodyFilter::Prefix("charg"), None, None, None, QueryKind::Count),
        q(25, "count", BodyFilter::Prefix("conn"), None, None, None, QueryKind::Count),
        q(26, "count", BodyFilter::Suffix("tion"), None, None, None, QueryKind::Count),
        q(27, "count", BodyFilter::Infix("nnec"), None, None, None, QueryKind::Count),
        q(28, "count", BodyFilter::AndNot { include_any: &["error"], exclude: "cache" }, None, None, None, QueryKind::Count),
        q(29, "count", BodyFilter::AndNot { include_any: &["error", "failed"], exclude: "charge" }, None, None, None, QueryKind::Count),
        q(30, "count", BodyFilter::Term("error"), None, None, w6h, QueryKind::Count),
        q(31, "count", BodyFilter::Term("failed"), Some("frontend"), None, w6h, QueryKind::Count),
        q(32, "count", BodyFilter::Or(&["payment", "exception", "refused", "send", "confirmation", "email", "expected", "deadline"]), None, None, w6h, QueryKind::Count),

        // Group By (13 queries: Q54-Q58, Q60-Q67)
        q(54, "group_by", BodyFilter::Or(&["error", "failed"]), None, None, None, QueryKind::GroupBySeverity { ordered: true }),
        q(55, "group_by", BodyFilter::Term("charge"), None, None, None, QueryKind::GroupBySeverity { ordered: true }),
        q(56, "group_by", BodyFilter::And(&["failed", "order"]), None, None, None, QueryKind::GroupBySeverity { ordered: false }),
        q(57, "group_by", BodyFilter::Or(&["error", "failed"]), None, None, None, QueryKind::GroupByScope { ordered: true, limit: Some(20) }),
        q(58, "group_by", BodyFilter::Prefix("charg"), None, None, None, QueryKind::GroupByScope { ordered: true, limit: Some(20) }),
        q(60, "group_by", BodyFilter::Or(&["error", "failed"]), None, None, None, QueryKind::GroupByScope { ordered: false, limit: None }),
        q(61, "group_by", BodyFilter::Term("error"), None, None, None, QueryKind::GroupByMinute { ordered: true }),
        q(62, "group_by", BodyFilter::And(&["failed", "order"]), None, None, None, QueryKind::GroupByMinute { ordered: true }),
        q(63, "group_by", BodyFilter::Phrase(&["failed", "to", "place", "order"]), None, None, None, QueryKind::GroupByMinute { ordered: true }),
        q(64, "group_by", BodyFilter::Or(&["error", "failed", "charge"]), None, None, None, QueryKind::GroupByMinute { ordered: true }),
        q(65, "group_by", BodyFilter::Term("error"), None, None, None, QueryKind::GroupByMinute { ordered: false }),
        q(66, "group_by", BodyFilter::Term("failed"), Some("frontend"), None, None, QueryKind::GroupBySeverity { ordered: true }),
        q(67, "group_by", BodyFilter::Or(&["error", "failed"]), None, None, None, QueryKind::GroupBySeverityScope { limit: 20 }),

        // Recent Ordered (8 queries: Q68-Q75)
        q(68, "recent_ordered", BodyFilter::And(&["failed", "order"]), Some("checkout"), None, w30m, QueryKind::RecentOrdered { limit: 100 }),
        q(69, "recent_ordered", BodyFilter::Or(&["error", "failed", "charge"]), None, Some(13), w30m, QueryKind::RecentOrdered { limit: 100 }),
        q(70, "recent_ordered", BodyFilter::Term("error"), None, None, w6h, QueryKind::RecentOrdered { limit: 100 }),
        q(71, "recent_ordered", BodyFilter::Phrase(&["failed", "to", "place", "order"]), None, None, w6h, QueryKind::RecentOrdered { limit: 100 }),
        q(72, "recent_ordered", BodyFilter::Term("charge"), Some("payment"), None, w30m, QueryKind::RecentOrdered { limit: 100 }),
        q(73, "recent_ordered", BodyFilter::All, Some("cart"), None, w30m, QueryKind::RecentOrdered { limit: 100 }),
        q(74, "recent_ordered", BodyFilter::Prefix("charg"), None, None, w6h, QueryKind::RecentOrdered { limit: 100 }),
        q(75, "recent_ordered", BodyFilter::Or(&["connection", "request", "conversion"]), None, None, w30m, QueryKind::RecentOrdered { limit: 100 }),

        // Recent Unordered (8 queries: Q76-Q83)
        q(76, "recent_unordered", BodyFilter::And(&["failed", "order"]), Some("checkout"), None, w30m, QueryKind::RecentUnordered { limit: 100 }),
        q(77, "recent_unordered", BodyFilter::Or(&["error", "failed", "charge"]), None, Some(13), w30m, QueryKind::RecentUnordered { limit: 100 }),
        q(78, "recent_unordered", BodyFilter::Term("error"), None, None, w6h, QueryKind::RecentUnordered { limit: 100 }),
        q(79, "recent_unordered", BodyFilter::Phrase(&["failed", "to", "place", "order"]), None, None, w6h, QueryKind::RecentUnordered { limit: 100 }),
        q(80, "recent_unordered", BodyFilter::Term("charge"), Some("payment"), None, w30m, QueryKind::RecentUnordered { limit: 100 }),
        q(81, "recent_unordered", BodyFilter::All, Some("cart"), None, w30m, QueryKind::RecentUnordered { limit: 100 }),
        q(82, "recent_unordered", BodyFilter::Prefix("charg"), None, None, w6h, QueryKind::RecentUnordered { limit: 100 }),
        q(83, "recent_unordered", BodyFilter::Or(&["connection", "request", "conversion"]), None, None, w30m, QueryKind::RecentUnordered { limit: 100 }),
    ]
}
