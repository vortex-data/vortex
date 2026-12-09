// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use arrow_array::builder::{ListBuilder, StringBuilder, UInt16Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, PrimitiveArray as ArrowPrimitiveArray, RecordBatch, StructArray as ArrowStructArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use vortex::array::stream::ArrayStreamExt;
use vortex::array::{ArrayRef, ExecutionCtx, VortexSessionExecute};
use vortex::arrow::{ArrowSessionExt, ExecuteArrowExt};
use vortex::dtype::{DType, Nullability, PType, StructFields};
use vortex::error::{VortexResult, vortex_bail};
use vortex::expr::BoundExpression;
use vortex::layout::layouts::indexed::{
    BuiltIndex, IndexBuilder, IndexConfig, IndexId, IndexQueryPlan, IndexSessionExt, IndexVTable,
    IndexVTableRef, RowLocator,
};
use vortex::layout::scan::scan_builder::ScanBuilder;
use vortex::layout::segments::SegmentSource;
use vortex::layout::{LayoutReaderContext, LayoutRef};
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

pub const TERM_BLOCK_SIZE: usize = 1024;
pub const OVERFLOW_BIT: u64 = 1u64 << 63;

// Stable `vortex.indexed` index kind IDs for our 6 Vortex-native FTS auxiliary children.
pub const IDX_POSTINGS_ID: &str = "vortex.idx.fts.postings";
pub const IDX_TERMS_ID: &str = "vortex.idx.fts.terms";
pub const IDX_TRIGRAMS_ID: &str = "vortex.idx.fts.trigrams";
pub const IDX_GROUPS_ID: &str = "vortex.idx.fts.groups";
pub const IDX_TERM_BLOCKS_ID: &str = "vortex.idx.fts.term_blocks";
pub const IDX_TRIGRAM_DIR_ID: &str = "vortex.idx.fts.trigram_dir";

/// Exact SearchBench/TextBench/DuckDB tokenizer:
/// maximal runs of ASCII alphanumeric chars after lowercasing (`A-Z` -> `a-z`,
/// `U+0130` -> `'i'`, `U+212A` -> `'k'`). Calls `f(token, position)` in order.
#[inline]
pub fn tokenize_with_positions<F: FnMut(&str, u16)>(body: &str, mut f: F) {
    let bytes = body.as_bytes();
    let mut pos: u16 = 0;
    if body.is_ascii() {
        let mut buf = [0u8; 256];
        let mut i = 0;
        let len = bytes.len();
        while i < len {
            while i < len && !bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i >= len {
                break;
            }
            let start = i;
            let mut has_upper = false;
            while i < len && bytes[i].is_ascii_alphanumeric() {
                has_upper |= bytes[i].is_ascii_uppercase();
                i += 1;
            }
            let tok_len = i - start;
            if !has_upper {
                // SAFETY: `bytes[start..i]` are valid ASCII bytes.
                let tok = unsafe { std::str::from_utf8_unchecked(&bytes[start..i]) };
                f(tok, pos);
            } else if tok_len <= buf.len() {
                for (dst, &src) in buf[..tok_len].iter_mut().zip(&bytes[start..i]) {
                    *dst = src.to_ascii_lowercase();
                }
                let tok = unsafe { std::str::from_utf8_unchecked(&buf[..tok_len]) };
                f(tok, pos);
            } else {
                let lowered: Vec<u8> = bytes[start..i]
                    .iter()
                    .map(|b| b.to_ascii_lowercase())
                    .collect();
                let tok = unsafe { std::str::from_utf8_unchecked(&lowered) };
                f(tok, pos);
            }
            pos = pos.saturating_add(1);
        }
    } else {
        let mut tok = String::new();
        for ch in body.chars() {
            let mapped = match ch {
                'a'..='z' | '0'..='9' => Some(ch),
                'A'..='Z' => Some(ch.to_ascii_lowercase()),
                '\u{0130}' => Some('i'),
                '\u{212A}' => Some('k'),
                _ => None,
            };
            if let Some(c) = mapped {
                tok.push(c);
            } else if !tok.is_empty() {
                f(&tok, pos);
                tok.clear();
                pos = pos.saturating_add(1);
            }
        }
        if !tok.is_empty() {
            f(&tok, pos);
        }
    }
}

#[inline]
pub fn pack_trigram(tri: [u8; 3]) -> u32 {
    ((tri[0] as u32) << 16) | ((tri[1] as u32) << 8) | (tri[2] as u32)
}

/// Extract sorted, deduplicated packed 3-byte trigrams from a literal substring (lowercased ASCII).
pub fn extract_trigrams(lit: &str) -> Vec<u32> {
    let b = lit.as_bytes();
    if b.len() < 3 {
        return Vec::new();
    }
    let mut out: Vec<u32> = b
        .windows(3)
        .map(|w| pack_trigram([w[0], w[1], w[2]]))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Contiguous row range with constant `(ServiceName, SeverityText, SeverityNumber, ScopeName)`.
#[derive(Clone, Debug)]
pub struct GroupRun {
    pub start: u32,
    pub end: u32,
    pub service_id: u16,
    pub severity_id: u16,
    pub severity_num: u8,
    pub scope_id: u16,
}

#[derive(Clone, Debug)]
pub struct TermBlockEntry {
    pub first_term: String,
    pub term_row_start: u32,
    pub term_row_len: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct TrigramEntry {
    pub trigram: u32,
    pub row_start: u32,
    pub row_len: u32,
}

/// In-memory FTS directory decoded directly from the 3 tiny `vortex.indexed` directory children
/// (`fts.groups`, `fts.term_blocks`, `fts.trigram_dir`) fetched in the single cold tail GET!
#[derive(Clone)]
pub struct FtsDirectory {
    pub row_count: u32,
    pub min_ts: i64,
    pub max_ts: i64,
    pub services: Vec<String>,
    pub severities: Vec<String>,
    pub scopes: Vec<String>,
    pub group_runs: Vec<GroupRun>,
    pub term_blocks: Vec<TermBlockEntry>,
    pub trigrams: Vec<TrigramEntry>,
}

impl FtsDirectory {
    pub fn service_id(&self, name: &str) -> Option<u16> {
        self.services
            .iter()
            .position(|s| s == name)
            .map(|i| i as u16)
    }

    pub fn group_filter_runs(&self, service: Option<&str>, min_severity_num: Option<u8>) -> RunSet {
        let svc_id = match service {
            Some(s) => match self.service_id(s) {
                Some(id) => Some(id),
                None => return RunSet::empty(),
            },
            None => None,
        };
        let mut runs = Vec::new();
        for g in &self.group_runs {
            if let Some(id) = svc_id {
                if g.service_id != id {
                    continue;
                }
            }
            if let Some(min_sev) = min_severity_num {
                if g.severity_num < min_sev {
                    continue;
                }
            }
            if let Some(last) = runs.last_mut() {
                let (_, end): &mut (u32, u32) = last;
                if *end == g.start {
                    *end = g.end;
                    continue;
                }
            }
            runs.push((g.start, g.end));
        }
        RunSet { runs }
    }

    pub fn find_term_block(&self, term: &str) -> Option<usize> {
        if self.term_blocks.is_empty() {
            return None;
        }
        let idx = self
            .term_blocks
            .partition_point(|b| b.first_term.as_str() <= term);
        if idx == 0 { None } else { Some(idx - 1) }
    }

    pub fn find_prefix_blocks(&self, prefix: &str) -> Range<usize> {
        if self.term_blocks.is_empty() {
            return 0..0;
        }
        let first_gt = self
            .term_blocks
            .partition_point(|b| b.first_term.as_str() <= prefix);
        let start = first_gt.saturating_sub(1);
        let mut upper = prefix.as_bytes().to_vec();
        let mut end = self.term_blocks.len();
        while let Some(last) = upper.pop() {
            if last < 0xFF {
                upper.push(last + 1);
                if let Ok(upper_str) = std::str::from_utf8(&upper) {
                    end = self
                        .term_blocks
                        .partition_point(|b| b.first_term.as_str() < upper_str);
                }
                break;
            }
        }
        start..end.max(start)
    }

    pub fn find_trigram(&self, tri: u32) -> Option<TrigramEntry> {
        self.trigrams
            .binary_search_by_key(&tri, |e| e.trigram)
            .ok()
            .map(|i| self.trigrams[i])
    }
}

/// Decoded term entry from scanning `vortex.idx.fts.terms`.
#[derive(Clone, Debug)]
pub struct TermEntry {
    pub term: String,
    pub doc_freq: u32,
    pub posting_row_start: u64,
    pub posting_row_len: u32,
}

/// Sorted, disjoint half-open doc ID intervals `[start, end)`.
#[derive(Clone, Debug, Default)]
pub struct RunSet {
    pub runs: Vec<(u32, u32)>,
}

impl RunSet {
    pub fn empty() -> Self {
        Self { runs: Vec::new() }
    }

    pub fn full(row_count: u32) -> Self {
        if row_count == 0 {
            Self::empty()
        } else {
            Self {
                runs: vec![(0, row_count)],
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    pub fn count(&self) -> u64 {
        self.runs.iter().map(|&(s, e)| (e - s) as u64).sum()
    }

    pub fn from_start_len(starts: &[u32], lens: &[u32]) -> Self {
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(starts.len());
        for (&s, &l) in starts.iter().zip(lens.iter()) {
            let e = s + l;
            if let Some(last) = runs.last_mut() {
                if last.1 == s {
                    last.1 = e;
                    continue;
                }
            }
            runs.push((s, e));
        }
        Self { runs }
    }

    pub fn from_pos_runs(pos_runs: &[PosRun]) -> Self {
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(pos_runs.len());
        for pr in pos_runs {
            if let Some(last) = runs.last_mut() {
                if last.1 == pr.start {
                    last.1 = pr.end;
                    continue;
                }
            }
            runs.push((pr.start, pr.end));
        }
        Self { runs }
    }

    pub fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.runs.len() && j < other.runs.len() {
            let (s1, e1) = self.runs[i];
            let (s2, e2) = other.runs[j];
            let s = s1.max(s2);
            let e = e1.min(e2);
            if s < e {
                out.push((s, e));
            }
            if e1 <= e2 {
                i += 1;
            } else {
                j += 1;
            }
        }
        Self { runs: out }
    }

    pub fn union(&self, other: &Self) -> Self {
        if self.runs.is_empty() {
            return other.clone();
        }
        if other.runs.is_empty() {
            return self.clone();
        }
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(self.runs.len() + other.runs.len());
        let (mut i, mut j) = (0, 0);
        let push = |out: &mut Vec<(u32, u32)>, (s, e): (u32, u32)| {
            if let Some(last) = out.last_mut() {
                if s <= last.1 {
                    if e > last.1 {
                        last.1 = e;
                    }
                    return;
                }
            }
            out.push((s, e));
        };
        while i < self.runs.len() && j < other.runs.len() {
            if self.runs[i].0 <= other.runs[j].0 {
                push(&mut out, self.runs[i]);
                i += 1;
            } else {
                push(&mut out, other.runs[j]);
                j += 1;
            }
        }
        while i < self.runs.len() {
            push(&mut out, self.runs[i]);
            i += 1;
        }
        while j < other.runs.len() {
            push(&mut out, other.runs[j]);
            j += 1;
        }
        Self { runs: out }
    }

    pub fn union_many(mut sets: Vec<Self>) -> Self {
        sets.retain(|s| !s.is_empty());
        if sets.is_empty() {
            return Self::empty();
        }
        while sets.len() > 1 {
            let mut next = Vec::with_capacity(sets.len().div_ceil(2));
            let mut iter = sets.into_iter();
            while let Some(a) = iter.next() {
                if let Some(b) = iter.next() {
                    next.push(a.union(&b));
                } else {
                    next.push(a);
                }
            }
            sets = next;
        }
        sets.pop().unwrap_or_default()
    }

    pub fn difference(&self, exclude: &Self) -> Self {
        if self.runs.is_empty() || exclude.runs.is_empty() {
            return self.clone();
        }
        let mut out = Vec::new();
        let mut j = 0;
        for &(mut s, e) in &self.runs {
            while j < exclude.runs.len() && exclude.runs[j].1 <= s {
                j += 1;
            }
            let mut k = j;
            while k < exclude.runs.len() && exclude.runs[k].0 < e {
                let (xs, xe) = exclude.runs[k];
                if xs > s {
                    out.push((s, xs));
                }
                s = xe.max(s);
                if s >= e {
                    break;
                }
                k += 1;
            }
            if s < e {
                out.push((s, e));
            }
        }
        Self { runs: out }
    }

    pub fn min_match(sets: &[Self], min_match: usize) -> Self {
        let mut events: Vec<(u32, i32)> = Vec::new();
        for set in sets {
            for &(s, e) in &set.runs {
                events.push((s, 1));
                events.push((e, -1));
            }
        }
        events.sort_unstable_by_key(|&(pos, _)| pos);
        let mut out: Vec<(u32, u32)> = Vec::new();
        let mut active: i32 = 0;
        let mut run_start: Option<u32> = None;
        let mut i = 0;
        while i < events.len() {
            let pos = events[i].0;
            while i < events.len() && events[i].0 == pos {
                active += events[i].1;
                i += 1;
            }
            if active as usize >= min_match {
                if run_start.is_none() {
                    run_start = Some(pos);
                }
            } else if let Some(s) = run_start.take() {
                if s < pos {
                    out.push((s, pos));
                }
            }
        }
        Self { runs: out }
    }

    pub fn take_first(&self, limit: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(limit);
        for &(s, e) in &self.runs {
            let need = limit - out.len();
            if need == 0 {
                break;
            }
            let take = ((e - s) as usize).min(need);
            out.extend(s..s + take as u32);
        }
        out
    }

    pub fn count_by_group<F: FnMut(&GroupRun, u64)>(&self, group_runs: &[GroupRun], mut f: F) {
        let (mut i, mut j) = (0, 0);
        while i < self.runs.len() && j < group_runs.len() {
            let (s1, e1) = self.runs[i];
            let g = &group_runs[j];
            let s = s1.max(g.start);
            let e = e1.min(g.end);
            if s < e {
                f(g, (e - s) as u64);
            }
            if e1 <= g.end {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PosRun {
    pub start: u32,
    pub end: u32,
    pub pos_mask: u64,
    pub overflow: Vec<u16>,
}

impl PosRun {
    #[inline]
    fn has_same_positions(&self, pos_mask: u64, overflow: &[u16]) -> bool {
        self.pos_mask == pos_mask && self.overflow.as_slice() == overflow
    }
}

pub fn phrase_step(prev: &[PosRun], next: &[PosRun]) -> Vec<PosRun> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < prev.len() && j < next.len() {
        let a = &prev[i];
        let b = &next[j];
        let s = a.start.max(b.start);
        let e = a.end.min(b.end);
        if s < e {
            let shifted_low = (a.pos_mask & !OVERFLOW_BIT) << 1;
            let matched_low = (shifted_low & !OVERFLOW_BIT) & (b.pos_mask & !OVERFLOW_BIT);
            let mut matched_overflow = Vec::new();
            let carry_63 = (a.pos_mask & (1u64 << 62)) != 0;
            if (b.pos_mask & OVERFLOW_BIT) != 0 && (carry_63 || !a.overflow.is_empty()) {
                if carry_63 && b.overflow.binary_search(&63).is_ok() {
                    matched_overflow.push(63);
                }
                for &p in &a.overflow {
                    if let Some(p1) = p.checked_add(1) {
                        if b.overflow.binary_search(&p1).is_ok() {
                            matched_overflow.push(p1);
                        }
                    }
                }
            }
            let pos_mask =
                matched_low | if matched_overflow.is_empty() { 0 } else { OVERFLOW_BIT };
            if pos_mask != 0 {
                if let Some(last) = out.last_mut() {
                    let last: &mut PosRun = last;
                    if last.end == s && last.has_same_positions(pos_mask, &matched_overflow) {
                        last.end = e;
                    } else {
                        out.push(PosRun {
                            start: s,
                            end: e,
                            pos_mask,
                            overflow: matched_overflow,
                        });
                    }
                } else {
                    out.push(PosRun {
                        start: s,
                        end: e,
                        pos_mask,
                        overflow: matched_overflow,
                    });
                }
            }
        }
        if a.end <= b.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

pub fn find_term_in_block<'a>(entries: &'a [TermEntry], term: &str) -> Option<&'a TermEntry> {
    entries
        .binary_search_by(|e| e.term.as_str().cmp(term))
        .ok()
        .map(|i| &entries[i])
}

pub fn find_prefix_in_block<'a>(entries: &'a [TermEntry], prefix: &str) -> &'a [TermEntry] {
    let start = entries.partition_point(|e| e.term.as_str() < prefix);
    let mut end = start;
    while end < entries.len() && entries[end].term.starts_with(prefix) {
        end += 1;
    }
    &entries[start..end]
}

// ============================================================================
// `vortex.indexed` IndexVTable implementations for the 6 Vortex-native FTS tables
// ============================================================================

/// Options blob for `vortex.idx.fts.groups`: stores exact whole-file `(row_count, min_ts, max_ts)`
/// in 24 bytes directly inside `IndexSpec::options` in the main Vortex footer.
#[derive(Clone, Copy, Debug, Default)]
pub struct FtsFileStatsOptions {
    pub row_count: u64,
    pub min_ts: i64,
    pub max_ts: i64,
}

impl FtsFileStatsOptions {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(&self.row_count.to_le_bytes());
        out.extend_from_slice(&self.min_ts.to_le_bytes());
        out.extend_from_slice(&self.max_ts.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> VortexResult<Self> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        if bytes.len() != 24 {
            vortex_bail!("expected 24-byte FtsFileStatsOptions, got {}", bytes.len());
        }
        Ok(Self {
            row_count: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            min_ts: i64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            max_ts: i64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }
}

/// Generic pre-built `IndexBuilder` that emits Vortex `ArrayRef` chunks prepared in parallel.
pub struct PrebuiltIndexBuilder<O> {
    chunks: Arc<Mutex<Option<Vec<ArrayRef>>>>,
    options: O,
}

impl<O: Send + 'static> IndexBuilder for PrebuiltIndexBuilder<O> {
    type Options = O;
    type Chunk = ArrayRef;

    fn push(
        &mut self,
        _chunk: &ArrayRef,
        _row_offset: u64,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        Ok(())
    }

    fn finish(self) -> VortexResult<Option<BuiltIndex<Self>>> {
        let chunks = self.chunks.lock().unwrap().take().unwrap_or_default();
        if chunks.is_empty() {
            return Ok(None);
        }
        Ok(Some((chunks, self.options)))
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

/// Reusable `IndexVTable` for any Vortex-native FTS auxiliary table child of `vortex.indexed`.
pub struct FtsTableIndex {
    id_str: &'static str,
    dtype: DType,
    prebuilt: Arc<Mutex<Option<Vec<ArrayRef>>>>,
    stats_options: Option<FtsFileStatsOptions>,
}

impl fmt::Debug for FtsTableIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FtsTableIndex")
            .field("id", &self.id_str)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl FtsTableIndex {
    pub fn reader(id_str: &'static str, dtype: DType) -> IndexVTableRef {
        IndexVTableRef::new(Self {
            id_str,
            dtype,
            prebuilt: Arc::new(Mutex::new(None)),
            stats_options: None,
        })
    }

    pub fn writer(
        id_str: &'static str,
        dtype: DType,
        chunks: Vec<ArrayRef>,
        stats_options: Option<FtsFileStatsOptions>,
    ) -> IndexVTableRef {
        IndexVTableRef::new(Self {
            id_str,
            dtype,
            prebuilt: Arc::new(Mutex::new(Some(chunks))),
            stats_options,
        })
    }
}

impl IndexVTable for FtsTableIndex {
    type Options = FtsFileStatsOptions;
    type Builder = PrebuiltIndexBuilder<FtsFileStatsOptions>;
    type Query = ();
    type Chunk = ArrayRef;

    fn id(&self) -> IndexId {
        match self.id_str {
            IDX_POSTINGS_ID => {
                static ID: CachedId = CachedId::new(IDX_POSTINGS_ID);
                *ID
            }
            IDX_TERMS_ID => {
                static ID: CachedId = CachedId::new(IDX_TERMS_ID);
                *ID
            }
            IDX_TRIGRAMS_ID => {
                static ID: CachedId = CachedId::new(IDX_TRIGRAMS_ID);
                *ID
            }
            IDX_GROUPS_ID => {
                static ID: CachedId = CachedId::new(IDX_GROUPS_ID);
                *ID
            }
            IDX_TERM_BLOCKS_ID => {
                static ID: CachedId = CachedId::new(IDX_TERM_BLOCKS_ID);
                *ID
            }
            IDX_TRIGRAM_DIR_ID => {
                static ID: CachedId = CachedId::new(IDX_TRIGRAM_DIR_ID);
                *ID
            }
            other => panic!("unknown FTS index id: {other}"),
        }
    }

    fn serialize_options(&self, options: &Self::Options) -> Vec<u8> {
        if self.id_str == IDX_GROUPS_ID {
            options.to_bytes()
        } else {
            Vec::new()
        }
    }

    fn deserialize_options(&self, options: &[u8]) -> VortexResult<Self::Options> {
        FtsFileStatsOptions::from_bytes(options)
    }

    fn index_dtype(&self, _dtype: &DType, _options: &Self::Options) -> Option<DType> {
        Some(self.dtype.clone())
    }

    fn builder(
        &self,
        _dtype: &DType,
        options: &Self::Options,
        _data_block_len: Option<u64>,
        _session: &VortexSession,
    ) -> VortexResult<Self::Builder> {
        Ok(PrebuiltIndexBuilder {
            chunks: Arc::clone(&self.prebuilt),
            options: self.stats_options.unwrap_or(*options),
        })
    }

    fn plan(
        &self,
        _expr: &BoundExpression,
        _dtype: &DType,
        _index_dtype: &DType,
        _options: &Self::Options,
    ) -> VortexResult<Option<IndexQueryPlan<Self::Query>>> {
        // Probed explicitly by `QueryEngine` using `IndexedLayout::indexes()` and Vortex `ScanBuilder`.
        Ok(None)
    }

    fn encode(
        &self,
        chunk: &Self::Chunk,
        _options: &Self::Options,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        Ok(chunk.clone())
    }

    fn decode(
        &self,
        chunk: ArrayRef,
        _options: &Self::Options,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self::Chunk> {
        Ok(chunk)
    }

    fn resolve(
        &self,
        _query: &Self::Query,
        _chunks: &[Arc<Self::Chunk>],
        data_row_count: u64,
        _options: &Self::Options,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<RowLocator> {
        Ok(RowLocator::Rows(roaring::RoaringBitmap::from_iter(
            0..data_row_count as u32,
        )))
    }
}

pub fn postings_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["start", "len", "pos_mask", "overflow_pos"].into(),
            vec![
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U64, Nullability::NonNullable),
                DType::List(
                    Arc::new(DType::Primitive(PType::U16, Nullability::NonNullable)),
                    Nullability::Nullable,
                ),
            ],
        ),
        Nullability::NonNullable,
    )
}

pub fn terms_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["term", "doc_freq", "posting_row_start", "posting_row_len"].into(),
            vec![
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U64, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

pub fn trigrams_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["block_id"].into(),
            vec![DType::Primitive(PType::U32, Nullability::NonNullable)],
        ),
        Nullability::NonNullable,
    )
}

pub fn groups_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["start", "end", "service", "severity", "severity_num", "scope"].into(),
            vec![
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::U8, Nullability::NonNullable),
                DType::Utf8(Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

pub fn term_blocks_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["first_term", "term_row_start", "term_row_len"].into(),
            vec![
                DType::Utf8(Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

pub fn trigram_dir_dtype() -> DType {
    DType::Struct(
        StructFields::new(
            ["trigram", "row_start", "row_len"].into(),
            vec![
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
                DType::Primitive(PType::U32, Nullability::NonNullable),
            ],
        ),
        Nullability::NonNullable,
    )
}

/// Register all 6 FTS index kinds on a `VortexSession` so `vortex.indexed` resolves them on open.
pub fn register_fts_indexes(session: &VortexSession) {
    let idx = session.indexes();
    idx.register(FtsTableIndex::reader(IDX_POSTINGS_ID, postings_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TERMS_ID, terms_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TRIGRAMS_ID, trigrams_dtype()));
    idx.register(FtsTableIndex::reader(IDX_GROUPS_ID, groups_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TERM_BLOCKS_ID, term_blocks_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TRIGRAM_DIR_ID, trigram_dir_dtype()));
}

/// Built `vortex.indexed` `IndexConfig`s in exact physical layout order:
/// `[postings, terms, trigrams, groups, term_blocks, trigram_dir]`
/// so `groups`, `term_blocks`, and `trigram_dir` sit contiguously right before the Vortex Footer!
pub struct BuiltIndexedFts {
    pub configs: Vec<IndexConfig>,
    pub num_terms: usize,
    pub num_term_blocks: usize,
    pub num_posting_runs: usize,
}

#[derive(Default)]
struct TokenPostingAcc {
    doc_freq: u32,
    runs: Vec<PosRun>,
}

impl TokenPostingAcc {
    #[inline]
    fn push_run(&mut self, start: u32, end: u32, pos_mask: u64, overflow: Vec<u16>) {
        self.doc_freq += end - start;
        if let Some(last) = self.runs.last_mut() {
            if last.end == start && last.has_same_positions(pos_mask, &overflow) {
                last.end = end;
                return;
            }
        }
        self.runs.push(PosRun {
            start,
            end,
            pos_mask,
            overflow,
        });
    }

    fn extend(&mut self, other: Self) {
        self.doc_freq += other.doc_freq;
        for r in other.runs {
            if let Some(last) = self.runs.last_mut() {
                if last.end == r.start && last.has_same_positions(r.pos_mask, &r.overflow) {
                    last.end = r.end;
                    continue;
                }
            }
            self.runs.push(r);
        }
    }
}

/// Build all 6 `vortex.indexed` FTS tables as pure Vortex `ArrayRef` chunks!
#[allow(clippy::too_many_arguments)]
pub fn build_indexed_fts_configs(
    session: &VortexSession,
    services_dict: Vec<String>,
    svc_ids: &[u16],
    severities_dict: Vec<String>,
    sev_ids: &[u16],
    severity_nums: &[u8],
    scopes_dict: Vec<String>,
    scope_ids: &[u16],
    bodies: &[&str],
    timestamps: &[i64],
    order: &[u32],
) -> Result<BuiltIndexedFts> {
    let n = order.len();
    let mut min_ts = i64::MAX;
    let mut max_ts = i64::MIN;
    for &idx in order {
        let ts = timestamps[idx as usize];
        if ts < min_ts {
            min_ts = ts;
        }
        if ts > max_ts {
            max_ts = ts;
        }
    }

    // 1. Build GroupRuns in one linear pass over sorted order.
    let mut group_runs = Vec::<GroupRun>::new();
    for (sorted_row, &orig_idx) in order.iter().enumerate() {
        let i = orig_idx as usize;
        let svc_id = svc_ids[i];
        let sev_id = sev_ids[i];
        let sev_num = severity_nums[i];
        let scope_id = scope_ids[i];
        let row = sorted_row as u32;
        if let Some(last) = group_runs.last_mut() {
            if last.service_id == svc_id
                && last.severity_id == sev_id
                && last.severity_num == sev_num
                && last.scope_id == scope_id
            {
                last.end = row + 1;
                continue;
            }
        }
        group_runs.push(GroupRun {
            start: row,
            end: row + 1,
            service_id: svc_id,
            severity_id: sev_id,
            severity_num: sev_num,
            scope_id,
        });
    }

    // 2. Parallel tokenization & run-building across contiguous sorted row stripes.
    let num_stripes = (rayon::current_num_threads() * 4).max(1);
    let stripe_len = n.div_ceil(num_stripes).max(1);
    let stripes: Vec<Range<usize>> = (0..n)
        .step_by(stripe_len)
        .map(|s| s..(s + stripe_len).min(n))
        .collect();

    let partial_maps: Vec<FxHashMap<String, TokenPostingAcc>> = stripes
        .into_par_iter()
        .map(|range| {
            let mut map: FxHashMap<String, TokenPostingAcc> = FxHashMap::default();
            let mut per_doc: FxHashMap<String, (u64, Vec<u16>)> = FxHashMap::default();
            let mut i = range.start;
            while i < range.end {
                let body = bodies[order[i] as usize];
                let run_start = i;
                i += 1;
                while i < range.end && bodies[order[i] as usize] == body {
                    i += 1;
                }
                let run_end = i;
                per_doc.clear();
                tokenize_with_positions(body, |tok, pos| {
                    let entry = if let Some(e) = per_doc.get_mut(tok) {
                        e
                    } else {
                        per_doc.entry(tok.to_owned()).or_insert((0u64, Vec::new()))
                    };
                    if pos < 63 {
                        entry.0 |= 1u64 << pos;
                    } else {
                        entry.0 |= OVERFLOW_BIT;
                        if entry.1.last().copied() != Some(pos) {
                            entry.1.push(pos);
                        }
                    }
                });
                for (tok, (pos_mask, overflow)) in per_doc.drain() {
                    if let Some(acc) = map.get_mut(tok.as_str()) {
                        acc.push_run(run_start as u32, run_end as u32, pos_mask, overflow);
                    } else {
                        let mut acc = TokenPostingAcc::default();
                        acc.push_run(run_start as u32, run_end as u32, pos_mask, overflow);
                        map.insert(tok, acc);
                    }
                }
            }
            map
        })
        .collect();

    // 3. Merge stripe maps in stripe order.
    let mut merged: FxHashMap<String, TokenPostingAcc> = FxHashMap::default();
    for pmap in partial_maps {
        for (tok, acc) in pmap {
            if let Some(existing) = merged.get_mut(tok.as_str()) {
                existing.extend(acc);
            } else {
                merged.insert(tok, acc);
            }
        }
    }

    // 4. Sort terms lexicographically so prefix queries read contiguous posting rows.
    let mut sorted_terms: Vec<(String, TokenPostingAcc)> = merged.into_iter().collect();
    sorted_terms.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let num_terms = sorted_terms.len();
    let num_posting_runs: usize = sorted_terms.iter().map(|(_, a)| a.runs.len()).sum();

    // 5. Build `fts.postings` Vortex ArrayRef chunks (`start: u32, len: u32, pos_mask: u64, overflow_pos: List<u16>?`).
    let ov_item_field = Arc::new(Field::new("item", DataType::UInt16, false));
    let postings_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("start", DataType::UInt32, false),
        Field::new("len", DataType::UInt32, false),
        Field::new("pos_mask", DataType::UInt64, false),
        Field::new("overflow_pos", DataType::List(Arc::clone(&ov_item_field)), true),
    ]));

    let mut term_names: Vec<String> = Vec::with_capacity(num_terms);
    let mut term_doc_freqs: Vec<u32> = Vec::with_capacity(num_terms);
    let mut term_post_starts: Vec<u64> = Vec::with_capacity(num_terms);
    let mut term_post_lens: Vec<u32> = Vec::with_capacity(num_terms);

    let mut posting_chunks: Vec<ArrayRef> = Vec::new();
    const POST_CHUNK: usize = 65_536;
    let mut p_starts: Vec<u32> = Vec::with_capacity(POST_CHUNK);
    let mut p_lens: Vec<u32> = Vec::with_capacity(POST_CHUNK);
    let mut p_masks: Vec<u64> = Vec::with_capacity(POST_CHUNK);
    let mut p_ov = ListBuilder::new(UInt16Builder::new()).with_field(Arc::clone(&ov_item_field));

    let mut cur_post_row: u64 = 0;
    for (tok, acc) in sorted_terms {
        term_names.push(tok);
        term_doc_freqs.push(acc.doc_freq);
        term_post_starts.push(cur_post_row);
        term_post_lens.push(acc.runs.len() as u32);

        for r in acc.runs {
            p_starts.push(r.start);
            p_lens.push(r.end - r.start);
            p_masks.push(r.pos_mask);
            if r.overflow.is_empty() {
                p_ov.append(false);
            } else {
                for p in r.overflow {
                    p_ov.values().append_value(p);
                }
                p_ov.append(true);
            }
            cur_post_row += 1;
            if p_starts.len() == POST_CHUNK {
                let batch = RecordBatch::try_new(
                    Arc::clone(&postings_schema),
                    vec![
                        Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(std::mem::take(
                            &mut p_starts,
                        ))),
                        Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(std::mem::take(
                            &mut p_lens,
                        ))),
                        Arc::new(ArrowPrimitiveArray::<UInt64Type>::from(std::mem::take(
                            &mut p_masks,
                        ))),
                        Arc::new(p_ov.finish()),
                    ],
                )?;
                posting_chunks.push(session.arrow().from_arrow_record_batch(batch, &postings_schema)?);
                p_starts = Vec::with_capacity(POST_CHUNK);
                p_lens = Vec::with_capacity(POST_CHUNK);
                p_masks = Vec::with_capacity(POST_CHUNK);
                p_ov = ListBuilder::new(UInt16Builder::new()).with_field(Arc::clone(&ov_item_field));
            }
        }
    }
    if !p_starts.is_empty() {
        let batch = RecordBatch::try_new(
            Arc::clone(&postings_schema),
            vec![
                Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(p_starts)),
                Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(p_lens)),
                Arc::new(ArrowPrimitiveArray::<UInt64Type>::from(p_masks)),
                Arc::new(p_ov.finish()),
            ],
        )?;
        posting_chunks.push(session.arrow().from_arrow_record_batch(batch, &postings_schema)?);
    }

    // 6. Build `fts.terms` and `fts.term_blocks` + trigram map.
    let terms_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("term", DataType::Utf8, false),
        Field::new("doc_freq", DataType::UInt32, false),
        Field::new("posting_row_start", DataType::UInt64, false),
        Field::new("posting_row_len", DataType::UInt32, false),
    ]));
    let mut tb_first_terms = StringBuilder::new();
    let mut tb_row_starts: Vec<u32> = Vec::new();
    let mut tb_row_lens: Vec<u32> = Vec::new();
    let mut trigram_map: FxHashMap<u32, Vec<u32>> = FxHashMap::default();

    let num_term_blocks = num_terms.div_ceil(TERM_BLOCK_SIZE);
    for block_id in 0..num_term_blocks {
        let s = block_id * TERM_BLOCK_SIZE;
        let e = ((block_id + 1) * TERM_BLOCK_SIZE).min(num_terms);
        tb_first_terms.append_value(&term_names[s]);
        tb_row_starts.push(s as u32);
        tb_row_lens.push((e - s) as u32);

        let bid_u32 = block_id as u32;
        for term in &term_names[s..e] {
            let b = term.as_bytes();
            if b.len() >= 3 {
                for w in b.windows(3) {
                    let tri = pack_trigram([w[0], w[1], w[2]]);
                    let list = trigram_map.entry(tri).or_default();
                    if list.last().copied() != Some(bid_u32) {
                        list.push(bid_u32);
                    }
                }
            }
        }
    }

    let mut term_sb = StringBuilder::with_capacity(num_terms, num_terms * 12);
    for t in &term_names {
        term_sb.append_value(t);
    }
    let terms_batch = RecordBatch::try_new(
        Arc::clone(&terms_schema),
        vec![
            Arc::new(term_sb.finish()),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(term_doc_freqs)),
            Arc::new(ArrowPrimitiveArray::<UInt64Type>::from(term_post_starts)),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(term_post_lens)),
        ],
    )?;
    drop(term_names);
    let terms_chunks = vec![session.arrow().from_arrow_record_batch(terms_batch, &terms_schema)?];

    // 7. Build `fts.trigrams` and `fts.trigram_dir`.
    let mut sorted_trigrams: Vec<(u32, Vec<u32>)> = trigram_map.into_iter().collect();
    sorted_trigrams.sort_unstable_by_key(|(tri, _)| *tri);

    let mut tri_keys: Vec<u32> = Vec::with_capacity(sorted_trigrams.len());
    let mut tri_starts: Vec<u32> = Vec::with_capacity(sorted_trigrams.len());
    let mut tri_lens: Vec<u32> = Vec::with_capacity(sorted_trigrams.len());
    let total_tri_rows: usize = sorted_trigrams.iter().map(|(_, v)| v.len()).sum();
    let mut tri_block_ids: Vec<u32> = Vec::with_capacity(total_tri_rows);

    for (tri, bids) in sorted_trigrams {
        tri_keys.push(tri);
        tri_starts.push(tri_block_ids.len() as u32);
        tri_lens.push(bids.len() as u32);
        tri_block_ids.extend_from_slice(&bids);
    }

    let trigrams_schema: SchemaRef = Arc::new(Schema::new(vec![Field::new(
        "block_id",
        DataType::UInt32,
        false,
    )]));
    let trigrams_batch = RecordBatch::try_new(
        Arc::clone(&trigrams_schema),
        vec![Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tri_block_ids))],
    )?;
    let trigrams_chunks =
        vec![session.arrow().from_arrow_record_batch(trigrams_batch, &trigrams_schema)?];

    // 8. Build `fts.groups`.
    let gr_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("start", DataType::UInt32, false),
        Field::new("end", DataType::UInt32, false),
        Field::new("service", DataType::Utf8, false),
        Field::new("severity", DataType::Utf8, false),
        Field::new("severity_num", DataType::UInt8, false),
        Field::new("scope", DataType::Utf8, false),
    ]));
    let mut gr_start = Vec::with_capacity(group_runs.len());
    let mut gr_end = Vec::with_capacity(group_runs.len());
    let mut gr_svc = StringBuilder::new();
    let mut gr_sev = StringBuilder::new();
    let mut gr_sevn = Vec::with_capacity(group_runs.len());
    let mut gr_scope = StringBuilder::new();
    for g in &group_runs {
        gr_start.push(g.start);
        gr_end.push(g.end);
        gr_svc.append_value(&services_dict[g.service_id as usize]);
        gr_sev.append_value(&severities_dict[g.severity_id as usize]);
        gr_sevn.push(g.severity_num);
        gr_scope.append_value(&scopes_dict[g.scope_id as usize]);
    }
    let gr_batch = RecordBatch::try_new(
        Arc::clone(&gr_schema),
        vec![
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(gr_start)),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(gr_end)),
            Arc::new(gr_svc.finish()),
            Arc::new(gr_sev.finish()),
            Arc::new(ArrowPrimitiveArray::<UInt8Type>::from(gr_sevn)),
            Arc::new(gr_scope.finish()),
        ],
    )?;
    let groups_chunks = vec![session.arrow().from_arrow_record_batch(gr_batch, &gr_schema)?];

    // 9. Build `fts.term_blocks`.
    let tb_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("first_term", DataType::Utf8, false),
        Field::new("term_row_start", DataType::UInt32, false),
        Field::new("term_row_len", DataType::UInt32, false),
    ]));
    let tb_batch = RecordBatch::try_new(
        Arc::clone(&tb_schema),
        vec![
            Arc::new(tb_first_terms.finish()),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tb_row_starts)),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tb_row_lens)),
        ],
    )?;
    let term_blocks_chunks = vec![session.arrow().from_arrow_record_batch(tb_batch, &tb_schema)?];

    // 10. Build `fts.trigram_dir`.
    let td_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("trigram", DataType::UInt32, false),
        Field::new("row_start", DataType::UInt32, false),
        Field::new("row_len", DataType::UInt32, false),
    ]));
    let td_batch = RecordBatch::try_new(
        Arc::clone(&td_schema),
        vec![
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tri_keys)),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tri_starts)),
            Arc::new(ArrowPrimitiveArray::<UInt32Type>::from(tri_lens)),
        ],
    )?;
    let trigram_dir_chunks = vec![session.arrow().from_arrow_record_batch(td_batch, &td_schema)?];

    let file_stats_opts = FtsFileStatsOptions {
        row_count: n as u64,
        min_ts,
        max_ts,
    };

    // Exact child order: `[postings, terms, trigrams, groups, term_blocks, trigram_dir]`.
    // Putting the 3 tiny directory tables LAST places all their segments contiguously
    // right before the Vortex Footer so 1 cold tail range GET fetches Footer + all 3 directories!
    let configs = vec![
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_POSTINGS_ID,
            postings_dtype(),
            posting_chunks,
            None,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TERMS_ID,
            terms_dtype(),
            terms_chunks,
            None,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TRIGRAMS_ID,
            trigrams_dtype(),
            trigrams_chunks,
            None,
        )),
        IndexConfig::new(
            FtsTableIndex::writer(
                IDX_GROUPS_ID,
                groups_dtype(),
                groups_chunks,
                Some(file_stats_opts),
            ),
            file_stats_opts.to_bytes(),
        ),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TERM_BLOCKS_ID,
            term_blocks_dtype(),
            term_blocks_chunks,
            None,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TRIGRAM_DIR_ID,
            trigram_dir_dtype(),
            trigram_dir_chunks,
            None,
        )),
    ];

    Ok(BuiltIndexedFts {
        configs,
        num_terms,
        num_term_blocks,
        num_posting_runs,
    })
}

async fn scan_layout_to_struct(
    session: &VortexSession,
    layout: &LayoutRef,
    seg_source: Arc<dyn SegmentSource>,
    name: &str,
) -> Result<ArrowStructArray> {
    let reader = layout.new_reader(
        Arc::from(name),
        seg_source,
        session,
        &LayoutReaderContext::default(),
    )?;
    let arr = ScanBuilder::new(session.clone(), reader)
        .into_array_stream()?
        .read_all()
        .await?;
    let mut ctx = session.create_execution_ctx();
    let arrow = arr.execute_arrow(None, &mut ctx)?;
    let st = arrow
        .as_any()
        .downcast_ref::<ArrowStructArray>()
        .ok_or_else(|| anyhow!("vortex.indexed child {name} did not decode to StructArray"))?;
    Ok(st.clone())
}

fn col_str<'a>(arr: &'a dyn Array, idx: usize) -> Result<&'a str> {
    if let Some(a) = arr.as_string_opt::<i32>() {
        return Ok(a.value(idx));
    }
    if let Some(a) = arr.as_string_view_opt() {
        return Ok(a.value(idx));
    }
    if let Some(a) = arr.as_string_opt::<i64>() {
        return Ok(a.value(idx));
    }
    bail!("expected string array, got {:?}", arr.data_type())
}

/// Decode `FtsDirectory` from the 3 `vortex.indexed` directory children (`fts.groups`,
/// `fts.term_blocks`, `fts.trigram_dir`) using Vortex's own `ScanBuilder` over the tail buffer!
pub async fn decode_fts_directory_from_layouts(
    session: &VortexSession,
    groups_layout: &LayoutRef,
    term_blocks_layout: &LayoutRef,
    trigram_dir_layout: &LayoutRef,
    stats_opts: FtsFileStatsOptions,
    tail_source: Arc<dyn SegmentSource>,
) -> Result<FtsDirectory> {
    let (gr_st, tb_st, td_st) = tokio::try_join!(
        scan_layout_to_struct(
            session,
            groups_layout,
            Arc::clone(&tail_source),
            IDX_GROUPS_ID,
        ),
        scan_layout_to_struct(
            session,
            term_blocks_layout,
            Arc::clone(&tail_source),
            IDX_TERM_BLOCKS_ID,
        ),
        scan_layout_to_struct(
            session,
            trigram_dir_layout,
            tail_source,
            IDX_TRIGRAM_DIR_ID,
        ),
    )?;
    let gr_starts = gr_st.column(0).as_primitive::<UInt32Type>().values();
    let gr_ends = gr_st.column(1).as_primitive::<UInt32Type>().values();
    let gr_svcs = gr_st.column(2).as_ref();
    let gr_sevs = gr_st.column(3).as_ref();
    let gr_sevns = gr_st.column(4).as_primitive::<UInt8Type>().values();
    let gr_scopes = gr_st.column(5).as_ref();

    let mut svc_map: FxHashMap<String, u16> = FxHashMap::default();
    let mut sev_map: FxHashMap<String, u16> = FxHashMap::default();
    let mut scope_map: FxHashMap<String, u16> = FxHashMap::default();
    let mut services = Vec::new();
    let mut severities = Vec::new();
    let mut scopes = Vec::new();
    let mut group_runs = Vec::with_capacity(gr_st.len());

    for i in 0..gr_st.len() {
        let svc = col_str(gr_svcs, i)?;
        let svc_id = if let Some(&id) = svc_map.get(svc) {
            id
        } else {
            let id = services.len() as u16;
            services.push(svc.to_owned());
            svc_map.insert(svc.to_owned(), id);
            id
        };
        let sev = col_str(gr_sevs, i)?;
        let sev_id = if let Some(&id) = sev_map.get(sev) {
            id
        } else {
            let id = severities.len() as u16;
            severities.push(sev.to_owned());
            sev_map.insert(sev.to_owned(), id);
            id
        };
        let scope = col_str(gr_scopes, i)?;
        let scope_id = if let Some(&id) = scope_map.get(scope) {
            id
        } else {
            let id = scopes.len() as u16;
            scopes.push(scope.to_owned());
            scope_map.insert(scope.to_owned(), id);
            id
        };
        group_runs.push(GroupRun {
            start: gr_starts[i],
            end: gr_ends[i],
            service_id: svc_id,
            severity_id: sev_id,
            severity_num: gr_sevns[i],
            scope_id,
        });
    }

    let tb_first = tb_st.column(0).as_ref();
    let tb_starts = tb_st.column(1).as_primitive::<UInt32Type>().values();
    let tb_lens = tb_st.column(2).as_primitive::<UInt32Type>().values();
    let mut term_blocks = Vec::with_capacity(tb_st.len());
    for i in 0..tb_st.len() {
        term_blocks.push(TermBlockEntry {
            first_term: col_str(tb_first, i)?.to_owned(),
            term_row_start: tb_starts[i],
            term_row_len: tb_lens[i],
        });
    }

    let td_tris = td_st.column(0).as_primitive::<UInt32Type>().values();
    let td_starts = td_st.column(1).as_primitive::<UInt32Type>().values();
    let td_lens = td_st.column(2).as_primitive::<UInt32Type>().values();
    let mut trigrams = Vec::with_capacity(td_st.len());
    for i in 0..td_st.len() {
        trigrams.push(TrigramEntry {
            trigram: td_tris[i],
            row_start: td_starts[i],
            row_len: td_lens[i],
        });
    }

    Ok(FtsDirectory {
        row_count: stats_opts.row_count as u32,
        min_ts: stats_opts.min_ts,
        max_ts: stats_opts.max_ts,
        services,
        severities,
        scopes,
        group_runs,
        term_blocks,
        trigrams,
    })
}

/// Helper to extract `Vec<u16>` overflow positions for row `i` from a decoded Arrow `ListArray` or `ListViewArray`.
pub fn extract_overflow_list(arr: &dyn Array, i: usize) -> Result<Vec<u16>> {
    if arr.is_null(i) {
        return Ok(Vec::new());
    }
    if let Some(la) = arr.as_list_opt::<i32>() {
        let sub = la.value(i);
        let prim = sub.as_primitive::<UInt16Type>();
        return Ok(prim.values().to_vec());
    }
    if let Some(la) = arr.as_list_opt::<i64>() {
        let sub = la.value(i);
        let prim = sub.as_primitive::<UInt16Type>();
        return Ok(prim.values().to_vec());
    }
    if let Some(lva) = arr.as_list_view_opt::<i32>() {
        let sub = lva.value(i);
        let prim = sub.as_primitive::<UInt16Type>();
        return Ok(prim.values().to_vec());
    }
    if let Some(lva) = arr.as_list_view_opt::<i64>() {
        let sub = lva.value(i);
        let prim = sub.as_primitive::<UInt16Type>();
        return Ok(prim.values().to_vec());
    }
    bail!("unexpected overflow_pos array type: {:?}", arr.data_type())
}
