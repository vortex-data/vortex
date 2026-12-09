// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Column-scoped full-text search index for `vortex.indexed` over any `DType::Utf8` column.
//!
//! Zero schema assumptions: the index attaches solely to a single `Utf8` column (via
//! `WriteStrategyBuilder::with_field_writer(..., IndexedStrategy::new(...))`) and stores all 5
//! internal structures as native Vortex `StructArray` children inside `vortex.indexed`:
//!
//! - `vortex.idx.fts.postings`: `StructArray { start: u32, len: u32, pos_mask: u64, overflow_pos: List<u16> }`
//! - `vortex.idx.fts.terms`: `StructArray { term: Utf8, doc_freq: u32, posting_row_start: u64, posting_row_len: u32 }`
//! - `vortex.idx.fts.trigrams`: `StructArray { block_id: u32 }`
//! - `vortex.idx.fts.term_blocks`: `StructArray { first_term: Utf8, term_row_start: u32, term_row_len: u32 }`
//! - `vortex.idx.fts.trigram_dir`: `StructArray { trigram: u32, row_start: u32, row_len: u32 }`
//!
//! At read time, [`FtsTableIndex::plan_custom`] claims ANY boolean expression tree over `$`
//! composed of [`FtsMatch`], `AND`, `OR`, and `NOT` as `IndexExactness::Exact` and answers it
//! directly through `vortex.indexed`'s `IndexedReader` using Vortex `LayoutReader` range scans
//! and column projection pushdown (`["start", "len"]` for non-phrase queries, `["term", "doc_freq"]`
//! for single-term exact counts).

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use arrow_array::builder::{ListBuilder, StringBuilder, UInt16Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, PrimitiveArray as ArrowPrimitiveArray, RecordBatch, StructArray as ArrowStructArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::FutureExt;
use futures::future::{BoxFuture, try_join_all};
use rayon::prelude::*;
use regex::Regex;
use rustc_hash::FxHashMap;
use tokio::sync::OnceCell;
use vortex::array::{ArrayRef, ExecutionCtx, MaskFuture, VortexSessionExecute};
use vortex::arrow::{ArrowSessionExt, ExecuteArrowExt};
use vortex::dtype::{DType, Nullability, PType, StructFields};
use vortex::error::{VortexResult, vortex_err};
use vortex::expr::{BoundExpression, root, select};
use vortex::layout::LayoutReaderRef;
use vortex::layout::layouts::indexed::{
    BuiltIndex, CustomIndexPlan, CustomProber, IndexBuilder, IndexConfig, IndexExactness, IndexId,
    IndexProbeContext, IndexQueryPlan, IndexSessionExt, IndexVTable, IndexVTableRef, RowLocator,
};
use vortex::scalar_fn::builtin::boolean::Boolean;
use vortex::scalar_fn::builtin::not::Not;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::session::VortexSession;
use vortex::session::registry::CachedId;

use crate::fts_expr::{FtsLeafPred, FtsMatch};

pub const TERM_BLOCK_SIZE: usize = 1024;
pub const OVERFLOW_BIT: u64 = 1u64 << 63;

// Stable `vortex.indexed` index kind IDs for our 5 Vortex-native FTS auxiliary children.
pub const IDX_POSTINGS_ID: &str = "vortex.idx.fts.postings";
pub const IDX_TERMS_ID: &str = "vortex.idx.fts.terms";
pub const IDX_TRIGRAMS_ID: &str = "vortex.idx.fts.trigrams";
pub const IDX_TERM_BLOCKS_ID: &str = "vortex.idx.fts.term_blocks";
pub const IDX_TRIGRAM_DIR_ID: &str = "vortex.idx.fts.trigram_dir";

fn cached_id(id_str: &'static str) -> IndexId {
    match id_str {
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

#[derive(Clone, Debug)]
pub struct TermBlockEntry {
    pub first_term: String,
    pub term_row_start: u32,
    pub term_row_len: u32,
}

#[derive(Clone, Debug)]
pub struct TrigramEntry {
    pub trigram: u32,
    pub row_start: u32,
    pub row_len: u32,
}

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

    pub fn complement(&self, row_count: u32) -> Self {
        Self::full(row_count).difference(self)
    }
}

/// Position-aware contiguous doc run `[start, end)`.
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

/// Advance positional runs from token `k` to token `k+1` (exact contiguous phrase adjacency).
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

fn find_term_block(blocks: &[TermBlockEntry], term: &str) -> Option<usize> {
    if blocks.is_empty() {
        return None;
    }
    let idx = blocks.partition_point(|b| b.first_term.as_str() <= term);
    if idx == 0 { None } else { Some(idx - 1) }
}

fn find_prefix_blocks(blocks: &[TermBlockEntry], prefix: &str) -> Range<usize> {
    if blocks.is_empty() {
        return 0..0;
    }
    let first_gt = blocks.partition_point(|b| b.first_term.as_str() <= prefix);
    let start = first_gt.saturating_sub(1);
    let mut upper = prefix.as_bytes().to_vec();
    let mut end = blocks.len();
    while let Some(last) = upper.pop() {
        if last < 0xFF {
            upper.push(last + 1);
            if let Ok(upper_str) = std::str::from_utf8(&upper) {
                end = blocks.partition_point(|b| b.first_term.as_str() < upper_str);
            }
            break;
        }
    }
    start..end.max(start)
}

fn find_trigram(trigrams: &[TrigramEntry], tri: u32) -> Option<&TrigramEntry> {
    trigrams
        .binary_search_by_key(&tri, |e| e.trigram)
        .ok()
        .map(|i| &trigrams[i])
}

fn extract_overflow_list(col: &arrow_array::ArrayRef, row: usize) -> Vec<u16> {
    if col.is_null(row) {
        return Vec::new();
    }
    if let Some(la) = col.as_list_opt::<i32>() {
        let v = la.value(row);
        let p = v.as_primitive::<UInt16Type>();
        return p.values().to_vec();
    }
    if let Some(la) = col.as_list_opt::<i64>() {
        let v = la.value(row);
        let p = v.as_primitive::<UInt16Type>();
        return p.values().to_vec();
    }
    if let Some(lva) = col.as_list_view_opt::<i32>() {
        let v = lva.value(row);
        let p = v.as_primitive::<UInt16Type>();
        return p.values().to_vec();
    }
    if let Some(lva) = col.as_list_view_opt::<i64>() {
        let v = lva.value(row);
        let p = v.as_primitive::<UInt16Type>();
        return p.values().to_vec();
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// Boolean expression tree recognized by `FtsTableIndex::plan_custom`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum FtsExprTree {
    Leaf(FtsLeafPred),
    And(Vec<FtsExprTree>),
    Or(Vec<FtsExprTree>),
    Not(Box<FtsExprTree>),
}

impl FtsExprTree {
    /// Recognizes any boolean expression tree over `$` (`DType::Utf8`) built from `FtsMatch`,
    /// `Boolean(And)`, `Boolean(Or)`, and `Not`.
    fn parse(expr: &BoundExpression) -> Option<Self> {
        if let Some(pred) = expr.as_opt::<FtsMatch>() {
            // Child 0 must be `$` (`root()`).
            if expr.children().len() == 1 && expr.children()[0].is_root() {
                return Some(Self::Leaf(pred.clone()));
            }
            return None;
        }
        if let Some(&op) = expr.as_opt::<Boolean>() {
            let mut kids = Vec::with_capacity(expr.children().len());
            for c in expr.children() {
                kids.push(Self::parse(c)?);
            }
            return match op {
                BooleanOperator::And => Some(Self::And(kids)),
                BooleanOperator::Or => Some(Self::Or(kids)),
            };
        }
        if expr.as_opt::<Not>().is_some() && expr.children().len() == 1 {
            return Some(Self::Not(Box::new(Self::parse(&expr.children()[0])?)));
        }
        None
    }

    fn needs_trigrams(&self) -> bool {
        match self {
            Self::Leaf(
                FtsLeafPred::Suffix(_) | FtsLeafPred::Infix(_) | FtsLeafPred::TokenRegex(_),
            ) => true,
            Self::Leaf(_) => false,
            Self::And(v) | Self::Or(v) => v.iter().any(Self::needs_trigrams),
            Self::Not(inner) => inner.needs_trigrams(),
        }
    }
}

/// Extract longest literal substring >= 3 chars from a simple regex like `c[a-z0-9]che` -> `"che"`.
fn extract_regex_literal_trigrams(pat: &str) -> Vec<u32> {
    let mut best = String::new();
    let mut cur = String::new();
    let bytes = pat.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'[' {
            if cur.len() > best.len() {
                best = std::mem::take(&mut cur);
            } else {
                cur.clear();
            }
            while i < bytes.len() && bytes[i] != b']' {
                i += 1;
            }
            i += 1;
            continue;
        }
        if b.is_ascii_alphanumeric() {
            cur.push((b as char).to_ascii_lowercase());
        } else {
            if cur.len() > best.len() {
                best = std::mem::take(&mut cur);
            } else {
                cur.clear();
            }
        }
        i += 1;
    }
    if cur.len() > best.len() {
        best = cur;
    }
    extract_trigrams(&best)
}

// ---------------------------------------------------------------------------
// Custom async prober over the 5 `vortex.indexed` FTS child LayoutReaders
// ---------------------------------------------------------------------------

struct FtsProber {
    expr: FtsExprTree,
    data_row_count: u32,
    session: VortexSession,
    postings_reader: LayoutReaderRef,
    terms_reader: LayoutReaderRef,
    trigrams_reader: LayoutReaderRef,
    term_blocks_reader: LayoutReaderRef,
    trigram_dir_reader: LayoutReaderRef,
    term_blocks_cache: OnceCell<Arc<Vec<TermBlockEntry>>>,
    trigram_dir_cache: OnceCell<Arc<Vec<TrigramEntry>>>,
    /// Per-probe memoization of decoded term blocks (lives ONLY for this single probe call).
    term_block_memo: Mutex<FxHashMap<(usize, bool), Arc<OnceCell<Arc<Vec<TermEntry>>>>>>,
    /// Per-probe memoization of decoded term posting `RunSet`s (avoids redundant S3 GETs on
    /// compound predicates like Q09 that repeat the same term across branches).
    term_runs_memo: Mutex<FxHashMap<String, Arc<OnceCell<RunSet>>>>,
}

impl FtsProber {
    async fn load_term_blocks(&self) -> VortexResult<Arc<Vec<TermBlockEntry>>> {
        self.term_blocks_cache
            .get_or_try_init(|| async {
                let n = self.term_blocks_reader.row_count();
                if n == 0 {
                    return Ok(Arc::new(Vec::new()));
                }
                let bound = BoundExpression::new_root(self.term_blocks_reader.dtype().clone());
                let arr = self
                    .term_blocks_reader
                    .projection_evaluation(&(0..n), &bound, MaskFuture::new_true(n as usize))?
                    .await?;
                let mut ctx = self.session.create_execution_ctx();
                let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
                let st: &ArrowStructArray = arrow_arr.as_struct();
                let starts = st.column(1).as_primitive::<UInt32Type>().values();
                let lens = st.column(2).as_primitive::<UInt32Type>().values();
                let mut out = Vec::with_capacity(st.len());
                if let Some(sv) = st.column(0).as_string_view_opt() {
                    for i in 0..st.len() {
                        out.push(TermBlockEntry {
                            first_term: sv.value(i).to_owned(),
                            term_row_start: starts[i],
                            term_row_len: lens[i],
                        });
                    }
                } else {
                    let sa = st.column(0).as_string::<i32>();
                    for i in 0..st.len() {
                        out.push(TermBlockEntry {
                            first_term: sa.value(i).to_owned(),
                            term_row_start: starts[i],
                            term_row_len: lens[i],
                        });
                    }
                }
                Ok(Arc::new(out))
            })
            .await
            .cloned()
    }

    async fn load_trigram_dir(&self) -> VortexResult<Arc<Vec<TrigramEntry>>> {
        self.trigram_dir_cache
            .get_or_try_init(|| async {
                let n = self.trigram_dir_reader.row_count();
                if n == 0 {
                    return Ok(Arc::new(Vec::new()));
                }
                let bound = BoundExpression::new_root(self.trigram_dir_reader.dtype().clone());
                let arr = self
                    .trigram_dir_reader
                    .projection_evaluation(&(0..n), &bound, MaskFuture::new_true(n as usize))?
                    .await?;
                let mut ctx = self.session.create_execution_ctx();
                let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
                let st: &ArrowStructArray = arrow_arr.as_struct();
                let tris = st.column(0).as_primitive::<UInt32Type>().values();
                let starts = st.column(1).as_primitive::<UInt32Type>().values();
                let lens = st.column(2).as_primitive::<UInt32Type>().values();
                let mut out = Vec::with_capacity(st.len());
                for i in 0..st.len() {
                    out.push(TrigramEntry {
                        trigram: tris[i],
                        row_start: starts[i],
                        row_len: lens[i],
                    });
                }
                Ok(Arc::new(out))
            })
            .await
            .cloned()
    }

    async fn read_term_rows(
        &self,
        row_range: Range<u64>,
        count_only: bool,
    ) -> VortexResult<Vec<TermEntry>> {
        if row_range.start >= row_range.end {
            return Ok(Vec::new());
        }
        let len = (row_range.end - row_range.start) as usize;
        let proj = if count_only {
            select(["term", "doc_freq"], root()).bind(self.terms_reader.dtype())?
        } else {
            BoundExpression::new_root(self.terms_reader.dtype().clone())
        };
        let arr = self
            .terms_reader
            .projection_evaluation(&row_range, &proj, MaskFuture::new_true(len))?
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st: &ArrowStructArray = arrow_arr.as_struct();
        let dfs = st.column(1).as_primitive::<UInt32Type>().values();
        let pstarts = (!count_only).then(|| st.column(2).as_primitive::<UInt64Type>().values());
        let plens = (!count_only).then(|| st.column(3).as_primitive::<UInt32Type>().values());

        let mut out = Vec::with_capacity(st.len());
        if let Some(sv) = st.column(0).as_string_view_opt() {
            for i in 0..st.len() {
                out.push(TermEntry {
                    term: sv.value(i).to_owned(),
                    doc_freq: dfs[i],
                    posting_row_start: pstarts.map_or(0, |v| v[i]),
                    posting_row_len: plens.map_or(0, |v| v[i]),
                });
            }
        } else {
            let sa = st.column(0).as_string::<i32>();
            for i in 0..st.len() {
                out.push(TermEntry {
                    term: sa.value(i).to_owned(),
                    doc_freq: dfs[i],
                    posting_row_start: pstarts.map_or(0, |v| v[i]),
                    posting_row_len: plens.map_or(0, |v| v[i]),
                });
            }
        }
        Ok(out)
    }

    async fn load_term_block(
        &self,
        blocks: &[TermBlockEntry],
        b_idx: usize,
        count_only: bool,
    ) -> VortexResult<Arc<Vec<TermEntry>>> {
        let cell = {
            let mut guard = self.term_block_memo.lock().unwrap();
            // Reuse a full (non-count_only) entry if already cached even when count_only=true.
            if count_only {
                if let Some(full_cell) = guard.get(&(b_idx, false)) {
                    Arc::clone(full_cell)
                } else {
                    Arc::clone(
                        guard
                            .entry((b_idx, true))
                            .or_insert_with(|| Arc::new(OnceCell::new())),
                    )
                }
            } else {
                Arc::clone(
                    guard
                        .entry((b_idx, false))
                        .or_insert_with(|| Arc::new(OnceCell::new())),
                )
            }
        };
        let b = &blocks[b_idx];
        let s = b.term_row_start as u64;
        let e = s + b.term_row_len as u64;
        cell.get_or_try_init(|| async { Ok(Arc::new(self.read_term_rows(s..e, count_only).await?)) })
            .await
            .cloned()
    }

    async fn lookup_exact_term(
        &self,
        blocks: &[TermBlockEntry],
        term: &str,
        count_only: bool,
    ) -> VortexResult<Option<TermEntry>> {
        let Some(b_idx) = find_term_block(blocks, term) else {
            return Ok(None);
        };
        let entries = self.load_term_block(blocks, b_idx, count_only).await?;
        Ok(find_term_in_block(&entries, term).cloned())
    }

    async fn lookup_term_runs(
        &self,
        blocks: &[TermBlockEntry],
        term: &str,
    ) -> VortexResult<RunSet> {
        let cell = {
            let mut guard = self.term_runs_memo.lock().unwrap();
            Arc::clone(
                guard
                    .entry(term.to_owned())
                    .or_insert_with(|| Arc::new(OnceCell::new())),
            )
        };
        cell.get_or_try_init(|| async {
            let Some(te) = self.lookup_exact_term(blocks, term, false).await? else {
                return Ok(RunSet::empty());
            };
            self.read_run_set_slice(
                te.posting_row_start..(te.posting_row_start + te.posting_row_len as u64),
            )
            .await
        })
        .await
        .cloned()
    }

    async fn read_run_set_slice(&self, row_range: Range<u64>) -> VortexResult<RunSet> {
        if row_range.start >= row_range.end {
            return Ok(RunSet::empty());
        }
        let len = (row_range.end - row_range.start) as usize;
        // Vortex column projection pushdown: skip `pos_mask` and `overflow_pos` completely!
        let proj = select(["start", "len"], root()).bind(self.postings_reader.dtype())?;
        let arr = self
            .postings_reader
            .projection_evaluation(&row_range, &proj, MaskFuture::new_true(len))?
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st: &ArrowStructArray = arrow_arr.as_struct();
        let starts = st.column(0).as_primitive::<UInt32Type>().values();
        let lens = st.column(1).as_primitive::<UInt32Type>().values();
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(st.len());
        for i in 0..st.len() {
            let s = starts[i];
            let e = s + lens[i];
            if let Some(last) = runs.last_mut() {
                if last.1 == s {
                    last.1 = e;
                    continue;
                }
            }
            runs.push((s, e));
        }
        Ok(RunSet { runs })
    }

    async fn read_pos_runs_slice(&self, row_range: Range<u64>) -> VortexResult<Vec<PosRun>> {
        if row_range.start >= row_range.end {
            return Ok(Vec::new());
        }
        let len = (row_range.end - row_range.start) as usize;
        let bound = BoundExpression::new_root(self.postings_reader.dtype().clone());
        let arr = self
            .postings_reader
            .projection_evaluation(&row_range, &bound, MaskFuture::new_true(len))?
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st: &ArrowStructArray = arrow_arr.as_struct();
        let starts = st.column(0).as_primitive::<UInt32Type>().values();
        let lens = st.column(1).as_primitive::<UInt32Type>().values();
        let masks = st.column(2).as_primitive::<UInt64Type>().values();
        let ov_col = st.column(3);
        let mut out = Vec::with_capacity(st.len());
        for i in 0..st.len() {
            let s = starts[i];
            let e = s + lens[i];
            let pos_mask = masks[i];
            let overflow = if (pos_mask & OVERFLOW_BIT) != 0 {
                extract_overflow_list(ov_col, i)
            } else {
                Vec::new()
            };
            out.push(PosRun {
                start: s,
                end: e,
                pos_mask,
                overflow,
            });
        }
        Ok(out)
    }

    async fn read_trigram_blocks(&self, entry: &TrigramEntry) -> VortexResult<Vec<u32>> {
        let s = entry.row_start as u64;
        let e = s + entry.row_len as u64;
        let bound = BoundExpression::new_root(self.trigrams_reader.dtype().clone());
        let arr = self
            .trigrams_reader
            .projection_evaluation(&(s..e), &bound, MaskFuture::new_true(entry.row_len as usize))?
            .await?;
        let mut ctx = self.session.create_execution_ctx();
        let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
        let st: &ArrowStructArray = arrow_arr.as_struct();
        Ok(st.column(0).as_primitive::<UInt32Type>().values().to_vec())
    }

    async fn candidate_blocks_for_trigrams(
        &self,
        tri_dir: &[TrigramEntry],
        num_blocks: usize,
        trigrams: &[u32],
    ) -> VortexResult<Vec<usize>> {
        if trigrams.is_empty() {
            return Ok((0..num_blocks).collect());
        }
        let mut entries = Vec::with_capacity(trigrams.len());
        for &tri in trigrams {
            let Some(e) = find_trigram(tri_dir, tri) else {
                return Ok(Vec::new());
            };
            entries.push(e);
        }
        let lists = try_join_all(entries.into_iter().map(|e| self.read_trigram_blocks(e))).await?;
        let mut iter = lists.into_iter();
        let Some(mut cur) = iter.next() else {
            return Ok(Vec::new());
        };
        for next in iter {
            // Intersect two sorted Vec<u32>.
            let mut merged = Vec::with_capacity(cur.len().min(next.len()));
            let (mut i, mut j) = (0, 0);
            while i < cur.len() && j < next.len() {
                match cur[i].cmp(&next[j]) {
                    std::cmp::Ordering::Equal => {
                        merged.push(cur[i]);
                        i += 1;
                        j += 1;
                    }
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                }
            }
            cur = merged;
            if cur.is_empty() {
                break;
            }
        }
        Ok(cur.into_iter().map(|b| b as usize).collect())
    }

    async fn read_terms_matching_entries(
        &self,
        matched: Vec<TermEntry>,
    ) -> VortexResult<RunSet> {
        if matched.is_empty() {
            return Ok(RunSet::empty());
        }
        // Coalesce contiguous posting ranges (e.g. `conn*` prefix terms!) into single range reads.
        let mut ranges: Vec<Range<u64>> = matched
            .iter()
            .filter(|e| e.posting_row_len > 0)
            .map(|e| e.posting_row_start..(e.posting_row_start + e.posting_row_len as u64))
            .collect();
        ranges.sort_unstable_by_key(|r| r.start);
        let mut coalesced: Vec<Range<u64>> = Vec::new();
        for r in ranges {
            if let Some(last) = coalesced.last_mut() {
                if r.start == last.end {
                    last.end = r.end;
                    continue;
                }
            }
            coalesced.push(r);
        }
        // Note: coalesced contiguous runs over multiple terms may NOT be globally sorted by doc_id
        // across different terms, so read each term's slice (or sort & merge runs)!
        // If `matched.len() == 1` or each range is read as a single slice, collect all runs, sort by
        // start, and merge overlapping intervals — 100% exact AND still 1 S3 GET for contiguous slices!
        let futs = coalesced.into_iter().map(|r| async move {
            let len = (r.end - r.start) as usize;
            let proj = select(["start", "len"], root()).bind(self.postings_reader.dtype())?;
            let arr = self
                .postings_reader
                .projection_evaluation(&r, &proj, MaskFuture::new_true(len))?
                .await?;
            let mut ctx = self.session.create_execution_ctx();
            let arrow_arr = arr.execute_arrow(None, &mut ctx)?;
            let st: &ArrowStructArray = arrow_arr.as_struct();
            let starts = st.column(0).as_primitive::<UInt32Type>().values();
            let lens = st.column(1).as_primitive::<UInt32Type>().values();
            let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(st.len());
            for i in 0..st.len() {
                let s = starts[i];
                pairs.push((s, s + lens[i]));
            }
            Ok::<_, vortex::error::VortexError>(pairs)
        });
        let chunks = try_join_all(futs).await?;
        let mut all_runs: Vec<(u32, u32)> = chunks.into_iter().flatten().collect();
        if all_runs.is_empty() {
            return Ok(RunSet::empty());
        }
        all_runs.sort_unstable_by_key(|&(s, _)| s);
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(all_runs.len());
        for (s, e) in all_runs {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    if e > last.1 {
                        last.1 = e;
                    }
                    continue;
                }
            }
            merged.push((s, e));
        }
        Ok(RunSet { runs: merged })
    }

    async fn eval_leaf(
        &self,
        blocks: &[TermBlockEntry],
        tri_dir: Option<&[TrigramEntry]>,
        pred: &FtsLeafPred,
    ) -> VortexResult<RunSet> {
        match pred {
            FtsLeafPred::Term(term) => self.lookup_term_runs(blocks, term).await,
            FtsLeafPred::All(terms) => {
                if terms.is_empty() {
                    return Ok(RunSet::full(self.data_row_count));
                }
                let entries =
                    try_join_all(terms.iter().map(|t| self.lookup_exact_term(blocks, t, false)))
                        .await?;
                let mut found: Vec<(String, u32)> = Vec::with_capacity(entries.len());
                for (t, e) in terms.iter().zip(entries.into_iter()) {
                    match e {
                        Some(te) => found.push((t.clone(), te.posting_row_len)),
                        None => return Ok(RunSet::empty()),
                    }
                }
                // Intersect rarest posting lists first.
                found.sort_unstable_by_key(|&(_, len)| len);
                let sets = try_join_all(
                    found
                        .iter()
                        .map(|(t, _)| self.lookup_term_runs(blocks, t)),
                )
                .await?;
                let mut iter = sets.into_iter();
                let mut acc = iter.next().unwrap_or_default();
                for s in iter {
                    acc = acc.intersect(&s);
                    if acc.is_empty() {
                        break;
                    }
                }
                Ok(acc)
            }
            FtsLeafPred::Any(terms) => {
                let sets = try_join_all(
                    terms
                        .iter()
                        .map(|t| self.lookup_term_runs(blocks, t)),
                )
                .await?;
                Ok(RunSet::union_many(sets))
            }
            FtsLeafPred::Phrase(words) => {
                if words.is_empty() {
                    return Ok(RunSet::full(self.data_row_count));
                }
                if words.len() == 1 {
                    return Box::pin(self.eval_leaf(
                        blocks,
                        tri_dir,
                        &FtsLeafPred::Term(words[0].clone()),
                    ))
                    .await;
                }
                let entries =
                    try_join_all(words.iter().map(|w| self.lookup_exact_term(blocks, w, false)))
                        .await?;
                let mut found: Vec<TermEntry> = Vec::with_capacity(entries.len());
                for e in entries {
                    match e {
                        Some(te) => found.push(te),
                        None => return Ok(RunSet::empty()),
                    }
                }
                let pos_lists = try_join_all(found.iter().map(|te| {
                    self.read_pos_runs_slice(
                        te.posting_row_start..(te.posting_row_start + te.posting_row_len as u64),
                    )
                }))
                .await?;
                let mut cur = pos_lists[0].clone();
                for next in &pos_lists[1..] {
                    cur = phrase_step(&cur, next);
                    if cur.is_empty() {
                        return Ok(RunSet::empty());
                    }
                }
                Ok(RunSet::from_pos_runs(&cur))
            }
            FtsLeafPred::Prefix(prefix) => {
                let br = find_prefix_blocks(blocks, prefix);
                if br.is_empty() {
                    return Ok(RunSet::empty());
                }
                let row_start = blocks[br.start].term_row_start as u64;
                let last = &blocks[br.end - 1];
                let row_end = (last.term_row_start + last.term_row_len) as u64;
                let entries = self.read_term_rows(row_start..row_end, false).await?;
                let matched: Vec<TermEntry> = find_prefix_in_block(&entries, prefix).to_vec();
                self.read_terms_matching_entries(matched).await
            }
            FtsLeafPred::Suffix(suffix) => {
                let tris = extract_trigrams(suffix);
                let td = tri_dir.unwrap_or(&[]);
                let cands = self
                    .candidate_blocks_for_trigrams(td, blocks.len(), &tris)
                    .await?;
                if cands.is_empty() {
                    return Ok(RunSet::empty());
                }
                let block_futs = cands.into_iter().map(|bi| {
                    let b = &blocks[bi];
                    let s = b.term_row_start as u64;
                    let e = s + b.term_row_len as u64;
                    self.read_term_rows(s..e, false)
                });
                let all_blocks = try_join_all(block_futs).await?;
                let matched: Vec<TermEntry> = all_blocks
                    .into_iter()
                    .flatten()
                    .filter(|e| e.term.ends_with(suffix.as_str()))
                    .collect();
                self.read_terms_matching_entries(matched).await
            }
            FtsLeafPred::Infix(infix) => {
                let tris = extract_trigrams(infix);
                let td = tri_dir.unwrap_or(&[]);
                let cands = self
                    .candidate_blocks_for_trigrams(td, blocks.len(), &tris)
                    .await?;
                if cands.is_empty() {
                    return Ok(RunSet::empty());
                }
                let block_futs = cands.into_iter().map(|bi| {
                    let b = &blocks[bi];
                    let s = b.term_row_start as u64;
                    let e = s + b.term_row_len as u64;
                    self.read_term_rows(s..e, false)
                });
                let all_blocks = try_join_all(block_futs).await?;
                let matched: Vec<TermEntry> = all_blocks
                    .into_iter()
                    .flatten()
                    .filter(|e| e.term.contains(infix.as_str()))
                    .collect();
                self.read_terms_matching_entries(matched).await
            }
            FtsLeafPred::TokenRegex(pat) => {
                let re = Regex::new(&format!("^(?:{pat})$"))
                    .map_err(|e| vortex_err!("Invalid regex {pat:?}: {e}"))?;
                let tris = extract_regex_literal_trigrams(pat);
                let td = tri_dir.unwrap_or(&[]);
                let cands = self
                    .candidate_blocks_for_trigrams(td, blocks.len(), &tris)
                    .await?;
                if cands.is_empty() {
                    return Ok(RunSet::empty());
                }
                let block_futs = cands.into_iter().map(|bi| {
                    let b = &blocks[bi];
                    let s = b.term_row_start as u64;
                    let e = s + b.term_row_len as u64;
                    self.read_term_rows(s..e, false)
                });
                let all_blocks = try_join_all(block_futs).await?;
                let matched: Vec<TermEntry> = all_blocks
                    .into_iter()
                    .flatten()
                    .filter(|e| re.is_match(&e.term))
                    .collect();
                self.read_terms_matching_entries(matched).await
            }
        }
    }

    fn eval_tree<'a>(
        &'a self,
        blocks: &'a [TermBlockEntry],
        tri_dir: Option<&'a [TrigramEntry]>,
        node: &'a FtsExprTree,
    ) -> BoxFuture<'a, VortexResult<RunSet>> {
        async move {
            match node {
                FtsExprTree::Leaf(pred) => self.eval_leaf(blocks, tri_dir, pred).await,
                FtsExprTree::And(children) => {
                    let sets = try_join_all(
                        children
                            .iter()
                            .map(|c| self.eval_tree(blocks, tri_dir, c)),
                    )
                    .await?;
                    let mut iter = sets.into_iter();
                    let mut acc = iter.next().unwrap_or_else(|| RunSet::full(self.data_row_count));
                    for s in iter {
                        acc = acc.intersect(&s);
                        if acc.is_empty() {
                            break;
                        }
                    }
                    Ok(acc)
                }
                FtsExprTree::Or(children) => {
                    let sets = try_join_all(
                        children
                            .iter()
                            .map(|c| self.eval_tree(blocks, tri_dir, c)),
                    )
                    .await?;
                    Ok(RunSet::union_many(sets))
                }
                FtsExprTree::Not(inner) => {
                    let s = self.eval_tree(blocks, tri_dir, inner).await?;
                    Ok(s.complement(self.data_row_count))
                }
            }
        }
        .boxed()
    }
}

impl CustomProber for FtsProber {
    fn probe_rows(&self) -> BoxFuture<'static, VortexResult<RowLocator>> {
        let prober = Arc::new(FtsProber {
            expr: self.expr.clone(),
            data_row_count: self.data_row_count,
            session: self.session.clone(),
            postings_reader: Arc::clone(&self.postings_reader),
            terms_reader: Arc::clone(&self.terms_reader),
            trigrams_reader: Arc::clone(&self.trigrams_reader),
            term_blocks_reader: Arc::clone(&self.term_blocks_reader),
            trigram_dir_reader: Arc::clone(&self.trigram_dir_reader),
            term_blocks_cache: OnceCell::new(),
            trigram_dir_cache: OnceCell::new(),
            term_block_memo: Mutex::new(FxHashMap::default()),
            term_runs_memo: Mutex::new(FxHashMap::default()),
        });
        async move {
            let blocks = prober.load_term_blocks().await?;
            let tri_dir = if prober.expr.needs_trigrams() {
                Some(prober.load_trigram_dir().await?)
            } else {
                None
            };
            let run_set = prober
                .eval_tree(&blocks, tri_dir.as_deref().map(|v| v.as_slice()), &prober.expr)
                .await?;
            Ok(RowLocator::Runs(Arc::from(run_set.runs)))
        }
        .boxed()
    }

    fn probe_count(&self) -> Option<BoxFuture<'static, VortexResult<u64>>> {
        let prober = Arc::new(FtsProber {
            expr: self.expr.clone(),
            data_row_count: self.data_row_count,
            session: self.session.clone(),
            postings_reader: Arc::clone(&self.postings_reader),
            terms_reader: Arc::clone(&self.terms_reader),
            trigrams_reader: Arc::clone(&self.trigrams_reader),
            term_blocks_reader: Arc::clone(&self.term_blocks_reader),
            trigram_dir_reader: Arc::clone(&self.trigram_dir_reader),
            term_blocks_cache: OnceCell::new(),
            trigram_dir_cache: OnceCell::new(),
            term_block_memo: Mutex::new(FxHashMap::default()),
            term_runs_memo: Mutex::new(FxHashMap::default()),
        });
        Some(
            async move {
                let blocks = prober.load_term_blocks().await?;
                // Single-term O(1) `doc_freq` count path: projects ONLY `["term", "doc_freq"]`,
                // reading zero posting segments!
                if let FtsExprTree::Leaf(FtsLeafPred::Term(ref term)) = prober.expr {
                    return Ok(prober
                        .lookup_exact_term(&blocks, term, true)
                        .await?
                        .map_or(0, |te| te.doc_freq as u64));
                }
                let tri_dir = if prober.expr.needs_trigrams() {
                    Some(prober.load_trigram_dir().await?)
                } else {
                    None
                };
                let run_set = prober
                    .eval_tree(&blocks, tri_dir.as_deref().map(|v| v.as_slice()), &prober.expr)
                    .await?;
                Ok(run_set.count())
            }
            .boxed(),
        )
    }
}

// ---------------------------------------------------------------------------
// `vortex.indexed` IndexVTable implementations for the 5 FTS tables
// ---------------------------------------------------------------------------

pub struct PrebuiltIndexBuilder {
    chunks: Arc<Mutex<Option<Vec<ArrayRef>>>>,
}

impl IndexBuilder for PrebuiltIndexBuilder {
    type Options = ();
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
        let mut guard = self.chunks.lock().unwrap();
        let Some(chunks) = guard.take() else {
            return Ok(None);
        };
        if chunks.is_empty() {
            return Ok(None);
        }
        Ok(Some((chunks, ())))
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

pub struct FtsTableIndex {
    id_str: &'static str,
    dtype: DType,
    prebuilt: Arc<Mutex<Option<Vec<ArrayRef>>>>,
}

impl fmt::Debug for FtsTableIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FtsTableIndex")
            .field("id", &self.id_str)
            .finish()
    }
}

impl FtsTableIndex {
    pub fn reader(id_str: &'static str, dtype: DType) -> IndexVTableRef {
        IndexVTableRef::new(Self {
            id_str,
            dtype,
            prebuilt: Arc::new(Mutex::new(None)),
        })
    }

    pub fn writer(id_str: &'static str, dtype: DType, chunks: Vec<ArrayRef>) -> IndexVTableRef {
        IndexVTableRef::new(Self {
            id_str,
            dtype,
            prebuilt: Arc::new(Mutex::new(Some(chunks))),
        })
    }
}

impl IndexVTable for FtsTableIndex {
    type Options = ();
    type Builder = PrebuiltIndexBuilder;
    type Query = ();
    type Chunk = ArrayRef;

    fn id(&self) -> IndexId {
        cached_id(self.id_str)
    }

    fn serialize_options(&self, _options: &Self::Options) -> Vec<u8> {
        Vec::new()
    }

    fn deserialize_options(&self, _options: &[u8]) -> VortexResult<Self::Options> {
        Ok(())
    }

    fn index_dtype(&self, dtype: &DType, _options: &Self::Options) -> Option<DType> {
        // Strictly column-scoped to any `DType::Utf8` column!
        matches!(dtype, DType::Utf8(_)).then(|| self.dtype.clone())
    }

    fn builder(
        &self,
        _dtype: &DType,
        _options: &Self::Options,
        _data_block_len: Option<u64>,
        _session: &VortexSession,
    ) -> VortexResult<Self::Builder> {
        Ok(PrebuiltIndexBuilder {
            chunks: Arc::clone(&self.prebuilt),
        })
    }

    fn plan(
        &self,
        _expr: &BoundExpression,
        _dtype: &DType,
        _index_dtype: &DType,
        _options: &Self::Options,
    ) -> VortexResult<Option<IndexQueryPlan<Self::Query>>> {
        Ok(None)
    }

    fn plan_custom(
        &self,
        expr: &BoundExpression,
        dtype: &DType,
        _options: &Self::Options,
        ctx: &IndexProbeContext,
    ) -> VortexResult<Option<CustomIndexPlan>> {
        // Only the primary `vortex.idx.fts.postings` kind claims FTS expressions (and coordinates
        // its 4 sibling auxiliary index readers in the same `vortex.indexed` layout).
        if self.id_str != IDX_POSTINGS_ID || !matches!(dtype, DType::Utf8(_)) {
            return Ok(None);
        }
        let Some(tree) = FtsExprTree::parse(expr) else {
            return Ok(None);
        };
        let Some(postings_reader) = ctx.index_reader(&cached_id(IDX_POSTINGS_ID))? else {
            return Ok(None);
        };
        let Some(terms_reader) = ctx.index_reader(&cached_id(IDX_TERMS_ID))? else {
            return Ok(None);
        };
        let Some(trigrams_reader) = ctx.index_reader(&cached_id(IDX_TRIGRAMS_ID))? else {
            return Ok(None);
        };
        let Some(term_blocks_reader) = ctx.index_reader(&cached_id(IDX_TERM_BLOCKS_ID))? else {
            return Ok(None);
        };
        let Some(trigram_dir_reader) = ctx.index_reader(&cached_id(IDX_TRIGRAM_DIR_ID))? else {
            return Ok(None);
        };
        let prober = Arc::new(FtsProber {
            expr: tree,
            data_row_count: u32::try_from(ctx.data_row_count())?,
            session: ctx.session().clone(),
            postings_reader,
            terms_reader,
            trigrams_reader,
            term_blocks_reader,
            trigram_dir_reader,
            term_blocks_cache: OnceCell::new(),
            trigram_dir_cache: OnceCell::new(),
            term_block_memo: Mutex::new(FxHashMap::default()),
            term_runs_memo: Mutex::new(FxHashMap::default()),
        });
        Ok(Some(CustomIndexPlan {
            exactness: IndexExactness::Exact,
            prober,
        }))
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
        Ok(RowLocator::Runs(Arc::from([(0, data_row_count as u32)])))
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

/// Register all 5 column-scoped FTS index kinds on a `VortexSession`.
pub fn register_fts_indexes(session: &VortexSession) {
    let idx = session.indexes();
    idx.register(FtsTableIndex::reader(IDX_POSTINGS_ID, postings_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TERMS_ID, terms_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TRIGRAMS_ID, trigrams_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TERM_BLOCKS_ID, term_blocks_dtype()));
    idx.register(FtsTableIndex::reader(IDX_TRIGRAM_DIR_ID, trigram_dir_dtype()));
}

/// Built `vortex.indexed` `IndexConfig`s for a single `Utf8` column:
/// `[postings, terms, trigrams, term_blocks, trigram_dir]`.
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

/// Build all 5 column-scoped `vortex.indexed` FTS configs from a sorted slice of `Utf8` values.
/// Zero schema assumptions — takes ONLY `texts: &[&str]`!
pub fn build_indexed_fts_configs(
    texts: &[&str],
    session: &VortexSession,
) -> Result<BuiltIndexedFts> {
    let n = texts.len();

    // 1. Parallel tokenization & run-building across contiguous row stripes.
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
                let body = texts[i];
                let run_start = i;
                i += 1;
                while i < range.end && texts[i] == body {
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

    // 2. Merge stripe maps in stripe order.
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

    // 3. Sort terms lexicographically so postings are contiguous for prefix queries.
    let mut sorted_terms: Vec<(String, TokenPostingAcc)> = merged.into_iter().collect();
    sorted_terms.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let num_terms = sorted_terms.len();
    let num_posting_runs: usize = sorted_terms.iter().map(|(_, acc)| acc.runs.len()).sum();

    // 4. Build `fts.postings` Vortex chunks.
    let ov_item_field = Arc::new(Field::new("item", DataType::UInt16, false));
    let postings_schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("start", DataType::UInt32, false),
        Field::new("len", DataType::UInt32, false),
        Field::new("pos_mask", DataType::UInt64, false),
        Field::new("overflow_pos", DataType::List(Arc::clone(&ov_item_field)), true),
    ]));
    const POST_CHUNK: usize = 512_000;
    let mut posting_chunks: Vec<ArrayRef> = Vec::new();
    let mut p_starts: Vec<u32> = Vec::with_capacity(POST_CHUNK.min(num_posting_runs));
    let mut p_lens: Vec<u32> = Vec::with_capacity(POST_CHUNK.min(num_posting_runs));
    let mut p_masks: Vec<u64> = Vec::with_capacity(POST_CHUNK.min(num_posting_runs));
    let mut p_ov = ListBuilder::new(UInt16Builder::new()).with_field(Arc::clone(&ov_item_field));

    let mut term_names: Vec<String> = Vec::with_capacity(num_terms);
    let mut term_doc_freqs: Vec<u32> = Vec::with_capacity(num_terms);
    let mut term_post_starts: Vec<u64> = Vec::with_capacity(num_terms);
    let mut term_post_lens: Vec<u32> = Vec::with_capacity(num_terms);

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
                posting_chunks
                    .push(session.arrow().from_arrow_record_batch(batch, &postings_schema)?);
                p_starts = Vec::with_capacity(POST_CHUNK);
                p_lens = Vec::with_capacity(POST_CHUNK);
                p_masks = Vec::with_capacity(POST_CHUNK);
                p_ov = ListBuilder::new(UInt16Builder::new())
                    .with_field(Arc::clone(&ov_item_field));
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

    // 5. Build `fts.terms`, `fts.term_blocks`, and trigram map.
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

    // 6. Build `fts.trigrams` and `fts.trigram_dir`.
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

    let configs = vec![
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_POSTINGS_ID,
            postings_dtype(),
            posting_chunks,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TERMS_ID,
            terms_dtype(),
            terms_chunks,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TRIGRAMS_ID,
            trigrams_dtype(),
            trigrams_chunks,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TERM_BLOCKS_ID,
            term_blocks_dtype(),
            term_blocks_chunks,
        )),
        IndexConfig::with_defaults(FtsTableIndex::writer(
            IDX_TRIGRAM_DIR_ID,
            trigram_dir_dtype(),
            trigram_dir_chunks,
        )),
    ];

    Ok(BuiltIndexedFts {
        configs,
        num_terms,
        num_term_blocks,
        num_posting_runs,
    })
}
