// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Element-aligned LZ77 compressor, primitive decompressor, and homomorphic boolean bitmap
//! replayer.

use std::cell::RefCell;

use vortex_array::dtype::NativePType;
use vortex_array::dtype::half::f16;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;

/// Minimum match length in elements encoded on the wire.
pub const MIN_MATCH: usize = 2;

/// Maximum backward match offset in elements (fits in `u16`).
pub const MAX_OFFSET: usize = u16::MAX as usize;

/// 2-bit offset kind tags packed 4 per byte (LSB-first) into `off_kinds`.
pub(crate) const OFF_KIND_RLE1: u8 = 0;
pub(crate) const OFF_KIND_REP1: u8 = 1;
pub(crate) const OFF_KIND_U8: u8 = 2;
pub(crate) const OFF_KIND_U16: u8 = 3;

const HASH_BITS: usize = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
const EMPTY_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct HashSlot {
    epoch: u32,
    pos0: u32,
    pos1: u32,
}

struct EpochHashTable {
    epoch: u32,
    slots: Vec<HashSlot>,
}

impl EpochHashTable {
    fn new() -> Self {
        Self {
            epoch: 0,
            slots: vec![
                HashSlot {
                    epoch: 0,
                    pos0: EMPTY_SLOT,
                    pos1: EMPTY_SLOT,
                };
                HASH_SIZE
            ],
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
            self.epoch = 1;
        }
        self.epoch
    }

    #[inline]
    fn bucket(&self, h: usize, epoch: u32) -> [u32; 2] {
        let slot = self.slots[h];
        if slot.epoch == epoch {
            [slot.pos0, slot.pos1]
        } else {
            [EMPTY_SLOT, EMPTY_SLOT]
        }
    }

    #[inline]
    fn insert(&mut self, h: usize, epoch: u32, pos: u32) {
        let slot = &mut self.slots[h];
        if slot.epoch == epoch {
            slot.pos1 = slot.pos0;
            slot.pos0 = pos;
        } else {
            slot.epoch = epoch;
            slot.pos0 = pos;
            slot.pos1 = EMPTY_SLOT;
        }
    }
}

thread_local! {
    static HASH_TABLE: RefCell<EpochHashTable> = RefCell::new(EpochHashTable::new());
}

/// Raw unsigned bit representation of a fixed-width primitive element.
pub trait RawElem: Copy + Eq + Default {
    const BYTE_WIDTH: usize;
    fn to_u64(self) -> u64;
}

impl RawElem for u8 {
    const BYTE_WIDTH: usize = 1;
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
}

impl RawElem for u16 {
    const BYTE_WIDTH: usize = 2;
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
}

impl RawElem for u32 {
    const BYTE_WIDTH: usize = 4;
    #[inline]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
}

impl RawElem for u64 {
    const BYTE_WIDTH: usize = 8;
    #[inline]
    fn to_u64(self) -> u64 {
        self
    }
}

/// Lossless, zero-cost raw-bit mapping for any [`NativePType`].
pub trait ToRawBits: NativePType {
    type Raw: RawElem;
    fn to_raw(self) -> Self::Raw;
}

impl ToRawBits for u8 {
    type Raw = u8;
    #[inline]
    fn to_raw(self) -> u8 {
        self
    }
}
impl ToRawBits for i8 {
    type Raw = u8;
    #[inline]
    fn to_raw(self) -> u8 {
        self.cast_unsigned()
    }
}
impl ToRawBits for u16 {
    type Raw = u16;
    #[inline]
    fn to_raw(self) -> u16 {
        self
    }
}
impl ToRawBits for i16 {
    type Raw = u16;
    #[inline]
    fn to_raw(self) -> u16 {
        self.cast_unsigned()
    }
}
impl ToRawBits for f16 {
    type Raw = u16;
    #[inline]
    fn to_raw(self) -> u16 {
        self.to_bits()
    }
}
impl ToRawBits for u32 {
    type Raw = u32;
    #[inline]
    fn to_raw(self) -> u32 {
        self
    }
}
impl ToRawBits for i32 {
    type Raw = u32;
    #[inline]
    fn to_raw(self) -> u32 {
        self.cast_unsigned()
    }
}
impl ToRawBits for f32 {
    type Raw = u32;
    #[inline]
    fn to_raw(self) -> u32 {
        self.to_bits()
    }
}
impl ToRawBits for u64 {
    type Raw = u64;
    #[inline]
    fn to_raw(self) -> u64 {
        self
    }
}
impl ToRawBits for i64 {
    type Raw = u64;
    #[inline]
    fn to_raw(self) -> u64 {
        self.cast_unsigned()
    }
}
impl ToRawBits for f64 {
    type Raw = u64;
    #[inline]
    fn to_raw(self) -> u64 {
        self.to_bits()
    }
}

/// Raw sequence buffers produced by [`compress_elem_lz`].
#[derive(Clone, Debug, Default)]
pub struct CompressedSequences {
    /// One token byte per sequence: `(ll_nib << 4) | ml_nib`.
    pub tokens: Vec<u8>,
    /// LZ4-style 255-continuation bytes for literal lengths `>= 15`.
    pub extra_ll: Vec<u8>,
    /// LZ4-style 255-continuation bytes for match lengths `>= 17` (`ml - 2 >= 15`).
    pub extra_ml: Vec<u8>,
    /// 2-bit offset kinds packed 4 per byte (LSB-first).
    pub off_kinds: Vec<u8>,
    /// Raw `u8` / little-endian `u16` offset payloads.
    pub off_bytes: Vec<u8>,
}

impl CompressedSequences {
    /// Total byte length of all 5 sequence buffers.
    pub fn total_bytes(&self) -> usize {
        self.tokens.len()
            + self.extra_ll.len()
            + self.extra_ml.len()
            + self.off_kinds.len()
            + self.off_bytes.len()
    }
}

/// Borrowed view over the 5 sequence buffers for decompression and predicate replay.
#[derive(Clone, Copy)]
pub struct SequenceBuffers<'a> {
    pub tokens: &'a [u8],
    pub extra_ll: &'a [u8],
    pub extra_ml: &'a [u8],
    pub off_kinds: &'a [u8],
    pub off_bytes: &'a [u8],
}

#[inline]
fn hash_pair<R: RawElem>(first: R, second: R) -> usize {
    let hash = first
        .to_u64()
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(second.to_u64().wrapping_mul(0xBF58_476D_1CE4_E5B9));
    ((hash ^ (hash >> 32)) >> (32 - HASH_BITS)) as usize & (HASH_SIZE - 1)
}

#[inline]
fn write_ext(buf: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        buf.push(255);
        extra -= 255;
    }
    #[expect(clippy::cast_possible_truncation)]
    buf.push(extra as u8);
}

#[cold]
fn read_ext(buf: &[u8], pos: &mut usize) -> VortexResult<usize> {
    let mut total = 0usize;
    loop {
        vortex_ensure!(
            *pos < buf.len(),
            "ElemLZ stream truncated while reading extended length"
        );
        let b = buf[*pos];
        *pos += 1;
        total = total
            .checked_add(usize::from(b))
            .ok_or_else(|| vortex_error::vortex_err!("ElemLZ extended length overflow"))?;
        if b < 255 {
            return Ok(total);
        }
    }
}

#[inline]
fn push_off_kind(off_kinds: &mut Vec<u8>, match_idx: usize, kind: u8) {
    let byte_idx = match_idx >> 2;
    let shift = (match_idx & 3) * 2;
    if byte_idx == off_kinds.len() {
        off_kinds.push(kind << shift);
    } else {
        off_kinds[byte_idx] |= kind << shift;
    }
}

#[inline]
fn read_off_kind(off_kinds: &[u8], match_idx: usize) -> VortexResult<u8> {
    let byte_idx = match_idx >> 2;
    vortex_ensure!(
        byte_idx < off_kinds.len(),
        "ElemLZ stream truncated while reading offset kind {match_idx}"
    );
    let shift = (match_idx & 3) * 2;
    Ok((off_kinds[byte_idx] >> shift) & 0b11)
}

#[inline]
fn match_len<T: ToRawBits>(input: &[T], a: usize, b: usize) -> usize {
    let mut ml = 2usize;
    let max_ml = input.len() - b;
    while ml < max_ml && input[a + ml].to_raw() == input[b + ml].to_raw() {
        ml += 1;
    }
    ml
}

#[inline]
fn match_score(ml: usize, off: usize, rep1: usize, elem_bytes: usize) -> isize {
    let off_cost: isize = if off == 1 || off == rep1 {
        0
    } else if off <= u8::MAX as usize {
        1
    } else {
        2
    };
    let min_profitable_ml = if elem_bytes == 1 {
        match off_cost {
            0 => 2,
            1 => 3,
            _ => 4,
        }
    } else {
        MIN_MATCH
    };
    if ml < min_profitable_ml {
        return -1;
    }
    (ml * elem_bytes) as isize - off_cost
}

/// Finds the best match at `i` (where `i + 1 < input.len()`) without mutating `table`.
///
/// Returns `(best_ml, best_off, best_score, hash)`.
#[inline]
fn find_best_match<T: ToRawBits>(
    input: &[T],
    i: usize,
    rep1: usize,
    elem_bytes: usize,
    table: &EpochHashTable,
    epoch: u32,
) -> (usize, usize, isize, usize) {
    let len = input.len();
    let cur0 = input[i].to_raw();
    let cur1 = input[i + 1].to_raw();

    let mut best_ml = 0usize;
    let mut best_off = 0usize;
    let mut best_score = -1isize;

    // 1. Check RLE (off == 1): 0 offset bytes.
    if i >= 1 && input[i - 1].to_raw() == cur0 && cur0 == cur1 {
        let mut ml = 2usize;
        while i + ml < len && input[i + ml].to_raw() == cur0 {
            ml += 1;
        }
        let score = match_score(ml, 1, rep1, elem_bytes);
        if score > best_score {
            best_score = score;
            best_ml = ml;
            best_off = 1;
        }
    }

    // 2. Check rep1 (last non-1 offset): 0 offset bytes.
    if rep1 >= 2
        && i >= rep1
        && input[i - rep1].to_raw() == cur0
        && input[i - rep1 + 1].to_raw() == cur1
    {
        let ml = match_len(input, i - rep1, i);
        let score = match_score(ml, rep1, rep1, elem_bytes);
        if score > best_score {
            best_score = score;
            best_ml = ml;
            best_off = rep1;
        }
    }

    // 3. Check 2-slot epoch-stamped hash table.
    let h = hash_pair(cur0, cur1);
    let bucket = table.bucket(h, epoch);
    for slot in bucket {
        if slot == EMPTY_SLOT {
            break;
        }
        let cand = slot as usize;
        let off = i - cand;
        if off == 0 || off > MAX_OFFSET {
            continue;
        }
        if input[cand].to_raw() == cur0 && input[cand + 1].to_raw() == cur1 {
            let ml = match_len(input, cand, i);
            let score = match_score(ml, off, rep1, elem_bytes);
            if score > best_score {
                best_score = score;
                best_ml = ml;
                best_off = off;
            }
        }
    }

    (best_ml, best_off, best_score, h)
}

/// Lightweight, zero-allocation probe summary returned by [`probe_elem_lz_fast`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeStats {
    /// Number of literal elements emitted.
    pub num_lits: usize,
    /// Number of token entries emitted (matches + optional trailing literals token).
    pub num_seqs: usize,
    /// Number of match sequences emitted.
    pub num_matches: usize,
    /// Total elements covered by matches (`input.len() - num_lits`).
    pub matched_elems: usize,
    /// Estimated raw sequence buffer bytes (before optional PIVCO compression).
    pub seq_bytes: usize,
}

/// Zero-allocation fast LZ77 probe over `input` using a thread-local epoch-stamped hash table.
///
/// Designed for `BtrBlocks` scheme estimation so incompressible columns are rejected in
/// microseconds without allocating any output buffers or zeroing hash tables.
pub fn probe_elem_lz_fast<T: ToRawBits>(input: &[T]) -> ProbeStats {
    let len = input.len();
    if len == 0 {
        return ProbeStats::default();
    }

    HASH_TABLE.with_borrow_mut(|table| {
        let epoch = table.next_epoch();
        let elem_bytes = T::Raw::BYTE_WIDTH;
        let mut rep1 = 0usize;
        let mut num_lits = 0usize;
        let mut num_seqs = 0usize;
        let mut num_matches = 0usize;
        let mut matched_elems = 0usize;
        let mut extra_ll_bytes = 0usize;
        let mut extra_ml_bytes = 0usize;
        let mut off_bytes = 0usize;
        let mut anchor = 0usize;
        let mut i = 0usize;

        while i + 1 < len {
            let (best_ml, best_off, best_score, h) =
                find_best_match(input, i, rep1, elem_bytes, table, epoch);
            if let Ok(pos32) = u32::try_from(i) {
                table.insert(h, epoch, pos32);
            }

            if best_score >= 0 {
                let ll = i - anchor;
                num_lits += ll;
                num_seqs += 1;
                num_matches += 1;
                matched_elems += best_ml;

                if ll >= 15 {
                    extra_ll_bytes += (ll - 15) / 255 + 1;
                }
                let ml_code = best_ml - MIN_MATCH;
                if ml_code >= 15 {
                    extra_ml_bytes += (ml_code - 15) / 255 + 1;
                }

                if best_off != 1 && best_off != rep1 {
                    if best_off <= u8::MAX as usize {
                        off_bytes += 1;
                    } else {
                        off_bytes += 2;
                    }
                    rep1 = best_off;
                }

                i += best_ml;
                anchor = i;
                if i < len
                    && i >= 2
                    && let Ok(pos32) = u32::try_from(i - 1)
                {
                    let th = hash_pair(input[i - 1].to_raw(), input[i].to_raw());
                    table.insert(th, epoch, pos32);
                }
            } else {
                i += 1;
            }
        }

        if anchor < len {
            let ll = len - anchor;
            num_lits += ll;
            num_seqs += 1;
            if ll >= 15 {
                extra_ll_bytes += (ll - 15) / 255 + 1;
            }
        }

        let seq_bytes =
            num_seqs + extra_ll_bytes + extra_ml_bytes + num_matches.div_ceil(4) + off_bytes;
        ProbeStats {
            num_lits,
            num_seqs,
            num_matches,
            matched_elems,
            seq_bytes,
        }
    })
}

/// Compresses a primitive slice using element-aligned LZ77 (`min_match = 2`, RLE `off == 1`,
/// `rep1`, lazy-1 matching, and a thread-local 16K-bucket epoch-stamped 2-slot hash table).
///
/// Returns `(literals, sequences)` where `literals` contains all unmatched elements in order.
pub fn compress_elem_lz<T: ToRawBits>(input: &[T]) -> (Vec<T>, CompressedSequences) {
    let len = input.len();
    let mut literals = Vec::new();
    let mut seq = CompressedSequences::default();
    if len == 0 {
        return (literals, seq);
    }

    let mut anchor = 0usize;
    HASH_TABLE.with_borrow_mut(|table| {
        let epoch = table.next_epoch();
        let elem_bytes = T::Raw::BYTE_WIDTH;
        let mut rep1 = 0usize;
        let mut match_idx = 0usize;
        let mut i = 0usize;

        while i + 1 < len {
            let (best_ml, best_off, best_score, h) =
                find_best_match(input, i, rep1, elem_bytes, table, epoch);

            if let Ok(pos32) = u32::try_from(i) {
                table.insert(h, epoch, pos32);
            }

            if best_score >= 0 {
                // Lazy-1 matching: if `i + 1` yields a match at least 2 elements longer, emit
                // `input[i]` as a literal and take the longer match at `i + 1`.
                if best_ml < 64 && i + 2 < len {
                    let (next_ml, _, next_score, _) =
                        find_best_match(input, i + 1, rep1, elem_bytes, table, epoch);
                    if next_score >= 0 && next_ml >= best_ml + 2 {
                        i += 1;
                        continue;
                    }
                }

                let ll = i - anchor;
                literals.extend_from_slice(&input[anchor..i]);

                #[expect(clippy::cast_possible_truncation)]
                let ll_nib = ll.min(15) as u8;
                let ml_code = best_ml - MIN_MATCH;
                #[expect(clippy::cast_possible_truncation)]
                let ml_nib = ml_code.min(15) as u8;
                seq.tokens.push((ll_nib << 4) | ml_nib);

                if ll >= 15 {
                    write_ext(&mut seq.extra_ll, ll - 15);
                }
                if ml_code >= 15 {
                    write_ext(&mut seq.extra_ml, ml_code - 15);
                }

                if best_off == 1 {
                    push_off_kind(&mut seq.off_kinds, match_idx, OFF_KIND_RLE1);
                } else if best_off == rep1 {
                    push_off_kind(&mut seq.off_kinds, match_idx, OFF_KIND_REP1);
                } else if best_off <= u8::MAX as usize {
                    push_off_kind(&mut seq.off_kinds, match_idx, OFF_KIND_U8);
                    #[expect(clippy::cast_possible_truncation)]
                    seq.off_bytes.push(best_off as u8);
                    rep1 = best_off;
                } else {
                    push_off_kind(&mut seq.off_kinds, match_idx, OFF_KIND_U16);
                    #[expect(clippy::cast_possible_truncation)]
                    seq.off_bytes
                        .extend_from_slice(&(best_off as u16).to_le_bytes());
                    rep1 = best_off;
                }
                match_idx += 1;

                i += best_ml;
                anchor = i;
                // Index the tail of the match so overlapping/adjacent matches can find it.
                if i < len
                    && i >= 2
                    && let Ok(pos32) = u32::try_from(i - 1)
                {
                    let th = hash_pair(input[i - 1].to_raw(), input[i].to_raw());
                    table.insert(th, epoch, pos32);
                }
            } else {
                i += 1;
            }
        }
    });

    // Emit trailing literals (if any).
    if anchor < len {
        let ll = len - anchor;
        literals.extend_from_slice(&input[anchor..len]);
        #[expect(clippy::cast_possible_truncation)]
        let ll_nib = ll.min(15) as u8;
        seq.tokens.push(ll_nib << 4);
        if ll >= 15 {
            write_ext(&mut seq.extra_ll, ll - 15);
        }
    }

    (literals, seq)
}

#[inline]
fn decode_offset(
    off_kinds: &[u8],
    off_bytes: &[u8],
    match_idx: &mut usize,
    off_pos: &mut usize,
    rep1: &mut usize,
) -> VortexResult<usize> {
    let kind = read_off_kind(off_kinds, *match_idx)?;
    *match_idx += 1;
    let off = match kind {
        OFF_KIND_RLE1 => 1,
        OFF_KIND_REP1 => *rep1,
        OFF_KIND_U8 => {
            vortex_ensure!(
                *off_pos < off_bytes.len(),
                "ElemLZ stream truncated while reading u8 offset"
            );
            let o = usize::from(off_bytes[*off_pos]);
            *off_pos += 1;
            *rep1 = o;
            o
        }
        OFF_KIND_U16 => {
            vortex_ensure!(
                *off_pos + 2 <= off_bytes.len(),
                "ElemLZ stream truncated while reading u16 offset"
            );
            let o = usize::from(u16::from_le_bytes([
                off_bytes[*off_pos],
                off_bytes[*off_pos + 1],
            ]));
            *off_pos += 2;
            *rep1 = o;
            o
        }
        _ => unreachable!("2-bit kind is always in 0..=3"),
    };
    Ok(off)
}

/// Decompresses `target_len` elements from an element-aligned LZ77 stream into `out`.
///
/// `out` is overwritten and will have length `target_len` on success.
pub fn decompress_elem_lz_into<T: Copy + Default>(
    literals: &[T],
    seqs: &SequenceBuffers<'_>,
    target_len: usize,
    out: &mut Vec<T>,
) -> VortexResult<()> {
    out.clear();
    if target_len == 0 {
        return Ok(());
    }
    out.resize(target_len, T::default());
    let dst = out.as_mut_slice();

    let tokens = seqs.tokens;
    let extra_ll = seqs.extra_ll;
    let extra_ml = seqs.extra_ml;
    let off_kinds = seqs.off_kinds;
    let off_bytes = seqs.off_bytes;

    let mut out_cur = 0usize;
    let mut lit_pos = 0usize;
    let mut ell_pos = 0usize;
    let mut eml_pos = 0usize;
    let mut match_idx = 0usize;
    let mut off_pos = 0usize;
    let mut rep1 = 0usize;

    for &tok in tokens {
        let mut ll = usize::from(tok >> 4);
        if ll == 15 {
            ll = ll
                .checked_add(read_ext(extra_ll, &mut ell_pos)?)
                .ok_or_else(|| vortex_error::vortex_err!("ElemLZ literal length overflow"))?;
        }
        if ll > 0 {
            let copy_ll = ll.min(target_len - out_cur);
            vortex_ensure!(
                lit_pos + copy_ll <= literals.len(),
                "ElemLZ literal stream out of bounds: need {}, have {}",
                lit_pos + copy_ll,
                literals.len()
            );
            if copy_ll == 1 {
                dst[out_cur] = literals[lit_pos];
            } else {
                dst[out_cur..out_cur + copy_ll]
                    .copy_from_slice(&literals[lit_pos..lit_pos + copy_ll]);
            }
            out_cur += copy_ll;
            lit_pos += copy_ll;
            if out_cur == target_len {
                break;
            }
        }

        let ml_nib = usize::from(tok & 0x0F);
        let mut ml = ml_nib + MIN_MATCH;
        if ml_nib == 15 {
            ml = ml
                .checked_add(read_ext(extra_ml, &mut eml_pos)?)
                .ok_or_else(|| vortex_error::vortex_err!("ElemLZ match length overflow"))?;
        }

        let off = decode_offset(
            off_kinds,
            off_bytes,
            &mut match_idx,
            &mut off_pos,
            &mut rep1,
        )?;
        vortex_ensure!(
            off >= 1 && off <= out_cur,
            "ElemLZ invalid match offset {off} at output position {out_cur}"
        );

        let copy_ml = ml.min(target_len - out_cur);
        if off == 1 {
            let v = dst[out_cur - 1];
            dst[out_cur..out_cur + copy_ml].fill(v);
        } else if off >= copy_ml {
            let src = out_cur - off;
            dst.copy_within(src..src + copy_ml, out_cur);
        } else {
            // Overlapping periodic copy via doubling `copy_within` (zero overlap per step).
            let src = out_cur - off;
            let mut copied = 0usize;
            let mut span = off;
            while copied < copy_ml {
                let chunk = span.min(copy_ml - copied);
                dst.copy_within(src..src + chunk, out_cur + copied);
                copied += chunk;
                span <<= 1;
            }
        }
        out_cur += copy_ml;

        if out_cur == target_len {
            break;
        }
    }

    if out_cur != target_len {
        vortex_bail!(
            "ElemLZ stream ended early: decoded {out_cur} elements, expected {target_len}"
        );
    }
    Ok(())
}

/// Homomorphically replays an element-aligned LZ77 stream directly onto a `BitBuffer`
/// (recovering exact boolean predicate results across all lookback chains and RLE runs).
pub fn replay_elem_lz_bits(
    lit_bits: &BitBuffer,
    seqs: &SequenceBuffers<'_>,
    offset: usize,
    len: usize,
) -> VortexResult<BitBuffer> {
    if len == 0 {
        return Ok(BitBuffer::empty());
    }
    let target_len = offset
        .checked_add(len)
        .ok_or_else(|| vortex_error::vortex_err!("ElemLZ slice offset + len overflow"))?;

    let mut out = BitBufferMut::with_capacity(target_len);
    let mut lit_pos = 0usize;
    let mut ell_pos = 0usize;
    let mut eml_pos = 0usize;
    let mut match_idx = 0usize;
    let mut off_pos = 0usize;
    let mut rep1 = 0usize;

    for &tok in seqs.tokens {
        let mut ll = usize::from(tok >> 4);
        if ll == 15 {
            ll = ll
                .checked_add(read_ext(seqs.extra_ll, &mut ell_pos)?)
                .ok_or_else(|| vortex_error::vortex_err!("ElemLZ literal length overflow"))?;
        }
        if ll > 0 {
            let remaining = target_len - out.len();
            let copy_ll = ll.min(remaining);
            vortex_ensure!(
                lit_pos + copy_ll <= lit_bits.len(),
                "ElemLZ literal bitmap out of bounds: need {}, have {}",
                lit_pos + copy_ll,
                lit_bits.len()
            );
            out.append_buffer(&lit_bits.slice(lit_pos..lit_pos + copy_ll));
            lit_pos += copy_ll;
        }
        if out.len() == target_len {
            break;
        }

        let ml_nib = usize::from(tok & 0x0F);
        let mut ml = ml_nib + MIN_MATCH;
        if ml_nib == 15 {
            ml = ml
                .checked_add(read_ext(seqs.extra_ml, &mut eml_pos)?)
                .ok_or_else(|| vortex_error::vortex_err!("ElemLZ match length overflow"))?;
        }

        let off = decode_offset(
            seqs.off_kinds,
            seqs.off_bytes,
            &mut match_idx,
            &mut off_pos,
            &mut rep1,
        )?;
        vortex_ensure!(
            off >= 1 && off <= out.len(),
            "ElemLZ invalid match offset {off} at bitmap position {}",
            out.len()
        );

        let copy_ml = ml.min(target_len - out.len());
        if off == 1 {
            let v = out.value(out.len() - 1);
            out.append_n(v, copy_ml);
        } else {
            for _ in 0..copy_ml {
                let v = out.value(out.len() - off);
                out.append(v);
            }
        }

        if out.len() == target_len {
            break;
        }
    }

    if out.len() != target_len {
        vortex_bail!(
            "ElemLZ stream ended early during bool replay: decoded {} bits, expected {target_len}",
            out.len()
        );
    }

    let frozen = out.freeze();
    Ok(if offset == 0 {
        frozen
    } else {
        frozen.slice(offset..target_len)
    })
}
