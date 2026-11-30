// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Scalar bottom-up wavelet-tree merge, flat-subtree unpack/pack, popcount, and top-down encoder
//! partition kernels.
//!
//! SIMD decode and encode specializations live in follow-up modules behind these same entrypoints.

#![expect(clippy::cast_possible_truncation)]

/// Trailing readable slack bytes reserved behind child merge buffers so vector loads in SIMD
/// follow-ups never read out of bounds.
pub(crate) const MERGE_OVERREAD: usize = 16;

#[repr(align(16))]
struct AlignedU8Table8([[u8; 8]; 256]);

/// Expands 1 byte (`8` bits) into `8` mask bytes (`0xFF` if bit is `1`, `0x00` if `0`).
static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Precomputed byte popcount table (`0..=8`).
static POPCNT8: [u8; 256] = build_popcnt8();

const fn build_merge_bits_tab() -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            tab[mask][bit] = if ((mask >> bit) & 1) != 0 { 0xFF } else { 0x00 };
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

const fn build_popcnt8() -> [u8; 256] {
    let mut tab = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        tab[mask] = (mask as u8).count_ones() as u8;
        mask += 1;
    }
    tab
}

/// Counts set bits in the first `k` bits of `bm`.
#[inline]
pub(crate) fn popcount_bits(bm: &[u8], k: usize) -> usize {
    popcount_bits_scalar(bm, k)
}

#[inline]
pub(crate) fn popcount_bits_scalar(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let rem_bits = k & 7;
    let mut sum = 0usize;
    let (u64_chunks, tail) = bm[..full_bytes].as_chunks::<8>();
    for &chunk in u64_chunks {
        sum += u64::from_le_bytes(chunk).count_ones() as usize;
    }
    for &byte in tail {
        sum += usize::from(POPCNT8[usize::from(byte)]);
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_vec_vec_tail_raw(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    l_base: *const u8,
    mut lc: usize,
    r_base: *const u8,
    mut rc: usize,
    out_ptr: *mut u8,
) {
    while idx < k {
        let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        if bit != 0 {
            // SAFETY: Caller guarantees `rc < r_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *r_base.add(rc) };
            rc += 1;
        } else {
            // SAFETY: Caller guarantees `lc < l_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *l_base.add(lc) };
            lc += 1;
        }
        idx += 1;
    }
}

/// In-place 2-way merge where `left` resides at `buf[k_right..]` (`k_right == popcount(bm, k)`)
/// and `right` is a separate buffer, writing the merged `k` symbols to `buf[..k]`.
///
/// # Safety
/// - `k_right` must equal `popcount_bits(bm, k)` so the merge consumes exactly `k_right` bytes
///   from `right` and `k - k_right` bytes from `buf[k_right..]`, and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_vec_in_place_left(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k && right.len() >= k_right,
        "in-place left buffer too short"
    );
    debug_assert_eq!(k_right, popcount_bits(bm, k));
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_right == popcount(bm, k)`; `right.len() >= k_right` and
    // `l_base` is derived from `out_ptr` at offset `k_right`, so at every step
    // `k_right + lc >= idx` and writes to `out_ptr[..idx]` never overtake reads from `l_base`.
    unsafe {
        let l_base = out_ptr.add(k_right).cast_const();
        merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, right.as_ptr(), 0, out_ptr);
    }
}

/// In-place 2-way merge where `right` resides at `buf[k_left..]` (`k_left == k - popcount(bm, k)`)
/// and `left` is a separate buffer, writing the merged `k` symbols to `buf[..k]`.
///
/// # Safety
/// - `k_left` must equal `k - popcount_bits(bm, k)` so the merge consumes exactly `k_left` bytes
///   from `left` and `k - k_left` bytes from `buf[k_left..]`, and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_vec_in_place_right(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k && left.len() >= k_left,
        "in-place right buffer too short"
    );
    debug_assert_eq!(k_left, k - popcount_bits(bm, k));
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_left == k - popcount(bm, k)`; `left.len() >= k_left` and
    // `r_base` is derived from `out_ptr` at offset `k_left`, so at every step
    // `k_left + rc >= idx` and writes to `out_ptr[..idx]` never overtake reads from `r_base`.
    unsafe {
        let r_base = out_ptr.add(k_left).cast_const();
        merge_vec_vec_tail_raw(bm, 0, k, left.as_ptr(), 0, r_base, 0, out_ptr);
    }
}

#[inline]
unsafe fn merge_cst_side_tail_raw<const INVERT: bool>(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    mut vc: usize,
    out_ptr: *mut u8,
) {
    while idx < k {
        let bit = ((bm[idx >> 3] >> (idx & 7)) & 1) != 0;
        let take_vec = bit ^ INVERT;
        if take_vec {
            // SAFETY: Caller guarantees `vc < v_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *v_base.add(vc) };
            vc += 1;
        } else {
            // SAFETY: Caller guarantees `idx < k`.
            unsafe { *out_ptr.add(idx) = cst_sym };
        }
        idx += 1;
    }
}

/// In-place `merge_cst_vec` where `right` resides at `buf[k_left..]` (`k_left == k - k_right`).
///
/// # Safety
/// - `k_left` must equal `k - popcount_bits(bm, k)` so the merge consumes exactly `k - k_left`
///   bytes from `buf[k_left..]` and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_cst_vec_in_place(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    k_left: usize,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k,
        "in-place cst_vec buffer too short"
    );
    debug_assert_eq!(k_left, k - popcount_bits(bm, k));
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_left == k - popcount(bm, k)`; `v_base` is derived from
    // `out_ptr` at offset `k_left` so `k_left + rc >= idx`.
    unsafe {
        let v_base = out_ptr.add(k_left).cast_const();
        merge_cst_side_tail_raw::<false>(bm, 0, k, left_sym, v_base, 0, out_ptr);
    }
}

/// In-place `merge_vec_cst` where `left` resides at `buf[k_right..]`.
///
/// # Safety
/// - `k_right` must equal `popcount_bits(bm, k)` so the merge consumes exactly `k - k_right`
///   bytes from `buf[k_right..]` and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_cst_in_place(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right_sym: u8,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k,
        "in-place vec_cst buffer too short"
    );
    debug_assert_eq!(k_right, popcount_bits(bm, k));
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_right == popcount(bm, k)`; `v_base` is derived from
    // `out_ptr` at offset `k_right` so `k_right + lc >= idx`.
    unsafe {
        let v_base = out_ptr.add(k_right).cast_const();
        merge_cst_side_tail_raw::<true>(bm, 0, k, right_sym, v_base, 0, out_ptr);
    }
}

/// Bottom-up merge where both children are leaf symbols (`0 -> left_sym`, `1 -> right_sym`).
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out: &mut [u8]) {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    merge_cst_cst_scalar(bm, k, left_sym, right_sym, out);
}

#[inline]
pub(crate) fn merge_cst_cst_scalar(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    let delta = left_sym ^ right_sym;
    let mut pos = 0usize;
    while pos + 8 <= k {
        let row = MERGE_BITS_TAB.0[usize::from(bm[pos >> 3])];
        for bit in 0..8 {
            out[pos + bit] = left_sym ^ (delta & row[bit]);
        }
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos] = if mb != 0 { right_sym } else { left_sym };
        pos += 1;
    }
}

/// Unpacks `n` packed `d`-bit codes (`d in 2..=6`) from `packed` through `c2s[0..(1<<d)]` into `out[..n]`.
#[inline]
pub(crate) fn unpack_flat_codes(d: u8, n: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    let out = &mut out[..n];
    debug_assert!((2..=6).contains(&d));
    unpack_flat_tail_scalar(usize::from(d), 0, n, packed, c2s, out);
}

#[inline]
fn unpack_flat_tail_scalar(
    depth: usize,
    mut idx: usize,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    match depth {
        2 => {
            while idx + 4 <= len {
                let byte = packed[idx >> 2];
                out[idx] = c2s[usize::from(byte & 3)];
                out[idx + 1] = c2s[usize::from((byte >> 2) & 3)];
                out[idx + 2] = c2s[usize::from((byte >> 4) & 3)];
                out[idx + 3] = c2s[usize::from((byte >> 6) & 3)];
                idx += 4;
            }
            if idx < len {
                let byte = packed[idx >> 2];
                for rem in 0..(len - idx) {
                    out[idx + rem] = c2s[usize::from((byte >> (rem * 2)) & 3)];
                }
            }
        }
        4 => {
            while idx + 2 <= len {
                let byte = packed[idx >> 1];
                out[idx] = c2s[usize::from(byte & 0x0F)];
                out[idx + 1] = c2s[usize::from(byte >> 4)];
                idx += 2;
            }
            if idx < len {
                out[idx] = c2s[usize::from(packed[idx >> 1] & 0x0F)];
            }
        }
        _ => {
            let mask = (1u64 << depth) - 1;
            while idx + 8 <= len && ((idx * depth) >> 3) + 8 <= packed.len() {
                let bp = idx * depth;
                let byte_off = bp >> 3;
                let chunk: [u8; 8] = [
                    packed[byte_off],
                    packed[byte_off + 1],
                    packed[byte_off + 2],
                    packed[byte_off + 3],
                    packed[byte_off + 4],
                    packed[byte_off + 5],
                    packed[byte_off + 6],
                    packed[byte_off + 7],
                ];
                let word = u64::from_le_bytes(chunk) >> (bp & 7);
                for slot in 0..8 {
                    let code = ((word >> (slot * depth)) & mask) as usize;
                    out[idx + slot] = c2s[code];
                }
                idx += 8;
            }
            let mask32 = mask as u32;
            while idx < len {
                let bp = idx * depth;
                let byte_idx = bp >> 3;
                let bit_off = bp & 7;
                let mut val = u32::from(packed[byte_idx]);
                if bit_off + depth > 8 && byte_idx + 1 < packed.len() {
                    val |= u32::from(packed[byte_idx + 1]) << 8;
                }
                if bit_off + depth > 16 && byte_idx + 2 < packed.len() {
                    val |= u32::from(packed[byte_idx + 2]) << 16;
                }
                out[idx] = c2s[((val >> bit_off) & mask32) as usize];
                idx += 1;
            }
        }
    }
}

/// Top-down partition for encoder: splits `ranks[..n]` by `rank >= pivot_rank`, writing the
/// `ceil(n/8)`-byte bitmap into `bm_out`, left ranks (`< pivot_rank`) into `left_out`, and right
/// ranks (`>= pivot_rank`) into `right_out`. Returns `k_right`.
#[inline]
pub(crate) fn partition_ranks_by_pivot(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    partition_ranks_scalar(ranks, pivot_rank, bm_out, left_out, right_out)
}

#[inline]
pub(crate) fn partition_ranks_scalar(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let nbytes = len.div_ceil(8);
    bm_out[..nbytes].fill(0);
    let mut lc = 0usize;
    let mut rc = 0usize;
    for (idx, &rank) in ranks.iter().enumerate() {
        if rank >= pivot_rank {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            right_out[rc] = rank;
            rc += 1;
        } else {
            left_out[lc] = rank;
            lc += 1;
        }
    }
    rc
}

/// Packs `n` codes (`ranks[i] - base_rank`, each in `0..(1 << depth)`) into `ceil(n * depth / 8)` bytes.
pub(crate) fn pack_flat_codes(depth: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    debug_assert!((2..=6).contains(&depth));
    debug_assert!(
        ranks
            .iter()
            .all(|&r| r.wrapping_sub(base_rank) < (1u8 << depth)),
        "pack_flat_codes rank out of range for depth={depth}, base_rank={base_rank}"
    );
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    dst.resize(start_len + nbytes, 0);
    pack_flat_codes_tail_scalar(depth, ranks, 0, base_rank, &mut dst[start_len..]);
}

#[inline]
fn pack_flat_codes_tail_scalar(
    depth: u8,
    ranks: &[u8],
    start: usize,
    base_rank: u8,
    out: &mut [u8],
) {
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    let mut byte_idx = bit_pos >> 3;
    let mut bits = bit_pos & 7;
    let mut acc = if bits > 0 {
        u64::from(out[byte_idx]) & ((1u64 << bits) - 1)
    } else {
        0u64
    };
    let code_mask = (1u64 << depth_usize) - 1;
    for &rank in &ranks[start..len] {
        let code = u64::from(rank.wrapping_sub(base_rank)) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            out[byte_idx] = acc as u8;
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        out[byte_idx] = acc as u8;
    }
}
