// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! SIMD compress kernels for fixed-width filtering.
//!
//! Architecture-specific kernels compact selected lanes a mask word at a time. Full-width stores
//! may write trailing garbage, so out-of-place outputs reserve one vector of slack and in-place
//! kernels never store beyond the source chunk already loaded.
//!
//! The table is the complete SIMD eligibility map after cached representations have declined the
//! mask. `d` is mask density; every entry also requires `len >= 64`. A dash means that no SIMD
//! kernel exists for that width.
//!
//! | Target features         | 1 byte       | 2 bytes      | 4 bytes     | 8 bytes            |
//! | ----------------------- | ------------ | ------------ | ----------- | ------------------ |
//! | x86 AVX-512 VBMI2       | `d >= 0.00`  | `d >= 0.15`  | `d >= 0.25` | `d >= 0.30`        |
//! | x86 AVX-512F (no VBMI2) | `d >= 0.15`* | `d >= 0.25`* | `d >= 0.25` | `d >= 0.30`        |
//! | x86 AVX2                | `d >= 0.15`  | `d >= 0.25`  | `d >= 0.25` | `d >= 0.45`        |
//! | aarch64 NEON            | `d >= 0.15`  | `d >= 0.15`  | `d >= 0.30` | `0.50 <= d < 0.80` |
//! | other                   | —            | —            | —           | —                  |
//!
//! \* The 1- and 2-byte fallbacks require AVX2.
//!
//! On x86, the widest available kernel is considered first for each width. When no entry matches,
//! control returns to [`filter`](super) for scalar selection.

use std::mem::MaybeUninit;
use std::ptr;

use super::bits::MaskBits;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod generic;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86;

const MIN_LEN: usize = 64;

/// The number of bytes that an out-of-place kernel can store past the last element it writes.
pub(super) const SLACK_BYTES: usize = 64;

/// Number of slack elements that an out-of-place SIMD kernel can store past the last element it
/// writes, or `0` when no SIMD kernel exists for `T`.
pub(super) const fn slack_elems<T>() -> usize {
    match size_of::<T>() {
        1 | 2 | 4 | 8 => SLACK_BYTES / size_of::<T>(),
        _ => 0,
    }
}

/// `dst == src` for in-place kernels.
type Kernel = unsafe fn(*const u8, *mut u8, MaskBits<'_>) -> usize;

/// Compact the elements of `src` selected by `bits` to `dst` with a SIMD kernel, if one applies
/// at `density`, and return the number of elements written.
///
/// Returns `None` when the caller should use a scalar strategy.
///
/// # Safety
///
/// `bits` must select only elements of `src`, and `dst` must hold every selected element plus
/// [`slack_elems::<T>()`](slack_elems).
#[inline]
pub(super) unsafe fn compress<T: Copy>(
    src: &[T],
    bits: MaskBits<'_>,
    density: f64,
    dst: &mut [MaybeUninit<T>],
) -> Option<usize> {
    let kernel = select_kernel::<T, false>(src.len(), density)?;

    // SAFETY: `select_kernel` probed the kernel's target features, `bits` selects only elements
    // of `src`, and `dst` has room for every selected element plus a full vector of slack, so
    // each unmasked store stays in bounds.
    Some(unsafe { kernel(src.as_ptr().cast(), dst.as_mut_ptr().cast(), bits) })
}

/// In-place variant of [`compress`]: compact the selected elements to the front of `values` and
/// return the new length, if a SIMD kernel applies at `density`.
///
/// # Safety
///
/// `bits` must select only elements of `values`.
pub(super) unsafe fn compress_in_place<T: Copy>(
    values: &mut [T],
    bits: MaskBits<'_>,
    density: f64,
) -> Option<usize> {
    let kernel = select_kernel::<T, true>(values.len(), density)?;

    let dst = values.as_mut_ptr().cast::<u8>();
    // SAFETY: `select_kernel` probed the kernel's target features; the in-place instantiation
    // compacts forward (stores never pass the positions it has already read) and keeps partial
    // tail chunks off the full-width store path, so all accesses stay inside `values`.
    Some(unsafe { kernel(dst.cast_const(), dst, bits) })
}

/// Choose the widest profitable kernel available for `T` to filter `len` elements at `density`.
fn select_kernel<T, const IN_PLACE: bool>(len: usize, density: f64) -> Option<Kernel> {
    if len < MIN_LEN {
        return None;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86::select_kernel::<T, IN_PLACE>(density)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon::select_kernel::<T, IN_PLACE>(density)
    }
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), miri))]
    {
        let _ = density;
        None
    }
}

/// Build byte-shuffle rows that gather selected lanes to the front of a vector.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[expect(
    clippy::cast_possible_truncation,
    reason = "byte indices are bounded by the 8- or 16-byte table width"
)]
const fn compress_lut<const ROWS: usize, const BYTES: usize>(
    lanes: usize,
    elem_size: usize,
) -> [[u8; BYTES]; ROWS] {
    assert!(ROWS == 1 << lanes);
    assert!(lanes * elem_size <= BYTES);

    let mut lut = [[0u8; BYTES]; ROWS];
    let mut m = 0;
    while m < ROWS {
        let mut out_lane = 0;
        let mut lane = 0;
        while lane < lanes {
            if m & (1 << lane) != 0 {
                let mut byte = 0;
                while byte < elem_size {
                    lut[m][out_lane * elem_size + byte] = (lane * elem_size + byte) as u8;
                    byte += 1;
                }
                out_lane += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    lut
}

/// Compact a partial vector without reading past the source.
///
/// # Safety
///
/// The pointer contract of [`compress`] / [`compress_in_place`] must hold,
/// and `bits` must only select elements that are in bounds.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn compress_tail<const IN_PLACE: bool>(
    src: *const u8,
    dst: *mut u8,
    mut bits: u64,
    base: usize,
    mut write_pos: usize,
    elem_size: usize,
) -> usize {
    while bits != 0 {
        let index = base + bits.trailing_zeros() as usize;
        // SAFETY: `index` is in bounds per the contract above and stable compaction guarantees
        // `write_pos <= index`.
        unsafe { bulk_copy::<IN_PLACE>(src, dst, index, 1, write_pos, elem_size) };
        write_pos += 1;
        bits &= bits - 1;
    }
    write_pos
}

/// Copy `word_len` elements of `elem_size` bytes for a fully-set mask word.
///
/// # Safety
///
/// `word_len` source elements starting at `word_start` must be in bounds. Out-of-place, `dst`
/// must not overlap `src` and must have room at `write_pos`; in-place, forward compaction must
/// guarantee `write_pos <= word_start`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn bulk_copy<const IN_PLACE: bool>(
    src: *const u8,
    dst: *mut u8,
    word_start: usize,
    word_len: usize,
    write_pos: usize,
    elem_size: usize,
) {
    // SAFETY: offsets are in bounds per the contract above.
    let src_bytes = unsafe { src.add(word_start * elem_size) };
    // SAFETY: see above.
    let dst_bytes = unsafe { dst.add(write_pos * elem_size) };
    if IN_PLACE {
        if write_pos != word_start {
            // SAFETY: source and destination may overlap while compacting forward.
            unsafe { ptr::copy(src_bytes, dst_bytes, word_len * elem_size) };
        }
    } else {
        // SAFETY: out-of-place buffers are disjoint allocations.
        unsafe { ptr::copy_nonoverlapping(src_bytes, dst_bytes, word_len * elem_size) };
    }
}
