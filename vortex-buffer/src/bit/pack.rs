// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Kernels for packing boolean values into bitmap words.
//!
//! `collect_bool` materializes each full 64-bit chunk as a `[bool; 64]` (a loop the
//! auto-vectorizer turns into vector stores for simple predicates) and then packs the 64 bytes
//! into a single `u64` with a byte→bit kernel:
//!
//! - x86-64 AVX-512BW: one byte comparison produces the full 64-bit mask.
//! - x86-64 AVX2: two `vpmovmskb` halves.
//! - x86-64 SSE2 (baseline): four `pmovmskb` quarters.
//! - aarch64 NEON (baseline): per-lane `ushl` by the bit position, then an `addp` reduction tree.
//! - elsewhere (and under Miri): a branch-free SWAR multiply.
//!
//! On x86-64 the default uses the widest pack kernel enabled for the build, so LLVM can
//! inline it into the predicate loop. [`collect_bool_words_multiversioned`] checks CPU
//! features once per slice and runs the entire loop with the selected instruction set.
//!
//! The bit-at-a-time loop lives on as [`collect_bool_word_scalar`], the reference implementation
//! for tests and benchmarks. The word loop packs its tail chunk with [`collect_bool_word_tail`],
//! its own copy of that loop.

/// Packs up to 64 boolean values into a little-endian `u64` word one bit at a time.
///
/// This is the scalar reference implementation behind
/// [`collect_bool_word`](crate::bit::collect_bool_word); prefer calling that entry point, which
/// takes the SIMD fast path for full 64-bit words.
#[inline]
pub fn collect_bool_word_scalar<F>(len: usize, mut f: F) -> u64
where
    F: FnMut(usize) -> bool,
{
    assert!(len <= 64, "cannot pack {len} bits into a u64 word");

    let mut packed = 0;
    for bit_idx in 0..len {
        packed |= (f(bit_idx) as u64) << bit_idx;
    }
    packed
}

/// Keeps the predicate and pack operation together in the caller.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn collect_bool_words_inline<F>(words: &mut [u64], len: usize, f: F)
where
    F: FnMut(usize) -> bool,
{
    collect_bool_words_dispatch::<false, _>(words, len, f)
}

/// Packs `len` booleans with a fill-and-pack loop specialized for the current CPU.
/// Each index in `0..len` is passed to `f` exactly once, in ascending order.
///
/// Use this for cheap predicates such as a bounds-check-free slice gather. An expensive
/// predicate can benefit more from inlining into its caller via [`crate::bit::collect_bool_words`].
///
/// # Panics
///
/// Panics if `words` holds fewer than `len.div_ceil(64)` entries.
#[inline]
pub fn collect_bool_words_multiversioned<F>(words: &mut [u64], len: usize, f: F)
where
    F: FnMut(usize) -> bool,
{
    let num_words = len.div_ceil(64);
    assert!(
        words.len() >= num_words,
        "words slice has {} entries, need at least {num_words}",
        words.len(),
    );
    collect_bool_words_dispatch::<true, _>(words, len, f)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn collect_bool_words_dispatch<const SPECIALIZE_LOOP: bool, F: FnMut(usize) -> bool>(
    words: &mut [u64],
    len: usize,
    f: F,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if !SPECIALIZE_LOOP {
        return collect_bool_words_with(words, len, f, pack_bool_word_inline);
    }

    // Keep a single copy of the scalar tail in the NEON loop. Duplicating it before dispatch
    // also duplicates the predicate and slows dense Boolean row evaluation.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON was detected above.
        unsafe {
            if SPECIALIZE_LOOP && len >= 64 {
                return collect_bool_words_neon(words, len, f);
            }
            return collect_bool_words_with(words, len, f, |b| pack_bool_word_neon(b));
        }
    }

    if len < 64 {
        if len != 0 {
            words[0] = collect_bool_word_tail(len, f);
        }
        return;
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            // SAFETY: both required AVX-512 features were detected above.
            return unsafe { collect_bool_words_avx512(words, len, f) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected above.
            return unsafe { collect_bool_words_avx2(words, len, f) };
        }
        if is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 was detected above.
            return unsafe { collect_bool_words_sse2(words, len, f) };
        }
    }
    collect_bool_words_with(words, len, f, pack_bool_word_swar)
}

/// Shared word loop: materialize each full 64-bit chunk as a `[bool; 64]` and pack it with
/// `pack`; the tail chunk goes through the scalar loop.
///
/// Marked `#[inline(always)]` so each `#[target_feature]` wrapper gets its own fully-inlined
/// copy compiled with that feature set.
#[allow(clippy::inline_always)]
#[inline(always)]
fn collect_bool_words_with<F, P>(words: &mut [u64], len: usize, mut f: F, pack: P)
where
    F: FnMut(usize) -> bool,
    P: Fn(&[bool; 64]) -> u64,
{
    let full = len / 64;
    let remainder = len % 64;

    for (word_idx, word) in words[..full].iter_mut().enumerate() {
        let offset = word_idx * 64;
        let mut bools = [false; 64];
        for (bit_idx, b) in bools.iter_mut().enumerate() {
            *b = f(offset + bit_idx);
        }
        *word = pack(&bools);
    }

    if remainder != 0 {
        let offset = full * 64;
        words[full] = collect_bool_word_tail(remainder, |bit_idx| f(offset + bit_idx));
    }
}

/// Tail chunk of [`collect_bool_words_with`]: a copy of [`collect_bool_word_scalar`] that always
/// inlines. `len` **must** be at most 64.
///
/// The word loop must keep the borrowed callback inline. An out-of-line tail lets the callback
/// state escape, and the full words packed by the same loop then fail to vectorize.
/// [`collect_bool_word_scalar`] stays an ordinary `#[inline]` function so that this constraint does
/// not reach its public callers, which include the scalar benchmark baselines.
#[expect(clippy::inline_always)]
#[inline(always)]
fn collect_bool_word_tail<F>(len: usize, mut f: F) -> u64
where
    F: FnMut(usize) -> bool,
{
    debug_assert!(len <= 64, "cannot pack {len} bits into a u64 word");

    let mut packed = 0;
    for bit_idx in 0..len {
        packed |= (f(bit_idx) as u64) << bit_idx;
    }
    packed
}

/// SSE2 copy of the [`collect_bool_words`](crate::bit::collect_bool_words) word loop.
///
/// `words` must hold at least `len.div_ceil(64)` entries and `f` is invoked with `0..len`.
///
/// # Safety
///
/// The caller must ensure the CPU supports SSE2 (always true on x86-64).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
pub unsafe fn collect_bool_words_sse2<F: FnMut(usize) -> bool>(
    words: &mut [u64],
    len: usize,
    f: F,
) {
    // SAFETY: the caller guarantees SSE2 support.
    collect_bool_words_with(words, len, f, |bools| unsafe { pack_bool_word_sse2(bools) })
}

/// AVX2 copy of the [`collect_bool_words`](crate::bit::collect_bool_words) word loop.
///
/// `words` must hold at least `len.div_ceil(64)` entries and `f` is invoked with `0..len`.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn collect_bool_words_avx2<F: FnMut(usize) -> bool>(
    words: &mut [u64],
    len: usize,
    f: F,
) {
    // SAFETY: the caller guarantees AVX2 support.
    collect_bool_words_with(words, len, f, |bools| unsafe { pack_bool_word_avx2(bools) })
}

/// AVX-512BW copy of the [`collect_bool_words`](crate::bit::collect_bool_words) word loop.
///
/// `words` must hold at least `len.div_ceil(64)` entries and `f` is invoked with `0..len`.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F and AVX-512BW.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn collect_bool_words_avx512<F: FnMut(usize) -> bool>(
    words: &mut [u64],
    len: usize,
    f: F,
) {
    // SAFETY: the caller guarantees AVX-512F and AVX-512BW support.
    collect_bool_words_with(words, len, f, |bools| unsafe {
        pack_bool_word_avx512(bools)
    })
}

/// NEON copy of the [`collect_bool_words`](crate::bit::collect_bool_words) word loop.
///
/// `words` must hold at least `len.div_ceil(64)` entries and `f` is invoked with `0..len`.
///
/// # Safety
///
/// The caller must ensure the CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn collect_bool_words_neon<F: FnMut(usize) -> bool>(
    words: &mut [u64],
    len: usize,
    f: F,
) {
    // SAFETY: the caller guarantees NEON support.
    collect_bool_words_with(words, len, f, |bools| unsafe { pack_bool_word_neon(bools) })
}

/// Portable branch-free byte→bit pack kernel, used when no SIMD kernel is available.
///
/// Reads the bools eight at a time as a `u64` and gathers the eight `0x00`/`0x01` bytes into
/// eight contiguous bits with a single multiply: byte `i` contributes `2^(8i)`, and the magic
/// constant `0x0102_0408_1020_4080 = Σ 2^(56-7i)` shifts each contribution to bit `56 + i`
/// without any cross-term collisions, so the mask falls out of the top byte of the product.
#[inline]
pub fn pack_bool_word_swar(bools: &[bool; 64]) -> u64 {
    const MAGIC: u64 = 0x0102_0408_1020_4080;

    let (chunks, rest) = bools.as_chunks::<8>();
    debug_assert!(rest.is_empty());

    let mut packed = 0u64;
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let word = u64::from_le_bytes(chunk.map(|b| b as u8));
        packed |= (word.wrapping_mul(MAGIC) >> 56) << (8 * chunk_idx);
    }
    packed
}

/// A packer requiring extra target features cannot inline, forcing the predicate loop to
/// materialize 64 booleans for each call. Select only from features enabled for this build.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[expect(clippy::inline_always)]
#[inline(always)]
fn pack_bool_word_inline(bools: &[bool; 64]) -> u64 {
    // SAFETY: each SIMD branch requires its kernel's target features at compile time.
    unsafe {
        if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw")) {
            pack_bool_word_avx512(bools)
        } else if cfg!(target_feature = "avx2") {
            pack_bool_word_avx2(bools)
        } else if cfg!(target_feature = "sse2") {
            pack_bool_word_sse2(bools)
        } else {
            pack_bool_word_swar(bools)
        }
    }
}

/// SSE2 byte→bit pack kernel: four 16-byte comparisons and `pmovmskb` rounds.
///
/// # Safety
///
/// The caller must ensure the CPU supports SSE2 (always true on x86-64).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "the SIMD load accepts unaligned addresses"
)]
pub unsafe fn pack_bool_word_sse2(bools: &[bool; 64]) -> u64 {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_cmpgt_epi8;
    use std::arch::x86_64::_mm_movemask_epi8;
    use std::arch::x86_64::_mm_setzero_si128;

    // SAFETY: the four vectors cover exactly the 64 initialized bytes and accept any bit pattern.
    let [first, second, third, fourth] =
        unsafe { bools.as_ptr().cast::<[__m128i; 4]>().read_unaligned() };
    // Boolean bytes are 0 or 1, so a signed comparison against zero selects true lanes.
    let mask = |chunk| _mm_movemask_epi8(_mm_cmpgt_epi8(chunk, _mm_setzero_si128())) as u32;
    let lo = mask(first) | (mask(second) << 16);
    let hi = mask(third) | (mask(fourth) << 16);
    u64::from(lo) | (u64::from(hi) << 32)
}

/// AVX2 byte→bit pack kernel: two 32-byte comparisons and `vpmovmskb` rounds.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "the SIMD load accepts unaligned addresses"
)]
pub unsafe fn pack_bool_word_avx2(bools: &[bool; 64]) -> u64 {
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm256_cmpgt_epi8;
    use std::arch::x86_64::_mm256_movemask_epi8;
    use std::arch::x86_64::_mm256_setzero_si256;

    // SAFETY: both vectors fit within the 64 initialized bytes and accept any bit pattern.
    let [lo, hi] = unsafe { bools.as_ptr().cast::<[__m256i; 2]>().read_unaligned() };
    let zero = _mm256_setzero_si256();
    let lo_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(lo, zero)) as u32;
    let hi_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(hi, zero)) as u32;
    u64::from(lo_mask) | (u64::from(hi_mask) << 32)
}

/// AVX-512BW byte→bit pack kernel: a single 64-byte comparison produces the whole word.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F and AVX-512BW.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "the SIMD load accepts unaligned addresses"
)]
pub unsafe fn pack_bool_word_avx512(bools: &[bool; 64]) -> u64 {
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm512_cmpgt_epi8_mask;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_setzero_si512;

    // SAFETY: the 64-byte load covers exactly the `[bool; 64]` array.
    let chunk = unsafe { _mm512_loadu_si512(bools.as_ptr().cast::<__m512i>()) };
    _mm512_cmpgt_epi8_mask(chunk, _mm512_setzero_si512())
}

/// NEON byte→bit pack kernel: shift each `0x00`/`0x01` byte left by its bit position
/// (`ushl`), then fold the four vectors into one `u64` with a pairwise-add (`addp`) tree.
///
/// # Safety
///
/// The caller must ensure the CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn pack_bool_word_neon(bools: &[bool; 64]) -> u64 {
    use std::arch::aarch64::vgetq_lane_u64;
    use std::arch::aarch64::vld1q_s8;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vpaddq_u8;
    use std::arch::aarch64::vreinterpretq_u64_u8;
    use std::arch::aarch64::vshlq_u8;

    const BIT_SHIFTS: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];

    let ptr = bools.as_ptr().cast::<u8>();
    // SAFETY: loading 16 constant bytes from `BIT_SHIFTS`; the four 16-byte data loads below are
    // all within the 64-byte array.
    unsafe {
        let shifts = vld1q_s8(BIT_SHIFTS.as_ptr());

        // Byte j of each vector becomes `bools[16v + j] << (j % 8)`.
        let m0 = vshlq_u8(vld1q_u8(ptr), shifts);
        let m1 = vshlq_u8(vld1q_u8(ptr.add(16)), shifts);
        let m2 = vshlq_u8(vld1q_u8(ptr.add(32)), shifts);
        let m3 = vshlq_u8(vld1q_u8(ptr.add(48)), shifts);

        // Three rounds of pairwise adds sum each group of 8 weighted bytes into one mask byte,
        // yielding the 8 mask bytes in order in the low half of the final vector.
        let sum01 = vpaddq_u8(m0, m1);
        let sum23 = vpaddq_u8(m2, m3);
        let sum = vpaddq_u8(sum01, sum23);
        let sum = vpaddq_u8(sum, sum);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(sum))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::collect_bool_word_scalar;
    use super::pack_bool_word_swar;

    fn patterns() -> Vec<[bool; 64]> {
        let mut patterns = vec![
            [false; 64],
            [true; 64],
            std::array::from_fn(|i| i % 2 == 0),
            std::array::from_fn(|i| i % 3 == 0),
            std::array::from_fn(|i| i < 32),
            std::array::from_fn(|i| i == 0 || i == 63),
        ];
        // A few deterministic pseudo-random patterns.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..8 {
            patterns.push(std::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) & 1 == 1
            }));
        }
        patterns
    }

    fn reference(bools: &[bool; 64]) -> u64 {
        collect_bool_word_scalar(64, |i| bools[i])
    }

    #[test]
    fn swar_matches_scalar() {
        for bools in patterns() {
            assert_eq!(pack_bool_word_swar(&bools), reference(&bools));
        }
    }

    #[test]
    fn dispatch_matches_scalar() {
        for bools in patterns() {
            assert_eq!(
                crate::bit::collect_bool_word(64, |i| bools[i]),
                reference(&bools)
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn sse2_matches_scalar() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        for bools in patterns() {
            // SAFETY: SSE2 was detected above.
            assert_eq!(
                unsafe { super::pack_bool_word_sse2(&bools) },
                reference(&bools)
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn avx2_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for bools in patterns() {
            // SAFETY: runtime detection guarantees AVX2.
            assert_eq!(
                unsafe { super::pack_bool_word_avx2(&bools) },
                reference(&bools)
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn avx512_matches_scalar() {
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")) {
            return;
        }
        for bools in patterns() {
            // SAFETY: runtime detection guarantees AVX-512F and AVX-512BW.
            assert_eq!(
                unsafe { super::pack_bool_word_avx512(&bools) },
                reference(&bools)
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn neon_matches_scalar() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        for bools in patterns() {
            // SAFETY: NEON was detected above.
            assert_eq!(
                unsafe { super::pack_bool_word_neon(&bools) },
                reference(&bools)
            );
        }
    }

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(63)]
    #[case(64)]
    #[case(65)]
    #[case(200)]
    fn collect_words_matches_scalar_in_order(#[case] len: usize) {
        let pattern = |i: usize| i.is_multiple_of(3) || i.is_multiple_of(7);
        let mut expected: Vec<_> = (0..len)
            .step_by(64)
            .map(|start| collect_bool_word_scalar((len - start).min(64), |i| pattern(start + i)))
            .collect();
        expected.push(u64::MAX); // The caller can supply a longer output slice.

        for multiversioned in [false, true] {
            let mut words = vec![u64::MAX; expected.len()];
            let mut next = 0;
            let predicate = |i| {
                assert_eq!(i, next);
                next += 1;
                pattern(i)
            };
            if multiversioned {
                super::collect_bool_words_multiversioned(&mut words, len, predicate);
            } else {
                crate::bit::collect_bool_words(&mut words, len, predicate);
            }
            assert_eq!(next, len);
            assert_eq!(words, expected);
        }
    }

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(5)]
    #[case(63)]
    #[case(64)]
    fn collect_bool_word_partial_lens_match(#[case] len: usize) {
        let expected = collect_bool_word_scalar(len, |i| i % 3 == 0);
        assert_eq!(crate::bit::collect_bool_word(len, |i| i % 3 == 0), expected);
    }
}
