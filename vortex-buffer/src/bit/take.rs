// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::TypeId;

use num_traits::AsPrimitive;
use num_traits::Zero;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;

use crate::BitBuffer;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::BitBufferMut;
use crate::BitBufferView;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::BufferAllocatorRef;
use crate::BufferMut;
use crate::bit::get_bit_unchecked;

// If you have less than a Linux memory page of bits, it pays to convert to a
// Vec
const COLLECT_TO_VEC: usize = 4096;

/// Select bits at indices into a new [`BitBuffer`], panicking if any valid index is out of bounds.
pub fn take_bits<I>(
    bits: BitBufferView<'_>,
    indices: &[I],
    validity: Option<BitBufferView<'_>>,
) -> BitBuffer
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    try_take_bits(bits, indices, validity).vortex_expect("take index out of bounds")
}

#[inline]
fn is_unsigned_type<I: 'static>() -> bool {
    let id = TypeId::of::<I>();
    id == TypeId::of::<u8>()
        || id == TypeId::of::<u16>()
        || id == TypeId::of::<u32>()
        || id == TypeId::of::<u64>()
        || id == TypeId::of::<usize>()
}

#[inline]
fn all_indices_in_bounds<I: 'static>(len: usize) -> bool {
    let id = TypeId::of::<I>();
    (id == TypeId::of::<u8>() && len > u8::MAX as usize)
        || (id == TypeId::of::<u16>() && len > u16::MAX as usize)
        || (id == TypeId::of::<u32>() && (len as u64) > u32::MAX as u64)
}

/// Select bits at indices into a new [`BitBuffer`], returning an error if any valid index is out
/// of bounds.
pub fn try_take_bits<I>(
    bits: BitBufferView<'_>,
    indices: &[I],
    validity: Option<BitBufferView<'_>>,
) -> VortexResult<BitBuffer>
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    if let Some(validity) = validity {
        vortex_ensure_eq!(
            validity.len(),
            indices.len(),
            "validity length must match indices length"
        );
    }

    if indices.is_empty() {
        return Ok(BitBuffer::new_unset(0));
    }

    if bits.is_empty() {
        if let Some(validity) = validity {
            vortex_ensure!(validity.true_count() == 0, "take index out of bounds");
            return Ok(BitBuffer::new_unset(indices.len()));
        }
        vortex_bail!("take index out of bounds");
    }

    let Some(validity) = validity else {
        // Iterating over indices here for a bounds check is faster than a per-element branch in
        // the `[]` operator, and must happen before the nearly-full/empty fast paths. Skip the
        // scan entirely when the unsigned index width cannot exceed `bits.len()`.
        if !all_indices_in_bounds::<I>(bits.len()) {
            if is_unsigned_type::<I>() {
                let max = if const { size_of::<I>() == 8 } {
                    let (chunks, remainder) = indices.as_chunks::<4>();
                    let mut max0 = I::zero();
                    let mut max1 = I::zero();
                    let mut max2 = I::zero();
                    let mut max3 = I::zero();
                    for &[v0, v1, v2, v3] in chunks {
                        max0 = max0.max(v0);
                        max1 = max1.max(v1);
                        max2 = max2.max(v2);
                        max3 = max3.max(v3);
                    }
                    let mut max = max0.max(max1).max(max2.max(max3));
                    for &val in remainder {
                        max = max.max(val);
                    }
                    max
                } else {
                    indices
                        .iter()
                        .copied()
                        .max()
                        .vortex_expect("indices is non-empty")
                };
                vortex_ensure!(
                    max.try_into().is_ok_and(|max| max < bits.len()),
                    "take index out of bounds"
                );
            } else {
                let first = indices[0];
                let (min, max) = indices
                    .iter()
                    .fold((first, first), |(lo, hi), &x| (lo.min(x), hi.max(x)));
                vortex_ensure!(
                    min >= I::zero() && max.try_into().is_ok_and(|max| max < bits.len()),
                    "take index out of bounds"
                );
            }
        }

        if let Some(taken) = try_take_nearly_constant(bits, indices, None)? {
            return Ok(taken);
        }
        return Ok(take_all_valid(bits, indices));
    };

    if let Some(taken) = try_take_nearly_constant(bits, indices, Some(validity))? {
        return Ok(taken);
    }

    take_nullable(bits, indices, validity)
}

/// Fast path for bitmaps that are all-zero, all-one, or differ at a single bit.
///
/// When `validity` is `None`, the caller has already verified every index is in bounds. When
/// `validity` is `Some`, valid indices are checked only when one of the fast paths triggers.
fn try_take_nearly_constant<I>(
    bits: BitBufferView<'_>,
    indices: &[I],
    validity: Option<BitBufferView<'_>>,
) -> VortexResult<Option<BitBuffer>>
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    if bits.len() > indices.len() * 64 {
        return Ok(None);
    }

    match bits.true_count() {
        0 => {
            if let Some(validity) = validity {
                validate_nullable_indices(indices, validity, bits.len())?;
            }
            Ok(Some(BitBuffer::new_unset(indices.len())))
        }
        count if count == bits.len() => {
            if let Some(validity) = validity {
                validate_nullable_indices(indices, validity, bits.len())?;
            }
            Ok(Some(BitBuffer::new_set(indices.len())))
        }
        1 => {
            if let Some(validity) = validity {
                validate_nullable_indices(indices, validity, bits.len())?;
            }
            let target = bits.select(0).vortex_expect("one set bit");
            Ok(Some(BitBuffer::collect_bool_multiversioned(
                indices.len(),
                |i| {
                    // SAFETY: we're already iterating over every index, a bound is excessive
                    unsafe { indices.get_unchecked(i) }.as_() == target
                },
            )))
        }
        count if count == bits.len() - 1 => {
            if let Some(validity) = validity {
                validate_nullable_indices(indices, validity, bits.len())?;
            }
            let target = first_unset(bits).vortex_expect("one unset bit");
            Ok(Some(BitBuffer::collect_bool_multiversioned(
                indices.len(),
                |i| {
                    // SAFETY: we're already iterating over every index, a bound is excessive
                    unsafe { indices.get_unchecked(i) }.as_() != target
                },
            )))
        }
        _ => Ok(None),
    }
}

fn validate_nullable_indices<I>(
    indices: &[I],
    validity: BitBufferView<'_>,
    len: usize,
) -> VortexResult<()>
where
    I: TryInto<usize> + Ord + Zero + Copy + 'static,
{
    if all_indices_in_bounds::<I>(len) {
        return Ok(());
    }
    for i in validity.set_indices() {
        // SAFETY: `validity.len() == indices.len()`.
        let idx = unsafe { *indices.get_unchecked(i) };
        vortex_ensure!(
            idx >= I::zero() && idx.try_into().is_ok_and(|u| u < len),
            "take index out of bounds"
        );
    }
    Ok(())
}

/// Takes the bits at `indices`, which the caller checked to be in bounds.
fn take_all_valid<I: AsPrimitive<usize>>(bits: BitBufferView<'_>, indices: &[I]) -> BitBuffer {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if let Some(taken) = lut::take(bits, indices) {
        return taken;
    }

    // On a small bitmap, the gather beats a byte per bit on CPUs with AVX-512, but not on CPUs
    // with only AVX2, such as Zen 3.
    #[cfg(target_arch = "x86_64")]
    if (bits.len() > COLLECT_TO_VEC || is_x86_feature_detected!("avx512f"))
        && let Some(taken) = gather(bits, indices, None)
            .vortex_expect("all-valid indices were already checked to be in bounds")
    {
        return taken;
    }

    if bits.len() <= COLLECT_TO_VEC {
        let bools = expand_bools(bits);
        return BitBuffer::collect_bool_multiversioned(indices.len(), |i| unsafe {
            // SAFETY: i is less than indices.len(), and the caller checked that every index is in
            // bounds.
            *bools.get_unchecked(indices.get_unchecked(i).as_())
        });
    }

    let ptr = bits.inner().as_ptr();
    let offset = bits.offset();
    BitBuffer::collect_bool_multiversioned(indices.len(), |i| unsafe {
        // SAFETY: i is less than indices.len(), and the caller checked that every index is in
        // bounds.
        get_bit_unchecked(ptr, offset + indices.get_unchecked(i).as_())
    })
}

/// Takes the bits at `indices` where `validity` is set. The other indices can hold any value.
fn take_nullable<I>(
    bits: BitBufferView<'_>,
    indices: &[I],
    validity: BitBufferView<'_>,
) -> VortexResult<BitBuffer>
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    #[cfg(target_arch = "x86_64")]
    if let Some(taken) = gather(bits, indices, Some(validity))? {
        return Ok(taken);
    }

    if bits.len() <= COLLECT_TO_VEC {
        let bools = expand_bools(bits);
        return take_with_validity(indices, validity, bits.len() - 1, |idx| unsafe {
            // SAFETY: we clamp index so it's never out of bounds
            *bools.get_unchecked(idx)
        });
    }

    let buf = bits.inner().as_ptr();
    let bits_offset = bits.offset();
    take_with_validity(indices, validity, bits.len() - 1, |idx| unsafe {
        // SAFETY: we clamp index so it's never out of bounds
        get_bit_unchecked(buf, bits_offset + idx)
    })
}

/// Gathers the bits with AVX2, or returns `None` if the CPU has no AVX2.
///
/// The gather's 32-bit loads can pass the end of a small bitmap's buffer, so a small bitmap is
/// copied into a padded table first, at most 520 bytes.
#[cfg(target_arch = "x86_64")]
fn gather<I: AsPrimitive<usize>>(
    bits: BitBufferView<'_>,
    indices: &[I],
    validity: Option<BitBufferView<'_>>,
) -> VortexResult<Option<BitBuffer>> {
    if bits.len() > COLLECT_TO_VEC {
        return avx2::take(bits, indices, validity);
    }

    let padded = padded_table::<{ COLLECT_TO_VEC / 8 + 8 }>(bits);
    avx2::take(BitBufferView::new(&padded, bits.len()), indices, validity)
}

#[inline]
fn index_to_usize_checked<I>(idx: I) -> usize
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    if const { size_of::<I>() > size_of::<usize>() } {
        if idx < I::zero() {
            usize::MAX
        } else {
            idx.try_into().unwrap_or(usize::MAX)
        }
    } else {
        // Signed types `<= usize` sign-extend negative values to `>= isize::MAX as usize`, which
        // always exceeds `max_index < bits.len() <= isize::MAX`.
        idx.as_()
    }
}

fn take_with_validity<I>(
    indices: &[I],
    validity: BitBufferView<'_>,
    max_index: usize,
    read: impl Fn(usize) -> bool,
) -> VortexResult<BitBuffer>
where
    I: AsPrimitive<usize> + TryInto<usize> + Ord + Zero,
{
    let total = indices.len();
    let groups = total / 8;

    let validity_bytes = validity.inner();
    let validity_offset = validity.offset();
    let validity_shift = validity_offset % 8;
    let validity_first_byte = validity_offset / 8;
    let has_non_byte_shift = usize::from(validity_shift != 0);

    let mut out = BufferMut::<u8>::with_capacity(total.div_ceil(8));
    if all_indices_in_bounds::<I>(max_index + 1) {
        for group in 0..groups {
            let byte = validity_first_byte + group;
            let next_byte = byte + has_non_byte_shift;
            // SAFETY: caller verified validity and indices length are equal
            let lo: u16 = unsafe { *validity_bytes.get_unchecked(byte) }.as_();
            let hi: u16 = unsafe { *validity_bytes.get_unchecked(next_byte) }.as_();
            let valid = (lo | hi << 8) >> validity_shift;

            let mut packed = 0u8;
            for bit in 0..8 {
                // SAFETY: full groups stay within indices and every value of `I` fits in bounds.
                let idx = unsafe { *indices.get_unchecked(group * 8 + bit) }.as_();
                let keep = (usize::from(valid >> bit) & 1).wrapping_neg();
                packed |= (read(idx & keep) as u8) << bit;
            }
            // SAFETY: out has sufficient capacity
            unsafe { out.push_unchecked(packed) };
        }
    } else {
        let mut violations = 0usize;
        for group in 0..groups {
            let byte = validity_first_byte + group;
            let next_byte = byte + has_non_byte_shift;
            // SAFETY: caller verified validity and indices length are equal
            let lo: u16 = unsafe { *validity_bytes.get_unchecked(byte) }.as_();
            let hi: u16 = unsafe { *validity_bytes.get_unchecked(next_byte) }.as_();
            let valid = (lo | hi << 8) >> validity_shift;

            let mut packed = 0u8;
            for bit in 0..8 {
                // SAFETY: full groups stay within indices
                let idx =
                    index_to_usize_checked(unsafe { *indices.get_unchecked(group * 8 + bit) });
                let keep = (usize::from(valid >> bit) & 1).wrapping_neg();
                let masked = idx & keep;
                let clamped = masked.min(max_index);
                violations += usize::from(masked != clamped);
                packed |= (read(clamped) as u8) << bit;
            }
            // SAFETY: out has sufficient capacity
            unsafe { out.push_unchecked(packed) };
        }

        vortex_ensure!(violations == 0, "take index out of bounds");
    }

    let tail = total % 8;
    if tail == 0 {
        return Ok(BitBuffer::new(out.freeze(), total));
    }

    let start = groups * 8;
    let ptr = validity_bytes.as_ptr();
    let mut packed = 0u8;
    for bit in 0..tail {
        let pos = start + bit;
        // SAFETY: pos stays within indices
        let idx = index_to_usize_checked(unsafe { *indices.get_unchecked(pos) });
        // SAFETY: validity has same length as indices
        let keep =
            (unsafe { get_bit_unchecked(ptr, validity_offset + pos) } as usize).wrapping_neg();
        let masked = idx & keep;
        vortex_ensure!(masked <= max_index, "take index out of bounds");
        packed |= (read(masked) as u8) << bit;
    }
    // SAFETY: out has sufficient capacity
    unsafe { out.push_unchecked(packed) };
    Ok(BitBuffer::new(out.freeze(), total))
}

/// Expands each bit into a bool, with a table that holds the 8 bools of each byte value.
///
/// The result is padded with `false` to a multiple of 64 bits, with at least one bit of padding.
fn expand_bools(bits: BitBufferView<'_>) -> Vec<bool> {
    const PATTERNS: [[u8; 8]; 256] = {
        let mut patterns = [[0u8; 8]; 256];
        let mut byte = 0;
        while byte < 256 {
            let mut bit = 0;
            while bit < 8 {
                if (byte >> bit) & 1 == 1 {
                    patterns[byte][bit] = 1;
                }
                bit += 1;
            }
            byte += 1;
        }
        patterns
    };

    // iter_padded always adds a remainder word, also when the length is a multiple of 64.
    let len = (bits.len() / 64 + 1) * 64;
    let mut bools = Vec::<bool>::with_capacity(len);
    let out = bools.spare_capacity_mut().as_mut_ptr().cast::<[u8; 8]>();
    let words = bits.chunks().iter_padded().take(len / 64);
    for (word_idx, word) in words.enumerate() {
        for (byte_idx, byte) in word.to_le_bytes().into_iter().enumerate() {
            // SAFETY: take keeps the writes below len. Each pattern byte is 0 or 1, which is a
            // valid bool.
            unsafe {
                out.add(word_idx * 8 + byte_idx)
                    .write(PATTERNS[usize::from(byte)])
            };
        }
    }

    // SAFETY: iter_padded gives len / 64 words, so the loop above wrote all len bools.
    unsafe { bools.set_len(len) };
    bools
}

/// Copies the bits to the start of a zeroed table of `N` bytes, without the offset.
///
/// The bits must fit in the table.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn padded_table<const N: usize>(bits: BitBufferView<'_>) -> [u8; N] {
    let mut table = [0u8; N];
    for (word, chunk) in bits
        .chunks()
        .iter_padded()
        .zip(table.as_chunks_mut::<8>().0)
    {
        *chunk = word.to_le_bytes();
    }
    table
}

/// Packs the bits that `fill` writes, one word for each chunk of 64 indices, into a buffer.
///
/// `fill` gets the whole chunks first, then the last chunk padded with zeros, so index 0 must be
/// valid. The bits of the padding are cleared, so the bits after `len` are zero, as with the other
/// producers. `fill` takes a slice of chunks, so a SIMD kernel loops over them in one call.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn collect_words<T: Copy + Default>(
    indices: &[T],
    mut fill: impl FnMut(&[[T; 64]], &mut [u64]),
) -> BitBuffer {
    let allocator = BufferAllocatorRef::statically_allocated();
    BitBufferMut::collect_words_in(indices.len(), allocator, |words| {
        let (chunks, tail) = indices.as_chunks::<64>();
        let (words, tail_word) = words.split_at_mut(chunks.len());
        fill(chunks, words);

        if !tail.is_empty() {
            let mut padded = [T::default(); 64];
            padded[..tail.len()].copy_from_slice(tail);
            fill(&[padded], tail_word);

            // The tail holds fewer than 64 indices, so the shift does not overflow.
            tail_word[0] &= (1u64 << tail.len()) - 1;
        }
    })
    .freeze()
}

fn first_unset(bits: BitBufferView<'_>) -> Option<usize> {
    let chunks = bits.chunks();
    for (word_idx, word) in chunks.iter().enumerate() {
        if word != u64::MAX {
            return Some(word_idx * 64 + (!word).trailing_zeros() as usize);
        }
    }

    let remainder_start = bits.len() / 64 * 64;
    let target = remainder_start + (!chunks.remainder_bits()).trailing_zeros() as usize;
    (target < bits.len()).then_some(target)
}

#[cfg(target_arch = "x86_64")]
#[path = "take_avx2.rs"]
mod avx2;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "take_lut.rs"]
mod lut;

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use num_traits::AsPrimitive;
    use num_traits::Zero;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rstest::rstest;

    use super::take_bits;
    use super::try_take_bits;
    use crate::BitBuffer;

    fn random_bits(len: usize) -> BitBuffer {
        let mut rng = StdRng::seed_from_u64(42);
        BitBuffer::collect_bool(len, |_| rng.random())
    }

    fn random_indices(len: usize, bound: usize) -> Vec<usize> {
        let mut rng = StdRng::seed_from_u64(43);
        (0..len).map(|_| rng.random_range(0..bound)).collect()
    }

    fn gathers<I>(bits_len: usize, garbage: [I; 2])
    where
        I: AsPrimitive<usize> + TryFrom<usize> + TryInto<usize> + Ord + Zero,
        <I as TryFrom<usize>>::Error: std::fmt::Debug,
    {
        let bits = random_bits(bits_len + 11);
        let view = bits.as_view().slice(11..);
        let len = 403;
        let indices: Vec<I> = random_indices(len, bits_len)
            .into_iter()
            .map(|idx| I::try_from(idx).unwrap())
            .collect();

        let taken = take_bits(view, &indices, None);
        assert_eq!(taken.len(), len);
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(taken.value(i), bits.value(idx.as_() + 11));
        }

        let validity = BitBuffer::collect_bool(len, |i| i % 3 != 0);
        let with_garbage: Vec<I> = indices
            .iter()
            .enumerate()
            .map(|(i, &idx)| match i % 6 {
                0 => garbage[0],
                3 => garbage[1],
                _ => idx,
            })
            .collect();

        let taken = take_bits(view, &with_garbage, Some(validity.as_view()));
        assert_eq!(taken.len(), len);
        for (i, &idx) in with_garbage.iter().enumerate() {
            if validity.value(i) {
                assert_eq!(taken.value(i), bits.value(idx.as_() + 11));
            }
        }
    }

    #[vortex_hegel::test]
    #[cfg_attr(miri, ignore)]
    fn takes_from_small_bitmaps(tc: TestCase) {
        // u8 indices address at most 256 bits, u16 indices reach the 4096 bits of a small bitmap.
        let narrow = tc.draw(gs::booleans());
        let max_len = if narrow { 600 } else { 4096 };
        let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(max_len));
        let offset = tc.draw(gs::integers::<usize>().max_value(63));
        let bits: Vec<bool> = tc.draw(
            gs::vecs(gs::booleans())
                .min_size(offset + len)
                .max_size(offset + len),
        );
        let buf = BitBuffer::from(bits.clone());
        let view = buf.as_view().slice(offset..);

        let bound = if narrow { len.min(256) } else { len };
        let indices: Vec<usize> = tc.draw(
            gs::vecs(gs::integers::<usize>().max_value(bound - 1))
                .min_size(1)
                .max_size(300),
        );

        let taken = if narrow {
            let typed: Vec<u8> = indices
                .iter()
                .map(|&idx| u8::try_from(idx).unwrap())
                .collect();
            take_bits(view, &typed, None)
        } else {
            let typed: Vec<u16> = indices
                .iter()
                .map(|&idx| u16::try_from(idx).unwrap())
                .collect();
            take_bits(view, &typed, None)
        };

        assert_eq!(taken.len(), indices.len());
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(taken.value(i), bits[offset + idx], "index {idx} at {i}");
        }
    }

    #[rstest]
    #[case(300)]
    #[case(5000)]
    fn gathers_i64(#[case] bits_len: usize) {
        gathers::<i64>(bits_len, [i64::MAX, -1]);
    }

    #[rstest]
    #[case(300)]
    #[case(5000)]
    fn gathers_u16(#[case] bits_len: usize) {
        gathers::<u16>(bits_len, [u16::MAX, u16::MAX - 1]);
    }

    #[rstest]
    #[case(300)]
    #[case(5000)]
    fn gathers_u32(#[case] bits_len: usize) {
        gathers::<u32>(bits_len, [u32::MAX, u32::MAX - 1]);
    }

    #[rstest]
    #[case(BitBuffer::new_set(100), |_: usize| true)]
    #[case(BitBuffer::new_unset(100), |_: usize| false)]
    #[case(BitBuffer::collect_bool(100, |i| i == 37), |idx: usize| idx == 37)]
    #[case(BitBuffer::collect_bool(100, |i| i != 37), |idx: usize| idx != 37)]
    fn nearly_full(#[case] bits: BitBuffer, #[case] expected: fn(usize) -> bool) {
        let indices: Vec<u8> = random_indices(300, bits.len())
            .into_iter()
            .map(|idx| u8::try_from(idx).unwrap())
            .collect();

        let taken = take_bits(bits.as_view(), &indices, None);
        for (i, &idx) in indices.iter().enumerate() {
            assert_eq!(taken.value(i), expected(usize::from(idx)));
        }
    }

    #[test]
    fn small_indices() {
        let bits = BitBuffer::collect_bool(10_000, |i| i != 37);
        let taken = take_bits(bits.as_view(), &[36u32, 37, 38], None);
        assert!(taken.value(0));
        assert!(!taken.value(1));
        assert!(taken.value(2));
    }

    #[test]
    fn clears_bits_after_len() {
        // Bit 0 is set, so the padded indices of the tail chunk look up a set bit.
        let bits = BitBuffer::collect_bool(100, |i| i % 3 == 0);

        let taken = take_bits(bits.as_view(), &[1u8; 65], None);
        assert_eq!(taken.inner().as_slice(), &[0u8; 9]);

        let taken = take_bits(bits.as_view(), &[1u16; 65], None);
        assert_eq!(taken.inner().as_slice(), &[0u8; 9]);
    }

    #[test]
    fn empty() {
        let bits = random_bits(64);
        assert_eq!(take_bits::<u16>(bits.as_view(), &[], None).len(), 0);

        let bits = BitBuffer::new_unset(0);
        let validity = BitBuffer::new_unset(3);
        let taken = take_bits(bits.as_view(), &[7u32, 8, 9], Some(validity.as_view()));
        assert_eq!(taken, BitBuffer::new_unset(3));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn out_of_bounds() {
        let bits = BitBuffer::collect_bool(10_000, |i| i % 2 == 0);
        let view = bits.as_view().slice(3..);
        let mut indices: Vec<u32> = random_indices(403, 9_000)
            .into_iter()
            .map(|idx| u32::try_from(idx).unwrap())
            .collect();
        indices[80] = u32::MAX;
        let validity = BitBuffer::collect_bool(403, |i| i != 200);
        let _taken = take_bits(view, &indices, Some(validity.as_view()));
    }

    #[test]
    #[should_panic(expected = "take index out of bounds")]
    fn small_bitmap_out_of_bounds_in_tail() {
        let bits = BitBuffer::collect_bool(100, |i| i % 3 == 0);
        let mut indices = [0u16; 9];
        indices[8] = 120;
        let validity = BitBuffer::new_set(9);
        let _taken = take_bits(bits.as_view(), &indices, Some(validity.as_view()));
    }

    #[test]
    #[should_panic(expected = "take index out of bounds")]
    fn wide_index_truncation_out_of_bounds() {
        let bits = BitBuffer::collect_bool(10, |i| i % 2 == 0);
        // `1u128 << 64` truncates to 0 via `as usize`, which previously bypassed `max.as_() < 10`
        // and let `999u128` read out of bounds.
        let _taken = take_bits(bits.as_view(), &[999u128, 1u128 << 64], None);
    }

    #[test]
    fn try_take_bits_rejects_out_of_bounds_fast_paths() {
        // Empty source with valid index must fail; all-null validity still succeeds.
        let empty = BitBuffer::new_unset(0);
        assert!(try_take_bits(empty.as_view(), &[0u32], None).is_err());
        let all_valid = BitBuffer::new_set(1);
        assert!(try_take_bits(empty.as_view(), &[0u32], Some(all_valid.as_view())).is_err());
        let all_null = BitBuffer::new_unset(1);
        assert_eq!(
            try_take_bits(empty.as_view(), &[99u32], Some(all_null.as_view())).unwrap(),
            BitBuffer::new_unset(1)
        );

        // Nearly-constant fast paths (0, len, 1, len-1 set bits) must still bounds check.
        let validity = BitBuffer::from(vec![true, false]);
        for bits in [
            BitBuffer::new_unset(10),
            BitBuffer::new_set(10),
            BitBuffer::collect_bool(10, |i| i == 3),
            BitBuffer::collect_bool(10, |i| i != 3),
        ] {
            assert!(try_take_bits(bits.as_view(), &[0u32, 10], None).is_err());
            assert!(try_take_bits(bits.as_view(), &[-1i8, 0], None).is_err());
            assert!(try_take_bits(bits.as_view(), &[10u32, 99], Some(validity.as_view())).is_err());
            assert!(try_take_bits(bits.as_view(), &[0u32, 99], Some(validity.as_view())).is_ok());
        }

        // Wide nullable index truncation must not silently wrap to 0.
        let mixed = BitBuffer::collect_bool(10, |i| i % 2 == 0);
        let valid_first = BitBuffer::from(vec![true, false]);
        assert!(
            try_take_bits(
                mixed.as_view(),
                &[1u128 << 64, 0],
                Some(valid_first.as_view())
            )
            .is_err()
        );
    }
}
