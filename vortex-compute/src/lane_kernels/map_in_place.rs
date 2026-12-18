// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! In-place lane kernels: read from an [`IndexedSink`] and write back through
//! the same sink (no separate output buffer).
//!
//! [`IndexedSink`]: crate::lane_kernels::sink::IndexedSink

use vortex_buffer::BitBufferView;

use crate::lane_kernels::CHUNK_LEN;
use crate::lane_kernels::collect_bits::pack_lanes;
use crate::lane_kernels::mask_words::try_for_each_mask_word;
use crate::lane_kernels::sink::IndexedSink;

/// Extension trait providing in-place lane-kernel methods on any [`IndexedSink`].
///
/// All methods have default implementations and are inherited via the blanket
/// `impl<S: IndexedSink> IndexedSinkExt for S` below. Bring the trait into scope
/// (`use vortex_compute::lane_kernels::IndexedSinkExt;`) to call them with
/// method syntax.
///
/// [`IndexedSink`]: crate::lane_kernels::sink::IndexedSink
pub trait IndexedSinkExt: IndexedSink + Sized {
    /// In-place counterpart of [`IndexedSourceExt::map_into`]. Each lane
    /// is replaced with `f(self[i])`.
    ///
    /// As with [`IndexedSourceExt::map_into`], use this only when the
    /// input is known non-nullable.
    ///
    /// [`IndexedSourceExt::map_into`]: crate::lane_kernels::map_into::IndexedSourceExt::map_into
    #[inline]
    fn map_into_in_place<F>(self, mut f: F)
    where
        F: FnMut(Self::Item) -> Self::Item,
    {
        #[allow(clippy::inline_always)]
        #[inline(always)]
        fn chunk<S, F>(values: &mut S, f: &mut F, base: usize, count: usize)
        where
            S: IndexedSink,
            F: FnMut(S::Item) -> S::Item,
        {
            for bit_idx in 0..count {
                let idx = base + bit_idx;
                // SAFETY: caller guarantees base + count <= len.
                let val = unsafe { values.get_unchecked(idx) };
                let result = f(val);
                // SAFETY: caller guarantees base + count <= len.
                unsafe { values.set_unchecked(idx, result) };
            }
        }

        let mut values = self;
        let len = values.len();
        let chunks_count = len / CHUNK_LEN;
        let remainder = len % CHUNK_LEN;

        for chunk_idx in 0..chunks_count {
            chunk(&mut values, &mut f, chunk_idx * CHUNK_LEN, CHUNK_LEN);
        }
        if remainder != 0 {
            chunk(&mut values, &mut f, chunks_count * CHUNK_LEN, remainder);
        }
    }

    /// In-place counterpart of [`IndexedSourceExt::try_map_into`]. Each
    /// lane is replaced with `f(self[i])`, or `Self::Item::default()` when `f`
    /// returns `None`. On failure returns `Err(first_failing_lane)`; the buffer
    /// state on `Err` is unspecified.
    ///
    /// ## Error attribution
    ///
    /// Each bit in the failure word records whether the corresponding lane returned
    /// `None`. Counting trailing zeros locates the first failure. The masked variant
    /// [`try_map_masked_in_place`] first clears failures at null lanes.
    ///
    /// [`try_map_masked_in_place`]: IndexedSinkExt::try_map_masked_in_place
    /// [`IndexedSourceExt::try_map_into`]: crate::lane_kernels::map_into::IndexedSourceExt::try_map_into
    #[inline]
    fn try_map_in_place<F>(self, mut f: F) -> Result<(), usize>
    where
        Self::Item: Default,
        F: FnMut(Self::Item) -> Option<Self::Item>,
    {
        let mut values = self;
        let len = values.len();
        let full = len / 64;
        for i in 0..full {
            try_map_chunk(&mut values, i * 64, 64, u64::MAX, &mut f)?;
        }
        if !len.is_multiple_of(64) {
            try_map_chunk(&mut values, full * 64, len % 64, u64::MAX, &mut f)?;
        }
        Ok(())
    }

    /// In-place counterpart of [`IndexedSourceExt::try_map_masked_into`]. Each
    /// lane of `self` is replaced with `f(self[i])`, or `Self::Item::default()`
    /// if `f` returned `None`. On failure returns `Err(first_failing_lane)`;
    /// lanes before that point have been written, and lanes within the failing
    /// chunk hold their unwrapped-or-default result. The buffer state on `Err`
    /// is intentionally unspecified.
    ///
    /// **Null-lane failures are filtered automatically** — same semantics as
    /// [`IndexedSourceExt::try_map_masked_into`]. The closure has no `valid`
    /// parameter; the kernel AND-combines `is_none()` with the chunk's validity
    /// bitmap before folding it into the attribution accumulator.
    ///
    /// [`IndexedSourceExt::try_map_masked_into`]: crate::lane_kernels::map_into::IndexedSourceExt::try_map_masked_into
    ///
    /// # Panics
    ///
    /// Panics if `self.len() != mask.len()`.
    #[inline]
    fn try_map_masked_in_place<'m, F>(
        self,
        mask: impl Into<BitBufferView<'m>>,
        mut f: F,
    ) -> Result<(), usize>
    where
        Self::Item: Default,
        F: FnMut(Self::Item) -> Option<Self::Item>,
    {
        let mut values = self;
        let len = values.len();
        let mask = mask.into();
        assert_eq!(len, mask.len(), "values and mask must have the same length");

        try_for_each_mask_word(mask, |src_chunk, base, count| {
            try_map_chunk(&mut values, base, count, src_chunk, &mut f)
        })
    }
}

impl<S: IndexedSink> IndexedSinkExt for S {}

/// Apply the callback once per lane, including nulls, before checking the validity word.
#[inline]
fn try_map_chunk<S: IndexedSink>(
    values: &mut S,
    base: usize,
    count: usize,
    valid: u64,
    f: &mut impl FnMut(S::Item) -> Option<S::Item>,
) -> Result<(), usize>
where
    S::Item: Default,
{
    debug_assert!(base + count <= values.len());
    let failures = pack_lanes(count, |i| {
        let idx = base + i;
        // SAFETY: Both callers partition the sink into consecutive in-bounds chunks.
        let value = unsafe { values.get_unchecked(idx) };
        let result = f(value);
        let failed = result.is_none();
        // SAFETY: The same lane was read above.
        unsafe { values.set_unchecked(idx, result.unwrap_or_default()) };
        failed
    });
    let failures = failures & valid;
    if failures != 0 {
        return Err(base + failures.trailing_zeros() as usize);
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use vortex_buffer::BitBuffer;
    use vortex_buffer::BitBufferMut;

    use super::*;

    #[test]
    fn try_map_in_place_calls_each_lane_once_in_order() {
        let mut values: Vec<usize> = (0..131).collect();
        let mut next = 0;
        let result = values.as_mut_slice().try_map_in_place(|value| {
            assert_eq!(value, next);
            next += 1;
            (value != 127).then_some(value)
        });
        assert_eq!(result, Err(127));
        assert_eq!(next, 128);
    }

    #[test]
    fn try_map_masked_in_place_all_ok() {
        let mut values: Vec<u32> = (0..200).collect();
        let mask = BitBuffer::new_set(200);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert!(res.is_ok());
        let expected: Vec<u32> = (0..200u32).map(|v| v * 2).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn try_map_masked_in_place_first_failing_chunk_wins() {
        let mut values: Vec<u32> = (0..200).collect();
        values[83] = u32::MAX;
        values[150] = u32::MAX;
        let mask = BitBuffer::new_set(200);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert_eq!(res, Err(83));
    }

    #[test]
    fn try_map_masked_in_place_within_chunk_reports_lowest() {
        let mut values: Vec<u32> = (0..200).collect();
        values[80] = u32::MAX;
        values[100] = u32::MAX;
        let mask = BitBuffer::new_set(200);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert_eq!(res, Err(80));
    }

    #[test]
    fn try_map_masked_in_place_single_failure_lane_exact() {
        let mut values: Vec<u32> = (0..200).collect();
        values[42] = u32::MAX;
        let mask = BitBuffer::new_set(200);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert_eq!(res, Err(42));
    }

    #[test]
    fn try_map_masked_in_place_null_bypass() {
        let mut values: Vec<u32> = (0..200).collect();
        values[5] = u32::MAX;
        let mask = {
            let mut m = BitBufferMut::with_capacity(200);
            for i in 0..200 {
                m.append(i != 5);
            }
            m.freeze()
        };
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert!(res.is_ok(), "null-lane overflow should be filtered");
        assert_eq!(values[5], 0);
        assert_eq!(values[6], 12);
    }

    #[test]
    fn try_map_masked_in_place_remainder_overflow() {
        let mut values: Vec<u32> = (0..130).collect();
        values[129] = u32::MAX;
        let mask = BitBuffer::new_set(130);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert_eq!(res, Err(129));
    }

    #[test]
    fn try_map_masked_in_place_sliced_mask() {
        let big = BitBuffer::new_set(256);
        let mask = big.slice(13..143);
        assert_eq!(mask.len(), 130);

        let mut values: Vec<u32> = (0..130).collect();
        values[77] = u32::MAX;
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| v.checked_mul(2));
        assert_eq!(res, Err(77));
    }

    #[test]
    fn try_map_masked_in_place_partial_chunk_success() {
        let mut values: Vec<u32> = (0..130).collect();
        let mask = BitBuffer::new_set(130);
        let res = values
            .as_mut_slice()
            .try_map_masked_in_place(&mask, |v| Some(v + 1));
        assert!(res.is_ok());
        assert_eq!(values[0], 1);
        assert_eq!(values[63], 64);
        assert_eq!(values[64], 65);
        assert_eq!(values[129], 130);
    }
}
