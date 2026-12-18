// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reconstruct adjacent FastLanes values and transpose small tiles in registers.

use std::arch::aarch64::vaddq_u32;
use std::arch::aarch64::vaddq_u64;
use std::arch::aarch64::vld1q_u32;
use std::arch::aarch64::vld1q_u64;
use std::arch::aarch64::vreinterpretq_u32_u64;
use std::arch::aarch64::vreinterpretq_u64_u32;
use std::arch::aarch64::vst1q_u32;
use std::arch::aarch64::vst1q_u64;
use std::arch::aarch64::vzip1q_u32;
use std::arch::aarch64::vzip1q_u64;
use std::arch::aarch64::vzip2q_u32;
use std::arch::aarch64::vzip2q_u64;
use std::mem::MaybeUninit;

use fastlanes::FL_ORDER;
use fastlanes::FastLanes;

use crate::FL_CHUNK_SIZE;

/// # Safety
/// The caller must have established NEON support.
#[target_feature(enable = "neon")]
pub(super) unsafe fn undelta<T: FastLanes, const LANES: usize>(
    deltas: &[T; FL_CHUNK_SIZE],
    bases: &[T; LANES],
    dst: &mut [MaybeUninit<T>; FL_CHUNK_SIZE],
) {
    const {
        assert!(LANES == T::LANES);
    }
    // SAFETY: FastLanes is sealed to unsigned integers. Each vector spans adjacent lanes
    // in the same row. The FastLanes index of (row, lane) is
    // FL_ORDER[row / 8] * 16 + (row % 8) * 128 + lane. Each store writes consecutive
    // rows of a single lane, starting at its logical offset, exactly once. For 64-bit
    // values lane l starts at 64*l. For 32-bit values lanes 0..16 start there too,
    // and lanes 16..32 fill the second 32 values of each 64-value span.
    unsafe {
        if size_of::<T>() == 8 {
            let input = deltas.as_ptr().cast::<u64>();
            let out = dst.as_mut_ptr().cast::<u64>();
            for first in [0, 8] {
                let mut values = std::array::from_fn::<_, 4, _>(|vector| {
                    vld1q_u64(bases.as_ptr().cast::<u64>().add(first + 2 * vector))
                });
                for (group, &fl) in FL_ORDER.iter().enumerate() {
                    for row in (0..8).step_by(2) {
                        let src = input.add(fl * 16 + first + row * 128);
                        for (vector, acc) in values.iter_mut().enumerate() {
                            let src = src.add(vector * 2);
                            let row0 = vaddq_u64(*acc, vld1q_u64(src));
                            let row1 = vaddq_u64(row0, vld1q_u64(src.add(128)));
                            *acc = row1;
                            let dest =
                                out.add(fastlanes::transpose(first + 2 * vector) + group * 8 + row);
                            vst1q_u64(dest, vzip1q_u64(row0, row1));
                            vst1q_u64(dest.add(64), vzip2q_u64(row0, row1));
                        }
                    }
                }
            }
        } else {
            assert_eq!(size_of::<T>(), 4);
            let input = deltas.as_ptr().cast::<u32>();
            let out = dst.as_mut_ptr().cast::<u32>();
            for first in [0, 16] {
                let mut values = std::array::from_fn::<_, 4, _>(|vector| {
                    vld1q_u32(bases.as_ptr().cast::<u32>().add(first + 4 * vector))
                });
                for (group, &fl) in FL_ORDER[..4].iter().enumerate() {
                    for row in [0, 4] {
                        let src = input.add(fl * 16 + first + row * 128);
                        for (vector, acc) in values.iter_mut().enumerate() {
                            let src = src.add(vector * 4);
                            let row0 = vaddq_u32(*acc, vld1q_u32(src));
                            let row1 = vaddq_u32(row0, vld1q_u32(src.add(128)));
                            let row2 = vaddq_u32(row1, vld1q_u32(src.add(256)));
                            let row3 = vaddq_u32(row2, vld1q_u32(src.add(384)));
                            *acc = row3;
                            let rows01_lo = vreinterpretq_u64_u32(vzip1q_u32(row0, row1));
                            let rows01_hi = vreinterpretq_u64_u32(vzip2q_u32(row0, row1));
                            let rows23_lo = vreinterpretq_u64_u32(vzip1q_u32(row2, row3));
                            let rows23_hi = vreinterpretq_u64_u32(vzip2q_u32(row2, row3));
                            let dest =
                                out.add(fastlanes::transpose(first + 4 * vector) + group * 8 + row);
                            vst1q_u32(
                                dest,
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dest.add(64),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dest.add(128),
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_hi, rows23_hi)),
                            );
                            vst1q_u32(
                                dest.add(192),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_hi, rows23_hi)),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::array;
    use std::mem::MaybeUninit;

    use fastlanes::Delta;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::distr::Distribution;
    use rand::distr::StandardUniform;
    use rand::rngs::StdRng;
    use vortex_buffer::simd_level;

    use super::undelta;
    use crate::FL_CHUNK_SIZE;

    fn check<T: Delta + std::fmt::Debug, const LANES: usize>()
    where
        StandardUniform: Distribution<T>,
    {
        if simd_level().as_neon().is_none() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(42);
        let deltas: [T; FL_CHUNK_SIZE] = array::from_fn(|_| rng.random());
        let bases: [T; LANES] = array::from_fn(|_| rng.random());
        let mut transposed = [T::zero(); FL_CHUNK_SIZE];
        let mut expected = [T::zero(); FL_CHUNK_SIZE];
        T::undelta(&deltas, &bases, &mut transposed);
        fastlanes::untranspose_scalar(&transposed, &mut expected);

        let mut actual = [MaybeUninit::new(T::zero()); FL_CHUNK_SIZE];
        // SAFETY: The level check established NEON support. The output is initialized
        // before the call even if the kernel misses a store.
        unsafe {
            undelta(&deltas, &bases, &mut actual);
            assert_eq!(actual.assume_init_ref(), &expected);
        }
    }

    #[test]
    fn fused_matches_fastlanes() {
        check::<u32, 32>();
        check::<u64, 16>();
    }
}
