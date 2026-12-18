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
                let mut v = std::array::from_fn::<_, 4, _>(|k| {
                    vld1q_u64(bases.as_ptr().cast::<u64>().add(first + 2 * k))
                });
                for (group, &fl) in FL_ORDER.iter().enumerate() {
                    for j in (0..8).step_by(2) {
                        let src = input.add(fl * 16 + first + j * 128);
                        for (k, acc) in v.iter_mut().enumerate() {
                            let src = src.add(k * 2);
                            let a = vaddq_u64(*acc, vld1q_u64(src));
                            let b = vaddq_u64(a, vld1q_u64(src.add(128)));
                            *acc = b;
                            let dest = out.add(fastlanes::transpose(first + 2 * k) + group * 8 + j);
                            vst1q_u64(dest, vzip1q_u64(a, b));
                            vst1q_u64(dest.add(64), vzip2q_u64(a, b));
                        }
                    }
                }
            }
        } else {
            assert_eq!(size_of::<T>(), 4);
            let input = deltas.as_ptr().cast::<u32>();
            let out = dst.as_mut_ptr().cast::<u32>();
            for first in [0, 16] {
                let mut v = std::array::from_fn::<_, 4, _>(|k| {
                    vld1q_u32(bases.as_ptr().cast::<u32>().add(first + 4 * k))
                });
                for (group, &fl) in FL_ORDER[..4].iter().enumerate() {
                    for j in [0, 4] {
                        let src = input.add(fl * 16 + first + j * 128);
                        for (k, acc) in v.iter_mut().enumerate() {
                            let src = src.add(k * 4);
                            let a = vaddq_u32(*acc, vld1q_u32(src));
                            let b = vaddq_u32(a, vld1q_u32(src.add(128)));
                            let c = vaddq_u32(b, vld1q_u32(src.add(256)));
                            let d = vaddq_u32(c, vld1q_u32(src.add(384)));
                            *acc = d;
                            let ab0 = vreinterpretq_u64_u32(vzip1q_u32(a, b));
                            let ab1 = vreinterpretq_u64_u32(vzip2q_u32(a, b));
                            let cd0 = vreinterpretq_u64_u32(vzip1q_u32(c, d));
                            let cd1 = vreinterpretq_u64_u32(vzip2q_u32(c, d));
                            let dest = out.add(fastlanes::transpose(first + 4 * k) + group * 8 + j);
                            vst1q_u32(dest, vreinterpretq_u32_u64(vzip1q_u64(ab0, cd0)));
                            vst1q_u32(dest.add(64), vreinterpretq_u32_u64(vzip2q_u64(ab0, cd0)));
                            vst1q_u32(dest.add(128), vreinterpretq_u32_u64(vzip1q_u64(ab1, cd1)));
                            vst1q_u32(dest.add(192), vreinterpretq_u32_u64(vzip2q_u64(ab1, cd1)));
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
