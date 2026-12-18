// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused ZigZag, prefix sums and transpose for contiguous logical lanes.

use std::arch::aarch64::uint32x4_t;
use std::arch::aarch64::uint64x2_t;
use std::arch::aarch64::vaddq_u32;
use std::arch::aarch64::vaddq_u64;
use std::arch::aarch64::vandq_u32;
use std::arch::aarch64::vandq_u64;
use std::arch::aarch64::vdupq_n_u32;
use std::arch::aarch64::vdupq_n_u64;
use std::arch::aarch64::veorq_u32;
use std::arch::aarch64::veorq_u64;
use std::arch::aarch64::vld1q_u32;
use std::arch::aarch64::vld1q_u64;
use std::arch::aarch64::vreinterpretq_u32_u64;
use std::arch::aarch64::vreinterpretq_u64_u32;
use std::arch::aarch64::vshrq_n_u32;
use std::arch::aarch64::vshrq_n_u64;
use std::arch::aarch64::vst1q_u32;
use std::arch::aarch64::vst1q_u64;
use std::arch::aarch64::vsubq_u32;
use std::arch::aarch64::vsubq_u64;
use std::arch::aarch64::vzip1q_u32;
use std::arch::aarch64::vzip1q_u64;
use std::arch::aarch64::vzip2q_u32;
use std::arch::aarch64::vzip2q_u64;

use fastlanes::FL_ORDER;
use fastlanes::FastLanes;

use crate::STRIP_SIZE;

/// Decode one FastLanes strip. Each vector tracks adjacent lanes. After two
/// (u64) or four (u32) rows we transpose in registers and store contiguous
/// values in each lane. Values and slopes carry over between strips.
///
/// # Safety
/// The caller must have checked NEON support.
#[target_feature(enable = "neon")]
pub(super) unsafe fn reconstruct<
    T: FastLanes,
    const LANES: usize,
    const ROWS: usize,
    const ORDER: u32,
    const ZZ: bool,
>(
    strip: &[T; STRIP_SIZE],
    acc: &mut [T; LANES],
    slope: &mut [T; LANES],
    output: &mut [T],
    stride: usize,
    index: usize,
) {
    // SAFETY: the caller checked NEON support. MaybeUninit<T> has the same
    // layout as T and the kernel only writes fully initialized unsigned values.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len());
        reconstruct_uninit::<T, LANES, ROWS, ORDER, ZZ>(strip, acc, slope, dst, stride, index);
    }
}

/// Write one strip into its logical rows, leaving the other strips untouched.
///
/// # Safety
/// The caller must have checked NEON support.
#[target_feature(enable = "neon")]
pub(super) unsafe fn reconstruct_uninit<
    T: FastLanes,
    const LANES: usize,
    const ROWS: usize,
    const ORDER: u32,
    const ZZ: bool,
>(
    strip: &[T; STRIP_SIZE],
    acc: &mut [T; LANES],
    slope: &mut [T; LANES],
    output: &mut [std::mem::MaybeUninit<T>],
    stride: usize,
    index: usize,
) {
    const {
        assert!(LANES == T::LANES && ROWS == T::T);
    }
    assert_eq!(output.len() / LANES, stride);
    assert!(index < stride / ROWS);
    let offset = index * ROWS;
    // SAFETY: FastLanes is sealed to unsigned integers. Each load accesses
    // adjacent lanes in a single FastLanes row. The loop visits exactly LANES
    // lanes and ROWS rows. The checks above bound every output index by
    // (LANES - 1) * stride + offset + ROWS - 1 < output.len().
    unsafe {
        if size_of::<T>() == 4 {
            const V: usize = 4;
            for first_lane in (0..32).step_by(4 * V) {
                let mut slopes = [vdupq_n_u32(0); 4];
                let mut values = slopes;
                for vector in 0..4 {
                    if ORDER == 2 {
                        slopes[vector] =
                            vld1q_u32(slope.as_ptr().cast::<u32>().add(first_lane + vector * V));
                    }
                    values[vector] =
                        vld1q_u32(acc.as_ptr().cast::<u32>().add(first_lane + vector * V));
                }
                for (group, &fl) in FL_ORDER[..4].iter().enumerate() {
                    for row in (0..8).step_by(V) {
                        let src = strip
                            .as_ptr()
                            .cast::<u32>()
                            .add(fl * 16 + row * 128 + first_lane);
                        let dst = output
                            .as_mut_ptr()
                            .cast::<u32>()
                            .add(first_lane * stride + offset + group * 8 + row);
                        for vector in 0..4 {
                            let row0 = step32::<ORDER, ZZ>(
                                src.add(vector * V),
                                &mut slopes[vector],
                                &mut values[vector],
                            );
                            let row1 = step32::<ORDER, ZZ>(
                                src.add(vector * V + 128),
                                &mut slopes[vector],
                                &mut values[vector],
                            );

                            let row2 = step32::<ORDER, ZZ>(
                                src.add(vector * V + 2 * 128),
                                &mut slopes[vector],
                                &mut values[vector],
                            );
                            let row3 = step32::<ORDER, ZZ>(
                                src.add(vector * V + 3 * 128),
                                &mut slopes[vector],
                                &mut values[vector],
                            );
                            let rows01_lo = vreinterpretq_u64_u32(vzip1q_u32(row0, row1));
                            let rows01_hi = vreinterpretq_u64_u32(vzip2q_u32(row0, row1));
                            let rows23_lo = vreinterpretq_u64_u32(vzip1q_u32(row2, row3));
                            let rows23_hi = vreinterpretq_u64_u32(vzip2q_u32(row2, row3));
                            vst1q_u32(
                                dst.add(vector * 4 * stride),
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dst.add((vector * 4 + 1) * stride),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dst.add((vector * 4 + 2) * stride),
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_hi, rows23_hi)),
                            );
                            vst1q_u32(
                                dst.add((vector * 4 + 3) * stride),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_hi, rows23_hi)),
                            );
                        }
                    }
                }
                for vector in 0..4 {
                    if ORDER == 2 {
                        vst1q_u32(
                            slope
                                .as_mut_ptr()
                                .cast::<u32>()
                                .add(first_lane + vector * V),
                            slopes[vector],
                        );
                    }
                    vst1q_u32(
                        acc.as_mut_ptr().cast::<u32>().add(first_lane + vector * V),
                        values[vector],
                    );
                }
            }
        } else {
            assert_eq!(size_of::<T>(), 8);
            const V: usize = 2;
            for first_lane in (0..16).step_by(4 * V) {
                let mut slopes = [vdupq_n_u64(0); 4];
                let mut values = slopes;
                for vector in 0..4 {
                    if ORDER == 2 {
                        slopes[vector] =
                            vld1q_u64(slope.as_ptr().cast::<u64>().add(first_lane + vector * V));
                    }
                    values[vector] =
                        vld1q_u64(acc.as_ptr().cast::<u64>().add(first_lane + vector * V));
                }
                for (group, &fl) in FL_ORDER[..8].iter().enumerate() {
                    for row in (0..8).step_by(V) {
                        let src = strip
                            .as_ptr()
                            .cast::<u64>()
                            .add(fl * 16 + row * 128 + first_lane);
                        let dst = output
                            .as_mut_ptr()
                            .cast::<u64>()
                            .add(first_lane * stride + offset + group * 8 + row);
                        for vector in 0..4 {
                            let row0 = step64::<ORDER, ZZ>(
                                src.add(vector * V),
                                &mut slopes[vector],
                                &mut values[vector],
                            );
                            let row1 = step64::<ORDER, ZZ>(
                                src.add(vector * V + 128),
                                &mut slopes[vector],
                                &mut values[vector],
                            );

                            vst1q_u64(dst.add(vector * 2 * stride), vzip1q_u64(row0, row1));
                            vst1q_u64(dst.add((vector * 2 + 1) * stride), vzip2q_u64(row0, row1));
                        }
                    }
                }
                for vector in 0..4 {
                    if ORDER == 2 {
                        vst1q_u64(
                            slope
                                .as_mut_ptr()
                                .cast::<u64>()
                                .add(first_lane + vector * V),
                            slopes[vector],
                        );
                    }
                    vst1q_u64(
                        acc.as_mut_ptr().cast::<u64>().add(first_lane + vector * V),
                        values[vector],
                    );
                }
            }
        }
    }
}

// SAFETY: the pointer must cover one vector of residuals.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn step32<const ORDER: u32, const ZZ: bool>(
    residuals: *const u32,
    slope: &mut uint32x4_t,
    value: &mut uint32x4_t,
) -> uint32x4_t {
    // SAFETY: the caller provides a full vector.
    let encoded = unsafe { vld1q_u32(residuals) };
    let diff = if ZZ {
        veorq_u32(
            vshrq_n_u32::<1>(encoded),
            vsubq_u32(vdupq_n_u32(0), vandq_u32(encoded, vdupq_n_u32(1))),
        )
    } else {
        encoded
    };
    if ORDER == 2 {
        *slope = vaddq_u32(*slope, diff);
        *value = vaddq_u32(*value, *slope);
    } else {
        *value = vaddq_u32(*value, diff);
    }
    *value
}

// SAFETY: the pointer must cover one vector of residuals.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn step64<const ORDER: u32, const ZZ: bool>(
    residuals: *const u64,
    slope: &mut uint64x2_t,
    value: &mut uint64x2_t,
) -> uint64x2_t {
    // SAFETY: the caller provides a full vector.
    let encoded = unsafe { vld1q_u64(residuals) };
    let diff = if ZZ {
        veorq_u64(
            vshrq_n_u64::<1>(encoded),
            vsubq_u64(vdupq_n_u64(0), vandq_u64(encoded, vdupq_n_u64(1))),
        )
    } else {
        encoded
    };
    if ORDER == 2 {
        *slope = vaddq_u64(*slope, diff);
        *value = vaddq_u64(*value, *slope);
    } else {
        *value = vaddq_u64(*value, diff);
    }
    *value
}
