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
            for l in (0..32).step_by(4 * V) {
                let mut d = [vdupq_n_u32(0); 4];
                let mut v = d;
                for k in 0..4 {
                    if ORDER == 2 {
                        d[k] = vld1q_u32(slope.as_ptr().cast::<u32>().add(l + k * V));
                    }
                    v[k] = vld1q_u32(acc.as_ptr().cast::<u32>().add(l + k * V));
                }
                for (o, &fl) in FL_ORDER[..4].iter().enumerate() {
                    for j in (0..8).step_by(V) {
                        let src = strip.as_ptr().cast::<u32>().add(fl * 16 + j * 128 + l);
                        let dst = output
                            .as_mut_ptr()
                            .cast::<u32>()
                            .add(l * stride + offset + o * 8 + j);
                        for k in 0..4 {
                            let a = step32::<ORDER, ZZ>(src.add(k * V), &mut d[k], &mut v[k]);
                            let b = step32::<ORDER, ZZ>(src.add(k * V + 128), &mut d[k], &mut v[k]);

                            let c =
                                step32::<ORDER, ZZ>(src.add(k * V + 2 * 128), &mut d[k], &mut v[k]);
                            let e =
                                step32::<ORDER, ZZ>(src.add(k * V + 3 * 128), &mut d[k], &mut v[k]);
                            let ab0 = vreinterpretq_u64_u32(vzip1q_u32(a, b));
                            let ab1 = vreinterpretq_u64_u32(vzip2q_u32(a, b));
                            let ce0 = vreinterpretq_u64_u32(vzip1q_u32(c, e));
                            let ce1 = vreinterpretq_u64_u32(vzip2q_u32(c, e));
                            vst1q_u32(
                                dst.add(k * 4 * stride),
                                vreinterpretq_u32_u64(vzip1q_u64(ab0, ce0)),
                            );
                            vst1q_u32(
                                dst.add((k * 4 + 1) * stride),
                                vreinterpretq_u32_u64(vzip2q_u64(ab0, ce0)),
                            );
                            vst1q_u32(
                                dst.add((k * 4 + 2) * stride),
                                vreinterpretq_u32_u64(vzip1q_u64(ab1, ce1)),
                            );
                            vst1q_u32(
                                dst.add((k * 4 + 3) * stride),
                                vreinterpretq_u32_u64(vzip2q_u64(ab1, ce1)),
                            );
                        }
                    }
                }
                for k in 0..4 {
                    if ORDER == 2 {
                        vst1q_u32(slope.as_mut_ptr().cast::<u32>().add(l + k * V), d[k]);
                    }
                    vst1q_u32(acc.as_mut_ptr().cast::<u32>().add(l + k * V), v[k]);
                }
            }
        } else {
            assert_eq!(size_of::<T>(), 8);
            const V: usize = 2;
            for l in (0..16).step_by(4 * V) {
                let mut d = [vdupq_n_u64(0); 4];
                let mut v = d;
                for k in 0..4 {
                    if ORDER == 2 {
                        d[k] = vld1q_u64(slope.as_ptr().cast::<u64>().add(l + k * V));
                    }
                    v[k] = vld1q_u64(acc.as_ptr().cast::<u64>().add(l + k * V));
                }
                for (o, &fl) in FL_ORDER[..8].iter().enumerate() {
                    for j in (0..8).step_by(V) {
                        let src = strip.as_ptr().cast::<u64>().add(fl * 16 + j * 128 + l);
                        let dst = output
                            .as_mut_ptr()
                            .cast::<u64>()
                            .add(l * stride + offset + o * 8 + j);
                        for k in 0..4 {
                            let a = step64::<ORDER, ZZ>(src.add(k * V), &mut d[k], &mut v[k]);
                            let b = step64::<ORDER, ZZ>(src.add(k * V + 128), &mut d[k], &mut v[k]);

                            vst1q_u64(dst.add(k * 2 * stride), vzip1q_u64(a, b));
                            vst1q_u64(dst.add((k * 2 + 1) * stride), vzip2q_u64(a, b));
                        }
                    }
                }
                for k in 0..4 {
                    if ORDER == 2 {
                        vst1q_u64(slope.as_mut_ptr().cast::<u64>().add(l + k * V), d[k]);
                    }
                    vst1q_u64(acc.as_mut_ptr().cast::<u64>().add(l + k * V), v[k]);
                }
            }
        }
    }
}

// SAFETY: the pointer must cover one vector of residuals.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn step32<const ORDER: u32, const ZZ: bool>(
    r: *const u32,
    d: &mut uint32x4_t,
    v: &mut uint32x4_t,
) -> uint32x4_t {
    // SAFETY: the caller provides a full vector.
    let z = unsafe { vld1q_u32(r) };
    let diff = if ZZ {
        veorq_u32(
            vshrq_n_u32::<1>(z),
            vsubq_u32(vdupq_n_u32(0), vandq_u32(z, vdupq_n_u32(1))),
        )
    } else {
        z
    };
    if ORDER == 2 {
        *d = vaddq_u32(*d, diff);
        *v = vaddq_u32(*v, *d);
    } else {
        *v = vaddq_u32(*v, diff);
    }
    *v
}

// SAFETY: the pointer must cover one vector of residuals.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn step64<const ORDER: u32, const ZZ: bool>(
    r: *const u64,
    d: &mut uint64x2_t,
    v: &mut uint64x2_t,
) -> uint64x2_t {
    // SAFETY: the caller provides a full vector.
    let z = unsafe { vld1q_u64(r) };
    let diff = if ZZ {
        veorq_u64(
            vshrq_n_u64::<1>(z),
            vsubq_u64(vdupq_n_u64(0), vandq_u64(z, vdupq_n_u64(1))),
        )
    } else {
        z
    };
    if ORDER == 2 {
        *d = vaddq_u64(*d, diff);
        *v = vaddq_u64(*v, *d);
    } else {
        *v = vaddq_u64(*v, diff);
    }
    *v
}
