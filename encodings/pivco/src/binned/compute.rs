// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Zero-copy `SliceReduce`, block-skipping `FilterKernel`/`TakeExecute`, and `OP-PHA`
//! spine-walking `CompareKernel` for [`Binned`].

#![expect(clippy::cast_possible_truncation)]

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::slice::SliceReduce;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_array::match_each_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_array::vtable::ValidityVTable;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use super::Binned;
use super::BinnedArraySlotsExt;
use super::BinnedData;
use super::codec;
use crate::Pivco;

/// Above `1/8` selectivity, full-array decode + gather beats per-block scratch decode.
const FULL_ARRAY_DECODE_RATIO: usize = 8;

impl SliceReduce for Binned {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let new_len = range.len();
        if new_len == 0 {
            let empty_ids = array.bin_ids().slice(0..0)?;
            let empty_validity = Binned::validity(array)?.slice(0..0)?;
            let empty_data = if data.is_pow2_table() {
                BinnedData::try_new_pow2(
                    0,
                    data.block_size(),
                    0,
                    data.raw_lane_offsets().slice(0..0),
                    data.raw_bits().slice(0..0),
                )?
            } else {
                BinnedData::try_new(
                    0,
                    data.block_size(),
                    data.tz(),
                    data.lowers().into(),
                    data.ebits().into(),
                    data.raw_lane_offsets().slice(0..0),
                    data.raw_bits().slice(0..0),
                )?
            };
            return Ok(Some(
                Binned::try_new(
                    array.dtype().clone(),
                    0,
                    empty_data,
                    empty_ids,
                    empty_validity,
                )?
                .into_array(),
            ));
        }

        // If `max_ebits > 0` and `bin_ids` is not `Pivco`, fall back to decode+slice so
        // non-zero offsets cannot desync from `raw_lane_offsets`.
        if data.max_ebits() > 0 && !array.bin_ids().is::<Pivco>() {
            return Ok(None);
        }

        let start = data.offset() + range.start;
        let end = data.offset() + range.end;
        let first_block = start / data.block_size();
        let end_block = end.div_ceil(data.block_size());
        let new_offset = start % data.block_size();

        let sliced_ids = array.bin_ids().slice(range.clone())?;
        let sliced_validity = Binned::validity(array)?.slice(range)?;
        let sliced_offs = if data.max_ebits() == 0 {
            data.raw_lane_offsets().slice(0..0)
        } else {
            data.raw_lane_offsets()
                .slice((first_block * 4) * 4..(end_block * 4 + 1) * 4)
        };
        let new_data = if data.is_pow2_table() {
            BinnedData::try_new_pow2(
                new_offset,
                data.block_size(),
                data.max_ebits(),
                sliced_offs,
                data.raw_bits().clone(),
            )?
        } else {
            BinnedData::try_new(
                new_offset,
                data.block_size(),
                data.tz(),
                data.lowers().into(),
                data.ebits().into(),
                sliced_offs,
                data.raw_bits().clone(),
            )?
        };
        Ok(Some(
            Binned::try_new(
                array.dtype().clone(),
                new_len,
                new_data,
                sliced_ids,
                sliced_validity,
            )?
            .into_array(),
        ))
    }
}

impl CompareKernel for Binned {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = lhs.data();
        if !data.is_on_host() || data.offset() != 0 {
            return Ok(None);
        }
        let Some(pb) = lhs.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        if !pb.data().is_order_preserving() {
            return Ok(None);
        }
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(prim_scalar) = constant.as_primitive_opt() else {
            return Ok(None);
        };
        // Only push down finite non-zero f64/f32 constants (avoids NaN / -0.0 == +0.0 edge cases).
        let tz = data.tz();
        let pow2_table = data.is_pow2_table();
        let len = lhs.len();
        let nullability = lhs.dtype().nullability() | rhs.dtype().nullability();
        let validity = Binned::validity(lhs)?;

        let mut signed_neg_under_pow2 = false;
        let c_ord = match lhs.dtype().as_ptype() {
            PType::F64 => {
                let Some(v) = prim_scalar.typed_value::<f64>() else {
                    return Ok(None);
                };
                if !v.is_finite() || v == 0.0 {
                    return Ok(None);
                }
                // If `v` has fewer trailing zeros than `tz`, bail to fallback for exact rounding.
                if tz > 0 && (v.to_bits() & ((1u64 << tz) - 1)) != 0 {
                    return Ok(None);
                }
                let wm = u64::MAX >> tz;
                let tb = 1u64 << (63 - tz);
                codec::f64_to_ordered_quant(v, tz, wm, tb)
            }
            PType::F32 => {
                let Some(v) = prim_scalar.typed_value::<f32>() else {
                    return Ok(None);
                };
                if !v.is_finite() || v == 0.0 {
                    return Ok(None);
                }
                if tz > 0 && (v.to_bits() & ((1u32 << tz) - 1)) != 0 {
                    return Ok(None);
                }
                let wm = u32::MAX >> tz;
                let tb = 1u32 << (31 - tz);
                codec::f32_to_ordered_quant(v, tz, wm, tb)
            }
            PType::U8 => u64::from(prim_scalar.typed_value::<u8>().ok_or_else(|| {
                vortex_error::vortex_err!("unexpected null/mismatched scalar for u8")
            })?),
            PType::U16 => u64::from(prim_scalar.typed_value::<u16>().ok_or_else(|| {
                vortex_error::vortex_err!("unexpected null/mismatched scalar for u16")
            })?),
            PType::U32 => u64::from(prim_scalar.typed_value::<u32>().ok_or_else(|| {
                vortex_error::vortex_err!("unexpected null/mismatched scalar for u32")
            })?),
            PType::U64 => {
                let Some(v) = prim_scalar.typed_value::<u64>() else {
                    return Ok(None);
                };
                v
            }
            PType::I8 => {
                let Some(v) = prim_scalar.typed_value::<i8>() else {
                    return Ok(None);
                };
                if pow2_table {
                    if v < 0 {
                        signed_neg_under_pow2 = true;
                        0
                    } else {
                        v as u64
                    }
                } else {
                    u64::from((v as u8) ^ 0x80)
                }
            }
            PType::I16 => {
                let Some(v) = prim_scalar.typed_value::<i16>() else {
                    return Ok(None);
                };
                if pow2_table {
                    if v < 0 {
                        signed_neg_under_pow2 = true;
                        0
                    } else {
                        v as u64
                    }
                } else {
                    u64::from((v as u16) ^ 0x8000)
                }
            }
            PType::I32 => {
                let Some(v) = prim_scalar.typed_value::<i32>() else {
                    return Ok(None);
                };
                if pow2_table {
                    if v < 0 {
                        signed_neg_under_pow2 = true;
                        0
                    } else {
                        v as u64
                    }
                } else {
                    u64::from((v as u32) ^ 0x8000_0000)
                }
            }
            PType::I64 => {
                let Some(v) = prim_scalar.typed_value::<i64>() else {
                    return Ok(None);
                };
                if pow2_table {
                    if v < 0 {
                        signed_neg_under_pow2 = true;
                        0
                    } else {
                        v as u64
                    }
                } else {
                    (v as u64) ^ (1u64 << 63)
                }
            }
            PType::F16 => return Ok(None),
        };

        if signed_neg_under_pow2 {
            // Every valid element in a Pow2 signed array is >= 0 > v.
            let ans = matches!(
                operator,
                CompareOperator::Gt | CompareOperator::Gte | CompareOperator::NotEq
            );
            let out_validity = validity.union_nullability(nullability);
            let arr = if matches!(out_validity, Validity::NonNullable | Validity::AllValid) {
                ConstantArray::new(Scalar::bool(ans, nullability), len).into_array()
            } else {
                BoolArray::new(BitBuffer::full(ans, len), out_validity).into_array()
            };
            return Ok(Some(arr));
        }

        // Bail if the column may contain NaNs (IEEE-754 NaN comparisons are always false for
        // <, <=, >, >=, == and true for !=, whereas ordered_u64 puts NaNs at the extremes).
        let lowers = data.lowers();
        let ebits = data.ebits();
        let (nan_lo_max, nan_hi_min) = match lhs.dtype().as_ptype() {
            PType::F64 => {
                let wm = u64::MAX >> tz;
                let tb = 1u64 << (63 - tz);
                (
                    codec::f64_to_ordered_quant(f64::NEG_INFINITY, tz, wm, tb),
                    codec::f64_to_ordered_quant(f64::INFINITY, tz, wm, tb),
                )
            }
            PType::F32 => {
                let wm = u32::MAX >> tz;
                let tb = 1u32 << (31 - tz);
                (
                    codec::f32_to_ordered_quant(f32::NEG_INFINITY, tz, wm, tb),
                    codec::f32_to_ordered_quant(f32::INFINITY, tz, wm, tb),
                )
            }
            ptype if ptype.is_int() => (0, u64::MAX),
            _ => return Ok(None),
        };
        let last_max = {
            let last_i = lowers.len() - 1;
            let eb = ebits[last_i];
            let span = if eb == 64 { u64::MAX } else { (1u64 << eb) - 1 };
            lowers[last_i].saturating_add(span)
        };
        if lowers[0] < nan_lo_max || last_max > nan_hi_min {
            return Ok(None);
        }

        // Check out-of-range constant shortcuts (preserving nullability/validity!)
        if c_ord < lowers[0] {
            let ans = matches!(
                operator,
                CompareOperator::Gt | CompareOperator::Gte | CompareOperator::NotEq
            );
            let out_validity = validity.union_nullability(nullability);
            let arr = if matches!(out_validity, Validity::NonNullable | Validity::AllValid) {
                ConstantArray::new(Scalar::bool(ans, nullability), len).into_array()
            } else {
                let bits = if ans {
                    BitBuffer::new_set(len)
                } else {
                    BitBuffer::new_unset(len)
                };
                BoolArray::new(bits, out_validity).into_array()
            };
            return Ok(Some(arr));
        }

        // Only handle Lt / Lte / Gt / Gte via spine walk + boundary block scan
        if !matches!(
            operator,
            CompareOperator::Lt | CompareOperator::Lte | CompareOperator::Gt | CompareOperator::Gte
        ) {
            return Ok(None);
        }

        let b_idx = lowers.partition_point(|&lo| lo <= c_ord) - 1;
        let b_u8 = b_idx as u8;
        let Some((lt_bits, eq_bits)) = pb.data().eval_lt_eq(len, b_u8)? else {
            return Ok(None);
        };

        let rem_thresh = c_ord - lowers[b_idx];
        let want_strict_lt = matches!(operator, CompareOperator::Lt | CompareOperator::Gte);
        let invert = matches!(operator, CompareOperator::Gt | CompareOperator::Gte);

        let mut out_bytes = if lt_bits.offset() == 0 {
            lt_bits.inner().as_slice()[..len.div_ceil(8)].to_vec()
        } else {
            let mut v = vec![0u8; len.div_ceil(8)];
            for (i, is_lt) in lt_bits.iter().enumerate() {
                if is_lt {
                    v[i >> 3] |= 1u8 << (i & 7);
                }
            }
            v
        };
        if eq_bits.true_count() > 0 {
            let eb_b = ebits[b_idx];
            if eb_b == 0 {
                // Every row in a 0-ebit bin has value == lowers[b_idx].
                // If rem_thresh > 0, lowers[b_idx] < c_ord strictly; if rem_thresh == 0, it's
                // true only for non-strict `<=` (or `>` after inversion).
                if rem_thresh > 0 || !want_strict_lt {
                    if eq_bits.offset() == 0 {
                        for (dst, &src) in out_bytes.iter_mut().zip(eq_bits.inner().as_slice()) {
                            *dst |= src;
                        }
                    } else {
                        for (i, is_eq) in eq_bits.iter().enumerate() {
                            if is_eq {
                                out_bytes[i >> 3] |= 1u8 << (i & 7);
                            }
                        }
                    }
                }
            } else {
                let (_, eb_lut, mask_lut) = data.build_luts();
                let mask_b = mask_lut[b_idx];
                let lane_offs_host = data.raw_lane_offsets().try_to_host_sync()?;
                let raw_bits_host = data.raw_bits().try_to_host_sync()?;
                let lane_offs = lane_offs_host.as_slice();
                let raw_ptr = raw_bits_host.as_slice().as_ptr();
                let use_u64 = eb_b <= 57;

                pb.data().for_each_selected_block(
                    len,
                    |_b, start, blen| {
                        let end = (start + blen).min(len);
                        start < end && eq_bits.slice(start..end).true_count() > 0
                    },
                    |b, start, syms| {
                        let blen = syms.len();
                        let live_end = blen.min(len.saturating_sub(start));
                        let offs = codec::read_lane_offsets(lane_offs, b);
                        let (mut bo0, mut bo1, mut bo2, mut bo3) =
                            (offs[0] * 8, offs[1] * 8, offs[2] * 8, offs[3] * 8);
                        let quads = blen / 4;
                        let thresh_adj = if want_strict_lt {
                            rem_thresh
                        } else {
                            rem_thresh.saturating_add(1)
                        };
                        if use_u64 && (want_strict_lt || rem_thresh < u64::MAX) && (start & 7) == 0
                        {
                            // Branchless 8-row-at-a-time loop: zero branch mispredicts on
                            // `s == b_u8` and 1 byte OR-store per 8 rows.
                            // SAFETY: `raw_bits` has 16B slack; `out_bytes` covers `0..len`.
                            unsafe {
                                let octs = live_end / 8;
                                for o in 0..octs {
                                    let base = o * 8;
                                    let mut byte_mask = 0u8;
                                    // Quad 0 (rows base..base+4)
                                    let s0 = *syms.get_unchecked(base);
                                    let s1 = *syms.get_unchecked(base + 1);
                                    let s2 = *syms.get_unchecked(base + 2);
                                    let s3 = *syms.get_unchecked(base + 3);
                                    let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                                    let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                                    let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                                    let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                                    let h0 = u8::from(
                                        (s0 == b_u8) & (((w0 >> (bo0 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h1 = u8::from(
                                        (s1 == b_u8) & (((w1 >> (bo1 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h2 = u8::from(
                                        (s2 == b_u8) & (((w2 >> (bo2 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h3 = u8::from(
                                        (s3 == b_u8) & (((w3 >> (bo3 & 7)) & mask_b) < thresh_adj),
                                    );
                                    byte_mask |= h0 | (h1 << 1) | (h2 << 2) | (h3 << 3);
                                    bo0 += usize::from(*eb_lut.get_unchecked(usize::from(s0)));
                                    bo1 += usize::from(*eb_lut.get_unchecked(usize::from(s1)));
                                    bo2 += usize::from(*eb_lut.get_unchecked(usize::from(s2)));
                                    bo3 += usize::from(*eb_lut.get_unchecked(usize::from(s3)));
                                    // Quad 1 (rows base+4..base+8)
                                    let s4 = *syms.get_unchecked(base + 4);
                                    let s5 = *syms.get_unchecked(base + 5);
                                    let s6 = *syms.get_unchecked(base + 6);
                                    let s7 = *syms.get_unchecked(base + 7);
                                    let w4 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                                    let w5 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                                    let w6 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                                    let w7 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                                    let h4 = u8::from(
                                        (s4 == b_u8) & (((w4 >> (bo0 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h5 = u8::from(
                                        (s5 == b_u8) & (((w5 >> (bo1 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h6 = u8::from(
                                        (s6 == b_u8) & (((w6 >> (bo2 & 7)) & mask_b) < thresh_adj),
                                    );
                                    let h7 = u8::from(
                                        (s7 == b_u8) & (((w7 >> (bo3 & 7)) & mask_b) < thresh_adj),
                                    );
                                    byte_mask |= (h4 << 4) | (h5 << 5) | (h6 << 6) | (h7 << 7);
                                    bo0 += usize::from(*eb_lut.get_unchecked(usize::from(s4)));
                                    bo1 += usize::from(*eb_lut.get_unchecked(usize::from(s5)));
                                    bo2 += usize::from(*eb_lut.get_unchecked(usize::from(s6)));
                                    bo3 += usize::from(*eb_lut.get_unchecked(usize::from(s7)));
                                    *out_bytes.get_unchecked_mut((start + base) >> 3) |= byte_mask;
                                }
                                let rem_start = octs * 8;
                                let mut rem_q = rem_start;
                                while rem_q + 4 <= live_end {
                                    let s0 = *syms.get_unchecked(rem_q);
                                    let s1 = *syms.get_unchecked(rem_q + 1);
                                    let s2 = *syms.get_unchecked(rem_q + 2);
                                    let s3 = *syms.get_unchecked(rem_q + 3);
                                    if s0 == b_u8
                                        && ((raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned()
                                            >> (bo0 & 7))
                                            & mask_b)
                                            < thresh_adj
                                    {
                                        let idx = start + rem_q;
                                        *out_bytes.get_unchecked_mut(idx >> 3) |= 1u8 << (idx & 7);
                                    }
                                    if s1 == b_u8
                                        && ((raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned()
                                            >> (bo1 & 7))
                                            & mask_b)
                                            < thresh_adj
                                    {
                                        let idx = start + rem_q + 1;
                                        *out_bytes.get_unchecked_mut(idx >> 3) |= 1u8 << (idx & 7);
                                    }
                                    if s2 == b_u8
                                        && ((raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned()
                                            >> (bo2 & 7))
                                            & mask_b)
                                            < thresh_adj
                                    {
                                        let idx = start + rem_q + 2;
                                        *out_bytes.get_unchecked_mut(idx >> 3) |= 1u8 << (idx & 7);
                                    }
                                    if s3 == b_u8
                                        && ((raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned()
                                            >> (bo3 & 7))
                                            & mask_b)
                                            < thresh_adj
                                    {
                                        let idx = start + rem_q + 3;
                                        *out_bytes.get_unchecked_mut(idx >> 3) |= 1u8 << (idx & 7);
                                    }
                                    bo0 += usize::from(*eb_lut.get_unchecked(usize::from(s0)));
                                    bo1 += usize::from(*eb_lut.get_unchecked(usize::from(s1)));
                                    bo2 += usize::from(*eb_lut.get_unchecked(usize::from(s2)));
                                    bo3 += usize::from(*eb_lut.get_unchecked(usize::from(s3)));
                                    rem_q += 4;
                                }
                                for i in rem_q..live_end {
                                    let s = *syms.get_unchecked(i);
                                    let bo = match i & 3 {
                                        0 => &mut bo0,
                                        1 => &mut bo1,
                                        2 => &mut bo2,
                                        _ => &mut bo3,
                                    };
                                    let lane_bo = if i >= quads * 4 { &mut bo0 } else { bo };
                                    if s == b_u8 {
                                        let w = raw_ptr
                                            .add(*lane_bo >> 3)
                                            .cast::<u64>()
                                            .read_unaligned();
                                        if ((w >> (*lane_bo & 7)) & mask_b) < thresh_adj {
                                            let idx = start + i;
                                            *out_bytes.get_unchecked_mut(idx >> 3) |=
                                                1u8 << (idx & 7);
                                        }
                                    }
                                    *lane_bo += usize::from(*eb_lut.get_unchecked(usize::from(s)));
                                }
                            }
                        } else {
                            for q in 0..quads {
                                let base = q * 4;
                                let ss =
                                    [syms[base], syms[base + 1], syms[base + 2], syms[base + 3]];
                                let bos = [&mut bo0, &mut bo1, &mut bo2, &mut bo3];
                                for lane in 0..4 {
                                    let s = ss[lane];
                                    if s == b_u8 && base + lane < live_end {
                                        // SAFETY: `raw_bits` has 16B slack.
                                        let w = unsafe {
                                            raw_ptr
                                                .add(*bos[lane] >> 3)
                                                .cast::<u128>()
                                                .read_unaligned()
                                        };
                                        let delta = ((w >> (*bos[lane] & 7)) as u64) & mask_b;
                                        let hit = if want_strict_lt {
                                            delta < rem_thresh
                                        } else {
                                            delta <= rem_thresh
                                        };
                                        if hit {
                                            let idx = start + base + lane;
                                            out_bytes[idx >> 3] |= 1u8 << (idx & 7);
                                        }
                                    }
                                    *bos[lane] += usize::from(eb_lut[usize::from(s)]);
                                }
                            }
                            for i in (quads * 4)..live_end {
                                let s = syms[i];
                                if s == b_u8 {
                                    let w = unsafe {
                                        raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned()
                                    };
                                    let delta = ((w >> (bo0 & 7)) as u64) & mask_b;
                                    let hit = if want_strict_lt {
                                        delta < rem_thresh
                                    } else {
                                        delta <= rem_thresh
                                    };
                                    if hit {
                                        let idx = start + i;
                                        out_bytes[idx >> 3] |= 1u8 << (idx & 7);
                                    }
                                }
                                bo0 += usize::from(eb_lut[usize::from(s)]);
                            }
                        }
                    },
                )?;
            }
        }

        let frozen = BitBuffer::new(ByteBuffer::from(out_bytes), len);
        let final_bits: BitBuffer = if invert { !&frozen } else { frozen };
        Ok(Some(
            BoolArray::new(final_bits, validity.union_nullability(nullability)).into_array(),
        ))
    }
}

pub(crate) fn ordered_to_typed_primitive(
    ordered: Vec<u64>,
    ptype: PType,
    tz: u8,
    pow2_table: bool,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    Ok(match ptype {
        PType::F64 => {
            let wm = u64::MAX >> tz;
            let tb = 1u64 << (63 - tz);
            let vals: Vec<f64> = if tz == 0 {
                ordered.into_iter().map(codec::ordered_to_f64_tz0).collect()
            } else {
                ordered
                    .into_iter()
                    .map(|q| codec::ordered_quant_to_f64(q, tz, wm, tb))
                    .collect()
            };
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::F32 => {
            let wm = u32::MAX >> tz;
            let tb = 1u32 << (31 - tz);
            let vals: Vec<f32> = ordered
                .into_iter()
                .map(|q| codec::ordered_quant_to_f32(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::F16 => {
            let wm = u16::MAX >> tz;
            let tb = 1u16 << (15 - tz);
            let vals: Vec<f16> = ordered
                .into_iter()
                .map(|q| codec::ordered_quant_to_f16(q, tz, wm, tb))
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U8 => {
            let vals: Vec<u8> = ordered.into_iter().map(|q| q as u8).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U16 => {
            let vals: Vec<u16> = ordered.into_iter().map(|q| q as u16).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U32 => {
            let vals: Vec<u32> = ordered.into_iter().map(|q| q as u32).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::U64 => PrimitiveArray::new(Buffer::from(ordered), validity).into_array(),
        PType::I8 => {
            let flip = if pow2_table { 0u8 } else { 0x80u8 };
            let vals: Vec<i8> = ordered
                .into_iter()
                .map(|q| ((q as u8) ^ flip) as i8)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I16 => {
            let flip = if pow2_table { 0u16 } else { 0x8000u16 };
            let vals: Vec<i16> = ordered
                .into_iter()
                .map(|q| ((q as u16) ^ flip) as i16)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I32 => {
            let flip = if pow2_table { 0u32 } else { 0x8000_0000u32 };
            let vals: Vec<i32> = ordered
                .into_iter()
                .map(|q| ((q as u32) ^ flip) as i32)
                .collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
        PType::I64 => {
            let flip = if pow2_table { 0u64 } else { 1u64 << 63 };
            let vals: Vec<i64> = ordered.into_iter().map(|q| (q ^ flip) as i64).collect();
            PrimitiveArray::new(Buffer::from(vals), validity).into_array()
        }
    })
}

impl FilterKernel for Binned {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let len = array.len();
        if !data.is_on_host() || data.offset() != 0 {
            return Ok(None);
        }
        let Some(pb) = array.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        let true_count = mask.true_count();
        if true_count == 0 {
            let validity = Binned::validity(array)?.filter(mask)?;
            return Ok(Some(ordered_to_typed_primitive(
                Vec::new(),
                array.dtype().as_ptype(),
                data.tz(),
                data.is_pow2_table(),
                validity,
            )?));
        }
        if true_count * FULL_ARRAY_DECODE_RATIO > len {
            return Ok(None);
        }
        let Some(values) = mask.values() else {
            return Ok(None);
        };
        let indices = values.indices();
        let block_size = data.block_size();
        let (lo_lut, eb_lut, mask_lut) = data.build_luts();
        let max_ebits = data.max_ebits();
        let lane_offs_host = data.raw_lane_offsets().try_to_host_sync()?;
        let raw_bits_host = data.raw_bits().try_to_host_sync()?;
        let lane_offs = lane_offs_host.as_slice();
        let raw_bits = raw_bits_host.as_slice();

        let mut out = Vec::with_capacity(true_count);
        let mut scratch = Vec::new();
        let num_blocks = len.div_ceil(block_size);
        let mut touched = vec![false; num_blocks];
        for &idx in indices {
            if idx < len {
                touched[idx / block_size] = true;
            }
        }
        let mut cursor = 0usize;

        pb.data().for_each_selected_block(
            len,
            |b, _start, _blen| b < touched.len() && touched[b],
            |b, start, syms| {
                let blen = syms.len();
                let end = start + blen;
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                scratch.resize(blen, 0u64);
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..blen],
                );
                while cursor < indices.len() && indices[cursor] < start {
                    cursor += 1;
                }
                while cursor < indices.len() && indices[cursor] < end {
                    out.push(scratch[indices[cursor] - start]);
                    cursor += 1;
                }
            },
        )?;

        let validity = Binned::validity(array)?.filter(mask)?;
        let _ = block_size;
        Ok(Some(ordered_to_typed_primitive(
            out,
            array.dtype().as_ptype(),
            data.tz(),
            data.is_pow2_table(),
            validity,
        )?))
    }
}

impl TakeExecute for Binned {
    #[expect(clippy::cognitive_complexity)]
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let data = array.data();
        let len = array.len();
        if !data.is_on_host() || data.offset() != 0 || len == 0 {
            return Ok(None);
        }
        let Some(pb) = array.bin_ids().as_opt::<Pivco>() else {
            return Ok(None);
        };
        let take_len = indices.len();
        if take_len == 0 {
            let validity = Binned::validity(array)?.take(indices)?;
            return Ok(Some(ordered_to_typed_primitive(
                Vec::new(),
                array.dtype().as_ptype(),
                data.tz(),
                data.is_pow2_table(),
                validity,
            )?));
        }
        if take_len * FULL_ARRAY_DECODE_RATIO > len {
            return Ok(None);
        }
        let idx_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let idx_mask = idx_prim.validity()?.execute_mask(take_len, ctx)?;
        let block_size = data.block_size();
        let num_blocks = len.div_ceil(block_size);

        // Group valid (row_index, output_pos) pairs by block so each touched block decodes once.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(take_len);
        match_each_integer_ptype!(idx_prim.ptype(), |I| {
            let slice = idx_prim.as_slice::<I>();
            if idx_mask.all_true() {
                for (out_pos, &raw_i) in slice.iter().enumerate() {
                    let row = raw_i as usize;
                    pairs.push((row, out_pos));
                }
            } else {
                for (out_pos, &raw_i) in slice.iter().enumerate() {
                    if idx_mask.value(out_pos) {
                        let row = raw_i as usize;
                        pairs.push((row, out_pos));
                    }
                }
            }
        });
        pairs.sort_unstable_by_key(|&(row, _)| row);

        let mut touched = vec![false; num_blocks];
        for &(row, _) in &pairs {
            if row < len {
                touched[row / block_size] = true;
            }
        }

        let (lo_lut, eb_lut, mask_lut) = data.build_luts();
        let max_ebits = data.max_ebits();
        let lane_offs_host = data.raw_lane_offsets().try_to_host_sync()?;
        let raw_bits_host = data.raw_bits().try_to_host_sync()?;
        let lane_offs = lane_offs_host.as_slice();
        let raw_bits = raw_bits_host.as_slice();

        let mut out = vec![0u64; take_len];
        let mut scratch = Vec::new();
        let mut p_cursor = 0usize;

        pb.data().for_each_selected_block(
            len,
            |b, _start, _blen| b < touched.len() && touched[b],
            |b, start, syms| {
                let blen = syms.len();
                let end = start + blen;
                let offs = if max_ebits == 0 {
                    [0; 4]
                } else {
                    codec::read_lane_offsets(lane_offs, b)
                };
                scratch.resize(blen, 0u64);
                codec::unpack_block_4way_u64(
                    syms,
                    offs,
                    raw_bits,
                    &lo_lut,
                    &eb_lut,
                    &mask_lut,
                    max_ebits,
                    &mut scratch[..blen],
                );
                while p_cursor < pairs.len() && pairs[p_cursor].0 < start {
                    p_cursor += 1;
                }
                while p_cursor < pairs.len() && pairs[p_cursor].0 < end {
                    let (row, out_pos) = pairs[p_cursor];
                    out[out_pos] = scratch[row - start];
                    p_cursor += 1;
                }
            },
        )?;

        let validity = Binned::validity(array)?.take(indices)?;
        Ok(Some(ordered_to_typed_primitive(
            out,
            array.dtype().as_ptype(),
            data.tz(),
            data.is_pow2_table(),
            validity,
        )?))
    }
}
