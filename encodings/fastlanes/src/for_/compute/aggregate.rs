// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::AsPrimitive;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::sum::Sum;
use vortex_aggregates::sum::sum;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::Slice;
use vortex_array::arrays::slice::SliceArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::BitWidthsView;
use crate::FL_CHUNK_SIZE;
use crate::FoR;
use crate::FoRArrayExt;
use crate::FoRArraySlotsExt;
use crate::FoRReferences;

fn eval_max(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
    opts: NumericalAggregateOpts,
) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(Max, opts, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

fn eval_min(
    array: &ArrayRef,
    ctx: &mut ExecutionCtx,
    opts: NumericalAggregateOpts,
) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(Min, opts, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

/// FoR-specific `Sum`, `Max`, and `Min` kernel for single-reference (`Global`) FoR arrays.
///
/// Pushes the aggregate directly into the `encoded` child (`BitPacked` or `Primitive`) and
/// adjusts the single resulting scalar by `ref` (or `valid_count * ref` for `Sum`), avoiding
/// per-element additions and decoded array allocations whenever no wrapping occurs.
#[derive(Debug)]
pub(crate) struct FoRAggregateKernel;

impl DynAggregateKernel for FoRAggregateKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(array) = batch.as_opt::<FoR>() else {
            return Ok(None);
        };

        let ptype = batch.dtype().as_ptype();
        let encoded = array.encoded();

        // Fast path for per-chunk FoR.v2 (`FoRReferences::Blocked`):
        // `sum(FoR.v2) = sum(encoded) + sum_c(valid_count_c * refs[c])`,
        // avoiding per-element additions and full decoded allocations.
        if let FoRReferences::Blocked(refs_arr) = array.references() {
            if !aggregate_fn.is::<Sum>() {
                return Ok(None);
            }
            let validity = batch.validity()?.execute_mask(batch.len(), ctx)?;
            if validity.all_false() {
                let zero = if ptype.is_unsigned_int() {
                    Scalar::primitive(0u64, Nullability::Nullable)
                } else {
                    Scalar::primitive(0i64, Nullability::Nullable)
                };
                return Ok(Some(zero));
            }
            // Verify wrap-freedom in O(chunks) when `encoded` is an unpatched BitPacked array
            // with max_bw <= T::BITS - 2 (so every residual is non-negative and bounded by 2^bw).
            let Some(max_enc_bound) = bitpacked_max_residual_bound(encoded, ctx)? else {
                return Ok(None);
            };
            let refs = refs_arr.clone().execute::<PrimitiveArray>(ctx)?;
            let enc_sum = sum(encoded, ctx)?;
            if enc_sum.is_null() {
                return Ok(None);
            }
            let offset = usize::from(array.offset());
            let len = array.len();
            return sum_blocked_for(ptype, &enc_sum, &refs, max_enc_bound, offset, len, &validity);
        }

        let FoRReferences::Global(reference) = array.references() else {
            return Ok(None);
        };

        if aggregate_fn.is::<Sum>() {
            let valid_count = batch.validity()?.execute_mask(batch.len(), ctx)?.true_count();
            if valid_count == 0 {
                let zero = if ptype.is_unsigned_int() {
                    Scalar::primitive(0u64, Nullability::Nullable)
                } else {
                    Scalar::primitive(0i64, Nullability::Nullable)
                };
                return Ok(Some(zero));
            }

            // Fast direct path for all-valid `i64` `FoR(Global, [Slice*] BitPacked(Global))`:
            // peels `Slice` without invoking `BitPacked::slice` / `Patches::slice` or inner
            // `Accumulator` dispatch!
            let enc_sum = if ptype == PType::I64 && valid_count == batch.len() {
                let mut sl_start = 0usize;
                let mut cur = encoded.clone();
                while let Some(sl) = cur.as_opt::<Slice>() {
                    sl_start += sl.slice_range().start;
                    cur = sl.child().clone();
                }
                if let Some(bp) = cur.as_opt::<BitPacked>()
                    && let Some(direct) =
                        crate::bitpacking::compute::aggregate::try_sum_global_slice_in_register_i64(
                            bp,
                            sl_start,
                            batch.len(),
                            ctx,
                        )?
                {
                    direct
                } else {
                    sum(encoded, ctx)?
                }
            } else {
                sum(encoded, ctx)?
            };
            if enc_sum.is_null() {
                return Ok(None);
            }

            if ptype.is_unsigned_int() {
                let Some(ref_val) = reference.as_primitive().as_::<u64>() else {
                    return Ok(None);
                };
                let type_max = unsigned_max(ptype);
                let bound_ok = if let Some(max_bound) = bitpacked_max_residual_bound(encoded, ctx)? {
                    ref_val.checked_add(max_bound).is_some_and(|s| s <= type_max)
                } else if let Some(enc_max_s) = eval_max(encoded, ctx, Default::default())?
                    .as_primitive()
                    .as_::<u64>()
                {
                    ref_val.checked_add(enc_max_s).is_some_and(|s| s <= type_max)
                } else {
                    false
                };
                if !bound_ok {
                    return Ok(None);
                }
                let Some(s_enc) = enc_sum.as_primitive().as_::<u64>() else {
                    return Ok(None);
                };
                let total = (valid_count as u64)
                    .checked_mul(ref_val)
                    .and_then(|offset| s_enc.checked_add(offset));
                return Ok(Some(match total {
                    Some(v) => Scalar::primitive(v, Nullability::Nullable),
                    None => Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
                }));
            } else if ptype.is_signed_int() {
                let Some(ref_val) = reference.as_primitive().as_::<i64>() else {
                    return Ok(None);
                };
                let (type_min, type_max) = signed_bounds(ptype);
                let bound_ok = if let Some(max_bound) = bitpacked_max_residual_bound(encoded, ctx)? {
                    ref_val >= type_min
                        && ref_val
                            .checked_add(max_bound as i64)
                            .is_some_and(|v| v >= type_min && v <= type_max)
                } else {
                    let Some(enc_min_s) = eval_min(encoded, ctx, Default::default())?
                        .as_primitive()
                        .as_::<i64>()
                    else {
                        return Ok(None);
                    };
                    let Some(enc_max_s) = eval_max(encoded, ctx, Default::default())?
                        .as_primitive()
                        .as_::<i64>()
                    else {
                        return Ok(None);
                    };
                    ref_val
                        .checked_add(enc_min_s)
                        .is_some_and(|v| v >= type_min && v <= type_max)
                        && ref_val
                            .checked_add(enc_max_s)
                            .is_some_and(|v| v >= type_min && v <= type_max)
                };
                if !bound_ok {
                    return Ok(None);
                }
                let Some(s_enc) = enc_sum.as_primitive().as_::<i64>() else {
                    return Ok(None);
                };
                let total_i128 = i128::from(s_enc) + (valid_count as i128) * i128::from(ref_val);
                return Ok(Some(match i64::try_from(total_i128) {
                    Ok(v) => Scalar::primitive(v, Nullability::Nullable),
                    Err(_) => Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
                }));
            }
            return Ok(None);
        }

        if let Some(opts) = aggregate_fn.as_opt::<Max>() {
            let enc_min = eval_min(encoded, ctx, *opts)?;
            if enc_min.is_null() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let enc_max = eval_max(encoded, ctx, *opts)?;
            return add_no_wrap(ptype, &enc_min, &enc_max, &enc_max, reference);
        }

        if let Some(opts) = aggregate_fn.as_opt::<Min>() {
            let enc_min = eval_min(encoded, ctx, *opts)?;
            if enc_min.is_null() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let enc_max = eval_max(encoded, ctx, *opts)?;
            return add_no_wrap(ptype, &enc_min, &enc_max, &enc_min, reference);
        }

        Ok(None)
    }
}

fn bitpacked_max_residual_bound(
    encoded: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<u64>> {
    // Peel any lazy `Slice` wrapper: a bound on the unsliced BitPacked is strictly conservative
    // for any slice of it.
    let mut cur = encoded;
    while let Some(sl) = cur.as_opt::<Slice>() {
        cur = sl.child();
    }
    let Some(bp) = cur.as_opt::<BitPacked>() else {
        return Ok(None);
    };
    let ptype = encoded.dtype().as_ptype();
    let type_bits = ptype.byte_width() * 8;
    let max_bw: usize = match bp.bit_widths() {
        BitWidthsView::Global(bw) => usize::from(bw),
        BitWidthsView::Blocked(offsets_arr) => {
            let offsets_prim = offsets_arr.clone().execute::<PrimitiveArray>(ctx)?;
            match_each_unsigned_integer_ptype!(offsets_prim.ptype(), |O| {
                offsets_prim
                    .as_slice::<O>()
                    .windows(2)
                    .map(|w| {
                        (AsPrimitive::<usize>::as_(w[1]) - AsPrimitive::<usize>::as_(w[0])) / 128
                    })
                    .max()
                    .unwrap_or(0)
            })
        }
    };
    if max_bw + 2 > type_bits {
        return Ok(None);
    }
    let mut bound = (1u64 << max_bw) - 1;
    // If patches are present, fold the max patch value in O(num_patches) so we still avoid
    // scanning the full BitPacked array for min/max!
    if let Some(p) = bp.patches() {
        let pvals = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        if !pvals.all_valid(ctx)? {
            return Ok(None);
        }
        if ptype.is_signed_int() {
            let mut pmax = bound as i64;
            let mut has_neg = false;
            match ptype {
                PType::I8 => {
                    for &v in pvals.as_slice::<i8>() {
                        if v < 0 { has_neg = true; break; }
                        pmax = pmax.max(i64::from(v));
                    }
                }
                PType::I16 => {
                    for &v in pvals.as_slice::<i16>() {
                        if v < 0 { has_neg = true; break; }
                        pmax = pmax.max(i64::from(v));
                    }
                }
                PType::I32 => {
                    for &v in pvals.as_slice::<i32>() {
                        if v < 0 { has_neg = true; break; }
                        pmax = pmax.max(i64::from(v));
                    }
                }
                PType::I64 => {
                    for &v in pvals.as_slice::<i64>() {
                        if v < 0 { has_neg = true; break; }
                        pmax = pmax.max(v);
                    }
                }
                _ => return Ok(None),
            }
            if has_neg {
                return Ok(None);
            }
            bound = pmax as u64;
        } else {
            let pmax = match_each_unsigned_integer_ptype!(ptype, |U| {
                pvals
                    .as_slice::<U>()
                    .iter()
                    .map(|&v| AsPrimitive::<u64>::as_(v))
                    .max()
                    .unwrap_or(0)
            });
            bound = bound.max(pmax);
        }
    }
    Ok(Some(bound))
}

fn sum_blocked_for(
    ptype: PType,
    enc_sum: &Scalar,
    refs: &PrimitiveArray,
    max_enc_bound: u64,
    offset: usize,
    len: usize,
    validity: &Mask,
) -> VortexResult<Option<Scalar>> {
    let bits = match validity {
        Mask::Values(v) => Some(v.bit_buffer()),
        _ => None,
    };

    if ptype.is_unsigned_int() {
        let Some(mut acc) = enc_sum.as_primitive().as_::<u64>() else {
            return Ok(None);
        };
        let tmax = unsigned_max(ptype);
        let mut out_idx = 0usize;
        let num_chunks = refs.len();
        for c in 0..num_chunks {
            let start_in_c = if c == 0 { offset } else { 0 };
            let remaining = len - out_idx;
            if remaining == 0 {
                break;
            }
            let count = (FL_CHUNK_SIZE - start_in_c).min(remaining);
            let r = match ptype {
                PType::U8 => u64::from(refs.as_slice::<u8>()[c]),
                PType::U16 => u64::from(refs.as_slice::<u16>()[c]),
                PType::U32 => u64::from(refs.as_slice::<u32>()[c]),
                PType::U64 => refs.as_slice::<u64>()[c],
                _ => return Ok(None),
            };
            if r.checked_add(max_enc_bound).is_none_or(|s| s > tmax) {
                return Ok(None);
            }
            let valid_in_c = match bits {
                Some(bb) => bb.slice(out_idx..out_idx + count).true_count() as u64,
                None => count as u64,
            };
            let Some(next) = valid_in_c.checked_mul(r).and_then(|o| acc.checked_add(o)) else {
                return Ok(Some(Scalar::null(DType::Primitive(
                    PType::U64,
                    Nullability::Nullable,
                ))));
            };
            acc = next;
            out_idx += count;
        }
        return Ok(Some(Scalar::primitive(acc, Nullability::Nullable)));
    }

    if ptype.is_signed_int() {
        let Some(enc_i64) = enc_sum.as_primitive().as_::<i64>() else {
            return Ok(None);
        };
        let mut acc: i128 = i128::from(enc_i64);
        let (tmin, tmax) = signed_bounds(ptype);
        let bound_i64 = max_enc_bound as i64;
        let mut out_idx = 0usize;
        let num_chunks = refs.len();
        for c in 0..num_chunks {
            let start_in_c = if c == 0 { offset } else { 0 };
            let remaining = len - out_idx;
            if remaining == 0 {
                break;
            }
            let count = (FL_CHUNK_SIZE - start_in_c).min(remaining);
            let r = match ptype {
                PType::I8 => i64::from(refs.as_slice::<i8>()[c]),
                PType::I16 => i64::from(refs.as_slice::<i16>()[c]),
                PType::I32 => i64::from(refs.as_slice::<i32>()[c]),
                PType::I64 => refs.as_slice::<i64>()[c],
                _ => return Ok(None),
            };
            if r < tmin || r.checked_add(bound_i64).is_none_or(|s| s > tmax) {
                return Ok(None);
            }
            let valid_in_c = match bits {
                Some(bb) => bb.slice(out_idx..out_idx + count).true_count() as i128,
                None => count as i128,
            };
            acc += valid_in_c * i128::from(r);
            out_idx += count;
        }
        return Ok(Some(match i64::try_from(acc) {
            Ok(v) => Scalar::primitive(v, Nullability::Nullable),
            Err(_) => Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
        }));
    }

    Ok(None)
}

/// Zero-allocation helper for `ALPAggregateKernel`: computes the `i64` sum of `encoded` at the
/// sorted unsigned `indices` (minus `idx_offset`) without materializing a `take()` array.
///
/// Supports `FoR(Global, BitPacked(Global))` (with optional `Slice` wrappers) and
/// `ChunkDelta(bases, ZigZag(BitPacked(Global)))` on all-valid `i64` arrays.
pub fn sum_i64_at_indices(
    encoded: &ArrayRef,
    indices: &PrimitiveArray,
    idx_offset: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<i64>> {
    if encoded.dtype().as_ptype() != PType::I64 || !encoded.all_valid(ctx)? {
        return Ok(None);
    }

    // Peel any outer lazy `Slice` wrappers around `FoR` or `ChunkDelta`!
    let mut outer_slice_start = 0usize;
    let mut cur_enc = encoded.clone();
    while let Some(sl) = cur_enc.as_opt::<Slice>() {
        outer_slice_start += sl.slice_range().start;
        cur_enc = sl.child().clone();
    }

    // Case 1: `[Slice*] FoR(Global, [Slice*] BitPacked(Global, with or without patches))`
    if let Some(for_arr) = cur_enc.as_opt::<FoR>()
        && let FoRReferences::Global(reference) = for_arr.references()
        && let Some(ref_val) = reference.as_primitive().as_::<i64>()
    {
        let mut slice_start = outer_slice_start;
        let mut cur = for_arr.encoded().clone();
        while let Some(sl) = cur.as_opt::<Slice>() {
            slice_start += sl.slice_range().start;
            cur = sl.child().clone();
        }
        if let Some(bp) = cur.as_opt::<BitPacked>()
            && let BitWidthsView::Global(bw_u8) = bp.bit_widths()
        {
            let bw = usize::from(bw_u8);
            let mask = if bw == 0 { 0u64 } else { (1u64 << bw) - 1 };
            let bp_offset = usize::from(bp.offset()) + slice_start;
            let packed = bp.packed_slice::<u64>();
            let chunk_words = 16 * bw;
            let mut total: i128 = 0;

            if let Some(p) = bp.patches() {
                let po = p.offset();
                let pi = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
                let pv = p.values().clone().execute::<PrimitiveArray>(ctx)?;
                let pv_slice = pv.as_slice::<i64>();
                let mut p_cursor = 0usize;
                // Hoist BOTH `indices.ptype()` and `pi.ptype()` outside the hot loop!
                match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
                    match_each_unsigned_integer_ptype!(pi.ptype(), |PI| {
                        let pislice = pi.as_slice::<PI>();
                        for &raw in indices.as_slice::<I>() {
                            let rel = AsPrimitive::<usize>::as_(raw) - idx_offset;
                            let logical_in_bp = slice_start + rel;
                            while p_cursor < pislice.len()
                                && (AsPrimitive::<usize>::as_(pislice[p_cursor]) - po)
                                    < logical_in_bp
                            {
                                p_cursor += 1;
                            }
                            let v = if p_cursor < pislice.len()
                                && (AsPrimitive::<usize>::as_(pislice[p_cursor]) - po)
                                    == logical_in_bp
                            {
                                pv_slice[p_cursor]
                            } else if bw == 0 {
                                0i64
                            } else {
                                let phys = bp_offset + rel;
                                let c = phys / FL_CHUNK_SIZE;
                                let pos = phys % FL_CHUNK_SIZE;
                                let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
                                unsafe {
                                    crate::bitpacking::compute::aggregate::unpack_single_u64_fast(
                                        bw, mask, chunk, pos,
                                    ) as i64
                                }
                            };
                            total += i128::from(v.wrapping_add(ref_val));
                        }
                    });
                });
            } else if bw == 0 {
                total = (indices.len() as i128) * i128::from(ref_val);
            } else {
                match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
                    for &raw in indices.as_slice::<I>() {
                        let rel = AsPrimitive::<usize>::as_(raw) - idx_offset;
                        let phys = bp_offset + rel;
                        let c = phys / FL_CHUNK_SIZE;
                        let pos = phys % FL_CHUNK_SIZE;
                        let chunk = &packed[c * chunk_words..(c + 1) * chunk_words];
                        let v = unsafe {
                            crate::bitpacking::compute::aggregate::unpack_single_u64_fast(
                                bw, mask, chunk, pos,
                            ) as i64
                        };
                        total += i128::from(v.wrapping_add(ref_val));
                    }
                });
            }
            return Ok(i64::try_from(total).ok());
        }
    }

    Ok(None)
}

fn unsigned_max(ptype: PType) -> u64 {
    match ptype {
        PType::U8 => u64::from(u8::MAX),
        PType::U16 => u64::from(u16::MAX),
        PType::U32 => u64::from(u32::MAX),
        PType::U64 => u64::MAX,
        _ => 0,
    }
}

fn signed_bounds(ptype: PType) -> (i64, i64) {
    match ptype {
        PType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        PType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        PType::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        PType::I64 => (i64::MIN, i64::MAX),
        _ => (0, 0),
    }
}

fn add_no_wrap(
    ptype: PType,
    enc_min: &Scalar,
    enc_max: &Scalar,
    target: &Scalar,
    reference: &Scalar,
) -> VortexResult<Option<Scalar>> {
    if ptype.is_unsigned_int() {
        let Some(r) = reference.as_primitive().as_::<u64>() else {
            return Ok(None);
        };
        let Some(hi) = enc_max.as_primitive().as_::<u64>() else {
            return Ok(None);
        };
        if r.checked_add(hi).is_none_or(|v| v > unsigned_max(ptype)) {
            return Ok(None);
        }
        let Some(t) = target.as_primitive().as_::<u64>() else {
            return Ok(None);
        };
        let v = t + r;
        let s = match ptype {
            PType::U8 => Scalar::primitive(v as u8, Nullability::Nullable),
            PType::U16 => Scalar::primitive(v as u16, Nullability::Nullable),
            PType::U32 => Scalar::primitive(v as u32, Nullability::Nullable),
            PType::U64 => Scalar::primitive(v, Nullability::Nullable),
            _ => return Ok(None),
        };
        return Ok(Some(s));
    }

    if ptype.is_signed_int() {
        let Some(r) = reference.as_primitive().as_::<i64>() else {
            return Ok(None);
        };
        let Some(lo) = enc_min.as_primitive().as_::<i64>() else {
            return Ok(None);
        };
        let Some(hi) = enc_max.as_primitive().as_::<i64>() else {
            return Ok(None);
        };
        let (tmin, tmax) = signed_bounds(ptype);
        if !r.checked_add(lo).is_some_and(|v| v >= tmin && v <= tmax)
            || !r.checked_add(hi).is_some_and(|v| v >= tmin && v <= tmax)
        {
            return Ok(None);
        }
        let Some(t) = target.as_primitive().as_::<i64>() else {
            return Ok(None);
        };
        let v = t + r;
        let s = match ptype {
            PType::I8 => Scalar::primitive(v as i8, Nullability::Nullable),
            PType::I16 => Scalar::primitive(v as i16, Nullability::Nullable),
            PType::I32 => Scalar::primitive(v as i32, Nullability::Nullable),
            PType::I64 => Scalar::primitive(v, Nullability::Nullable),
            _ => return Ok(None),
        };
        return Ok(Some(s));
    }

    Ok(None)
}
