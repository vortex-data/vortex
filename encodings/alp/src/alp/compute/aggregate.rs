// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use alp::ALPFloat;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::sum::Sum;
use vortex_aggregates::sum::sum;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;

use crate::ALP;
use crate::ALPArrayExt;
use crate::ALPArraySlotsExt;

/// ALP-specific `Sum`, `Max`, and `Min` aggregate kernel.
///
/// When an ALP array has no exception patches, every value is `encoded[i] * F10[f] * IF10[e]`
/// with a strictly positive constant scale factor. We therefore push `Sum`, `Max`, and `Min`
/// directly onto the integer `encoded` child and rescale the single resulting scalar once,
/// avoiding full float materialization.
#[derive(Debug)]
pub(crate) struct ALPAggregateKernel;

impl DynAggregateKernel for ALPAggregateKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(alp) = batch.as_opt::<ALP>() else {
            return Ok(None);
        };

        // Fast path: no patches, OR sparse patches (`num_patches * 8 <= len`).
        if let Some(patches) = alp.patches() {
            if !aggregate_fn.is::<Sum>() || patches.num_patches() * 8 > batch.len() {
                return Ok(None);
            }
            let opts = aggregate_fn.as_opt::<Sum>().copied().unwrap_or_default();
            let encoded_sum = sum(alp.encoded(), ctx)?;
            if encoded_sum.is_null() {
                return Ok(None);
            }
            let int_sum = encoded_sum.as_primitive().as_::<i64>().unwrap_or(0);
            let exps = alp.exponents();
            let ptype = batch.dtype().as_ptype();
            let scale = match ptype {
                PType::F32 => {
                    f64::from(f32::F10[exps.f as usize]) * f64::from(f32::IF10[exps.e as usize])
                }
                PType::F64 => f64::F10[exps.f as usize] * f64::IF10[exps.e as usize],
                _ => return Ok(None),
            };
            let indices = patches
                .indices()
                .clone()
                .execute::<vortex_array::arrays::PrimitiveArray>(ctx)?;
            let p_offset = patches.offset();
            let old_int = if let Some(fast_old) =
                vortex_fastlanes::sum_i64_at_indices(alp.encoded(), &indices, p_offset, ctx)?
            {
                fast_old
            } else {
                let rel_idx: vortex_buffer::Buffer<u64> =
                    vortex_array::match_each_unsigned_integer_ptype!(indices.ptype(), |I| {
                        indices
                            .as_slice::<I>()
                            .iter()
                            .map(|&v| (num_traits::AsPrimitive::<usize>::as_(v) - p_offset) as u64)
                            .collect()
                    });
                let rel_idx_arr = vortex_array::arrays::PrimitiveArray::new(
                    rel_idx,
                    vortex_array::validity::Validity::NonNullable,
                );
                let overwritten = alp.encoded().take(rel_idx_arr.into())?;
                let old_int_sum = sum(&overwritten, ctx)?;
                if old_int_sum.is_null() {
                    return Ok(None);
                }
                old_int_sum.as_primitive().as_::<i64>().unwrap_or(0)
            };
            let new_f64 = if let Some(pv_prim) =
                patches.values().as_opt::<vortex_array::arrays::Primitive>()
                && patches.values().all_valid(ctx)?
                && ptype == PType::F64
            {
                let mut s = 0.0f64;
                let mut saw_nan = false;
                for &v in pv_prim.as_slice::<f64>() {
                    if v.is_nan() {
                        if !opts.skip_nans {
                            saw_nan = true;
                            break;
                        }
                    } else {
                        s += v;
                    }
                }
                if saw_nan { f64::NAN } else { s }
            } else {
                let mut new_acc =
                    Accumulator::try_new(Sum, opts, patches.values().dtype().clone())?;
                new_acc.accumulate(patches.values(), ctx)?;
                let new_val_sum = new_acc.finish()?;
                if new_val_sum.is_null() {
                    return Ok(None);
                }
                let Some(v) = new_val_sum.as_primitive().as_::<f64>() else {
                    return Ok(None);
                };
                v
            };
            if new_f64.is_nan() && !opts.skip_nans {
                return Ok(Some(Scalar::primitive(f64::NAN, Nullability::Nullable)));
            }
            let result = ((i128::from(int_sum) - i128::from(old_int)) as f64) * scale + new_f64;
            return Ok(Some(Scalar::primitive(result, Nullability::Nullable)));
        }

        let exps = alp.exponents();

        if aggregate_fn.is::<Sum>() {
            let encoded_sum = sum(alp.encoded(), ctx)?;
            if encoded_sum.is_null() {
                // Integer sum overflowed i64; fall back to float accumulation.
                return Ok(None);
            }
            let int_sum = encoded_sum
                .as_primitive()
                .as_::<i64>()
                .unwrap_or(0);
            let scale = match batch.dtype().as_ptype() {
                PType::F32 => f64::from(f32::F10[exps.f as usize]) * f64::from(f32::IF10[exps.e as usize]),
                PType::F64 => f64::F10[exps.f as usize] * f64::IF10[exps.e as usize],
                _ => return Ok(None),
            };
            let result = (int_sum as f64) * scale;
            return Ok(Some(Scalar::primitive(result, Nullability::Nullable)));
        }

        if let Some(opts) = aggregate_fn.as_opt::<Max>() {
            let mut acc = Accumulator::try_new(Max, *opts, alp.encoded().dtype().clone())?;
            acc.accumulate(alp.encoded(), ctx)?;
            let encoded_max = acc.finish()?;
            if encoded_max.is_null() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let res = match batch.dtype().as_ptype() {
                PType::F32 => {
                    let v = encoded_max.as_primitive().as_::<i32>().unwrap_or(0);
                    Scalar::primitive(f32::decode_single(v, exps), Nullability::Nullable)
                }
                PType::F64 => {
                    let v = encoded_max.as_primitive().as_::<i64>().unwrap_or(0);
                    Scalar::primitive(f64::decode_single(v, exps), Nullability::Nullable)
                }
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }

        if let Some(opts) = aggregate_fn.as_opt::<Min>() {
            let mut acc = Accumulator::try_new(Min, *opts, alp.encoded().dtype().clone())?;
            acc.accumulate(alp.encoded(), ctx)?;
            let encoded_min = acc.finish()?;
            if encoded_min.is_null() {
                return Ok(Some(Scalar::null(batch.dtype().as_nullable())));
            }
            let res = match batch.dtype().as_ptype() {
                PType::F32 => {
                    let v = encoded_min.as_primitive().as_::<i32>().unwrap_or(0);
                    Scalar::primitive(f32::decode_single(v, exps), Nullability::Nullable)
                }
                PType::F64 => {
                    let v = encoded_min.as_primitive().as_::<i64>().unwrap_or(0);
                    Scalar::primitive(f64::decode_single(v, exps), Nullability::Nullable)
                }
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use vortex_aggregates::sum::Sum;
    use vortex_aggregates::sum::sum;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::alp_encode;

    fn sum_with_opts(
        arr: &vortex_array::ArrayRef,
        skip_nans: bool,
        ctx: &mut vortex_array::ExecutionCtx,
    ) -> VortexResult<vortex_array::scalar::Scalar> {
        let mut acc = Accumulator::try_new(
            Sum,
            NumericalAggregateOpts { skip_nans },
            arr.dtype().clone(),
        )?;
        acc.accumulate(arr, ctx)?;
        acc.finish()
    }

    #[test]
    fn test_alp_sum_unpatched_and_patched_and_nans() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_aggregates::initialize(&session);
        vortex_fastlanes::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // 1. Unpatched f64
        let vals: Vec<f64> = (0..2048).map(|i| 10.0 + (i as f64) * 0.25).collect();
        let prim = PrimitiveArray::new(Buffer::from(vals), Validity::NonNullable);
        let alp = alp_encode(prim.as_view(), None, &mut ctx)?.into_array();
        let got = sum(&alp, &mut ctx)?.as_primitive().as_::<f64>().unwrap();
        let exp = sum(&prim.into_array(), &mut ctx)?
            .as_primitive()
            .as_::<f64>()
            .unwrap();
        assert!((got - exp).abs() < 1e-6, "got={got} exp={exp}");

        // 2. Patched f64 with NaN patch: skip_nans=true vs skip_nans=false
        let mut vals_nan: Vec<f64> = (0..2048).map(|i| 1.5 + (i % 100) as f64 * 0.1).collect();
        vals_nan[10] = f64::NAN;
        vals_nan[500] = 1.23456789012345;
        let prim_nan = PrimitiveArray::new(Buffer::from(vals_nan), Validity::NonNullable);
        let alp_nan = alp_encode(prim_nan.as_view(), None, &mut ctx)?.into_array();

        let got_skip = sum_with_opts(&alp_nan, true, &mut ctx)?
            .as_primitive()
            .as_::<f64>()
            .unwrap();
        let exp_skip = sum_with_opts(&prim_nan.clone().into_array(), true, &mut ctx)?
            .as_primitive()
            .as_::<f64>()
            .unwrap();
        assert!((got_skip - exp_skip).abs() < 1e-6);

        let got_noskip = sum_with_opts(&alp_nan, false, &mut ctx)?
            .as_primitive()
            .as_::<f64>()
            .unwrap();
        assert!(got_noskip.is_nan(), "expected NaN with skip_nans=false");

        // 3. Nullable ALP with nulls + slice
        let vals_null: Vec<f64> = (0..2048).map(|i| (i as f64) * 0.5).collect();
        let mask: Vec<bool> = (0..2048).map(|i| i % 5 != 0).collect();
        let prim_null = PrimitiveArray::new(
            Buffer::from(vals_null),
            Validity::from_iter(mask),
        );
        let alp_null = alp_encode(prim_null.as_view(), None, &mut ctx)?
            .into_array()
            .slice(13..1500)?;
        let exp_slice = prim_null.into_array().slice(13..1500)?;
        let got_s = sum(&alp_null, &mut ctx)?.as_primitive().as_::<f64>().unwrap();
        let exp_s = sum(&exp_slice, &mut ctx)?.as_primitive().as_::<f64>().unwrap();
        assert!((got_s - exp_s).abs() < 1e-6);

        Ok(())
    }
}
