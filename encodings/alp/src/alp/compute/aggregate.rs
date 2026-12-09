// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use alp::ALPFloat;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::fns::max::Max;
use vortex_array::aggregate_fn::fns::min::Min;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::fns::sum::sum;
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
            let rel_idx: vortex_buffer::Buffer<u64> = vortex_array::match_each_unsigned_integer_ptype!(
                indices.ptype(),
                |I| {
                    indices
                        .as_slice::<I>()
                        .iter()
                        .map(|&v| (num_traits::AsPrimitive::<usize>::as_(v) - p_offset) as u64)
                        .collect()
                }
            );
            let rel_idx_arr = vortex_array::arrays::PrimitiveArray::new(
                rel_idx,
                vortex_array::validity::Validity::NonNullable,
            );
            let overwritten = alp.encoded().take(rel_idx_arr.into())?;
            let old_int_sum = sum(&overwritten, ctx)?;
            let new_val_sum = sum(patches.values(), ctx)?;
            if old_int_sum.is_null() || new_val_sum.is_null() {
                return Ok(None);
            }
            let old_int = old_int_sum.as_primitive().as_::<i64>().unwrap_or(0);
            let Some(new_f64) = new_val_sum.as_primitive().as_::<f64>() else {
                return Ok(None);
            };
            if new_f64.is_nan() && !opts.skip_nans {
                return Ok(Some(Scalar::primitive(f64::NAN, Nullability::Nullable)));
            }
            let result = ((int_sum - old_int) as f64) * scale + new_f64;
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
