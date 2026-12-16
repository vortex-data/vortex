// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::patched::Patched;
use vortex_array::arrays::patched::PatchedArrayExt;
use vortex_array::arrays::patched::PatchedArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;

use crate::sum::Sum;

fn sum_with_opts(
    array: &ArrayRef,
    opts: NumericalAggregateOpts,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(Sum, opts, array.dtype().clone())?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

/// Patched-specific `Sum` kernel.
///
/// When patches are very sparse (`num_patches <= 512 && num_patches * 32 <= len`), computes
/// `sum(inner) - sum(inner.take(patch_indices)) + sum(patch_values)` using a single batched
/// `take` instead of per-index scalar probes or full decompression of `inner`.
#[derive(Debug)]
pub(crate) struct PatchedSumKernel;

impl DynAggregateKernel for PatchedSumKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(opts) = aggregate_fn.as_opt::<Sum>() else {
            return Ok(None);
        };
        let Some(patched) = batch.as_opt::<Patched>() else {
            return Ok(None);
        };
        if !batch.dtype().is_primitive() {
            return Ok(None);
        }

        let num_patches = patched.patch_values().len();
        if num_patches == 0 {
            return Ok(Some(sum_with_opts(patched.inner(), *opts, ctx)?));
        }
        // Only use the delta-sum fast path when patches are genuinely sparse and inner is not
        // an opaque entropy codec (where `take` would decode full chunks anyway).
        if num_patches > 512 || num_patches * 32 > batch.len() {
            return Ok(None);
        }
        let inner = patched.inner();
        let inner_id = inner.encoding_id();
        if inner_id.as_ref() == "vortex.pco" {
            return Ok(None);
        }

        let inner_sum = sum_with_opts(inner, *opts, ctx)?;
        if inner_sum.is_null() {
            return Ok(None);
        }

        let abs_patches = patched.absolute_patches(ctx)?;
        let indices_raw = abs_patches.indices().clone().execute::<PrimitiveArray>(ctx)?;
        let offset = abs_patches.offset() as u64;
        let rel_indices: Buffer<u64> = indices_raw
            .as_slice::<u64>()
            .iter()
            .map(|&i| i - offset)
            .collect();
        let rel_idx_arr = PrimitiveArray::new(rel_indices, Validity::NonNullable);
        let overwritten = inner.take(rel_idx_arr.into())?;
        let old_sum = sum_with_opts(&overwritten, *opts, ctx)?;
        let new_sum = sum_with_opts(abs_patches.values(), *opts, ctx)?;
        if old_sum.is_null() || new_sum.is_null() {
            return Ok(None);
        }

        let ptype = batch.dtype().as_ptype();
        if ptype.is_float() {
            let (Some(a), Some(b), Some(c)) = (
                inner_sum.as_primitive().as_::<f64>(),
                old_sum.as_primitive().as_::<f64>(),
                new_sum.as_primitive().as_::<f64>(),
            ) else {
                return Ok(None);
            };
            if !a.is_finite() || !b.is_finite() {
                return Ok(None);
            }
            if c.is_nan() && !opts.skip_nans {
                return Ok(Some(Scalar::primitive(f64::NAN, Nullability::Nullable)));
            }
            return Ok(Some(Scalar::primitive(a - b + c, Nullability::Nullable)));
        }

        if ptype.is_signed_int() {
            let (Some(a), Some(b), Some(c)) = (
                inner_sum.as_primitive().as_::<i64>(),
                old_sum.as_primitive().as_::<i64>(),
                new_sum.as_primitive().as_::<i64>(),
            ) else {
                return Ok(None);
            };
            let res_i128 = i128::from(a) - i128::from(b) + i128::from(c);
            return Ok(Some(match i64::try_from(res_i128) {
                Ok(res) => Scalar::primitive(res, Nullability::Nullable),
                Err(_) => Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
            }));
        }

        if ptype.is_unsigned_int() {
            let (Some(a), Some(b), Some(c)) = (
                inner_sum.as_primitive().as_::<u64>(),
                old_sum.as_primitive().as_::<u64>(),
                new_sum.as_primitive().as_::<u64>(),
            ) else {
                return Ok(None);
            };
            let Some(res) = a.checked_sub(b).and_then(|v| v.checked_add(c)) else {
                return Ok(Some(Scalar::null(DType::Primitive(
                    PType::U64,
                    Nullability::Nullable,
                ))));
            };
            return Ok(Some(Scalar::primitive(res, Nullability::Nullable)));
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::Patched;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::patches::Patches;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::sum::Sum;
    use crate::sum::sum;

    #[test]
    fn test_patched_sum_edge_cases() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // Inf in inner overwritten by finite patch: must NOT produce NaN (Inf - Inf)!
        let mut inner_vals = vec![1.0f64; 1024];
        inner_vals[42] = f64::INFINITY;
        let inner =
            PrimitiveArray::new(Buffer::from(inner_vals), Validity::NonNullable).into_array();
        let p_idx =
            PrimitiveArray::new(Buffer::from(vec![42u64]), Validity::NonNullable).into_array();
        let p_val =
            PrimitiveArray::new(Buffer::from(vec![5.0f64]), Validity::NonNullable).into_array();
        let patches = Patches::new(1024, 0, p_idx, p_val, None, &mut ctx)?;
        let patched = Patched::from_array_and_patches(inner, &patches, &mut ctx)?.into_array();

        let got = sum(&patched, &mut ctx)?.as_primitive().as_::<f64>().unwrap();
        assert!((got - 1028.0).abs() < 1e-9, "got={got}");

        // NaN patch with skip_nans=false must return NaN
        let inner2 =
            PrimitiveArray::new(Buffer::from(vec![1.0f64; 1024]), Validity::NonNullable)
                .into_array();
        let p_idx2 =
            PrimitiveArray::new(Buffer::from(vec![10u64]), Validity::NonNullable).into_array();
        let p_val2 =
            PrimitiveArray::new(Buffer::from(vec![f64::NAN]), Validity::NonNullable).into_array();
        let patches2 = Patches::new(1024, 0, p_idx2, p_val2, None, &mut ctx)?;
        let patched2 = Patched::from_array_and_patches(inner2, &patches2, &mut ctx)?.into_array();

        let mut acc = Accumulator::try_new(
            Sum,
            NumericalAggregateOpts { skip_nans: false },
            patched2.dtype().clone(),
        )?;
        acc.accumulate(&patched2, &mut ctx)?;
        let got_nan = acc.finish()?.as_primitive().as_::<f64>().unwrap();
        assert!(got_nan.is_nan(), "expected NaN when skip_nans=false");

        Ok(())
    }
}
