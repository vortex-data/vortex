// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Dict;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::sum::Sum;

/// Maximum dictionary size for histogram-based `Sum` over `Dict` arrays.
const MAX_DICT_SUM_VALUES: usize = 4096;

/// Dict-specific `Sum` kernel using a code-frequency histogram.
///
/// For small primitive dictionaries, counts how many times each dictionary code appears and
/// accumulates `values[k] * counts[k]` instead of gathering a full decoded array.
#[derive(Debug)]
pub(crate) struct DictSumKernel;

impl DynAggregateKernel for DictSumKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(opts) = aggregate_fn.as_opt::<Sum>() else {
            return Ok(None);
        };
        let Some(dict) = batch.as_opt::<Dict>() else {
            return Ok(None);
        };
        if !batch.dtype().is_primitive() || dict.values().len() > MAX_DICT_SUM_VALUES {
            return Ok(None);
        }

        let ptype = batch.dtype().as_ptype();
        if dict.is_empty() {
            return Ok(Some(zero_sum(ptype)));
        }

        let codes_validity = dict.codes().validity()?.execute_mask(dict.len(), ctx)?;
        if codes_validity.all_false() {
            return Ok(Some(zero_sum(ptype)));
        }

        let codes = dict.codes().clone().execute::<PrimitiveArray>(ctx)?;
        if !codes.ptype().is_unsigned_int() {
            return Ok(None);
        }
        let values = dict.values().clone().execute::<PrimitiveArray>(ctx)?;
        let values_validity = values.validity()?.execute_mask(values.len(), ctx)?;

        let mut counts = vec![0u64; values.len()];
        match_each_unsigned_integer_ptype!(codes.ptype(), |C| {
            count_codes(codes.as_slice::<C>(), &codes_validity, &mut counts);
        });

        let result = match ptype {
            PType::F32 => {
                sum_float::<f32>(values.as_slice(), &values_validity, &counts, opts.skip_nans)
            }
            PType::F64 => {
                sum_float::<f64>(values.as_slice(), &values_validity, &counts, opts.skip_nans)
            }
            PType::U8 => sum_unsigned::<u8>(values.as_slice(), &values_validity, &counts),
            PType::U16 => sum_unsigned::<u16>(values.as_slice(), &values_validity, &counts),
            PType::U32 => sum_unsigned::<u32>(values.as_slice(), &values_validity, &counts),
            PType::U64 => sum_unsigned::<u64>(values.as_slice(), &values_validity, &counts),
            PType::I8 => sum_signed::<i8>(values.as_slice(), &values_validity, &counts),
            PType::I16 => sum_signed::<i16>(values.as_slice(), &values_validity, &counts),
            PType::I32 => sum_signed::<i32>(values.as_slice(), &values_validity, &counts),
            PType::I64 => sum_signed::<i64>(values.as_slice(), &values_validity, &counts),
            _ => return Ok(None),
        };
        Ok(Some(result))
    }
}

fn zero_sum(ptype: PType) -> Scalar {
    if ptype.is_float() {
        Scalar::primitive(0.0f64, Nullability::Nullable)
    } else if ptype.is_unsigned_int() {
        Scalar::primitive(0u64, Nullability::Nullable)
    } else {
        Scalar::primitive(0i64, Nullability::Nullable)
    }
}

fn count_codes<C: AsPrimitive<usize>>(codes: &[C], validity: &Mask, counts: &mut [u64]) {
    match validity {
        Mask::AllTrue(_) => {
            for &c in codes {
                counts[c.as_()] += 1;
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(vals) => {
            for &idx in vals.indices() {
                counts[codes[idx].as_()] += 1;
            }
        }
    }
}

fn sum_float<T: Copy + Into<f64>>(
    values: &[T],
    val_validity: &Mask,
    counts: &[u64],
    skip_nans: bool,
) -> Scalar {
    let mut acc = 0.0f64;
    for (k, &cnt) in counts.iter().enumerate() {
        if cnt == 0 || !val_validity.value(k) {
            continue;
        }
        let v: f64 = values[k].into();
        if v.is_nan() {
            if skip_nans {
                continue;
            }
            return Scalar::primitive(f64::NAN, Nullability::Nullable);
        }
        acc += v * (cnt as f64);
    }
    Scalar::primitive(acc, Nullability::Nullable)
}

fn sum_unsigned<T: Copy + Into<u64>>(
    values: &[T],
    val_validity: &Mask,
    counts: &[u64],
) -> Scalar {
    let mut acc = 0u64;
    for (k, &cnt) in counts.iter().enumerate() {
        if cnt == 0 || !val_validity.value(k) {
            continue;
        }
        let v: u64 = values[k].into();
        match v.checked_mul(cnt).and_then(|p| acc.checked_add(p)) {
            Some(s) => acc = s,
            None => return Scalar::null(DType::Primitive(PType::U64, Nullability::Nullable)),
        }
    }
    Scalar::primitive(acc, Nullability::Nullable)
}

fn sum_signed<T: Copy + Into<i64>>(
    values: &[T],
    val_validity: &Mask,
    counts: &[u64],
) -> Scalar {
    let mut acc = 0i64;
    for (k, &cnt) in counts.iter().enumerate() {
        if cnt == 0 || !val_validity.value(k) {
            continue;
        }
        let v: i64 = values[k].into();
        match i64::try_from(cnt)
            .ok()
            .and_then(|c| v.checked_mul(c))
            .and_then(|p| acc.checked_add(p))
        {
            Some(s) => acc = s,
            None => return Scalar::null(DType::Primitive(PType::I64, Nullability::Nullable)),
        }
    }
    Scalar::primitive(acc, Nullability::Nullable)
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::sum::Sum;
    use crate::sum::sum;

    #[test]
    fn test_dict_sum_edge_cases() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        crate::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        // Unreferenced NaN in dictionary values must NOT poison skip_nans=false
        let values = PrimitiveArray::new(
            Buffer::from(vec![1.5f64, 2.5, f64::NAN]),
            Validity::NonNullable,
        )
        .into_array();
        let codes = PrimitiveArray::new(Buffer::from(vec![0u32, 1, 0, 1]), Validity::NonNullable)
            .into_array();
        let dict = DictArray::try_new(codes, values)?.into_array();

        let mut acc = Accumulator::try_new(
            Sum,
            NumericalAggregateOpts { skip_nans: false },
            dict.dtype().clone(),
        )?;
        acc.accumulate(&dict, &mut ctx)?;
        let res = acc.finish()?.as_primitive().as_::<f64>().unwrap();
        assert!((res - 8.0).abs() < 1e-12);

        // Integer overflow returns nullable null scalar
        let ovf_vals = PrimitiveArray::new(Buffer::from(vec![i64::MAX / 2]), Validity::NonNullable)
            .into_array();
        let ovf_codes =
            PrimitiveArray::new(Buffer::from(vec![0u32; 5]), Validity::NonNullable).into_array();
        let ovf_dict = DictArray::try_new(ovf_codes, ovf_vals)?.into_array();
        let s = sum(&ovf_dict, &mut ctx)?;
        assert!(s.is_null() && s.dtype().is_nullable());

        Ok(())
    }
}
