// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Whole-array primitive sums over dictionary-encoded arrays.
//!
//! Counts how often each code occurs, then adds each valid value multiplied by its count, so the
//! values are never expanded to the length of the array. Overflow checks and floating-point
//! rounding match the run-end sum, which weighs a value by its run length the same way.

use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::Dict;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::match_each_native_ptype;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::scalar::PValue;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::runend::sum::add_float_run;
use crate::runend::sum::add_signed_run;
use crate::runend::sum::add_unsigned_run;
use crate::runend::sum::empty_partial;
use crate::runend::sum::partial_scalar;
use crate::sum::Sum;
use crate::sum_v2::SumV2;

/// Decline dictionaries with more than one value per this many codes: counting the codes then
/// costs about as much as decoding them.
const MAX_VALUES_PER_CODE: usize = 4;

/// Whole-array primitive sum kernel for [`Dict`].
#[derive(Debug)]
pub(crate) struct DictSumKernel;

impl DynAggregateKernel for DictSumKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !batch.dtype().is_primitive() {
            return Ok(None);
        }

        let Some(options) = aggregate_fn
            .as_opt::<Sum>()
            .or_else(|| aggregate_fn.as_opt::<SumV2>())
            .copied()
        else {
            return Ok(None);
        };

        let Some(dict) = batch.as_opt::<Dict>() else {
            return Ok(None);
        };

        if batch.is_empty() {
            return Ok(Some(empty_partial(aggregate_fn, batch.dtype())?));
        }

        if !dict.codes().dtype().is_unsigned_int()
            || dict.values().len() * MAX_VALUES_PER_CODE > dict.codes().len()
        {
            return Ok(None);
        }

        let codes = dict.codes().clone().execute::<PrimitiveArray>(ctx)?;
        let code_validity = codes.as_ref().validity()?.execute_mask(codes.len(), ctx)?;
        let values = dict.values().clone().execute::<PrimitiveArray>(ctx)?;
        let value_validity = values
            .as_ref()
            .validity()?
            .execute_mask(values.len(), ctx)?;

        let counts = match_each_unsigned_integer_ptype!(codes.ptype(), |C| {
            count_codes(codes.as_slice::<C>(), &code_validity, values.len())
        });

        let (sum, is_empty) = match_each_native_ptype!(values.ptype(),
            unsigned: |T| {
                sum_counted(values.as_slice::<T>(), &value_validity, &counts, add_unsigned_run::<T>)
            },
            signed: |T| {
                sum_counted(values.as_slice::<T>(), &value_validity, &counts, add_signed_run::<T>)
            },
            floating: |T| {
                sum_counted(values.as_slice::<T>(), &value_validity, &counts, |sum, value, len| {
                    add_float_run(sum, value, len, options.skip_nans)
                })
            }
        );

        Ok(Some(partial_scalar(aggregate_fn, sum, is_empty)?))
    }
}

/// Count the valid occurrences of each code.
fn count_codes<C: AsPrimitive<usize>>(codes: &[C], validity: &Mask, n_values: usize) -> Vec<usize> {
    let mut counts = vec![0usize; n_values];
    match validity {
        Mask::AllTrue(_) => {
            for code in codes {
                counts[code.as_()] += 1;
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(validity) => {
            for index in validity.bit_buffer().set_indices() {
                counts[codes[index].as_()] += 1;
            }
        }
    }
    counts
}

/// Add each valid, referenced value weighted by its count.
///
/// Returns `(sum, is_empty)`, where a null sum records overflow.
fn sum_counted<T: NativePType, A: NativePType + Into<PValue>>(
    values: &[T],
    validity: &Mask,
    counts: &[usize],
    add_run: impl Fn(A, T, usize) -> Option<A>,
) -> (Scalar, bool) {
    let mut sum = A::default();
    let mut is_empty = true;
    for (index, (&value, &count)) in values.iter().zip(counts).enumerate() {
        if count == 0 || !validity.value(index) {
            continue;
        }
        is_empty = false;
        match add_run(sum, value, count) {
            Some(next) => sum = next,
            None => return (Scalar::null(DType::Primitive(A::PTYPE, Nullable)), false),
        }
    }
    (Scalar::primitive(sum, Nullable), is_empty)
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::sum::sum;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn check(dict: DictArray) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dict = dict.into_array();
        let expected = sum(&dict.clone().execute::<PrimitiveArray>(&mut ctx)?.into_array(), &mut ctx)?;
        assert_eq!(sum(&dict, &mut ctx)?, expected);
        Ok(())
    }

    #[test]
    fn sums_weighted_values() -> VortexResult<()> {
        let codes = buffer![0u8, 1, 1, 2, 2, 2, 0, 1, 2, 2, 2, 2].into_array();
        let values = buffer![10i32, -3, 7].into_array();
        check(DictArray::try_new(codes, values)?)
    }

    #[test]
    fn skips_null_codes_and_values() -> VortexResult<()> {
        let codes =
            PrimitiveArray::from_option_iter([Some(0u16), None, Some(1), Some(2), Some(1), None, Some(0), Some(2), Some(2), Some(1), Some(1), Some(2)])
                .into_array();
        let values = PrimitiveArray::from_option_iter([Some(1.5f64), None, Some(-2.25)]).into_array();
        check(DictArray::try_new(codes, values)?)
    }

    #[test]
    fn overflow_is_null() -> VortexResult<()> {
        let codes = buffer![0u8; 8].into_array();
        let values = buffer![u64::MAX / 4, 1].into_array();
        check(DictArray::try_new(codes, values)?)
    }
}
