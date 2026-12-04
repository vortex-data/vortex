// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::ConstantArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::MAX_PRECISION;
use vortex_array::dtype::MAX_SCALE;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::i256;
use vortex_array::scalar::DecimalValue;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::combined::BinaryCombined;
use crate::combined::Combined;
use crate::combined::CombinedOptions;
use crate::combined::PairOptions;
use crate::count::Count;
use vortex_array::aggregate_fn::fns::sum::Sum;
use vortex_array::aggregate_fn::fns::sum::sum_decimal_dtype;

/// Compute the arithmetic mean of an array.
///
/// See [`Mean`] for details.
pub fn mean(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Scalar> {
    let mut acc = Accumulator::try_new(
        Mean::combined(),
        PairOptions(
            NumericalAggregateOpts::default(),
            NumericalAggregateOpts::default(),
        ),
        array.dtype().clone(),
    )?;
    acc.accumulate(array, ctx)?;
    acc.finish()
}

/// Compute the arithmetic mean of an array.
///
/// Implemented as `Sum / Count` via [`BinaryCombined`].
///
/// Booleans and primitive numeric types produce nullable `f64` results.
/// Decimals produce a nullable decimal result.
#[derive(Clone, Debug)]
pub struct Mean;

impl Mean {
    pub fn combined() -> Combined<Self> {
        Combined(Mean)
    }
}

impl BinaryCombined for Mean {
    type Left = Sum;
    type Right = Count;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.mean");
        *ID
    }

    fn left(&self) -> Sum {
        Sum
    }

    fn right(&self) -> Count {
        Count
    }

    fn left_name(&self) -> &'static str {
        "sum"
    }

    fn right_name(&self) -> &'static str {
        "count"
    }

    fn return_dtype(&self, _options: &CombinedOptions<Self>, input_dtype: &DType) -> Option<DType> {
        Some(mean_output_dtype(input_dtype)?.with_nullability(Nullability::Nullable))
    }

    fn finalize(
        &self,
        args: AggregateArgs<'_, CombinedOptions<Self>>,
        sum: ArrayRef,
        count: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        if let DType::Decimal(..) = sum.dtype() {
            vortex_bail!("grouped mean over decimals is not yet supported");
        }
        let target = args.return_dtype.clone();
        let sum = sum.cast(target.clone())?;
        let count = count.cast(target.clone())?;

        let non_zero = count
            .compare(
                ConstantArray::new(Scalar::zero_value(&target), count.len()).into_array(),
                CompareOperator::NotEq,
                CompareMode::TOTAL_ORDER,
            )?
            .fill_null(false)?;
        // if count is 0, dividing by 0 below produces NaN, and we need Null.
        // mask values to skip 0 so on 0 count turns into Null, dividing by
        // Null is always Null
        let count = count.mask(non_zero)?;

        sum.numeric(count, NumericOperator::Div)
    }

    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, CombinedOptions<Self>>,
        left_scalar: Scalar,
        right_scalar: Scalar,
    ) -> VortexResult<Scalar> {
        if let DType::Decimal(decimal_dtype, _) = *left_scalar.dtype() {
            return finalize_decimal_scalar(
                &left_scalar,
                &right_scalar,
                decimal_dtype,
                args.return_dtype,
            );
        }

        let target = args.return_dtype.clone();
        let sum_cast = left_scalar.cast(&target)?;
        let count_cast = right_scalar.cast(&target)?;

        let sum = sum_cast.as_primitive().typed_value::<f64>();
        let count = count_cast.as_primitive().typed_value::<f64>();
        let value = match (sum, count) {
            // None sum means sum overflowed, 0 count means empty input
            (None, _) | (_, None) | (_, Some(0.0)) => return Ok(Scalar::null(target)),
            (Some(s), Some(c)) => s / c,
        };
        Ok(Scalar::primitive(value, Nullability::Nullable))
    }

    fn serialize(&self, options: &CombinedOptions<Self>) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![
            u8::from(options.0.skip_nans),
            u8::from(options.1.skip_nans),
        ]))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<CombinedOptions<Self>> {
        match metadata {
            &[sum @ 0..=1, count @ 0..=1] => Ok(PairOptions(
                NumericalAggregateOpts {
                    skip_nans: sum != 0,
                },
                NumericalAggregateOpts {
                    skip_nans: count != 0,
                },
            )),
            _ => vortex_bail!("Invalid Mean options: expected two boolean bytes"),
        }
    }
}

fn mean_output_dtype(input_dtype: &DType) -> Option<DType> {
    match input_dtype {
        DType::Bool(_) | DType::Primitive(..) => {
            Some(DType::Primitive(PType::F64, Nullability::Nullable))
        }
        DType::Decimal(decimal_dtype, _) => Some(DType::Decimal(
            mean_decimal_dtype(&sum_decimal_dtype(decimal_dtype)),
            Nullability::Nullable,
        )),
        _ => None,
    }
}

/// mean() output decimal type mimicking Spark/DataFusion/MySQL: decimal(p+4, s+4)
fn mean_decimal_dtype(sum: &DecimalDType) -> DecimalDType {
    DecimalDType::new(
        u8::min(MAX_PRECISION, sum.precision().saturating_sub(6)),
        i8::min(MAX_SCALE, sum.scale() + 4),
    )
}

fn finalize_decimal_scalar(
    sum: &Scalar,
    count: &Scalar,
    sum_decimal: DecimalDType,
    target_dtype: &DType,
) -> VortexResult<Scalar> {
    let target_decimal_dtype = *target_dtype
        .as_decimal_opt()
        .vortex_expect("decimal mean result dtype");

    // overflow
    let Some(sum_value) = sum.as_decimal().decimal_value() else {
        return Ok(Scalar::null(target_dtype.clone()));
    };
    // empty input
    let count = count.as_primitive().typed_value::<u64>().unwrap_or(0);
    if count == 0 {
        return Ok(Scalar::null(target_dtype.clone()));
    }

    let Ok(sum) = DecimalValue::rescale_i256(
        sum_value.as_i256(),
        sum_decimal.scale(),
        target_decimal_dtype.scale(),
    ) else {
        return Ok(Scalar::null(target_dtype.clone()));
    };
    let mean = sum / i256::from_i128(i128::from(count));

    let Ok(mean) = DecimalValue::try_from_i256(mean, target_decimal_dtype) else {
        return Ok(Scalar::null(target_dtype.clone()));
    };
    Ok(Scalar::decimal(
        mean,
        target_decimal_dtype,
        Nullability::Nullable,
    ))
}

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::DynGroupedAccumulator;
    use vortex_array::aggregate_fn::GroupedAccumulator;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn mean_all_valid() -> VortexResult<()> {
        let array = PrimitiveArray::new(buffer![1.0f64, 2.0, 3.0, 4.0, 5.0], Validity::NonNullable)
            .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(3.0));
        Ok(())
    }

    #[test]
    fn mean_with_nulls() -> VortexResult<()> {
        let array = PrimitiveArray::from_option_iter([Some(2.0f64), None, Some(4.0)]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(3.0));
        Ok(())
    }

    #[test]
    fn mean_integers() -> VortexResult<()> {
        let array = PrimitiveArray::new(buffer![10i32, 20, 30], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(20.0));
        Ok(())
    }

    #[test]
    fn mean_bool() -> VortexResult<()> {
        let array: BoolArray = [true, false, true, true].into_iter().collect();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array.into_array(), &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(0.75));
        Ok(())
    }

    #[test]
    fn mean_constant_non_null() -> VortexResult<()> {
        let array = ConstantArray::new(5.0f64, 4);
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array.into_array(), &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(5.0));
        Ok(())
    }

    #[test]
    fn mean_chunked() -> VortexResult<()> {
        let chunk1 = PrimitiveArray::from_option_iter([Some(1.0f64), None, Some(3.0)]);
        let chunk2 = PrimitiveArray::from_option_iter([Some(5.0f64), None]);
        let dtype = chunk1.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk1.into_array(), chunk2.into_array()], dtype)?;
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&chunked.into_array(), &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(3.0));
        Ok(())
    }

    #[test]
    fn mean_skips_nans_by_default() -> VortexResult<()> {
        // NaNs are excluded from both the sum and the count.
        let array =
            PrimitiveArray::new(buffer![1.0f64, f64::NAN, 3.0], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(2.0));
        Ok(())
    }

    #[test]
    fn mean_with_nan_not_skipping() -> VortexResult<()> {
        let array =
            PrimitiveArray::new(buffer![1.0f64, f64::NAN, 3.0], Validity::NonNullable).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let keep_nans = NumericalAggregateOpts::include_nans();
        let mut acc = Accumulator::try_new(
            Mean::combined(),
            PairOptions(keep_nans, keep_nans),
            array.dtype().clone(),
        )?;
        acc.accumulate(&array, &mut ctx)?;
        let result = acc.finish()?;
        assert!(result.as_primitive().as_::<f64>().is_some_and(f64::is_nan));
        Ok(())
    }

    #[test]
    fn mean_all_null_returns_null() -> VortexResult<()> {
        let array = PrimitiveArray::from_option_iter::<f64, _>([None, None, None]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(result.as_primitive().as_::<f64>(), None);
        Ok(())
    }

    #[test]
    fn mean_decimal() -> VortexResult<()> {
        let dtype = DecimalDType::new(6, 2);
        let array = DecimalArray::from_iter([100i32, 200, 300], dtype).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let result = mean(&array, &mut ctx)?;
        assert_eq!(
            result.dtype(),
            &DType::Decimal(DecimalDType::new(10, 6), Nullability::Nullable)
        );
        // mean(1.00, 2.00, 3.00) = 2.000000
        assert_eq!(
            result.as_decimal().decimal_value(),
            Some(DecimalValue::I256(i256::from_i128(2_000_000)))
        );
        Ok(())
    }

    #[test]
    fn mean_decimal_null() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(6, 2);
        let validity = Validity::from_iter([true, false, true]);
        let array =
            DecimalArray::new(buffer![150i32, 0, 450], dtype, validity, &mut ctx).into_array();
        let result = mean(&array, &mut ctx)?;
        // mean(1.50, 4.50) = 3.000000
        assert_eq!(
            result.as_decimal().decimal_value(),
            Some(DecimalValue::I256(i256::from_i128(3_000_000)))
        );
        assert_eq!(
            result.dtype(),
            &DType::Decimal(DecimalDType::new(10, 6), Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn mean_decimal_chunked() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(6, 2);
        let validity = Validity::NonNullable;
        let chunk1 =
            DecimalArray::new(buffer![100i32, 200], dtype, validity.clone(), &mut ctx).into_array();
        let chunk2 =
            DecimalArray::new(buffer![300i32, 400, 500], dtype, validity, &mut ctx).into_array();
        let dtype = chunk1.dtype().clone();
        let chunked = ChunkedArray::try_new(vec![chunk1, chunk2], dtype)?;
        let result = mean(&chunked.into_array(), &mut ctx)?;
        // mean(1.00, 2.00, 3.00, 4.00, 5.00) = 3.000000
        assert_eq!(
            result.as_decimal().decimal_value(),
            Some(DecimalValue::I256(i256::from_i128(3_000_000)))
        );
        assert_eq!(
            result.dtype(),
            &DType::Decimal(DecimalDType::new(10, 6), Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn mean_decimal_33() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(6, 2);
        let buf = buffer![100i32, 0, 0];
        let array = DecimalArray::new(buf, dtype, Validity::NonNullable, &mut ctx).into_array();
        let result = mean(&array, &mut ctx)?;
        // mean(1.00, 0.00, 0.00) = 1/3 => 0.333333
        assert_eq!(
            result.as_decimal().decimal_value(),
            Some(DecimalValue::I256(i256::from_i128(333_333)))
        );
        assert_eq!(
            result.dtype(),
            &DType::Decimal(DecimalDType::new(10, 6), Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn mean_multi_batch() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(
            Mean::combined(),
            PairOptions(
                NumericalAggregateOpts::default(),
                NumericalAggregateOpts::default(),
            ),
            dtype,
        )?;

        let batch1 =
            PrimitiveArray::new(buffer![1.0f64, 2.0, 3.0], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;

        let batch2 = PrimitiveArray::new(buffer![4.0f64, 5.0], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;

        let result = acc.finish()?;
        assert_eq!(result.as_primitive().as_::<f64>(), Some(3.0));
        Ok(())
    }

    fn mean_nan_null() -> Vec<(Vec<Option<f64>>, Option<f64>)> {
        vec![
            (vec![Some(f64::NAN), Some(1.0), None], Some(1.0)),
            (vec![Some(f64::NAN), Some(1.0), Some(3.0)], Some(2.0)),
            (vec![None, None, Some(f64::NAN)], None),
            (vec![None, None, None], None),
            (vec![Some(1.0), Some(2.0), Some(3.0)], Some(2.0)),
        ]
    }

    #[test]
    fn mean_combined_partials() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for (case, (group, expected)) in mean_nan_null().into_iter().enumerate() {
            let mut acc = Accumulator::try_new(
                Mean::combined(),
                PairOptions(
                    NumericalAggregateOpts::default(),
                    NumericalAggregateOpts::default(),
                ),
                DType::Primitive(PType::F64, Nullability::Nullable),
            )?;
            let (head, tail) = group.split_at(2);
            let head = PrimitiveArray::from_option_iter(head.iter().copied()).into_array();
            let tail = PrimitiveArray::from_option_iter(tail.iter().copied()).into_array();
            acc.accumulate(&head, &mut ctx)?;
            acc.accumulate(&tail, &mut ctx)?;
            let result = acc.finish()?;
            assert_eq!(result.as_primitive().as_::<f64>(), expected, "case {case}");
        }
        Ok(())
    }

    #[test]
    fn mean_grouped_finalize() -> VortexResult<()> {
        let cases = mean_nan_null();
        let elements = PrimitiveArray::from_option_iter(
            cases.iter().flat_map(|(group, _)| group.iter().copied()),
        )
        .into_array();
        let groups = FixedSizeListArray::try_new(elements, 3, Validity::NonNullable, cases.len())?;

        let mut acc = GroupedAccumulator::try_new(
            Mean::combined(),
            PairOptions(
                NumericalAggregateOpts::default(),
                NumericalAggregateOpts::default(),
            ),
            DType::Primitive(PType::F64, Nullability::Nullable),
        )?;
        let mut ctx = SESSION.create_execution_ctx();
        acc.accumulate_list(&groups.into_array(), &mut ctx)?;
        let result = acc.finish()?;

        for (case, (_, expected)) in cases.into_iter().enumerate() {
            let actual = result.execute_scalar(case, &mut ctx)?;
            assert_eq!(actual.as_primitive().as_::<f64>(), expected, "case {case}");
        }
        let expected =
            PrimitiveArray::from_option_iter([Some(1.0f64), Some(2.0), None, None, Some(2.0)])
                .into_array();
        assert_arrays_eq!(&result, &expected, &mut ctx);
        Ok(())
    }
}
