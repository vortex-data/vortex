// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::Columnar;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnSatisfaction;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::partial_ord::partial_max;
use vortex_array::scalar::Scalar;
use vortex_array::stats::Precision;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProvider;
use vortex_array::stats::StatsProviderExt;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::bounded_max::BoundedMax;
use crate::extension::into_storage_scalar;
use crate::extension::wrap_storage_scalar;
use crate::min_max::MinMax;
use crate::min_max::columnar_min_max;
use crate::min_max::min_max;
use crate::min_max::nan_scalar;
use crate::min_max::scalar_is_nan;

/// Compute the maximum non-null value of an array.
///
/// NaN handling for float inputs is controlled by [`NumericalAggregateOpts`]: with `skip_nans` (the
/// default) NaN values are ignored, otherwise any NaN value poisons the maximum to NaN.
#[derive(Clone, Debug)]
pub struct Max;

/// Partial accumulator state for the maximum aggregate.
pub struct MaxPartial {
    max: Option<Scalar>,
}

impl MaxPartial {
    fn merge_storage(
        &mut self,
        args: AggregateArgs<'_, NumericalAggregateOpts>,
        max: Scalar,
    ) -> VortexResult<()> {
        if max.is_null() {
            return Ok(());
        }

        // NaN scalars are incomparable under `partial_max`; they poison the maximum when NaNs
        // participate, and are dropped when they are skipped.
        if scalar_is_nan(&max) || self.is_poisoned() {
            if !args.options.skip_nans {
                self.poison(args)?;
            }
            return Ok(());
        }

        self.max = Some(match self.max.take() {
            Some(current) => partial_max(max, current).vortex_expect("incomparable max scalars"),
            None => max,
        });

        Ok(())
    }

    fn poison(&mut self, args: AggregateArgs<'_, NumericalAggregateOpts>) -> VortexResult<()> {
        self.max = Some(into_storage_scalar(nan_scalar(args.dtype)?));

        Ok(())
    }

    fn is_poisoned(&self) -> bool {
        self.max.as_ref().is_some_and(scalar_is_nan)
    }
}

impl AggregateFnVTable for Max {
    type Options = NumericalAggregateOpts;
    type Partial = MaxPartial;

    fn id(&self) -> AggregateFnId {
        static ID: CachedId = CachedId::new("vortex.max");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(options.serialize()))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        NumericalAggregateOpts::deserialize(metadata)
    }

    fn return_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        MinMax
            .return_dtype(options, input_dtype)
            .map(|_| input_dtype.as_nullable())
    }

    fn can_satisfy(
        &self,
        options: &Self::Options,
        requested: &AggregateFnRef,
    ) -> AggregateFnSatisfaction {
        if requested
            .as_opt::<Self>()
            .is_some_and(|other| other == options)
        {
            AggregateFnSatisfaction::Exact
        } else if requested.is::<BoundedMax>() && options.skip_nans {
            // A NaN-including maximum may be NaN, which is not a usable upper bound.
            AggregateFnSatisfaction::Approximate
        } else {
            AggregateFnSatisfaction::No
        }
    }

    fn partial_dtype(&self, options: &Self::Options, input_dtype: &DType) -> Option<DType> {
        self.return_dtype(options, input_dtype)
    }

    fn empty_partial(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
    ) -> VortexResult<Self::Partial> {
        Ok(MaxPartial { max: None })
    }

    fn partial_from_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        scalar: &Scalar,
    ) -> VortexResult<Self::Partial> {
        args.dtype.require_claim(Claim::Ord, "max")?;

        let mut partial = MaxPartial { max: None };
        // `merge` normalizes the parsed scalar: nulls stay empty and NaNs poison or drop.
        partial.merge_storage(args, into_storage_scalar(scalar.clone()))?;
        Ok(partial)
    }

    fn merge_partials(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        mut first: Self::Partial,
        second: Self::Partial,
    ) -> VortexResult<Self::Partial> {
        if let Some(max) = second.max {
            first.merge_storage(args, max)?;
        }
        Ok(first)
    }

    fn to_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        let dtype = args.dtype.as_nullable();
        match &partial.max {
            Some(max) => wrap_storage_scalar(max, &dtype),
            None => Ok(Scalar::null(dtype)),
        }
    }

    fn is_saturated(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> bool {
        // A poisoned NaN-including maximum is fully determined.
        partial.is_poisoned()
    }

    fn try_accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        if !batch.dtype().holds(Claim::Ord) {
            return Ok(false);
        }
        if args.options.skip_nans || !args.dtype.is_float() {
            // `min_max` computes both extrema in one pass and caches both on `batch`, so a
            // `Min` over the same batch reads the cached value instead of a second scan.
            if let Some(result) = min_max(batch, ctx, *args.options)? {
                partial.merge_storage(args, into_storage_scalar(result.max))?;
            }
            return Ok(true);
        }

        match batch.statistics().get_as::<u64>(Stat::NaNCount) {
            Precision::Exact(0) => {
                // NaN-free batch: the cached NaN-skipping maximum (if any) is valid. `to_scalar`
                // re-casts to the result dtype, so the cached scalar can merge as-is.
                if let Some(max) = batch.statistics().get(Stat::Max).as_exact() {
                    partial.merge_storage(args, max)?;
                    return Ok(true);
                }
                Ok(false)
            }
            Precision::Exact(_) => {
                partial.poison(args)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn accumulate(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &mut Self::Partial,
        batch: &Columnar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        batch.dtype().require_claim(Claim::Ord, "max")?;
        // Delegate to the existing min_max implementation for now. A dedicated max aggregate
        // would avoid computing min when only max is needed.
        if let Some(result) = columnar_min_max(batch, *args.options, ctx)? {
            partial.merge_storage(args, into_storage_scalar(result.max))?;
        }
        Ok(())
    }

    fn finalize(
        &self,
        _args: AggregateArgs<'_, Self::Options>,
        partials: ArrayRef,
    ) -> VortexResult<ArrayRef> {
        Ok(partials)
    }

    fn finalize_scalar(
        &self,
        args: AggregateArgs<'_, Self::Options>,
        partial: &Self::Partial,
    ) -> VortexResult<Scalar> {
        self.to_scalar(args, partial)
    }
}

#[cfg(test)]
mod tests {

    use std::sync::LazyLock;

    use vortex_array::IntoArray as _;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::Accumulator;
    use vortex_array::aggregate_fn::DynAccumulator;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::max::Max;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    #[test]
    fn max_aggregate_fn() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(Max, NumericalAggregateOpts::default(), dtype)?;

        let batch1 = PrimitiveArray::new(buffer![10i32, 20, 5], Validity::NonNullable).into_array();
        acc.accumulate(&batch1, &mut ctx)?;

        let batch2 = PrimitiveArray::new(buffer![3i32, 25], Validity::NonNullable).into_array();
        acc.accumulate(&batch2, &mut ctx)?;

        assert_eq!(
            acc.finish()?,
            Scalar::primitive(25i32, Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn max_empty_group_returns_null() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(Max, NumericalAggregateOpts::default(), dtype)?;

        assert_eq!(
            acc.finish()?,
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable))
        );
        Ok(())
    }

    #[test]
    fn max_with_nan_not_skipping() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
        let mut acc = Accumulator::try_new(Max, NumericalAggregateOpts::include_nans(), dtype)?;

        let batch = PrimitiveArray::new(buffer![1.0f64, f64::NAN, -5.0], Validity::NonNullable)
            .into_array();
        acc.accumulate(&batch, &mut ctx)?;
        assert!(acc.is_saturated());

        let result = acc.finish()?;
        assert!(
            result
                .as_primitive()
                .typed_value::<f64>()
                .is_some_and(f64::is_nan)
        );
        Ok(())
    }

    #[test]
    fn max_not_skipping_with_exact_nan_count_stat() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // The exact NaN count agrees with the batch; including NaNs must poison the result.
        let batch =
            PrimitiveArray::new(buffer![1.0f64, 2.0, f64::NAN], Validity::NonNullable).into_array();
        batch
            .statistics()
            .set(Stat::NaNCount, Precision::Exact(ScalarValue::from(1u64)));
        let mut acc = Accumulator::try_new(
            Max,
            NumericalAggregateOpts::include_nans(),
            batch.dtype().clone(),
        )?;
        acc.accumulate(&batch, &mut ctx)?;
        let result = acc.finish()?;
        assert!(
            result
                .as_primitive()
                .typed_value::<f64>()
                .is_some_and(f64::is_nan)
        );
        Ok(())
    }

    #[test]
    fn max_nan_including_nullable_cached_stat() -> VortexResult<()> {
        // A nullable float array's cached Max stat is reconstructed as a nullable scalar. The
        // NaN-including shortcircuit merges it as-is; `to_scalar` re-casts to the result dtype.
        let mut ctx = SESSION.create_execution_ctx();
        let array =
            PrimitiveArray::from_option_iter([Some(1.0f64), Some(2.0), Some(3.0)]).into_array();
        array
            .statistics()
            .set(Stat::NaNCount, Precision::Exact(ScalarValue::from(0u64)));
        array
            .statistics()
            .set(Stat::Max, Precision::Exact(ScalarValue::from(3.0f64)));
        let mut acc = Accumulator::try_new(
            Max,
            NumericalAggregateOpts::include_nans(),
            array.dtype().clone(),
        )?;
        acc.accumulate(&array, &mut ctx)?;
        assert_eq!(
            acc.finish()?,
            Scalar::primitive(3.0f64, Nullability::Nullable)
        );
        Ok(())
    }

    #[test]
    fn max_casts_nonnullable_legacy_stat_to_nullable_partial() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let batch = PrimitiveArray::new(buffer![10i32, 20], Validity::NonNullable).into_array();
        batch
            .statistics()
            .set(Stat::Max, Precision::Exact(ScalarValue::from(20i32)));
        let mut acc = Accumulator::try_new(
            Max,
            NumericalAggregateOpts::default(),
            batch.dtype().clone(),
        )?;

        acc.accumulate(&batch, &mut ctx)?;

        assert_eq!(
            acc.finish()?,
            Scalar::primitive(20i32, Nullability::Nullable)
        );
        Ok(())
    }
}
