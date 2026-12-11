// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Storage dispatch and logical partials for aggregates over extension values.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::Accumulator;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::DynAccumulator;
use vortex_array::aggregate_fn::definedness::DefinedBatch;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

/// The storage dtype of an extension input that holds `claim`.
pub(crate) fn claimed_storage_dtype(input: &DType, claim: Claim) -> Option<&DType> {
    let ext = input.as_extension_opt()?;
    input.holds(claim).then(|| ext.storage_dtype())
}

/// The innermost storage dtype, which the aggregate uses for its in-memory state.
pub(super) fn storage_dtype(mut dtype: &DType) -> &DType {
    while let Some(ext) = dtype.as_extension_opt() {
        dtype = ext.storage_dtype();
    }
    dtype
}

/// Remove extension wrappers when a value enters an aggregate's partial state.
pub(super) fn into_storage_scalar(mut scalar: Scalar) -> Scalar {
    while let Some(ext) = scalar.as_extension_opt() {
        scalar = ext.to_storage_scalar();
    }
    scalar
}

/// Restore the logical dtype of a value selected by the aggregate.
pub(super) fn wrap_storage_scalar(value: &Scalar, dtype: &DType) -> VortexResult<Scalar> {
    if !dtype.is_extension() {
        return value.cast(dtype);
    }

    let storage = storage_dtype(dtype);
    vortex_ensure_eq!(
        storage,
        &value.dtype().with_nullability(storage.nullability())
    );
    Scalar::try_new(dtype.clone(), value.value().cloned())
}

/// Run an aggregate on the storage encoding and fold its in-memory state into the logical call.
pub(super) fn accumulate_storage<A: AggregateFnVTable>(
    aggregate: &A,
    args: AggregateArgs<'_, A::Options>,
    partial: &mut A::Partial,
    storage: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let definedness = vortex_array::aggregate_fn::definedness::Definedness::new_true(storage.len());
    let batch = DefinedBatch::try_new(storage, &definedness)?;
    accumulate_storage_batch(aggregate, args, partial, &batch, ctx)
}

/// Preserve the parent's definedness when dispatching into extension storage.
pub(super) fn try_accumulate_defined<A: AggregateFnVTable>(
    aggregate: &A,
    args: AggregateArgs<'_, A::Options>,
    partial: &mut A::Partial,
    batch: &DefinedBatch<'_>,
    claim: Claim,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if claimed_storage_dtype(batch.stored().dtype(), claim).is_none() {
        return Ok(false);
    }
    let storage = if let Some(array) = batch.stored().as_opt::<Extension>() {
        array.storage_array().clone()
    } else if let Some(constant) = batch.stored().as_opt::<Constant>() {
        let storage = constant.scalar().as_extension().to_storage_scalar();
        ConstantArray::new(storage, constant.len()).into_array()
    } else {
        return Ok(false);
    };
    let batch = DefinedBatch::try_new(&storage, batch.definedness())?;
    accumulate_storage_batch(aggregate, args, partial, &batch, ctx)?;
    Ok(true)
}

fn accumulate_storage_batch<A: AggregateFnVTable>(
    aggregate: &A,
    args: AggregateArgs<'_, A::Options>,
    partial: &mut A::Partial,
    batch: &DefinedBatch<'_>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let mut accumulator = Accumulator::try_new(
        aggregate.clone(),
        args.options.clone(),
        args.dtype.as_extension().storage_dtype().clone(),
    )?;
    accumulator.accumulate_defined(batch, ctx)?;
    if let Some(storage_partial) = accumulator.take_partial() {
        let running = std::mem::replace(partial, aggregate.empty_partial(args)?);
        *partial = aggregate.merge_partials(args, running, storage_partial)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use rstest::rstest;
    use vortex_array::Canonical;
    use vortex_array::Columnar;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::all_non_distinct::AllNonDistinct;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::extension::ForeignExtDType;
    use vortex_session::VortexSession;
    use vortex_session::registry::CachedId;

    use super::*;
    use crate::bounded_max::BoundedMax;
    use crate::bounded_max::BoundedMaxOptions;
    use crate::bounded_min::BoundedMin;
    use crate::bounded_min::BoundedMinOptions;
    use crate::is_constant::IsConstant;
    use crate::is_sorted::IsSorted;
    use crate::is_sorted::IsSortedOptions;
    use crate::max::Max;
    use crate::min::Min;
    use crate::min_max::MinMax;

    fn opaque_scalar() -> VortexResult<Scalar> {
        static ID: CachedId = CachedId::new("test.opaque_i64");
        let storage = Scalar::from(1i64);
        let ext = ForeignExtDType::from_parts(*ID, vec![], storage.dtype().clone())?;
        Scalar::try_extension_ref(ext, storage)
    }

    #[rstest]
    #[case::is_constant(IsConstant, EmptyOptions, "is_constant", "Eq")]
    #[case::is_sorted(IsSorted, IsSortedOptions { strict: false }, "is_sorted", "Ord")]
    #[case::min_max(MinMax, NumericalAggregateOpts::default(), "min_max", "Ord")]
    fn direct_aggregate_accumulation_checks_claims<A: AggregateFnVTable>(
        #[case] aggregate: A,
        #[case] options: A::Options,
        #[case] name: &str,
        #[case] claim: &str,
    ) -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let scalar = opaque_scalar()?;
        let dtype = scalar.dtype();
        let canonical = ExtensionArray::new(
            dtype.as_extension().clone(),
            PrimitiveArray::from_iter([1i64]).into_array(),
        );
        let args = AggregateArgs {
            options: &options,
            dtype,
            return_dtype: dtype,
            partial_dtype: dtype,
        };
        let mut partial = aggregate.empty_partial(args)?;

        assert!(!aggregate.try_accumulate(
            args,
            &mut partial,
            &canonical.clone().into_array(),
            &mut ctx,
        )?);

        let expected = format!("{name} requires the {claim} claim, but {dtype} does not hold it");
        for batch in [
            Columnar::Canonical(Canonical::Extension(canonical)),
            Columnar::Constant(ConstantArray::new(scalar.clone(), 1)),
        ] {
            let error = aggregate
                .accumulate(args, &mut partial, &batch, &mut ctx)
                .expect_err("direct accumulation requires the storage claim");
            assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
        }
        Ok(())
    }

    #[rstest]
    #[case::is_constant(IsConstant, EmptyOptions, "is_constant", "Eq")]
    #[case::is_sorted(IsSorted, IsSortedOptions { strict: false }, "is_sorted", "Ord")]
    #[case::min_max(MinMax, NumericalAggregateOpts::default(), "min_max", "Ord")]
    #[case::min(Min, NumericalAggregateOpts::default(), "min", "Ord")]
    #[case::max(Max, NumericalAggregateOpts::default(), "max", "Ord")]
    #[case::bounded_min(BoundedMin, BoundedMinOptions { max_bytes: NonZeroUsize::MIN }, "bounded_min", "Ord")]
    #[case::bounded_max(BoundedMax, BoundedMaxOptions { max_bytes: NonZeroUsize::MIN }, "bounded_max", "Ord")]
    fn direct_aggregate_partial_decoding_checks_claims<A: AggregateFnVTable>(
        #[case] aggregate: A,
        #[case] options: A::Options,
        #[case] name: &str,
        #[case] claim: &str,
    ) -> VortexResult<()> {
        let scalar = opaque_scalar()?;
        let dtype = scalar.dtype();
        // Use the aggregate's normal partial shape with an opaque input substituted for storage.
        let storage = dtype.as_extension().storage_dtype();
        let partial_dtype = aggregate
            .partial_dtype(&options, storage)
            .expect("the storage dtype supports the aggregate")
            .as_nullable();
        let args = AggregateArgs {
            options: &options,
            dtype,
            return_dtype: dtype,
            partial_dtype: &partial_dtype,
        };
        let error = aggregate
            .partial_from_scalar(args, &Scalar::null(partial_dtype.clone()))
            .err()
            .expect("partial decoding requires the storage claim");
        let expected = format!("{name} requires the {claim} claim, but {dtype} does not hold it");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
        Ok(())
    }

    #[test]
    fn direct_all_non_distinct_accumulation_checks_nested_eq() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let scalar = opaque_scalar()?;
        let array = ConstantArray::new(scalar, 1).into_array();
        let pair = StructArray::from_fields(&[("lhs", array.clone()), ("rhs", array)])?;
        let dtype = pair.dtype().clone();
        let result_dtype = DType::Bool(Nullability::NonNullable);
        let args = AggregateArgs {
            options: &EmptyOptions,
            dtype: &dtype,
            return_dtype: &result_dtype,
            partial_dtype: &result_dtype,
        };
        let mut partial = AllNonDistinct.empty_partial(args)?;
        let error = AllNonDistinct
            .accumulate(
                args,
                &mut partial,
                &Columnar::Canonical(Canonical::Struct(pair)),
                &mut ctx,
            )
            .expect_err("comparing aggregate fields requires Eq");
        let expected =
            format!("all_non_distinct requires the Eq claim, but {dtype} does not hold it");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));
        Ok(())
    }
}
