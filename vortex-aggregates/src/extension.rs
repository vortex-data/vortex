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
