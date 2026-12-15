// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::AccumulatorRef;
use crate::aggregate_fn::AggregateFnRef;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::arrays::Chunked;
use crate::arrays::chunked::ChunkedArrayExt;
use crate::dtype::DType;
use crate::scalar::Scalar;

#[derive(Debug)]
pub struct ChunkedArrayAggregate;

impl DynAggregateKernel for ChunkedArrayAggregate {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        // Reduce the chunks as one batch to preserve the order of floating-point and checked
        // additions. The destination can be nullable even when the chunks are non-nullable.
        let Some(mut partial) = accumulate_chunks(
            accumulator.aggregate_fn(),
            &accumulator.dtypes().dtype,
            batch,
            ctx,
        )?
        else {
            return Ok(false);
        };

        accumulator.merge_from(partial.as_mut())?;
        Ok(true)
    }

    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        accumulate_chunks(aggregate_fn, batch.dtype(), batch, ctx)?
            .map(|acc| acc.partial_scalar())
            .transpose()
    }
}

fn accumulate_chunks(
    aggregate_fn: &AggregateFnRef,
    dtype: &DType,
    batch: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<AccumulatorRef>> {
    let Some(chunked) = batch.as_opt::<Chunked>() else {
        return Ok(None);
    };

    let mut acc = aggregate_fn.accumulator(dtype)?;

    for chunk in chunked.non_empty_chunks() {
        acc.accumulate(chunk, ctx)?;
    }

    Ok(Some(acc))
}
