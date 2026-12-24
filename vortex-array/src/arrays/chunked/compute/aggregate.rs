// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::aggregate_fn::DynAccumulator;
use crate::aggregate_fn::kernels::DynAggregateKernel;
use crate::arrays::Chunked;
use crate::arrays::chunked::ChunkedArrayExt;

#[derive(Debug)]
pub struct ChunkedArrayAggregate;

impl DynAggregateKernel for ChunkedArrayAggregate {
    fn try_accumulate(
        &self,
        accumulator: &mut dyn DynAccumulator,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let Some(chunked) = batch.as_opt::<Chunked>() else {
            return Ok(false);
        };

        // Reduce the chunks as one batch to preserve the order of floating-point and checked
        // additions. The destination can be nullable even when the chunks are non-nullable.
        let mut partial = accumulator
            .aggregate_fn()
            .accumulator(accumulator.input_dtype())?;
        for chunk in chunked.non_empty_chunks() {
            partial.accumulate(chunk, ctx)?;
        }

        accumulator.merge_from(partial.as_mut())?;
        Ok(true)
    }
}
