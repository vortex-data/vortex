// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic extrema for fixed-size binary arrays.
//!
//! Null rows contribute no extrema. At width zero, every non-null row contributes the empty value
//! without reading the payload.

use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use super::MinMaxPartial;
use super::MinMaxResult;
use super::byte_extrema;
use crate::ExecutionCtx;
use crate::aggregate_fn::AggregateArgs;
use crate::aggregate_fn::NumericalAggregateOpts;
use crate::aggregate_fn::fns::fixed_size_bytes::byte_rows;
use crate::arrays::FixedSizeBinaryArray;
use crate::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use crate::dtype::Nullability::NonNullable;
use crate::scalar::Scalar;

/// Accumulate the extrema of non-null fixed-size binary rows.
pub(super) fn accumulate_fixed_size_binary(
    args: AggregateArgs<'_, NumericalAggregateOpts>,
    partial: &mut MinMaxPartial,
    array: &FixedSizeBinaryArray,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let validity = array.validity()?.execute_mask(array.len(), ctx)?;
    if validity.all_false() {
        return Ok(());
    }

    let byte_width = array.byte_width() as usize;
    let extrema = if byte_width == 0 {
        let value = Scalar::fixed_size_binary(ByteBuffer::empty(), NonNullable);
        Some(MinMaxResult {
            min: value.clone(),
            max: value,
        })
    } else {
        let bytes = array.buffer_handle().try_to_host_sync()?;
        let rows = |range| byte_rows(&bytes, byte_width, range);
        let make_scalar =
            |value: &[u8]| Scalar::fixed_size_binary(ByteBuffer::copy_from(value), NonNullable);
        byte_extrema(rows, &validity).map(|(min, max)| MinMaxResult {
            min: make_scalar(min),
            max: make_scalar(max),
        })
    };
    partial.merge(args, extrema)
}
