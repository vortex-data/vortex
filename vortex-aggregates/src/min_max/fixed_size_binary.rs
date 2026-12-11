// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Lexicographic extrema for fixed-size binary arrays.
//!
//! Null rows contribute no extrema. At width zero, every non-null row contributes the empty value
//! without reading the payload.

use std::ops::Range;

use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateArgs;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::arrays::FixedSizeBinaryArray;
use vortex_array::arrays::fixed_size_binary::FixedSizeBinaryArrayExt;
use vortex_array::dtype::Nullability::NonNullable;
use vortex_array::scalar::Scalar;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use super::MinMaxPartial;
use super::MinMaxResult;
use super::byte_extrema;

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
        let rows = |range: Range<usize>| {
            bytes[range.start * byte_width..range.end * byte_width].chunks_exact(byte_width)
        };
        let make_scalar =
            |value: &[u8]| Scalar::fixed_size_binary(ByteBuffer::copy_from(value), NonNullable);
        byte_extrema(rows, &validity).map(|(min, max)| MinMaxResult {
            min: make_scalar(min),
            max: make_scalar(max),
        })
    };
    partial.merge(args, extrema)
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::FixedSizeBinaryArray;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::min_max::MinMaxResult;
    use crate::min_max::min_max;

    #[vortex_hegel::test(test_cases = 16)]
    fn test_fixed_size_binary_min_max(tc: TestCase) {
        let byte_width = tc.draw(gs::sampled_from(&[0u32, 1, 3, 16]));
        let value = gs::vecs(gs::integers::<u8>())
            .min_size(byte_width as usize)
            .max_size(byte_width as usize);
        let rows = tc.draw(gs::vecs(gs::optional(value)).max_size(24));
        let split = tc.draw(gs::integers::<usize>().max_value(rows.len()));
        check_fixed_size_binary_min_max(byte_width, &rows, split)
            .vortex_expect("check fixed-size binary extrema");
    }

    fn check_fixed_size_binary_min_max(
        byte_width: u32,
        rows: &[Option<Vec<u8>>],
        split: usize,
    ) -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let make_array = |rows: &[Option<Vec<u8>>]| {
            FixedSizeBinaryArray::from_option_iter(rows.iter().map(Option::as_deref), byte_width)
                .into_array()
        };
        let array = make_array(rows);
        let chunked = ChunkedArray::try_new(
            [make_array(&rows[..split]), make_array(&rows[split..])],
            array.dtype().clone(),
        )?
        .into_array();

        let make_scalar =
            |bytes: &[u8]| Scalar::fixed_size_binary(ByteBuffer::copy_from(bytes), NonNullable);
        let expected = rows
            .iter()
            .flatten()
            .min()
            .zip(rows.iter().flatten().max())
            .map(|(min, max)| MinMaxResult {
                min: make_scalar(min),
                max: make_scalar(max),
            });

        for input in [&array, &chunked] {
            assert_eq!(
                min_max(input, &mut ctx, NumericalAggregateOpts::default())?,
                expected,
            );
        }
        Ok(())
    }
}
