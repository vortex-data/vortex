// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Replaces null rows in arrays with one fixed-width byte record per row.

use std::ops::Not;

use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use super::FixedWidthArray;
use super::array::validate_validity;
use super::with_values;
use crate::ExecutionCtx;
use crate::array::Array;
use crate::array::ArrayView;
use crate::arrays::BoolArray;
use crate::match_each_power_of_two_width;
use crate::validity::Validity;

/// Replaces each null row of `array` with `fill_bytes` and updates its validity to
/// `result_validity`.
///
/// # Preconditions
///
/// At nonzero width, `array` must store its validity as a [`Validity::Array`].
/// [`short_circuit`](crate::scalar_fn::builtin::fill_null::short_circuit) handles inputs that
/// are known to be all valid or all null.
pub(crate) fn fill_null<V: FixedWidthArray>(
    array: ArrayView<'_, V>,
    fill_bytes: &[u8],
    result_validity: Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Array<V>> {
    let byte_width = V::byte_width(array);
    vortex_ensure_eq!(
        fill_bytes.len(),
        byte_width,
        "Fixed-width fill value length does not match record byte width",
    );

    if byte_width == 0 {
        let len = array.len();
        validate_validity(&result_validity, len)?;
        let values = V::buffer_handle(array).clone();

        // SAFETY: The original buffer still holds the same records at the required alignment,
        // and any array-backed validity was checked to have one non-nullable boolean per row.
        let filled =
            unsafe { V::with_buffer_handle_unchecked(array, values, len, result_validity) };
        return Ok(filled);
    }

    let Validity::Array(is_valid) = array.validity()? else {
        unreachable!(
            "fill_null short-circuits all-valid and all-null arrays before kernel dispatch"
        );
    };
    let is_invalid = is_valid.execute::<BoolArray>(ctx)?.into_bit_buffer().not();

    let values = V::buffer_handle(array).try_to_host_sync()?;
    let filled = fill_records(values, byte_width, fill_bytes, &is_invalid);

    with_values(array, filled, array.len(), result_validity)
}

fn fill_records(
    values: ByteBuffer,
    byte_width: usize,
    fill_bytes: &[u8],
    is_invalid: &BitBuffer,
) -> ByteBuffer {
    // Power-of-two widths use `BufferMut::fill_where` for fixed-size stores; arbitrary widths
    // fall back to per-row byte copies over the invalid indices.
    match_each_power_of_two_width!(
        byte_width,
        |W| { fill_power_of_two_records::<W>(values, fill_bytes, is_invalid) },
        _ => { fill_arbitrary_width_records(values, byte_width, fill_bytes, is_invalid) }
    )
}

fn fill_power_of_two_records<const W: usize>(
    values: ByteBuffer,
    fill_bytes: &[u8],
    is_invalid: &BitBuffer,
) -> ByteBuffer {
    let alignment = values.alignment();
    let mut buffer = Buffer::<[u8; W]>::from_byte_buffer_aligned(values, alignment).into_mut();
    let mut fill_record = [0u8; W];
    fill_record.copy_from_slice(fill_bytes);

    buffer.fill_where::<false>(is_invalid, fill_record);

    buffer.freeze().into_byte_buffer()
}

fn fill_arbitrary_width_records(
    values: ByteBuffer,
    byte_width: usize,
    fill_bytes: &[u8],
    is_invalid: &BitBuffer,
) -> ByteBuffer {
    let mut buffer = values.into_mut();

    for index in is_invalid.set_indices() {
        let start = index * byte_width;
        buffer[start..start + byte_width].copy_from_slice(fill_bytes);
    }

    buffer.freeze()
}
