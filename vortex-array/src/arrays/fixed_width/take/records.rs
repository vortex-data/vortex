// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Gathers fixed-width records from a byte buffer.
//!
//! Zero-width records occupy no bytes, so bounds checks use the record count.
//! The result preserves the source alignment for typed access.

use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::take_values;
use crate::dtype::UnsignedPType;
use crate::match_each_power_of_two_width;

pub(super) fn take_byte_records<I: UnsignedPType>(
    values: &ByteBuffer,
    byte_width: usize,
    record_count: usize,
    indices: &[I],
    allocator: &BufferAllocatorRef,
) -> VortexResult<ByteBuffer> {
    let alignment = values.alignment();

    match_each_power_of_two_width!(
        byte_width,
        |W| {
            let records = Buffer::<[u8; W]>::from_byte_buffer(values.clone());
            debug_assert_eq!(records.len(), record_count);
            let taken = take_values(records.as_slice(), indices, allocator)
                .ok_or_else(|| out_of_bounds_err(indices, record_count))?;
            Ok(taken.into_byte_buffer().aligned(alignment))
        },
        _ => {
            let output_len = indices
                .len()
                .checked_mul(byte_width)
                .ok_or_else(|| vortex_err!("Fixed-width take output length overflows usize"))?;
            let mut result = BufferMut::<u8>::with_capacity_in(output_len, allocator.clone());
            for &index in indices {
                let Some(index) = index.to_usize().filter(|&i| i < record_count) else {
                    return Err(vortex_err!(
                        "take index {index} out of bounds for length {record_count}"
                    ));
                };
                let start = index * byte_width;
                result.extend_from_slice(&values[start..start + byte_width]);
            }
            Ok(result.freeze().into_byte_buffer().aligned(alignment))
        }
    )
}

/// Finds the first bad index after a kernel reports a bounds error without its location.
#[cold]
#[inline(never)]
fn out_of_bounds_err<I: UnsignedPType>(indices: &[I], len: usize) -> VortexError {
    if let Some(index) = indices
        .iter()
        .copied()
        .find(|index| index.to_usize().is_none_or(|i| i >= len))
    {
        vortex_err!("take index {index} out of bounds for length {len}")
    } else {
        vortex_err!("take index out of bounds for length {len}")
    }
}
