// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use itertools::Itertools as _;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

use crate::arrays::dict::try_piece_range;
use crate::dtype::UnsignedPType;

pub(super) fn take_slices<S: UnsignedPType + Into<u64>, L: UnsignedPType + Into<u64>>(
    values: &ByteBuffer,
    byte_width: usize,
    record_count: usize,
    starts: &[S],
    lengths: &[L],
    output_len: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ByteBuffer> {
    let slices = starts
        .iter()
        .zip_eq(lengths)
        .map(|(&start, &length)| (start.into(), length.into()));
    copy_slices(
        values,
        byte_width,
        record_count,
        slices,
        output_len,
        allocator,
    )
}

pub(super) fn take_slices_constant_length<S: UnsignedPType + Into<u64>>(
    values: &ByteBuffer,
    byte_width: usize,
    record_count: usize,
    starts: &[S],
    length: usize,
    output_len: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ByteBuffer> {
    let computed_len = starts
        .len()
        .checked_mul(length)
        .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
    vortex_ensure_eq!(
        computed_len,
        output_len,
        "PiecewiseSequenceArray expanded length does not match declared length",
    );
    copy_slices(
        values,
        byte_width,
        record_count,
        starts.iter().map(|&start| (start.into(), length as u64)),
        output_len,
        allocator,
    )
}

fn copy_slices(
    values: &ByteBuffer,
    byte_width: usize,
    record_count: usize,
    slices: impl IntoIterator<Item = (u64, u64)>,
    output_len: usize,
    allocator: &BufferAllocatorRef,
) -> VortexResult<ByteBuffer> {
    let input_byte_len = record_count
        .checked_mul(byte_width)
        .ok_or_else(|| vortex_err!("Fixed-width values buffer length overflows usize"))?;
    vortex_ensure_eq!(
        values.len(),
        input_byte_len,
        "Fixed-width values buffer length does not match record count",
    );

    let output_byte_len = output_len
        .checked_mul(byte_width)
        .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
    let mut result = BufferMut::<u8>::with_capacity_aligned_in(
        output_byte_len,
        values.alignment(),
        allocator.clone(),
    );
    let spare = &mut result.spare_capacity_mut()[..output_byte_len];
    let mut cursor = 0usize;

    for (start, length) in slices {
        let range = try_piece_range(start, length, record_count)?;
        // These multiplications cannot overflow because `range.end <= record_count` and the
        // complete values buffer length was checked above.
        let byte_start = range.start * byte_width;
        let byte_length = range.len() * byte_width;
        let source = &values[byte_start..][..byte_length];
        let next_cursor = cursor
            .checked_add(source.len())
            .ok_or_else(|| vortex_err!("PiecewiseSequenceArray output length overflows usize"))?;
        vortex_ensure!(
            next_cursor <= output_byte_len,
            "PiecewiseSequenceArray expanded byte length exceeds declared byte length",
        );
        spare[cursor..next_cursor].write_copy_of_slice(source);
        cursor = next_cursor;
    }

    // SAFETY: The loop initialized the prefix `0..cursor` of the spare capacity.
    unsafe { result.set_len(cursor) };
    vortex_ensure_eq!(
        result.len(),
        output_byte_len,
        "PiecewiseSequenceArray expanded byte length does not match declared byte length",
    );
    Ok(result.freeze().into_byte_buffer())
}
