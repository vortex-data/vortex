// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Encode and decode kernels for [`StridedDelta`](crate::StridedDelta).

use num_traits::WrappingAdd;
use num_traits::WrappingSub;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_mask::Mask;

use crate::StridedDelta;
use crate::StridedDeltaArray;

/// Encodes an integer [`PrimitiveArray`] using strided vertical deltas.
///
/// For each element `i`:
/// - On the first row of a reset block (`block_pos < stride`), `delta[i] = val[i]`.
/// - On subsequent rows (`block_pos >= stride`), `delta[i] = val[i].wrapping_sub(val[i - stride])`.
///
/// Null positions carry forward the previous value at `i - stride` (or `0` on row 0) so that
/// nulls emit zero deltas and do not introduce spikes into the residual stream.
///
/// `reset_rows == 0` disables periodic resets (only row 0 of the array is a seed row).
///
/// # Errors
///
/// Returns an error if `array` is not an integer primitive array, if `stride == 0`, or if
/// `reset_rows * stride` overflows `usize`.
pub fn strided_delta_encode(
    array: &PrimitiveArray,
    stride: usize,
    reset_rows: u32,
    ctx: &mut ExecutionCtx,
) -> VortexResult<StridedDeltaArray> {
    vortex_ensure!(
        array.ptype().is_int(),
        "StridedDelta requires an integer PType, got {}",
        array.ptype()
    );
    vortex_ensure!(stride >= 1, "StridedDelta stride must be >= 1");

    let block_len = block_len_opt(stride, reset_rows)?;
    let validity = array.validity()?;
    let mask = validity.execute_mask(array.len(), ctx)?;

    let deltas = match_each_integer_ptype!(array.ptype(), |T| {
        encode_typed::<T>(array.as_slice::<T>(), stride, block_len, &mask)
    });

    StridedDelta::try_new(deltas, stride, reset_rows, 0, array.len(), validity)
}

/// Decodes a strided delta buffer back into a canonical [`PrimitiveArray`].
///
/// # Errors
///
/// Returns an error if `deltas` is not an integer primitive array, if `stride == 0`, or if
/// `offset + len > deltas.len()`.
pub fn strided_delta_decode(
    deltas: &PrimitiveArray,
    stride: usize,
    reset_rows: u32,
    offset: usize,
    len: usize,
    validity: Validity,
) -> VortexResult<PrimitiveArray> {
    vortex_ensure!(
        deltas.ptype().is_int(),
        "StridedDelta requires an integer PType, got {}",
        deltas.ptype()
    );
    vortex_ensure!(stride >= 1, "StridedDelta stride must be >= 1");
    let end = offset
        .checked_add(len)
        .ok_or_else(|| vortex_error::vortex_err!("StridedDelta offset + len overflow"))?;
    vortex_ensure!(
        end <= deltas.len(),
        "StridedDelta offset + len ({end}) exceeds deltas length ({})",
        deltas.len()
    );

    let block_len = block_len_opt(stride, reset_rows)?;

    Ok(match_each_integer_ptype!(deltas.ptype(), |T| {
        let decoded = decode_typed::<T>(deltas.as_slice::<T>(), stride, block_len, offset, len);
        PrimitiveArray::new(decoded, validity)
    }))
}

/// Computes `reset_rows * stride` when `reset_rows > 0`, returning `None` when `reset_rows == 0`.
pub(crate) fn block_len_opt(stride: usize, reset_rows: u32) -> VortexResult<Option<usize>> {
    if reset_rows == 0 {
        return Ok(None);
    }
    let rows = usize::try_from(reset_rows)
        .map_err(|_| vortex_error::vortex_err!("StridedDelta reset_rows overflows usize"))?;
    let block = rows
        .checked_mul(stride)
        .ok_or_else(|| vortex_error::vortex_err!("StridedDelta reset_rows * stride overflow"))?;
    Ok(Some(block))
}

fn encode_typed<T: NativePType + WrappingSub>(
    values: &[T],
    stride: usize,
    block_len: Option<usize>,
    mask: &Mask,
) -> vortex_array::ArrayRef {
    let len = values.len();
    let mut deltas = BufferMut::<T>::with_capacity(len);

    match mask {
        Mask::AllTrue(_) => {
            encode_block_range_dense(values, stride, block_len, &mut deltas);
        }
        Mask::AllFalse(_) => {
            deltas.push_n(T::zero(), len);
        }
        Mask::Values(valid) => {
            let bits = valid.bit_buffer();
            let mut filled = vec![T::zero(); len];
            let step = block_len.unwrap_or(len).max(1);
            let mut block_start = 0;
            while block_start < len {
                let block_end = (block_start + step).min(len);
                let seed_end = (block_start + stride).min(block_end);
                for i in block_start..seed_end {
                    let v = if bits.value(i) { values[i] } else { T::zero() };
                    filled[i] = v;
                    deltas.push(v);
                }
                for i in seed_end..block_end {
                    let prev = filled[i - stride];
                    if bits.value(i) {
                        let v = values[i];
                        filled[i] = v;
                        deltas.push(v.wrapping_sub(&prev));
                    } else {
                        filled[i] = prev;
                        deltas.push(T::zero());
                    }
                }
                block_start = block_end;
            }
        }
    }

    PrimitiveArray::new(deltas.freeze(), Validity::NonNullable).into_array()
}

fn encode_block_range_dense<T: NativePType + WrappingSub>(
    values: &[T],
    stride: usize,
    block_len: Option<usize>,
    deltas: &mut BufferMut<T>,
) {
    let len = values.len();
    let step = block_len.unwrap_or(len).max(1);
    let mut block_start = 0;
    while block_start < len {
        let block_end = (block_start + step).min(len);
        let seed_end = (block_start + stride).min(block_end);
        deltas.extend_from_slice(&values[block_start..seed_end]);
        if seed_end < block_end {
            let prev_slice = &values[block_start..block_end - stride];
            let curr_slice = &values[seed_end..block_end];
            deltas.extend(
                curr_slice
                    .iter()
                    .zip(prev_slice.iter())
                    .map(|(c, p)| c.wrapping_sub(p)),
            );
        }
        block_start = block_end;
    }
}

fn decode_typed<T: NativePType + WrappingAdd>(
    deltas: &[T],
    stride: usize,
    block_len: Option<usize>,
    offset: usize,
    len: usize,
) -> vortex_buffer::Buffer<T> {
    if len == 0 {
        return vortex_buffer::Buffer::empty();
    }

    let end = offset + len;
    // Skip any complete reset blocks that precede `offset`.
    let decode_start = match block_len {
        Some(block) => (offset / block) * block,
        None => 0,
    };
    let decode_len = end - decode_start;
    let mut out = BufferMut::<T>::with_capacity(decode_len);
    out.extend_from_slice(&deltas[decode_start..end]);

    let slice = out.as_mut_slice();
    let step = block_len.unwrap_or(decode_len).max(1);
    let mut block_start = 0;
    while block_start < decode_len {
        let block_end = (block_start + step).min(decode_len);
        decode_block_in_place(&mut slice[block_start..block_end], stride);
        block_start = block_end;
    }

    let rel_offset = offset - decode_start;
    out.freeze().slice(rel_offset..rel_offset + len)
}

/// Reconstructs a single reset block in place: `block[i] += block[i - stride]` for `i >= stride`.
///
/// Processes one non-overlapping row of length `stride` at a time via `split_at_mut`, giving LLVM
/// disjoint `&[T]` and `&mut [T]` slices so the inner loop auto-vectorizes cleanly for large
/// strides without `unsafe`.
fn decode_block_in_place<T: NativePType + WrappingAdd>(block: &mut [T], stride: usize) {
    let len = block.len();
    if len <= stride {
        return;
    }

    let mut row_start = stride;
    while row_start < len {
        let row_len = (len - row_start).min(stride);
        let (decoded, rest) = block.split_at_mut(row_start);
        let prev_row = &decoded[row_start - stride..row_start - stride + row_len];
        let curr_row = &mut rest[..row_len];
        for (dst, &prev) in curr_row.iter_mut().zip(prev_row.iter()) {
            *dst = prev.wrapping_add(dst);
        }
        row_start += stride;
    }
}
