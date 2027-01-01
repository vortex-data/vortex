// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use fastlanes::FL_ORDER;
use fastlanes::FastLanes;
use num_traits::WrappingSub;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::PrimitiveArrayExt;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::MAX_STRIPS_PER_BLOCK;
use crate::STRIP_SIZE;
use crate::array::fill_forward_nulls;

/// Encode non-nullable `bases` and `deltas` for `array` with the given `order` (`1` or `2`) and
/// `strips_per_block` (`1..=MAX_STRIPS_PER_BLOCK`, where each strip is 1,024 elements).
///
/// The caller retains the source array's validity.
pub fn delta_compress(
    array: &PrimitiveArray,
    order: u32,
    strips_per_block: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(PrimitiveArray, PrimitiveArray)> {
    vortex_ensure!(
        order == 1 || order == 2,
        "delta_compress order must be 1 or 2, got {order}"
    );
    vortex_ensure!(
        (1..=MAX_STRIPS_PER_BLOCK).contains(&strips_per_block),
        "strips_per_block must be in 1..={MAX_STRIPS_PER_BLOCK}, got {strips_per_block}"
    );
    let original_ptype = array.ptype();
    vortex_ensure!(
        original_ptype.is_int(),
        "delta_compress expects an integer primitive array, got {original_ptype}"
    );

    if order == 1 && strips_per_block == 1 {
        return vortex_fastlanes::delta_compress(array, ctx);
    }

    let block_size = strips_per_block
        .checked_mul(STRIP_SIZE)
        .ok_or_else(|| vortex_err!("delta_compress block_size overflowed usize"))?;
    let validity = array.validity()?;
    let unsigned = array.reinterpret_cast(original_ptype.to_unsigned());

    Ok(match_each_unsigned_integer_ptype!(unsigned.ptype(), |T| {
        let filled = fill_forward_nulls(unsigned.to_buffer::<T>(), &validity, block_size, ctx)?;
        let (bases, deltas) = compress_primitive::<T>(&filled, order, strips_per_block)?;
        (
            PrimitiveArray::new(bases, Validity::NonNullable).reinterpret_cast(original_ptype),
            PrimitiveArray::new(deltas, Validity::NonNullable).reinterpret_cast(original_ptype),
        )
    }))
}

fn compress_primitive<T>(
    values: &[T],
    order: u32,
    strips_per_block: usize,
) -> VortexResult<(Buffer<T>, Buffer<T>)>
where
    T: NativePType + FastLanes + WrappingSub,
{
    let lanes = T::LANES;
    let rows_per_strip = T::T;
    let block_size = strips_per_block * STRIP_SIZE;
    let strip_len = strips_per_block * rows_per_strip;
    debug_assert_eq!(lanes * strip_len, block_size);

    if values.is_empty() {
        return Ok((Buffer::empty(), Buffer::empty()));
    }

    let num_blocks = values.len().div_ceil(block_size);
    let deltas_len = num_blocks
        .checked_mul(block_size)
        .ok_or_else(|| vortex_err!("deltas_len overflowed usize"))?;
    let bases_len = num_blocks
        .checked_mul(order as usize)
        .and_then(|v| v.checked_mul(lanes))
        .ok_or_else(|| vortex_err!("bases_len overflowed usize"))?;

    let mut bases = BufferMut::<T>::with_capacity(bases_len);
    let mut deltas = BufferMut::<T>::zeroed(deltas_len);
    let deltas_slice = deltas.as_mut_slice();

    let full_blocks = values.len() / block_size;
    for blk in 0..full_blocks {
        let block = &values[blk * block_size..(blk + 1) * block_size];
        let out_deltas = &mut deltas_slice[blk * block_size..(blk + 1) * block_size];
        encode_block(block, order, strips_per_block, &mut bases, out_deltas);
    }

    let rem = &values[full_blocks * block_size..];
    if let Some(&last) = rem.last() {
        let mut padded = vec![last; block_size];
        padded[..rem.len()].copy_from_slice(rem);
        let out_deltas =
            &mut deltas_slice[full_blocks * block_size..(full_blocks + 1) * block_size];
        encode_block(&padded, order, strips_per_block, &mut bases, out_deltas);
    }

    assert_eq!(bases.len(), bases_len);
    Ok((bases.freeze(), deltas.freeze()))
}

fn encode_block<T>(
    block: &[T],
    order: u32,
    strips_per_block: usize,
    bases: &mut BufferMut<T>,
    out_deltas: &mut [T],
) where
    T: NativePType + FastLanes + WrappingSub,
{
    let lanes = T::LANES;
    let rows_per_strip = T::T;
    let strip_len = strips_per_block * rows_per_strip;
    let order_groups = rows_per_strip / 8;

    if order == 1 {
        for lane in 0..lanes {
            let lane_slice = &block[lane * strip_len..(lane + 1) * strip_len];
            bases.push(lane_slice[0]);
            for s in 0..strips_per_block {
                let strip_out = &mut out_deltas[s * STRIP_SIZE..(s + 1) * STRIP_SIZE];
                let row_base = s * rows_per_strip;
                for o in 0..order_groups {
                    let fl_base = FL_ORDER[o] * 16 + lane;
                    for r8 in 0..8 {
                        let r = row_base + o * 8 + r8;
                        let d = if r == 0 {
                            T::zero()
                        } else {
                            lane_slice[r].wrapping_sub(&lane_slice[r - 1])
                        };
                        strip_out[fl_base + r8 * 128] = d;
                    }
                }
            }
        }
    } else {
        debug_assert_eq!(order, 2);
        // Layout of bases for order 2: first `b0[0..lanes]`, then `b1[0..lanes]`.
        for lane in 0..lanes {
            bases.push(block[lane * strip_len]);
        }
        for lane in 0..lanes {
            bases.push(block[lane * strip_len + 1]);
        }
        for lane in 0..lanes {
            let lane_slice = &block[lane * strip_len..(lane + 1) * strip_len];
            for s in 0..strips_per_block {
                let strip_out = &mut out_deltas[s * STRIP_SIZE..(s + 1) * STRIP_SIZE];
                let row_base = s * rows_per_strip;
                for o in 0..order_groups {
                    let fl_base = FL_ORDER[o] * 16 + lane;
                    for r8 in 0..8 {
                        let r = row_base + o * 8 + r8;
                        let d = if r < 2 {
                            T::zero()
                        } else {
                            let d1_curr = lane_slice[r].wrapping_sub(&lane_slice[r - 1]);
                            let d1_prev = lane_slice[r - 1].wrapping_sub(&lane_slice[r - 2]);
                            d1_curr.wrapping_sub(&d1_prev)
                        };
                        strip_out[fl_base + r8 * 128] = d;
                    }
                }
            }
        }
    }
}
