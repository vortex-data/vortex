// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;

use fastlanes::FastLanes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::dtype::PType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::Delta;
use crate::MAX_STRIPS_PER_BLOCK;

pub mod compress;
pub mod decompress;

/// Number of elements in a single FastLanes strip.
pub const STRIP_SIZE: usize = 1024;

#[array_slots(Delta)]
pub struct DeltaSlots {
    /// Base values for each block: `num_blocks * order * lanes` non-nullable integers.
    #[slot(0)]
    pub bases: ArrayRef,
    /// Delta values in per-strip `FL_ORDER`: `deltas_len` non-nullable integers.
    #[slot(1)]
    pub deltas: ArrayRef,
    /// Logical validity, without transposition or block padding.
    #[slot(2)]
    pub validity_child: Option<ArrayRef>,
}

/// Metadata stored in memory for a [`DeltaArray`](crate::DeltaArray).
#[derive(Clone, Debug)]
pub struct DeltaData {
    pub(crate) offset: usize,
    pub(crate) order: u32,
    pub(crate) lanes: u32,
    pub(crate) strip_len: u32,
}

impl Display for DeltaData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "offset: {}, order: {}, lanes: {}, strip_len: {}",
            self.offset, self.order, self.lanes, self.strip_len
        )
    }
}

impl DeltaData {
    /// Validate and construct [`DeltaData`].
    pub fn try_new(offset: usize, order: u32, lanes: u32, strip_len: u32) -> VortexResult<Self> {
        vortex_ensure!(
            order == 1 || order == 2,
            "DeltaData order must be 1 or 2, got {order}"
        );
        vortex_ensure!(lanes > 0, "DeltaData lanes must be > 0, got {lanes}");
        vortex_ensure!(
            strip_len > 0 && strip_len >= order,
            "DeltaData strip_len ({strip_len}) must be > 0 and >= order ({order})"
        );
        let block_size = (lanes as usize)
            .checked_mul(strip_len as usize)
            .ok_or_else(|| vortex_err!("DeltaData lanes * strip_len overflowed usize"))?;
        vortex_ensure!(
            block_size > 0 && block_size.is_multiple_of(STRIP_SIZE),
            "DeltaData block_size ({block_size}) must be a positive multiple of {STRIP_SIZE}"
        );
        vortex_ensure!(
            block_size <= MAX_STRIPS_PER_BLOCK * STRIP_SIZE,
            "Delta block_size ({block_size}) exceeds {MAX_STRIPS_PER_BLOCK} strips"
        );
        vortex_ensure!(
            offset < block_size,
            "DeltaData offset ({offset}) must be less than block_size ({block_size})"
        );
        Ok(Self {
            offset,
            order,
            lanes,
            strip_len,
        })
    }

    /// Physical offset into the first block.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Delta order (`1` or `2`).
    #[inline]
    pub fn order(&self) -> u32 {
        self.order
    }

    /// Number of lanes per block (`T::LANES`).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.lanes as usize
    }

    /// Number of elements per lane per block.
    #[inline]
    pub fn strip_len(&self) -> usize {
        self.strip_len as usize
    }

    /// Number of logical elements per block (`lanes * strip_len`).
    #[inline]
    pub fn block_size(&self) -> usize {
        self.lanes() * self.strip_len()
    }

    /// Number of 1,024-element strips per block (`block_size / 1024`).
    #[inline]
    pub fn strips_per_block(&self) -> usize {
        self.block_size() / STRIP_SIZE
    }
}

/// Extension methods for [`DeltaArray`](crate::DeltaArray) and views of it.
pub trait DeltaArrayExt: TypedArrayRef<Delta> {
    #[inline]
    fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    fn order(&self) -> u32 {
        self.order
    }

    #[inline]
    fn lanes(&self) -> usize {
        self.lanes as usize
    }

    #[inline]
    fn strip_len(&self) -> usize {
        self.strip_len as usize
    }

    #[inline]
    fn block_size(&self) -> usize {
        self.lanes() * self.strip_len()
    }

    #[inline]
    fn strips_per_block(&self) -> usize {
        self.block_size() / STRIP_SIZE
    }
}

impl<T: TypedArrayRef<Delta>> DeltaArrayExt for T {}

/// Returns `T::LANES` for an integer [`PType`].
pub(crate) fn lane_count(ptype: PType) -> usize {
    match_each_unsigned_integer_ptype!(ptype.to_unsigned(), |T| { T::LANES })
}

/// Fill-forward null values in `values`, backfilling leading nulls in each `block_size` block with
/// that block's first valid value so null positions do not create delta spikes.
pub(crate) fn fill_forward_nulls<T: Copy + Default>(
    values: Buffer<T>,
    validity: &Validity,
    block_size: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Buffer<T>> {
    match validity {
        Validity::NonNullable | Validity::AllValid => Ok(values),
        Validity::AllInvalid => Ok(Buffer::zeroed(values.len())),
        Validity::Array(validity_array) => {
            let bit_buffer = validity_array
                .clone()
                .execute::<BoolArray>(ctx)?
                .to_bit_buffer();
            let mut last_valid = T::default();
            let mut filled = match values.try_into_mut() {
                Ok(mut to_fill_mut) => {
                    for (v, is_valid) in to_fill_mut.iter_mut().zip(bit_buffer.iter()) {
                        if is_valid {
                            last_valid = *v;
                        } else {
                            *v = last_valid;
                        }
                    }
                    to_fill_mut
                }
                Err(to_fill) => {
                    let mut to_fill_mut = BufferMut::<T>::with_capacity(to_fill.len());
                    for (v, (out, is_valid)) in to_fill.iter().zip(
                        to_fill_mut
                            .spare_capacity_mut()
                            .iter_mut()
                            .zip(bit_buffer.iter()),
                    ) {
                        if is_valid {
                            last_valid = *v;
                        }
                        out.write(last_valid);
                    }
                    // SAFETY: every element in `0..to_fill.len()` was written above.
                    unsafe { to_fill_mut.set_len(to_fill.len()) };
                    to_fill_mut
                }
            };
            backfill_leading_nulls(&mut filled, &bit_buffer, block_size);
            Ok(filled.freeze())
        }
    }
}

/// Overwrites nulls before each block's first valid value with that first valid value.
fn backfill_leading_nulls<T: Copy>(values: &mut [T], validity: &BitBuffer, block_size: usize) {
    for (block_idx, block) in values.chunks_mut(block_size).enumerate() {
        let block_start = block_idx * block_size;
        let first_valid = validity
            .slice(block_start..block_start + block.len())
            .set_indices()
            .next();
        if let Some(first_valid) = first_valid.filter(|&first_valid| first_valid > 0) {
            let value = block[first_valid];
            block[..first_valid].fill(value);
        }
    }
}
