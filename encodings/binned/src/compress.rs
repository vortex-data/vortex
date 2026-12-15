// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

use std::fmt::Display;

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_pivco::ByteOptions;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArray;
use crate::BinnedData;
use crate::DEFAULT_BINNED_BLOCK_SIZE;

/// Maximum extra bits/value tolerated to auto-promote `PHA` -> `OP-PHA` for `bin_ids` so range
/// predicates (`<`, `<=`, `>`, `>=`) can execute via `vortex.pivco` spine-walking.
const OP_PHA_PROMOTE_MAX_PENALTY_BPV: f64 = 0.02;

/// Chooses `OP-PHA` when its estimated cost is within `OP_PHA_PROMOTE_MAX_PENALTY_BPV`
/// (`0.02 bpv`) of `PHA`, otherwise chooses `PHA`.
fn choose_auto_byte_options(syms: &[u8], block_size: usize) -> ByteOptions {
    let n = syms.len();
    if n == 0 {
        return ByteOptions::op_pha().with_block_size(block_size);
    }
    let mut counts = [0u64; 256];
    let step = (n / 16_384).max(1);
    let mut sn = 0usize;
    let mut i = 0usize;
    while i < n {
        counts[usize::from(syms[i])] += 1;
        sn += 1;
        i += step;
    }
    let pha_opts = ByteOptions::pha().with_block_size(block_size);
    let op_opts = ByteOptions::op_pha().with_block_size(block_size);
    let pha_bits = vortex_pivco::estimate_byte_compressed_bits(&counts, sn, block_size, pha_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let op_bits = vortex_pivco::estimate_byte_compressed_bits(&counts, sn, block_size, op_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let penalty_bits = (OP_PHA_PROMOTE_MAX_PENALTY_BPV * (sn as f64)).round() as usize;
    if op_bits <= pha_bits.saturating_add(penalty_bits) {
        op_opts
    } else {
        pha_opts
    }
}

fn empty_aligned_u32() -> BufferHandle {
    BufferHandle::new_host(ByteBufferMut::with_capacity_aligned(0, Alignment::of::<u32>()).freeze())
}

// `binned` stores lane byte offsets as u32 before appending 16 bytes of trailing slack.
fn check_residual_payload_len(raw_bits_len: usize) -> VortexResult<()> {
    vortex_ensure!(
        u32::try_from(raw_bits_len.saturating_sub(16)).is_ok(),
        "Binned residual payload ({raw_bits_len} bytes) exceeds 4 GiB u32 offset limit"
    );
    Ok(())
}

// Check the child codec's limit before the residual packer allocates lane buffers.
fn encoding_block_size(opts: Option<ByteOptions>) -> VortexResult<usize> {
    let size = opts
        .map(|o| o.block_size)
        .filter(|&n| n != 0)
        .unwrap_or(DEFAULT_BINNED_BLOCK_SIZE);
    vortex_ensure!(
        size <= vortex_pivco::MAX_BYTE_BLOCK_SIZE,
        "Unsupported Pivco block size {size}"
    );
    Ok(size)
}

fn nonnegative(x: impl TryInto<u64> + Copy + Display) -> VortexResult<u64> {
    x.try_into().map_err(|_| {
        vortex_err!("Binned::encode_pow2 requires non-negative signed integers, got {x}")
    })
}

impl Binned {
    /// Encodes a non-negative integer [`PrimitiveArray`] (`u8..u64` or non-negative `i8..i64`)
    /// using the implicit `Pow2` bin table (no table bytes in metadata) +
    /// 4-way interleaved `raw_bits` + [`Pivco`] `bin_ids`.
    pub fn encode_pow2(
        array: ArrayView<'_, Primitive>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_pow2_inner(array, None, ctx)
    }

    /// Encodes a non-negative integer [`PrimitiveArray`] with explicit [`ByteOptions`] using the
    /// implicit `Pow2` bin table.
    pub fn encode_pow2_with_options(
        array: ArrayView<'_, Primitive>,
        opts: ByteOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        Self::encode_pow2_inner(array, Some(opts), ctx)
    }

    fn encode_pow2_inner(
        array: ArrayView<'_, Primitive>,
        explicit_opts: Option<ByteOptions>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        let ptype = array.ptype();
        vortex_ensure!(
            ptype.is_int(),
            "Binned::encode_pow2 requires an integer ptype, got {ptype}"
        );
        let block_size = encoding_block_size(explicit_opts)?;
        let validity = array.validity()?;
        let mask = validity.execute_mask(array.len(), ctx)?;
        let all_valid = mask.all_true();

        // The packer accepts u64 directly. Only widen narrower inputs or replace nulls.
        let widened;
        let values = if ptype == PType::U64 && all_valid {
            array.as_slice::<u64>()
        } else {
            widened = vortex_array::match_each_integer_ptype!(ptype, |I| {
                array
                    .as_slice::<I>()
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        if all_valid || mask.value(i) {
                            nonnegative(x)
                        } else {
                            Ok(0)
                        }
                    })
                    .collect::<VortexResult<Vec<_>>>()?
            });
            &widened
        };
        let parts = binned::encode_u64_pow2(values, block_size);
        Self::from_encoded(array, validity, block_size, explicit_opts, parts, ctx)
    }

    fn from_encoded(
        array: ArrayView<'_, Primitive>,
        validity: Validity,
        block_size: usize,
        explicit_opts: Option<ByteOptions>,
        parts: binned::EncodedBinned,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<BinnedArray> {
        check_residual_payload_len(parts.raw_bits.len())?;
        let opts = match explicit_opts {
            Some(opts) => opts.with_block_size(block_size),
            None => choose_auto_byte_options(&parts.bin_ids, block_size),
        };
        // The ID stream must stay non-nullable. Replacing an ID can change the residual width.
        let ids = PrimitiveArray::new(Buffer::from(parts.bin_ids), Validity::NonNullable);
        let child = Pivco::encode_with_options(ids.as_view(), opts, ctx)?.into_array();
        let offsets = if parts.raw_lane_offsets.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::copy_from_aligned(
                &parts.raw_lane_offsets,
                Alignment::of::<u32>(),
            ))
        };
        let bits = if parts.raw_bits.is_empty() {
            empty_aligned_u32()
        } else {
            BufferHandle::new_host(ByteBuffer::from(parts.raw_bits))
        };
        let data = BinnedData::try_new_pow2(0, block_size, parts.max_ebits, offsets, bits)?;
        let out = Self::try_new(array.dtype().clone(), array.len(), data, child, validity)?;
        out.statistics().inherit_from(array.statistics());
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
