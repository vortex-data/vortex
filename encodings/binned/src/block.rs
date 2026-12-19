// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validate the bin IDs and residual streams as each block is read.

use binned::DecodeLuts;
use binned::read_lane_offsets;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_pivco::Pivco;

use crate::Binned;
use crate::BinnedArraySlotsExt;
use crate::BinnedData;

impl BinnedData {
    /// Stream Pivco blocks only when they align with the residuals.
    pub(crate) fn aligned_pivco<'a>(&self, ids: &'a ArrayRef) -> Option<ArrayView<'a, Pivco>> {
        ids.as_opt::<Pivco>().filter(|p| {
            p.data().block_size() == self.block_size()
                && p.data().offset() == 0
                && p.data().encoded_len() == ids.len()
        })
    }
}

pub(super) struct Decoder {
    luts: DecodeLuts,
    bins: usize,
    pow2: bool,
    max_ebits: u8,
    tz: u8,
    offsets: ByteBuffer,
    bits: ByteBuffer,
    /// Byte position of `bits[0]` within the `raw_bits` child.
    base: usize,
}

impl Decoder {
    /// Read the lane offsets and bring the whole `raw_bits` child to host bytes.
    pub(super) fn new(array: ArrayView<'_, Binned>, ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        Self::with_bits(array, array.raw_bits().clone(), 0, ctx)
    }

    /// Bring only the bytes of block `index` (and their padding) to the host, so a single read
    /// does not decode a compressed `raw_bits` child in full.
    pub(super) fn for_block(
        array: ArrayView<'_, Binned>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let data = array.data();
        if data.max_ebits() == 0 {
            return Self::new(array, ctx);
        }
        let offsets = data.raw_lane_offsets().try_to_host_sync()?;
        let entry = |i: usize| -> VortexResult<usize> {
            let bytes = offsets
                .get(i * 4..i * 4 + 4)
                .ok_or_else(|| vortex_err!("Missing lane offset for block {index}"))?;
            Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
        };
        let (start, end) = (entry(index * 4)?, entry(index * 4 + 4)?);
        let len = array.raw_bits().len();
        vortex_ensure!(
            start <= end,
            "Invalid Binned residual range {start}..{end} for {len} bytes"
        );
        // Every block needs 16 bytes of slack after it, as in a full decode.
        let stop = end
            .checked_add(16)
            .filter(|&stop| stop <= len)
            .ok_or_else(|| vortex_err!("Missing residual padding"))?;
        let bits = array.raw_bits().slice(start..stop)?;
        Self::with_bits(array, bits, start, ctx)
    }

    fn with_bits(
        array: ArrayView<'_, Binned>,
        bits: ArrayRef,
        base: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let data = array.data();
        let bits = bits
            .execute::<PrimitiveArray>(ctx)?
            .buffer_handle()
            .try_to_host_sync()?;
        Ok(Self {
            luts: DecodeLuts::from_slices(data.lowers(), data.ebits()),
            bins: data.bin_count(),
            pow2: data.is_pow2_table(),
            max_ebits: data.max_ebits(),
            tz: data.tz(),
            offsets: data.raw_lane_offsets().try_to_host_sync()?,
            bits,
            base,
        })
    }

    pub(super) fn block<'a>(&'a self, index: usize, ids: &'a [u8]) -> VortexResult<Block<'a>> {
        if self.bins < 256 {
            let max = ids.iter().copied().max().unwrap_or_default();
            vortex_ensure!(usize::from(max) < self.bins, "Undefined bin ID {max}");
        }
        let offsets = if self.max_ebits == 0 {
            [0; 4]
        } else {
            let rebase = |offset: usize| {
                offset
                    .checked_sub(self.base)
                    .ok_or_else(|| vortex_err!("Lane offset precedes the decoded residuals"))
            };
            let raw = read_lane_offsets(self.offsets.as_slice(), index);
            let offsets = [
                rebase(raw[0])?,
                rebase(raw[1])?,
                rebase(raw[2])?,
                rebase(raw[3])?,
            ];
            let end = (index + 1) * 16;
            let last = rebase(u32::from_le_bytes(
                *self.offsets[end..]
                    .first_chunk()
                    .ok_or_else(|| vortex_err!("Missing lane end"))?,
            ) as usize)?;
            vortex_ensure!(
                last <= self.bits.len().saturating_sub(16),
                "Missing residual padding"
            );
            // Complete quads use all four lanes. The final one to three rows use lane zero.
            let bits = if self.pow2 {
                lane_bits(ids, |id| id.saturating_sub(1))
            } else {
                lane_bits(ids, |id| self.luts.eb[usize::from(id)])
            };
            for lane in 0..4 {
                let next = offsets.get(lane + 1).copied().unwrap_or(last);
                vortex_ensure!(
                    next.checked_sub(offsets[lane])
                        .is_some_and(|n| n >= bits[lane].div_ceil(8)),
                    "Truncated residual lane {lane} in block {index}"
                );
            }
            offsets
        };
        Ok(Block {
            decoder: self,
            ids,
            offsets,
        })
    }
}

pub(super) struct Block<'a> {
    decoder: &'a Decoder,
    ids: &'a [u8],
    offsets: [usize; 4],
}

impl Block<'_> {
    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }

    /// Locate one residual without allocating a decoded block.
    pub(super) fn value(&self, pos: usize) -> VortexResult<u64> {
        let id = usize::from(
            *self
                .ids
                .get(pos)
                .ok_or_else(|| vortex_err!("Missing bin ID at {pos}"))?,
        );
        let luts = &self.decoder.luts;
        if luts.eb[id] == 0 {
            return Ok(luts.lo[id]);
        }
        let tail = self.ids.len() / 4 * 4;
        let lane = if pos < tail { pos % 4 } else { 0 };
        let mut bit = 0;
        for i in (lane..pos.min(tail)).step_by(4) {
            bit += usize::from(luts.eb[usize::from(self.ids[i])]);
        }
        for i in tail..pos {
            bit += usize::from(luts.eb[usize::from(self.ids[i])]);
        }
        let start = self.offsets[lane] + bit / 8;
        let word = u128::from_le_bytes(
            *self.decoder.bits[start..]
                .first_chunk()
                .ok_or_else(|| vortex_err!("Missing residual"))?,
        );
        let residual = (word >> (bit % 8)) & u128::from(luts.mask[id]);
        Ok(luts.lo[id].wrapping_add(u64::try_from(residual)?))
    }

    pub(super) fn unpack(&self, dst: &mut [u64]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths and the 16-byte padding.
        unsafe {
            binned::unpack_block_4way_u64(
                self.ids,
                self.offsets,
                &d.bits,
                &d.luts,
                d.max_ebits,
                dst,
            )
        }
    }

    pub(super) fn unpack_i64(&self, dst: &mut [i64]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths and the 16-byte padding.
        unsafe {
            binned::unpack_block_4way_i64(
                self.ids,
                self.offsets,
                &d.bits,
                &d.luts,
                d.max_ebits,
                dst,
            )
        }
    }

    pub(super) fn unpack_f64(&self, dst: &mut [f64]) {
        assert_eq!(self.ids.len(), dst.len());
        let d = self.decoder;
        // SAFETY: Decoder::block checked all four lane lengths and the 16-byte padding.
        unsafe {
            binned::unpack_block_4way_f64(
                self.ids,
                self.offsets,
                &d.bits,
                &d.luts,
                d.max_ebits,
                d.tz,
                dst,
            )
        }
    }
}

fn lane_bits(ids: &[u8], width: impl Fn(u8) -> u8) -> [usize; 4] {
    let (quads, tail) = ids.as_chunks::<4>();
    let mut bits = [0usize; 4];
    for quad in quads {
        for lane in 0..4 {
            bits[lane] += usize::from(width(quad[lane]));
        }
    }
    for &id in tail {
        bits[0] += usize::from(width(id));
    }
    bits
}
