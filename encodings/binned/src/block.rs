// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Validate the bin IDs and residual streams as each block is read.

use binned::DecodeLuts;
use binned::read_lane_offsets;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::BinnedData;

pub(super) struct Decoder {
    luts: DecodeLuts,
    bins: usize,
    pow2: bool,
    max_ebits: u8,

    offsets: ByteBuffer,
    bits: ByteBuffer,
}

impl Decoder {
    pub(super) fn new(data: &BinnedData) -> VortexResult<Self> {
        Ok(Self {
            luts: DecodeLuts::from_slices(data.lowers(), data.ebits()),
            bins: data.bin_count(),
            pow2: data.is_pow2_table(),
            max_ebits: data.max_ebits(),

            offsets: data.raw_lane_offsets().try_to_host_sync()?,
            bits: data.raw_bits().try_to_host_sync()?,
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
            let offsets = read_lane_offsets(self.offsets.as_slice(), index);
            let end = (index + 1) * 16;
            let last = u32::from_le_bytes(
                *self.offsets[end..]
                    .first_chunk()
                    .ok_or_else(|| vortex_err!("Missing lane end"))?,
            ) as usize;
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
