// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::EqMode;
use vortex_array::buffer::BufferHandle;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;

#[cfg(test)]
mod tests;

/// Bin table representation for a numeric array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinTable {
    /// Implicit power-of-2 bins anchored at `0` (`0, 1, 2..3, 4..7, ...`), 0 bytes in metadata.
    Pow2 {
        /// Maximum extra bit width (`0` when `raw_bits` is empty, otherwise `<= 63`).
        max_ebits: u8,
    },
    /// Explicit DP-learned contiguous bin table stored in protobuf metadata.
    Explicit {
        /// Sorted bin lower bounds in ordered-`u64` space (`1..=256` entries).
        lowers: Arc<[u64]>,
        /// Per-bin extra bit widths (`0..=64`, same length as `lowers`).
        ebits: Arc<[u8]>,
        /// Cached maximum of `ebits`.
        max_ebits: u8,
    },
}

/// Encoding-specific state and buffers for a numeric array.
#[derive(Clone, Debug)]
pub struct BinnedData {
    offset: usize,
    block_size: usize,
    tz: u8,
    bin_table: BinTable,
    raw_lane_offsets: BufferHandle,
    raw_bits: BufferHandle,
}

impl Display for BinnedData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "block_size: {}, offset: {}, tz: {}, table: {}, bins: {}, max_ebits: {}",
            self.block_size,
            self.offset,
            self.tz,
            if self.is_pow2_table() {
                "pow2"
            } else {
                "explicit"
            },
            self.lowers().len(),
            self.max_ebits(),
        )
    }
}

impl ArrayHash for BinnedData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.offset.hash(state);
        self.block_size.hash(state);
        self.tz.hash(state);
        self.bin_table.hash(state);
        self.raw_lane_offsets.array_hash(state, accuracy);
        self.raw_bits.array_hash(state, accuracy);
    }
}

impl ArrayEq for BinnedData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.offset == other.offset
            && self.block_size == other.block_size
            && self.tz == other.tz
            && self.bin_table == other.bin_table
            && self
                .raw_lane_offsets
                .array_eq(&other.raw_lane_offsets, accuracy)
            && self.raw_bits.array_eq(&other.raw_bits, accuracy)
    }
}

impl BinnedData {
    /// Constructs [`BinnedData`] with an explicit bin table after checking basic metadata invariants.
    pub fn try_new(
        offset: usize,
        block_size: usize,
        tz: u8,
        lowers: Arc<[u64]>,
        ebits: Arc<[u8]>,
        raw_lane_offsets: BufferHandle,
        raw_bits: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            block_size > 0 && u32::try_from(block_size).is_ok(),
            "Binned block_size must fit a nonzero u32"
        );
        vortex_ensure!(
            offset < block_size,
            "Binned offset {offset} must be < block_size {block_size}"
        );
        vortex_ensure!(
            !lowers.is_empty() && lowers.len() <= 256,
            "Binned lowers len {} must be in 1..=256",
            lowers.len()
        );
        vortex_ensure_eq!(
            lowers.len(),
            ebits.len(),
            "Binned lowers and ebits lengths must match"
        );
        vortex_ensure!(
            lowers.windows(2).all(|w| w[0] < w[1]),
            "Binned lowers must be strictly increasing"
        );
        let mut max_ebits = 0u8;
        for &eb in ebits.iter() {
            vortex_ensure!(eb <= 64, "Binned ebits {eb} must be <= 64");
            max_ebits = max_ebits.max(eb);
        }
        Ok(Self {
            offset,
            block_size,
            tz,
            bin_table: BinTable::Explicit {
                lowers,
                ebits,
                max_ebits,
            },
            raw_lane_offsets,
            raw_bits,
        })
    }

    /// Constructs [`BinnedData`] using the implicit `Pow2` bin table (`0, 1, 2..3, 4..7, ...`).
    pub fn try_new_pow2(
        offset: usize,
        block_size: usize,
        max_ebits: u8,
        raw_lane_offsets: BufferHandle,
        raw_bits: BufferHandle,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            block_size > 0 && u32::try_from(block_size).is_ok(),
            "Binned block_size must fit a nonzero u32"
        );
        vortex_ensure!(
            offset < block_size,
            "Binned offset {offset} must be < block_size {block_size}"
        );
        vortex_ensure!(
            max_ebits <= 63,
            "Binned pow2 max_ebits {max_ebits} must be <= 63"
        );
        Ok(Self {
            offset,
            block_size,
            tz: 0,
            bin_table: BinTable::Pow2 { max_ebits },
            raw_lane_offsets,
            raw_bits,
        })
    }

    /// Element offset within the first block.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Rows per block.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// `FloatQuant` trailing-zero shift.
    #[inline]
    pub fn tz(&self) -> u8 {
        self.tz
    }

    /// The bin table representation (`Pow2` or `Explicit`).
    #[inline]
    pub fn bin_table(&self) -> &BinTable {
        &self.bin_table
    }

    /// Returns `true` when this array uses the implicit `Pow2` bin table.
    #[inline]
    pub fn is_pow2_table(&self) -> bool {
        matches!(self.bin_table, BinTable::Pow2 { .. })
    }

    /// Maximum extra bit width across all bins.
    #[inline]
    pub fn max_ebits(&self) -> u8 {
        match &self.bin_table {
            BinTable::Pow2 { max_ebits } | BinTable::Explicit { max_ebits, .. } => *max_ebits,
        }
    }

    /// Sorted bin lower bounds.
    #[inline]
    pub fn lowers(&self) -> &[u64] {
        match &self.bin_table {
            BinTable::Pow2 { .. } => &binned::POW2_LOWERS,
            BinTable::Explicit { lowers, .. } => lowers,
        }
    }

    /// Per-bin extra bit widths.
    #[inline]
    pub fn ebits(&self) -> &[u8] {
        match &self.bin_table {
            BinTable::Pow2 { .. } => &binned::POW2_EBITS,
            BinTable::Explicit { ebits, .. } => ebits,
        }
    }

    /// Per-block `[u32; 4]` little-endian lane byte offsets into `raw_bits`.
    #[inline]
    pub fn raw_lane_offsets(&self) -> &BufferHandle {
        &self.raw_lane_offsets
    }

    /// Concatenated 4-way interleaved packed extra bits.
    #[inline]
    pub fn raw_bits(&self) -> &BufferHandle {
        &self.raw_bits
    }

    #[inline]
    pub(crate) fn is_on_host(&self) -> bool {
        self.raw_lane_offsets.is_on_host() && self.raw_bits.is_on_host()
    }

    /// Checks that the offsets and residual bytes cover the blocks of a view.
    pub fn validate_buffers(&self, len: usize) -> VortexResult<()> {
        if len == 0 || self.max_ebits() == 0 {
            vortex_ensure!(
                self.raw_lane_offsets.is_empty(),
                "BinnedArray raw_lane_offsets must be empty when len == 0 or max_ebits == 0"
            );
            vortex_ensure!(
                self.raw_bits.is_empty(),
                "BinnedArray raw_bits must be empty when len == 0 or max_ebits == 0"
            );
        } else {
            let end = self
                .offset
                .checked_add(len)
                .ok_or_else(|| vortex_err!("BinnedArray offset + len overflows usize"))?;
            let expected_blocks = end.div_ceil(self.block_size);
            let expected_bytes = expected_blocks
                .checked_mul(16)
                .and_then(|bytes| bytes.checked_add(4))
                .ok_or_else(|| vortex_err!("Binned lane offset length overflow"))?;
            vortex_ensure_eq!(
                self.raw_lane_offsets.len(),
                expected_bytes,
                "BinnedArray raw_lane_offsets byte len mismatch"
            );
            vortex_ensure!(
                self.raw_bits.len() >= 16,
                "BinnedArray raw_bits must include 16B trailing slack"
            );
            if self.is_on_host() {
                let offs_bytes = self.raw_lane_offsets.as_host().as_ref();
                let max_valid_end = self.raw_bits.len() - 16;
                let mut prev = 0usize;
                for idx in 0..expected_bytes / 4 {
                    let o = u32::from_le_bytes([
                        offs_bytes[idx * 4],
                        offs_bytes[idx * 4 + 1],
                        offs_bytes[idx * 4 + 2],
                        offs_bytes[idx * 4 + 3],
                    ]) as usize;
                    vortex_ensure!(
                        o >= prev && o <= max_valid_end,
                        "BinnedArray raw_lane_offsets[{idx}]={o} out of bounds (prev={prev}, max={max_valid_end})"
                    );
                    prev = o;
                }
            }
        }
        Ok(())
    }
}
