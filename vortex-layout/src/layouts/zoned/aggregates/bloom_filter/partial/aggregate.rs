// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Aggregation helpers for Split Block Bloom Filters (SBBFs).
//!
//! This module contains implementation details for the operations
//! required by `AggregateFnVTable`.

use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;

use super::Block;
use super::Blocks;
use super::BloomPartial;
use super::SPLITS_PER_BLOCK;

/// Practical implementation to avoid having to share blocks
impl BloomPartial {
    /// Returns true if all the blocks are saturated, in other words,
    /// all bits are `1`.
    #[inline]
    pub(in crate::layouts::zoned) fn is_saturated(&self) -> bool {
        self.blocks()
            .as_flattened()
            .iter()
            .all(|split| *split == u32::MAX)
    }

    /// Merges a compatible partial into this one.
    ///
    /// The merge is a bitwise OR, which represents the union of two split-block
    /// Bloom filters when they use the same block count. `other` is only read, so a partial
    /// parsed from a stored filter merges straight out of the scalar's bytes.
    ///
    /// _Notice_ This method only validates the block count.
    /// Merging a filter created with a different hash function
    /// will produce an invalid filter and introduce false negatives.
    #[inline]
    pub(in crate::layouts::zoned) fn union(&mut self, other: &BloomPartial) -> VortexResult<()> {
        vortex_ensure_eq!(
            self.len(),
            other.len(),
            "bloom partial block count mismatch"
        );

        // One flat `u32` slice each: the compiler turns the flat OR into wide loads and stores,
        // where a loop per block spends about as many instructions on the block loop as on the
        // OR itself.
        let dst = self.blocks_mut().as_flattened_mut();
        let src = other.blocks().as_flattened();
        for (dst_split, src_split) in dst.iter_mut().zip(src) {
            *dst_split |= *src_split;
        }

        Ok(())
    }

    /// An estimate of the distinct values inserted, from the share of bits that are unset.
    ///
    /// A value sets one bit in each 32-bit split of one block, and the values of a block are
    /// close to Poisson distributed, so a share `z` of unset bits means `-32 ln(z)` values for
    /// each block. Infinite for a filter with every bit set.
    pub(in crate::layouts::zoned) fn estimated_distinct(&self) -> f64 {
        let splits = self.blocks().as_flattened();
        let unset: u64 = splits
            .iter()
            .map(|split| u64::from(split.count_zeros()))
            .sum();
        if unset == 0 {
            return f64::INFINITY;
        }
        let share = unset as f64 / (splits.len() * 32) as f64;
        -32.0 * share.ln() * self.len() as f64
    }

    /// The filter of `len() / divisor` blocks that holds the same values, where `divisor` must
    /// divide the block count.
    ///
    /// A hash selects block `floor(hash * blocks / 2^32)`, so its block in the smaller filter is
    /// its block here divided by `divisor`: each new block is the OR of `divisor` old ones.
    pub(in crate::layouts::zoned) fn fold(&self, divisor: usize) -> BloomPartial {
        debug_assert!(divisor > 0 && self.len().is_multiple_of(divisor));
        let mut blocks = BufferMut::<Block>::zeroed(self.len() / divisor);
        for (folded, group) in blocks
            .as_mut_slice()
            .iter_mut()
            .zip(self.blocks().chunks(divisor))
        {
            for block in group {
                for split in 0..SPLITS_PER_BLOCK {
                    folded[split] |= block[split];
                }
            }
        }
        BloomPartial {
            blocks: Blocks::Thawed(blocks),
        }
    }

    /// A copy of the filter to merge others into.
    pub(in crate::layouts::zoned) fn thawed_copy(&self) -> BloomPartial {
        BloomPartial {
            blocks: Blocks::Thawed(BufferMut::copy_from(self.blocks())),
        }
    }
}
