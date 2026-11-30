// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Block-reset `Pow2-Bin + PIVCO` wavelet-tree integer encoding (`vortex.pivco`).
//!
//! Combines `Pow2-Bin + Raw-Bits` outer value decomposition (`150` bounded symbols + parallel `u64`
//! `raw_bits` stream) with Marcin Żukowski's bottom-up wavelet-tree symbol codec (`PH` raw
//! bitmaps + `PHA` skewed-bitmap compression + equal-depth flat-subtree packing) and optional
//! `OrderPreserving` alphabet trees.
//!
//! # Attribution
//!
//! The bottom-up wavelet-tree codec and equal-depth flat-subtree design are based on Marcin
//! Żukowski's Apache-2.0 licensed [`pivco-huffman`] implementation (commit
//! `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright Marcin Żukowski) and accompanying paper,
//! Marcin Żukowski, *"PivCo-Huffman"* (`arXiv:2606.05765`, v1.0, 2026-06-04).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

mod array;
mod bitmap_rans;
mod codec;
mod plugin;
mod pow2_bin;
mod simd;
mod tree;

pub use array::Pivco;
pub use array::PivcoArray;
pub use array::PivcoArrayExt;
pub use array::PivcoArraySlotsExt;
pub use array::PivcoData;
pub use array::PivcoMetadata;
pub use array::PivcoSlots;
pub use array::pivco_id;
pub use codec::DEFAULT_BLOCK_SHIFT;
pub use codec::MAX_BLOCK_SHIFT;
pub use codec::MIN_BLOCK_SHIFT;
pub use codec::PivcoOptions;
pub use plugin::PivcoPlugin;
pub use tree::PivcoTreeMode;
use vortex_array::session::ArraySessionExt;
use vortex_session::VortexSession;

/// Register the `vortex.pivco` encoding plugin.
pub fn initialize(session: &VortexSession) {
    session.arrays().register(PivcoPlugin);
}

#[cfg(test)]
mod tests;
