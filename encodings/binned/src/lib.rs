// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Numeric encoding with a non-nullable byte child for bin IDs and four interleaved
//! streams of residual bits. Integers can use implicit power-of-two bins or learned
//! bins. Floats use learned bins over an order-preserving integer representation.

mod array;
mod block;
mod compress;
mod decompress;
mod ops;

pub use array::BinTable;
pub use array::Binned;
pub use array::BinnedArray;
pub use array::BinnedArraySlotsExt;
pub use array::BinnedData;
pub use array::BinnedSlots;
pub use array::binned_id;
pub use binned::DEFAULT_BLOCK_SIZE as DEFAULT_BINNED_BLOCK_SIZE;

#[cfg(test)]
fn test_session() -> vortex_session::VortexSession {
    let session = vortex_session::VortexSession::empty();
    vortex_pivco::initialize(&session);
    session
}
