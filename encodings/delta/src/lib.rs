// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Composable delta encoding (`vortex.delta`) for integer Vortex arrays.
//!
//! `vortex.delta` partitions each block of `block_size = lanes * strip_len` elements (1 to 64
//! strips of 1,024 rows) into `lanes` contiguous slices of `strip_len` elements and encodes first- or
//! second-order wrapping deltas along each lane. Within every 1,024-element strip, deltas are laid
//! out in FastLanes `FL_ORDER` so the `deltas` child composes directly with `fastlanes.bitpacked`
//! and `vortex.zigzag(fastlanes.bitpacked)`.
//!
//! First-order blocks of 1,024 values use exactly the `fastlanes.delta` bases and residuals.
//! In this layout the first value of physical lane `l` is at `fastlanes::transpose(l)` in
//! logical order. All other blocks number lanes consecutively in logical order.

mod array;
mod probe;
#[cfg(test)]
mod tests;
mod vtable;

pub use array::DeltaArrayExt;
pub use array::DeltaArraySlotsExt;
pub use array::DeltaData;
pub use array::DeltaSlots;
pub use array::STRIP_SIZE;
pub use array::compress::delta_compress;
pub use array::decompress::delta_decompress;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;
pub use vtable::Delta;
pub use vtable::DeltaArray;
pub use vtable::DeltaMetadata;

/// Maximum strips per block. Even a one-row read may reconstruct a whole
/// block, so cap its scratch buffer at 512 KiB for 64-bit values.
pub const MAX_STRIPS_PER_BLOCK: usize = 64;

/// Initialize `vortex.delta` encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(Delta, Delta);
    vtable::initialize(session);
}
