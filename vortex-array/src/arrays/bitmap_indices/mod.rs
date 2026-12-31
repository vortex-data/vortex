// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bitmap-backed index encoding (`vortex.bitmap_indices`) that produces non-nullable unsigned
//! integer positions from a non-nullable [`Bool`](crate::arrays::Bool) child array.
//!
//! Each set bit at offset `b` in the child bitmap yields `start_pos + b` when `modulus == 0`,
//! or `(start_pos + b) % modulus` when `modulus > 0` (for example `modulus = 1024` for
//! chunk-relative [`Patched`](crate::arrays::Patched) patch positions).
//!
//! Because the underlying bitmap is stored as a child `ArrayRef` rather than an opaque buffer,
//! raw `Bool` bitmaps decode with zero overhead while skewed or clustered bitmaps can compose
//! with boolean encodings such as `RunEnd` or `BoolPivco`.

mod array;
mod plugin;
#[cfg(test)]
mod tests;
mod vtable;

pub use array::BitmapIndices;
pub use array::BitmapIndicesArray;
pub use array::BitmapIndicesArrayExt;
pub use array::BitmapIndicesArraySlotsExt;
pub use array::BitmapIndicesData;
pub use array::BitmapIndicesSlots;
use vortex_session::VortexSession;
pub use vtable::BitmapIndicesProbeState;

use crate::ArrayVTable;
use crate::arrays::Slice;
use crate::arrays::slice::SliceExecuteAdaptor;
use crate::optimizer::kernels::ArrayKernelsExt;

pub(crate) fn initialize(session: &VortexSession) {
    session.kernels().register_execute_parent_kernel(
        Slice.id(),
        BitmapIndices,
        SliceExecuteAdaptor(BitmapIndices),
    );
}
