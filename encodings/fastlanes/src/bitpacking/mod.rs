// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub use array::BitPackedArrayExt;
pub use array::BitPackedArraySlotsExt;
pub use array::BitPackedData;
pub use array::BitPackedDataParts;
pub use array::BitPackedSlots;
pub use array::BitWidths;
pub use array::BitWidthsView;
pub use array::bitpack_compress;
pub use array::bitpack_decompress;
pub use array::unpack_iter;

pub(crate) mod compute;

mod plugin;
mod vtable;

pub(crate) use plugin::BitPackedPatchedPlugin;
pub use plugin::BitPackedPlugin;
pub use plugin::bitpacked_v1_id;
pub use plugin::bitpacked_v2_id;
use vortex_array::registration::EncodingRegistration;
pub use vtable::BitPacked;
pub use vtable::BitPackedArray;

/// Adds the rules and kernels that [`BitPacked`] provides as the child of other parents.
pub(crate) fn register_bitpacked_kernels(encoding: &EncodingRegistration<BitPacked>) {
    vtable::register(encoding);
}
