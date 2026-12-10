// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared, lazily computed scan arrays.

#[allow(
    missing_docs,
    reason = "array_slots generates undocumented view fields"
)]
mod array;
mod kernel;
mod vtable;

pub use array::SharedArrayExt;
pub use array::SharedArraySlotsExt;
pub use array::SharedData;
pub use array::SharedSlots;
pub use array::SharedSlotsView;
pub(crate) use kernel::register_kernels;
pub use vtable::Shared;
pub use vtable::SharedArray;

#[cfg(test)]
mod tests;
