// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod array;
pub use array::MaskedArrayExt;
pub use array::MaskedArraySlotsExt;
pub use array::MaskedData;
pub use array::MaskedSlots;
pub use vtable::MaskedArray;

pub(crate) mod compute;
mod execute;

pub use execute::mask_validity_canonical;

mod vtable;
pub use vtable::Masked;

#[cfg(test)]
mod tests;

use crate::ArrayVTable;
use crate::arrays::Constant;
use crate::optimizer::kernels::ArrayKernelsExt;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    compute::rules::register_parent_rules(session);
    session.kernels().register_execute_parent_kernel(
        Masked.id(),
        Constant,
        execute::MaskedConstantRuns,
    );
}
