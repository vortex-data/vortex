// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A primitive base array with sorted replacement patches.

mod array;
mod bitmap;
mod compute;
mod indices;
mod vtable;

pub use array::*;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;
pub use vtable::PatchReplace;

use crate::ArrayId;

pub(crate) fn initialize(session: &VortexSession) {
    vtable::kernels::initialize(session);
}

/// Serialized ID for bool replacement patches.
pub fn bool_patches_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.patched.bool");
    *ID
}

/// Serialized ID for float replacement patches.
pub fn float_patches_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.patched.float");
    *ID
}

/// Serialized ID for integer replacement patches.
pub fn integer_patches_id() -> ArrayId {
    static ID: CachedId = CachedId::new("vortex.patched.integer");
    *ID
}
