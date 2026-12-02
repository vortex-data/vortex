// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A primitive base array with sorted replacement patches.

mod array;
mod compute;
mod indices;
mod vtable;

use std::env;
use std::sync::LazyLock;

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

/// Flag indicating if experimental patched array support is enabled.
///
/// This is set using the environment variable `VORTEX_EXPERIMENTAL_PATCHED_ARRAY`.
///
/// When this is true, any arrays with interior `Patches` will be read as a `Patched`
/// array, and eliminate the interior patches.
///
/// This flag does not affect writing: the builtin compressor generates Patched arrays when the
/// session's enabled editions allow their IDs, which the `unstable` edition does.
pub fn use_experimental_patches() -> bool {
    static USE_EXPERIMENTAL_PATCHES: LazyLock<bool> =
        LazyLock::new(|| env::var("VORTEX_EXPERIMENTAL_PATCHED_ARRAY").is_ok_and(|v| v == "1"));
    *USE_EXPERIMENTAL_PATCHES
}
