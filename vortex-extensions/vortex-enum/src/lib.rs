// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Enum extension type for Vortex.
//!
//! An enum column holds values drawn from a fixed, ordered list of unique string variants, such
//! as a Polars `Enum` or a pandas ordered categorical. Each value is stored as a `u32` code that
//! indexes into the variant list, and the list itself lives in the dtype's [`EnumMetadata`].
//! Values order by their position in the list, not by their text, so the codes compare exactly
//! like the values they encode.
//!
//! An enum may have no variants only if it is nullable, in which case every value is null.
//!
//! [`initialize`] registers the `vortex.enum` extension dtype.

mod metadata;
pub use metadata::EnumMetadata;

mod vtable;

use vortex_array::dtype::session::DTypeSessionExt;
use vortex_session::VortexSession;

/// The VTable for the enum extension type.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Enum;

/// Registers the `vortex.enum` extension dtype with a session.
pub fn initialize(session: &VortexSession) {
    session.dtypes().register(Enum);
}
