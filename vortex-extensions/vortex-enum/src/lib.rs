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
//! An enum may have no variants, in which case every value is null. A non-nullable enum with no
//! variants has no values at all, so materializing a null struct or fixed-size list that holds
//! one panics, since [`Scalar::default_value`] has no code to fill the masked rows with.
//!
//! Call [`initialize`] to enable enum support in a session. Use [`enum_to_utf8()`] to read the
//! variants as text and [`utf8_to_enum()`] to look text up in a variant list.
//!
//! [`Scalar::default_value`]: vortex_array::scalar::Scalar::default_value

mod metadata;
pub use metadata::EnumMetadata;

mod utf8;
pub use utf8::EnumToUtf8;
pub use utf8::Utf8ToEnum;
pub use utf8::enum_to_utf8;
pub use utf8::utf8_to_enum;

mod vtable;

#[cfg(test)]
use std::sync::LazyLock;

use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::dtype::session::DTypeSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// The VTable for the enum extension type.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Enum;

/// Registers enum support with a session.
///
/// Registers the enum dtype and UTF-8 conversions. Sorting and extrema follow variant order,
/// not string order.
pub fn initialize(session: &VortexSession) {
    session.dtypes().register(Enum);
    session.register_scalar_fn(EnumToUtf8);
    session.register_scalar_fn(Utf8ToEnum);
    session.aggregate_fns().register_storage_ordered(Enum);
}

/// A session with enum support registered for tests.
#[cfg(test)]
static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    initialize(&session);
    session
});

#[cfg(test)]
mod tests;
