// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Conversions between UTF-8 text and the [`Enum`](crate::Enum) type.
//!
//! Generic casts never change an extension type, so these are named functions, like the UTF-8
//! conversions of other extension types. Both directions read the variants from the enum
//! metadata once per batch, never per row.

mod from_utf8;
pub use from_utf8::Utf8ToEnum;
pub use from_utf8::utf8_to_enum;

mod to_utf8;
pub use to_utf8::EnumToUtf8;
pub use to_utf8::enum_to_utf8;

#[cfg(test)]
mod tests;
