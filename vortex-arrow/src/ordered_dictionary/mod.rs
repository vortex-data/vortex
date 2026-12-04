// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Converts between Vortex enums and Arrow ordered dictionaries of strings.
//!
//! Polars enums and pandas ordered categoricals reach Arrow without an extension name. The field
//! records that the dictionary is ordered, but only the array data holds its values. Import uses
//! those values as enum variants in declared order, including unused ones.
//!
//! Export uses the enum's codes as `UInt32` keys and defaults to `Utf8` values. Arrow comparison
//! kernels ignore the ordered flag and compare dictionary values, not positions.

mod convert;
pub(crate) use convert::enum_arrow_field;
pub(crate) use convert::export_ordered_dictionary;
pub(crate) use convert::import_ordered_dictionary;
pub(crate) use convert::ordered_dictionary_dtype;

#[cfg(test)]
mod tests;
