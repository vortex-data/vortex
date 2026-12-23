// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Implementation of Dictionary encoding.
//!
//! Expose a [DictArray] which is zero-copy equivalent to Arrow's
//! [DictionaryArray](https://docs.rs/arrow/latest/arrow/array/struct.DictionaryArray.html).

#[cfg(feature = "arbitrary")]
mod arbitrary;
#[cfg(feature = "arbitrary")]
pub use arbitrary::ArbitraryDictArray;

mod array;
pub use array::*;

mod block;
pub(crate) use block::gather_checked;
pub(crate) mod compute;
pub(crate) use compute::select::contains_fallible_scalar_fn;
pub use compute::select::has_fallible_scalar_fn;
mod execute;

mod take;
pub use take::*;

mod take_referenced;
pub use take_referenced::*;

pub mod vtable;
pub use vtable::*;

pub(crate) fn initialize(session: &vortex_session::VortexSession) {
    vtable::initialize(session);
    compute::rules::register_parent_rules(session);
}

#[cfg(test)]
mod tests;
